
import os, io, json, re, textwrap, math, tempfile, shutil, uuid, warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from typing import List, Tuple, Dict, Optional

try:
    from transformers import pipeline
except Exception as e:
    pipeline = None

try:
    from sentence_transformers import SentenceTransformer
except Exception as e:
    SentenceTransformer = None

try:
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer
except Exception as e:
    KMeans = TfidfVectorizer = None

try:
    import yake
except Exception as e:
    yake = None

import gradio as gr

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

def _first_existing_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None

def _ensure_columns(df: pd.DataFrame) -> Tuple[str, str, Optional[str], Optional[str], Optional[str]]:
    product_name_col = _first_existing_column(df, ["product_name", "title", "name", "product"])
    review_text_col  = _first_existing_column(df, ["review_text", "text", "review", "content", "body", "reviews"])
    product_id_col   = _first_existing_column(df, ["product_id", "asin", "id", "sku"])
    rating_col       = _first_existing_column(df, ["rating", "stars", "score"])
    reviews_count_col= _first_existing_column(df, ["reviews_count", "review_count", "n_reviews", "count"])

    if product_name_col is None or review_text_col is None:
        raise ValueError("Could not auto-detect columns. Please map columns in the UI.")

    return product_name_col, review_text_col, product_id_col, rating_col, reviews_count_col

def _clean_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip()
    s = re.sub(r"\\s+", " ", s)
    return s

def load_classifier(model_dir: Optional[str] = None):
    if pipeline is None:
        raise RuntimeError("transformers is not installed. Please: pip install transformers torch")
    try:
        if model_dir and os.path.isdir(model_dir):
            clf = pipeline("text-classification", model=model_dir, tokenizer=model_dir, top_k=None, truncation=True)
        else:
            clf = pipeline("text-classification",
                           model="distilbert-base-uncased-finetuned-sst-2-english",
                           top_k=None,
                           truncation=True)
        return clf
    except Exception as e:
        raise RuntimeError(f"Failed to load classifier: {e}")

def run_classification(df: pd.DataFrame, text_col: str, model_dir: Optional[str] = None, batch_size: int = 32) -> pd.DataFrame:
    clf = load_classifier(model_dir)
    texts = df[text_col].astype(str).apply(_clean_text).tolist()

    preds = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        out = clf(batch)
        for r in out:
            if isinstance(r, list):
                r = sorted(r, key=lambda x: x.get("score", 0), reverse=True)[0]
            preds.append((r.get("label",""), float(r.get("score",0))))

    df = df.copy()
    df["cls_label"] = [p[0] for p in preds]
    df["cls_conf"]  = [p[1] for p in preds]
    return df

def load_embedder(model: str = "sentence-transformers/all-MiniLM-L6-v2"):
    if SentenceTransformer is None:
        raise RuntimeError("sentence-transformers is not installed. Please: pip install sentence-transformers")
    try:
        return SentenceTransformer(model)
    except Exception as e:
        raise RuntimeError(f"Failed to load embedding model '{model}': {e}")

def cluster_products(df: pd.DataFrame,
                     product_name_col: str,
                     review_text_col: str,
                     k: int = 5,
                     min_chars: int = 20) -> Tuple[pd.DataFrame, Dict[int, str]]:
    if KMeans is None or TfidfVectorizer is None:
        raise RuntimeError("scikit-learn is not installed. Please: pip install scikit-learn")

    product_id_col_guess = _first_existing_column(df, ["product_id","asin","id","sku"])
    key_col = product_id_col_guess if product_id_col_guess else product_name_col

    grouped = (df
               .groupby([key_col, product_name_col], as_index=False)[review_text_col]
               .apply(lambda s: " ".join([_clean_text(x) for x in s if isinstance(x,str)]))
               .rename(columns={review_text_col: "all_reviews"}))

    grouped["all_reviews"] = grouped["all_reviews"].fillna("")
    grouped = grouped[grouped["all_reviews"].str.len() >= min_chars].reset_index(drop=True)

    embed = load_embedder()
    vectors = embed.encode(grouped["all_reviews"].tolist(), batch_size=64, show_progress_bar=False, normalize_embeddings=True)

    km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init="auto")
    labels = km.fit_predict(vectors)

    grouped["cluster"] = labels

    cluster_name_map: Dict[int, str] = {}
    for c in sorted(set(labels)):
        docs = grouped.loc[grouped["cluster"]==c, "all_reviews"].tolist()
        top = _top_terms(docs, top_k=5)
        cluster_name_map[c] = ", ".join(top) if top else f"Cluster {c}"

    return grouped, cluster_name_map

def _top_terms(texts: List[str], top_k: int = 5) -> List[str]:
    if not texts:
        return []
    vec = TfidfVectorizer(max_features=5000, ngram_range=(1,2), stop_words="english")
    X = vec.fit_transform(texts)
    idxs = np.asarray(X.mean(axis=0)).ravel().argsort()[::-1][:top_k]
    feat = np.array(vec.get_feature_names_out())
    return feat[idxs].tolist()

def _safe_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default

def _rank_products(bprod: pd.DataFrame,
                   rating_col: Optional[str],
                   reviews_count_col: Optional[str]) -> pd.DataFrame:
    df = bprod.copy()
    df["avg_rating"] = df["ratings"].apply(np.mean).apply(_safe_float) if "ratings" in df else (
        df[rating_col].astype(float) if rating_col and rating_col in df else 0.0
    )
    df["n_reviews"] = df["n_reviews"] if "n_reviews" in df else df["n"]
    df["score"] = df["avg_rating"].astype(float) * np.log1p(df["n_reviews"].astype(float))
    df = df.sort_values(["score","n_reviews","avg_rating"], ascending=[False, False, False]).reset_index(drop=True)
    return df

def _extract_complaints(texts: List[str], max_items: int = 5) -> List[str]:
    if yake is not None:
        kw = yake.KeywordExtractor(top=max_items, n=2, dedupLim=0.9)
        candidates = {}
        for t in texts[:200]:
            for phrase, score in kw.extract_keywords(t):
                candidates[phrase] = max(candidates.get(phrase, 0), score)
        return [p for p,_ in sorted(candidates.items(), key=lambda x: x[1])][:max_items]
    else:
        terms = _top_terms(texts, top_k=max_items+3)
        return terms[:max_items]

def _hf_summarize(long_text: str, max_tokens: int = 180) -> str:
    if pipeline is None:
        return long_text
    try:
        summ = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
        out = summ(long_text, max_length=max_tokens, min_length=60, do_sample=False)
        return out[0]["summary_text"]
    except Exception:
        return (long_text[:1200] + ("..." if len(long_text)>1200 else ""))

def generate_articles(
    raw_df: pd.DataFrame,
    product_agg: pd.DataFrame,
    cluster_names: Dict[int, str],
    product_name_col: str,
    review_text_col: str,
    rating_col: Optional[str],
    product_id_col: Optional[str],
    top_n: int = 3
):
    key_col = product_id_col if (product_id_col and product_id_col in raw_df.columns) else product_name_col
    reviews_by_product = raw_df.groupby(key_col)[review_text_col].apply(lambda s: [str(x) for x in s if isinstance(x,str)]).to_dict()

    ratings_by_product = {}
    if rating_col and rating_col in raw_df.columns:
        ratings_by_product = raw_df.groupby(key_col)[rating_col].apply(lambda s: [ float(x) if str(x).strip()!='' else 0.0 for x in s ]).to_dict()
    counts_by_product = raw_df.groupby(key_col).size().to_dict()

    base_prod = product_agg.copy()
    base_prod["n"] = base_prod[key_col].map(counts_by_product).fillna(0).astype(int)
    base_prod["ratings"] = base_prod[key_col].map(ratings_by_product)
    base_prod["reviews_list"] = base_prod[key_col].map(reviews_by_product)
    if "cluster" not in base_prod:
        base_prod["cluster"] = -1

    ranked_all = _rank_products(base_prod, rating_col, reviews_count_col=None)

    product_articles = []
    for _, row in base_prod.iterrows():
        pname = row[product_name_col]
        texts = row.get("reviews_list") or []
        complaints = _extract_complaints(texts, max_items=5)
        worst_reason = complaints[0] if complaints else "Mixed feedback from reviews"
        avg_rating = np.mean(row.get("ratings") or [0.0]) if row.get("ratings") else 0.0

        draft = f"""Product: {pname}
Average rating: {avg_rating:.2f} from {row['n']} reviews.

Key issues customers mention:
- {chr(10)+'- '.join(complaints) if complaints else 'Insufficient data'}

Overall take:
This product has {"strong" if avg_rating>=4.3 else "solid" if avg_rating>=3.8 else "mixed" if avg_rating>=3.2 else "weak"} feedback. {("Main concern: " + worst_reason) if complaints else ""}
"""
        article = _hf_summarize(draft)
        product_articles.append({
            "product": pname,
            "cluster": int(row["cluster"]),
            "article": article
        })
    product_articles_df = pd.DataFrame(product_articles)

    cluster_articles = []
    for c, cname in cluster_names.items():
        sub = base_prod[base_prod["cluster"]==c]
        if sub.empty:
            continue
        sub_ranked = _rank_products(sub, rating_col, reviews_count_col=None)
        top_names = sub_ranked.head(top_n)[product_name_col].tolist()
        worst_row = sub_ranked.tail(1).iloc[0] if len(sub_ranked)>0 else None

        texts = []
        for _, r in sub.iterrows():
            texts.extend(r.get("reviews_list") or [])
        complaints = _extract_complaints(texts, max_items=5)

        worst_name = worst_row[product_name_col] if worst_row is not None else "N/A"
        worst_reason = complaints[0] if complaints else "Insufficient data"

        draft = f"""Category: {cname}
Top {top_n} products: {", ".join(top_names) if top_names else "N/A"}
Key issues across the category:
- {chr(10)+'- '.join(complaints) if complaints else 'Insufficient data'}

Bottom product to reconsider: {worst_name} — because: {worst_reason}.
"""
        article = _hf_summarize(draft)
        cluster_articles.append({
            "cluster": int(c),
            "cluster_name": cname,
            "article": article
        })
    cluster_articles_df = pd.DataFrame(cluster_articles)

    return product_articles_df, cluster_articles_df

APP_STATE = {
    "raw_df": None,
    "df_with_cls": None,
    "product_agg": None,
    "cluster_names": None,
    "product_articles": None,
    "cluster_articles": None
}

def load_csv(file_obj, product_name_col, review_text_col, product_id_col, rating_col):
    if file_obj is None:
        return gr.update(value=None), "Please upload a CSV."
    try:
        import pandas as pd
        df = pd.read_csv(file_obj.name)
    except Exception as e:
        return gr.update(value=None), f"Failed to read CSV: {e}"

    try:
        auto_pname, auto_rtext, auto_pid, auto_rating, _ = _ensure_columns(df)
    except Exception:
        auto_pname = auto_rtext = auto_pid = auto_rating = None

    product_name_col = product_name_col or auto_pname
    review_text_col  = review_text_col  or auto_rtext
    product_id_col   = product_id_col   or auto_pid
    rating_col       = rating_col       or auto_rating

    if product_name_col is None or review_text_col is None:
        return gr.update(value=None), "Map the required columns before proceeding."

    df = df.copy()
    df[review_text_col] = df[review_text_col].astype(str).apply(_clean_text)

    APP_STATE["raw_df"] = df
    return df.head(20), f"Loaded {df.shape[0]} rows. Detected columns: product={product_name_col}, review={review_text_col}, id={product_id_col}, rating={rating_col}"

def do_classify(model_dir, text_col):
    df = APP_STATE.get("raw_df")
    if df is None:
        return gr.update(value=None), "Upload data first."
    try:
        out = run_classification(df, text_col or _first_existing_column(df, ["review_text","text","review"]), model_dir=model_dir)
        APP_STATE["df_with_cls"] = out
        tmp_path = f"/mnt/data/classified_{uuid.uuid4().hex}.csv"
        out.to_csv(tmp_path, index=False)
        return gr.update(value=out.head(20)), tmp_path
    except Exception as e:
        return gr.update(value=None), f"Classification failed: {e}"

def do_cluster(k, product_name_col, review_text_col):
    df = APP_STATE.get("df_with_cls") or APP_STATE.get("raw_df")
    if df is None:
        return gr.update(value=None), gr.update(value=None), "Upload/run classification first."
    try:
        prod_agg, name_map = cluster_products(df, product_name_col, review_text_col, k=int(k))
        APP_STATE["product_agg"] = prod_agg
        APP_STATE["cluster_names"] = name_map
        tmp_path = f"/mnt/data/product_clusters_{uuid.uuid4().hex}.csv"
        prod_agg.to_csv(tmp_path, index=False)
        name_json = json.dumps(name_map, indent=2)
        return gr.update(value=prod_agg.head(20)), gr.update(value=name_json), tmp_path
    except Exception as e:
        return gr.update(value=None), gr.update(value=None), f"Clustering failed: {e}"

def do_summarize(product_name_col, review_text_col, rating_col, product_id_col, top_n):
    raw_df = APP_STATE.get("raw_df")
    prod_agg = APP_STATE.get("product_agg")
    names = APP_STATE.get("cluster_names") or {}
    if raw_df is None or prod_agg is None:
        return gr.update(value=None), gr.update(value=None), "Run clustering first."
    try:
        prod_art, clust_art = generate_articles(raw_df, prod_agg, names, product_name_col, review_text_col, rating_col, product_id_col, int(top_n))
        APP_STATE["product_articles"] = prod_art
        APP_STATE["cluster_articles"] = clust_art
        p_path = f"/mnt/data/product_articles_{uuid.uuid4().hex}.csv"
        c_path = f"/mnt/data/cluster_articles_{uuid.uuid4().hex}.csv"
        prod_art.to_csv(p_path, index=False)
        clust_art.to_csv(c_path, index=False)
        return gr.update(value=prod_art.head(20)), gr.update(value=clust_art.head(20)), json.dumps({"product_articles": p_path, "cluster_articles": c_path}, indent=2)
    except Exception as e:
        return gr.update(value=None), gr.update(value=None), f"Summarization failed: {e}"

def build_interface():
    with gr.Blocks(title="Review Intelligence – Classify • Cluster • Summarize") as demo:
        gr.Markdown("# Review Intelligence\\nUpload a CSV of products & reviews, then run classification, clustering, and generate short insights.")

        with gr.Tab("Upload & Preview"):
            in_file = gr.File(label="Upload CSV", file_types=[".csv"])
            with gr.Row():
                pcol = gr.Textbox(label="Product name column (leave blank to auto-detect)", placeholder="product_name / title / name")
                tcol = gr.Textbox(label="Review text column (leave blank to auto-detect)", placeholder="review_text / text / review")
            with gr.Row():
                idcol = gr.Textbox(label="Product id column (optional)", placeholder="product_id / asin / id")
                rcol  = gr.Textbox(label="Rating column (optional)", placeholder="rating / stars / score")
            load_btn = gr.Button("Load")
            preview = gr.Dataframe(label="Head preview (first 20 rows)")
            load_status = gr.Markdown()

            load_btn.click(load_csv, inputs=[in_file, pcol, tcol, idcol, rcol], outputs=[preview, load_status])

        with gr.Tab("Classification"):
            gr.Markdown("### Sentiment / Category Classification")
            model_dir = gr.Textbox(label="Path to your saved HF classification model (directory). Leave empty to use default sentiment model.", placeholder="/path/to/saved/model_dir")
            cls_text_col = gr.Textbox(label="Text column to classify (default: review_text)", placeholder="review_text")
            cls_btn = gr.Button("Run Classification")
            cls_out = gr.Dataframe(label="Classified sample (first 20 rows)")
            cls_download = gr.File(label="Download classified CSV")

            cls_btn.click(do_classify, inputs=[model_dir, cls_text_col], outputs=[cls_out, cls_download])

        with gr.Tab("Clustering"):
            gr.Markdown("### Product Clustering (K-Means on product-level review embeddings)")
            k_slider = gr.Slider(4, 6, value=5, step=1, label="Number of clusters (k)")
            cl_pcol = gr.Textbox(label="Product name column", placeholder="product_name / title / name")
            cl_tcol = gr.Textbox(label="Review text column", placeholder="review_text / text / review")
            cl_btn = gr.Button("Run Clustering")
            cl_out = gr.Dataframe(label="Products with cluster labels (sample)")
            cl_names = gr.Code(label="Auto-labeled cluster names (JSON)")
            cl_download = gr.File(label="Download clustered products CSV")

            cl_btn.click(do_cluster, inputs=[k_slider, cl_pcol, cl_tcol], outputs=[cl_out, cl_names, cl_download])

        with gr.Tab("Summaries / Articles"):
            gr.Markdown("### Generate short articles (per product & per cluster)")
            sm_pcol = gr.Textbox(label="Product name column", placeholder="product_name / title / name")
            sm_tcol = gr.Textbox(label="Review text column", placeholder="review_text / text / review")
            sm_rcol = gr.Textbox(label="Rating column (optional)", placeholder="rating / stars / score")
            sm_idcol= gr.Textbox(label="Product id column (optional)", placeholder="product_id / asin / id")
            topn    = gr.Slider(2, 5, value=3, step=1, label="Top-N products per cluster")
            sm_btn  = gr.Button("Generate Articles")
            prod_art_df = gr.Dataframe(label="Per-product articles (sample)")
            clust_art_df= gr.Dataframe(label="Per-cluster articles (sample)")
            sm_paths = gr.Code(label="Download paths (JSON)")

            sm_btn.click(do_summarize, inputs=[sm_pcol, sm_tcol, sm_rcol, sm_idcol, topn], outputs=[prod_art_df, clust_art_df, sm_paths])

        with gr.Tab("Dashboard"):
            gr.Markdown("Use the tabs above to process your data and download results.")

    return demo
