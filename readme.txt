DistilBERT Sentiment Classifier — Amazon Reviews
=================================================

Summary
-------
Baseline, end-to-end fine-tuning of DistilBERT for 3-class sentiment
(negative / neutral / positive) from Amazon product reviews.

What It Does
------------
- Loads Datafiniti Amazon reviews via kagglehub.
- Converts star ratings to sentiment labels:
  1–2★ -> 0 (negative), 3★ -> 1 (neutral), 4–5★ -> 2 (positive).
- Tokenizes with DistilBERT and fine-tunes using Hugging Face Trainer.
- Evaluates on validation/test and saves the model + tokenizer.

Key Results (baseline)
----------------------
- Test accuracy: ~71%
- Per-class F1 (test):
  - Negative: ~0.77
  - Neutral:  ~0.58 (hardest class, typical)
  - Positive: ~0.79

Quickstart
----------
1) Install
   pip install "transformers>=4.44" "datasets>=2.20" accelerate scikit-learn kagglehub

2) Train (notebook flow)
   - Load data, build `text` + `label`, stratified split
   - Tokenize with `distilbert-base-uncased`
   - Train with Trainer (AdamW, linear warmup/decay)
   - Evaluate; then save:
       trainer.save_model("./distilbert-sentiment")
       tokenizer.save_pretrained("./distilbert-sentiment")

3) Inference (Python)
   from transformers import AutoTokenizer, AutoModelForSequenceClassification
   import torch
   d = "./distilbert-sentiment"
   tok = AutoTokenizer.from_pretrained(d)
   mdl = AutoModelForSequenceClassification.from_pretrained(d).eval()
   id2label = mdl.config.id2label
   def predict(texts):
       enc = tok(texts, truncation=True, padding=True, return_tensors="pt")
       with torch.no_grad():
           probs = torch.softmax(mdl(**enc).logits, -1)
       ids = probs.argmax(-1).tolist()
       return [{"label": id2label[str(i)], "probs": probs[j].tolist()} for j, i in enumerate(ids)]

Data
----
- Dataset: Datafiniti Amazon Consumer Reviews (via kagglehub)
- Target: 3-class sentiment derived from star ratings

Notes
-----
- Prefer class-weighted loss or weighted sampling over downsampling.
- Neutral class is hardest—consider label smoothing or calibration.
- Pin library versions and add early stopping for reproducibility.
