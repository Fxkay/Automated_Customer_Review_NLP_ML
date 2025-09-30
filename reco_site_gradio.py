
# Auto-generated Review Intelligence Gradio App
# Run: pip install gradio pandas numpy scikit-learn sentence-transformers transformers torch yake
#      python reco_site_gradio.py
from reco_site_gradio_impl import build_interface

if __name__ == "__main__":
    demo = build_interface()
    demo.launch()
