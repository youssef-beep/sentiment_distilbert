import streamlit as st
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TextClassificationPipeline

MODEL_DIR = Path("results_nlp/model")
st.set_page_config(page_title="Sentiment (DistilBERT)", page_icon="💬", layout="centered")
st.title("💬 Sentiment Analysis — DistilBERT (IMDB)")

if not MODEL_DIR.exists():
    st.error("Model not found. Run the notebook and ensure `results_nlp/model/` exists.")
    st.stop()

@st.cache_resource
def load_pipe():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    mdl = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    return TextClassificationPipeline(model=mdl, tokenizer=tok, return_all_scores=True)

pipe = load_pipe()

txt = st.text_area("Type/paste a review:", height=180,
                   placeholder="I loved the movie! The performances were amazing...")
if st.button("Analyze") and txt.strip():
    out = pipe(txt)[0]   # list of dicts
    out = sorted(out, key=lambda d: d["score"], reverse=True)
    st.subheader(f"Prediction: **{out[0]['label']}**  ({out[0]['score']:.2%})")
    st.write({d["label"]: round(d["score"], 4) for d in out})

st.caption("Model: DistilBERT fine-tuned on IMDB. Labels: NEGATIVE / POSITIVE.")
