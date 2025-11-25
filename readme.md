# 💬 Sentiment Analysis with DistilBERT

This project implements a **binary sentiment classifier** (Positive / Negative) using the [IMDB Movie Reviews dataset](https://huggingface.co/datasets/imdb) and **DistilBERT** from Hugging Face Transformers.  
It includes both a **Jupyter Notebook** for training and evaluation, and a **Streamlit app** for interactive predictions.

---

## 📂 Project Structure

sentiment_distilbert/
│
├── nlp_sentiment.ipynb # Notebook: training, evaluation, plots
├── app.py # Streamlit app for interactive sentiment analysis
├── requirements.txt # Dependencies
├── results_nlp/ # Output folder (created automatically)
│ ├── model/ # Saved fine-tuned model + tokenizer
│ ├── metrics.json # Evaluation metrics
│ ├── training_curve.png # Loss curves
│ └── confusion_matrix.png # Confusion matrix
## ⚙️ Installation

Clone the repo and install dependencies:

```bash
git clone https://github.com/youssef-beep/sentiment_distilbert.git
cd sentiment_distilbert

# (Optional) create venv
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows

pip install -r requirements.txt