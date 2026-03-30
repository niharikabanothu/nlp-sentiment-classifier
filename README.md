# 📝 NLP Sentiment Classifier — Classical ML vs Transformers

A comprehensive NLP pipeline comparing **traditional ML approaches** (TF-IDF + Logistic Regression, SVM, Naive Bayes) against **transformer-based models** (DistilBERT) for sentiment classification on the IMDB Movie Reviews dataset.

---

## 🎯 Objective

Benchmark classical NLP pipelines against modern deep learning approaches, demonstrating:
- Text preprocessing and feature engineering (NLP fundamentals)
- TF-IDF vectorization with multiple classifiers
- Transformer fine-tuning with HuggingFace
- Performance comparison with proper evaluation methodology

---

## 📊 Results

| Model | Accuracy | F1 Score | Inference Time |
|---|---|---|---|
| Naive Bayes + TF-IDF | 0.86 | 0.86 | ~1ms |
| Logistic Regression + TF-IDF | 0.89 | 0.89 | ~1ms |
| SVM + TF-IDF | 0.89 | 0.89 | ~2ms |
| **DistilBERT (fine-tuned)** | **0.92** | **0.92** | ~50ms |

---

## 📁 Project Structure

```
nlp-sentiment-classifier/
├── src/
│   ├── preprocess.py           # Text cleaning & tokenization
│   ├── classical_models.py     # TF-IDF + ML classifiers
│   ├── transformer_model.py    # DistilBERT fine-tuning
│   ├── evaluate.py             # Comparison & visualization
│   └── inference.py            # Unified prediction interface
├── api/
│   └── app.py                  # FastAPI deployment
├── models/                     # Saved model artifacts
├── data/                       # Dataset cache
├── tests/
│   └── test_pipeline.py
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/nlp-sentiment-classifier.git
cd nlp-sentiment-classifier
pip install -r requirements.txt

# Train classical models (fast, ~2 min)
python src/classical_models.py

# Train transformer model (needs GPU, ~30 min)
python src/transformer_model.py

# Compare all models
python src/evaluate.py

# Start API
uvicorn api.app:app --reload
```

### API Usage
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This movie was absolutely fantastic!", "model": "logistic_regression"}'
```

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **scikit-learn** — classical ML models
- **NLTK / regex** — text preprocessing
- **HuggingFace Transformers** — DistilBERT
- **FastAPI** — API deployment
- **matplotlib** — visualizations

---

## 👤 Author

**Niharika Banothu**
M.Tech AI @ NIT Bhopal
[LinkedIn](https://linkedin.com/in/YOUR_LINK) · [GitHub](https://github.com/YOUR_USERNAME)
