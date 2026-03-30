"""
Unified inference interface for both classical and transformer models.
"""

import os
import sys
import joblib
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


class SentimentPredictor:
    """
    Unified sentiment prediction interface.
    Supports both classical (TF-IDF + ML) and transformer (DistilBERT) models.
    """

    def __init__(self):
        self.classical_artifacts = None
        self.transformer_model = None
        self.transformer_tokenizer = None
        self._load_models()

    def _load_models(self):
        """Load available models."""
        # classical model
        classical_path = os.path.join(MODELS_DIR, "classical_model.pkl")
        if os.path.exists(classical_path):
            self.classical_artifacts = joblib.load(classical_path)
            print(f"  ✓ Classical model loaded: {self.classical_artifacts['model_name']}")

        # transformer model
        transformer_path = os.path.join(MODELS_DIR, "distilbert")
        if os.path.exists(transformer_path):
            try:
                from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
                import torch

                self.transformer_tokenizer = DistilBertTokenizer.from_pretrained(transformer_path)
                self.transformer_model = DistilBertForSequenceClassification.from_pretrained(transformer_path)
                self.transformer_model.eval()
                print("  ✓ Transformer model loaded: DistilBERT")
            except ImportError:
                print("  ✗ Transformer not available (install transformers + torch)")

    def predict_classical(self, text: str) -> dict:
        """Predict using classical ML model."""
        if self.classical_artifacts is None:
            return {"error": "Classical model not loaded. Run classical_models.py first."}

        preprocessor = self.classical_artifacts["preprocessor"]
        extractor = self.classical_artifacts["extractor"]
        model = self.classical_artifacts["model"]

        cleaned = preprocessor.transform([text])
        features = extractor.transform(cleaned)
        prediction = model.predict(features)[0]

        # confidence (for models that support it)
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(features)[0]
            confidence = float(max(proba))
        elif hasattr(model, "decision_function"):
            decision = model.decision_function(features)[0]
            confidence = float(1 / (1 + np.exp(-abs(decision))))
        else:
            confidence = None

        return {
            "text": text,
            "sentiment": "Positive" if prediction == 1 else "Negative",
            "confidence": round(confidence, 4) if confidence else None,
            "model": self.classical_artifacts["model_name"],
        }

    def predict_transformer(self, text: str) -> dict:
        """Predict using DistilBERT transformer model."""
        if self.transformer_model is None:
            return {"error": "Transformer model not loaded."}

        import torch

        inputs = self.transformer_tokenizer(
            text, return_tensors="pt", truncation=True, max_length=256, padding=True
        )

        with torch.no_grad():
            outputs = self.transformer_model(**inputs)
            logits = outputs.logits
            proba = torch.softmax(logits, dim=1).numpy()[0]

        prediction = int(np.argmax(proba))
        confidence = float(max(proba))

        return {
            "text": text,
            "sentiment": "Positive" if prediction == 1 else "Negative",
            "confidence": round(confidence, 4),
            "model": "DistilBERT",
        }

    def predict(self, text: str, model: str = "classical") -> dict:
        """Unified prediction interface."""
        if model == "classical":
            return self.predict_classical(text)
        elif model == "transformer":
            return self.predict_transformer(text)
        else:
            return {"error": f"Unknown model: {model}. Use 'classical' or 'transformer'."}


# ---- Demo ----
if __name__ == "__main__":
    predictor = SentimentPredictor()

    test_reviews = [
        "This movie was absolutely brilliant! The acting was superb.",
        "Terrible film. Worst I've seen in years. Complete waste of time.",
        "It was okay, nothing special. Average entertainment.",
        "A masterpiece of cinema. Every scene was perfectly crafted.",
        "Boring, predictable, and poorly written. Very disappointed.",
    ]

    print(f"\n{'='*60}")
    print(f"  SENTIMENT PREDICTIONS")
    print(f"{'='*60}")

    for review in test_reviews:
        result = predictor.predict(review, model="classical")
        sentiment = result.get("sentiment", "N/A")
        confidence = result.get("confidence", "N/A")
        print(f"\n  Text: {review[:60]}...")
        print(f"  → {sentiment} (confidence: {confidence})")
