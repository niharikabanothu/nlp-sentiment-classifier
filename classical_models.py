"""
Classical ML approach to sentiment classification.
Compares Logistic Regression, SVM, Naive Bayes, and Random Forest
with TF-IDF features on IMDB dataset.
"""

import numpy as np
import pandas as pd
import joblib
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

from sklearn.datasets import load_files
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocess import TextPreprocessor, FeatureExtractor


def load_imdb_data(n_samples: int = 5000):
    """
    Load IMDB dataset. Uses a synthetic version for demo purposes.
    Replace with actual IMDB dataset for full training.
    """
    print("Loading IMDB dataset...")

    # generate representative synthetic reviews for demo
    np.random.seed(42)

    positive_templates = [
        "This movie was absolutely fantastic and I loved every minute of it",
        "Great acting brilliant direction wonderful screenplay beautiful cinematography",
        "One of the best films I have ever seen highly recommend to everyone",
        "An amazing masterpiece that deserves all the awards and recognition",
        "Incredible performances by the entire cast truly moving and inspiring",
        "A wonderful heartwarming story with great characters and plot twists",
        "Brilliant film that keeps you on the edge of your seat throughout",
        "Outstanding movie with perfect pacing and excellent dialogue writing",
        "A beautiful and emotional journey that touches the heart deeply",
        "Superb direction acting and storytelling make this a must watch film",
    ]

    negative_templates = [
        "This movie was terrible waste of time and money avoid at all costs",
        "Horrible acting awful plot boring screenplay disappointing experience overall",
        "One of the worst films I have ever seen do not recommend it",
        "A complete disaster from start to finish nothing redeeming about it",
        "Terrible performances by everyone involved unwatchable and painful to sit through",
        "A dull lifeless movie with no character development or interesting moments",
        "Awful film that drags on forever with no payoff whatsoever boring",
        "Poorly made movie with terrible pacing and cringe worthy dialogue writing",
        "A meaningless and empty film that wastes talented actors potential completely",
        "Bad direction acting and storytelling make this unwatchable avoid this movie",
    ]

    texts = []
    labels = []
    for _ in range(n_samples // 2):
        idx = np.random.randint(len(positive_templates))
        words = positive_templates[idx].split()
        np.random.shuffle(words)
        extra = np.random.choice(
            ["amazing", "great", "love", "perfect", "excellent", "wonderful", "best", "superb"],
            size=3,
        )
        texts.append(" ".join(words) + " " + " ".join(extra))
        labels.append(1)

    for _ in range(n_samples // 2):
        idx = np.random.randint(len(negative_templates))
        words = negative_templates[idx].split()
        np.random.shuffle(words)
        extra = np.random.choice(
            ["terrible", "awful", "hate", "worst", "bad", "boring", "horrible", "poor"],
            size=3,
        )
        texts.append(" ".join(words) + " " + " ".join(extra))
        labels.append(0)

    print(f"  Loaded {len(texts)} reviews (balanced: {sum(labels)} pos, {len(labels)-sum(labels)} neg)")
    return texts, np.array(labels)


# ---- Model Definitions ----
MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    "Linear SVM": LinearSVC(max_iter=2000, C=1.0, random_state=42),
    "Naive Bayes": MultinomialNB(alpha=1.0),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=50, random_state=42, n_jobs=-1),
}


def train_all_models(X_train, X_test, y_train, y_test):
    """Train and evaluate all classical models."""
    results = {}

    for name, model in MODELS.items():
        print(f"\n{'─'*50}")
        print(f"  Training: {name}")
        print(f"{'─'*50}")

        # train
        start = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start

        # predict
        start = time.time()
        y_pred = model.predict(X_test)
        inference_time = (time.time() - start) / len(y_test) * 1000  # ms per sample

        # evaluate
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted")
        rec = recall_score(y_test, y_pred, average="weighted")
        f1 = f1_score(y_test, y_pred, average="weighted")

        # cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="f1_weighted")

        results[name] = {
            "model": model,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "cv_f1_mean": cv_scores.mean(),
            "cv_f1_std": cv_scores.std(),
            "train_time": train_time,
            "inference_ms": inference_time,
        }

        print(f"  Accuracy:    {acc:.4f}")
        print(f"  Precision:   {prec:.4f}")
        print(f"  Recall:      {rec:.4f}")
        print(f"  F1 Score:    {f1:.4f}")
        print(f"  CV F1:       {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(f"  Train time:  {train_time:.2f}s")
        print(f"  Inference:   {inference_time:.2f}ms/sample")

    return results


def run_classical_pipeline():
    """Full classical NLP pipeline."""
    print("=" * 55)
    print("  NLP SENTIMENT CLASSIFIER — CLASSICAL MODELS")
    print("=" * 55)

    # load data
    texts, labels = load_imdb_data(n_samples=5000)

    # preprocess
    print("\nPreprocessing text...")
    preprocessor = TextPreprocessor()
    cleaned_texts = preprocessor.transform(texts)

    # extract features
    print("Extracting TF-IDF features...")
    extractor = FeatureExtractor(method="tfidf", max_features=10000, ngram_range=(1, 2))

    # split
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        cleaned_texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    X_train = extractor.fit_transform(X_train_text)
    X_test = extractor.transform(X_test_text)

    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")

    # train
    results = train_all_models(X_train, X_test, y_train, y_test)

    # summary
    print(f"\n{'='*70}")
    print(f"  MODEL COMPARISON — CLASSICAL NLP")
    print(f"{'='*70}")
    print(f"  {'Model':<25} {'Acc':<8} {'F1':<8} {'CV F1':<12} {'Speed':<10}")
    print(f"  {'─'*63}")

    best_name = max(results, key=lambda k: results[k]["f1"])
    for name, r in results.items():
        marker = " ★" if name == best_name else ""
        print(
            f"  {name:<25} {r['accuracy']:<8.4f} {r['f1']:<8.4f} "
            f"{r['cv_f1_mean']:.4f}±{r['cv_f1_std']:.3f} {r['inference_ms']:<8.2f}ms{marker}"
        )

    # save best model + preprocessor + extractor
    models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
    os.makedirs(models_dir, exist_ok=True)

    artifacts = {
        "model": results[best_name]["model"],
        "model_name": best_name,
        "preprocessor": preprocessor,
        "extractor": extractor,
        "metrics": {k: v for k, v in results[best_name].items() if k != "model"},
    }
    joblib.dump(artifacts, os.path.join(models_dir, "classical_model.pkl"))
    print(f"\n  ★ Best model ({best_name}) saved to models/classical_model.pkl")

    # detailed report
    y_pred = results[best_name]["model"].predict(X_test)
    print(f"\n{'='*50}")
    print(f"  CLASSIFICATION REPORT — {best_name}")
    print(f"{'='*50}")
    print(classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))

    return results


if __name__ == "__main__":
    results = run_classical_pipeline()
