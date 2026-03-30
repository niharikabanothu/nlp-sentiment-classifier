"""
Transformer-based sentiment classification using DistilBERT.

This script fine-tunes DistilBERT on the IMDB dataset for binary
sentiment classification. Requires GPU for efficient training.

Usage:
    python src/transformer_model.py

Note: This script requires additional dependencies:
    pip install transformers torch datasets
"""

import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

# Check if transformers is available
try:
    import torch
    from transformers import (
        DistilBertTokenizer,
        DistilBertForSequenceClassification,
        Trainer,
        TrainingArguments,
    )
    from datasets import load_dataset
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("⚠️  transformers/torch not installed. Install with:")
    print("    pip install transformers torch datasets")
    print("    Skipping transformer training.\n")

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report


MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "distilbert")


def compute_metrics(eval_pred):
    """Compute metrics for HuggingFace Trainer."""
    predictions, labels = eval_pred
    preds = np.argmax(predictions, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted"),
    }


def train_transformer(
    num_train_samples: int = 5000,
    num_test_samples: int = 1000,
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
):
    """Fine-tune DistilBERT on IMDB sentiment data."""
    if not TRANSFORMERS_AVAILABLE:
        print("Cannot train transformer model. Install dependencies first.")
        return None

    print("=" * 55)
    print("  TRANSFORMER MODEL — DistilBERT Fine-tuning")
    print("=" * 55)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")

    # load dataset
    print("\n  Loading IMDB dataset from HuggingFace...")
    dataset = load_dataset("imdb")

    # subsample for faster training
    train_data = dataset["train"].shuffle(seed=42).select(range(num_train_samples))
    test_data = dataset["test"].shuffle(seed=42).select(range(num_test_samples))

    print(f"  Train: {len(train_data)}, Test: {len(test_data)}")

    # tokenize
    print("  Tokenizing with DistilBERT tokenizer...")
    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_fn(batch):
        return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=256)

    train_data = train_data.map(tokenize_fn, batched=True)
    test_data = test_data.map(tokenize_fn, batched=True)

    train_data.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    test_data.set_format("torch", columns=["input_ids", "attention_mask", "label"])

    # model
    print(f"  Loading {MODEL_NAME} for sequence classification...")
    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2
    )

    # training arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        warmup_steps=100,
        weight_decay=0.01,
        learning_rate=learning_rate,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="none",
    )

    # trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=test_data,
        compute_metrics=compute_metrics,
    )

    # train
    print(f"\n  Starting fine-tuning ({epochs} epochs)...")
    start = time.time()
    trainer.train()
    train_time = time.time() - start

    # evaluate
    results = trainer.evaluate()
    print(f"\n{'='*50}")
    print(f"  TRANSFORMER RESULTS")
    print(f"{'='*50}")
    print(f"  Accuracy: {results['eval_accuracy']:.4f}")
    print(f"  F1 Score: {results['eval_f1']:.4f}")
    print(f"  Training time: {train_time:.1f}s")

    # save
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"  Model saved to {OUTPUT_DIR}")

    return results


if __name__ == "__main__":
    results = train_transformer()
