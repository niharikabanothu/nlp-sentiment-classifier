"""
Text preprocessing pipeline for NLP sentiment classification.
Handles cleaning, tokenization, stopword removal, and feature extraction.
"""

import re
import string
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer

# download NLTK data
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)


class TextPreprocessor:
    """
    Comprehensive text preprocessing pipeline.

    Steps:
    1. Lowercase
    2. Remove HTML tags
    3. Remove URLs
    4. Remove special characters and numbers
    5. Tokenize
    6. Remove stopwords
    7. Lemmatize
    """

    def __init__(self, remove_stopwords: bool = True, lemmatize: bool = True):
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text: str) -> str:
        """Apply all cleaning steps to a single text."""
        if not isinstance(text, str):
            return ""

        # lowercase
        text = text.lower()

        # remove HTML tags
        text = re.sub(r"<[^>]+>", " ", text)

        # remove URLs
        text = re.sub(r"http\S+|www\.\S+", " ", text)

        # remove email addresses
        text = re.sub(r"\S+@\S+", " ", text)

        # remove special characters and digits
        text = re.sub(r"[^a-zA-Z\s]", " ", text)

        # remove extra whitespace
        text = re.sub(r"\s+", " ", text).strip()

        # tokenize
        tokens = word_tokenize(text)

        # remove stopwords
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self.stop_words and len(t) > 2]

        # lemmatize
        if self.lemmatize:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]

        return " ".join(tokens)

    def transform(self, texts: list) -> list:
        """Clean a list of texts."""
        return [self.clean_text(t) for t in texts]


class FeatureExtractor:
    """
    Extract features from text using TF-IDF or Bag-of-Words.
    """

    def __init__(self, method: str = "tfidf", max_features: int = 10000, ngram_range: tuple = (1, 2)):
        self.method = method
        self.max_features = max_features
        self.ngram_range = ngram_range

        if method == "tfidf":
            self.vectorizer = TfidfVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,
            )
        elif method == "bow":
            self.vectorizer = CountVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                min_df=2,
                max_df=0.95,
            )
        else:
            raise ValueError(f"Unknown method: {method}. Use 'tfidf' or 'bow'.")

    def fit_transform(self, texts: list) -> np.ndarray:
        return self.vectorizer.fit_transform(texts)

    def transform(self, texts: list) -> np.ndarray:
        return self.vectorizer.transform(texts)

    def get_feature_names(self) -> list:
        return self.vectorizer.get_feature_names_out().tolist()


# ---- Demo ----
if __name__ == "__main__":
    sample_texts = [
        "This movie was absolutely AMAZING!! Best film of 2024 <br>",
        "Terrible acting, boring plot. Don't waste your time...",
        "It was okay, nothing special. Average at best.",
        "A masterpiece! The director outdid himself. 10/10 would recommend!",
    ]

    preprocessor = TextPreprocessor()
    cleaned = preprocessor.transform(sample_texts)

    print("Original → Cleaned:")
    for orig, clean in zip(sample_texts, cleaned):
        print(f"  {orig[:60]}")
        print(f"  → {clean[:60]}\n")

    extractor = FeatureExtractor(method="tfidf", max_features=100)
    features = extractor.fit_transform(cleaned)
    print(f"Feature matrix shape: {features.shape}")
    print(f"Top features: {extractor.get_feature_names()[:15]}")
