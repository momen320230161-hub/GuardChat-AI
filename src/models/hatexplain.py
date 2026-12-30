"""Verified, local three-class HateXplain inference."""
from functools import lru_cache
import json

import numpy as np
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer

from src.security.integrity import ROOT, verify

HATEXPLAIN_DIR = ROOT / "models/hatexplain-v1"
LABELS = ("normal", "offensive", "hatespeech")


class HateXplainPredictor:
    def __init__(self, directory=HATEXPLAIN_DIR):
        ledger = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        verify(directory, ledger)
        artifact = json.loads((directory / "linear.json").read_text(encoding="utf-8"))
        if tuple(artifact["labels"]) != LABELS:
            raise ValueError("Unexpected HateXplain label order")
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, vocabulary=artifact["vocabulary"])
        self.vectorizer.idf_ = np.asarray(artifact["idf"])
        self.weights = np.asarray(artifact["weights"])
        self.bias = np.asarray(artifact["bias"])

    def scores(self, texts):
        logits = self.vectorizer.transform(texts) @ self.weights.T + self.bias
        return softmax(logits, axis=1)


@lru_cache(maxsize=1)
def load_hatexplain(manifest_sha256):
    return HateXplainPredictor()
