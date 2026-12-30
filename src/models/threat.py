"""Independent message-level threat estimator trained on annotated Civil Comments."""
import json
from functools import lru_cache

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer

from src.security.integrity import ROOT, verify

THREAT_DIR = ROOT / "models/threat-civil-v1"
CATEGORY = "Threatening language"

FEATURE_SPECS = (
    {"analyzer": "word", "ngram_range": (1, 2), "sublinear_tf": True, "max_features": 48000,
     "min_df": 2, "dtype": np.float32},
    {"analyzer": "char_wb", "ngram_range": (3, 5), "sublinear_tf": True, "max_features": 48000,
     "min_df": 3, "dtype": np.float32},
)


class ThreatPredictor:
    def __init__(self, path):
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        verify(path, manifest["files"])
        self.info = json.loads((path / "model.json").read_text(encoding="utf-8"))
        artifact = json.loads((path / "linear.json").read_text(encoding="utf-8"))
        self.intercept = artifact["intercept"]
        self.blocks = []
        for block in artifact["blocks"]:
            vectorizer = TfidfVectorizer(**FEATURE_SPECS[block["kind"]], vocabulary=block["vocabulary"])
            vectorizer.idf_ = np.asarray(block["idf"], dtype=np.float32)
            self.blocks.append((vectorizer, np.asarray(block["coefficients"], dtype=np.float32)))

    def scores(self, texts):
        logits = np.full(len(texts), self.intercept, dtype=np.float64)
        for vectorizer, coefficients in self.blocks:
            logits += vectorizer.transform(texts) @ coefficients
        return expit(logits)

    def score(self, text):
        return float(self.scores([text])[0])


@lru_cache(maxsize=2)
def load_threat(manifest_checksum):
    return ThreatPredictor(THREAT_DIR)
