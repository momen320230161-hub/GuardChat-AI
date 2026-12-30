"""Acquire Civil Comments and train a separate threatening-language classifier."""
import argparse
from collections import defaultdict
import json
from time import perf_counter

import numpy as np
from pyarrow import parquet
from scipy import sparse
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.data.acquire import download
from src.evaluation.metrics import summarize
from src.models.threat import FEATURE_SPECS, THREAT_DIR, ThreatPredictor
from src.security.integrity import ROOT, digest, file_manifest, opaque, redact, verify, write_json

REVISION = "fd8a8ed"
SOURCE = "https://huggingface.co/datasets/google/civil_comments"
RAW = ROOT / "datasets/raw/civil_comments"
INVENTORY = ROOT / "datasets/manifests/civil_comments.json"
REPORT = ROOT / "results/metrics/threat-civil-v1.json"
SPLITS = {
    "train": ("train-00000-of-00002.parquet", "train-00001-of-00002.parquet"),
    "validation": ("validation-00000-of-00001.parquet",),
    "test": ("test-00000-of-00001.parquet",),
}


def acquire_civil(offline=False):
    known = {}
    if INVENTORY.exists():
        known = json.loads(INVENTORY.read_text(encoding="utf-8"))["files"]
    files = {}
    for names in SPLITS.values():
        for name in names:
            path = RAW / name
            download(f"{SOURCE}/resolve/{REVISION}/data/{name}", path, offline)
            checksum = digest(path)
            if known and checksum != known[name]["sha256"]:
                raise ValueError(f"Civil Comments checksum mismatch for {name}")
            item = parquet.ParquetFile(path)
            if not {"text", "threat", "toxicity"} <= set(item.schema_arrow.names):
                raise ValueError("Civil Comments schema is missing required columns")
            files[name] = {"sha256": checksum, "rows": item.metadata.num_rows, "bytes": path.stat().st_size}
    manifest = {"dataset": "Civil Comments", "revision": REVISION, "source": SOURCE,
                "license": "CC0-1.0", "files": files}
    write_json(INVENTORY, manifest)
    return manifest


def records(split):
    for name in SPLITS[split]:
        for batch in parquet.ParquetFile(RAW / name).iter_batches(batch_size=8192, columns=["text", "threat", "toxicity"]):
            texts = batch.column(0).to_pylist()
            threats = batch.column(1).to_numpy(zero_copy_only=False)
            toxicity = batch.column(2).to_numpy(zero_copy_only=False)
            yield texts, threats, toxicity


def eligible(text, threat):
    if not isinstance(text, str) or not np.isfinite(threat) or not 0 <= threat <= 1:
        return None
    text = redact(text)
    return (text, int(threat >= 0.5)) if text else None


def cohorts(seed=42):
    keep = {}
    excluded = defaultdict(int)
    for split in ("validation", "test"):
        rows = {}
        for texts, threats, _ in records(split):
            for raw, threat in zip(texts, threats):
                row = eligible(raw, threat)
                if row is None:
                    excluded[f"{split}_invalid"] += 1
                    continue
                key = opaque(row[0].casefold())
                if key in rows:
                    excluded[f"{split}_within_split_repeat"] += 1
                else:
                    rows[key] = row
        keep[split] = rows
    reserved = set(keep["validation"]) | set(keep["test"])
    overlaps = keep["validation"].keys() & keep["test"].keys()
    excluded["validation_test_overlap_keys"] = len(overlaps)
    for key in overlaps:
        del keep["validation"][key]
        del keep["test"][key]
    rng = np.random.default_rng(seed)
    training = {}
    for texts, threats, toxicity in records("train"):
        valid = np.isfinite(threats) & (threats >= 0) & (threats <= 1)
        # Keep strong positives and enrich the negative training sample with annotator disagreement and toxic text.
        negative_probability = np.where(threats > 0, 0.58, np.where(toxicity >= 0.5, 0.27, 0.018))
        sample = np.flatnonzero(valid & ((threats >= 0.5) | (rng.random(len(texts)) < negative_probability)))
        for index in sample:
            row = eligible(texts[index], threats[index])
            if row is None:
                excluded["train_invalid_selected"] += 1
                continue
            key = opaque(row[0].casefold())
            if key in reserved or key in training:
                excluded["training_repeat_or_heldout"] += 1
                continue
            training[key] = row
    return {"train": list(training.values()), **{name: list(rows.values()) for name, rows in keep.items()}}, dict(excluded)


def score_rows(rows, vectorizers, model, width):
    chunks = []
    for offset in range(0, len(rows), 768):
        texts = [text for text, _ in rows[offset:offset + 768]]
        matrix = sparse.hstack([v.transform(texts) for v in vectorizers[:width]], format="csr")
        chunks.append(expit(model.decision_function(matrix)))
    return np.concatenate(chunks)


def select_operating_point(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denom, out=np.zeros_like(denom), where=denom > 0)
    best = np.flatnonzero(f1 == f1.max())[-1]
    return float(thresholds[best])


def train(offline=False, seed=42):
    start = perf_counter()
    manifest = acquire_civil(offline)
    data, excluded = cohorts(seed)
    x_train = [text for text, _ in data["train"]]
    labels = {key: np.array([label for _, label in rows]) for key, rows in data.items()}
    vectorizers = [TfidfVectorizer(**features) for features in FEATURE_SPECS]
    matrices = [vectorizer.fit_transform(x_train) for vectorizer in vectorizers]
    candidates = {}
    for name, width in (("word", 1), ("word_and_character", 2)):
        features = sparse.hstack(matrices[:width], format="csr")
        model = LogisticRegression(C=3.0, class_weight=None, random_state=seed, solver="liblinear", max_iter=400)
        model.fit(features, labels["train"])
        scores = score_rows(data["validation"], vectorizers, model, width)
        candidates[name] = (average_precision_score(labels["validation"], scores), width, model, scores)
    winner = max(candidates, key=lambda name: candidates[name][0])
    _, width, model, scores = candidates[winner]
    blocks = []
    offset = 0
    for kind, vectorizer in enumerate(vectorizers[:width]):
        dimension = len(vectorizer.vocabulary_)
        blocks.append({"kind": kind, "vocabulary": {key: int(value) for key, value in vectorizer.vocabulary_.items()},
                       "idf": vectorizer.idf_.tolist(),
                       "coefficients": model.coef_.ravel()[offset:offset + dimension].tolist()})
        offset += dimension
    THREAT_DIR.mkdir(parents=True, exist_ok=True)
    (THREAT_DIR / "manifest.json").unlink(missing_ok=True)
    write_json(THREAT_DIR / "linear.json", {"intercept": float(model.intercept_[0]), "blocks": blocks})
    # Measure and select the threshold on the same arithmetic as the deployed artifact.
    write_json(THREAT_DIR / "model.json", {"threshold": 0.5, "dataset": manifest["dataset"], "seed": seed})
    write_json(THREAT_DIR / "manifest.json", {"files": file_manifest(THREAT_DIR)})
    exported = ThreatPredictor(THREAT_DIR)
    def deployed_scores(rows):
        return np.concatenate([exported.scores([text for text, _ in rows[i:i + 768]])
                               for i in range(0, len(rows), 768)])
    validation_scores = deployed_scores(data["validation"])
    threshold = select_operating_point(labels["validation"], validation_scores)
    write_json(THREAT_DIR / "model.json", {
        "threshold": threshold, "dataset": manifest["dataset"], "revision": REVISION, "seed": seed,
        "candidate": winner, "label": "Civil Comments threat annotator fraction >= 0.5", "source_files": manifest["files"],
    })
    write_json(THREAT_DIR / "manifest.json", {"files": file_manifest(THREAT_DIR)})
    test_scores = deployed_scores(data["test"])
    report = {
        "dataset": manifest["dataset"], "revision": REVISION, "seed": seed, "selected": winner,
        "validation_candidate_ap": {key: val[0] for key, val in candidates.items()}, "exclusions": excluded,
        "counts": {key: {"rows": len(y), "positive": int(y.sum())} for key, y in labels.items()},
        "validation": summarize(labels["validation"], validation_scores, threshold),
        "test": summarize(labels["test"], test_scores, threshold), "seconds": perf_counter() - start,
    }
    write_json(REPORT, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    report = train(offline=args.offline)
    print(json.dumps({key: report[key] for key in ("selected", "counts", "test", "seconds")}, indent=2))
