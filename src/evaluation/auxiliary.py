from collections import Counter, defaultdict
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

from src.data.acquire import MANIFEST, RAW
from src.models.hatexplain import HATEXPLAIN_DIR, LABELS, HateXplainPredictor
from src.security.integrity import ROOT, clean, file_manifest, redact, verify, write_json


def evaluate_hatexplain():
    provenance = json.loads(MANIFEST.read_text(encoding="utf-8"))["hatexplain"]
    folder = RAW / "hatexplain"
    verify(folder, {name: row["sha256"] for name, row in provenance["files"].items()})
    data = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))
    splits = json.loads((folder / "post_id_divisions.json").read_text(encoding="utf-8"))
    occurrences = defaultdict(set)
    by_split = {}
    exclusions = Counter()
    for split, ids in splits.items():
        by_split[split] = kept = []
        for key in ids:
            row = data[key]
            if len(row["post_tokens"]) == 0:
                exclusions["empty"] += 1
                continue
            text = redact(" ".join(row["post_tokens"]))
            occurrences[text.casefold()].add(split)
            votes = Counter(a["label"] for a in row["annotators"])
            label, count = votes.most_common(1)[0]
            if count < 2:
                exclusions["no_majority"] += 1
                continue
            kept.append((text, LABELS.index(label), row))
    before = sum(len(rows) for rows in by_split.values())
    by_split = {split: [item for item in rows if len(occurrences[item[0].casefold()]) == 1]
                for split, rows in by_split.items()}
    exclusions["cross_split_duplicate_rows"] = before - sum(len(rows) for rows in by_split.values())
    training = by_split["train"]
    test = by_split["test"]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True)
    matrix = vectorizer.fit_transform([x[0] for x in training])
    model = LogisticRegression(class_weight="balanced", max_iter=600, random_state=42).fit(matrix, [x[1] for x in training])
    texts = [item[0] for item in test]
    probabilities = model.predict_proba(vectorizer.transform(texts))
    predicted = probabilities.argmax(axis=1)
    write_json(HATEXPLAIN_DIR / "linear.json", {
        "labels": LABELS, "vocabulary": {word: int(index) for word, index in vectorizer.vocabulary_.items()},
        "idf": vectorizer.idf_.tolist(), "weights": model.coef_.tolist(), "bias": model.intercept_.tolist(),
        "revision": provenance["version"], "source_files": provenance["files"],
    })
    write_json(HATEXPLAIN_DIR / "manifest.json", file_manifest(HATEXPLAIN_DIR))
    exported = HateXplainPredictor()
    np.testing.assert_allclose(exported.scores(texts), probabilities, rtol=1e-10, atol=1e-12)
    truth = [x[1] for x in test]
    matched = []
    by_label = defaultdict(list)
    for text, label, row in test:
        tokens = row["post_tokens"]
        masks = [mask for mask in row["rationales"] if len(mask) == len(tokens)]
        gold = {i for i in range(len(tokens)) if any(mask[i] for mask in masks)}
        if not gold or label == 0 or text != clean(" ".join(tokens)):
            continue
        variants = [" ".join(tokens[:i] + ["[MASK]"] + tokens[i + 1:]) for i in range(len(tokens))]
        score = model.predict_proba(vectorizer.transform([text, *variants]))[:, label]
        ranking = np.argsort(-(score[0] - score[1:]), kind="stable")[:len(gold)]
        overlap = len(gold.intersection(ranking)) / len(gold)
        matched.append(overlap)
        by_label[LABELS[label]].append(overlap)
    report = {
        "dataset": "HateXplain", "revision": provenance["version"], "labels": LABELS,
        "model": "Class-weighted TF-IDF + logistic regression", "split_counts": {k: len(v) for k, v in by_split.items()},
        "exclusions": dict(exclusions), "confusion": confusion_matrix(truth, predicted, labels=[0, 1, 2]).tolist(),
        "test_report": classification_report(truth, predicted, labels=[0, 1, 2], target_names=LABELS,
                                             output_dict=True, zero_division=0),
        "rationale_alignment": {"definition": "Top-k token occlusion overlap with union of aligned human masks, using gold class",
                                "eligible_test_rows": len(matched), "mean_overlap": float(np.mean(matched)) if matched else None,
                                "by_label": {label: {"n": len(values), "mean": float(np.mean(values))}
                                             for label, values in by_label.items()}},
    }
    write_json(ROOT / "results/metrics/hatexplain.json", report)
    return report


if __name__ == "__main__":
    report = evaluate_hatexplain()
    print(json.dumps({key: report[key] for key in ("split_counts", "exclusions", "rationale_alignment")}, indent=2))
