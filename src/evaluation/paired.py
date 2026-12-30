from collections import defaultdict
import json
import re

import numpy as np

from src.data.benchmark import BENCHMARK
from src.evaluation.shared import score
from src.security.integrity import ROOT, write_json


def batch_macro(truth, pred):
    tp = (truth & pred).sum(axis=1)
    tn = (~truth & ~pred).sum(axis=1)
    mistakes = (truth != pred).sum(axis=1)
    return 0.5 * (np.divide(2 * tp, 2 * tp + mistakes, where=(2 * tp + mistakes) > 0,
                            out=np.zeros(len(tp))) +
                   np.divide(2 * tn, 2 * tn + mistakes, where=(2 * tn + mistakes) > 0,
                            out=np.zeros(len(tn))))


def paired_comparison(run, samples=500):
    if not re.fullmatch(r"(?:smoke|development|full)(?:-modern)?-[0-9]+", run):
        raise ValueError("Invalid experiment ID")
    profile = run.split("-", 1)[0]
    directory = ROOT / "results/predictions" / run
    prefix = "modern_" if "-modern-" in run else ""
    names = ("tfidf", "text", "sequence", "sage", "rgcn", "gat",
             "sage_self", "sage_temporal", "sequence_short", "gat_self", "gat_reply")
    candidates = []
    for key in names:
        name = f"{prefix}{key}" if key != "tfidf" else key
        if (directory / f"{name}.json").is_file():
            candidates.append(name)
    if len(candidates) < 2:
        raise ValueError("At least two exported core predictions are required")
    predictions = {}
    for key in candidates:
        export = directory / f"{key}.json"
        score(export, profile)
        predictions[key] = json.loads(export.read_text(encoding="utf-8"))
    base = predictions[candidates[0]]
    truth_by_id = {row["target"]: row["label"] for row in base}
    by_id = {}
    for key, rows in predictions.items():
        if {row["target"]: row["label"] for row in rows} != truth_by_id:
            raise ValueError(f"Mismatched held-out label arrays for {key}")
        by_id[key] = {row["target"]: bool(row["prediction"]) for row in rows}
    manifest = json.loads((BENCHMARK / "targets.json").read_text(encoding="utf-8"))
    thread_by_id = {m["id"]: m["thread"] for m in manifest if m["split"] == "test"}
    by_thread = defaultdict(list)
    for index, row in enumerate(base):
        by_thread[thread_by_id[row["target"]]].append(index)
    cluster_samples = list(by_thread.values())
    rng = np.random.default_rng(42)
    vectors = {key: np.array([by_id[key][row["target"]] for row in base], dtype=bool) for key in candidates}
    labels = np.array(list(truth_by_id.values()), dtype=bool)
    observations = defaultdict(list)
    if prefix:
        pairs = (("modern_text", "tfidf"), ("modern_sequence", "modern_text"),
                 ("modern_sage", "modern_sequence"), ("modern_rgcn", "modern_sequence"),
                 ("modern_gat", "modern_sequence"), ("modern_sage", "modern_text"),
                 ("modern_rgcn", "modern_text"), ("modern_gat", "modern_text"),
                 ("modern_gat", "modern_gat_self"), ("modern_gat", "modern_gat_reply"),
                 ("modern_sage", "modern_sage_self"), ("modern_sage", "modern_sage_temporal"),
                 ("modern_sequence", "modern_sequence_short"))
    else:
        pairs = (("text", "tfidf"), ("sequence", "text"), ("sage", "sequence"), ("rgcn", "sequence"),
                 ("sage", "text"), ("rgcn", "text"), ("rgcn", "sage"), ("sage", "sage_self"),
                 ("sage", "sage_temporal"), ("sequence", "sequence_short"))
    for _ in range(samples):
        indices = np.concatenate([cluster_samples[i] for i in rng.integers(len(cluster_samples), size=len(cluster_samples))])
        if np.unique(labels[indices]).size != 2:
            continue
        scores = {key: batch_macro(labels[indices][None, :], vector[indices][None, :])[0]
                  for key, vector in vectors.items()}
        for left, right in pairs:
            if left in scores and right in scores:
                observations[f"{left}_minus_{right}"].append(scores[left] - scores[right])
    observed = {key: batch_macro(labels[None, :], vector[None, :])[0] for key, vector in vectors.items()}
    results = {}
    for pair, values in observations.items():
        left, right = pair.split("_minus_")
        results[pair] = {"macro_f1_delta": float(observed[left] - observed[right]),
                         "interval_95": np.quantile(values, [0.025, 0.975]).tolist(), "replicates": len(values)}
    report = {"run": run, "clusters": len(cluster_samples),
              "definition": "Paired percentile bootstrap by conversation, conditional on selected checkpoints and thresholds.",
              "comparisons": results}
    write_json(ROOT / f"results/ablations/{run}_paired.json", report)
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Paired held-out graph comparisons")
    parser.add_argument("run", help="Experiment ID, for example development-42")
    print(json.dumps(paired_comparison(parser.parse_args().run), indent=2))
