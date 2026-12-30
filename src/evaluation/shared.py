"""Score any implementation's CAD prediction export using the frozen manifest."""
import argparse
import json
from pathlib import Path

from src.data.benchmark import BENCHMARK
from src.evaluation.metrics import summarize
from src.security.integrity import digest, verify


def score(path, profile, benchmark=BENCHMARK):
    lock = benchmark / "manifest.json"
    verify(benchmark, json.loads(lock.read_text(encoding="utf-8")))
    expected_hash = digest(lock)
    ids = set(json.loads((benchmark / "profiles.json").read_text(encoding="utf-8"))[profile]["test"])
    gold = {row["id"]: row["label"] for row in json.loads((benchmark / "targets.json").read_text(encoding="utf-8"))
            if row["split"] == "test" and row["id"] in ids}
    rows = json.loads(path.read_text(encoding="utf-8"))
    if len(rows) != len(ids) or {row["target"] for row in rows} != ids or gold.keys() != ids:
        raise ValueError("Predictions must cover every frozen test target exactly once")
    provenance = {(r["seed"], r["model"], r["threshold"], r["run_signature"], r["benchmark_sha256"]) for r in rows}
    if len(provenance) != 1:
        raise ValueError("Prediction set mixes configurations")
    _, _, threshold, _, manifest_hash = provenance.pop()
    if manifest_hash != expected_hash or not 0 <= threshold <= 1:
        raise ValueError("Invalid benchmark hash or threshold")
    for row in rows:
        if (row["split"] != "test" or row["label"] != gold[row["target"]] or
            not 0 <= row["score"] <= 1 or row["prediction"] != int(row["score"] >= threshold)):
            raise ValueError(f"Invalid prediction record {row['target']}")
    return summarize([gold[row["target"]] for row in rows], [row["score"] for row in rows], threshold)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--profile", required=True, choices=("smoke", "development", "full"))
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    args = parser.parse_args()
    print(json.dumps(score(args.predictions, args.profile, args.benchmark), indent=2))
