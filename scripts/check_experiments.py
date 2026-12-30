from collections import Counter
import json
from pathlib import Path
import sys

ROOT_SCRIPT = Path(__file__).resolve().parents[1]
if str(ROOT_SCRIPT) not in sys.path:
    sys.path.insert(0, str(ROOT_SCRIPT))

from src.security.integrity import ROOT, digest, verify, write_json
from src.models.threat import THREAT_DIR
from src.models.hatexplain import HATEXPLAIN_DIR
from src.models.paths import existing_model_directory
from src.evaluation.shared import score


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_experiments():
    measurements = {}
    for path in sorted((ROOT / "results/metrics").glob("*.json")):
        report = load(path)
        if "target_counts" not in report:
            continue
        run = path.stem
        test_size = sum(report["target_counts"]["test"].values())
        identity = None
        for name, metric in report["models"].items():
            directory = existing_model_directory(run, name)
            verify(directory, load(directory / "manifest.json")["files"])
            meta = load(directory / "model.json")
            path_predictions = ROOT / "results/predictions" / run / f"{name}.json"
            predictions = load(path_predictions)
            recalculated = score(path_predictions, report["profile"])
            if any(metric[field] != value for field, value in recalculated.items()):
                raise ValueError(f"Stored metrics differ from shared scorer: {run}/{name}")
            targets = {p["target"]: p["label"] for p in predictions}
            if meta["dataset_sha256"] != report["dataset_sha256"] or meta["threshold"] != metric["threshold"]:
                raise ValueError(f"Provenance mismatch: {run}/{name}")
            if len(predictions) != test_size or len(targets) != test_size or metric["n"] != test_size:
                raise ValueError(f"Test count mismatch: {run}/{name}")
            if Counter(map(str, targets.values())) != Counter(report["target_counts"]["test"]):
                raise ValueError(f"Label support mismatch: {run}/{name}")
            if identity is None:
                identity = targets
            if targets != identity:
                raise ValueError(f"Target IDs differ across models: {run}/{name}")
            for row in predictions:
                if not (0 <= row["score"] <= 1) or row["prediction"] != int(row["score"] >= meta["threshold"]):
                    raise ValueError(f"Invalid prediction: {run}/{name}")
        measurements[run] = {"verified_models": sorted(report["models"]), "test_targets": test_size,
                             "metric_file_sha256": digest(path)}
    return measurements


if __name__ == "__main__":
    measurements = verify_experiments()
    write_json(ROOT / "results/audit/experiment_integrity.json", measurements)
    for run, data in measurements.items():
        print(f"PASS {run}: {len(data['verified_models'])} artifacts, {data['test_targets']} matched test targets")
    threat_path = ROOT / "results/metrics/threat-civil-v1.json"
    if threat_path.is_file():
        threat = load(threat_path)
        verify(THREAT_DIR, load(THREAT_DIR / "manifest.json")["files"])
        meta = load(THREAT_DIR / "model.json")
        verify(ROOT / "datasets/raw/civil_comments",
               {name: item["sha256"] for name, item in meta["source_files"].items()})
        if threat["test"]["threshold"] != meta["threshold"]:
            raise ValueError("Threat threshold mismatch")
        print(f"PASS Civil Comments threat artifact and four raw shards, {threat['test']['n']} holdout rows")

    hx_path = ROOT / "results/metrics/hatexplain.json"
    if hx_path.is_file() and (HATEXPLAIN_DIR / "manifest.json").is_file():
        hx = load(hx_path)
        verify(HATEXPLAIN_DIR, load(HATEXPLAIN_DIR / "manifest.json"))
        artifact = load(HATEXPLAIN_DIR / "linear.json")
        verify(ROOT / "datasets/raw/hatexplain",
               {name: item["sha256"] for name, item in artifact["source_files"].items()})
        if artifact["revision"] != hx["revision"] or artifact["labels"] != hx["labels"]:
            raise ValueError("HateXplain artifact provenance mismatch")
        print(f"PASS HateXplain inference weights and {hx['split_counts']['test']} holdout rows")
