"""Evaluate a frozen CAD classifier on independent HateCheck functional cases."""
import argparse
from collections import defaultdict
import csv
import json
import re

import numpy as np
import torch

from src.data.acquire import MANIFEST, RAW
from src.data.cad import Message
from src.evaluation.metrics import summarize
from src.graphs.causal import Neighborhood
from src.models.architectures import MODEL_NAMES
from src.models.inference import Predictor
from src.models.paths import existing_model_directory
from src.security.integrity import ROOT, redact, verify, write_json


def evaluate(run, model, device):
    if not re.fullmatch(r"(smoke|development|full)(?:-modern)?-[0-9]+", run):
        raise ValueError("Invalid run")
    source = json.loads(MANIFEST.read_text(encoding="utf-8"))["hatecheck"]
    folder = RAW / "hatecheck"
    if source["status"] != "available":
        raise FileNotFoundError("Acquire HateCheck with python -m src.data.acquire")
    verify(folder, {name: row["sha256"] for name, row in source["files"].items()})
    with (folder / "test_suite_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        cases = list(csv.DictReader(stream))
    torch.set_num_threads(min(4, torch.get_num_threads()))
    predictor = Predictor(existing_model_directory(run, model), device)
    graphs = [Neighborhood((Message(row["case_id"], "isolated", redact(row["test_case"]), None, 1),), ())
              for row in cases]
    scores = np.concatenate([predictor.scores(graphs[i:i + 16]) for i in range(0, len(graphs), 16)])
    groups = defaultdict(list)
    for index, row in enumerate(cases):
        groups[row["functionality"]].append(index)
    labels = np.array([row["label_gold"] == "hateful" for row in cases])
    threshold = predictor.info["threshold"]
    report = {"dataset": "HateCheck", "revision": source["version"], "run": run, "model": model,
              "scope": "Independent functional cases with no conversation context. CAD validation threshold fixed.",
              "overall": summarize(labels, scores, threshold),
              "functionalities": {
                  name: {"n": len(indices), "pass_rate": float(np.mean((scores[indices] >= threshold) == labels[indices]))}
                  for name, indices in sorted(groups.items())
              }}
    write_json(ROOT / f"results/metrics/hatecheck-{run}-{model}.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--model", choices=MODEL_NAMES, default="text")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2))
