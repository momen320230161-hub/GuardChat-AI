from collections import defaultdict
import json
from statistics import mean, stdev

from src.models.catalog import MODEL_NAMES
from src.security.integrity import ROOT, write_json


def repeated_summary(profile):
    runs = []
    for path in sorted((ROOT / "results/metrics").glob(f"{profile}-*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if MODEL_NAMES.keys() <= report["models"].keys():
            runs.append(report)
    if len(runs) < 2:
        raise ValueError("At least two complete runs are needed")
    reference = runs[0]
    settings = lambda run: {key: value for key, value in run["configuration"].items() if key != "seed"}
    if any(settings(run) != settings(reference) or run["benchmark_sha256"] != reference["benchmark_sha256"] for run in runs):
        raise ValueError("Runs must use the same dataset and training configuration")
    fields = ("f1_macro", "pr_auc_average_precision", "recall", "false_positive_rate")
    aggregates = {}
    for model in MODEL_NAMES:
        values = defaultdict(list)
        for run in runs:
            for metric in fields:
                values[metric].append(run["models"][model][metric])
        aggregates[model] = {metric: {"mean": mean(numbers), "sample_sd": stdev(numbers), "values": numbers}
                             for metric, numbers in values.items()}
    return {"profile": profile, "seeds": [run["seed"] for run in runs],
            "scope": "Fixed target memberships for every profile. Seed changes optimization and order.",
            "models": aggregates}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Summarize compatible runs across seeds")
    parser.add_argument("profile", choices=["smoke", "development", "full"])
    profile = parser.parse_args().profile
    result = repeated_summary(profile)
    write_json(ROOT / f"results/metrics/repeated-{profile}.json", result)
    print(json.dumps(result, indent=2))
