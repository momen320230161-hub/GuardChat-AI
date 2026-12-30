from collections import defaultdict
import json
from statistics import mean, stdev

from src.security.integrity import ROOT, write_json


def repeated_summary(profile, family="distilbert"):
    if family not in {"distilbert", "modernbert"}:
        raise ValueError(f"Unsupported encoder family: {family}")
    runs_by_family = {"distilbert": [], "modernbert": []}
    for path in sorted((ROOT / "results/metrics").glob(f"{profile}-*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        family = report.get("family", "distilbert")
        expected = ({"tfidf", "text", "sequence", "sage", "rgcn"} if family == "distilbert" else
                    {"tfidf", "modern_text", "modern_sequence", "modern_sage", "modern_rgcn", "modern_gat"})
        if expected <= report["models"].keys():
            runs_by_family[family].append(report)
    runs = runs_by_family[family]
    if len(runs) < 2:
        raise ValueError(f"At least two complete {family} runs are needed")
    reference = runs[0]
    settings = lambda run: {key: value for key, value in run["configuration"].items() if key != "seed"}
    if any(settings(run) != settings(reference) or run["benchmark_sha256"] != reference["benchmark_sha256"] for run in runs):
        raise ValueError("Runs must use the same dataset and training configuration")
    fields = ("f1_macro", "pr_auc_average_precision", "recall", "false_positive_rate")
    aggregates = {}
    models = (("tfidf", "text", "sequence", "sage", "rgcn") if family == "distilbert" else
              ("tfidf", "modern_text", "modern_sequence", "modern_sage", "modern_rgcn", "modern_gat"))
    for model in models:
        values = defaultdict(list)
        for run in runs:
            for metric in fields:
                values[metric].append(run["models"][model][metric])
        aggregates[model] = {metric: {"mean": mean(numbers), "sample_sd": stdev(numbers), "values": numbers}
                             for metric, numbers in values.items()}
    return {"profile": profile, "family": family, "seeds": [run["seed"] for run in runs],
            "scope": "Fixed target memberships for every profile. Seed changes optimization and order.",
            "models": aggregates}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Summarize compatible runs across seeds")
    parser.add_argument("profile", choices=["smoke", "development", "full"])
    parser.add_argument("--family", choices=["distilbert", "modernbert"], default="distilbert")
    args = parser.parse_args()
    result = repeated_summary(args.profile, args.family)
    suffix = "-modern" if args.family == "modernbert" else ""
    write_json(ROOT / f"results/metrics/repeated-{args.profile}{suffix}.json", result)
    print(json.dumps(result, indent=2))
