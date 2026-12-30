"""Generate the measured implementation report without hand-entered scores."""
from build_paper import CORE, ROOT, evidence, load


def build():
    main, _ = evidence()
    names = ("smoke-42", "smoke-43", "development-42", "full-42")
    runs = [load(f"results/metrics/{name}.json") for name in names]
    runs = [report for report in runs if report and report["models"]]
    audit = load("datasets/manifests/cad-v2/audit.json")
    near = load("results/audit/near_duplicates.json", {})
    check = (load("results/metrics/hatecheck-full-42-text.json") or
             load("results/metrics/hatecheck-development-42-text.json"))
    hx = load("results/metrics/hatexplain.json")
    threat = load("results/metrics/threat-civil-v1.json")
    full = load("results/metrics/full-42.json", {"models": {}})
    main_id = f"{main['profile']}-{main['seed']}"
    rows = [
        "# GuardChat AI implementation report",
        "",
        "See the [migration audit](MIGRATION.md) for the design decisions and the [README](README.md) for commands.",
        "",
        "## Dataset and graph audit",
        "",
        f"The ConvoKit release contains {audit['raw_rows']:,} records and {audit['eligible_threads']:,} eligible threads. "
        f"The source includes {audit['absent_parent_references']:,} absent parent references. "
        "All retained partitions are thread-disjoint, with one survivor per normalized redacted duplicate key.",
        "",
        "| Partition | Eligible | Positives | Prior text available | No incoming edge | Two-hop reachability total |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split, categories in audit["eligible_categories"].items():
        graph = audit["graph"][split]
        rows.append(f"| {split} | {sum(categories.values()):,} | {categories['IdentityDirectedAbuse']:,} | "
                    f"{graph['targets_with_prior_text']:,} | {graph['isolated_targets']:,} | "
                    f"{graph['reachable_within_two_hops']:,} |")
    if near:
        rows.extend(["", f"The word-trigram Jaccard audit at {near['threshold']:.2f} found "
                     f"{sum(near['near_pairs'].values())} cross-partition pairs among "
                     f"{near['covered_messages']:,} covered messages. Short messages and low-overlap paraphrases "
                     "are outside its scope. The paired source IDs are in the "
                     "[separate audit](results/audit/near_duplicates.json)."])
    rows.extend(["", "## CAD held-out measurements", "",
                 "AP is average precision. FPR is false-positive rate. Latencies use warm batch-one inference.",
                 "",
                 "| Run | Model | Test N | Macro F1 | AP | Positive recall | FPR | p95 ms |",
                 "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for report in runs:
        run_id = f"{report['profile']}-{report['seed']}"
        for name, label in CORE.items():
            if name not in report["models"]:
                continue
            m = report["models"][name]
            rows.append(f"| {run_id} | {label} | {m['n']:,} | {m['f1_macro']:.3f} | "
                        f"{m['pr_auc_average_precision']:.3f} | {m['recall']:.1%} | "
                        f"{m['false_positive_rate']:.1%} | {m['latency_ms_p95']:.1f} |")
    rows.extend(["", f"The largest complete comparison is `{main_id}`. Full seed 42 has "
                 f"{len(CORE.keys() & full['models'].keys())} of 5 core exports. Smoke and development are fixed subsets.",
                 "", "## Context, edge controls and errors", ""])
    paired = load(f"results/ablations/{main_id}_paired.json", {}).get("comparisons", {})
    if paired:
        rows.extend(["| Comparison | Macro F1 change | Paired 95% interval |", "| --- | ---: | ---: |"])
        for comparison, value in paired.items():
            lo, hi = value["interval_95"]
            rows.append(f"| {comparison.replace('_minus_', ' minus ')} | {value['macro_f1_delta']:+.3f} | {lo:+.3f} to {hi:+.3f} |")
        rows.append("")
    text = main["models"]["text"]
    cases = text["slices"]
    for key, label in (("primary/CounterSpeech", "Counter speech"), ("primary/Slur", "Non-hateful slurs"),
                       ("quotation_punctuation_proxy", "Quotation punctuation"),
                       ("annotation_context/PreviousContent", "Context requiring earlier content")):
        item = cases.get(key)
        if item:
            fp = item["false_positive_rate"]
            fn = item["false_negative_rate"]
            rows.append((f"- {label}, {item['n']} targets for text-only DistilBERT. "
                        + (f"FPR {fp:.1%}. " if fp is not None else "")
                        + (f"FNR {fn:.1%}." if fn is not None else "")).rstrip())
    rows.extend(["", "Scope limits include the low support of some slices, quotation punctuation as a proxy, "
                 "the absence of a dedicated CAD label for benign identity references, and a Reddit-to-live-chat domain shift.",
                 "", "## Independent evaluations", ""])
    if check:
        rows.append(f"- HateCheck text model from `{check['run']}` passed {check['overall']['accuracy']:.1%} "
                    f"of {check['overall']['n']:,} cases. Per-function results are in the metrics export.")
        for key, description in (("ident_neutral_nh", "neutral identity references"),
                                 ("ident_pos_nh", "positive identity references"),
                                 ("counter_quote_nh", "quoted counter speech"),
                                 ("counter_ref_nh", "counter speech by reference")):
            item = check["functionalities"][key]
            rows.append(f"  - {description.capitalize()}, {item['pass_rate']:.1%} pass rate on {item['n']} cases.")
    if hx:
        rows.append(f"- HateXplain used a separate three-class logistic regression model and reached "
                    f"{hx['test_report']['macro avg']['f1-score']:.3f} macro F1. Mean top-k rationale overlap was "
                    f"{hx['rationale_alignment']['mean_overlap']:.3f} on {hx['rationale_alignment']['eligible_test_rows']:,} posts.")
    if threat:
        test = threat["test"]
        rows.append(f"- The preserved and checksum-verified Civil Comments threat model was evaluated on {test['n']:,} "
                    f"messages with {test['precision']:.1%} precision and {test['recall']:.1%} recall.")
    rows.extend(["", "## Verification", "",
                 "- [Python tests](results/audit/tests.log) cover data integrity, causality, checkpoint resume, API privacy and inference.",
                 "- [Experiment integrity check](results/audit/check-experiments.log) recomputes held-out scores against the frozen manifest.",
                 "- [Browser validation](results/audit/browser.log) covers the moderation workflow at desktop and mobile sizes.",
                 "- [Artifact layout and package checks](results/audit/artifact-check.log) render the paper and presentation and verify DOCX dynamic page fields.",
                 "", "## Outstanding dependencies", "",
                 "- Jigsaw requires authorized competition access and the Kaggle CLI.",
                 "- The independent implementation must confirm the manifest hashes and supply its predictions for a paired comparison.",
                 "- The HateXplain and Civil Comments classifiers use dedicated label sets. Broader toxicity and benign identity categories need additional evaluation.",
                 "- A single full-profile seed cannot estimate between-seed variance.",
                 ""])
    (ROOT / "IMPLEMENTATION_REPORT.md").write_text("\n".join(rows), encoding="utf-8")


if __name__ == "__main__":
    build()
