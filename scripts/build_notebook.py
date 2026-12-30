"""Build the consolidated research notebook from reproducible source."""
from pathlib import Path
from textwrap import dedent

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = [nbf.v4.new_markdown_cell(dedent("""
# GuardChat AI
## Context-aware hate speech detection using transformers and graph neural networks

This experiment tests whether observed conversation structure improves detection of CAD
identity-directed abuse. The same frozen message IDs, gold labels and split membership govern
all model branches. DistilBERT is the original baseline family; ModernBERT adds matched text,
sequence and graph models, including a three-layer ConversationALD-style GAT adaptation.
The primary endpoint is binary macro F1. CAD labels reflect the dataset annotation protocol
and should support human review of message content.

The default notebook audits the corpus, reads exported measurements and exercises live model
inference. Set `GUARDCHAT_NOTEBOOK_TRAIN=1` before opening the kernel to retrain the selected
profile. The smoke profile checks the pipeline on a fixed subset. The full profile uses every
eligible target. Set `GUARDCHAT_OFFLINE=0` if data acquisition requires internet access.

Sources: Vidgen et al. ([CAD paper](https://aclanthology.org/2021.naacl-main.182/)),
[Cornell ConvoKit](https://convokit.cornell.edu/documentation/cad.html), and R?ttger et al.
([HateCheck paper](https://aclanthology.org/2021.acl-long.4/)).
""").strip())]


def section(title, explanation, code):
    prelude = f"display(Markdown({('## ' + title + chr(10)*2 + explanation)!r}))"
    if len(cells) == 1:
        prelude = "from IPython.display import Markdown, display\n" + prelude
    cells.append(nbf.v4.new_code_cell(prelude + "\n" + dedent(code).strip()))


section("1. Environment", "Hardware and seeds govern the training profile. CUDA enables mixed precision for the transformer branches.", """
    from pathlib import Path
    from collections import Counter
    import json
    import os
    import sys
    import time

    ROOT = next(path for path in (Path.cwd(), *Path.cwd().parents)
                if (path / "configs/profiles.json").is_file())
    sys.path.insert(0, str(ROOT))
    import pandas as pd
    import torch
    from src.training.run import run, set_seed
    from src.models.architectures import MODEL_NAMES

    PROFILE = os.getenv("GUARDCHAT_PROFILE", "smoke")
    SEED = int(os.getenv("GUARDCHAT_SEED", "42"))
    FAMILY = os.getenv("GUARDCHAT_FAMILY", "distilbert")
    RUN_ID = f"{PROFILE}-{SEED}" if FAMILY == "distilbert" else f"{PROFILE}-modern-{SEED}"
    NAMES = {"tfidf": "tfidf", "text": "text" if FAMILY == "distilbert" else "modern_text",
             "sequence": "sequence" if FAMILY == "distilbert" else "modern_sequence",
             "sage": "sage" if FAMILY == "distilbert" else "modern_sage",
             "rgcn": "rgcn" if FAMILY == "distilbert" else "modern_rgcn", "gat": "modern_gat"}
    TRAIN = os.getenv("GUARDCHAT_NOTEBOOK_TRAIN") == "1"
    DEVICE = os.getenv("GUARDCHAT_DEVICE", "auto")
    options = json.loads((ROOT / "configs/profiles.json").read_text())[PROFILE]
    set_seed(SEED)
    display({"profile": PROFILE, "seed": SEED, "logical_cpus": os.cpu_count(),
             "torch": torch.__version__, "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
             "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2) if torch.cuda.is_available() else None})
""")
section("2. Acquisition and provenance", "Source inventories track licensing, revisions and SHA-256 digests. Jigsaw requires competition authorization.", """
    from src.data.acquire import acquire, RAW
    from src.security.integrity import verify

    inventory = acquire(offline=os.getenv("GUARDCHAT_OFFLINE", "1") != "0")
    for name, source in inventory.items():
        verify(RAW / name, {key: item["sha256"] for key, item in source["files"].items()})
    display(pd.DataFrame([{"corpus": name, "status": source["status"], "revision": source["version"]}
                          for name, source in inventory.items()]))
""")
section("3. Schema and exploratory analysis", "The six CAD primary labels remain visible for audit. CAD identity-directed abuse defines the binary positive class.", """
    from src.data.cad import load_cad, SPLITS, select_targets

    records, audit = load_cad()
    display(pd.DataFrame(audit["eligible_categories"]).fillna(0).astype(int))
    display({key: audit[key] for key in ("raw_rows", "absent_parent_references",
             "equal_timestamp_parent_references", "missing_speaker_rows")})
""")
section("4. Frozen eligibility and splits", "The benchmark retains official thread-disjoint partitions. One normalized and redacted duplicate survives with test, validation, then training priority.", """
    from src.data.benchmark import freeze, BENCHMARK

    benchmark_hash = freeze()
    targets = select_targets(records, options["limits"])
    memberships = json.loads((BENCHMARK / "profiles.json").read_text())[PROFILE]
    assert all([m.id for m in targets[split]] == memberships[split] for split in SPLITS)
    display(pd.DataFrame({split: Counter(m.label for m in targets[split]) for split in SPLITS}))
    print(benchmark_hash)
""")
section("5. TF-IDF baseline", "The baseline uses word and character TF-IDF with class-weighted logistic regression. Its decision threshold is selected on validation data.", """
    def train_models(*names):
        if TRAIN:
            run(PROFILE, SEED, resume=True, ablate=True, device=DEVICE, only=names, family=FAMILY)

    def load_metrics():
        path = ROOT / "results/metrics" / f"{RUN_ID}.json"
        return json.loads(path.read_text(encoding="utf-8"))["models"] if path.exists() else {}

    train_models(NAMES["tfidf"])
    display({k: load_metrics().get(NAMES["tfidf"], {}).get(k) for k in ("n", "f1_macro", "threshold")})
""")
section("6. Text transformer", "The selected DistilBERT or ModernBERT encoder is fine-tuned on the current message. Its validation-selected checkpoint supplies the frozen encoder for graph models.", """
    train_models(NAMES["text"])
    display({k: load_metrics().get(NAMES["text"], {}).get(k) for k in ("validation_macro_f1", "training_seconds", "total_parameters")})
""")
section("7. Sequential transformer", "The sequential model reserves a target token budget and uses the same causal prior-message set as graph classifiers. Context consumes the remaining budget.", """
    train_models(NAMES["sequence"])
    display({k: load_metrics().get(NAMES["sequence"], {}).get(k) for k in ("validation_macro_f1", "threshold", "latency_ms_p95")})
""")
section("8. Conversation graphs", "Each prefix uses observed ancestors first and up to eight strictly earlier messages within the same split and thread. A directed edge represents temporal adjacency, a reply, or a same-speaker relation.", """
    from src.graphs.causal import Conversations, RELATIONS, diagnostics

    conversations = Conversations(records)
    graphs = [conversations.prefix(row, options["window"]) for row in targets["test"]]
    display(diagnostics(graphs))
    example = max(graphs, key=lambda graph: len(graph.nodes))
    display(pd.DataFrame([(example.nodes[a].id, example.nodes[b].id, RELATIONS[r])
                          for a, b, r in example.edges], columns=["source", "destination", "relation"]))
""")
section("9. Frozen embeddings and GNNs", "GraphSAGE and R-GCN use frozen message embeddings; ModernBERT uses CLS vectors and DistilBERT uses attention-mask means. The three-layer GAT uses eight heads in its first two layers, one final head, target-text fusion, and validation-selected checkpoints. Controls retain the same targets and node features.", """
    graph_names = (NAMES["sage"], NAMES["rgcn"], NAMES["gat"])
    ablation_names = (["modern_sage_self", "modern_sage_temporal", "modern_gat_self", "modern_gat_reply"]
                      if FAMILY == "modernbert" else ["sage_self"])
    train_models(*graph_names, *ablation_names)
    display({name: load_metrics().get(name, {}).get("total_parameters") for name in graph_names})
""")
section("10. Evaluation and ablations", "Compare models on identical target labels. A conversation-level paired bootstrap captures uncertainty conditional on the trained checkpoints.", """
    from src.evaluation.shared import score
    from src.evaluation.paired import paired_comparison

    measured = load_metrics()
    for model, metric in measured.items():
        verified = score(ROOT / "results/predictions" / RUN_ID / f"{model}.json", PROFILE)
        assert metric["f1_macro"] == verified["f1_macro"]
    if measured:
        columns = ["n", "f1_macro", "f1_micro", "balanced_accuracy", "pr_auc_average_precision",
                   "roc_auc", "false_positive_rate", "false_negative_rate", "latency_ms_p95"]
        display(pd.DataFrame(measured).T[columns])
    if len(set(measured) & MODEL_NAMES.keys()) >= 2:
        paired = paired_comparison(RUN_ID)
        display(pd.DataFrame(paired["comparisons"]).T)
""")
section("11. Errors, explainability and privacy", "Audit counter speech, non-hateful slurs, quotation proxies and context requirements with their support counts. Occlusion and relation deletion measure sensitivity. Request content stays local and raw private conversations are not logged by the app.", """
    model = max((name for name in measured if name in MODEL_NAMES),
                key=lambda name: measured[name]["validation_macro_f1"], default=None)
    if model:
        subsets = measured[model]["slices"]
        focus = {key: value for key, value in subsets.items()
                 if key.startswith(("primary/", "annotation_context/")) or "quotation" in key}
        display(pd.DataFrame(focus).T)
    hatecheck = ROOT / "results/metrics" / f"hatecheck-{RUN_ID}-{NAMES['text']}.json"
    if hatecheck.exists():
        external = json.loads(hatecheck.read_text(encoding="utf-8"))
        display(pd.DataFrame(external["functionalities"]).T)
""")
section("12. Exports and inference", "Exports bind tokenizer and weights to run provenance. The API verifies artifacts and uses request-scoped context for human review.", """
    from fastapi.testclient import TestClient

    os.environ["GUARDCHAT_RUN"] = RUN_ID
    from backend.main import app
    client = TestClient(app, base_url="http://localhost")
    ready = [name for name in MODEL_NAMES if name in measured]
    response = client.post("/api/analyze", json={
        "turns": [{"id": "one", "speaker": "A", "text": "Everyone can join the group."},
                  {"id": "two", "speaker": "B", "text": "I agree with the policy.", "reply_to": "one"}],
        "models": ready, "explain_model": model,
    })
    response.raise_for_status()
    result = response.json()
    assert len(result["predictions"]) == len(ready), result["unavailable"]
    display(pd.DataFrame(result["predictions"]))
    display(result["graph"])
    display(result["content"])
    display(result["threat"])
""")

notebook = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {
    "display_name": "Python 3", "language": "python", "name": "python3"}})
nbf.validate(notebook)
nbf.write(notebook, ROOT / "notebooks/GuardChat_Research.ipynb")
