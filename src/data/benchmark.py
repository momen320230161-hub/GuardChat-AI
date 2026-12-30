"""Freeze and verify the shared CAD protocol before any model training."""
import argparse
import json

from src.data.acquire import MANIFEST, RAW
from src.data.cad import PRIMARY, SPLITS, load_cad, select_targets
from src.graphs.causal import Conversations, RELATIONS, diagnostics
from src.security.integrity import ROOT, digest, verify, write_json

BENCHMARK = ROOT / "datasets/manifests/cad-v2"


def freeze():
    inventory = json.loads(MANIFEST.read_text(encoding="utf-8"))["cad"]
    archive = inventory["files"]["contextual-abuse.zip"]["sha256"]
    verify(RAW / "cad", {"contextual-abuse.zip": archive})
    records, audit = load_cad(include_exclusions=True)
    conversations = Conversations(records)
    profile_config = json.loads((ROOT / "configs/profiles.json").read_text(encoding="utf-8"))
    graphs = {row.id: conversations.prefix(row, 8) for row in records}
    payload = {
        "protocol.json": {
            "revision": inventory["version"], "source": inventory["sources"], "license": inventory["license"],
            "archive_sha256": archive, "split_seed": 42, "model_seeds": [42, 43, 44],
            "positive": ["IdentityDirectedAbuse"], "negative": sorted(PRIMARY - {"IdentityDirectedAbuse"}),
            "split": "Official train/dev/test; dev is validation",
            "duplicate_policy": "NFKC, whitespace, contact redaction and casefold; retain one by test/dev/train then source ID",
            "context": "Max eight retained, strictly earlier same-thread targets; observed ancestors first",
            "relations": RELATIONS, "profiles": profile_config,
            "checkpoint_metric": "Validation macro F1 then positive recall, followed by earliest epoch",
            "threshold_grid": [i / 20 for i in range(1, 20)], "validation_tuning_trials_per_family": 6,
        },
        "targets.json": [{"id": m.id, "annotation_id": m.annotation_id, "thread": m.thread,
                          "split": m.split, "label": m.label, "category": m.category}
                         for m in sorted(records, key=lambda item: item.id)],
        "context.json": {key: {"prior": [m.id for m in graph.nodes[:-1]], "edges": graph.edges}
                         for key, graph in sorted(graphs.items())},
        "profiles.json": {profile: {split: [m.id for m in subset[split]] for split in SPLITS}
                          for profile, config in profile_config.items()
                          for subset in [select_targets(records, config["limits"])]},
        "audit.json": dict(audit, graph={split: diagnostics(graphs[m.id] for m in records if m.split == split)
                                         for split in SPLITS}),
    }
    lock = BENCHMARK / "manifest.json"
    if lock.is_file():
        expected = json.loads(lock.read_text(encoding="utf-8"))
        verify(BENCHMARK, expected)
        for name, value in payload.items():
            if json.loads((BENCHMARK / name).read_text(encoding="utf-8")) != json.loads(json.dumps(value)):
                raise ValueError(f"Frozen protocol differs from regenerated {name}")
    else:
        for name, value in payload.items():
            write_json(BENCHMARK / name, value)
        write_json(lock, {name: digest(BENCHMARK / name) for name in payload})
    return digest(lock)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(freeze())
