import argparse
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import json
import logging
import os
import platform
import random
from time import perf_counter

import numpy as np
import sklearn
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import torch
from safetensors.torch import save_file
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.data.acquire import MANIFEST, RAW, acquire
from src.data.benchmark import freeze
from src.data.cad import SPLITS, load_cad, select_targets
from src.evaluation.metrics import group_interval, slices, summarize, threshold_for
from src.graphs.causal import Conversations, diagnostics
from src.models.architectures import (
    ENCODER_ID, ENCODER_REV, MODERN_ENCODER_ID, MODERN_ENCODER_REV, MODEL_NAMES,
    GraphClassifier, encode, graph_tensors, pack_text, text_logits,
)
from src.models.paths import MODEL_ROOT, existing_model_directory
from src.security.integrity import ROOT, digest, file_manifest, opaque, verify, write_json

LOG = logging.getLogger("guardchat")
ENCODERS = {
    "distilbert": (ENCODER_ID, ENCODER_REV, existing_model_directory("encoder")),
    "modernbert": (MODERN_ENCODER_ID, MODERN_ENCODER_REV, existing_model_directory("encoder-modernbert")),
}


def batches(items, count):
    for start in range(0, len(items), count):
        yield items[start:start + count]


def resolve_encoder(family):
    encoder_id, revision, encoder_path = ENCODERS[family]
    required = ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors")
    if all((encoder_path / name).is_file() for name in required):
        return encoder_path
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(encoder_id, revision=revision, local_dir=encoder_path,
                                  allow_patterns=[*required, "LICENSE"]))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(8, os.cpu_count() or 1))


def embedding_cache(encoder_path, tokenizer, graphs, config, dataset_hash, device):
    unique = {m.id: m.text for graph in graphs for m in graph.nodes}
    encoder_hash = digest(encoder_path / "model.safetensors")
    pooling = "cls" if config.get("family") == "modernbert" else "mean"
    pooling_key = "cls-v1" if pooling == "cls" else "mean-v1"
    key = opaque(repr((pooling_key, dataset_hash, file_manifest(encoder_path), config["max_length"], str(device), sorted(unique.items()))))
    folder = ROOT / "datasets/processed/embeddings"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{key}.pt"
    info_path = path.with_suffix(".json")
    if path.exists() and info_path.exists():
        metadata = json.loads(info_path.read_text(encoding="utf-8"))
        verify(folder, {path.name: metadata["sha256"]})
        matrix = torch.load(path, weights_only=True)
        return dict(zip(sorted(unique), matrix)), metadata["encoder_parameters"]
    ordered = sorted(unique)
    encoder = AutoModel.from_pretrained(encoder_path, local_files_only=True, use_safetensors=True).to(device).eval()
    size = sum(p.numel() for p in encoder.parameters())
    embedding_batch = 2 if config.get("family") == "modernbert" else max(8, config["batch"] * 2)
    chunks = [encode(encoder, tokenizer, [unique[key] for key in group], device, config["max_length"])
              for group in batches(ordered, embedding_batch)]
    matrix = torch.cat(chunks)
    temp = path.with_suffix(".partial")
    torch.save(matrix, temp)
    temp.replace(path)
    indices = {key: i for i, key in enumerate(ordered)}
    write_json(info_path, {
        "sha256": digest(path), "dataset": dataset_hash, "encoder_sha256": encoder_hash,
        "pooling": "CLS" if pooling == "cls" else "attention-mask mean",
        "max_length": config["max_length"], "encoder_parameters": size,
    })
    return {key: matrix[indices[key]] for key in unique}, size


def fit_neural(model, kind, data, forward, config, checkpoint, resume, device, fingerprint):
    targets = [g.nodes[-1].label for g in data["train"]]
    positives = sum(targets)
    weight = (len(targets) - positives) / positives if config["weighted"] else 1
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device))
    is_text = kind in {"text", "sequence"}
    if is_text:
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        effective_batch = config["batch"] * config["accumulate"]
        steps = ((len(targets) + effective_batch - 1) // effective_batch) * config["epochs"]
        scheduler = get_linear_schedule_with_warmup(optimizer, round(steps * 0.06), steps)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        scheduler = None
    use_amp = device.type == "cuda" and config.get("amp", True) and is_text
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, best_score, stale, start_epoch, elapsed = None, (-1, -1), 0, 0, 0
    if resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["fingerprint"] != fingerprint:
            raise ValueError("Checkpoint provenance differs from this run")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        best, best_score, stale = state["best"], state["best_score"], state["stale"]
        start_epoch, elapsed = state["epoch"], state["elapsed"]
        torch.set_rng_state(state["torch_rng"])
        if use_amp and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
    start = perf_counter()
    for epoch in range(start_epoch, config["epochs"]):
        if stale >= config.get("patience", 5):
            break
        model.train()
        order = list(data["train"])
        random.Random(config["seed"] + epoch).shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        groups = list(batches(order, config["batch"]))
        accumulate = config["accumulate"]
        for step, group in enumerate(groups):
            y = torch.tensor([g.nodes[-1].label for g in group], device=device, dtype=torch.float32)
            current_window = groups[(step // accumulate) * accumulate:(step // accumulate + 1) * accumulate]
            denominator = sum(len(minibatch) for minibatch in current_window)
            with torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext():
                loss = criterion(forward(model, group), y) * len(group) / denominator
            scaler.scale(loss).backward()
            if (step + 1) % accumulate == 0 or step + 1 == len(groups):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                scaler.step(optimizer)
                previous_scale = scaler.get_scale()
                scaler.update()
                if scheduler is not None and scaler.get_scale() >= previous_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        validation = predict(model, forward, data["dev"], config["batch"])
        truth = [g.nodes[-1].label for g in data["dev"]]
        threshold = threshold_for(truth, validation)
        validation_metrics = summarize(truth, validation, threshold)
        score = (validation_metrics["f1_macro"], validation_metrics["recall"])
        if score > best_score:
            best_score, stale = score, 0
            best = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
        LOG.info("%s epoch %s/%s validation macro F1 %.4f", kind, epoch + 1, config["epochs"], score[0])
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        temp = checkpoint.with_suffix(".partial")
        try:
            torch.save({"model": model.state_dict(), "best": best, "best_score": best_score,
                        "stale": stale, "epoch": epoch + 1, "elapsed": elapsed + perf_counter() - start,
                        "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                        "scheduler": scheduler.state_dict() if scheduler is not None else None,
                        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state() if use_amp else None,
                        "fingerprint": fingerprint}, temp)
            temp.replace(checkpoint)
        finally:
            temp.unlink(missing_ok=True)
    model.load_state_dict(best)
    return elapsed + perf_counter() - start


@torch.inference_mode()
def predict(model, forward, graphs, batch):
    model.eval()
    return torch.cat([forward(model, group).float().sigmoid().cpu() for group in batches(graphs, batch)]).numpy()


def variants(ablate, family):
    if family == "distilbert":
        yield from ((name, name, {}) for name in ("tfidf", "text", "sequence", "sage", "rgcn"))
    else:
        yield "tfidf", "tfidf", {}
        yield "modern_text", "text", {}
        yield "modern_sequence", "sequence", {}
        yield "modern_sage", "sage", {}
        yield "modern_rgcn", "rgcn", {}
        yield "modern_gat", "gat", {}
    if ablate:
        prefix = "modern_" if family == "modernbert" else ""
        yield f"{prefix}sage_self", "sage", {"edge_mode": "empty"}
        yield f"{prefix}sage_temporal", "sage", {"edge_mode": "temporal"}
        yield f"{prefix}rgcn_structure", "rgcn", {"structural": True}
        yield f"{prefix}sage_unweighted", "sage", {"weighted": False}
        yield f"{prefix}sequence_short", "sequence", {"window": 2}
        if family == "modernbert":
            yield "modern_gat_self", "gat", {"edge_mode": "empty"}
            yield "modern_gat_reply", "gat", {"edge_mode": "reply"}


def run(profile="smoke", seed=42, resume=False, ablate=False, device="auto", batch=None, epochs=None, only=None,
        checkpoint_dir=None, family="distilbert"):
    if family not in ENCODERS:
        raise ValueError(f"Unsupported encoder family: {family}")
    set_seed(seed)
    settings = json.loads((ROOT / "configs/profiles.json").read_text(encoding="utf-8"))[profile]
    settings.update(seed=seed, amp=True, weighted=True, structural=False, edge_mode="real")
    if family == "modernbert":
        settings.update(family=family, batch=1, accumulate=16, heads=8, gat_dropout=0.4)
    if batch:
        settings["batch"] = batch
    if epochs:
        settings["epochs"] = epochs
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
    LOG.info("Profile %s seed %s device %s", profile, seed, device)
    inventory = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else acquire(offline=True)
    cad_files = {name: info["sha256"] for name, info in inventory["cad"]["files"].items()}
    if not cad_files:
        raise FileNotFoundError("Acquire CAD with python -m src.data.acquire")
    verify(RAW / "cad", cad_files)
    data_hash = next(iter(cad_files.values()))
    benchmark_hash = freeze()
    messages, _ = load_cad()
    targets = select_targets(messages, settings["limits"])
    conversations = Conversations(messages)
    standard_graphs = {split: [conversations.prefix(t, settings["window"]) for t in targets[split]] for split in SPLITS}
    split_counts = {split: dict(Counter(str(m.label) for m in targets[split])) for split in SPLITS}
    run_name = f"{profile}-{seed}" if family == "distilbert" else f"{profile}-modern-{seed}"
    metrics_path = ROOT / f"results/metrics/{run_name}.json"
    run_assets = MODEL_ROOT / run_name
    checkpoint_root = (Path(checkpoint_dir) if checkpoint_dir is not None else ROOT / "checkpoints") / run_name
    encoder_id, encoder_revision, _ = ENCODERS[family]
    run_signature = (opaque(repr((settings, benchmark_hash, str(device), torch.__version__, sklearn.__version__)))
                     if family == "distilbert" else
                     opaque(repr((settings, benchmark_hash, encoder_id, encoder_revision,
                                  str(device), torch.__version__, sklearn.__version__))))
    report = {
        "profile": profile, "seed": seed, "family": family, "encoder": encoder_id,
        "encoder_revision": encoder_revision, "configuration": settings, "run_signature": run_signature,
        "dataset_sha256": data_hash, "benchmark_sha256": benchmark_hash, "target_counts": split_counts, "device": str(device),
        "hardware": torch.cuda.get_device_name() if device.type == "cuda" else platform.processor(),
        "software": {"python": platform.python_version(), "torch": torch.__version__, "sklearn": sklearn.__version__},
        "models": {}, "graph_diagnostics": {split: diagnostics(standard_graphs[split]) for split in SPLITS},
    }
    if metrics_path.exists():
        previous = json.loads(metrics_path.read_text(encoding="utf-8"))
        if previous["run_signature"] == run_signature:
            report["models"] = previous["models"]
        elif only:
            raise ValueError("A partial run requires the same configuration as the existing run")
    tokenizer = encoder_path = embeddings = None
    text_checkpoint = run_assets / ("modern_text" if family == "modernbert" else "text")
    encoder_path = ENCODERS[family][2]
    for name, kind, overrides in variants(ablate, family):
        if only and name not in only:
            continue
        config = {**settings, **overrides}
        if kind in {"sage", "rgcn", "gat"}:
            config["epochs"] = settings["graph_epochs"]
            config["batch"] = 32
            config["accumulate"] = 1
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        set_seed(seed)
        data = standard_graphs if config["window"] == settings["window"] else {
            split: [conversations.prefix(t, config["window"]) for t in targets[split]] for split in SPLITS}
        output = run_assets / name
        output.mkdir(parents=True, exist_ok=True)
        (output / "manifest.json").unlink(missing_ok=True)
        start = perf_counter()
        y_train = [m.label for m in targets["train"]]
        encoder_parameters = 0
        if kind == "tfidf":
            features = [TfidfVectorizer(analyzer=analyzer, ngram_range=grams, sublinear_tf=True, min_df=2,
                                        max_features=80000)
                        for analyzer, grams in (("word", (1, 2)), ("char", (3, 5)))]
            texts = [m.text for m in targets["train"]]
            fit = hstack([vectorizer.fit_transform(texts) for vectorizer in features], format="csr")
            model = LogisticRegression(class_weight="balanced", C=1, solver="liblinear",
                                       random_state=seed, max_iter=800).fit(fit, y_train)
            def infer(gs):
                texts = [g.nodes[-1].text for g in gs]
                features_matrix = hstack([v.transform(texts) for v in features], format="csr")
                return model.predict_proba(features_matrix)[:, 1]
            train_time = perf_counter() - start
            parameters = int(model.coef_.size + model.intercept_.size)
            write_json(output / "linear.json", {
                "features": [{"analyzer": v.analyzer, "ngram_range": v.ngram_range,
                              "vocabulary": {word: int(index) for word, index in v.vocabulary_.items()},
                              "idf": v.idf_.tolist()} for v in features],
                "coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
            })
        else:
            if tokenizer is None:
                encoder_path = resolve_encoder(family)
                tokenizer = AutoTokenizer.from_pretrained(encoder_path, local_files_only=True)
            if kind in {"text", "sequence"}:
                kwargs = {"attn_implementation": "sdpa"} if family == "modernbert" else {}
                model = AutoModelForSequenceClassification.from_pretrained(
                    encoder_path, num_labels=1, local_files_only=True, use_safetensors=True,
                    **kwargs).to(device)
                if family == "modernbert":
                    model.gradient_checkpointing_enable()
                def forward(model, group):
                    return text_logits(model, pack_text(tokenizer, group, config["max_length"], kind == "sequence", config["context_length"]).to(device))
            else:
                if embeddings is None:
                    meta = json.loads((text_checkpoint / "model.json").read_text(encoding="utf-8"))
                    if meta["run_signature"] != run_signature:
                        raise ValueError("Graph features require the matching text-only checkpoint")
                    verify(text_checkpoint, json.loads((text_checkpoint / "manifest.json").read_text(encoding="utf-8"))["files"])
                    text_tokenizer = AutoTokenizer.from_pretrained(text_checkpoint, local_files_only=True)
                    embeddings, encoder_parameters = embedding_cache(
                        text_checkpoint, text_tokenizer, [g for split in SPLITS for g in standard_graphs[split]],
                        {**config, "family": family}, data_hash, device)
                    report["embedding_encoder_parameters"] = encoder_parameters
                else:
                    encoder_parameters = report["embedding_encoder_parameters"]
                model = GraphClassifier(kind, len(next(iter(embeddings.values()))), config["hidden"],
                                        config["structural"], config.get("heads", 8),
                                        config.get("gat_dropout", 0.4)).to(device)
                def forward(model, group):
                    edge_mode = "dedup" if kind in {"sage", "gat"} and config["edge_mode"] == "real" else config["edge_mode"]
                    return model(*graph_tensors(group, embeddings, device, edge_mode))
            feature_path = text_checkpoint if kind in {"sage", "rgcn", "gat"} else encoder_path
            fingerprint = opaque(repr((config, name, run_signature, file_manifest(feature_path))))
            train_time = fit_neural(model, kind, data, forward, config, checkpoint_root / f"{name}.pt",
                                    resume, device, fingerprint)
            parameters = sum(p.numel() for p in model.parameters())
            infer = lambda gs: predict(model, forward, gs, config["batch"])
            if kind in {"text", "sequence"}:
                model.save_pretrained(output, safe_serialization=True)
                tokenizer.save_pretrained(output)
            else:
                save_file({key: value.cpu().contiguous() for key, value in model.state_dict().items()},
                          output / "graph.safetensors")
        truth = {split: [m.label for m in targets[split]] for split in SPLITS}
        validation = infer(data["dev"])
        threshold = threshold_for(truth["dev"], validation)
        scores = infer(data["test"])
        provenance = {"kind": kind, "variant": name, "profile": profile, "seed": seed, "threshold": threshold,
                      "config": config, "dataset_sha256": data_hash, "run_signature": run_signature,
                      "benchmark_sha256": benchmark_hash,
                      **({"encoder": encoder_id, "encoder_revision": encoder_revision,
                          "encoder_files": file_manifest(text_checkpoint if kind in {"sage", "rgcn", "gat"} else encoder_path)} if kind != "tfidf" else {})}
        write_json(output / "model.json", provenance)
        write_json(output / "manifest.json", {"files": file_manifest(output)})
        # Measure the exported online path, including graph encoder work, after one warmup.
        from src.models.inference import Predictor
        online = Predictor(output, device)
        online.score(data["test"][0])
        latency = []
        for graph in data["test"][:min(20, len(data["test"]))]:
            clock = perf_counter()
            online.score(conversations.prefix(graph.nodes[-1], config["window"]))
            latency.append((perf_counter() - clock) * 1000)
        summary = summarize(truth["test"], scores, threshold)
        validation_summary = summarize(truth["dev"], validation, threshold)
        summary.update(validation_macro_f1=validation_summary["f1_macro"],
                       validation_recall=validation_summary["recall"],
                       macro_f1_cluster_bootstrap_95=group_interval(targets["test"], scores, threshold, seed),
                       latency_ms_median=float(np.median(latency)), latency_ms_p95=float(np.percentile(latency, 95)),
                       latency_samples=len(latency), trainable_parameters=parameters,
                       total_parameters=parameters + encoder_parameters, training_seconds=train_time,
                       end_to_end_model_seconds=perf_counter() - start,
                       slices=slices(targets["test"], scores, threshold))
        contextual = [i for i, graph in enumerate(standard_graphs["test"]) if len(graph.nodes) > 1]
        if contextual:
            summary["contextual_subset"] = summarize(np.asarray(truth["test"])[contextual], scores[contextual], threshold)
        if device.type == "cuda":
            summary["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated(device)
        if name == "tfidf":
            from src.explainability.occlusion import cad_rationale_alignment
            alignment = [cad_rationale_alignment(graph.nodes[-1].rationale, online.explain(graph))
                         for graph in data["test"][:100] if graph.nodes[-1].rationale]
            aligned = [item for item in alignment if item is not None]
            summary["rationale"] = {"attempted": len(alignment), "matched": len(aligned),
                                    "mean_top_k_overlap": float(np.mean(aligned)) if aligned else None}
        report["models"][name] = summary
        write_json(ROOT / f"results/predictions/{run_name}/{name}.json",
                   [{"target": m.id, "thread": m.thread, "split": "test", "model": name, "seed": seed,
                     "label": m.label, "score": float(score), "threshold": threshold,
                     "prediction": int(score >= threshold), "run_signature": run_signature,
                     "benchmark_sha256": benchmark_hash} for m, score in zip(targets["test"], scores)])
        write_json(metrics_path, report)
        LOG.info("%s test macro F1 %.4f average precision %.4f", name, summary["f1_macro"], summary["pr_auc_average_precision"])
        del online, model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    ablations = {name: value for name, value in report["models"].items() if name not in MODEL_NAMES}
    if ablations:
        write_json(ROOT / f"results/ablations/{run_name}.json", ablations)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description="Run controlled CAD experiments")
    parser.add_argument("--profile", choices=["smoke", "development", "full"], default="smoke")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--family", choices=sorted(ENCODERS), default="distilbert")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--checkpoint-dir", type=Path, help="Root for training resume states, organized by run ID")
    run(**vars(parser.parse_args()))
