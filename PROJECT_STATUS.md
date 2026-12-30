# Project status

## Current objective

Add a matched ModernBERT model family and an independently implemented, three-layer ConversationALD-style GAT adaptation to the frozen GuardChat CAD benchmark, while preserving all existing DistilBERT results.

## Verified baseline

- Existing DistilBERT run: `full-42`, 5,221 identical CAD test targets.
- Frozen benchmark SHA-256: `2a5ed6a9fada6b45666ba39a195ed9bcfbfb138f96709f4964f116ca8034e496`.
- Existing scores remain in `results/metrics/full-42.json`; the new family writes to `full-modern-42`.
- ConversationALD reference code was inspected at commit `3028f124780b8f66cde1140194b91345548bba68`.
- Reference constraints and non-equivalence are recorded in [research/ConversationALD-reference.md](research/ConversationALD-reference.md).

## Implementation state

- Added a selectable ModernBERT model family, isolated run/checkpoint/export names, and the GAT architecture and causal-edge controls.
- Updated notebook, application model discovery, startup run validation, and paired/repeated evaluation support.
- ModernBERT smoke training completed for TF-IDF, text, sequence, GraphSAGE, R-GCN, GAT, and two GAT edge controls. All eight exports cover the same 110 smoke test targets; this subset has only 10 positives and is not a benchmark conclusion. The run manifest records the measured metrics.
- Exported GAT inference and final-layer attention diagnostics work through both `Predictor` and the FastAPI endpoint; the 500-replicate paired conversation bootstrap and `scripts/check_experiments.py` both pass.
- The smoke GAT-minus-ModernBERT-text macro-F1 delta was -0.0063 (95% interval -0.0914 to +0.0520). Its GAT edge-control intervals come from only 110 targets and must not be interpreted as research evidence.
- The initial smoke attempt hit a full C: volume while writing its large optimizer checkpoint. The incomplete file was removed; the successful retry used the existing D: checkpoint volume.
- The full 5,221-target ModernBERT run has not been trained. Do not report smoke metrics as its result.

## Acceptance criteria

1. The original `full-42` metrics, predictions, and model artifacts remain unchanged.
2. ModernBERT text, sequence, GraphSAGE, R-GCN, and GAT models use the frozen full profile and identical test IDs, labels, and validation-only model/threshold selection.
3. GAT/relation ablations use the same data and split, and remain labeled as GuardChat adaptations.
4. All exported predictions match the shared scorer and pass `python -m scripts.check_experiments`.
5. Rebuilt notebook, paper, presentation, and implementation report reflect only measured runs.
