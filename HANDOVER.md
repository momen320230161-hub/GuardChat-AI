# Handover

## Safe next steps

1. Full `full-modern-42` training and GAT edge controls completed. Eight exports cover the identical 5,221 test targets; `scripts/check_experiments.py` passes.
2. The 500-replicate, 342-conversation paired bootstrap is in `results/ablations/full-modern-42_paired.json`. The GAT-minus-text and GAT edge-control intervals all include zero.
3. Regenerate the paper, presentation, figures, and implementation report using the updated builders, then run `scripts/check_artifacts.py` and the test suite.
4. Keep model/checkpoint files on D:. Full-run metrics and paired results are committed in-repository; weights remain local and are intentionally not committed.
5. Consider more full-profile seeds and independent prediction exchange before making claims about between-seed stability or external replication.

## Important constraints

- Do not write ModernBERT outputs into `full-42`; the new run is `full-modern-42`.
- Do not compare ConversationALD paper scores directly with GuardChat scores or describe this as an exact reproduction.
- The upstream reference repository has no `LICENSE` file and does not provide its required reconstructed conversations or model weights. Do not copy its code.
- Jigsaw still requires authorized Kaggle access.
- The C: volume filled during an initial 2.36-GB epoch checkpoint write. Store checkpoints and exported ModernBERT artifacts on D: using `GUARDCHAT_MODEL_ROOT`. The API can load the ModernBERT run from D: while retaining the original baseline models from the repository.
