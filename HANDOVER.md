# Handover

## Safe next steps

1. The ModernBERT smoke profile and GAT edge controls have completed. The paired smoke comparison and experiment integrity checks pass.
2. Set `$env:GUARDCHAT_MODEL_ROOT = 'D:\GuardChat-v2-20261230\models'`, then train with `python -m src.training.run --profile full --seed 42 --family modernbert --resume --device auto --checkpoint-dir D:\GuardChat-v2-20261230\checkpoints`.
3. Run the GAT edge-free and reply-only controls with the same run ID and configuration; resume from the exported ModernBERT text checkpoint.
4. Recompute paired comparisons, validate all prediction exports, then rebuild the research artifacts.
5. Update `results/run_manifest.json`, `PROJECT_STATUS.md`, this handover, and `TODO.md` with actual outcomes.

## Important constraints

- Do not write ModernBERT outputs into `full-42`; the new run is `full-modern-42`.
- Do not compare ConversationALD paper scores directly with GuardChat scores or describe this as an exact reproduction.
- The upstream reference repository has no `LICENSE` file and does not provide its required reconstructed conversations or model weights. Do not copy its code.
- Jigsaw still requires authorized Kaggle access.
- The C: volume filled during an initial 2.36-GB epoch checkpoint write. Store both checkpoints and exported ModernBERT artifacts on D: using the settings above. The API can load the ModernBERT run from D: while retaining the original baseline models from the repository. Full training may take substantially longer and need more than 4 GB VRAM; record any OOM or interrupted run rather than reporting incomplete results.
