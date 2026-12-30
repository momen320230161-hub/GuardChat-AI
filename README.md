# GuardChat AI

GuardChat AI compares DistilBERT and ModernBERT text/graph methods for detecting CAD identity-directed abuse in conversational messages. Its local moderation workspace exposes model scores, causal context and review actions. The CTI project and the earlier Desktop GuardChat project remain separate source references.

## GitHub repository layout

This directory is the standalone GuardChat AI repository root. The repository intentionally excludes downloaded datasets, local model weights, virtual environments, frontend dependencies, caches, and private environment files.

- `backend/`: FastAPI application and API tests
- `frontend/`: React/TypeScript moderation workspace
- `src/`: benchmark, training, graph, evaluation, and inference code
- `notebooks/`: reproducible research notebook
- `datasets/manifests/`: frozen benchmark and source manifests
- `results/`: reproducible metrics, figures, ablations, and audit reports
- `presentation/`: research presentation
- `research/paper/`: research paper and source
- `scripts/`: training, report, artifact, and startup helpers

## Run the application

From this directory on Windows:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start.ps1 -Run full-42
```

Open [GuardChat](http://127.0.0.1:8000). On Linux or macOS, run `sh scripts/start.sh full-42`. Use `smoke-42` for the small verified demonstration or `full-modern-42` to load a completed ModernBERT run. The app shows the models exported for the selected profile. Raw conversations stay in tab memory, and reset, reload or inactivity clears the session. The backend processes one request at a time, bounds incoming JSON and suppresses input echo in validation errors. The Civil Comments threat score and the HateXplain offensive-language assessment use separate trained classifiers. Scores support human review.

## Environment and data

Use Python 3.12 and Node.js 24 for the tested setup. Install the appropriate PyTorch build for your CUDA driver before installing the remaining dependencies. The local run used an RTX 3050 Laptop GPU with 4 GiB of VRAM, 16 logical CPUs and approximately 15.7 GiB of RAM. See [tested package versions](configs/tested-environment.json).

```text
python -m pip install -r requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
python -m src.data.acquire
python -m src.data.benchmark
```

Use `python -m src.data.acquire --offline` to revalidate local copies. To import the official Jigsaw files, accept the competition terms and configure the Kaggle CLI before running `python -m src.data.acquire --jigsaw`. Dataset targets, source rights, and limitations are documented in [DATASETS.md](DATASETS.md).

## Experiments

Open [GuardChat_Research.ipynb](notebooks/GuardChat_Research.ipynb). It defaults to auditing and replaying the smoke profile. Set `GUARDCHAT_NOTEBOOK_TRAIN=1` to retrain from the notebook, or use the CLI.

```text
python -m src.training.run --profile smoke --seed 42 --ablate
python -m src.training.run --profile smoke --seed 43
python -m src.training.run --profile development --seed 42 --ablate --only tfidf text sequence sage rgcn sage_self
python -m src.training.run --profile full --seed 42 --resume --ablate --only text sequence sage rgcn sage_self
$env:GUARDCHAT_MODEL_ROOT = 'D:\GuardChat-v2-20261230\models'
python -m src.training.run --profile full --seed 42 --family modernbert --resume --device auto --checkpoint-dir D:\GuardChat-v2-20261230\checkpoints
python -m src.training.run --profile full --seed 42 --family modernbert --resume --ablate --only modern_gat_self modern_gat_reply --checkpoint-dir D:\GuardChat-v2-20261230\checkpoints
powershell -ExecutionPolicy Bypass -File scripts/start.ps1 -Run full-modern-42 -ModelRoot $env:GUARDCHAT_MODEL_ROOT
python -m src.evaluation.hatecheck development-42 --model text
python -m src.evaluation.auxiliary
python -m src.evaluation.duplicates
python -m src.evaluation.paired development-42
python -m src.evaluation.repeated smoke
python -m src.evaluation.repeated smoke --family modernbert
python -m src.evaluation.plots
```

Run the full command without `--only` to include TF-IDF. `--resume` restores optimizer, scheduler, checkpoint and RNG state from a matching configuration. `--batch`, `--epochs` and `--device cpu` support lower-memory runs. Use a distinct seed or fresh export directory for a different configuration. Graph models require the matching text-only checkpoint from their own run. The pinned DistilBERT and ModernBERT encoders are downloaded as safetensors on the first cache miss. ModernBERT uses batch size 1 with gradient accumulation for the 4-GB GPU target. Its separate run writes to `full-modern-42`, preserving `full-42`. If model artifacts need to be stored outside the repository, set `GUARDCHAT_MODEL_ROOT` to an absolute directory; the app and integrity checker resolve the configured run there and fall back to existing default-root artifacts. Profiles share fixed membership across seeds. Training emits raw score exports, model checksums, metrics and elapsed-time logs. Smoke and development results are subset experiments.

The ModernBERT + GAT model is an independently implemented adaptation of the three-layer attention architecture described in [ConversationALD](research/ConversationALD-reference.md). It uses GuardChat's strictly causal CAD graph, not the reconstructed Reddit affordance graph. The published task labels, test split and graph data differ, so paper scores are not directly comparable. Exact source reproduction is blocked by absent upstream weights, unavailable reconstructed conversations and the reference checkout's missing license file.

| Profile | Train | Validation | Test | Text / sequential token limits |
| --- | ---: | ---: | ---: | --- |
| Smoke | 240 | 90 | 110 | 64 / 128 |
| Development | 1,800 | 450 | 600 | 128 / 256 |
| Full | All eligible | All eligible | All eligible | 256 / 512 |

## Compare independent results

Share the [frozen benchmark directory](datasets/manifests/cad-v2), the [shared scorer](src/evaluation/shared.py), and the exact archive digest recorded in the protocol. The manifest covers source IDs, the six-label mapping, target membership, context-node IDs, typed edges, exclusions, model seeds and the validation rule. Exchange checksums before comparing.

Use the fields in `results/predictions/<run>/<model>.json` as the prediction schema. Supply one JSON record per frozen test target with its target ID, thread, split, model, seed, score, threshold, binary prediction, gold label, run signature and benchmark digest. The independent scorer verifies the digest, label and membership and recomputes the test metrics. Use one locked validation threshold for the whole export.

```text
python -m src.evaluation.shared results/predictions/development-42/text.json --profile development
python -m scripts.check_experiments
python -m unittest discover -s tests -v
```

## Reports and evidence

- [Technical migration audit](MIGRATION.md)
- [ConversationALD method and adaptation note](research/ConversationALD-reference.md)
- [Live experiment status](PROJECT_STATUS.md)
- [Run handover](HANDOVER.md)
- [Run manifest](results/run_manifest.json)
- [Experiment findings](IMPLEMENTATION_REPORT.md)
- [Research paper PDF](research/paper/GuardChat_Paper.pdf)
- [Editable research report](research/paper/GuardChat_Paper.docx)
- [Academic presentation](presentation/GuardChat_Presentation.pptx)
- [Source provenance](datasets/manifests/inventory.json)
- [Full CAD benchmark metrics](results/metrics/full-42.json)
- [Results and logs](results)

Regenerate the academic artifacts after updating the results with `python scripts/build_paper.py` and `python scripts/build_slides.py`. Use `python scripts/check_artifacts.py` to render and audit their pages.

The local Windows run keeps the verified smoke resume states under
`D:/GuardChat-v2-20261230/checkpoints` to free space for the full profile.
To resume one of those runs, pass `--checkpoint-dir D:/GuardChat-v2-20261230/checkpoints`.
Their inference exports and measurements remain in this project.
