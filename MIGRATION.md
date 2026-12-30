# ThreatGraphX to GuardChat AI migration

## Workspace and scope

The main workspace contains the original ThreatGraphX files and a nested Git checkout. The nested checkout was clean on `main` at `5e8aa8e`. A Git worktree for `guardchat-v2` holds the GuardChat implementation in a new subdirectory. CTI notebooks, datasets, results, checkpoints and the nested main checkout were preserved. The earlier GuardChat project on the Desktop supplied working source, source archives, its separate Civil Comments threat artifact and the existing interface. CAD experiments in this worktree use a newly frozen proposal-aligned protocol and new weights.

The specification is the local `GuardChat_Project_Proposal.docx`, especially sections 3, 5 and 6. DistilBERT was chosen as the proposal's compute fallback for the available 4 GiB GPU. The independent implementer has yet to confirm the benchmark and encoder choice.

## Component audit

| Original components inspected | Migration decision |
| --- | --- |
| `ThreatGraphX_CTI_Final.ipynb`, `ThreatGraphX_Complete.ipynb`, the staged extraction notebooks, and `threatgraphx_cti_pipeline.py` | Retain the source-first notebook workflow. Replace CyNER BIO tagging, span evaluation, and SecureBERT and ModernBERT CTI checkpoints with binary CAD message classification. |
| Graph construction, dictionaries, tensors, and original GraphSAGE and R-GCN notebooks 10 and 16–18 | Adapt explicit node IDs, typed edge tensors, a feature projection, two PyG message-passing layers and relation diagnostics. Construct separate causal conversation prefixes directly from CAD. |
| `encode_node_features` and original contextual feature experiments | Adapt attention-mask mean pooling. Give each CAD node the vector of its own text entry using the validation-selected text encoder. Checkpoint and feature cache keys bind encoder artifacts and input membership. |
| TransE, DistMult, negative-edge sampling and strict CVE holdout notebooks | Replace relation ranking and pair decoding with message-node classification, conversation partitioning, deduplication and validation-selected thresholds. |
| Local CTI report, `baseline_reference`, `results`, integrity ledger and reproduction exports | Retain provenance, local checksum verification, checkpoint selection, exported predictions and the academic reporting workflow. Keep CTI link and NER measurements with their original case study. |
| ThreatGraphX FastAPI backend, local UI and graph visualization | Retain the loopback review workbench pattern and bounded request handling. Integrate the existing GuardChat React chat, add protocol-aligned model evidence and expose relation ablation. |

## Evidence flow

```mermaid
flowchart LR
  A[Verified CAD archive] --> B[Frozen target and context manifest]
  B --> C[Text-only models]
  B --> D[Sequential transformer]
  B --> E[Directed message prefixes]
  C --> F[Frozen text transformer embeddings]
  F --> G[GraphSAGE and R-GCN]
  E --> G
  C --> H[Shared held-out scorer]
  D --> H
  G --> H
  C --> I[Local review workspace]
  D --> I
  G --> I
```

The prior hybrid graph integration depended on matching identifiers across structured and text evidence graphs. GuardChat constructs nodes and features from the same corpus records. Strict time direction holds for every hop, and each bounded graph contains only messages available for its target. Speaker surrogates are assigned within threads and contribute through an optional edge relation.

## Residual controls

Exact input duplicates are isolated before training. The near-duplicate audit covers lexical overlap in messages with at least seven words. Eliminate ambiguous time edges by requiring strictly earlier timestamps. Report the contextual subset and direct and two-hop coverage because absent parents can reduce the usable graph. Scope the application to loopback and require human review for flagged messages. Use [DATASETS.md](DATASETS.md) and the [experiment findings](IMPLEMENTATION_REPORT.md) for remaining dataset and results limitations.

## Causal prefix example

```mermaid
flowchart LR
  A["Earlier observed parent"] -->|reply| C["Target message"]
  A -->|time| B["Earlier available turn"]
  B -->|time| C
  B -->|same speaker| C
```

The diagram illustrates a valid prefix. The graph panel in the application draws the observed relations for the selected turn.
