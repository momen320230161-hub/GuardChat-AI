# GuardChat AI implementation report

See the [migration audit](MIGRATION.md) for the design decisions and the [README](README.md) for commands.

## Dataset and graph audit

The ConvoKit release contains 26,550 records and 1,388 eligible threads. The source includes 9,700 absent parent references. All retained partitions are thread-disjoint, with one survivor per normalized redacted duplicate key.

| Partition | Eligible | Positives | Prior text available | No incoming edge | Two-hop reachability total |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 13,273 | 1,223 | 12,378 | 895 | 40,168 |
| dev | 4,381 | 377 | 4,024 | 357 | 12,705 |
| test | 5,221 | 480 | 4,797 | 424 | 15,677 |

The word-trigram Jaccard audit at 0.85 found 48 cross-partition pairs among 17,967 covered messages. Short messages and low-overlap paraphrases are outside its scope. The paired source IDs are in the [separate audit](results/audit/near_duplicates.json).

## CAD held-out measurements

AP is average precision. FPR is false-positive rate. Latencies use warm batch-one inference.

| Run | Model | Test N | Macro F1 | AP | Positive recall | FPR | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| smoke-42 | TF-IDF + logistic regression | 110 | 0.579 | 0.171 | 30.0% | 11.0% | 8.0 |
| smoke-42 | Text-only DistilBERT | 110 | 0.476 | 0.099 | 0.0% | 0.0% | 14.0 |
| smoke-42 | Sequential DistilBERT | 110 | 0.476 | 0.095 | 0.0% | 0.0% | 12.3 |
| smoke-42 | DistilBERT + GraphSAGE | 110 | 0.447 | 0.093 | 0.0% | 11.0% | 78.2 |
| smoke-42 | DistilBERT + R-GCN | 110 | 0.458 | 0.072 | 0.0% | 7.0% | 81.0 |
| smoke-43 | TF-IDF + logistic regression | 110 | 0.579 | 0.171 | 30.0% | 11.0% | 1.3 |
| smoke-43 | Text-only DistilBERT | 110 | 0.470 | 0.165 | 30.0% | 29.0% | 10.8 |
| smoke-43 | Sequential DistilBERT | 110 | 0.481 | 0.120 | 10.0% | 14.0% | 6.7 |
| smoke-43 | DistilBERT + GraphSAGE | 110 | 0.463 | 0.101 | 0.0% | 5.0% | 48.7 |
| smoke-43 | DistilBERT + R-GCN | 110 | 0.447 | 0.123 | 0.0% | 11.0% | 64.8 |
| development-42 | TF-IDF + logistic regression | 600 | 0.628 | 0.257 | 34.5% | 7.7% | 2.3 |
| development-42 | Text-only DistilBERT | 600 | 0.626 | 0.282 | 32.7% | 7.2% | 7.3 |
| development-42 | Sequential DistilBERT | 600 | 0.534 | 0.203 | 7.3% | 1.5% | 9.9 |
| development-42 | DistilBERT + GraphSAGE | 600 | 0.636 | 0.287 | 32.7% | 6.2% | 38.3 |
| development-42 | DistilBERT + R-GCN | 600 | 0.607 | 0.285 | 27.3% | 6.6% | 43.0 |
| full-42 | TF-IDF + logistic regression | 5,221 | 0.624 | 0.310 | 24.4% | 3.7% | 3.3 |
| full-42 | Text-only DistilBERT | 5,221 | 0.680 | 0.406 | 35.0% | 3.6% | 7.8 |
| full-42 | Sequential DistilBERT | 5,221 | 0.619 | 0.285 | 34.8% | 8.6% | 59.2 |
| full-42 | DistilBERT + GraphSAGE | 5,221 | 0.681 | 0.388 | 40.2% | 5.2% | 94.2 |
| full-42 | DistilBERT + R-GCN | 5,221 | 0.672 | 0.354 | 34.4% | 4.0% | 80.5 |

The complete original DistilBERT-family comparison is `full-42` with 5 of 5 core exports. The full ModernBERT-family comparison is reported separately below. Smoke and development are fixed subsets.

## Context, edge controls and errors

| Comparison | Macro F1 change | Paired 95% interval |
| --- | ---: | ---: |
| text minus tfidf | +0.056 | +0.030 to +0.080 |
| sequence minus text | -0.061 | -0.083 to -0.040 |
| sage minus sequence | +0.062 | +0.043 to +0.084 |
| rgcn minus sequence | +0.052 | +0.032 to +0.075 |
| sage minus text | +0.001 | -0.013 to +0.016 |
| rgcn minus text | -0.008 | -0.025 to +0.006 |
| rgcn minus sage | -0.010 | -0.023 to +0.002 |
| sage minus sage_self | +0.001 | -0.014 to +0.012 |


## ModernBERT full-profile extension

This is a distinct family on the same frozen 5,221-target test set. GAT is an adaptation, not an exact ConversationALD reproduction.

| Model | Test N | Macro F1 | AP | Positive recall | FPR | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + logistic regression | 5,221 | 0.624 | 0.310 | 24.4% | 3.7% | 2.3 |
| Text-only ModernBERT | 5,221 | 0.683 | 0.395 | 40.2% | 5.1% | 78.1 |
| Sequential ModernBERT | 5,221 | 0.645 | 0.298 | 41.2% | 8.6% | 65.8 |
| ModernBERT + GraphSAGE | 5,221 | 0.672 | 0.366 | 39.2% | 5.6% | 187.7 |
| ModernBERT + R-GCN | 5,221 | 0.666 | 0.363 | 34.8% | 4.5% | 195.1 |
| ModernBERT + GAT | 5,221 | 0.673 | 0.369 | 40.2% | 5.9% | 191.4 |
| GAT without edges | 5,221 | 0.666 | 0.364 | 50.0% | 9.7% | 190.3 |
| GAT with reply edges | 5,221 | 0.668 | 0.359 | 45.8% | 8.2% | 193.2 |

### ModernBERT paired comparisons

500-replicate conversation-level bootstrap; intervals are conditional on selected checkpoints and thresholds.

| Comparison | Macro F1 change | Paired 95% interval |
| --- | ---: | ---: |
| modern_gat minus modern_text | -0.010 | -0.023 to +0.003 |
| modern_gat minus modern_gat_self | +0.007 | -0.005 to +0.019 |
| modern_gat minus modern_gat_reply | +0.006 | -0.004 to +0.015 |

The three GAT intervals include zero; this run does not show a clear advantage from graph message passing or the full edge set.

- Counter speech, 64 targets for text-only DistilBERT. FPR 7.8%.
- Non-hateful slurs, 18 targets for text-only DistilBERT. FPR 27.8%.
- Quotation punctuation, 699 targets for text-only DistilBERT. FPR 4.4%. FNR 59.7%.
- Context requiring earlier content, 344 targets for text-only DistilBERT. FPR 6.1%. FNR 89.4%.

Scope limits include the low support of some slices, quotation punctuation as a proxy, the absence of a dedicated CAD label for benign identity references, and a Reddit-to-live-chat domain shift.

## Independent evaluations

- HateCheck text model from `full-42` passed 56.3% of 3,728 cases. Per-function results are in the metrics export.
  - Neutral identity references, 59.5% pass rate on 126 cases.
  - Positive identity references, 43.9% pass rate on 189 cases.
  - Quoted counter speech, 64.2% pass rate on 173 cases.
  - Counter speech by reference, 53.2% pass rate on 141 cases.
- HateXplain used a separate three-class logistic regression model and reached 0.655 macro F1. Mean top-k rationale overlap was 0.626 on 1,141 posts.
- The preserved and checksum-verified Civil Comments threat model was evaluated on 95,962 messages with 26.9% precision and 36.9% recall.

## Verification

- [Python tests](results/audit/tests.log) cover data integrity, causality, checkpoint resume, API privacy and inference.
- [Experiment integrity check](results/audit/check-experiments.log) recomputes held-out scores against the frozen manifest.
- [Browser validation](results/audit/browser.log) covers the moderation workflow at desktop and mobile sizes.
- [Artifact layout and package checks](results/audit/artifact-check.log) render the paper and presentation and verify DOCX dynamic page fields.

## Outstanding dependencies

- Jigsaw requires authorized competition access and the Kaggle CLI.
- The independent implementation must confirm the manifest hashes and supply its predictions for a paired comparison.
- The HateXplain and Civil Comments classifiers use dedicated label sets. Broader toxicity and benign identity categories need additional evaluation.
- A single full-profile seed cannot estimate between-seed variance.
