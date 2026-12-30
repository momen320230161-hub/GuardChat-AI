# Dataset documentation

| Corpus | Observed format and role | Rights and availability |
| --- | --- | --- |
| CAD | ConvoKit archive with 26,550 utterances, source and conversation IDs, timestamps, observed reply references, authors and annotation metadata. The six primary categories are preserved for audit. Identity-directed abuse is the binary positive class. | CC BY 4.0. Pin the ConvoKit version and archive SHA-256 in the inventory. |
| HateCheck | 3,728 functional cases across 29 functionalities. Independent robustness test using the fixed CAD validation threshold. | CC BY 4.0. Pin the upstream Git revision, CSV and license SHA-256. |
| HateXplain | 20,148 tokenized posts with annotator votes, target communities, rationale masks and official splits. Separate three-class experiment and rationale study. | The repository publishes a code license. Separate dataset redistribution rights were unverified. Keep the acquired copy local. |
| Jigsaw | Six toxicity labels on individual comments. The importer validates the competition export schema and counts officially unscored test rows. | Official Kaggle competition terms. Local official dataset unavailable without enrollment and configured credentials. |
| Civil Comments | Four public parquet shards. Standalone threat score uses the crowd-rater threat fraction and published partitions. | CC0. Retain separate provenance, threshold and metrics. |
| Qian et al. | Gab and Reddit CSV archives for intervention prediction. Per-turn authors, timestamps and reply IDs are absent. | Separate data redistribution rights were unverified. This corpus was audited for suitability. |

The benchmark ledger contains source IDs and thread IDs to permit cross-implementation matching, with no raw text or author handles. The raw data and inference weights remain in ignored local directories. See [source inventory](datasets/manifests/inventory.json), [graph and exclusion audit](datasets/manifests/cad-v2/audit.json) and [Civil Comments inventory](datasets/manifests/civil_comments.json).

## CAD eligibility and context

Normalize NFKC and whitespace, retain punctuation and wording, redact common contact patterns, and compare normalized redacted texts case-insensitively. A valid duplicate has one deterministic survivor with test, validation, then training priority and a source-ID tie break. Official excluded records, unusable text and unrecognized labels are excluded. The loader validates official thread isolation and fails closed if it changes. A new revision with thread overlap requires a new shared split agreement and a separately versioned manifest.

Context uses retained messages within the same thread and split. Each prefix contains up to eight earlier messages. Traverse provably earlier observed reply ancestors first, then fill with recent provably earlier messages. Use a chronology edge for neighboring messages within the available prefix, a reply edge for a retained observed parent, and a same-speaker edge for an earlier turn from a known author. Equal timestamps and missing parent records can reduce available paths. Pattern redaction cannot guarantee removal of all personal identifiers. The near-duplicate audit checks word-trigram Jaccard on messages with at least seven words. It records the matching source IDs without raw text and retains all frozen target memberships.
