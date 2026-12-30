# ConversationALD reference and adaptation

## Reference

- Paper: Nouri, Cointet, and Clavel, “Graphically Speaking: Unmasking Abuse in Social Media with Conversation Insights,” ACL 2025. [ACL Anthology](https://aclanthology.org/2025.acl-long.894/)
- Code: [celia-nouri/ConversationALD](https://github.com/celia-nouri/ConversationALD), inspected at commit `3028f124780b8f66cde1140194b91345548bba68`.
- Encoder: Warner et al., “Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference” ([arXiv:2412.13663](https://arxiv.org/abs/2412.13663)).
- Model: [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base), pinned at `8949b909ec900327062f0ebf497f51aef5e6f0c8`, Apache-2.0.

The reference checkout is kept outside this repository at `../ConversationALD-reference`. Its source tree has no `LICENSE` file, and it contains neither trained weights nor reconstructed conversation data. Upstream data instructions require CAD joined to reconstructed Reddit trees; the reconstructed conversations may not be redistributable. No upstream source code is copied into GuardChat. This note documents the inspected method and the independent adaptation below; it does not imply permission to redistribute the reference checkout.

## Method inspected

ConversationALD constructs a directed reply graph from Reddit posts and comments, removes material posted after the target, and trims the visible conversation using an affordance-based selection policy. The reported GAT has three layers, eight attention heads in its first two layers, a single-head final layer, and fuses the target representation for classification. The paper reports a balanced 7,210-example dataset with abuse labels merged into one positive class and an 80/10/10 split. ModernBERT is included among its encoder comparisons, but BERT is the selected encoder for the reported GAT.

## GuardChat adaptation

The independent `full-modern-42` family uses the already-frozen GuardChat CAD IDs, labels, and split membership (5,221 test targets; benchmark digest `2a5ed6a9fada6b45666ba39a195ed9bcfbfb138f96709f4964f116ca8034e496`). It adds matched TF-IDF, ModernBERT text-only, sequential ModernBERT, ModernBERT + GraphSAGE, ModernBERT + R-GCN, and ModernBERT + GAT runs. The encoder and checkpoints are separate from the preserved DistilBERT `full-42` run.

The adapted GAT has three graph-attention layers (eight heads in the first two and one in the last), a 128-dimensional graph representation, and target-text fusion. It consumes the existing strictly causal CAD prefixes and their relation-unioned directed edges. ModernBERT graph variants use frozen CLS embeddings from the validation-selected ModernBERT text checkpoint. The GAT therefore adapts the architecture to GuardChat's causal graph, rather than reproducing ConversationALD's Reddit graph or its joint text-and-graph training. In particular, its frozen-feature Adam training schedule is not the paper's end-to-end BERT/AdamW setup (batch size 1, accumulation 16, and early stopping); the paper reports 10–16 hours for a 20-epoch run on RTX 8000/H100 hardware.

The benchmark labels only identity-directed abuse as positive; other CAD categories are negative. ConversationALD merges multiple abusive labels, uses reconstructed Reddit context, balances examples, and has a different test partition. Its published scores must not be directly compared with GuardChat's metrics.

## Reproduction status

Exact reproduction is blocked by absent upstream weights, unavailable reconstructed Reddit graphs, the source checkout's missing license, and the task/split mismatch. The GuardChat adaptation is testable without those artifacts. Any reported ModernBERT or GAT numbers must come from `results/metrics/full-modern-42.json` and pass the shared prediction and artifact integrity checks; no performance result is inferred from the paper.
