import torch
from torch import nn
from torch_geometric.nn import GATConv, RGCNConv, SAGEConv

from src.models.catalog import MODEL_NAMES

ENCODER_ID = "distilbert/distilbert-base-uncased"
ENCODER_REV = "12040accade4e8a0f71eabdb258fecc2e7e948be"
MODERN_ENCODER_ID = "answerdotai/ModernBERT-base"
MODERN_ENCODER_REV = "8949b909ec900327062f0ebf497f51aef5e6f0c8"


def pack_text(tokenizer, graphs, max_length, contextual, context_length=None, *, return_context=False):
    targets = tokenizer([g.nodes[-1].text for g in graphs], add_special_tokens=False,
                        max_length=max_length - 2, truncation=True)["input_ids"]
    sequences, context_ids = [], []
    for graph, target in zip(graphs, targets):
        history, used = [], []
        budget = (context_length or max_length) - 2 - len(target)
        if contextual and budget > 1 and len(graph.nodes) > 1:
            prior = graph.nodes[:-1]
            before = tokenizer([m.text for m in prior], add_special_tokens=False,
                               max_length=max_length - 2, truncation=True)["input_ids"]
            for node, tokens in reversed(list(zip(prior, before))):
                if budget < 2:
                    break
                if tokens:
                    chunk = tokens[-(budget - 1):] + [tokenizer.sep_token_id]
                    budget -= len(chunk)
                    history[:0] = chunk
                    used.append(node.id)
        sequences.append([tokenizer.cls_token_id] + history + target + [tokenizer.sep_token_id])
        context_ids.append(list(reversed(used)))
    if return_context:
        return context_ids
    return tokenizer.pad({"input_ids": sequences}, padding=True, return_tensors="pt")


class GraphClassifier(nn.Module):
    def __init__(self, mode, input_dim, hidden, structural=False, heads=8, dropout=0.4):
        super().__init__()
        self.mode = mode
        self.structural = structural
        self.input_dim = input_dim
        if mode == "gat":
            if hidden % heads:
                raise ValueError("GAT hidden size must be divisible by its attention head count")
            self.layers = nn.ModuleList([
                GATConv(input_dim, hidden // heads, heads=heads, concat=True, dropout=dropout),
                GATConv(hidden, hidden // heads, heads=heads, concat=True, dropout=dropout),
                GATConv(hidden, hidden, heads=1, concat=True, dropout=dropout),
            ])
            self.fusion = nn.Linear(input_dim + hidden, input_dim)
            self.dropout = nn.Dropout(dropout)
            self.output = nn.Linear(input_dim, 1)
            return
        input_dim += int(structural) * 3
        self.project = nn.Linear(input_dim, hidden)
        if mode == "sage":
            self.layers = nn.ModuleList([SAGEConv(hidden, hidden), SAGEConv(hidden, hidden)])
        elif mode == "rgcn":
            self.layers = nn.ModuleList([RGCNConv(hidden, hidden, 3), RGCNConv(hidden, hidden, 3)])
        else:
            raise ValueError(f"Unsupported graph model: {mode}")
        self.dropout = nn.Dropout(0.1)
        self.output = nn.Linear(hidden, 1)

    def forward(self, x, edges, relations, targets):
        if self.mode == "gat":
            target_text = x[targets]
            for layer in self.layers:
                x = self.dropout(torch.nn.functional.elu(layer(x, edges)))
            fused = self.dropout(torch.nn.functional.gelu(
                self.fusion(torch.cat([x[targets], target_text], dim=1))))
            return self.output(fused).squeeze(-1)
        if self.structural:
            features = x.new_zeros((len(x), 3), dtype=torch.float32)
            features.index_put_((edges[1], relations), features.new_ones(len(relations)), accumulate=True)
            x = torch.cat([x, features.log1p()], dim=1)
        x = self.dropout(self.project(x).relu())
        for layer in self.layers:
            x = layer(x, edges, relations) if self.mode == "rgcn" else layer(x, edges)
            x = self.dropout(x.relu())
        return self.output(x[targets]).squeeze(-1)

    @torch.inference_mode()
    def target_attention(self, x, edges, target):
        if self.mode != "gat":
            raise ValueError("Attention weights are available only for GAT models")
        weights = None
        for layer in self.layers:
            x, (edges, weights) = layer(x, edges, return_attention_weights=True)
            x = torch.nn.functional.elu(x)
        incoming = edges[1] == target
        if weights is None or not incoming.any():
            return []
        mean_weights = weights.mean(dim=1)
        return [(int(source), float(weight)) for source, weight in zip(edges[0, incoming], mean_weights[incoming])]


def graph_tensors(graphs, values, device, edge_mode="real"):
    rows, edges, kinds, targets = [], [], [], []
    for graph in graphs:
        offset = len(rows)
        rows.extend(values[m.id] for m in graph.nodes)
        targets.append(len(rows) - 1)
        if edge_mode == "empty":
            continue
        relation_edges = graph.edges
        if edge_mode == "temporal":
            relation_edges = [e for e in relation_edges if e[2] == 0]
        elif edge_mode == "reply":
            relation_edges = [e for e in relation_edges if e[2] == 1]
        if edge_mode == "dedup":
            relation_edges = [(src, dst, 0) for src, dst in sorted({(s, d) for s, d, _ in relation_edges})]
        for src, dst, kind in relation_edges:
            edges.append((offset + src, offset + dst))
            kinds.append(kind)
    return (torch.stack(rows).to(device),
            torch.tensor(edges, dtype=torch.long, device=device).reshape(-1, 2).T.contiguous(),
            torch.tensor(kinds, dtype=torch.long, device=device),
            torch.tensor(targets, dtype=torch.long, device=device))


@torch.inference_mode()
def encode(encoder, tokenizer, texts, device, max_length):
    encoded = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    encoded = encoded.to(device)
    hidden = encoder(**encoded).last_hidden_state.float()
    if getattr(encoder.config, "model_type", None) == "modernbert":
        return hidden[:, 0].cpu()
    mask = encoded["attention_mask"].unsqueeze(-1)
    return ((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)).cpu()


def text_logits(model, batch):
    return model(**batch).logits.squeeze(-1)
