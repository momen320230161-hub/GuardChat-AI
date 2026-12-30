from dataclasses import replace
from functools import lru_cache
import json

import numpy as np
from scipy.special import expit
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
from safetensors.torch import load_file
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from src.explainability.occlusion import explain
from src.graphs.causal import Neighborhood, RELATIONS
from src.models.architectures import GraphClassifier, encode, graph_tensors, pack_text, text_logits
from src.security.integrity import ROOT, verify


@lru_cache(maxsize=2)
def graph_encoder(device, path, manifest):
    verify(path, json.loads(manifest))
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True, use_safetensors=True).to(device).eval()
    return tokenizer, model


class Predictor:
    def __init__(self, directory, device="cpu"):
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        verify(directory, manifest["files"])
        self.info = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        self.kind = self.info["kind"]
        self.config = self.info["config"]
        self.device = str(device)
        if self.kind == "tfidf":
            linear = json.loads((directory / "linear.json").read_text(encoding="utf-8"))
            self.vectorizers = []
            for block in linear["features"]:
                vectorizer = TfidfVectorizer(analyzer=block["analyzer"], ngram_range=tuple(block["ngram_range"]),
                                            sublinear_tf=True, vocabulary=block["vocabulary"])
                vectorizer.idf_ = np.asarray(block["idf"])
                self.vectorizers.append(vectorizer)
            self.coefficients = np.asarray(linear["coef"])
            self.intercept = linear["intercept"]
        elif self.kind in {"text", "sequence"}:
            self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                directory, local_files_only=True, use_safetensors=True).to(device).eval()
        else:
            encoder_name = "modern_text" if self.config.get("family") == "modernbert" else "text"
            path = directory.parent / encoder_name
            self.tokenizer, self.encoder = graph_encoder(self.device, path, json.dumps(self.info["encoder_files"], sort_keys=True))
            self.model = GraphClassifier(self.kind, self.encoder.config.hidden_size,
                                         self.config["hidden"], self.config["structural"],
                                         self.config.get("heads", 8), self.config.get("gat_dropout", 0.4))
            self.model.load_state_dict(load_file(str(directory / "graph.safetensors")))
            self.model.to(device).eval()

    @torch.inference_mode()
    def scores(self, graphs):
        if self.kind == "tfidf":
            texts = [graph.nodes[-1].text for graph in graphs]
            features = hstack([vectorizer.transform(texts) for vectorizer in self.vectorizers], format="csr")
            return expit(features @ self.coefficients + self.intercept)
        length = self.config["max_length"]
        if self.kind in {"text", "sequence"}:
            tokens = pack_text(self.tokenizer, graphs, length, self.kind == "sequence", self.config["context_length"]).to(self.device)
            return text_logits(self.model, tokens).sigmoid().cpu().numpy()
        unique = {node.id: node.text for graph in graphs for node in graph.nodes}
        values = dict(zip(unique, encode(self.encoder, self.tokenizer, list(unique.values()), self.device, length)))
        mode = self.config["edge_mode"]
        edge_mode = "dedup" if self.kind in {"sage", "gat"} and mode == "real" else mode
        return self.model(*graph_tensors(graphs, values, self.device, edge_mode)).sigmoid().cpu().numpy()

    def score(self, graph):
        return float(self.scores([graph])[0])

    @torch.inference_mode()
    def edge_attention(self, graph):
        if self.kind != "gat":
            return []
        unique = {node.id: node.text for node in graph.nodes}
        values = dict(zip(unique, encode(self.encoder, self.tokenizer, list(unique.values()),
                                          self.device, self.config["max_length"])))
        x, edges, _, targets = graph_tensors([graph], values, self.device, "dedup")
        entries = self.model.target_attention(x, edges, int(targets[-1]))
        ranked = sorted(entries, key=lambda item: item[1], reverse=True)
        return [{"source": graph.nodes[index].id, "weight": weight} for index, weight in ranked]

    def explain(self, graph, base=None):
        target = graph.nodes[-1]
        base = self.score(graph) if base is None else base
        def evaluate(texts):
            variants = [Neighborhood(graph.nodes[:-1] + (replace(target, id=f"occluded-{i}", text=text),), graph.edges)
                        for i, text in enumerate(texts)]
            return np.concatenate([self.scores(variants[start:start + 8]) for start in range(0, len(variants), 8)])
        return explain(target.text, evaluate, base)


    def relation_impact(self, graph, base):
        results = []
        for kind, relation in enumerate(RELATIONS):
            edges = tuple(edge for edge in graph.edges if edge[2] != kind)
            if len(edges) != len(graph.edges):
                score = self.score(Neighborhood(graph.nodes, edges))
                results.append({"relation": relation, "delta": base - score})
        return results
