from dataclasses import replace
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4
from zipfile import ZipFile

from fastapi.testclient import TestClient
import torch

from backend.main import RUN_DIR, app
from src.data.acquire import LABELS, MANIFEST, RAW, inspect_jigsaw
from src.data.cad import Message, load_cad, select_targets
from src.graphs.causal import Conversations, diagnostics
from src.models.architectures import GraphClassifier, graph_tensors
from src.models.inference import Predictor
from src.models.hatexplain import HATEXPLAIN_DIR
from src.models import paths as model_paths
from src.models.threat import THREAT_DIR
from src.security.integrity import digest, redact, verify
from src.training.run import fit_neural, set_seed
from scripts.check_artifacts import audit_docx_page_fields


class GuardChatTests(unittest.TestCase):
    def test_model_root_resolves_configured_artifacts_and_default_fallback(self):
        with TemporaryDirectory() as configured, TemporaryDirectory() as default:
            configured_root = Path(configured)
            default_root = Path(default)
            (default_root / "run" / "baseline").mkdir(parents=True)
            with patch.object(model_paths, "MODEL_ROOT", configured_root), patch.object(
                model_paths, "DEFAULT_MODEL_ROOT", default_root
            ):
                self.assertEqual(
                    model_paths.existing_model_directory("run", "baseline"),
                    default_root / "run" / "baseline",
                )
                self.assertEqual(
                    model_paths.existing_model_directory("run", "modern"),
                    configured_root / "run" / "modern",
                )
                (configured_root / "run" / "modern").mkdir(parents=True)
                self.assertEqual(
                    model_paths.existing_model_directory("run", "modern"),
                    configured_root / "run" / "modern",
                )

    def test_research_paper_has_dynamic_page_numbers(self):
        self.assertGreaterEqual(
            audit_docx_page_fields(
                Path(__file__).resolve().parents[1] / "research/paper/GuardChat_Paper.docx"
            ),
            1,
        )

    def setUp(self):
        self.messages = [
            Message("early", "thread", "hello", "A", 1, split="test"),
            Message("middle", "thread", "I agree", "B", 2, "early", split="test"),
            Message("target", "thread", "Welcome", "A", 3, "middle", split="test"),
            Message("tie", "thread", "equal time", "B", 3, split="test"),
            Message("future", "thread", "future message", "A", 4, split="test"),
            Message("other", "other", "unrelated", "A", 0, split="train"),
        ]

    def test_real_cad_partitions(self):
        rows, audit = load_cad()
        self.assertEqual(audit["raw_rows"], 26550)
        self.assertEqual(audit["cross_split_threads"], 0)
        by_split = {split: {m.text.casefold() for m in rows if m.split == split} for split in ("train", "dev", "test")}
        self.assertTrue(by_split["train"].isdisjoint(by_split["test"]))
        self.assertTrue(by_split["train"].isdisjoint(by_split["dev"]))
        self.assertTrue(by_split["test"].isdisjoint(by_split["dev"]))
        self.assertTrue(all(m.label == (m.category == "IdentityDirectedAbuse") for m in rows))
        first = select_targets(rows, {"train": 20, "dev": 20, "test": 20}, 42)
        second = select_targets(rows, {"train": 20, "dev": 20, "test": 20}, 42)
        self.assertEqual(first, second)

    def test_inventory_checksum(self):
        inventory = json.loads(MANIFEST.read_text(encoding="utf-8"))
        for key, entry in inventory.items():
            verify(RAW / key, {name: info["sha256"] for name, info in entry["files"].items()})
        self.assertIn("statistics", inventory["hatexplain"])
        self.assertEqual(inventory["conversational_hate"]["statistics"]["archive_revision"],
                         inventory["conversational_hate"]["version"])

    def test_jigsaw_nested_export_excludes_unscored_test_rows(self):
        columns = ",".join(LABELS)
        nested = io.BytesIO()
        with ZipFile(nested, "w") as archive:
            archive.writestr("test_labels.csv", f"id,{columns}\none,0,0,0,0,0,0\ntwo,-1,-1,-1,-1,-1,-1\n")
        export = io.BytesIO()
        with ZipFile(export, "w") as archive:
            archive.writestr("train.csv", f"id,comment_text,{columns}\ntrain,Hello,0,0,0,0,0,0\n")
            archive.writestr("test.csv", "id,comment_text\none,Hello\ntwo,Thanks\nthree,Goodbye\n")
            archive.writestr("test_labels.csv.zip", nested.getvalue())
        export.seek(0)
        stats = inspect_jigsaw(export)
        self.assertEqual((stats["train"], stats["scored_test"], stats["excluded_test"]), (1, 1, 2))

    def test_causality_and_graph_shapes(self):
        graph = Conversations(self.messages).prefix(self.messages[2], 6)
        self.assertEqual([m.id for m in graph.nodes], ["early", "middle", "target"])
        self.assertIn((0, 2, 2), graph.edges)
        self.assertIn((1, 2, 1), graph.edges)
        self.assertEqual(diagnostics([graph])["reachable_within_two_hops"], 2)
        changed = [replace(m, text="changed") if m.id in {"future", "tie", "other"} else m for m in self.messages]
        self.assertEqual(graph, Conversations(changed).prefix(changed[2], 6))
        embeddings = {row.id: torch.ones(8) for row in graph.nodes}
        tensors = graph_tensors([graph, graph], embeddings, "cpu")
        for kind in ("sage", "rgcn"):
            model = GraphClassifier(kind, 8, 4, structural=True)
            self.assertEqual(tuple(model(*tensors).shape), (2,))
            self.assertTrue(torch.isfinite(model(*tensors)).all())
        gat = GraphClassifier("gat", 8, 8, heads=2)
        self.assertEqual(tuple(gat(*tensors).shape), (2,))
        self.assertTrue(torch.isfinite(gat(*tensors)).all())
        x, edges, _, _ = graph_tensors([graph], embeddings, "cpu", "dedup")
        attention = gat.eval().target_attention(x, edges, 2)
        self.assertEqual({source for source, _ in attention}, {0, 1, 2})
        self.assertAlmostEqual(sum(weight for _, weight in attention), 1.0, places=5)

    def test_observed_ancestor_precedes_recent_fill(self):
        ancestor = Message("root", "thread", "Older reply", "A", 1, split="test")
        distractors = [Message(f"recent{i}", "thread", "Different branch", "B", i, split="test")
                       for i in range(2, 12)]
        target = Message("target", "thread", "Reply", "B", 20, "root", split="test")
        graph = Conversations([ancestor, *distractors, target]).prefix(target, 2)
        self.assertEqual([m.id for m in graph.nodes], ["root", "recent11", "target"])
        self.assertIn((0, 2, 1), graph.edges)

    def test_local_request_boundary(self):
        client = TestClient(app, base_url="http://localhost")
        self.assertEqual(client.post("/api/analyze", json={}, headers={"Origin": "https://example.org"}).status_code, 403)
        self.assertEqual(client.post("/api/analyze", content="private").status_code, 415)
        oversized = client.post("/api/analyze", json={"text": "x" * 650_000})
        self.assertEqual(oversized.status_code, 413)
        self.assertEqual(oversized.headers["Cache-Control"], "no-store")

    def test_redaction_and_tamper(self):
        cleaned = redact("Reach https://example.org or test@example.org, thank you.")
        self.assertEqual(cleaned.count("[redacted]"), 2)
        root = Path(__file__).resolve().parents[1] / "results/audit"
        root.mkdir(parents=True, exist_ok=True)
        file = root / f"test-integrity-{uuid4().hex}.partial"
        try:
            file.write_text("original")
            checksum = digest(file)
            verify(root, {file.name: checksum})
            file.write_text("changed")
            with self.assertRaises(ValueError):
                verify(root, {file.name: checksum})
            with self.assertRaises(ValueError):
                verify(root, {f"../{file.name}": checksum})
        finally:
            file.unlink(missing_ok=True)

    def test_inference_and_validation(self):
        client = TestClient(app, base_url="http://localhost")
        invalid = client.post("/api/analyze", json={"turns": [{"id": "x", "speaker": "C", "text": "private@example.org"}]})
        self.assertEqual(invalid.status_code, 422)
        self.assertNotIn("private@", invalid.text)
        self.assertEqual(invalid.headers["Cache-Control"], "no-store")
        forward = client.post("/api/analyze", json={"turns": [
            {"id": "a", "speaker": "A", "text": "One", "reply_to": "b"},
            {"id": "b", "speaker": "B", "text": "Two"},
        ]})
        self.assertEqual(forward.status_code, 422)
        status = client.get("/api/status")
        self.assertEqual(status.status_code, 200)
        if status.json()["run"] == "full-42":
            self.assertEqual({model["id"] for model in status.json()["models"]},
                             {"tfidf", "text", "sequence", "sage", "rgcn", "modern_text",
                              "modern_sequence", "modern_sage", "modern_rgcn", "modern_gat"})
        self.assertEqual(client.get("/api/metrics").status_code, 200)
        payload = {"turns": [{"id": "a", "speaker": "A", "text": "Earlier context."},
                             {"id": "b", "speaker": "B", "text": "Contact test@example.org", "reply_to": "a"}],
                   "models": ["tfidf"], "explain_model": "tfidf"}
        accepted = client.post("/api/analyze", json=payload)
        self.assertEqual(accepted.status_code, 200)
        result = accepted.json()
        self.assertIn("[redacted]", result["redacted_text"])
        self.assertNotIn("test@example.org", accepted.text)
        self.assertIn(["a", "b", "reply"], result["graph"]["edges"])
        if (RUN_DIR / "tfidf/manifest.json").is_file():
            self.assertEqual(result["predictions"][0]["model"], "tfidf")
            self.assertTrue(result["explanation"])
        else:
            self.assertIn("tfidf", result["unavailable"])

    def test_threat_is_independent_of_identity_label_and_uses_the_artifact(self):
        if not (THREAT_DIR / "manifest.json").exists():
            self.skipTest("Train the Civil Comments threat artifact before live classification")
        client = TestClient(app, base_url="http://localhost")
        def score(text, explanation=None):
            response = client.post("/api/analyze", json={
                "turns": [{"id": "m", "speaker": "A", "text": text}],
                "models": [], "explain_model": explanation,
            })
            self.assertEqual(response.status_code, 200)
            return response.json()
        direct = score("I will kill you", "threat")
        benign = score("Thanks for helping me with the project.")
        self.assertEqual(direct["predictions"], [])
        self.assertEqual(direct["threat"]["dataset"], "Civil Comments")
        self.assertTrue(direct["threat"]["flagged"])
        self.assertFalse(benign["threat"]["flagged"])
        self.assertTrue(direct["explanation"])

    def test_hatexplain_probabilities_are_separate(self):
        if not (HATEXPLAIN_DIR / "manifest.json").is_file():
            self.skipTest("Train the optional HateXplain model to validate its inference")
        client = TestClient(app, base_url="http://localhost")
        response = client.post("/api/analyze", json={
            "turns": [{"id": "m", "speaker": "A", "text": "Thanks for helping with the project."}],
            "models": [],
        })
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertFalse(result["predictions"])
        auxiliary = result["content"]
        self.assertEqual(auxiliary["dataset"], "HateXplain")
        self.assertEqual(set(auxiliary["scores"]), {"normal", "offensive", "hatespeech"})
        self.assertAlmostEqual(sum(auxiliary["scores"].values()), 1.0)
        self.assertEqual(auxiliary["category"], max(auxiliary["scores"], key=auxiliary["scores"].get))

    def test_exported_graph_prefix_and_resume_checkpoint(self):
        if not (RUN_DIR / "rgcn/manifest.json").is_file():
            self.skipTest("Train R-GCN before artifact validation")
        model = Predictor(RUN_DIR / "rgcn")
        graph = Conversations(self.messages).prefix(self.messages[2], model.config["window"])
        reduced = Conversations(self.messages[:3]).prefix(self.messages[2], model.config["window"])
        self.assertAlmostEqual(model.score(graph), model.score(reduced), places=6)
        checkpoint_folder = Path(os.getenv("GUARDCHAT_CHECKPOINT_DIR", str(RUN_DIR.parents[1] / "checkpoints")))
        checkpoint = checkpoint_folder / RUN_DIR.name / "rgcn.pt"
        if not checkpoint.is_file():
            return
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.assertGreaterEqual(state["epoch"], 1)
        self.assertTrue(state["fingerprint"])

    def test_saved_predictions_match_loaded_artifact(self):
        path = RUN_DIR.parents[1] / "results/predictions" / RUN_DIR.name / "rgcn.json"
        if not path.is_file() or not (RUN_DIR / "rgcn/manifest.json").is_file():
            self.skipTest("Train and export R-GCN before prediction parity validation")
        rows = json.loads(path.read_text(encoding="utf-8"))[:3]
        messages, _ = load_cad()
        lookup = {message.id: message for message in messages}
        conversations = Conversations(messages)
        predictor = Predictor(RUN_DIR / "rgcn")
        prefixes = [conversations.prefix(lookup[row["target"]], predictor.config["window"]) for row in rows]
        for saved, online in zip(rows, predictor.scores(prefixes)):
            self.assertAlmostEqual(float(online), saved["score"], places=4)

    def test_resumed_optimizer_matches_uninterrupted_training(self):
        rows = [replace(row, label=index % 2, split="train")
                for index, row in enumerate(self.messages[:4])]
        conversation = Conversations(rows)
        graphs = [conversation.prefix(row, 2) for row in rows]
        data = {"train": graphs, "dev": graphs}
        values = {row.id: torch.full((4,), float(index + 1)) for index, row in enumerate(rows)}
        device = torch.device("cpu")
        settings = {"weighted": True, "amp": False, "epochs": 2, "seed": 42, "batch": 2, "accumulate": 1}
        root = Path(__file__).resolve().parents[1] / "results/audit"
        root.mkdir(parents=True, exist_ok=True)
        key = uuid4().hex
        uninterrupted = root / f"test-{key}-continuous.pt"
        resumed = root / f"test-{key}-resumed.pt"

        def forward(model, batch):
            return model(*graph_tensors(batch, values, device))

        try:
            set_seed(42)
            control = GraphClassifier("sage", 4, 4)
            fit_neural(control, "sage", data, forward, settings, uninterrupted, False, device, "control")
            set_seed(42)
            first = GraphClassifier("sage", 4, 4)
            fit_neural(first, "sage", data, forward, {**settings, "epochs": 1}, resumed, False, device, "resume")
            next_model = GraphClassifier("sage", 4, 4)
            fit_neural(next_model, "sage", data, forward, settings, resumed, True, device, "resume")
            continuous_state = torch.load(uninterrupted, weights_only=True)["model"]
            resumed_state = torch.load(resumed, weights_only=True)["model"]
            for name, tensor in continuous_state.items():
                torch.testing.assert_close(tensor, resumed_state[name])
        finally:
            for artifact in (uninterrupted, resumed):
                artifact.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
