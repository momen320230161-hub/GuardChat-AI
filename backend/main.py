from collections import defaultdict
from functools import lru_cache
import json
import logging
import os
import re
from threading import Lock
from time import perf_counter
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
import torch

from src.data.cad import Message
from src.explainability.occlusion import explain
from src.graphs.causal import Conversations, RELATIONS
from src.models.architectures import MODEL_NAMES, pack_text
from src.models.inference import Predictor
from src.models.hatexplain import HATEXPLAIN_DIR, LABELS as HATEXPLAIN_LABELS, load_hatexplain
from src.models.paths import MODEL_ROOT, existing_model_directory
from src.models.threat import CATEGORY, THREAT_DIR, load_threat
from src.security.integrity import ROOT, digest, redact

app = FastAPI(title="GuardChat AI", version="1.0")
LOGGER = logging.getLogger("guardchat.api")
LOCK = Lock()
RUN = os.getenv("GUARDCHAT_RUN", "full-42")
if not re.fullmatch(r"(?:smoke|development|full)(?:-modern)?-[0-9]+", RUN):
    raise RuntimeError("Invalid GUARDCHAT_RUN")
FULL_TEXT_RUN = "full-42"
FULL_TEXT_DIR = existing_model_directory(FULL_TEXT_RUN, "text")
RUN_DIR = MODEL_ROOT / RUN
DEPLOYMENT_MODELS = dict(MODEL_NAMES)
if RUN != FULL_TEXT_RUN:
    DEPLOYMENT_MODELS["text_full"] = "Text-only DistilBERT (full data)"
RETENTION = min(1440, max(1, int(os.getenv("GUARDCHAT_RETENTION_MINUTES", "60"))))
torch.set_num_threads(min(4, torch.get_num_threads()))


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,48}$")
    speaker: Literal["A", "B"]
    text: str = Field(min_length=1, max_length=2000)
    reply_to: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{1,48}$")


class AnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    turns: list[Turn] = Field(min_length=1, max_length=48)
    models: list[str] = Field(default_factory=lambda: [name] if (name := recommended_model()) else [],
                              max_length=len(DEPLOYMENT_MODELS))
    explain_model: str | None = None

    @field_validator("models")
    @classmethod
    def known_models(cls, values):
        if set(values) - DEPLOYMENT_MODELS.keys() or len(values) != len(set(values)):
            raise ValueError("Choose distinct supported models")
        return values

    @model_validator(mode="after")
    def check_conversation(self):
        seen = set()
        for turn in self.turns:
            if turn.id in seen or (turn.reply_to is not None and turn.reply_to not in seen):
                raise ValueError("Turn IDs must be unique and replies must point to earlier turns")
            seen.add(turn.id)
        if self.explain_model is not None and self.explain_model != "threat" and self.explain_model not in self.models:
            raise ValueError("The explanation model must be selected")
        return self


class Score(BaseModel):
    model: str
    label: Literal["Identity-directed abuse", "Other CAD category"]
    score: float
    threshold: float
    flagged: bool
    latency_ms: float
    profile: str
    seed: int
    artifact_sha256: str
    context_nodes: list[str]
    evaluated_edges: list[list[str]]
    edge_attention: list[dict] = Field(default_factory=list)


class AnalysisResponse(BaseModel):
    target: str
    redacted_text: str
    predictions: list[Score]
    unavailable: list[str]
    graph: dict
    explanation: list[dict]
    context_impact: list[dict] = Field(default_factory=list)
    threat: "ThreatScore | None" = None
    content: "ContentScore | None" = None


class ThreatScore(BaseModel):
    label: Literal["Threatening language"] = CATEGORY
    score: float
    threshold: float
    flagged: bool
    latency_ms: float
    dataset: str


class ContentScore(BaseModel):
    dataset: Literal["HateXplain"] = "HateXplain"
    category: Literal["normal", "offensive", "hatespeech"]
    scores: dict[str, float]


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    # FastAPI's default validation body may echo user-submitted private text.
    locations = [(error.get("loc"), error.get("type")) for error in exc.errors()]
    LOGGER.warning("Rejected conversation input: %s", locations)
    return JSONResponse({"detail": "Invalid conversation input. Check turn order, participants, text length and model selection."},
                        status_code=422)


@app.middleware("http")
async def response_headers(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


def model_directory(name):
    return FULL_TEXT_DIR if name == "text_full" else existing_model_directory(RUN, name)


@lru_cache(maxsize=len(DEPLOYMENT_MODELS))
def predictor(name, artifact_sha256):
    return Predictor(model_directory(name))


def recommended_model():
    report = metrics()
    available = [key for key in MODEL_NAMES if (model_directory(key) / "manifest.json").is_file()]
    if not available:
        return "text_full" if "text_full" in DEPLOYMENT_MODELS and (FULL_TEXT_DIR / "manifest.json").is_file() else None

    def rank(name):
        model = report["models"].get(name, {})
        return (model.get("validation_macro_f1", -1), model.get("validation_recall", -1),
                -model.get("latency_ms_median", float("inf")))

    return max(available, key=rank)


@app.get("/api/status")
def status():
    return {"run": RUN, "recommended_model": recommended_model(), "retention_minutes": RETENTION, "threat_available": (THREAT_DIR / "manifest.json").is_file(),
            "models": [
        {"id": name, "name": label, "available": (model_directory(name) / "manifest.json").is_file()}
        for name, label in DEPLOYMENT_MODELS.items()
    ]}


@app.get("/api/metrics")
def metrics():
    path = ROOT / "results/metrics" / f"{RUN}.json"
    result = {"run": RUN, "models": {}}
    if path.is_file():
        report = json.loads(path.read_text(encoding="utf-8"))
        result.update({key: report[key] for key in ("profile", "seed", "target_counts", "models")})
    full_path = ROOT / "results/metrics" / f"{FULL_TEXT_RUN}.json"
    if RUN != FULL_TEXT_RUN and full_path.is_file():
        full_report = json.loads(full_path.read_text(encoding="utf-8"))
        if "text" in full_report["models"]:
            result["full_text"] = {"run": FULL_TEXT_RUN, **full_report["models"]["text"]}
    threat_path = ROOT / "results/metrics/threat-civil-v1.json"
    if threat_path.is_file():
        report = json.loads(threat_path.read_text(encoding="utf-8"))
        result["threat"] = {"dataset": report["dataset"], **report["test"]}
    return result


def used_graph(graph, model):
    if model.kind in {"tfidf", "text"}:
        return [], []
    if model.kind == "sequence":
        nodes = pack_text(model.tokenizer, [graph], model.config["max_length"], True,
                          model.config["context_length"], return_context=True)
        return nodes[0], []
    incoming = defaultdict(list)
    for src, dst, relation in graph.edges:
        incoming[dst].append((src, dst, relation))
    frontier = {len(graph.nodes) - 1}
    edges = set()
    for _ in range(3 if model.kind == "gat" else 2):
        layer = {edge for node in frontier for edge in incoming[node]}
        edges.update(layer)
        frontier = {src for src, _, _ in layer}
    used = sorted({src for src, _, _ in edges})
    return [graph.nodes[i].id for i in used], [
        [graph.nodes[src].id, graph.nodes[dst].id, RELATIONS[relation]] for src, dst, relation in sorted(edges)
    ]


@app.post("/api/analyze", response_model=AnalysisResponse)
def analyze(payload: AnalysisRequest):
    messages = [Message(turn.id, "session", redact(turn.text), turn.speaker, i, turn.reply_to)
                for i, turn in enumerate(payload.turns, start=1)]
    target = messages[-1]
    conversation = Conversations(messages)
    comparison = conversation.prefix(target, 8)
    predictions, unavailable, explanation = [], [], []
    threat = content = None
    context_impact = []
    with LOCK:
        if (manifest := HATEXPLAIN_DIR / "manifest.json").is_file():
            try:
                content_model = load_hatexplain(digest(manifest))
                scores = content_model.scores([target.text])[0]
                content = ContentScore(category=HATEXPLAIN_LABELS[int(scores.argmax())],
                                       scores=dict(zip(HATEXPLAIN_LABELS, map(float, scores))))
            except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                unavailable.append("hatexplain")
        try:
            threat_model = load_threat(digest(THREAT_DIR / "manifest.json"))
            start = perf_counter()
            score = threat_model.score(target.text)
            elapsed = (perf_counter() - start) * 1000
            threshold = threat_model.info["threshold"]
            threat = ThreatScore(score=score, threshold=threshold, flagged=score >= threshold,
                                 latency_ms=elapsed, dataset=threat_model.info["dataset"])
            if payload.explain_model == "threat":
                explanation = explain(target.text, threat_model.scores, score)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            unavailable.append("threat")
        for name in payload.models:
            if not (model_directory(name) / "manifest.json").is_file():
                unavailable.append(name)
                continue
            try:
                checksum = digest(model_directory(name) / "manifest.json")
                model = predictor(name, checksum)
                graph = conversation.prefix(target, model.config["window"])
                comparison = graph
                start = perf_counter()
                score = model.score(graph)
                elapsed = (perf_counter() - start) * 1000
                threshold = model.info["threshold"]
                flagged = score >= threshold
                used, edges = used_graph(graph, model)
                predictions.append(Score(model=name, label="Identity-directed abuse" if flagged else "Other CAD category",
                                         score=score, threshold=threshold, flagged=flagged, latency_ms=elapsed,
                                         profile=model.info["profile"], seed=model.info["seed"], artifact_sha256=checksum,
                                         context_nodes=used,
                                         evaluated_edges=edges,
                                         edge_attention=model.edge_attention(graph)
                                         if payload.explain_model == name and model.kind == "gat" else []))
                if payload.explain_model == name:
                    explanation = model.explain(graph, score)
                    if model.kind in {"sage", "rgcn", "gat"}:
                        context_impact = model.relation_impact(graph, score)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                LOGGER.warning("Model artifact or inference unavailable for %s", name)
                unavailable.append(name)
    return AnalysisResponse(
        target=target.id, redacted_text=target.text, predictions=predictions, unavailable=unavailable, threat=threat, content=content,
        graph={"nodes": [{"id": node.id, "speaker": node.speaker, "target": node.id == target.id}
                         for node in comparison.nodes],
               "edges": [[comparison.nodes[src].id, comparison.nodes[dst].id, RELATIONS[rel]]
                         for src, dst, rel in comparison.edges]},
        explanation=explanation, context_impact=context_impact,
    )


DIST = ROOT / "frontend/dist"
if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="workspace")



class LocalBoundary:
    """Limit local JSON requests before validation and suppress request content in errors."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        async def reject(status, detail):
            response = JSONResponse({"detail": detail}, status, headers={"Cache-Control": "no-store"})
            await response(scope, receive, send)

        if scope["type"] != "http" or scope["path"] != "/api/analyze" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        origin = headers.get(b"origin")
        host = headers.get(b"host")
        if origin and origin not in {b"http://" + (host or b""), b"https://" + (host or b"")}:
            return await reject(403, "Send requests from the local workspace.")
        if headers.get(b"content-type", b"").split(b";", 1)[0] != b"application/json":
            return await reject(415, "Send an application/json request.")
        content_length = headers.get(b"content-length")
        if content_length:
            try:
                if int(content_length) > 650_000:
                    return await reject(413, "Conversation exceeds the request limit.")
            except ValueError:
                return await reject(400, "Invalid request length.")
        return await self.app(scope, receive, send)


app.add_middleware(LocalBoundary)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
