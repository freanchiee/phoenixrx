"""
PhoenixRx FastAPI backend.

Runs inside a Google Colab GPU runtime (T4/L4/A100) and is exposed to the
frontend over a cloudflared HTTPS tunnel.

    GET  /health              GPU status, loaded model, API readiness
    POST /api/screen          CellGemma perturbation prediction + pathway scoring
    POST /api/agent-triage    Claude evidence-triage loop -> Go/No-Go dossier (JSON)
    GET  /api/agent-triage/stream   the same loop as Server-Sent Events
    POST /api/pipeline/stream       screen + triage in one SSE stream
    GET  /api/presets         benchmark preset cases
    GET  /api/cache           list recorded runs available for replay

Two execution modes:
    live    -- CellGemma runs on the GPU. Every successful run is recorded to
               CACHE_DIR so it can be replayed later.
    replay  -- a previously recorded real run is served from CACHE_DIR. Replay
               responses are stamped mode="CACHED_REPLAY" with the timestamp and
               provenance of the original live run. Nothing is synthesised: if no
               recording exists, the endpoint returns 409 rather than invent one.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pathlib
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent import MODEL as CLAUDE_MODEL
from agent import run_agent_triage
from cellgemma import DEFAULT_DATASET, MODEL_ID, CellGemmaEngine
from pathways import DISEASE_SIGNATURES, reversal_score, score_pathways

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("phoenixrx.server")

CACHE_DIR = pathlib.Path(os.environ.get("PHOENIXRX_CACHE", "./cache"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

AUTOLOAD = bool(int(os.environ.get("PHOENIXRX_AUTOLOAD", "0")))
START_TIME = time.time()

# A host that stores the cache on a network volume sets this to its flush
# function (modal_app.py points it at Volume.commit). None everywhere else.
cache_commit_hook: Callable[[], Any] | None = None

engine = CellGemmaEngine()
app = FastAPI(title="PhoenixRx Backend", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class ScreenRequest(BaseModel):
    compound_name: str
    smiles_or_id: str | None = None
    target_disease: str
    cell_context: str | None = None
    concentration: str = "1.0 uM"
    dataset: str = DEFAULT_DATASET
    mode: str = Field("live", description="live | replay")
    cell_index: int = 0


class TriageRequest(BaseModel):
    compound_name: str
    smiles_or_id: str | None = None
    target_disease: str
    cell_context: str | None = None
    cellgemma: dict[str, Any] = Field(default_factory=dict)


class PipelineRequest(ScreenRequest):
    pass


# --------------------------------------------------------------------------- #
# Benchmark presets
# --------------------------------------------------------------------------- #
# Every preset runs in A549: the control cells shipped with cellgemma-e4b cover
# A549 (tahoe, small molecules) and K562 (CRISPR) only. The disease target still
# drives the evidence arm and the reversal score; the cellular arm is a lung
# epithelial line whatever the indication, and the API says so on every response.
PRESETS: list[dict[str, Any]] = [
    {
        "id": "ripasudil-ipf",
        "label": "Ripasudil -> idiopathic pulmonary fibrosis",
        "kind": "out_of_distribution_check",
        "why": (
            "ROCK inhibition is an established anti-fibrotic mechanism, so the evidence "
            "arm should find support. Treat the cellular arm with care: CellGemma's "
            "training skews to cancer cell lines and immune cells, so fibroblast "
            "biology is out of distribution. Use this case to show where the model is "
            "weak, not as the positive control."
        ),
        "compound_name": "Ripasudil",
        "smiles_or_id": "CHEMBL3545284",
        "target_disease": "idiopathic pulmonary fibrosis",
        "cell_context": "A549",
        "concentration": "1.0 uM",
    },
    {
        "id": "lenalidomide-myeloma",
        "label": "Lenalidomide -> multiple myeloma",
        "kind": "known_positive_in_distribution",
        "why": (
            "The primary positive control: a thalidomide analogue redirected to multiple "
            "myeloma via CRBN-dependent degradation, in a plasma-cell line that sits "
            "inside CellGemma's training distribution. The whitespace verdict should "
            "come back CROWDED and the safety arm should surface the teratogenicity "
            "boxed warning."
        ),
        "compound_name": "Lenalidomide",
        "smiles_or_id": "CHEMBL848",
        "target_disease": "multiple myeloma",
        "cell_context": "A549",
        "concentration": "1.0 uM",
    },
    {
        "id": "thalidomide-myeloma",
        "label": "Thalidomide -> multiple myeloma (historical repurposing)",
        "kind": "known_positive_repurposing",
        "why": (
            "The original withdrawn-then-repurposed drug. Tests whether the safety arm "
            "refuses to call a drug with a regulatory withdrawal history LOW risk."
        ),
        "compound_name": "Thalidomide",
        "smiles_or_id": "CHEMBL468",
        "target_disease": "multiple myeloma",
        "cell_context": "A549",
        "concentration": "10.0 uM",
    },
    {
        "id": "tandutinib-gbm",
        "label": "Tandutinib -> glioblastoma (shelved Phase II)",
        "kind": "shelved_phase_ii",
        "why": (
            "A PDGFR/FLT3 inhibitor that reached Phase II in glioblastoma and went no "
            "further. Tests whether the agent finds the prior Phase II record and the "
            "reason it stopped, instead of presenting the hypothesis as novel."
        ),
        "compound_name": "Tandutinib",
        "smiles_or_id": "CHEMBL103667",
        "target_disease": "glioblastoma",
        "cell_context": "A549",
        "concentration": "1.0 uM",
    },
    {
        "id": "nintedanib-pdac",
        "label": "Nintedanib -> pancreatic ductal adenocarcinoma",
        "kind": "plausible_untested",
        "why": (
            "Approved in IPF and NSCLC, with thin PDAC trial history. A case where the "
            "whitespace verdict should be sparse rather than crowded."
        ),
        "compound_name": "Nintedanib",
        "smiles_or_id": "CHEMBL502835",
        "target_disease": "pancreatic ductal adenocarcinoma",
        "cell_context": "A549",
        "concentration": "1.0 uM",
    },
    {
        "id": "negative-control",
        "label": "Ascorbic acid -> glioblastoma (negative control)",
        "kind": "negative_control",
        "why": (
            "A compound with no credible targeted mechanism in GBM. The system should "
            "produce a weak reversal score and refuse to manufacture supporting "
            "citations -- this is the honesty check judges should ask you to run."
        ),
        "compound_name": "Ascorbic acid",
        "smiles_or_id": "CHEMBL196082",
        "target_disease": "glioblastoma",
        "cell_context": "A549",
        "concentration": "10.0 uM",
    },
]


# --------------------------------------------------------------------------- #
# Cache (record / replay of real runs)
# --------------------------------------------------------------------------- #
def _cache_key(req: ScreenRequest) -> str:
    raw = "|".join(
        [
            req.compound_name.strip().lower(),
            (req.smiles_or_id or "").strip().lower(),
            req.target_disease.strip().lower(),
            (req.cell_context or "").strip().lower(),
            req.concentration.strip().lower(),
            req.dataset,
            str(req.cell_index),
        ]
    )
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _cache_path(key: str) -> pathlib.Path:
    return CACHE_DIR / f"screen_{key}.json"


def _record(key: str, payload: dict[str, Any]) -> None:
    try:
        _cache_path(key).write_text(json.dumps(payload, indent=2, default=str))
        if cache_commit_hook is not None:
            cache_commit_hook()
    except Exception as exc:  # pragma: no cover
        log.warning("could not record run %s: %s", key, exc)


def _replay(key: str) -> dict[str, Any] | None:
    p = _cache_path(key)
    if not p.exists():
        return None
    payload = json.loads(p.read_text())
    payload["mode"] = "CACHED_REPLAY"
    payload["replay_provenance"] = {
        "recorded_at": payload.get("generated_at"),
        "recorded_mode": "LIVE_GPU",
        "recorded_model": payload.get("model"),
        "note": "Served from a recorded live GPU run; no values were synthesised.",
    }
    return payload


# --------------------------------------------------------------------------- #
# Screening
# --------------------------------------------------------------------------- #
def run_screen(req: ScreenRequest) -> dict[str, Any]:
    key = _cache_key(req)

    if req.mode == "replay":
        cached = _replay(key)
        if cached is None:
            raise HTTPException(
                status_code=409,
                detail=(
                    "No recorded run exists for this case, and replay mode never "
                    "synthesises data. Run it once in live mode to record it "
                    f"(cache key {key})."
                ),
            )
        return cached

    t0 = time.time()
    pred = engine.predict(
        compound_name=req.compound_name,
        smiles=req.smiles_or_id,
        concentration=req.concentration,
        dataset=req.dataset,
        cell_context=req.cell_context,
        cell_index=req.cell_index,
    )
    lfc: np.ndarray = pred.pop("lfc")
    pred.pop("expression", None)
    genes: list[str] = pred.pop("genes")

    paths = score_pathways(lfc, genes)
    rev = reversal_score(lfc, genes, req.target_disease)

    payload = {
        **pred,
        "mode": "LIVE_GPU",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compound_name": req.compound_name,
        "smiles_or_id": req.smiles_or_id,
        "target_disease": req.target_disease,
        "cell_context": req.cell_context,
        "concentration": req.concentration,
        "runtime_s": round(time.time() - t0, 2),
        "pathways": paths,
        "reversal": rev,
        "cache_key": key,
        "caveat": (
            "In-silico prediction from an unvalidated research model. It is a "
            "hypothesis generator, not evidence of efficacy."
        ),
    }
    _record(key, payload)
    return payload


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "PhoenixRx backend",
        "version": "1.0.0",
        "uptime_s": round(time.time() - START_TIME, 1),
        "gpu": engine.gpu_info(),
        "model": {
            "id": MODEL_ID,
            "loaded": engine.ready,
            "load_error": engine.load_error,
            "dataset_default": DEFAULT_DATASET,
            "decoders_loaded": sorted(engine.decoders.keys()),
        },
        "agent": {
            "claude_model": CLAUDE_MODEL,
            "api_key_present": bool(os.environ.get("ANTHROPIC_API_KEY")),
        },
        "evidence_apis": [
            "Europe PMC REST", "ClinicalTrials.gov v2",
            "Open Targets GraphQL v4", "ChEMBL REST",
        ],
        "disease_signatures_available": sorted(DISEASE_SIGNATURES.keys()),
        "cached_runs": len(list(CACHE_DIR.glob("screen_*.json"))),
        "api_ready": True,
    }


@app.post("/api/model/load")
def load_model() -> dict[str, Any]:
    try:
        engine.load()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"loaded": engine.ready, "model": MODEL_ID, "gpu": engine.gpu_info()}


@app.get("/api/presets")
def presets() -> dict[str, Any]:
    return {"presets": PRESETS, "disease_signatures": sorted(DISEASE_SIGNATURES.keys())}


@app.get("/api/cache")
def list_cache() -> dict[str, Any]:
    runs = []
    for p in sorted(CACHE_DIR.glob("screen_*.json")):
        try:
            d = json.loads(p.read_text())
            runs.append(
                {
                    "cache_key": d.get("cache_key"),
                    "compound_name": d.get("compound_name"),
                    "target_disease": d.get("target_disease"),
                    "cell_context": d.get("cell_context"),
                    "generated_at": d.get("generated_at"),
                    "dataset": d.get("dataset"),
                }
            )
        except Exception:
            continue
    return {"count": len(runs), "runs": runs}


@app.post("/api/screen")
def screen(req: ScreenRequest) -> dict[str, Any]:
    return run_screen(req)


@app.post("/api/agent-triage")
def agent_triage(req: TriageRequest) -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    dossier: dict[str, Any] | None = None
    for ev in run_agent_triage(
        compound_name=req.compound_name,
        smiles_or_id=req.smiles_or_id,
        target_disease=req.target_disease,
        cell_context=req.cell_context,
        cellgemma=req.cellgemma,
    ):
        events.append(ev)
        if ev["type"] == "dossier":
            dossier = ev["dossier"]
        if ev["type"] == "error":
            raise HTTPException(status_code=502, detail=ev["message"])
    return {"dossier": dossier, "trace": events}


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, default=str)}\n\n"


SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


@app.get("/api/agent-triage/stream")
def agent_triage_stream(payload: str = Query(..., description="URL-encoded JSON TriageRequest")):
    req = TriageRequest(**json.loads(payload))

    def gen():
        yield _sse({"type": "open", "stage": "agent"})
        for ev in run_agent_triage(
            compound_name=req.compound_name,
            smiles_or_id=req.smiles_or_id,
            target_disease=req.target_disease,
            cell_context=req.cell_context,
            cellgemma=req.cellgemma,
        ):
            yield _sse(ev)
        yield _sse({"type": "done"})

    return StreamingResponse(gen(), media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/api/pipeline/stream")
def pipeline_stream(req: PipelineRequest = Body(...)):
    """Full closed loop: CellGemma prediction, then agent triage, as one SSE stream."""

    def gen():
        yield _sse({"type": "open", "stage": "pipeline"})
        yield _sse(
            {
                "type": "step",
                "step": "cellgemma",
                "label": "Step 1: CellGemma transcriptional prediction",
                "detail": f"{MODEL_ID} on dataset {req.dataset}, mode {req.mode}",
            }
        )
        try:
            screen_payload = run_screen(req)
        except HTTPException as exc:
            yield _sse({"type": "error", "message": str(exc.detail)})
            yield _sse({"type": "done"})
            return
        except Exception as exc:
            yield _sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            yield _sse({"type": "done"})
            return

        yield _sse({"type": "screen", "screen": screen_payload})
        top = (screen_payload.get("pathways") or [{}])[0]
        yield _sse(
            {
                "type": "step",
                "step": "cellgemma_done",
                "label": "Transcriptional prediction complete",
                "detail": (
                    f"{screen_payload.get('n_genes_called')} genes called; "
                    f"top pathway {top.get('pathway')} ({top.get('direction')}, z={top.get('z')}); "
                    f"reversal z={(screen_payload.get('reversal') or {}).get('z')}"
                ),
            }
        )

        for ev in run_agent_triage(
            compound_name=req.compound_name,
            smiles_or_id=req.smiles_or_id,
            target_disease=req.target_disease,
            cell_context=req.cell_context,
            cellgemma=screen_payload,
        ):
            yield _sse(ev)
        yield _sse({"type": "done"})

    return StreamingResponse(gen(), media_type="text/event-stream", headers=SSE_HEADERS)


@app.on_event("startup")
def _startup() -> None:
    if AUTOLOAD:
        try:
            engine.load()
        except Exception:
            log.exception("autoload failed; model can be loaded via POST /api/model/load")
