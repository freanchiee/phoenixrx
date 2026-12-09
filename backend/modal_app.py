"""
PhoenixRx on Modal — the whole backend as one deployed HTTPS endpoint.

This replaces the Colab notebook. There is no tunnel, no re-upload, and no
runtime that dies mid-demo: `modal deploy` gives a permanent URL the frontend
talks to, the container sleeps when nobody is using it, and GPU time is billed
by the second.

    pip install modal
    modal setup
    modal secret create phoenixrx-secrets ANTHROPIC_API_KEY=sk-ant-...
    cd backend
    modal deploy modal_app.py        # prints the public URL
    modal serve  modal_app.py        # same thing, live-reloading, for development

First deploy, run this once so cold starts do not pay for the download:

    modal run modal_app.py::download_weights

Everything else — the CellGemma wrapper, pathway scoring, the evidence tools,
the agent loop, the FastAPI routes — is the same code the notebook ran.
"""

from __future__ import annotations

import os

import modal

APP_NAME = "phoenixrx"
GPU = os.environ.get("PHOENIXRX_GPU", "L4")  # L4 (24 GB) fits cellgemma-e4b in bf16
MODEL_ID = "google/cellgemma-e4b"
MODEL_REVISION = os.environ.get("CELLGEMMA_REVISION", "main")

HF_CACHE = "/cache/huggingface"
RUN_CACHE = "/cache/runs"

# Model weights, and recorded runs for replay, survive container restarts.
weights_volume = modal.Volume.from_name("phoenixrx-weights", create_if_missing=True)
runs_volume = modal.Volume.from_name("phoenixrx-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.9.1",
        "transformers>=4.57",
        "accelerate>=1.0",
        "safetensors>=0.4",
        "huggingface_hub[hf_transfer]>=0.26",
        "numpy>=1.26",
        "fastapi[standard]>=0.115",
        "pydantic>=2.9",
        "httpx>=0.27",
        "anthropic>=0.40",
    )
    .env(
        {
            "HF_HOME": HF_CACHE,
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "CELLGEMMA_MODEL_ID": MODEL_ID,
            "CELLGEMMA_DATASET": os.environ.get("CELLGEMMA_DATASET", "tahoe"),
            "CELLGEMMA_4BIT": "0",  # an L4 holds bf16; no quantisation needed
            "PHOENIXRX_CACHE": RUN_CACHE,
            "PHOENIXRX_CLAUDE_MODEL": os.environ.get("PHOENIXRX_CLAUDE_MODEL", "claude-opus-5-5"),
        }
    )
    # The backend modules live beside this file, outside a package, so name them.
    .add_local_python_source("cellgemma", "pathways", "evidence", "agent", "server")
)

app = modal.App(APP_NAME, image=image)

# ANTHROPIC_API_KEY, and HF_TOKEN if your account needs one for Gemma downloads.
secrets = [modal.Secret.from_name("phoenixrx-secrets", required_keys=["ANTHROPIC_API_KEY"])]


@app.function(
    volumes={HF_CACHE: weights_volume},
    timeout=60 * 60,
    secrets=secrets,
)
def download_weights() -> None:
    """Pull the model into the weights volume once, so cold starts are quick."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(MODEL_ID, revision=MODEL_REVISION)
    weights_volume.commit()
    print(f"cached {MODEL_ID} at {path}")


@app.cls(
    gpu=GPU,
    volumes={HF_CACHE: weights_volume, RUN_CACHE: runs_volume},
    secrets=secrets,
    timeout=60 * 60,          # a full triage run streams for minutes
    # Idle GPU time is still billed, so on a small credit balance keep this
    # short. Weights come from the volume, so a cold start is seconds, not the
    # original download. Raise it to 300 right before a live demo.
    scaledown_window=int(os.environ.get("PHOENIXRX_SCALEDOWN", "90")),
    min_containers=int(os.environ.get("PHOENIXRX_MIN_CONTAINERS", "0")),
)
@modal.concurrent(max_inputs=4)
class PhoenixRxBackend:
    @modal.enter()
    def load(self) -> None:
        """Runs once per container: load CellGemma before the first request."""
        import server

        os.makedirs(RUN_CACHE, exist_ok=True)
        # Persist each recorded run so replay mode survives a container restart.
        server.cache_commit_hook = runs_volume.commit
        try:
            server.engine.load()
            print("CellGemma loaded:", server.engine.gpu_info())
        except Exception as exc:
            # Keep serving: /health reports the failure and the UI shows it,
            # rather than the whole endpoint 500ing on a weight-download blip.
            print(f"CellGemma load failed, serving degraded: {type(exc).__name__}: {exc}")

    @modal.exit()
    def flush(self) -> None:
        runs_volume.commit()

    @modal.asgi_app()
    def api(self):
        import server

        return server.app


@app.local_entrypoint()
def smoke() -> None:
    """`modal run modal_app.py` — check the deployment answers and has a GPU."""
    import json
    import urllib.request

    url = PhoenixRxBackend().api.get_web_url()
    with urllib.request.urlopen(f"{url}/health", timeout=120) as r:
        health = json.load(r)
    print(json.dumps(health, indent=2))
    print("\nFrontend connection URL:", url)
