# PhoenixRx — Agentic Drug Repurposing & Cellular Triage

A closed-loop R&D triage system for **LSHC Innovate 2026**, theme *Reimagining Drug
Discovery and Development*.

It answers one question a reviewer actually has to answer: **should this compound get
wet-lab resource in this indication, or not?** It answers it with a verifiable paper
trail, and it is built so it cannot fake one.

```
compound + disease
      │
      ▼
┌─────────────────────────────────────────────────────────────────┐
│ 1. In-silico cellular perturbation                              │
│    google/cellgemma-e4b on a serverless L4 GPU                  │
│    → ranked up/down genes → ExpressionDecoder → log-fold change  │
│    → permutation-tested pathway enrichment                      │
│    → CMap-style disease-signature reversal score                │
└─────────────────────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────────────────────┐
│ 2. Agentic evidence triage (Claude tool use, FutureHouse shape)  │
│    Europe PMC · ClinicalTrials.gov v2 · Open Targets · ChEMBL    │
│    → mechanism, prior clinical failures, safety, whitespace      │
└─────────────────────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────────────────────┐
│ 3. Go/No-Go dossier, with a citation gate enforced in code       │
└─────────────────────────────────────────────────────────────────┘
```

## What makes this not a demo

Three things, and they are the things to show the judges:

1. **Live APIs, not fixtures.** Every PMID, NCT ID and ChEMBL ID in the output comes
   from a request made during the run. `python backend/verify_apis.py` prints real
   records from all four APIs so you can click them on stage; notebook §6 does the
   same inside Colab.
2. **A citation gate the model cannot talk its way past.** The agent is told to cite
   real identifiers. Then `agent.validate_citations` checks every identifier in the
   submitted dossier against the identifiers the tools actually returned. Anything
   unverifiable is moved to `rejected_unverifiable_citations` and the dossier is
   stamped `citation_integrity: "FAILED"` — visibly, in the UI. Zero citations forces
   `evidence_status: "NOVEL_UNVERIFIED"`.
3. **Scores are withheld rather than guessed.** No curated signature for the disease?
   `cellular_score` comes back `null` with a reason, not a number. Replay mode with no
   recording? HTTP 409, not synthetic data.

Ask a judge to run the **negative control** preset (ascorbic acid → glioblastoma).
A system that invents support for that is the system they should not fund.

## Repository layout

```
phoenixrx/
├── setup.sh                   one command: deps, deploy, verify, run the dashboard
├── backend/
│   ├── modal_app.py           deploy the whole backend to a serverless GPU (primary)
│   ├── cellgemma.py           CellGemma + ExpressionDecoder wrapper
│   ├── pathways.py            pathway enrichment + disease-signature reversal
│   ├── evidence.py            the four deterministic API tools + their tool schemas
│   ├── agent.py               Claude tool-use loop, dossier schema, citation gate
│   ├── server.py              FastAPI app, SSE streaming, record/replay cache
│   ├── verify_apis.py         prove the four evidence APIs return real records
│   ├── test_logic.py          offline tests (no GPU, no network) — 8 tests
│   └── requirements.txt
├── phoenixrx_kaggle.ipynb     run the whole backend on Kaggle's free GPU
├── deploy_from_notebook.ipynb deploy to Modal from Kaggle or Colab, no local setup
├── backend_colab.ipynb        Colab fallback: same modules, tunnel instead of a URL
└── frontend/                  Next.js 15 + React 19 + Tailwind dashboard
    ├── app/page.tsx           connection bar, presets, case form, trace, dossier
    ├── components/            ConnectionBar, TracePanel, PathwayChart, DossierView
    └── lib/                   typed API client (SSE over fetch) and types
```

## Setup

### 0. The one-command path

```bash
./setup.sh
```

Creates a Python environment, installs and signs you into Modal, stores your
Anthropic key as a Modal secret, caches the model weights, deploys the backend,
prints the live URL, verifies the four evidence APIs, writes
`frontend/.env.local`, and starts the dashboard. It is safe to re-run: each step
checks whether it is already done.

Afterwards: `./setup.sh deploy` to push a code change, `./setup.sh verify` to
re-prove the APIs before a demo, `./setup.sh status` to show the URL and its
health, `./setup.sh frontend` to just run the dashboard.

The sections below are the same thing by hand, if you would rather see each step.

### 1. Backend (Modal — one deployed URL, no tunnel)

The backend runs as a serverless GPU app: a permanent HTTPS URL, asleep when
nobody is using it, billed by the second (~$0.74 per L4 GPU-hour, against $30 a
month of free credits on the Starter plan).

```bash
pip install modal
modal setup                                                   # browser login
modal secret create phoenixrx-secrets ANTHROPIC_API_KEY=sk-ant-...

cd backend
modal run modal_app.py::download_weights   # once: cache the model (~16 GB)
modal deploy modal_app.py                  # prints the public URL
```

`modal serve modal_app.py` does the same with live reload while you are editing.
`modal run modal_app.py` hits `/health` on the deployment and prints the result.

What the deploy sets up for you: an L4 container, the model weights on a
persistent volume so cold starts do not re-download them, a second volume for
recorded runs so replay survives restarts, and a five-minute idle window before
the container sleeps. Set `PHOENIXRX_MIN_CONTAINERS=1` before deploying to keep
one warm through a presentation.

### 1b. Backend (Kaggle — nothing installed locally)

`phoenixrx_kaggle.ipynb` runs the whole backend on Kaggle's free GPU, with a
`cloudflared` tunnel for the URL. No Modal account, no local Python.

1. New Kaggle notebook → right-hand panel: **Accelerator GPU T4 x2**, **Internet On**
   (needs a verified phone number on the Kaggle account).
2. The code clones itself from the public repo — nothing to upload.
3. **File → Import Notebook** → `phoenixrx_kaggle.ipynb`, then run the cells.

The URL lives as long as the session, up to about nine GPU hours, and Kaggle stops
an idle session after ~20 minutes. Good for building and for a demo you run
yourself; §9 of that notebook deploys to Modal from the same place if you want a
URL that is still there tomorrow.

`deploy_from_notebook.ipynb` is the other way round: a CPU-only notebook that does
nothing but push the backend to Modal.

### 1c. Backend (Colab fallback)

`backend_colab.ipynb` runs the same five modules behind a cloudflared tunnel, if
you need a GPU without a Modal account. Run §1–§7, then copy the printed
`https://….trycloudflare.com` URL. §6 prints live PMIDs and NCT IDs either way,
and §9 records the presets for offline replay.

### 2. Frontend (local or Vercel)

```bash
cd frontend
npm install
npm run dev          # http://localhost:3000
```

Paste the backend URL into the connection bar and press **Connect** — or put it
in `.env.local` as `NEXT_PUBLIC_BACKEND_URL` (see `.env.example`) and the
dashboard connects on load with nothing to paste. The URL is also remembered in
`localStorage` between visits. The dot goes
green when the GPU is up and `ANTHROPIC_API_KEY` is set; amber means connected but
not fully ready, and it says which half is missing.

Deploy to Vercel as-is: set `NEXT_PUBLIC_BACKEND_URL` to the Modal URL in the
project's environment variables, or leave it unset and type the URL in the UI.
No CORS setup is needed beyond the `allow_origins=["*"]` the server already sends.

### 2b. When something breaks: the doctor

```bash
cd backend
python doctor.py              # inspect every model file, run a prediction, report
python doctor.py --push       # also commit the report to diagnostics/ in this repo
```

It reports the real shapes of the model's files, which vary by dataset and do not
always match the model card, then runs a prediction and the evidence APIs,
catching each failure with its traceback instead of stopping at the first. One
run answers what five round trips of copy-pasting a traceback would.

`--push` needs a GitHub token in `GITHUB_TOKEN`; on Kaggle put it in Add-ons →
Secrets. Use a fine-grained PAT scoped to this repo with Contents: read and write.

### 3. Run the offline tests

```bash
cd backend
pip install -r requirements.txt
python test_logic.py
```

Eight tests cover pathway enrichment, reversal direction, score withholding, gene
parsing, decoder feature assembly and the citation gate. They need no GPU and no
network, so they run in CI or on a laptop. Current state: **8/8 passing.**

## API

| Endpoint | What it does |
|---|---|
| `GET /health` | GPU, loaded model, decoders, agent readiness, cached-run count |
| `POST /api/model/load` | load CellGemma on demand |
| `GET /api/presets` | benchmark cases, including the negative control |
| `POST /api/screen` | CellGemma prediction + pathway scoring + reversal score |
| `POST /api/agent-triage` | evidence agent, blocking, returns dossier + trace |
| `GET /api/agent-triage/stream` | the same loop as SSE |
| `POST /api/pipeline/stream` | **the one the UI uses** — screen then triage, as one SSE stream |
| `GET /api/cache` | recorded runs available for replay |

### Dossier shape

`recommendation` (GO / CONDITIONAL_GO / NO_GO), `headline`, `cellular_score`,
`evidence_score`, `evidence_status`, `safety_risk_level`, `safety_rationale`,
`ip_trial_whitespace`, `whitespace_rationale`, `mechanistic_hypothesis`,
`supporting_citations[]`, `contradicting_or_risk_citations[]`,
`rejected_unverifiable_citations[]`, `recommended_wet_lab_assay{}`,
`key_uncertainties[]`, `citation_integrity`, `audit_log[]`.

Download it as JSON or print to PDF from the dossier header.

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | required for the evidence agent |
| `PHOENIXRX_CLAUDE_MODEL` | `claude-opus-5-5` | agent model |
| `CELLGEMMA_MODEL_ID` | `google/cellgemma-e4b` | |
| `CELLGEMMA_DATASET` | `tahoe` | the sample control file ships `tahoe` (drugs) and `k562` (CRISPR) only |
| `CELLGEMMA_4BIT` | `0` | set `1` on a T4 |
| `PHOENIXRX_CACHE` | `./cache` | record/replay directory |
| `PHOENIXRX_GMT` | — | point at an MSigDB/Reactome `.gmt` to replace the built-in gene sets |
| `PHOENIXRX_MAX_TURNS` | `14` | agent turn ceiling |
| `PHOENIXRX_AUTOLOAD` | `0` | load the model at server startup |
| `PHOENIXRX_GPU` | `L4` | Modal GPU type: `L4`, `A10`, `L40S`, `A100-40GB`, … |
| `PHOENIXRX_MIN_CONTAINERS` | `0` | set `1` to keep a container warm during a demo |
| `NEXT_PUBLIC_BACKEND_URL` | — | frontend: connect to this backend on load |

## Known limits — say these before a judge finds them

- **The built-in gene sets are compact curated subsets**, not full MSigDB. Each one
  carries its `source` string and appears in the UI. Set `PHOENIXRX_GMT` for the real
  collections; the scoring code does not change.
- **The disease signatures are literature-anchored consensus sets**, not patient-level
  differential expression. Seven diseases are covered; anything else gets pathway
  scoring only, and the cellular score is withheld.
- **Every prediction runs in A549.** The control cells shipped with the model cover
  A549 (tahoe, small molecules) and K562 (CRISPR) only, so that lung epithelial line
  is the cellular context whatever indication you ask about. The API returns
  `cell_line_simulated` and a `cell_context_warning` on every response, the dashboard
  shows both, and the agent is told to weigh it. Raise it yourself before a judge
  does: the evidence arm is indication-specific, the cellular arm is not.
- **CellGemma's training skews to cancer cell lines and immune cells.** Non-oncology
  indications are out of distribution. The Lenalidomide → multiple myeloma preset is
  the positive control; Ripasudil → IPF is in the set deliberately as the weak case,
  so you raise the limitation before a judge does.
- **CellGemma is a research model.** Its output is a hypothesis, and the system says so
  in the prompt, the API payload and the UI. No part of this is clinical advice.
- **The agent's `evidence_score` is a judgement, not a measurement.** The citation gate
  makes the *evidence* auditable; the weighting is still an LLM's.
- **Replay is a recording, not a simulation.** It exists so a dropped tunnel does not
  kill the demo, and it refuses to serve a case nobody recorded.

## Credits

`google/cellgemma-e4b` (Google DeepMind, Apache 2.0, built on Gemma 4 E4B).
Evidence from Europe PMC, ClinicalTrials.gov, the Open Targets Platform and ChEMBL.
Agent pattern after FutureHouse's Robin/Kosmos shape: deterministic tools, a model
that only orchestrates them.
