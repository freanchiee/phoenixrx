#!/usr/bin/env bash
# PhoenixRx — complete setup, from a fresh machine to a deployed backend and a
# running dashboard.
#
#   ./setup.sh              everything: deps, Modal login, secret, weights, deploy, frontend
#   ./setup.sh deploy       redeploy the backend only (after a code change)
#   ./setup.sh verify       prove the four evidence APIs answer with real records
#   ./setup.sh frontend     install and run the dashboard only
#   ./setup.sh status       show the deployed URL and its /health
#
# Safe to re-run: every step checks whether it is already done.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND="$ROOT/backend"
FRONTEND="$ROOT/frontend"
VENV="$ROOT/.venv"
URL_FILE="$ROOT/.modal_url"
APP_NAME="phoenixrx"

bold() { printf "\033[1m%s\033[0m\n" "$*"; }
info() { printf "  %s\n" "$*"; }
ok()   { printf "\033[32m  ✓ %s\033[0m\n" "$*"; }
warn() { printf "\033[33m  ! %s\033[0m\n" "$*"; }
die()  { printf "\033[31m  ✕ %s\033[0m\n" "$*" >&2; exit 1; }

need() { command -v "$1" >/dev/null 2>&1 || die "$1 is not installed. $2"; }

# --------------------------------------------------------------------------- #
python_env() {
  need python3 "Install Python 3.11 or newer."
  # On macOS, /usr/bin/python3 is a stub that pops the Xcode installer instead
  # of running. Catch that here rather than halfway through the setup.
  if ! python3 -c "import sys; sys.exit(0)" >/dev/null 2>&1; then
    printf "\n"
    warn "python3 on this Mac is Apple's placeholder, not a working Python."
    info "Fix it either way, then re-run ./setup.sh:"
    info "  a) xcode-select --install   and click Install in the dialog (~5 min), or"
    info "  b) install Python 3.12 from python.org/downloads (no Xcode needed)"
    exit 1
  fi
  local pyver; pyver="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
  case "$pyver" in
    3.1[1-9]|3.[2-9]*) ok "python $pyver" ;;
    *) die "Python $pyver is too old. Install 3.11 or newer from python.org/downloads." ;;
  esac
  if [ ! -d "$VENV" ]; then
    bold "Creating a Python environment"
    python3 -m venv "$VENV"
    ok "created $VENV"
  fi
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  python -m pip install --quiet --upgrade pip
  python -m pip install --quiet modal httpx
  ok "modal CLI ready ($(modal --version 2>/dev/null || echo installed))"
}

modal_login() {
  bold "Modal account"
  if modal profile current >/dev/null 2>&1; then
    ok "already signed in as $(modal profile current 2>/dev/null)"
  else
    info "A browser window will open. Sign up or sign in — the Starter plan is free"
    info "and includes \$30/month of credits, which covers this project."
    modal setup
    ok "signed in"
  fi
}

modal_secret() {
  bold "Anthropic API key"
  if modal secret list 2>/dev/null | grep -q "phoenixrx-secrets"; then
    ok "secret phoenixrx-secrets already exists"
    return
  fi
  local key="${ANTHROPIC_API_KEY:-}"
  if [ -z "$key" ]; then
    info "Paste your Anthropic API key (console.anthropic.com → API keys)."
    info "It is stored in Modal, not in this repo, and is not echoed here."
    read -rsp "  ANTHROPIC_API_KEY: " key
    echo
  fi
  [ -n "$key" ] || die "No key given. Re-run when you have one."
  modal secret create phoenixrx-secrets "ANTHROPIC_API_KEY=$key" >/dev/null
  ok "stored as Modal secret phoenixrx-secrets"
}

download_weights() {
  bold "Model weights"
  info "Caching google/cellgemma-e4b (~16 GB) onto a Modal volume."
  info "This runs once. Later deploys and cold starts reuse it."
  if modal volume ls phoenixrx-weights >/dev/null 2>&1 && \
     [ -n "$(modal volume ls phoenixrx-weights 2>/dev/null | sed -n '2p')" ]; then
    ok "weights volume already populated — skipping"
    return
  fi
  ( cd "$BACKEND" && modal run modal_app.py::download_weights )
  ok "weights cached"
}

deploy() {
  bold "Deploying the backend"
  ( cd "$BACKEND" && modal deploy modal_app.py ) 2>&1 | tee /tmp/phoenixrx_deploy.log
  local url
  url="$(grep -oE 'https://[a-z0-9.-]+\.modal\.run' /tmp/phoenixrx_deploy.log | head -1 || true)"
  [ -n "$url" ] || die "Could not find the deployed URL in the output above."
  echo "$url" > "$URL_FILE"
  ok "backend live at $url"

  bold "Checking /health"
  python - "$url" <<'PY'
import json, sys, urllib.request
url = sys.argv[1]
try:
    with urllib.request.urlopen(f"{url}/health", timeout=300) as r:
        h = json.load(r)
except Exception as exc:
    print(f"  ! first request failed ({type(exc).__name__}). A cold start can take"
          f" a few minutes; try {url}/health in a browser.")
    raise SystemExit(0)
gpu = h.get("gpu", {})
print(f"  GPU        : {gpu.get('name') or gpu.get('reason')}")
print(f"  model      : {h['model']['id']} loaded={h['model']['loaded']}")
print(f"  agent key  : {'present' if h['agent']['api_key_present'] else 'MISSING'}")
print(f"  cached runs: {h.get('cached_runs')}")
PY
}

write_env() {
  [ -f "$URL_FILE" ] || return 0
  local url; url="$(cat "$URL_FILE")"
  printf 'NEXT_PUBLIC_BACKEND_URL=%s\n' "$url" > "$FRONTEND/.env.local"
  ok "wrote frontend/.env.local — the dashboard will connect on load"
}

verify() {
  bold "Verifying the evidence APIs"
  info "These calls go out from this machine to Europe PMC, ClinicalTrials.gov,"
  info "Open Targets and ChEMBL. The identifiers printed are real records."
  python -m pip install --quiet httpx
  ( cd "$BACKEND" && python verify_apis.py )
}

frontend() {
  bold "Frontend"
  need npm "Install Node.js 20 or newer from nodejs.org."
  ( cd "$FRONTEND" && npm install --no-audit --no-fund )
  write_env
  ok "ready"
  bold "Starting the dashboard on http://localhost:3000"
  info "Press Ctrl-C to stop."
  ( cd "$FRONTEND" && npm run dev )
}

status() {
  [ -f "$URL_FILE" ] || die "No deployment recorded yet. Run ./setup.sh first."
  local url; url="$(cat "$URL_FILE")"
  bold "Deployed backend"
  info "$url"
  curl -fsS "$url/health" | python -m json.tool || warn "health check failed"
}

# --------------------------------------------------------------------------- #
case "${1:-all}" in
  all)
    bold "PhoenixRx setup"
    python_env
    modal_login
    modal_secret
    download_weights
    deploy
    verify || warn "an API check failed — see above; the deploy itself is fine"
    frontend
    ;;
  deploy)   python_env; deploy; write_env ;;
  verify)   python_env; verify ;;
  frontend) frontend ;;
  status)   python_env; status ;;
  *) die "Unknown command '${1}'. Use: all | deploy | verify | frontend | status" ;;
esac
