#!/usr/bin/env bash
# Deploy the backend image to a Hugging Face Docker Space (free CPU tier).
# Prereqs (once, by you): `uv tool install huggingface_hub` (gives `hf`), `hf auth login`,
# and `make train` so data/artifacts exists.
#   HF_SPACE=<user>/pulse-feed-api ./scripts/deploy_hf.sh
set -euo pipefail
: "${HF_SPACE:?set HF_SPACE=<user>/<space-name>}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -r "$STAGE"' EXIT

test -f "$ROOT/data/artifacts/tower.npz" || { echo "no artifacts: run make train first" >&2; exit 1; }
mkdir -p "$STAGE/backend" "$STAGE/data"
cp "$ROOT/Dockerfile" "$ROOT/.dockerignore" "$STAGE/"
cp "$ROOT/backend/pyproject.toml" "$ROOT/backend/uv.lock" "$STAGE/backend/"
rsync -a --exclude __pycache__ "$ROOT/backend/pulse" "$STAGE/backend/"
rsync -a --exclude versions --exclude 'freshness_base.pt' "$ROOT/data/artifacts" "$STAGE/data/"
cat > "$STAGE/README.md" <<MD
---
title: Pulse Feed API
sdk: docker
app_port: 7860
pinned: false
---
Backend for Pulse Feed (real-time short-video recommender on KuaiRand-Pure).
MD

hf repos create "$HF_SPACE" --repo-type space --space-sdk docker --public --exist-ok
hf upload "$HF_SPACE" "$STAGE" . --repo-type space --commit-message "deploy $(git -C "$ROOT" rev-parse --short HEAD)"
echo "API: https://${HF_SPACE/\//-}.hf.space  (set PULSE_CORS_ORIGINS in the Space settings to your Vercel URL)"
