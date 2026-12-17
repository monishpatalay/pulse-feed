#!/usr/bin/env bash
# Deploy the backend to Google Cloud Run (built remotely by Cloud Build; no local Docker).
# Prereqs (once, by you): `brew install --cask google-cloud-sdk`, `gcloud auth login`, a project
# with billing linked, and `make train` so data/artifacts exists.
#   GCP_PROJECT=<project-id> ./scripts/deploy_cloudrun.sh
set -euo pipefail
: "${GCP_PROJECT:?set GCP_PROJECT=<project-id>}"
REGION="${GCP_REGION:-us-central1}"
SERVICE="${SERVICE:-pulse-feed-api}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -r "$STAGE"' EXIT

test -f "$ROOT/data/artifacts/tower.npz" || { echo "no artifacts: run make train first" >&2; exit 1; }
mkdir -p "$STAGE/backend" "$STAGE/data"
cp "$ROOT/Dockerfile" "$ROOT/.dockerignore" "$STAGE/"
cp "$ROOT/backend/pyproject.toml" "$ROOT/backend/uv.lock" "$STAGE/backend/"
rsync -a --exclude __pycache__ "$ROOT/backend/pulse" "$STAGE/backend/"
rsync -a --exclude versions --exclude 'freshness_base.pt' "$ROOT/data/artifacts" "$STAGE/data/"

# ponytail: max-instances 1 because user state, the event bus and the online model live in
# process memory; more instances would split them. Scale-to-zero keeps it in the free tier,
# at the price of a cold start and a reset to the base model after idle periods.
gcloud run deploy "$SERVICE" \
  --project "$GCP_PROJECT" --region "$REGION" --source "$STAGE" \
  --allow-unauthenticated --memory 2Gi --cpu 1 --cpu-boost \
  --min-instances 0 --max-instances 1 --timeout 3600 \
  --quiet
gcloud run services describe "$SERVICE" --project "$GCP_PROJECT" --region "$REGION" \
  --format 'value(status.url)'
