#!/usr/bin/env bash
# API for the browser tests: trained on the committed fixture into a fresh temp dir (never
# data/ or reports/), rate limits, trainer and replay off. Port from E2E_API_PORT (default 8100).
set -euo pipefail
cd "$(dirname "$0")/../backend"
ART="$(mktemp -d)/artifacts"
export PULSE_RAW_DIR=tests/fixtures/kuairand PULSE_ARTIFACTS_DIR="$ART" PULSE_REPORTS_DIR="$ART/reports"
PULSE_EPOCHS=2 PULSE_BATCH_SIZE=256 uv run python -m pulse.train >/dev/null
export PULSE_RATE_LIMIT_PER_MIN=0 PULSE_SESSION_LIMIT_PER_MIN=0 PULSE_SESSION_LIMIT_GLOBAL_PER_MIN=0
export PULSE_RUN_TRAINER=false PULSE_REPLAY_SPEED=0
exec uv run uvicorn pulse.serving.app:app --host 127.0.0.1 --port "${E2E_API_PORT:-8100}" --log-level warning
