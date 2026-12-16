# Backend image: API + (optionally) in-process online trainer and replay.
# Build after `make train` (needs data/artifacts; no raw dataset is copied):
#   docker build -t pulse-api .
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && apt-get clean && rm -r /var/lib/apt/lists

# Hugging Face Spaces runs containers as uid 1000.
RUN useradd -m -u 1000 app
WORKDIR /app/backend
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH=/app/.venv/bin:$PATH

COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY backend/pulse ./pulse
RUN uv sync --frozen --no-dev

COPY --chown=app:app data/artifacts /app/data/artifacts
USER app

# Defaults = the cheap hosted demo: one process, in-memory bus and state, trainer and replay on.
# PROXY_HOPS=1 assumes HF Spaces' single proxy appends the client IP to X-Forwarded-For
# (unverified until deployed; see DEVLOG "Rate limits").
ENV PULSE_ARTIFACTS_DIR=/app/data/artifacts \
    PULSE_RUN_TRAINER=true \
    PULSE_REPLAY_SPEED=120 \
    PULSE_PROXY_HOPS=1 \
    PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "uvicorn pulse.serving.app:app --host 0.0.0.0 --port ${PORT}"]
