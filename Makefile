# Pulse Feed. Run `make help` for targets. Python lives in backend/ (uv-managed).
UV := cd backend && uv run
DATA_URL := https://zenodo.org/api/records/10439422/files/KuaiRand-Pure.tar.gz/content
DATA_MD5 := 0820331067a3784d9691136f772b35a7
TARBALL := data/raw/KuaiRand-Pure.tar.gz

.PHONY: help setup data train eval freshness loadtest personalization test lint format fixture up down web serve replay e2e

help:
	@grep -E '^[a-z-]+:.*## ' Makefile | sed 's/:.*## /\t/'

setup: ## Install Python deps (and unify OpenMP on macOS)
	cd backend && uv sync
	./scripts/macos_unify_openmp.sh

data: ## Download + verify KuaiRand-Pure (47 MB) and write reports/data.md
	mkdir -p data/raw
	test -f $(TARBALL) || curl -fL -o $(TARBALL) $(DATA_URL)
	python3 -c "import hashlib,sys; h=hashlib.md5(open('$(TARBALL)','rb').read()).hexdigest(); sys.exit(h!='$(DATA_MD5)')"
	tar -xzf $(TARBALL) -C data/raw
	$(UV) python ../scripts/inspect_data.py

train: ## Train two-tower + LightGBM ranker -> data/artifacts/
	$(UV) python -m pulse.train

eval: ## Offline eval on the random-exposure log -> reports/*.json, reports/results.md
	$(UV) python -m pulse.eval.offline

freshness: ## Static vs daily retrain vs online updates (slow: ~16 retrains) -> reports/freshness.*
	$(UV) python -m pulse.eval.freshness

loadtest: ## Start the API with the online trainer and measure latency/freshness -> reports/loadtest.json
	$(UV) python ../scripts/loadtest.py

personalization: ## Measure visible-feed personalization baselines (frozen model) -> reports/personalization.json
	$(UV) python ../scripts/personalization_baseline.py

test: ## Backend tests on the fixture dataset
	$(UV) pytest -q

lint: ## ruff + eslint + format checks
	$(UV) ruff check .
	$(UV) ruff format --check .
	cd frontend && pnpm lint && pnpm format:check

format: ## Apply ruff and prettier formatting
	$(UV) ruff check --fix .
	$(UV) ruff format .
	cd frontend && pnpm format

web: ## Next.js dev server on :3000 (expects the API on :8000)
	cd frontend && pnpm install && pnpm dev

serve: ## API on :8000 with the in-process online trainer
	cd backend && PULSE_RUN_TRAINER=true uv run uvicorn pulse.serving.app:app --port 8000

replay: ## Replay the held-out log into Redpanda (needs `make up` and an API with PULSE_BUS_URL=kafka://localhost:19092)
	$(UV) python -m pulse.stream.replay --bus kafka://localhost:19092 --speed 600

e2e: ## Playwright suite against a fixture-trained API (builds the app; ~3 min)
	cd frontend && pnpm test:e2e

fixture: ## Regenerate the synthetic test fixture
	$(UV) python ../scripts/make_fixture.py

up: ## Start Redis + Redpanda
	docker compose up -d

down: ## Stop Redis + Redpanda
	docker compose down
