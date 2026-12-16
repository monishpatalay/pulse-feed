# Pulse Feed. Run `make help` for targets. Python lives in backend/ (uv-managed).
UV := cd backend && uv run
DATA_URL := https://zenodo.org/api/records/10439422/files/KuaiRand-Pure.tar.gz/content
DATA_MD5 := 0820331067a3784d9691136f772b35a7
TARBALL := data/raw/KuaiRand-Pure.tar.gz

.PHONY: help setup data train eval test lint format fixture up down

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

test: ## Backend tests on the fixture dataset
	$(UV) pytest -q

lint: ## ruff check + format check
	$(UV) ruff check .
	$(UV) ruff format --check .

format: ## Apply ruff formatting
	$(UV) ruff check --fix .
	$(UV) ruff format .

fixture: ## Regenerate the synthetic test fixture
	$(UV) python ../scripts/make_fixture.py

up: ## Start Redis + Redpanda
	docker compose up -d

down: ## Stop Redis + Redpanda
	docker compose down
