# PRD: Pulse Feed — a real-time short-video recommender

Owner: Monish Patalay · Status: ready to build · Timeline: 3 weeks · Budget: under $20/month (no paid APIs)

## 1. One-line summary

A mini TikTok "For You" feed: a web app where every swipe, skip and like flows into a streaming backend that updates the recommendations within seconds, built on a real short-video dataset and evaluated honestly against a once-a-day baseline.

## 2. Why this exists

This is a portfolio project aimed at new-grad SWE, backend, data and ML roles, especially at TikTok and ByteDance. It must prove four things a hiring manager can verify in 5 minutes:

1. Backend: a low-latency serving API and an event pipeline.
2. Data engineering: streaming ingestion, a feature store, replayable logs.
3. ML engineering: a two-stage recommender (retrieval + ranking) trained on real data, with an unbiased evaluation.
4. Full-stack: a deployed, clickable feed plus a live system dashboard.

The headline result is two numbers: how much real-time updates improve recommendation quality over daily retraining, and p95 serving latency.

## 3. Users and demo flow

Primary user: a recruiter or engineer opening the live link.

1. They land on the feed and pick a "starter persona" (e.g., a real KuaiRand user ID) or start cold.
2. They swipe through cards. Each card shows the video's category tags, duration and popularity stats (the dataset has no video files; see §6.4).
3. Within a few swipes the feed visibly shifts toward what they engaged with. A small "why this?" chip on each card shows the top reason (e.g., "similar to 3 videos you watched fully").
4. A side panel (or /dashboard) shows live system stats: events/sec, p95 recommend latency, model version and freshness, cache hit rate.
5. The README shows the evaluation table and a 2-minute demo video.

## 4. Scope

In scope:
- Offline training on KuaiRand-Pure (two-tower retrieval + ranking model).
- Unbiased offline evaluation on KuaiRand's randomly-exposed logs.
- Streaming pipeline that ingests live UI events and replayed dataset events.
- Online updates: per-user state updated per event; model weights updated incrementally every N seconds with hot-swapped versions.
- Next.js feed + dashboard, deployed.
- Evaluation report comparing static vs. daily-retrained vs. online-updated models.

Out of scope: real video playback (optional stretch), user accounts/auth beyond an anonymous session ID, multi-region scaling, LLM features.

## 5. Dataset: KuaiRand

- Source: https://kuairand.com (also Zenodo record 10439422). Collected from Kuaishou; random videos were inserted into real feeds for two weeks, giving unbiased feedback.
- Use **KuaiRand-Pure** (≈27K users, ≈7.5K videos, ≈1.4M standard interactions plus ≈1.2M random-exposure interactions). Do **not** use KuaiRand-1K: it has ~4.4M videos, too large for CPU.
- Verified files (2026-12-15, archive md5 0820331067a3784d9691136f772b35a7, 47 MB; full inventory in `reports/data.md`):
  - `log_standard_4_08_to_4_21_pure.csv`: 1,141,112 rows (first event is 2022-04-09)
  - `log_standard_4_22_to_5_08_pure.csv`: 295,497 rows
  - `log_random_4_22_to_5_08_pure.csv`: 1,186,059 rows (**same dates as the second standard log**)
  - `user_features_pure.csv` (27,285 users), `video_features_basic_pure.csv` (7,583 videos), `video_features_statistic_pure.csv`
- Verified log columns: user_id, video_id, date, hourmin, time_ms, is_click, is_like, is_follow, is_comment, is_forward, is_hate, long_view, play_time_ms, duration_ms, profile_stay_time, comment_stay_time, is_profile_enter, is_rand, tab.
- Differences from the original plan:
  - `video_features_statistic_pure.csv` is one aggregate row per video over the **whole** period (test dates included). Not used: popularity is recomputed from the training window to avoid leakage. There is no per-day statistics file.
  - `tag` is a comma-separated list (1,791 videos have several tags; tag ids 1–68). The first tag is the "category" for diversity rules; the item tower averages up to 3 tags.
  - Because the random log overlaps the replay window, all features are point-in-time (events strictly before each row's timestamp).
  - 10% of random-log users (`user_id % 10 == 0`) are held out for model selection only; reported test metrics use the other 90%.
- Labels:
  - Ranking targets: `is_click` (primary), `long_view` (watch quality), `is_like` (secondary).
  - Retrieval positive: `is_click == 1` or `long_view == 1`.
- Splits:
  - Train: standard logs, earlier dates.
  - Stream replay: standard logs, later dates, replayed in time order.
  - Test (unbiased): random-exposure log, held out entirely from training.

## 6. System design

### 6.1 Architecture

```
Next.js feed ──HTTP──▶ FastAPI /recommend ──▶ Retrieval (user tower + FAISS) ──▶ Ranker ──▶ top-K
     │                        ▲                         ▲
     └──POST /events──▶ Event bus (Redpanda) ──▶ Stream consumer ──▶ Redis (user state, recent history)
                                                     │
                                                     └──▶ Online trainer (mini-batches every N s)
                                                              └──▶ new model version ──▶ hot swap
Replay service ──(dataset events, time-compressed)──▶ Event bus
Metrics ──▶ /metrics (JSON) ──▶ Dashboard (SSE)
```

### 6.2 Models

Retrieval (two-tower, PyTorch, CPU):
- User tower: user ID embedding + user features + mean/attention pool over the last 50 interacted video embeddings (weighted by signal: long_view > click > skip).
- Item tower: video ID embedding + category/tag embeddings + duration bucket + popularity stats.
- Loss: sampled softmax with in-batch negatives (+ popularity correction).
- Serving: item embeddings in a FAISS index (exact `IndexFlatIP` is fine at ~7.5K items); top 300 candidates.

Ranking:
- Start with LightGBM (lambdarank or binary on `is_click`) using user features, item features, user–item similarity from the two-tower, recency/count features from Redis.
- Stretch: replace with a small DCN/DeepFM in PyTorch; keep LightGBM as the baseline row in the results table.
- Final score = calibrated P(click) blended with P(long_view); weights in config.

Re-ranking: dedupe recently seen items, simple category diversity (max 2 per category in any 5 consecutive cards).

### 6.3 Real-time updates (the core of the project)

Two layers, both required:
1. **Per-event user state (milliseconds).** Each event updates the user's recent-history list and counters in Redis. The user tower recomputes from that history at request time, so the next request reflects the last swipe.
2. **Incremental model updates (seconds).** The online trainer consumes events, builds mini-batches every N seconds (default 10), runs a few SGD steps on the two-tower and refreshes embeddings of touched items in the FAISS index. It saves a new model version and the API hot-swaps it atomically. Embeddings for IDs not seen in N days expire (inspired by ByteDance's Monolith design).

Event bus abstraction: an `EventBus` interface with a Redpanda implementation (local/dev) and an in-process asyncio queue implementation (cheap hosted demo). Select via env var.

### 6.4 Media

KuaiRand has IDs and features, not videos. v1 shows cards with category, duration and stats. Optional stretch: map categories to free Pexels clips via its API and stream from Pexels URLs, with attribution per Pexels' license.

### 6.5 APIs (FastAPI)

- `POST /session` → `{session_id, persona_user_id?}`
- `GET /recommend?session_id=&k=10` → `[{video_id, score, reason, card}]`, target p95 < 50 ms on a laptop
- `POST /events` → `{session_id, video_id, type: impression|view|skip|like, watch_ms, ts}` (accept batched events)
- `GET /metrics` → events/sec, p50/p95 latency, model version, last update age, cache hit rate
- `GET /metrics/stream` → Server-Sent Events for the dashboard
- `GET /healthz`

### 6.6 Frontend (Next.js, TypeScript, Tailwind)

- `/` feed: vertical swipe (keyboard ↑/↓, mouse wheel, touch), card UI, like button, "why this?" chip, persona picker.
- Watch time = time a card is on screen; a skip is < 1.5 s; a long view is ≥ 70% of duration (simulated) or ≥ 5 s.
- `/dashboard`: live charts (events/sec, latency, model freshness) from SSE.
- `/results`: the evaluation table and plots from `reports/`.

## 7. Evaluation (must be honest and reproducible)

Offline, on the random-exposure log only:
- Retrieval: Recall@50, Recall@300.
- Ranking: AUC and LogLoss for is_click and long_view; NDCG@10 per user.

Freshness experiment (the headline):
- A. Static: train once on the train split.
- B. Daily retrain: retrain at each simulated day boundary of the replay split.
- C. Online: prequential evaluation over the replay split (predict each event before training on it), with updates every N seconds of simulated time.
- Report AUC/NDCG on the replay events and on the random-exposure test, with 95% bootstrap intervals. If online does not win, report that and explain why. **Never fabricate or round in the model's favor.**

Systems:
- Load test `/recommend` and `/events` with k6 or Locust; report p50/p95/p99 and throughput on stated hardware.
- Report end-to-end freshness: time from a POSTed event to a changed recommendation.

All numbers are generated by scripts (`make eval`, `make loadtest`) that write `reports/*.json` and `reports/*.png`; the README table is built from those files.

## 8. Tech stack

- Python 3.11+, uv, PyTorch (CPU), faiss-cpu, LightGBM, pandas/polars, FastAPI, uvicorn, redis-py, aiokafka (or confluent-kafka), pydantic.
- Redpanda + Redis via Docker Compose for local dev.
- Next.js (App Router), TypeScript, Tailwind, a small chart library.
- Tests: pytest (backend), Vitest or Playwright smoke test (frontend).
- CI: GitHub Actions running lint + tests on a tiny fixture dataset.

## 9. Repository structure

```
pulse-feed/
  README.md            # results table, architecture diagram, demo video link
  PRD.md
  Makefile             # setup, data, train, eval, serve, replay, loadtest, test
  docker-compose.yml   # redpanda, redis, api, consumer, trainer
  data/                # gitignored; download script fills it
  backend/
    pulse/
      config.py
      data/            # download, load, splits, feature building
      models/          # two_tower.py, ranker.py
      index/           # faiss wrapper, hot swap
      serving/         # FastAPI app, recommend pipeline, rerank
      stream/          # EventBus (redpanda + in-memory), consumer, replay
      online/          # online trainer, versioning, expiry
      eval/            # offline metrics, freshness experiment, bootstrap
      metrics/         # latency histograms, SSE
    tests/
  frontend/            # Next.js app: feed, dashboard, results
  reports/             # generated metrics + plots (committed)
  scripts/             # loadtest, export, deploy helpers
```

## 10. Milestones (3 weeks, about 4 hours/day)

Week 1 — offline model
1. Repo scaffold, Makefile, docker-compose, CI with fixture data.
2. Download + verify KuaiRand-Pure; data loading, splits, feature tables; dataset card in `reports/data.md`.
3. Two-tower training + FAISS retrieval; Recall@K on random-exposure log.
4. LightGBM ranker; AUC/LogLoss/NDCG; first results table.

Week 2 — real-time loop
5. FastAPI `/recommend` with retrieval → rank → rerank; latency metrics.
6. Event bus (Redpanda + in-memory), `/events`, consumer updating Redis user state.
7. Online trainer with versioned hot swap and embedding expiry.
8. Replay service + freshness experiment (A/B/C) + load test.

Week 3 — product and proof
9. Next.js feed with swipe, like, persona picker, "why this?".
10. Dashboard (SSE) and `/results` page.
11. Deploy: frontend on Vercel; backend as a Docker app on a free/low-cost host (e.g., Hugging Face Spaces Docker or similar; verify current free tier) using the in-memory event bus.
12. README with diagram, results, limitations, "what didn't work"; record 2-minute demo.

## 11. Definition of done

- `make setup data train eval serve` works from a clean clone (with Docker).
- Live link loads; a fresh session's feed visibly adapts within 5 swipes.
- p95 `/recommend` < 50 ms locally (report actual).
- Results table from scripts, including the static vs. daily vs. online comparison with intervals.
- Tests pass in CI; no secrets committed; data not committed.

## 12. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Dataset files/columns differ from this PRD | Inspect first; update §5 and code to match reality |
| CPU training too slow | Subsample users for dev; cap epochs; log timings |
| Online updates don't beat daily retrain | Report honestly; analyze why (sparsity, update interval) |
| Free hosting can't run Redpanda | In-memory event bus in hosted demo; Redpanda shown locally and in the video |
| Scope creep | Stretch items only after the definition of done is met |

## 13. Resume line (fill in real numbers)

"Built a real-time short-video recommender (PyTorch two-tower + LightGBM, FAISS, Redpanda, FastAPI, Next.js) on 2.6M KuaiRand interactions; online updates changed held-out AUC by X vs. daily retraining; serves at Y ms p95."
