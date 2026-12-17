# Pulse Feed

**Live demo: [pulse-feed.monishpatalay.dev](https://pulse-feed.monishpatalay.dev/)**

A real-time short-video recommender: a swipeable "For You" feed whose next cards change within
milliseconds of a swipe, and whose model keeps learning from the event stream. It is trained and
evaluated on [KuaiRand-Pure](https://kuairand.com/) (27K users, 7.6K videos, 2.6M interactions)
and runs on a laptop CPU. Spec: [PRD.md](PRD.md). Decisions and trade-offs:
[DEVLOG.md](DEVLOG.md).

![The feed: a new viewer after three likes. The right panel shows the events just sent and the live taste the server re-ranks with.](docs/feed.jpg)

| System: events in, model out | Results: measured on the random-exposure log |
|---|---|
| ![Live dashboard: event rate, online model v2 after two hot swaps, /recommend p50/p95/p99](docs/dashboard.jpg) | ![Results page: retrieval recall with 95% CIs](docs/results.jpg) |

Screenshots of the app running locally on the full model, with the online trainer and replay
traffic on (the hosted defaults).

## Results

Every number below is written by a script into [`reports/`](reports/) and copied into this table
by `pulse/eval/report.py`; nothing is typed by hand. The full tables, with 95% user-level bootstrap
intervals, are in [reports/results.md](reports/results.md). Metrics are measured on KuaiRand's
**random-exposure** log. There the production recommender did not choose what users saw, so the
log is free of the usual feedback-loop bias.

<!-- results:start -->
| What | Result |
|---|---|
| Recall@300, two-tower vs popularity vs random | 0.072 [0.070, 0.075] vs 0.058 [0.057, 0.060] vs 0.040 |
| gauc_click: serving ranker `tower_affinity (λ=0.1)` vs LightGBM blend vs popularity | 0.625 [0.623, 0.627] vs 0.557 [0.555, 0.559] vs 0.535 [0.533, 0.538] |
| ndcg@10: serving ranker `tower_affinity (λ=0.1)` vs LightGBM blend vs popularity | 0.432 [0.429, 0.435] vs 0.366 [0.363, 0.370] vs 0.336 [0.333, 0.340] |
| Δ GAUC on unbiased test, C_online_sparse_60min - B_daily_retrain | -0.0098 [-0.0112, -0.0083] (worse) |
| Δ GAUC on unbiased test, C_online_sparse_60min - A_static | -0.0115 [-0.0128, -0.0101] (worse) |
| Δ GAUC on unbiased test, B_daily_retrain - A_static | -0.0017 [-0.0027, -0.0006] (worse) |
| Δ GAUC on unbiased test, A_static - A0_static_frozen_state | 0.0020 [0.0016, 0.0025] (better) |
| Prequential AUC on the replayed log: online (hourly) vs daily vs static | 0.595 [0.592, 0.598] vs 0.592 [0.589, 0.595] vs 0.588 [0.586, 0.591] |
| /recommend p50 / p95 / p99, 32 users, Apple M4 | 3.97 / 11.23 / 37.02 ms at 236.6 req/s |
| Event POSTed -> feed cites it (p50) | 3.24 ms |
| Events -> next online model live | 4.83 s |
<!-- results:end -->

**The headline experiment is a negative result.** The online arm updates the model from the
event stream, using Monolith-style sparse embedding updates every simulated hour. It predicts the
*replayed standard log* best, but on the *unbiased* test it is significantly **worse** than both
the static model and daily retraining. Daily retraining is also slightly worse
than the static model on GAUC. The likely reasons:

1. **Exposure bias.** Replay events come from the old recommender's choices. Fitting them quickly
   teaches the model that policy's preferences. That shows up as a gain on the replayed log and a
   loss on random exposure. Faster updates (15 min) hurt more than slower ones (6 h).
2. **A short, stable window.** 17 days of a 7.6K-item catalogue with few new items leaves little
   drift for freshness to capture. What the model knows about items barely goes stale.
3. **Where freshness does pay: user state.** The real-time layer folds every swipe into the
   user's history and tag affinity in Redis, and needs no retraining. It is the one robust gain:
   static weights with live state beat static weights with frozen state, and the live
   tag-affinity term improves GAUC with non-overlapping intervals (see the table).

The shipped system still includes the online trainer. It is cheap, it makes the live demo adapt,
and it is the thing the experiment measures. But on this dataset the evidence says the *state*
layer, not the weight updates, carries the real-time quality.

## Architecture

```mermaid
flowchart LR
  UI["Next.js feed<br/>swipe · like · why this?"] -- "POST /events" --> API
  UI -- "GET /recommend" --> API
  REPLAY["replay service<br/>held-out log, time-compressed"] --> BUS
  API["FastAPI"] -- publish --> BUS[("EventBus<br/>Redpanda / in-memory")]
  BUS --> CONSUMER["state consumer"] --> REDIS[("Redis<br/>session history, tag counts")]
  BUS --> TRAINER["online trainer<br/>sparse SGD every 10 s, ID expiry"]
  TRAINER -- "tower_v{n}.npz + atomic LATEST" --> MODELS[("versioned models")]
  MODELS -- "hot swap" --> API
  REDIS --> API
  subgraph RECO["/recommend"]
    direction TB
    U["user tower (numpy)"] --> F["FAISS top-300"] --> R["ranker: tower score + λ·live tag share"] --> D["rerank: ≤2 per tag in 5, dedupe"]
  end
  API -.-> U
```

- **Retrieval.** A PyTorch two-tower model, trained with in-batch softmax and a logQ popularity
  correction. The user vector is a signal-weighted mean of the item vectors of the last 50
  positives, so an anonymous session gets a real vector after a few swipes. It is served from
  numpy (the API never imports torch) with an exact FAISS inner-product index.
- **Ranking.** LightGBM (click, long view, lambdarank) was built first as the tabular baseline.
  On random exposure it ranks items *within a user* worse than the tower score: it has the best
  global AUC but the worst GAUC. The serving ranker is the tower score + λ · real-time tag share.
  It was chosen on held-out users, never on the users the metrics are reported on.
- **Real time, in two layers.** First, every event updates the session's history and counters in
  Redis within milliseconds. Second, the online trainer updates ID embeddings on mini-batches and
  publishes a new version. The API hot-swaps it, and no single request mixes versions.
- **Freshness experiment.** `pulse/eval/freshness.py` scores every test row with the model
  version that was live at its timestamp (prequential), using point-in-time user history. It
  compares the arms with paired user-level bootstraps.

## Quick start

```bash
brew install libomp                 # macOS only (LightGBM's OpenMP)
make setup data train eval test     # dataset is 47 MB; training takes well under a minute on an M4
npm run dev                         # API + feed together; also prints the phone URL (same Wi-Fi)
# or separately:
make serve                          # API on :8000, in-process online trainer
make web                            # feed on http://localhost:3000
```

| Command | What it does |
|---|---|
| `make freshness` | runs the static, daily-retrain and online arms → `reports/freshness.{json,png}` (about 10 min) |
| `make loadtest` | starts its own API and drives it with 32 simulated users → `reports/loadtest.json` |
| `make up` · `make replay` | starts Redpanda + Redis, then streams the held-out log into Kafka |
| `docker compose --profile app up --build` | runs the full stack: api, trainer and replay over Redpanda + Redis |
| `make personalization` | measures how fast the visible feed follows, holds and switches topics → `reports/personalization.json` |
| `make lint test e2e` | ruff, eslint, prettier, pytest (fixture data), Playwright suite against a fixture-trained API |

Configuration is set through environment variables with the `PULSE_` prefix; see
[.env.example](.env.example).

## Deploy

Live: **[pulse-feed.monishpatalay.dev](https://pulse-feed.monishpatalay.dev/)** (frontend on
Vercel, backend on Cloud Run; the first visit after a quiet spell waits a few seconds for the
backend to start).

- Backend: `GCP_PROJECT=<project-id> ./scripts/deploy_cloudrun.sh` builds the image with Cloud
  Build and deploys one Cloud Run instance (2 GiB, scales to zero, max 1 instance because state,
  bus and online model live in process memory). It runs the API, the in-memory bus, the online
  trainer and replay traffic in one process. Then set
  `PULSE_CORS_ORIGINS=["https://<your-domain>", "https://<your-app>.vercel.app"]` on the
  service, listing every origin the site is served from.
- Frontend: a Vercel project linked to this repo deploys every push to `main`. Project settings:
  Root Directory `frontend`, and `NEXT_PUBLIC_API_URL=<backend URL>` for Production.
- Needs your own logins (`gcloud auth login` with a billing-linked project, `vercel login`).
- `scripts/deploy_hf.sh` targets a Hugging Face Docker Space, which now needs HF PRO.

## Limitations

- **No video content.** KuaiRand ships IDs, tags and durations, not media. Its tags are anonymous
  ids, so each tag gets an invented topic name ("dog", "coffee") and cards show Creative Commons
  stand-in photos of that topic from Openverse, credited on the card. The topic names are
  cosmetic; the tag behaviour underneath is real. Watch time is how long you stay on a card.
- **Rate limits are per process and per IP** (600 calls and 20 sessions per minute). Visitors
  behind one NAT share a budget. See DEVLOG "Rate limits".
- **Serving λ differs from the offline pick.** The live tag weight is 0.4; training selected 0.1.
  They are within noise on held-out users (NDCG@10 0.4334 vs 0.4362, CI ±0.003). 0.4 lets the feed
  stay on a small tag (35–41 videos) after one like.
  Live sessions also count quick skips against a tag, a signal the offline logs don't have.
  Details and numbers are in DEVLOG ("Small tags and skips").
- **Online learning rate not tuned.** The online arms use one learning rate (0.01 for sparse
  updates, 0.001 for full-parameter updates), fixed before the test results were seen. Tuning it
  on the held-out selection users is the obvious next experiment and could narrow the gap.
- **Daily retraining starts from scratch** on all data so far rather than warm-starting (timings
  are in `reports/freshness.json`).
- **Single process in the hosted demo.** The in-memory bus drops events under overload (the
  dashboard counts them). Redpanda gives durability locally.
- **Popularity features are recomputed from the training window.** KuaiRand's own statistics file
  spans the test window and would leak future data, so it is not used.
