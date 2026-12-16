# DEVLOG

Decisions, trade-offs and surprises, newest last. Numbers quoted here come from `reports/` or
`data/artifacts/train_meta.json`, produced by scripts.

## 2026-12-15 — Day 1

### Timeline
The PRD assumes 3 weeks; the real deadline is 2 days. Scope is unchanged except the PRD's stretch
items (deep ranker, Pexels video), which stay out.

### Python 3.12, not 3.14
The machine has Python 3.14, but torch / faiss-cpu / lightgbm wheels are reliable on 3.12. uv pins
3.12 in `backend/.python-version`.

### Dataset surprises (see `reports/data.md`)
- The KuaiRand-Pure archive is 47 MB (no need to ask about >2 GB).
- The random-exposure log covers **the same dates** as the replay log (04-22..05-08). Every
  feature is therefore computed point-in-time: a row sees only events strictly before its own
  timestamp (`pulse/data/history.py`).
- `video_features_statistic_pure.csv` aggregates over the whole collection period, including the
  test window. Using it would leak future popularity into training, so it is ignored and
  popularity is recomputed from the training window.
- Traffic is front-loaded: 04-10..04-12 hold ~60% of the train log; 04-19..04-21 only ~20K rows/day.
- Click rate: 0.46 under the standard policy vs 0.18 under random exposure. That gap is exposure
  bias; models trained on standard logs are miscalibrated on random exposure (they predict ~0.41).

### macOS OpenMP crash (a real blocker, fixed at the root)
torch, faiss-cpu and scikit-learn wheels each bundle their own `libomp.dylib`; LightGBM links
Homebrew's. Two OpenMP runtimes in one process abort (`OMP Error #15`), segfault (exit 139) or
deadlock, depending on import order. `KMP_DUPLICATE_LIB_OK=TRUE` still segfaulted.
Fix: `scripts/macos_unify_openmp.sh` (run by `make setup`) symlinks the bundled copies to
Homebrew's libomp so the process loads exactly one runtime. Verified: torch matmul error 0.0,
FAISS top-300 agrees with numpy brute force (99.97%; the rest are float ties), multi-threaded
LightGBM trains. Linux/Docker is unaffected.

### Serving runs the user tower in numpy
Related to the above, and good design anyway: serving only needs a forward pass of a 2-layer MLP,
so the trained tower is exported to `tower.npz` (`pulse/models/tower_np.py`). The API never
imports torch: microsecond user encoding and a much smaller image. A test checks numpy vs torch
outputs match to 1e-5.

### Two-tower design
- Item tower: id + tag bag + duration bucket + type + train-window popularity → MLP → L2 norm.
- User tower: id + profile categoricals + signal-weighted mean (long_view 2, click 1) of the
  *item-tower vectors* of the last 50 positives. Pooling item vectors (not separate history
  embeddings) means a new anonymous session gets a meaningful vector after a few swipes.
- 20% user-id dropout to an "anonymous" row during training, so the anonymous path is trained.
- Loss: in-batch sampled softmax with logQ correction (subtract log item frequency) so popular
  items are not over-recommended just because they appear as in-batch negatives less often.
  Duplicate items within a batch are masked out of the negatives.
- 503K positive examples, 3 epochs, ~20 s on an M4 CPU. Cheap enough to retrain daily in the
  freshness experiment.

### Why LightGBM first, and what actually happened
LightGBM is the strong, fast, debuggable baseline for tabular ranking; a deep ranker only earns
its complexity if it beats it. The ranker trains on 04-19..04-20 (validation 04-21) using the
tower trained on ≤04-18, so the tower-score feature is out-of-sample.

**Finding:** on the unbiased random log, LightGBM has the best *global* click AUC (0.650) but the
worst *per-user* ranking (GAUC 0.557, NDCG@10 0.364) vs the two-tower score alone (GAUC 0.620,
NDCG@10 0.427). Global AUC rewards separating heavy clickers from light ones (user-level
features); a feed only needs to order items *within* a user. A lambdarank objective did not fix it
(GAUC 0.564). Likely causes: the ranker learns standard-policy exposure patterns from only ~41K
rows that do not transfer to random exposure.

**Model selection protocol.** The standard-log validation day cannot tell the options apart
(NDCG@10 0.904–0.912 for all, the feed there is near-saturated with clicks). So 10% of random-log
users (`user_id % 10 == 0`) are held out for *selection only*; reported metrics use the other 90%.
On the selection users the tower score wins (0.432 vs 0.375 lambdarank, 0.361 blend), so the
serving ranker was `tower` (superseded below by `tower_affinity`), recorded in `data/artifacts/ranker_mode.json`. LightGBM probabilities
are still used for the "why this?" signal and reported as baselines.

### Metrics
- AUC via a two-bincount implementation (`auc_metric`), checked against sklearn, so a 200-sample
  user-level bootstrap over 1.07M rows takes seconds.
- Bootstrap resamples **users**, not rows: rows from one user are correlated, and row-level
  resampling would understate the intervals.

### Real-time tag affinity (serving mode `tower_affinity`)
A live test showed weak adaptation: after fully watching one tag for 5 rounds, its share of the
top 10 stayed at ~10%. Diagnosis (`two-tower only`, anonymous session): 1 / 5 / 10 fully-watched
same-tag videos give a top-10 share of 0.19 / 0.25 / 0.27 vs a 0.05 base rate, so the tower adapts
but saturates (the anonymous user vector keeps a popularity prior).
Fix: score = tower cosine + λ · user_tag_share, where user_tag_share is the real-time Redis
counter (share of the session's positives on the item's tag). λ ∈ {0.02, 0.05, 0.1, 0.2, 0.4} is
chosen on the held-out selection users like every other mode: λ = 0.2 wins. On test users it
improves GAUC 0.620 → 0.628 (non-overlapping 95% CIs) and NDCG@10 0.428 → 0.433 (overlapping
CIs). Live: one fully-watched swipe moves the target tag to 40% of the next 10 cards, which is the
ceiling allowed by the diversity rule (max 2 per tag in any 5 cards).

### Serving (items 5–6)
- The API loads only `data/artifacts/` (tower.npz, ranker, serving_tables.npz, personas.json):
  no raw dataset, no torch. p95 `/recommend` ≈ 6.6 ms on an M4 in the first smoke test (the formal
  load test is item 8).
- `/events` → EventBus → state consumer → Redis. Labels are derived server-side from watch time
  (skip < 1.5 s; long view ≥ min(5 s, 70% of duration)), not from the client's label.
- Hot swap: the trainer writes `versions/tower_v{n}.npz` and atomically `os.replace`s
  `versions/LATEST`; the API polls it and swaps one reference, so a request never mixes versions.
- Redis via `PULSE_REDIS_URL` (`memory://` = fakeredis in-process for the hosted demo). Bus via
  `PULSE_BUS_URL` (`memory://` or `kafka://`). The Kafka/Redpanda path is written but **not yet
  verified**: Docker is not installed on the dev machine yet.

## 2026-12-15 — Day 2

### Online trainer (item 7)
- Monolith-style: by default only the user and item **ID embeddings** are updated online; the
  dense MLPs stay frozen. Sparse updates are cheap (≈20 ms per mini-batch) and cannot drift the
  shared towers. A full-parameter variant exists for the experiment.
- ID expiry: an ID unseen for 7 days has its embedding zeroed, so stale IDs fall back to their
  feature-based representation instead of keeping a confident, outdated vector.
- Publishing: `versions/tower_v{n}.npz`, then an atomic `os.replace` of `versions/LATEST`.

### Freshness experiment (item 8): online updates lost, reported as is
Design (`pulse/eval/freshness.py`): every arm starts from the same tower trained on the full train
log. Each random-exposure test row (and each replay row) is scored by the model version live at
its timestamp, with user history from standard-log events strictly before it. Arms: static with
frozen state (A0), static with live state (A), daily retrain from scratch (B, 16 retrains,
≈27 s each), online sparse updates at 15 min / 1 h / 6 h, without expiry, and full-parameter.
Paired user-level bootstrap for the differences.

Result (`reports/freshness.json`): on the unbiased test, hourly online updates are worse than
daily retraining (Δ GAUC −0.0098, CI entirely below 0) and than static; daily retraining is also
slightly worse than static; live user state is the only significant gain (+0.0020). On the
replayed standard log, online updates score best (prequential AUC 0.595 vs 0.592 daily vs 0.588
static).

Why: the replay log is generated by the old recommender, so fast updates learn its exposure
policy. That helps predict the same biased log and hurts random exposure, and the more often we
update (15 min > 1 h > 6 h) the worse the test score. The 17-day window with a fixed 7.6K catalogue
has little item drift for weight freshness to exploit. Not done, deliberately: tuning the online
learning rate after seeing these test numbers would be test-set tuning; the next step would be to
tune it on the held-out selection users.

Note: `fit_tower` was extracted and now seeds its own RNG, so retraining changed the main models
slightly; the selected λ moved from 0.2 to 0.1 (current numbers in `reports/`; earlier entries
above quote the previous run).

### Replay, load test (item 8)
- Replay maps each dataset user to session `u{id}`, `play_time_ms` to `watch_ms`, and likes to
  a like event, so labels are derived by the same code as UI events. `train` exports
  `replay_events.npz` so the hosted image needs no raw data.
- Load test (`scripts/loadtest.py`): own uvicorn on a copy of the artifacts (the trainer would
  otherwise publish versions into `data/artifacts`), 5 s warm-up excluded, 32 users with think
  time. Python asyncio + httpx instead of Locust/k6: no extra tool to install, and the same script
  measures end-to-end freshness (event → a card citing it; events → next model version).

### Frontend (items 9–10)
- Next.js 16 (App Router, cache components on), Tailwind 4. KuaiRand has no media, so a card is a
  poster built from real metadata (tag-coloured gradient, length, views, click rate). Direction:
  dark broadcast/editorial, Space Grotesk + JetBrains Mono, one signal colour (pulse red) and one
  "live" colour.
- After each swipe the client re-requests recommendations and replaces everything after the next
  card, so the effect of a swipe is visible two cards later.
- `/results` is a static page built from `reports/*.json` (bundled by `scripts/sync-reports.mjs`
  at build time), so the site cannot show a number the scripts did not produce.
- One Playwright smoke test with the API mocked at the network layer, so CI needs no backend.

### Deploy (item 11)
- One image: the hosted default is API + in-memory bus + fakeredis + in-process trainer and
  replay (HF Spaces free CPU, uid 1000, port 7860). The compose `app` profile runs api / trainer /
  replay as separate services over Redpanda + Redis with a shared model volume.
- Not verified yet: `docker build` and the Kafka path. Docker/OrbStack is still not installed on
  the dev machine.

### Docker + Redpanda verified (2026-12-16)
- `docker build` works (OrbStack 2.2.5, Docker 29.8.2). The hosted-mode container serves
  recommendations, replays traffic and hot-swaps online models with no errors.
- `docker compose --profile app up --build`: an event POSTed to the API goes through Redpanda to
  the consumer and into Redis, and the next feed cites it; the separate trainer container
  consumes the same topic and publishes versions to the shared volume, which the API hot-swaps.
- Fix found on the way: compose built a separate copy of the image for each of the 4 services,
  which filled the disk and crashed the Docker daemon. All app services now share one
  `pulse-api` image built once.

### Frontend redesign (2026-12-16)
User feedback: the first UI looked generic ("AI generated"), the like button needed scrolling,
and the guide was basic. New direction, chosen by the user: warm editorial (paper/ink,
Instrument Serif + Geist, one vermilion accent), Awwwards-style.
- The feed fits one viewport: a CSS iPhone 17 Pro Max (Cosmic Orange) whose screen holds the
  whole interaction (like / why / next rail, persona switcher, why-sheet), so nothing sits below
  the fold. Below `lg` the frame disappears and the screen fills the device.
- Motion (Framer Motion) is used to explain, not decorate: cards travel up like a swipe, the play
  bar runs for the video's real duration with a tick at the long-view threshold, keycaps in the
  guide flash when their key is used, and a pulse runs along the pipeline strip only while
  events flow. Everything honours `prefers-reduced-motion`.
- The freshness chart is drawn natively from `freshness.json` instead of embedding the
  matplotlib PNG, so it shares the site's palette and type.

## Topic photos on cards

- KuaiRand has no media and its tags are anonymous ids. Random photos hid the learning: the model
  shifted toward a tag, but every card looked unrelated. Each of the 69 tags now gets an invented
  stand-in topic ("dog", "ocean", ...) and cards show Creative Commons photos of that topic from
  Openverse (`scripts/fetch_photos.py` → `frontend/lib/photos.json`, no API key, credited on card).
  The topic names are cosmetic; the tag behaviour underneath is real.
- Manual check against the running API (liking only one topic, skipping the rest): the topic's
  share went from 1/10 to 4/10 after the first batch of likes. 4/10 is the ceiling set by the
  rerank diversity rule (≤2 per tag in any 5). It fell back to 1–2/10 after ~5 rounds, most likely
  because the unseen videos of that tag in the 300-item retrieval pool run out (not yet verified).
