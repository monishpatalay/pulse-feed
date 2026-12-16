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
