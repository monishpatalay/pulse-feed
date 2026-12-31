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
ceiling allowed by the diversity rule (max 2 per tag in any 5 cards) within one fetched list (see "I liked bicycle" below for what the app actually shows).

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
- First check, against the API alone (liking only one topic, skipping the rest): 1/10 → 4/10 of
  each fetched list. That measured the wrong thing. The app does not show a list; it shows the
  head of a list re-fetched on every swipe.

### "I liked bicycle and still got rainforest": what was actually wrong
Tested by driving the real app in a browser (Playwright: like or watch one topic, skip the rest,
read the card on screen after each swipe) and by tracing its network calls. Four causes:
1. **One-card lag (frontend bug).** The app re-ranked only after a swipe and kept the card already
   queued next, so the card after a like or a full watch was chosen before it. A like never
   re-ranked. Fix: re-rank the cards behind the one on screen on a like and when the long-view
   mark is crossed (the view is reported then, not at the swipe).
2. **Out-of-order responses (frontend race).** A ranking requested before a like could arrive
   after the post-like one and overwrite it. Fix: drop responses older than the latest request.
3. **Double counting (backend bug).** A like plus a full watch of one video added it to the
   history twice ("similar to 2 videos you watched" after one). Fix: a per-session set of videos
   already counted (`s:{sid}:posv`); test `test_like_and_full_watch_of_one_video_count_once`.
4. **Rainforest is the default filler.** Tag 39 ("rainforest") is 19% of the catalog and leads a
   new viewer's popularity prior.

After fixes 1–3, browser runs (like or long-view the first card's topic, skip others): 10/10
same topic in the next 10 for birds, coffee, rainforest; 9/10 for flowers. Before: 3–6 of 12.
The rerank rule "≤2 per tag in any 5" only applies inside one fetched list. Because the app shows
the head of a fresh list after every swipe, it does not cap what you see in a row.

Two problems this left open (measured):
- **Small tags can't be followed.** After a sunset like (41 videos), 1 sunset video is in the
  300-item retrieval pool (bicycle: 11, coffee: 35); the best same-tag cosine (0.336) is below
  the 300th candidate's (0.401). The tag bonus only re-ranks what retrieval returns.
- **Skips teach nothing.** Only positives move the live tag share, so after liking coffee 3 times
  and then skipping every coffee, 12 of the next 13 cards were still coffee.

### Small tags and skips (fixes for the two above)
- **Tag candidates.** Besides FAISS top-300, the recommender adds the 30 best unseen videos (same
  inner product) of each of the session's top 2 tags by net engagement. Test:
  `test_liked_tag_is_served_even_when_retrieval_misses_it` (pool shrunk to 3).
- **Skips count against a tag.** Live tag share = (positives − quick skips) / positives, clipped to
  [−1, 1]: a quick skip (< 1.5 s) cancels a like, and a tag you only skip goes below neutral.
  Offline logs have no skips, so offline the feature is unchanged. Test:
  `test_quick_skips_cancel_likes_for_a_tag`.
- **Serving λ = 0.2, not the trained 0.1.** Measured in-process on the real artifacts (new viewer):

  | λ | small tag (sunset, kitten) in next 10 after 1 like | avg same tag in next 10 after 1 like |
  |---|---|---|
  | 0.1 | 1, 1 | 3.6 |
  | 0.2 | 3, 4 | 4.0 |
  | 0.4 | 4, 4 | 4.0 |

  Selection-user NDCG@10 (train_meta.json): λ=0.1 0.4362, λ=0.2 0.4346, λ=0.4 0.4334. The gap is
  smaller than the CI width (about ±0.003), so the offline evidence can't tell them apart. 0.2 was the
  smallest value that follows a small tag. It is `PULSE_SERVE_AFFINITY_WEIGHT` and `/metrics`
  reports the λ in use. The results table still shows the offline-selected λ=0.1 model.
- **Browser check after the fixes:** like a topic 3 times and then skip it every time: birds moves on
  after 3 skips (before: 6–12). Rainforest takes 5, because it also leads the popularity prior.
  Watching a topic past the long-view mark still holds it at 9–10 of the next 10.

## Small topics ran dry: `/recommend` marked every returned card as seen

Found while re-testing. `/recommend` put all 10 returned videos on the session's seen list, but
the app now re-ranks up to 3 times per card and shows only the head of each ranking. Every call
hid 9 videos nobody saw. A small topic (sunset has 41 videos) was used up within a few cards.

Measured in-process (scratch script, the app's call pattern: like, re-rank, long view, re-rank,
next; skip anything off-topic; 12 cards):

| setting | sunset (41) | kitten (35) | rabbit (82) | coffee (418) |
|---|---|---|---|---|
| λ 0.2, every returned card marked seen (before) | 1/12 | 2/12 | 11/12 | 12/12 |
| λ 0.2, only shown cards marked seen | 1/12 | 8/12 | 12/12 | 12/12 |
| λ 0.4, every returned card marked seen | 10/12 | 7/12 | 12/12 | 12/12 |
| λ 0.4, only shown cards marked seen (now) | 12/12 | 12/12 | 12/12 | 12/12 |

Both causes mattered:
- `/recommend?mark_seen=false` leaves the seen list alone. The app passes it, because its events
  already mark every shown card seen. A ranking that arrives before that event is applied is
  filtered against a local list of swiped cards. The default stays `true` for plain paging clients.
- Serving λ is now 0.4 (was 0.2). Selection-user NDCG@10 0.4334 vs 0.4362 at the trained 0.1, inside
  the ±0.003 CI. The table above is the reason.

The boredom check still passes at 0.4: like birds 3 times, then skip every birds card, and the feed
moves on after the skips (birds 7 of 16, sports car 7 of 16). The 37 feed checks pass.

## Rate limits

Before the public deploy (`pulse/serving/ratelimit.py`, no new dependency):

| limit | default | env |
|---|---|---|
| `/recommend` + `/events`, per client IP | 600 / min | `PULSE_RATE_LIMIT_PER_MIN` |
| `/session`, per client IP | 20 / min | `PULSE_SESSION_LIMIT_PER_MIN` |
| `/session`, all clients | 60 / min | `PULSE_SESSION_LIMIT_GLOBAL_PER_MIN` |
| idle session expiry | 2 h (was 24 h) | `PULSE_SESSION_TTL_S` |

- Over a limit: 429 with `Retry-After`. 0 turns a limit off; `scripts/loadtest.py` does that,
  since all its simulated users share one IP.
- The session cap is the global rate × TTL: at most 7,200 live sessions. The per-session ranking
  cache is now bounded too (10,000 entries, cleared when full); before, it grew forever.
- The app makes about 5 calls per card (2 events, up to 3 re-ranks), so 600/min allows a swipe every
  half second. All 37 browser feed checks pass with the limits on.
- Client IP: `PULSE_PROXY_HOPS` counts X-Forwarded-For entries from the right. The left part is
  whatever the client sent and is never trusted (uvicorn's `--forwarded-allow-ips=*` would take the
  leftmost entry, which a client can forge). The Dockerfile sets 1 for HF Spaces. **Not verified
  yet**: after deploy, check that two different networks get separate budgets. If HF adds a second
  proxy, everyone would share one budget.
- Counters are in-process: per API process, reset on restart. Fine for the one-process demo.
- The app shows "rate-limiting you" instead of "Offline" on a 429 (checked with Playwright by
  forcing 429s, at load and mid-session).
- Not limited: `/metrics`, `/metrics/stream` (SSE), `/personas`, `/healthz`. These are read-only
  and don't create state.

## Reels-style controls: unlike, swipe back, closing "Why?", no page scroll

User requests, with the two choices they made (swipe down goes back; unlike undoes the like):

- **Unlike.** The heart button and L toggle the like; double-tap only likes (as on Reels). A new
  `unlike` event takes the like back from session state: positive count, tag share and history.
  If the video was also watched past the long-view mark, that watch still counts (`s:{sid}:wv`).
  Events in a batch apply in order, so like → unlike → like in one request ends liked, counted
  once. Not undone: the online trainer may already have trained on the like within its 10 s window.
  Unlike is not a training signal.
- **Swipe down / ↑ / K / scroll up goes back** through up to 50 cards. The card you came back from
  stays next in line (re-ranks keep it), and nothing is reported for it until you move past it.
  Flicking quickly past a card you came back to is not sent as a skip.
- **"Why?" closes** on a tap anywhere: on the video, on the sheet, outside the phone on desktop, or
  with W or Esc. It closes on touch-down, so a swipe that starts while it is open only closes it.
  The click that follows a touch-down close can land on the Why? button under the sheet; a 400 ms
  guard stops that click from reopening it. The close animation is 0.25 s (was the 1.5 s spring).
- **Taste bars**: the name column was 3 rem, so "#fireworks" ran under its bar. It is 6.5 rem now,
  truncated with a tooltip.
- **Page scroll on phones**: the feed already had `touch-action: none`, but iOS Safari can still
  rubber-band the page. The feed now cancels `touchmove` (non-passive listener) and sets
  `overscroll-behavior: none`. Drag uses pointer events, so swipes still work.

Testing: a new scratch Playwright script uses real touch input through CDP on an iPhone 13
profile (28/28):
- Swipes up and down don't scroll the page; the page is exactly one screen tall.
- Back and forward land on the right cards.
- Heart like/unlike works and reaches the server; double-tap works.
- Every way of closing "Why?" works, including a swipe while it is open.
- On desktop, ↑/K/J and Esc work, and taste-bar names don't overlap their bars.

Existing suites: feed 38/38 (the old "clicking Liked again does nothing" check now expects an
unlike), pages 39/39. These run in Chromium's iPhone emulation, not on a real iPhone, so the iOS
rubber-band fix is untested on a device.

One pages run failed with a 3 px sideways overflow on /dashboard at 320 px. It did not reproduce
in 3 targeted runs or 2 full runs. Running the suites twice within a minute trips the
20-sessions-per-minute limit (429s). That is expected; CI will run with the limits off.

## Page bounce on iPhone; a dashboard crash found on the way

- **Bounce:** the feed's scroll handler was React's `onWheel`, which is passive. It could not cancel
  the browser's own scroll, so the page behind the feed scrolled or rubber-banded. Now:
  - the feed adds a non-passive `wheel` listener that cancels the default;
  - `html.feed-lock` sets `overflow: hidden; overscroll-behavior: none` on html and body while the
    feed is mounted (other pages still scroll: checked on /results);
  - one wheel or trackpad gesture moves exactly one card, momentum included (a gesture ends
    after 250 ms of quiet; this replaces the fixed 650 ms cooldown).
- Scratch test (CDP wheel input, phone and desktop sizes, 11/11): the lock is applied, one flick
  moves one card, the page never scrolls, and /results still scrolls. Against the old code, the
  lock checks fail. Only Chromium is checked, not a real iPhone.
- **Dashboard crash:** the metrics stream sent `"loss": NaN` whenever an online update had fewer
  than 2 examples to train on. `JSON.parse` rejects NaN, so the dashboard showed "This page
  couldn't load". It appeared with `npm run dev` because that ran without replay traffic, so the
  trainer saw tiny batches. Fixes:
  - an untrained update now reports `loss: null` (test added);
  - the stream serializes with `allow_nan=False`;
  - the dashboard skips a bad tick instead of crashing.
  `npm run dev` now also replays background traffic at 120×, as the hosted demo does.
- My first wheel checks "passed" without the page receiving a single wheel event: the dev server
  reloads the page right after first paint, wiping the test's listeners. The tests now wait 2 s,
  and the "one card" checks were confirmed to fail when nothing moves.

## Rapid skipping got stuck (regression from the wheel fix)

Reported: skip, skip, skip with the cursor, and after a while scrolling stops moving cards.
Cause: the previous fix ended a wheel gesture only after 250 ms without wheel events. Flicking
again and again (or spinning a mouse wheel) never leaves such a gap, so everything after the first
card counted as one long gesture. Measured with a scratch script: 12 rapid trackpad flicks
moved 1 card, and 12 mouse-wheel notches 120 ms apart moved 1.

Fix: after a card moves, the next one may move once 300 ms have passed and an event is a *new*
flick. Momentum only decays, so a delta that rises (or a repeated 100 px mouse-wheel notch) marks a
new flick; small tails (< 20 px) never count. After the fix: 12 rapid flicks move 12 cards, and
60 in one session move 60 (no 429s, no empty queue). A spun mouse wheel moves at most one card per
300 ms (6 in 1.4 s). One flick with its momentum still moves exactly one card (wheel check 11/11).
Feed 38/38 and reels 28/28 pass. The deltas are synthetic (shaped like trackpad momentum), not
recorded from a real trackpad.

## E2E test plan, phases 1–2: real-backend browser tests (claude_codex_test.md)

The scratch browser checks are now in the repo, against a real API instead of mocks.
`scripts/e2e-api.sh` trains on the committed fixture into a fresh temp dir (~4 s; never touches
`data/` or `reports/`) and serves it on :8100 with rate limits, trainer and replay off. Playwright
builds Next against it on :3100. Specs: `feed`, `engagement`, `queue`, `gestures`, `mobile`
(iPhone-sized Chromium, real CDP touch), plus the old mocked `smoke`. 33 tests, ~3 min locally.

Found and fixed on the way:
- **BUG-02 was real.** A re-rank from the previous persona's session that landed after a switch
  replaced the new feed's queue (PER-06/07 failed: card 20 came from the old session). Rankings
  for any session but the current one are now dropped.
- **Why? could not open in the first 400 ms of a page.** The reopen guard compared against a
  `closedAt` of 0, and the production build shows its first card inside that window. It starts at
  −∞ now.

Test-harness lessons (not app bugs):
- The first card slides in for ~1 s, so a card's box is only right once it sits flush with its
  frame. The helper reads "one card, settled" in one atomic `page.evaluate`; two separate checks
  raced with the exit animation.
- Wheel gestures are told apart by event timing. With 3 parallel workers, the injected events
  bunched up and one flick counted as up to 3 (15 cards for 12 flicks). `gestures.spec.ts` runs
  alone in its own project, after the others.
- WHL-04 (60 flicks) uses a mocked large feed: the fixture has only 40 videos.

## E2E test plan, phase 3: the verified bugs, each with a test that failed first

| Bug | Failing test before the fix | Fix |
|---|---|---|
| BUG-01 default paging repeated the cached page | `test_bug01_…` (second page == first) | `mark_seen` bumps the state version |
| BUG-10 paging alone left `seen` without expiry | `test_bug10_…` (TTL −1) | `mark_seen` refreshes every key's TTL |
| BUG-07 a like was explained as "watched fully" | `test_bug07_…` (all reasons said it) | the session records real long views (`lv`); only those, or persona history weight, count as full watches |
| BUG-03 empty first ranking loaded forever | ERR-11 | an empty queue re-asks every 2 s until a ranking has something new |
| BUG-05 a hung request blocked swiping forever | ERR-13 | `/recommend` and `/events` time out after 10 s (session creation does not: a sleeping hosted API can take longer to wake) |
| BUG-06 an expired session left the feed broken | ERR-14 | a 404 creates a new session for the same viewer once, then resends |
| BUG-04 (was "suspected") a successful re-rank hid a failed event | RATE-09 (the 429 banner vanished) | event and ranking errors are tracked apart |

The BUG-07 test first passed for the wrong reason: the fixture model rates almost nothing as
similar, so no reason mentioned history at all. It now forces similarity, and has a positive
control (a real long view does earn "watched fully").

Paging with `mark_seen=true` now renews the session's TTL, so the expiry test idles past the TTL
instead of polling `/recommend` (which kept the session alive).

Backend 68 tests (was 46); browser 42 (was 1). The fixture API fixtures moved to `conftest.py`.

## E2E test plan, phase 4: dashboard, results page, page widths, and online training

- `pages.spec.ts` (7 tests). The dashboard connects to the live stream. One malformed SSE tick is
  skipped, and a `loss` of null renders as "null", not NaN. Results renders with the API down.
  Every retrieval, ranking and paired-difference number on Results is compared with
  `reports/*.json`, read-only, along with each verdict's sign; Results says what freshness.json
  says (online is *worse* than daily retraining; live session state is *better*). The serving
  numbers match loadtest.json. No page scrolls sideways at 320 px.
- `test_online_integration.py` (2 tests, real in-process trainer every 0.2 s). One positive
  publishes a version with `n_examples` 1 and a `loss` of null, and the SSE stream then parses.
  Rankings stay 200, five long and duplicate-free across at least two hot swaps.
- Section ids are on the headings, not the `<section>`. Tests scope with
  `section[aria-labelledby=…]`.
- Totals: backend 70; browser 49 in about 3 min locally. The last 3 full runs in a row passed
  49/49. One run before those failed QUE-14 (slow /events, fast swipes); the error was not
  captured, and the test passed 3/3 alone and 3/3 in later full runs. It is noted as a possible
  flake, not fixed.

## E2E test plan, phase 5: personalization baselines (measurement only)

`make personalization` (`scripts/personalization_baseline.py`) runs the API in-process on the full
artifacts with the online trainer off (frozen model v1009, tower_affinity, λ 0.4). It drives the
feed the way the app does: the displayed card is the head of a fresh `mark_seen=false` ranking
minus cards already shown, and it waits for each event to be applied before re-ranking. Engage =
like + a view to the long-view mark. Skip = 0.5 s. A run is seeded by engaging with the topic's
most-exposed video. Two runs gave byte-identical reports. Results (`reports/personalization.json`):

| Experiment | Result |
|---|---|
| REC-04, 5 cards after one seed | 5/5 on-topic for all 9 topics, first at card 1 (cold control: 0–1/5) |
| REC-05, common topics (coffee, flowers, mountains, rainforest) | 10/10 each (control 0–1/10) |
| REC-06, small topics (sunset 41, kitten 35, rabbit 82, dog 96) | 12/12 each (control 0/12) |
| REC-07, 3 likes, then quick-skip the topic | another topic by card 3–4 of 8; the topic still 2–4 of the next 8 |
| REC-08, 10 cards of A, then one B engagement and B-only policy | **B 0/10 in window 2 for all 3 pairs**; A still 5–8/10 |
| Session isolation | another session's ranking unchanged |

**REC-08 is a real gap, not a script artifact.** After 11 coffee positives and 1 kitten, the state
holds both (coffee 11, kitten 1), but no kitten video is in the top 50. One engagement can't outweigh
a long run on another topic, and skipping A wears it down only slowly. It is recorded, not fixed
(phase 5 is measurement only; fixing it is Phase 6+ ranking work).

Script bug found on the way: the most-exposed rabbit video has `duration_s` 0, so "watch the full
duration" sent a 0 ms view, which the API rightly reads as a quick skip that cancels the like (rabbit
showed 0/12). The script now watches to the long-view mark, the same rule as the app (`longViewAt`).
"fox" has no videos as a primary tag, so mountains replaced it.

The baselines are near-ceiling on 1-topic follow tests. Proposed thresholds should come from
spreads across more seeds and topics, not from these 9 runs.

## REC-08 fixed: a new interest can now take over from an old one

Phase 5 measured it: after 10 coffee cards, one kitten engagement, then only engaging kitten and
skipping the rest, kitten showed 0 of the next 10 cards and coffee still filled 7–9. Cause: the
live tag share was (positives − skips) / all positives, with no notion of order. Kitten sat at
1/12 forever, because skips lowered coffee's numerator but not the denominator.

Fix (serving only; offline training and the Results page are unchanged):
- The session keeps its own tag signals in order (`s:{sid}:rt`: `+tag` per positive, `-tag` per
  quick skip, newest first). Each counts `0.8**age`.
- The share is divided by the tags still net positive, not by all positives. As skips wear coffee
  down, kitten takes its share.
- A persona's seeded counts keep their proportions but are scaled to the total live signals can
  reach (1 / (1 − 0.8) = 5). At 140–220 seeded positives, live likes otherwise did nothing.
- Tag candidates use the same share.

Measured with `make personalization` on the base model (v0), old code against new:

| | old | new |
|---|---|---|
| REC-08, B in window 2 (3 pairs) | 0, 0, 0 | 7, 8, 7 |
| REC-08, A in window 2 | 9, 6, 7 | 3, 2, 3 |
| Control: one B like, still following A: A in window 2 | 10, 10, 10 | 10, 10, 10 |
| REC-04 / 05 / 06 | 45/45, 10s, 12s | unchanged |
| REC-07, first other topic at card | 3–4 | 3 |

Decay sweep (new normalization): 1.0 left REC-08 at 0; 0.9 gave B 5–6; 0.8 gave 7–8; 0.7 and
0.6 gave 8–9 but REC-08 already passed at 0.8, and the faster the fade, the more one stray like
weighs. **0.8 chosen.** The decay is per signal, not per second.

Persona sessions (6 personas, seed + follow a topic for 10 cards): coffee went from 0–1/10 to
9–10/10. Kitten and sunset are still 0/10 on personas, before and after. A small topic isn't
retrieved for a persona's history vector, and adding candidates for the newest liked tag didn't
change that, so that change was reverted. **Open gap**, not caused by this change.

The baseline script now copies the artifacts without `versions/`. A running dev server's online
trainer was publishing new versions into `data/artifacts` during these runs (v1009 → v1086), so the
script was silently measuring whatever was latest. It now always measures the base model.
`test_quick_skips_cancel_likes_for_a_tag` was updated: under recency, two recent skips outweigh
two older likes (below neutral, not exactly 0). New tests: `test_recent_positives_outweigh_older_
ones_in_tag_share` and `test_persona_seed_keeps_its_shares_but_cannot_drown_a_live_like` (both
fail on the old code). Backend 72 tests, browser 49/49.

## CI: the wheel tests failed on the runner, not locally

The first CI run of the new suite took 6 min 20 s for the frontend job (backend 55 s). 46 tests
passed, and WHL-01, WHL-03 and WHL-04 failed: a flick moved 40 cards or none. The app tells wheel
gestures apart by timing (250 ms of quiet = a new gesture). The helper sent each of a flick's 40
events as one driver round trip, and on a loaded 2-core runner a round trip can take longer than
250 ms. Measured locally at 6x CPU throttling: round-trip gaps reached 256 ms; events fired
inside the page on its own timer peaked at 58 ms.

The trackpad helpers (`wheelSeq`) now fire the events inside the page at the point a pointer
resting on the card would hit. Real-input checks stay: WHL-01's mouse notch and page-scroll check,
and WHL-05's steady mouse wheel. Mutation check: with the "new flick inside momentum" rule
disabled, WHL-03 still fails (2 cards, not 12), as do WHL-01, 04 and 05.

## Deploy check: model versions were never deleted

Each published version is a 9.3 MB `tower_v{n}.npz`, and nothing removed old ones. A local dev
server had piled up 1,336 files (12 GB) in about a day. The hosted defaults (trainer on, replay at
120×) publish about every 10 s, roughly 3 GB an hour, which would fill a free Space's disk within a
day. `publish_version` now keeps the newest 5 (`KEEP_VERSIONS`), about 50 s of margin for an API
that has read `LATEST` but not yet loaded the file. Test: `test_publishing_keeps_only_the_newest_
versions`. README now has screenshots (docs/), taken from the app running on the full model.

## Deployed: Cloud Run + Vercel

Hugging Face refused to create the Docker Space (402: Docker Spaces on free CPU now need PRO), so
the backend went to Google Cloud Run: `scripts/deploy_cloudrun.sh`, built remotely by Cloud Build,
2 GiB, `--max-instances 1` (state is in process memory), scale to zero to stay in the free tier.
Costs of that choice: after an idle spell the instance stops, so the model and sessions reset to
the base model, and with request-based CPU the online trainer only runs while requests are open
(someone swiping, or the dashboard's SSE stream). A new project's build account had no permissions;
it needed `roles/run.builder`. Cloud Run's front end answers `/healthz` itself (paths ending in
`z` are reserved), so the hosted health check is not reachable there; the app never calls it.
Vercel did not detect Next.js on the first deploy (`frontend/vercel.json` now pins it).
Checked live: session + /recommend work, CORS allows the Vercel origins and rejects others, and
the feed, System and Results pages load in a browser with no console errors. Still unverified:
`PULSE_PROXY_HOPS=1` against Cloud Run's X-Forwarded-For.

## Fix: spamming L broke the page layout

Reported on the live site: pressing L repeatedly made the page jump. Two causes. A held L
auto-repeats about 30 times a second, and each repeat toggled like/unlike and sent an event. And
each like/unlike adds or removes a row in "what you just told it"; a removed row faded out over
0.45 s while still taking up space, so fast toggles stacked fading rows. Measured on the live site
at 1280x720: 45 presses 33 ms apart grew the list to 23 rows (844 px), and the page, which centers
its tallest column, moved the phone down 195 px. Fixes: L and W ignore `e.repeat`; the list uses
`AnimatePresence mode="popLayout"`, so a fading row leaves the layout at once. Regression tests
(both failed before the fix): LIKE-06 (holding L sends one like; a fresh press still unlikes) and
LIKE-07 (a 45-press burst at 1280x720 moves the phone by less than 1 px; 45 events arrive). At
1440x900, the suite's default, there is room for the panel to grow, so LIKE-07 pins 1280x720.
Browser suite 51/51.

## Frontend now deploys from Git

The Vercel project was linked to the GitHub repo, so each push started a Vercel build, and it
failed: it built from the repo root, where there is no Next.js (`NEXT_NO_VERSION`). Set Root
Directory to `frontend` and `NEXT_PUBLIC_API_URL` for Production (a Git build gets no
`--build-env`; without it the site would call `localhost:8000`). `reports/` is committed and
`prebuild` copies it in, since the build may read outside its root. With the root set, CLI deploys
from `frontend/` fail ("Root Directory frontend does not exist"), so `scripts/deploy_vercel.sh` is
gone; pushes to main deploy. Checked: commit 8facff3 rebuilt from Git, serves the domain, talks to
Cloud Run, and the three pages load with no console errors.

## CI flakes: dwell-time tests ran on the runner's clock

6 of the last 11 CI runs failed, each on a test whose claim depends on how long a card stayed on
screen: EVT-01 ("a quick swipe is a skip": CI measured 1,880 and 1,833 ms against the 1,500 ms
skip mark), QUE-06 and TCH-01 ("flicking past a revisited card is not a skip": the revisit took
over 1.5 s, so the app correctly sent a view). The app was right each time; the tests assumed a
2-core runner acts faster than the skip mark. These three now freeze the page clock
(`freezeClock`: `page.clock.install` + `pauseAt`). Page time then moves only when a helper steps
it: the card waits step one 16 ms frame per look, the touch swipe one frame per move. A 100 ms
step was tried first; it let enough page time pass while waiting that a short card reached its
long-view mark. Proof: with a 3 s real stall injected at each test's timing-sensitive moment, all
three pass frozen and all three fail on the real clock. I also missed these failures for several
pushes because I didn't check CI after each one.
The first CI re-run of that fix failed QUE-06 on a different cause: `a` was null. `cardId` waited
for a settled card, then read it a second time to return it; a one-pixel change between the two
reads made the second one null. It now returns the value the successful look saw.

## Fix: "Offline" banner on a working connection

Reported on the live site. Cloud Run's front end was rejecting some calls (429, "no available
instance"; 5 of 23 `/events` calls in one 35 s spell). Those 429s appear to carry no CORS headers,
so the browser sees a network error. Three causes, three fixes:

- **Memory:** the service hit its 2 GiB limit every 5-6 h. fakeredis drops an expired key only when
  it is read again, and replayed users never come back; the trainer also kept every session's
  history. Now `StateStore.sweep()` runs every minute (`PULSE_SWEEP_INTERVAL_S`), and the trainer
  keeps 5,000 sessions and at most 10,000 waiting examples. Simulated 6 h of replay (520k events):
  keys level off at ~214k, RSS at about +200 MB. Not yet confirmed on the live service.
- **Catch-up bursts:** Cloud Run stops the CPU between requests, but the replay's clock ran on, so
  the next request paid for everything missed (10 min frozen: 3.8 s of blocked event loop on a
  Mac). The replay clock now pauses (`MAX_LAG_S`); no row is skipped.
- **Lost swipes:** a failed event was never resent. `components/feed/outbox.ts` keeps events until
  accepted and retries with backoff, oldest first; the banner appears only after 2.5 s of failures.
  Each event has an `id`, and `/events` counts a repeated id once (for 15 min). Unsent events are
  still lost if the tab is closed. Tests: ERR-19, 20, 21.

One instance is still the ceiling, so Cloud Run can still reject a call; a restart still clears
sessions.
