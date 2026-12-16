"""Generate a tiny synthetic KuaiRand-Pure-shaped dataset for tests and CI.

Same file names and columns as the real data. Each user prefers one tag, so a model that works
should beat chance on it. Run: uv run --project backend python scripts/make_fixture.py
"""

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

OUT = Path(__file__).resolve().parents[1] / "backend/tests/fixtures/kuairand"
N_USERS, N_ITEMS, N_TAGS = 60, 40, 5
LOG_COLS = [
    "user_id", "video_id", "date", "hourmin", "time_ms", "is_click", "is_like", "is_follow",
    "is_comment", "is_forward", "is_hate", "long_view", "play_time_ms", "duration_ms",
    "profile_stay_time", "comment_stay_time", "is_profile_enter", "is_rand", "tab",
]  # fmt: skip
USER_CAT_COLS = [
    "user_active_degree", "is_lowactive_period", "is_live_streamer", "is_video_author",
    "follow_user_num_range", "fans_user_num_range", "friend_user_num_range",
    "register_days_range", *[f"onehot_feat{i}" for i in range(18)],
]  # fmt: skip


def make_log(rng, item_tag, user_pref, durations, start, end, n, is_rand) -> pl.DataFrame:
    users = rng.integers(0, N_USERS, n)
    items = rng.integers(0, N_ITEMS, n)
    t0 = dt.datetime.combine(start, dt.time(), dt.UTC).timestamp() * 1000
    t1 = dt.datetime.combine(end + dt.timedelta(days=1), dt.time(), dt.UTC).timestamp() * 1000
    ts = np.sort(rng.uniform(t0, t1 - 1, n)).astype(np.int64)
    match = item_tag[items] == user_pref[users]
    click = rng.random(n) < np.where(match, 0.7, 0.15) * (0.6 if is_rand else 1.0)
    long_view = click & (rng.random(n) < np.where(match, 0.8, 0.3))
    when = [dt.datetime.fromtimestamp(t / 1000, dt.UTC) for t in ts]
    return pl.DataFrame(
        {
            "user_id": users,
            "video_id": items,
            "date": [int(w.strftime("%Y%m%d")) for w in when],
            "hourmin": [w.hour * 100 for w in when],
            "time_ms": ts,
            "is_click": click.astype(int),
            "is_like": (click & (rng.random(n) < 0.1)).astype(int),
            **{c: np.zeros(n, int) for c in ("is_follow", "is_comment", "is_forward", "is_hate")},
            "long_view": long_view.astype(int),
            "play_time_ms": (rng.random(n) * durations[items]).astype(int),
            "duration_ms": durations[items],
            "profile_stay_time": np.zeros(n, int),
            "comment_stay_time": np.zeros(n, int),
            "is_profile_enter": np.zeros(n, int),
            "is_rand": np.full(n, int(is_rand)),
            "tab": rng.integers(0, 3, n),
        }
    ).select(LOG_COLS)


def main() -> None:
    rng = np.random.default_rng(7)
    OUT.mkdir(parents=True, exist_ok=True)
    item_tag = rng.integers(1, N_TAGS + 1, N_ITEMS)
    user_pref = rng.integers(1, N_TAGS + 1, N_USERS)
    durations = rng.integers(5_000, 200_000, N_ITEMS)
    d = dt.date
    logs = {
        "log_standard_4_08_to_4_21_pure.csv": (d(2022, 4, 9), d(2022, 4, 21), 3000, False),
        "log_standard_4_22_to_5_08_pure.csv": (d(2022, 4, 22), d(2022, 5, 8), 1200, False),
        "log_random_4_22_to_5_08_pure.csv": (d(2022, 4, 22), d(2022, 5, 8), 1500, True),
    }
    for name, (start, end, n, is_rand) in logs.items():
        make_log(rng, item_tag, user_pref, durations, start, end, n, is_rand).write_csv(OUT / name)
    users = {"user_id": np.arange(N_USERS)}
    for c in USER_CAT_COLS:
        users[c] = rng.integers(0, 4, N_USERS)
    users["user_active_degree"] = rng.choice(["full_active", "high_active"], N_USERS)
    pl.DataFrame(users).write_csv(OUT / "user_features_pure.csv")
    tags = [str(t) if i % 7 else f"{t},{(t % N_TAGS) + 1}" for i, t in enumerate(item_tag)]
    pl.DataFrame(
        {
            "video_id": np.arange(N_ITEMS),
            "author_id": rng.integers(0, 10, N_ITEMS),
            "video_type": rng.choice(["NORMAL", "AD"], N_ITEMS, p=[0.9, 0.1]),
            "upload_dt": ["2022-04-01"] * N_ITEMS,
            "upload_type": ["ShortImport"] * N_ITEMS,
            "visible_status": [0.0] * N_ITEMS,
            "video_duration": durations.astype(float),
            "server_width": [720.0] * N_ITEMS,
            "server_height": [1280.0] * N_ITEMS,
            "music_id": rng.integers(0, 100, N_ITEMS),
            "music_type": [9.0] * N_ITEMS,
            "tag": tags,
        }
    ).write_csv(OUT / "video_features_basic_pure.csv")
    print(f"wrote fixture to {OUT}")


if __name__ == "__main__":
    main()
