"""Read KuaiRand-Pure CSVs into typed polars frames and split them."""

from dataclasses import dataclass
from pathlib import Path

import polars as pl

LOG_COLS = [
    "user_id", "video_id", "date", "hourmin", "time_ms", "is_click", "is_like",
    "long_view", "play_time_ms", "duration_ms", "is_rand", "tab",
]  # fmt: skip
TRAIN_LOG = "log_standard_4_08_to_4_21_pure.csv"
REPLAY_LOG = "log_standard_4_22_to_5_08_pure.csv"
TEST_LOG = "log_random_4_22_to_5_08_pure.csv"
USERS = "user_features_pure.csv"
VIDEOS = "video_features_basic_pure.csv"


@dataclass(frozen=True)
class RawData:
    train: pl.DataFrame  # standard policy, earlier dates
    replay: pl.DataFrame  # standard policy, later dates (streamed in time order)
    test: pl.DataFrame  # random exposure, unbiased, never trained on
    users: pl.DataFrame
    videos: pl.DataFrame

    @property
    def n_users(self) -> int:
        return self.users.height

    @property
    def n_items(self) -> int:
        return self.videos.height


def read_log(path: Path) -> pl.DataFrame:
    df = pl.read_csv(path, columns=LOG_COLS)
    df = df.with_columns(
        pl.col("user_id", "video_id").cast(pl.Int32),
        pl.col("time_ms").cast(pl.Int64),
        pl.col("is_click", "is_like", "long_view", "is_rand").cast(pl.Int8),
        pos=((pl.col("is_click") == 1) | (pl.col("long_view") == 1)).cast(pl.Int8),
    )
    return df.sort("time_ms")


def load_raw(raw_dir: Path) -> RawData:
    users = pl.read_csv(raw_dir / USERS, infer_schema_length=0).with_columns(
        pl.col("user_id").cast(pl.Int32)
    )
    videos = pl.read_csv(raw_dir / VIDEOS, infer_schema_length=0).with_columns(
        pl.col("video_id").cast(pl.Int32)
    )
    users, videos = users.sort("user_id"), videos.sort("video_id")
    # Raw IDs are used directly as embedding rows, so they must be 0..n-1.
    assert users["user_id"].to_list() == list(range(users.height)), "user ids not contiguous"
    assert videos["video_id"].to_list() == list(range(videos.height)), "video ids not contiguous"
    return RawData(
        train=read_log(raw_dir / TRAIN_LOG),
        replay=read_log(raw_dir / REPLAY_LOG),
        test=read_log(raw_dir / TEST_LOG),
        users=users,
        videos=videos,
    )
