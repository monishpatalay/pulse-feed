"""Everything the API needs besides model weights, exported by training so serving never reads
the raw dataset: item features, train-window popularity, user profile codes, demo personas."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl

from pulse.data.features import ItemFeatures, Popularity, UserFeatures

N_PERSONAS_PER_TAG = 2
N_PERSONA_TAGS = 12
MIN_PERSONA_POSITIVES = 50


@dataclass(frozen=True)
class Persona:
    user_id: int
    label: str
    top_tags: list[int]
    n_events: int
    n_clicks: int
    n_pos: int
    tag_pos: dict[str, int]  # tag (as str for JSON) -> positive count
    history: list[tuple[int, float]]  # (item, weight), oldest first, <= history_len


@dataclass(frozen=True)
class ServingTables:
    items: ItemFeatures
    pop: Popularity
    user_cats: np.ndarray
    personas: dict[int, Persona]

    @property
    def n_items(self) -> int:
        return len(self.items.primary_tag)

    def save(self, directory: Path) -> None:
        np.savez(
            directory / "serving_tables.npz",
            tags=self.items.tags,
            primary_tag=self.items.primary_tag,
            duration_bucket=self.items.duration_bucket,
            duration_s=self.items.duration_s,
            video_type=self.items.video_type,
            n_tags=self.items.n_tags,
            impressions=self.pop.impressions,
            click_rate=self.pop.click_rate,
            long_view_rate=self.pop.long_view_rate,
            user_cats=self.user_cats,
        )
        personas = [asdict(p) for p in self.personas.values()]
        (directory / "personas.json").write_text(json.dumps(personas))

    @classmethod
    def load(cls, directory: Path) -> "ServingTables":
        with np.load(directory / "serving_tables.npz") as z:
            items = ItemFeatures(
                tags=z["tags"],
                primary_tag=z["primary_tag"],
                duration_bucket=z["duration_bucket"],
                duration_s=z["duration_s"],
                video_type=z["video_type"],
                n_tags=int(z["n_tags"]),
            )
            pop = Popularity(z["impressions"], z["click_rate"], z["long_view_rate"])
            user_cats = z["user_cats"]
        raw = json.loads((directory / "personas.json").read_text())
        personas = {
            p["user_id"]: Persona(**{**p, "history": [tuple(h) for h in p["history"]]}) for p in raw
        }
        return cls(items, pop, user_cats, personas)


def build_personas(
    train: pl.DataFrame, items: ItemFeatures, history_len: int
) -> dict[int, Persona]:
    """Pick active users with clearly different tastes: for the most common favourite tags, the
    most active users whose favourite is that tag. Their state is as of the end of training."""
    log = train.with_columns(tag=pl.Series(items.primary_tag[train["video_id"].to_numpy()]))
    pos = log.filter(pl.col("pos") == 1)
    fav = (
        pos.group_by("user_id", "tag")
        .len()
        .sort(["user_id", "len"], descending=[False, True])
        .group_by("user_id", maintain_order=True)
        .first()
        .rename({"tag": "fav", "len": "fav_n"})
    )
    totals = pos.group_by("user_id").len().rename({"len": "n_pos"})
    cand = fav.join(totals, on="user_id")
    # Small datasets (the test fixture) may have nobody above the bar: relax to the most active.
    bar = min(MIN_PERSONA_POSITIVES, int(cand["n_pos"].max()))
    cand = cand.filter(pl.col("n_pos") >= bar)
    top_tags = cand.group_by("fav").len().sort("len", descending=True).head(N_PERSONA_TAGS)["fav"]
    chosen = (
        cand.filter(pl.col("fav").is_in(top_tags.to_list()))
        .sort("n_pos", descending=True)
        .group_by("fav", maintain_order=True)
        .head(N_PERSONAS_PER_TAG)["user_id"]
        .to_list()
    )
    out = {}
    for uid in chosen:
        ul = log.filter(pl.col("user_id") == uid).sort("time_ms")
        up = ul.filter(pl.col("pos") == 1)
        tag_counts = up.group_by("tag").len().sort("len", descending=True)
        hist = up.tail(history_len)
        weights = np.where(hist["long_view"].to_numpy() == 1, 2.0, 1.0)
        tags = tag_counts["tag"].to_list()
        out[uid] = Persona(
            user_id=uid,
            label=f"Fan of #{tags[0]}" + (f" & #{tags[1]}" if len(tags) > 1 else ""),
            top_tags=tags[:3],
            n_events=ul.height,
            n_clicks=int(ul["is_click"].sum()),
            n_pos=up.height,
            tag_pos={str(t): int(n) for t, n in zip(tags, tag_counts["len"], strict=True)},
            history=[
                (int(i), float(w)) for i, w in zip(hist["video_id"].to_list(), weights, strict=True)
            ],
        )
    return out


def build_tables(
    train: pl.DataFrame, items: ItemFeatures, pop: Popularity, users: UserFeatures, history_len: int
) -> ServingTables:
    return ServingTables(items, pop, users.cats, build_personas(train, items, history_len))
