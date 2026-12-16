"""Request path: user vector -> FAISS top-N (minus seen) -> score -> diversify -> explain."""

from dataclasses import dataclass, field

import numpy as np

from pulse.models.ranker import Ranker, assemble_features
from pulse.serving.model import ServingModel
from pulse.serving.reasons import explain, similarity_threshold
from pulse.serving.rerank import diversify
from pulse.serving.state import UserState
from pulse.serving.tables import ServingTables

TAG_SEEDS = 2  # the session's top live tags that get their own candidates
PER_TAG = 30  # best unseen videos added per seed tag


@dataclass
class Recommender:
    tables: ServingTables
    ranker: Ranker | None
    n_candidates: int
    _sim_cache: tuple[int, float] = (-1, 0.0)
    _by_tag: dict[int, np.ndarray] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        pt = self.tables.items.primary_tag
        self._by_tag = {int(t): np.flatnonzero(pt == t) for t in np.unique(pt)}

    def _tag_candidates(
        self, model: ServingModel, uvec: np.ndarray, state: UserState, seen: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Best unseen videos of the tags this session currently likes (net of skips).

        FAISS returns the top-N for the user vector, which a new viewer's popularity prior
        dominates; a small tag's videos never make that cut, so the live tag bonus would have
        nothing to boost. Scores are the same inner product FAISS uses."""
        net = {t: n - state.tag_skip.get(t, 0) for t, n in state.tag_pos.items()}
        seeds = sorted((t for t, v in net.items() if v > 0), key=lambda t: -net[t])[:TAG_SEEDS]
        ids, sims = [], []
        for t in seeds:
            items = self._by_tag.get(t, np.empty(0, np.int64))
            items = items[~np.isin(items, seen)]
            s = model.tower.item_vecs[items] @ uvec[0]
            top = np.argsort(-s)[:PER_TAG]
            ids.append(items[top])
            sims.append(s[top])
        if not ids:
            return np.empty(0, np.int64), np.empty(0, np.float32)
        return np.concatenate(ids), np.concatenate(sims)

    def _sim_threshold(self, model: ServingModel) -> float:
        if self._sim_cache[0] != model.version:
            self._sim_cache = (model.version, similarity_threshold(model.tower.item_vecs))
        return self._sim_cache[1]

    def recommend(self, model: ServingModel, state: UserState, k: int, hour: int) -> list[dict]:
        tower, t = model.tower, self.tables
        uid = state.user_id if state.user_id is not None else tower.anon
        cats = t.user_cats[uid] if state.user_id is not None else np.zeros_like(t.user_cats[0])
        uvec = tower.encode_users(
            np.array([uid]), cats[None], state.hist_items[None], state.hist_weights[None]
        )
        scores, ids = model.index.search(uvec, self.n_candidates + len(state.seen))
        seen = np.fromiter(state.seen, np.int64, len(state.seen))
        keep = ~np.isin(ids[0], seen)
        cand, retrieval = ids[0][keep][: self.n_candidates], scores[0][keep][: self.n_candidates]
        if len(cand) == 0:  # user has seen everything retrievable: start over
            cand, retrieval = ids[0][: self.n_candidates], scores[0][: self.n_candidates]
        extra, extra_sim = self._tag_candidates(model, uvec, state, seen)
        new = ~np.isin(extra, cand)
        cand = np.concatenate([cand, extra[new]])
        retrieval = np.concatenate([retrieval, extra_sim[new]]).astype(np.float32)

        p_click = np.full(len(cand), np.nan)
        score = retrieval
        if self.ranker is not None:
            x = assemble_features(
                t.items, t.pop.numeric(), np.repeat(cats[None], len(cand), 0), cand,
                state.counters(t.items.primary_tag[cand]), retrieval, np.full(len(cand), hour),
            )  # fmt: skip
            pred = self.ranker.predict(x)
            p_click, score = pred["p_click"], pred["score"]

        order = np.argsort(-score)
        picked = diversify(order.tolist(), t.items.primary_tag[cand], k)
        items = cand[picked]
        reasons = explain(
            items, tower.item_vecs, state.hist_items, state.fully_watched(), t.items.primary_tag,
            state.tag_pos, t.pop.impressions, self._sim_threshold(model),
        )  # fmt: skip
        return [
            {
                "video_id": int(items[j]),
                "score": round(float(score[i]), 4),
                "p_click": None if np.isnan(p_click[i]) else round(float(p_click[i]), 4),
                "reason": reasons[j],
                "card": self.card(int(items[j])),
            }
            for j, i in enumerate(picked)
        ]

    def card(self, item: int) -> dict:
        it, pop = self.tables.items, self.tables.pop
        return {
            "tags": [int(x) for x in it.tags[item] if x > 0],
            "primary_tag": int(it.primary_tag[item]),
            "duration_s": round(float(it.duration_s[item]), 1),
            "views": int(pop.impressions[item]),
            "ctr": round(float(pop.click_rate[item]), 3),
        }
