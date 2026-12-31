"""Live online trainer: consume events, every `online_interval_s` run a few SGD steps on the
new positives, publish a new model version (the API hot-swaps it).

In-process (hosted demo):   PULSE_RUN_TRAINER=true uvicorn pulse.serving.app:app
Standalone (Kafka mode):    PULSE_BUS_URL=kafka://localhost:19092 python -m pulse.online.trainer
"""

import asyncio
import logging
import time
from collections import OrderedDict, deque

import numpy as np
import torch

from pulse.config import Settings, get_settings
from pulse.models.two_tower import TowerBatch, TwoTower
from pulse.online.updater import OnlineUpdater
from pulse.online.versions import publish_version
from pulse.serving.tables import ServingTables
from pulse.stream.bus import make_bus
from pulse.stream.events import Event, derive_signals

log = logging.getLogger("pulse.trainer")
MAX_SESSIONS = 5_000  # sessions whose history is kept; the least recently active go first
MAX_BACKLOG = 10_000  # examples waiting for the next update (~1 KB each); the oldest go first


class LiveTrainer:
    def __init__(self, cfg: Settings, tables: ServingTables):
        self.cfg = cfg
        self.tables = tables
        model = TwoTower.load(cfg.artifacts_dir / "two_tower.pt")
        imp = tables.pop.impressions.astype(np.float64) + 1.0
        self.updater = OnlineUpdater(
            model, torch.from_numpy(np.log(imp / imp.sum())).float(), lr=cfg.online_lr,
            steps=cfg.online_steps, batch_size=cfg.batch_size, temperature=cfg.temperature,
            sparse_only=cfg.online_sparse_only, expiry_days=cfg.expiry_days, seed=cfg.seed,
        )  # fmt: skip
        self.anon = model.anon
        self.hist: OrderedDict[str, deque[tuple[int, float]]] = OrderedDict()
        self.buffer = self._new_buffer()
        self.n_updates = 0

    @staticmethod
    def _new_buffer() -> deque[tuple[int, np.ndarray, np.ndarray, np.ndarray, int, int]]:
        return deque(maxlen=MAX_BACKLOG)

    def observe(self, events: list[Event]) -> None:
        """Turn positives into training examples, each with the session's history *before* it."""
        L = self.cfg.history_len
        for e in events:
            if e.video_id >= self.tables.n_items:
                continue
            s = derive_signals(e, float(self.tables.items.duration_s[e.video_id]) * 1000)
            if not s.positive:
                continue
            uid = e.user_id if e.user_id is not None else self.anon
            cats = (
                self.tables.user_cats[uid] if e.user_id is not None
                else np.zeros_like(self.tables.user_cats[0])
            )  # fmt: skip
            h = self.hist.setdefault(e.session_id, deque(maxlen=L))
            self.hist.move_to_end(e.session_id)
            if len(self.hist) > MAX_SESSIONS:
                self.hist.popitem(last=False)
            items = np.full(L, -1, np.int64)
            weights = np.zeros(L, np.float32)
            if h:
                items[-len(h) :] = [i for i, _ in h]
                weights[-len(h) :] = [w for _, w in h]
            self.buffer.append((uid, cats, items, weights, e.video_id, e.ts))
            h.append((e.video_id, s.weight))

    def drain(self) -> list:
        out, self.buffer = self.buffer, self._new_buffer()
        return list(out)

    def train_and_publish(self, rows: list) -> dict:
        users = np.array([r[0] for r in rows], np.int64)
        items = np.array([r[4] for r in rows], np.int64)
        batch = TowerBatch(
            users, np.stack([r[1] for r in rows]), np.stack([r[2] for r in rows]),
            np.stack([r[3] for r in rows]), items,
        )  # fmt: skip
        now = int(time.time() * 1000)
        self.updater.mark_seen(users, items, np.full(len(rows), now))
        t0 = time.perf_counter()
        stats = self.updater.update(batch, now)
        loss = None if stats.loss is None else round(stats.loss, 4)
        meta = {
            "n_examples": stats.n_examples, "loss": loss,
            "touched_items": stats.touched_items, "expired_items": stats.expired_items,
            "train_ms": round((time.perf_counter() - t0) * 1000, 1),
        }  # fmt: skip
        meta["version_published"] = publish_version(
            self.cfg.artifacts_dir, self.updater.export(), meta
        )
        self.n_updates += 1
        return meta


async def trainer_loop(trainer: LiveTrainer, bus, on_update=None) -> None:
    async def collect() -> None:
        async for batch in bus.subscribe("trainer"):
            trainer.observe(batch)

    collector = asyncio.create_task(collect())
    try:
        while True:
            await asyncio.sleep(trainer.cfg.online_interval_s)
            rows = trainer.drain()
            if not rows:
                continue
            meta = await asyncio.to_thread(trainer.train_and_publish, rows)
            log.info("online update: %s", meta)
            if on_update:
                on_update(meta)
    finally:
        collector.cancel()


async def run_in_process(ctx) -> None:
    trainer = LiveTrainer(ctx.cfg, ctx.tables)

    def on_update(meta: dict) -> None:
        ctx.trainer_status = {**meta, "updates": trainer.n_updates, "at": time.time()}

    await trainer_loop(trainer, ctx.bus, on_update)


async def main() -> None:
    logging.basicConfig(level=logging.INFO)
    cfg = get_settings()
    bus = make_bus(cfg.bus_url)
    await bus.start()
    try:
        await trainer_loop(LiveTrainer(cfg, ServingTables.load(cfg.artifacts_dir)), bus)
    finally:
        await bus.stop()


if __name__ == "__main__":
    asyncio.run(main())
