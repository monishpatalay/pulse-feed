"""Standalone state consumer for Kafka mode (the API runs the same loop in-process by default).

    PULSE_BUS_URL=kafka://localhost:19092 PULSE_REDIS_URL=redis://localhost:6379/0 \
        uv run python -m pulse.stream.consumer
"""

import asyncio
import logging

from pulse.config import get_settings
from pulse.serving.state import StateStore, connect
from pulse.serving.tables import ServingTables
from pulse.stream.bus import make_bus


async def main() -> None:
    logging.basicConfig(level=logging.INFO)
    cfg = get_settings()
    tables = ServingTables.load(cfg.artifacts_dir)
    store = StateStore(connect(cfg.redis_url), cfg.history_len)
    bus = make_bus(cfg.bus_url)
    await bus.start()
    applied = 0
    try:
        async for batch in bus.subscribe("state"):
            applied += await store.apply(batch, tables)
            logging.info("applied %d events (total %d)", len(batch), applied)
    finally:
        await bus.stop()


if __name__ == "__main__":
    asyncio.run(main())
