"""EventBus: Redpanda/Kafka locally, an in-process asyncio fan-out for the cheap hosted demo.

Selected by PULSE_BUS_URL: "memory://" (default) or "kafka://host:port".
Each consumer group (e.g. "state", "trainer") receives every event once.
"""

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator
from typing import Protocol

from pulse.stream.events import Event

log = logging.getLogger(__name__)
TOPIC = "pulse.events"
QUEUE_MAX_BATCHES = 10_000


class EventBus(Protocol):
    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    async def publish(self, events: list[Event]) -> None: ...
    def subscribe(self, group: str) -> AsyncIterator[list[Event]]: ...


class MemoryBus:
    def __init__(self) -> None:
        self._queues: dict[str, asyncio.Queue[list[Event]]] = {}
        self.dropped = 0

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    def _queue(self, group: str) -> asyncio.Queue[list[Event]]:
        return self._queues.setdefault(group, asyncio.Queue(QUEUE_MAX_BATCHES))

    async def publish(self, events: list[Event]) -> None:
        for q in self._queues.values():
            try:
                q.put_nowait(events)
            except asyncio.QueueFull:
                # ponytail: drop under overload instead of blocking the request path; the
                # dashboard shows `dropped`. Kafka mode has real backpressure/retention.
                self.dropped += len(events)

    async def subscribe(self, group: str) -> AsyncIterator[list[Event]]:
        q = self._queue(group)
        while True:
            yield await q.get()


class KafkaBus:
    def __init__(self, bootstrap: str) -> None:
        self.bootstrap = bootstrap
        self._producer = None
        self.dropped = 0

    async def start(self) -> None:
        from aiokafka import AIOKafkaProducer

        self._producer = AIOKafkaProducer(
            bootstrap_servers=self.bootstrap, linger_ms=5, value_serializer=str.encode
        )
        await self._producer.start()

    async def stop(self) -> None:
        if self._producer is not None:
            await self._producer.stop()

    async def publish(self, events: list[Event]) -> None:
        assert self._producer is not None, "KafkaBus.start() not called"
        for e in events:
            # Key by session so one session's events stay ordered within a partition.
            await self._producer.send(TOPIC, e.model_dump_json(), key=e.session_id.encode())

    async def subscribe(self, group: str) -> AsyncIterator[list[Event]]:
        from aiokafka import AIOKafkaConsumer

        consumer = AIOKafkaConsumer(
            TOPIC, bootstrap_servers=self.bootstrap, group_id=f"pulse-{group}",
            auto_offset_reset="latest", enable_auto_commit=True,
        )  # fmt: skip
        await consumer.start()
        try:
            while True:
                batches = await consumer.getmany(timeout_ms=100, max_records=1000)
                events = []
                for records in batches.values():
                    for r in records:
                        try:
                            events.append(Event.model_validate(json.loads(r.value)))
                        except ValueError:
                            log.warning("skipping malformed event at offset %s", r.offset)
                if events:
                    yield events
        finally:
            with contextlib.suppress(Exception):
                await consumer.stop()


def make_bus(url: str) -> EventBus:
    if url.startswith("memory://"):
        return MemoryBus()
    if url.startswith("kafka://"):
        return KafkaBus(url.removeprefix("kafka://"))
    raise ValueError(f"unsupported bus url: {url}")
