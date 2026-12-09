"""Bounded async ingestion queue with configurable backpressure and batching."""

import asyncio
from collections.abc import Sequence
from contextlib import suppress

import structlog

from alice_eye.core.exceptions import PipelineBackpressureError
from alice_eye.core.models import BackpressurePolicy, Observation
from alice_eye.detection.engine import DetectionEngine
from alice_eye.ingestion._concurrency import race_with_stop
from alice_eye.observability.metrics import FleetMetrics
from alice_eye.storage.base import ObservationSink

logger = structlog.get_logger(__name__)


class IngestionPipeline:
    """Buffers observations in a bounded queue and flushes micro-batches downstream."""

    def __init__(
        self,
        *,
        observation_sink: ObservationSink,
        detection_engine: DetectionEngine,
        metrics: FleetMetrics,
        queue_maxsize: int = 10_000,
        batch_size: int = 250,
        flush_interval_s: float = 0.5,
        backpressure_policy: BackpressurePolicy = BackpressurePolicy.DROP_OLDEST,
    ) -> None:
        if queue_maxsize < 1 or batch_size < 1 or flush_interval_s <= 0:
            raise ValueError("queue_maxsize, batch_size, and flush_interval_s must be positive")
        self._queue: asyncio.Queue[Observation] = asyncio.Queue(maxsize=queue_maxsize)
        self._observation_sink = observation_sink
        self._detection_engine = detection_engine
        self._metrics = metrics
        self._batch_size = batch_size
        self._flush_interval_s = flush_interval_s
        self._policy = backpressure_policy

    @property
    def pending_count(self) -> int:
        return self._queue.qsize()

    async def submit(self, observations: Sequence[Observation]) -> int:
        """Enqueue observations according to the configured backpressure policy."""
        accepted = 0
        for observation in observations:
            if await self._enqueue_one(observation):
                accepted += 1
        return accepted

    async def _enqueue_one(self, observation: Observation) -> bool:
        if not self._queue.full():
            self._queue.put_nowait(observation)
            self._metrics.observations_ingested += 1
            return True

        if self._policy == BackpressurePolicy.DROP_NEWEST:
            self._metrics.observations_dropped += 1
            return False

        if self._policy == BackpressurePolicy.DROP_OLDEST:
            with suppress(asyncio.QueueEmpty):
                self._queue.get_nowait()
                self._queue.task_done()
                self._metrics.observations_dropped += 1
            try:
                self._queue.put_nowait(observation)
                self._metrics.observations_ingested += 1
                return True
            except asyncio.QueueFull as exc:
                raise PipelineBackpressureError("Queue stayed full after eviction") from exc

        await self._queue.put(observation)
        self._metrics.observations_ingested += 1
        return True

    async def _pop_with_stop(
        self,
        stop_event: asyncio.Event,
        max_wait_s: float,
    ) -> Observation | None:
        if not self._queue.empty():
            queued = self._queue.get_nowait()
            self._queue.task_done()
            return queued
        completed, popped = await race_with_stop(self._queue.get(), stop_event, max_wait_s)
        if not completed or popped is None:
            return None
        self._queue.task_done()
        return popped

    async def _collect_batch(self, stop_event: asyncio.Event) -> list[Observation]:
        first = await self._pop_with_stop(stop_event, self._flush_interval_s)
        if first is None:
            return []

        batch = [first]
        deadline = asyncio.get_running_loop().time() + self._flush_interval_s
        while len(batch) < self._batch_size:
            while len(batch) < self._batch_size and not self._queue.empty():
                batch.append(self._queue.get_nowait())
                self._queue.task_done()

            if len(batch) >= self._batch_size or stop_event.is_set():
                break

            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                break

            nxt = await self._pop_with_stop(stop_event, remaining)
            if nxt is None:
                break
            batch.append(nxt)

        return batch

    async def _flush_batch(self, batch: list[Observation]) -> None:
        if not batch:
            return
        try:
            await self._observation_sink.write_observations(batch)
            await self._detection_engine.process_batch(batch)
            self._metrics.batches_flushed += 1
        except Exception as exc:
            self._metrics.sink_errors += 1
            logger.exception("pipeline.flush_failed", batch_size=len(batch), error=str(exc))

    async def run(self, stop_event: asyncio.Event) -> None:
        """Continuously batch and flush observations until stopped and drained."""
        while not stop_event.is_set() or not self._queue.empty():
            batch = await self._collect_batch(stop_event)
            if batch:
                await self._flush_batch(batch)
