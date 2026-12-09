"""Sharded fleet supervisor with bounded concurrency and jittered scheduling."""

import asyncio
import heapq
import random

import structlog

from alice_eye.adapters.base import AdapterRegistry
from alice_eye.core.models import InstrumentSpec
from alice_eye.core.registry import ShardedRegistry
from alice_eye.ingestion._concurrency import race_with_stop
from alice_eye.ingestion.pipeline import IngestionPipeline
from alice_eye.observability.metrics import FleetMetrics

logger = structlog.get_logger(__name__)

_MAX_BACKOFF_S = 60.0


class FleetSupervisor:
    """Schedules shard polling loops with a global worker concurrency cap."""

    def __init__(
        self,
        *,
        registry: ShardedRegistry,
        adapters: AdapterRegistry,
        pipeline: IngestionPipeline,
        metrics: FleetMetrics,
        max_concurrent_workers: int = 256,
        offline_failure_threshold: int = 3,
        shutdown_timeout_s: float = 10.0,
        seed: int | None = 42,
    ) -> None:
        self._registry = registry
        self._adapters = adapters
        self._pipeline = pipeline
        self._metrics = metrics
        self._semaphore = asyncio.Semaphore(max_concurrent_workers)
        self._offline_failure_threshold = offline_failure_threshold
        self._shutdown_timeout_s = shutdown_timeout_s
        self._rng = random.Random(seed)

    async def run(self, stop_event: asyncio.Event) -> None:
        """Run active shard loops concurrently until stop_event is set."""
        shard_tasks: list[asyncio.Task[None]] = []
        for shard_id in range(self._registry.shard_count):
            if self._registry.shard_items(shard_id):
                task = asyncio.create_task(
                    self._run_shard(shard_id, stop_event),
                    name=f"shard-{shard_id}",
                )
                shard_tasks.append(task)

        if not shard_tasks:
            await stop_event.wait()
            return

        await asyncio.gather(*shard_tasks)

    async def _run_shard(self, shard_id: int, stop_event: asyncio.Event) -> None:
        specs = self._registry.shard_items(shard_id)
        if not specs:
            return

        loop = asyncio.get_running_loop()
        now = loop.time()
        # Stagger initial polls within a short window to avoid synchronized bursts.
        heap: list[tuple[float, str]] = []
        spec_map: dict[str, InstrumentSpec] = {}
        for spec in specs:
            spec_map[spec.id] = spec
            jitter = self._rng.uniform(0.0, min(spec.poll_interval_s * 0.5, 0.25))
            heapq.heappush(heap, (now + jitter, spec.id))

        wake_event = asyncio.Event()
        in_flight: set[asyncio.Task[None]] = set()

        while not stop_event.is_set():
            wake_event.clear()
            now = loop.time()

            while heap and heap[0][0] <= now:
                _, instrument_id = heapq.heappop(heap)
                spec = spec_map[instrument_id]
                task = asyncio.create_task(
                    self._poll_and_reschedule(spec, heap, wake_event, stop_event),
                    name=f"poll-{spec.id}",
                )
                in_flight.add(task)
                task.add_done_callback(in_flight.discard)

            if stop_event.is_set():
                break

            max_wait_s = max(0.0, heap[0][0] - loop.time()) if heap else None
            await race_with_stop(wake_event.wait(), stop_event, max_wait_s)

        await self._drain_tasks(in_flight)

    async def _poll_and_reschedule(
        self,
        spec: InstrumentSpec,
        heap: list[tuple[float, str]],
        wake_event: asyncio.Event,
        stop_event: asyncio.Event,
    ) -> None:
        delay = spec.poll_interval_s
        try:
            async with self._semaphore:
                if stop_event.is_set():
                    return
                adapter = self._adapters.resolve(spec.kind)
                observations = await adapter.poll(spec)

            self._registry.record_success(spec.id)
            self._metrics.polls_succeeded += 1
            if observations:
                await self._pipeline.submit(observations)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._metrics.polls_failed += 1
            status = self._registry.record_failure(
                spec.id,
                str(exc),
                offline_after=self._offline_failure_threshold,
            )
            health = self._registry.get_health(spec.id)
            failures = health.consecutive_failures if health is not None else 1
            delay = min(spec.poll_interval_s * (2 ** min(failures, 6)), _MAX_BACKOFF_S)
            logger.warning(
                "instrument.poll_failed",
                instrument_id=spec.id,
                status=status.value,
                failures=failures,
                backoff_s=delay,
                error=str(exc),
            )
        finally:
            if not stop_event.is_set():
                next_due = asyncio.get_running_loop().time() + delay
                heapq.heappush(heap, (next_due, spec.id))
                wake_event.set()

    async def _drain_tasks(self, tasks: set[asyncio.Task[None]]) -> None:
        if not tasks:
            return
        pending_list = list(tasks)
        _, still_pending = await asyncio.wait(pending_list, timeout=self._shutdown_timeout_s)
        for task in still_pending:
            task.cancel()
        if still_pending:
            await asyncio.gather(*still_pending, return_exceptions=True)
