"""Tests for bounded queue backpressure policies and batch flushing."""

import asyncio

from alice_eye.core.models import BackpressurePolicy, Observation
from alice_eye.core.registry import ShardedRegistry
from alice_eye.detection.engine import DetectionEngine
from alice_eye.ingestion.pipeline import IngestionPipeline
from alice_eye.observability.metrics import FleetMetrics
from alice_eye.storage.memory import InMemoryRingSink


def _obs(index: int) -> Observation:
    return Observation(instrument_id="inst-1", metric="temp", value=float(index), sequence=index)


async def test_drop_oldest_backpressure() -> None:
    sink = InMemoryRingSink(capacity=100)
    metrics = FleetMetrics()
    engine = DetectionEngine(registry=ShardedRegistry(4), alert_sink=sink, metrics=metrics)
    pipeline = IngestionPipeline(
        observation_sink=sink,
        detection_engine=engine,
        metrics=metrics,
        queue_maxsize=2,
        batch_size=10,
        flush_interval_s=0.05,
        backpressure_policy=BackpressurePolicy.DROP_OLDEST,
    )

    accepted = await pipeline.submit([_obs(1), _obs(2), _obs(3)])
    assert accepted == 3
    assert metrics.observations_dropped == 1

    stop_event = asyncio.Event()
    stop_event.set()
    await pipeline.run(stop_event)

    stored = [item.value for item in sink.recent_observations()]
    assert stored == [2.0, 3.0]


async def test_drop_newest_backpressure() -> None:
    sink = InMemoryRingSink(capacity=100)
    metrics = FleetMetrics()
    engine = DetectionEngine(registry=ShardedRegistry(4), alert_sink=sink, metrics=metrics)
    pipeline = IngestionPipeline(
        observation_sink=sink,
        detection_engine=engine,
        metrics=metrics,
        queue_maxsize=2,
        batch_size=10,
        flush_interval_s=0.05,
        backpressure_policy=BackpressurePolicy.DROP_NEWEST,
    )

    accepted = await pipeline.submit([_obs(1), _obs(2), _obs(3)])
    assert accepted == 2
    assert metrics.observations_dropped == 1

    stop_event = asyncio.Event()
    stop_event.set()
    await pipeline.run(stop_event)

    stored = [item.value for item in sink.recent_observations()]
    assert stored == [1.0, 2.0]
