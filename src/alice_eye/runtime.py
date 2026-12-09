"""Runtime wiring for fleet supervision, ingestion, detection, and storage."""

import asyncio
from collections.abc import Iterable, Sequence
from typing import Any

from alice_eye.adapters.base import AdapterRegistry
from alice_eye.adapters.simulated import SimulatedAdapter
from alice_eye.config.settings import Settings
from alice_eye.core.models import InstrumentSpec
from alice_eye.core.registry import ShardedRegistry
from alice_eye.detection.engine import DetectionEngine
from alice_eye.detection.rules import DetectionRule, MetadataThresholdRule
from alice_eye.ingestion.pipeline import IngestionPipeline
from alice_eye.ingestion.supervisor import FleetSupervisor
from alice_eye.observability.metrics import FleetMetrics
from alice_eye.storage.base import AlertSink, ObservationSink
from alice_eye.storage.memory import InMemoryRingSink


class SurveillanceRuntime:
    """Assembles and coordinates all subsystems of an alice-eye node."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        adapters: AdapterRegistry | None = None,
        observation_sink: ObservationSink | None = None,
        alert_sink: AlertSink | None = None,
        rules: Sequence[DetectionRule] | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.metrics = FleetMetrics()
        self.registry = ShardedRegistry(shard_count=self.settings.shard_count)

        if adapters is None:
            adapters = AdapterRegistry(default_adapter=SimulatedAdapter())
        self.adapters = adapters

        default_sink = InMemoryRingSink(capacity=self.settings.ring_sink_capacity)
        self.observation_sink: ObservationSink = observation_sink or default_sink
        self.alert_sink: AlertSink = alert_sink or default_sink
        self.default_ring_sink: InMemoryRingSink | None = (
            default_sink
            if observation_sink is None or alert_sink is None
            else None
        )

        active_rules: Sequence[DetectionRule] = (
            rules if rules is not None else (MetadataThresholdRule(),)
        )
        self.detection_engine = DetectionEngine(
            registry=self.registry,
            alert_sink=self.alert_sink,
            metrics=self.metrics,
            rules=active_rules,
        )
        self.pipeline = IngestionPipeline(
            observation_sink=self.observation_sink,
            detection_engine=self.detection_engine,
            metrics=self.metrics,
            queue_maxsize=self.settings.queue_maxsize,
            batch_size=self.settings.batch_size,
            flush_interval_s=self.settings.flush_interval_s,
            backpressure_policy=self.settings.backpressure_policy,
        )
        self.supervisor = FleetSupervisor(
            registry=self.registry,
            adapters=self.adapters,
            pipeline=self.pipeline,
            metrics=self.metrics,
            max_concurrent_workers=self.settings.max_concurrent_workers,
            offline_failure_threshold=self.settings.offline_failure_threshold,
            shutdown_timeout_s=self.settings.shutdown_timeout_s,
        )

    def register_instruments(self, specs: Iterable[InstrumentSpec]) -> None:
        """Register an iterable of instrument specs into the sharded registry."""
        self.registry.register_many(specs)

    async def run(
        self,
        *,
        stop_event: asyncio.Event | None = None,
        duration_s: float | None = None,
    ) -> FleetMetrics:
        """Run adapters, shard polling, and ingestion until stopped or duration elapses."""
        supervisor_stop = stop_event or asyncio.Event()
        pipeline_stop = asyncio.Event()

        async def _auto_stop() -> None:
            if duration_s is not None:
                await asyncio.sleep(duration_s)
                supervisor_stop.set()

        await self.adapters.connect_all()
        try:
            supervisor_task = asyncio.create_task(
                self.supervisor.run(supervisor_stop),
                name="fleet-supervisor",
            )
            pipeline_task = asyncio.create_task(
                self.pipeline.run(pipeline_stop),
                name="ingestion-pipeline",
            )
            timer_task = (
                asyncio.create_task(_auto_stop(), name="duration-timer")
                if duration_s is not None
                else None
            )

            try:
                await supervisor_task
            finally:
                if timer_task is not None and not timer_task.done():
                    timer_task.cancel()
                # Stop the pipeline only after all in-flight polls finish submitting.
                pipeline_stop.set()
                await pipeline_task
        finally:
            await self.adapters.close_all()
            await self.observation_sink.close()
            if id(self.alert_sink) != id(self.observation_sink):
                await self.alert_sink.close()

        return self.metrics

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of fleet and pipeline metrics."""
        return {
            "app": self.settings.app_name,
            "environment": self.settings.environment,
            "instruments_total": len(self.registry),
            "shard_count": self.registry.shard_count,
            "status_summary": {
                status.value: count
                for status, count in self.registry.status_summary().items()
            },
            "queue_pending": self.pipeline.pending_count,
            "metrics": self.metrics.to_dict(),
        }
