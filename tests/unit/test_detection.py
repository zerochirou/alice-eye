"""Tests for threshold detection rules and batch alert emission."""

from collections.abc import Callable

from alice_eye.core.models import InstrumentSpec, Observation, Severity
from alice_eye.core.registry import ShardedRegistry
from alice_eye.detection.engine import DetectionEngine
from alice_eye.detection.rules import FixedThresholdRule, MetadataThresholdRule
from alice_eye.observability.metrics import FleetMetrics
from alice_eye.storage.memory import InMemoryRingSink


async def test_metadata_and_fixed_threshold_rules(
    make_spec: Callable[..., InstrumentSpec],
) -> None:
    registry = ShardedRegistry(4)
    registry.register(
        make_spec("sensor-1", metadata={"min_threshold": 10.0, "max_threshold": 30.0})
    )
    sink = InMemoryRingSink(capacity=100)
    metrics = FleetMetrics()
    engine = DetectionEngine(
        registry=registry,
        alert_sink=sink,
        metrics=metrics,
        rules=[
            MetadataThresholdRule(severity=Severity.WARNING),
            FixedThresholdRule(
                name="critical_heat",
                metric="temperature_c",
                max_value=50.0,
                severity=Severity.CRITICAL,
            ),
        ],
    )

    batch = [
        Observation(instrument_id="sensor-1", metric="temperature_c", value=20.0),
        Observation(instrument_id="sensor-1", metric="temperature_c", value=55.0),
        Observation(instrument_id="sensor-1", metric="temperature_c", value=True),
    ]
    alerts = await engine.process_batch(batch)

    assert len(alerts) == 2
    assert {alert.rule_name for alert in alerts} == {"metadata_threshold", "critical_heat"}
    assert metrics.alerts_emitted == 2
    assert len(sink.recent_alerts()) == 2
