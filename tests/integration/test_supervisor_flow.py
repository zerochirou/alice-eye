"""Integration tests for full sharded supervisor and pipeline flow."""

from collections.abc import Callable

from alice_eye.config.settings import Settings
from alice_eye.core.models import InstrumentSpec, InstrumentStatus
from alice_eye.runtime import SurveillanceRuntime


async def test_runtime_polls_shards_emits_alerts_and_tracks_failures(
    make_spec: Callable[..., InstrumentSpec],
) -> None:
    settings = Settings(
        shard_count=8,
        max_concurrent_workers=16,
        batch_size=10,
        flush_interval_s=0.05,
        offline_failure_threshold=1,
    )
    runtime = SurveillanceRuntime(settings)

    specs = [
        make_spec(
            f"healthy-{i}",
            poll_interval_s=0.05,
            metadata={"base_value": 100.0, "jitter": 0.0, "max_threshold": 50.0},
        )
        for i in range(12)
    ]
    specs.append(
        make_spec(
            "broken-01",
            poll_interval_s=0.05,
            metadata={"simulate_failure": True},
        )
    )
    runtime.register_instruments(specs)

    metrics = await runtime.run(duration_s=0.35)

    assert metrics.polls_succeeded >= 12
    assert metrics.polls_failed >= 1
    assert metrics.observations_ingested == metrics.polls_succeeded
    assert metrics.alerts_emitted >= 12
    assert runtime.pipeline.pending_count == 0

    broken_health = runtime.registry.get_health("broken-01")
    assert broken_health is not None
    assert broken_health.status == InstrumentStatus.OFFLINE

    assert runtime.default_ring_sink is not None
    assert len(runtime.default_ring_sink.recent_observations()) > 0
