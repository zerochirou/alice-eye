"""Tests for deterministic sharded registry and health tracking."""

from collections.abc import Callable

import pytest

from alice_eye.core.exceptions import InstrumentRegistrationError
from alice_eye.core.models import InstrumentSpec, InstrumentStatus
from alice_eye.core.registry import ShardedRegistry


def test_deterministic_sharding_and_filtering(make_spec: Callable[..., InstrumentSpec]) -> None:
    registry = ShardedRegistry(shard_count=8)
    specs = [make_spec(f"sensor-{i}", enabled=(i % 2 == 0)) for i in range(20)]
    registry.register_many(specs)

    assert len(registry) == 20
    assert registry.shard_for("sensor-1") == registry.shard_for("sensor-1")

    enabled_total = sum(len(registry.shard_items(s)) for s in range(registry.shard_count))
    assert enabled_total == 10


def test_duplicate_registration_raises_unless_replace(
    make_spec: Callable[..., InstrumentSpec],
) -> None:
    registry = ShardedRegistry(shard_count=4)
    registry.register(make_spec("sensor-a"))

    with pytest.raises(InstrumentRegistrationError):
        registry.register(make_spec("sensor-a"))

    registry.register(make_spec("sensor-a", poll_interval_s=2.5), replace=True)
    updated = registry.get("sensor-a")
    assert updated is not None
    assert updated.poll_interval_s == 2.5


def test_health_transitions_and_recovery(make_spec: Callable[..., InstrumentSpec]) -> None:
    registry = ShardedRegistry(shard_count=4)
    registry.register(make_spec("probe-1"))

    first = registry.record_failure("probe-1", "timeout", offline_after=2)
    second = registry.record_failure("probe-1", "timeout", offline_after=2)
    assert first == InstrumentStatus.DEGRADED
    assert second == InstrumentStatus.OFFLINE

    health = registry.get_health("probe-1")
    assert health is not None
    assert health.consecutive_failures == 2

    registry.record_success("probe-1")
    assert health.status == InstrumentStatus.ACTIVE
    assert health.consecutive_failures == 0
    assert health.last_error is None
