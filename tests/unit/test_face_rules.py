"""Unit tests for FaceScheduleRule and composable alert sinks."""

from __future__ import annotations

from datetime import UTC, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from alice_eye.core.models import Alert, InstrumentKind, InstrumentSpec, Observation, Severity
from alice_eye.core.registry import ShardedRegistry
from alice_eye.detection import (
    CallbackAlertSink,
    CompositeAlertSink,
    DetectionEngine,
    FaceScheduleRule,
)
from alice_eye.observability.metrics import FleetMetrics


def _obs(
    *,
    camera_id: str = "cam-lobby",
    metric: str = "face_recognition",
    value: str = "azzam",
    local_dt: datetime | None = None,
    similarity: float | None = 0.85,
) -> Observation:
    dt = local_dt or datetime(2026, 12, 10, 10, 0, tzinfo=ZoneInfo("Asia/Jakarta"))
    payload: dict[str, object] = {"full_name": value.title()}
    if similarity is not None:
        payload["similarity"] = similarity
    return Observation(
        instrument_id=camera_id,
        metric=metric,
        value=value,
        observed_at=dt.astimezone(UTC),
        payload=payload,
    )


def test_face_schedule_rule_matches_same_day_window() -> None:
    rule = FaceScheduleRule(
        name="work_hours",
        camera_ids=["cam-lobby"],
        target_values=["azzam"],
        start_time=time(8, 0),
        end_time=time(17, 0),
        days_of_week=[3],  # 2026-12-10 is Thursday (weekday 3)
        tz="Asia/Jakarta",
        min_similarity=0.60,
        severity=Severity.INFO,
        message_template="{full_name} di {camera_id} ({time})",
    )
    alert = rule.evaluate(_obs(), None)
    assert alert is not None
    assert alert.rule_name == "work_hours"
    assert alert.severity == Severity.INFO
    assert alert.message == "Azzam di cam-lobby (10:00:00)"

    # Wrong camera
    assert rule.evaluate(_obs(camera_id="cam-gate"), None) is None
    # Wrong person
    assert rule.evaluate(_obs(value="unknown"), None) is None
    # Below similarity
    assert rule.evaluate(_obs(similarity=0.45), None) is None
    # Outside time window
    late = datetime(2026, 12, 10, 19, 0, tzinfo=ZoneInfo("Asia/Jakarta"))
    assert rule.evaluate(_obs(local_dt=late), None) is None
    # Wrong weekday (Friday = 4)
    friday = datetime(2026, 12, 11, 10, 0, tzinfo=ZoneInfo("Asia/Jakarta"))
    assert rule.evaluate(_obs(local_dt=friday), None) is None


def test_face_schedule_rule_overnight_window_and_wildcard() -> None:
    rule = FaceScheduleRule(
        name="night_watch",
        camera_ids=None,
        target_values=["*"],
        start_time=time(22, 0),
        end_time=time(6, 0),
        tz="Asia/Jakarta",
    )
    at_23 = datetime(2026, 12, 10, 23, 30, tzinfo=ZoneInfo("Asia/Jakarta"))
    at_05 = datetime(2026, 12, 11, 5, 15, tzinfo=ZoneInfo("Asia/Jakarta"))
    at_12 = datetime(2026, 12, 10, 12, 0, tzinfo=ZoneInfo("Asia/Jakarta"))

    assert rule.evaluate(_obs(value="unknown", local_dt=at_23), None) is not None
    assert rule.evaluate(_obs(value="spoof", local_dt=at_05), None) is not None
    assert rule.evaluate(_obs(value="unknown", local_dt=at_12), None) is None
    assert rule.evaluate(_obs(metric="temperature", local_dt=at_23), None) is None


def test_face_schedule_rule_cooldown() -> None:
    rule = FaceScheduleRule(
        name="cooldown_rule",
        camera_ids=["cam-lobby", "cam-gate"],
        target_values=["unknown"],
        cooldown_seconds=60.0,
    )
    assert rule.evaluate(_obs(value="unknown", similarity=None), None) is not None
    # Second trigger within cooldown is suppressed for same camera + value
    assert rule.evaluate(_obs(value="unknown", similarity=None), None) is None
    # Different camera still triggers
    other_cam = _obs(camera_id="cam-gate", value="unknown", similarity=None)
    assert rule.evaluate(other_cam, None) is not None


@pytest.mark.asyncio
async def test_detection_engine_with_composite_and_callback_sink() -> None:
    seen_sync: list[str] = []
    seen_async: list[str] = []

    async def async_handler(alert: Alert) -> None:
        seen_async.append(alert.rule_name)

    sink = CompositeAlertSink(
        [
            CallbackAlertSink(lambda alert: seen_sync.append(alert.instrument_id)),
            CallbackAlertSink(async_handler),
        ]
    )
    registry = ShardedRegistry(shard_count=2)
    registry.register(
        InstrumentSpec(
            id="cam-lobby",
            name="Lobby",
            kind=InstrumentKind.CAMERA,
            endpoint="rtsp://example/lobby",
        )
    )
    rule = FaceScheduleRule(
        name="any_unknown",
        camera_ids=["cam-lobby"],
        target_values=["unknown"],
    )
    engine = DetectionEngine(
        registry=registry,
        alert_sink=sink,
        metrics=FleetMetrics(),
        rules=[rule],
    )
    alerts = await engine.process_batch([_obs(value="unknown", similarity=None)])
    assert len(alerts) == 1
    assert seen_sync == ["cam-lobby"]
    assert seen_async == ["any_unknown"]


def test_default_custom_rules_file_loads() -> None:
    import importlib.util

    rules_path = Path("configs/custom_rules.py")
    spec = importlib.util.spec_from_file_location("test_custom_rules", rules_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    rules = module.build_rules()
    sink = module.build_alert_sink()
    assert len(rules) >= 2
    assert sink is not None
