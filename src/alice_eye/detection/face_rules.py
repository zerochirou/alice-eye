"""Schedule-aware face recognition rules and composable alert sinks."""

from __future__ import annotations

import asyncio
import inspect
import json
import time as time_mod
import urllib.request
from collections.abc import Awaitable, Callable, Iterable, Sequence
from datetime import time
from uuid import uuid4
from zoneinfo import ZoneInfo

import structlog

from alice_eye.core.models import Alert, InstrumentSpec, Observation, Severity
from alice_eye.storage.base import AlertSink

logger = structlog.get_logger(__name__)

AlertCallback = Callable[[Alert], Awaitable[None] | None]


class FaceScheduleRule:
    """Matches face_recognition observations by person/decision, camera, and local schedule."""

    def __init__(
        self,
        *,
        name: str,
        target_values: Iterable[str],
        camera_ids: Iterable[str] | None = None,
        start_time: time | None = None,
        end_time: time | None = None,
        days_of_week: Iterable[int] | None = None,
        tz: str = "Asia/Jakarta",
        min_similarity: float | None = None,
        cooldown_seconds: float = 0.0,
        severity: Severity = Severity.WARNING,
        message_template: str | None = None,
    ) -> None:
        self.name = name
        self._target_values = frozenset(target_values)
        self._camera_ids = frozenset(camera_ids) if camera_ids is not None else None
        self._start_time = start_time
        self._end_time = end_time
        self._days_of_week = frozenset(days_of_week) if days_of_week is not None else None
        self._tz = ZoneInfo(tz)
        self._min_similarity = min_similarity
        self._cooldown_seconds = max(0.0, cooldown_seconds)
        self._severity = severity
        self._message_template = message_template
        self._last_triggered: dict[tuple[str, str], float] = {}

    def _in_schedule(self, local_time: time, weekday: int) -> bool:
        if self._days_of_week is not None and weekday not in self._days_of_week:
            return False
        if self._start_time is None or self._end_time is None:
            return True
        if self._start_time <= self._end_time:
            return self._start_time <= local_time <= self._end_time
        # Overnight window (e.g. 22:00 -> 06:00).
        return local_time >= self._start_time or local_time <= self._end_time

    def _is_in_cooldown(self, camera_id: str, value: str) -> bool:
        if self._cooldown_seconds <= 0.0:
            return False
        now = time_mod.monotonic()
        key = (camera_id, value)
        last = self._last_triggered.get(key)
        if last is not None and (now - last) < self._cooldown_seconds:
            return True
        self._last_triggered[key] = now
        return False

    def evaluate(self, observation: Observation, spec: InstrumentSpec | None) -> Alert | None:
        if observation.metric != "face_recognition":
            return None
        if self._camera_ids is not None and observation.instrument_id not in self._camera_ids:
            return None

        obs_value = str(observation.value)
        if "*" not in self._target_values and obs_value not in self._target_values:
            return None

        if self._min_similarity is not None:
            raw_sim = observation.payload.get("similarity")
            if not isinstance(raw_sim, int | float) or isinstance(raw_sim, bool):
                return None
            if float(raw_sim) < self._min_similarity:
                return None

        local_dt = observation.observed_at.astimezone(self._tz)
        if not self._in_schedule(local_dt.time(), local_dt.weekday()):
            return None

        if self._is_in_cooldown(observation.instrument_id, obs_value):
            return None

        if self._message_template is not None:
            message = self._message_template.format(
                rule_name=self.name,
                camera_id=observation.instrument_id,
                value=obs_value,
                time=local_dt.strftime("%H:%M:%S"),
                full_name=observation.payload.get("full_name", obs_value),
            )
        else:
            message = (
                f"Face event '{obs_value}' on {observation.instrument_id} "
                f"at {local_dt:%H:%M:%S}"
            )

        return Alert(
            id=uuid4().hex,
            instrument_id=observation.instrument_id,
            rule_name=self.name,
            severity=self._severity,
            message=message,
            context={
                "value": obs_value,
                "local_time": local_dt.isoformat(),
                **observation.payload,
            },
        )


class LoggingAlertSink:
    """Logs emitted alerts via structlog."""

    async def write_alerts(self, alerts: Sequence[Alert]) -> None:
        for alert in alerts:
            logger.warning(
                "custom_rule_alert",
                rule_name=alert.rule_name,
                camera_id=alert.instrument_id,
                severity=alert.severity.value,
                message=alert.message,
                context=alert.context,
            )


class CallbackAlertSink:
    """Invokes a user-provided sync or async callback for each alert."""

    def __init__(self, callback: AlertCallback) -> None:
        self._callback = callback

    async def write_alerts(self, alerts: Sequence[Alert]) -> None:
        for alert in alerts:
            result = self._callback(alert)
            if inspect.isawaitable(result):
                await result


class WebhookAlertSink:
    """Sends alert payloads via HTTP POST JSON using the standard library."""

    def __init__(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        self._url = url
        self._headers = {"Content-Type": "application/json", **(headers or {})}
        self._timeout_s = timeout_s

    def _post_sync(self, payload: bytes) -> None:
        req = urllib.request.Request(
            self._url,
            data=payload,
            headers=self._headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
            resp.read()

    async def write_alerts(self, alerts: Sequence[Alert]) -> None:
        for alert in alerts:
            body = json.dumps(
                {
                    "id": alert.id,
                    "rule_name": alert.rule_name,
                    "camera_id": alert.instrument_id,
                    "severity": alert.severity.value,
                    "message": alert.message,
                    "triggered_at": alert.triggered_at.isoformat(),
                    "context": alert.context,
                }
            ).encode("utf-8")
            try:
                await asyncio.to_thread(self._post_sync, body)
            except Exception as exc:
                logger.error("webhook_alert_failed", url=self._url, error=str(exc))


class CompositeAlertSink:
    """Fans out alerts to multiple AlertSink targets."""

    def __init__(self, sinks: Sequence[AlertSink]) -> None:
        self._sinks = list(sinks)

    async def write_alerts(self, alerts: Sequence[Alert]) -> None:
        if not alerts:
            return
        for sink in self._sinks:
            await sink.write_alerts(alerts)
