"""Batch detection evaluator dispatching alerts to configured sinks."""

from collections.abc import Sequence

from alice_eye.core.models import Alert, Observation
from alice_eye.core.registry import ShardedRegistry
from alice_eye.detection.rules import DetectionRule
from alice_eye.observability.metrics import FleetMetrics
from alice_eye.storage.base import AlertSink


class DetectionEngine:
    """Runs registered detection rules over observation batches."""

    def __init__(
        self,
        *,
        registry: ShardedRegistry,
        alert_sink: AlertSink,
        metrics: FleetMetrics,
        rules: Sequence[DetectionRule] = (),
    ) -> None:
        self._registry = registry
        self._alert_sink = alert_sink
        self._metrics = metrics
        self._rules: list[DetectionRule] = list(rules)

    def add_rule(self, rule: DetectionRule) -> None:
        self._rules.append(rule)

    async def process_batch(self, batch: Sequence[Observation]) -> list[Alert]:
        if not self._rules or not batch:
            return []

        alerts: list[Alert] = []
        for observation in batch:
            spec = self._registry.get(observation.instrument_id)
            for rule in self._rules:
                alert = rule.evaluate(observation, spec)
                if alert is not None:
                    alerts.append(alert)

        if alerts:
            await self._alert_sink.write_alerts(alerts)
            self._metrics.alerts_emitted += len(alerts)
        return alerts
