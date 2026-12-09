"""Detection rule protocol and threshold evaluators."""

from typing import Protocol, TypeGuard
from uuid import uuid4

from alice_eye.core.models import Alert, InstrumentSpec, Observation, Severity


class DetectionRule(Protocol):
    """Evaluates a single observation and optionally returns an Alert."""

    name: str

    def evaluate(self, observation: Observation, spec: InstrumentSpec | None) -> Alert | None: ...


def _is_numeric(value: object) -> TypeGuard[int | float]:
    # bool subclasses int in Python; exclude booleans from numeric threshold checks.
    return isinstance(value, int | float) and not isinstance(value, bool)


def _evaluate_bounds(
    *,
    rule_name: str,
    observation: Observation,
    min_value: float | None,
    max_value: float | None,
    severity: Severity,
) -> Alert | None:
    if not _is_numeric(observation.value):
        return None

    numeric = float(observation.value)
    if min_value is not None and numeric < min_value:
        return Alert(
            id=uuid4().hex,
            instrument_id=observation.instrument_id,
            rule_name=rule_name,
            severity=severity,
            message=(
                f"{observation.metric}={numeric} below min threshold {min_value}"
            ),
            context={"metric": observation.metric, "value": numeric, "min": min_value},
        )

    if max_value is not None and numeric > max_value:
        return Alert(
            id=uuid4().hex,
            instrument_id=observation.instrument_id,
            rule_name=rule_name,
            severity=severity,
            message=(
                f"{observation.metric}={numeric} above max threshold {max_value}"
            ),
            context={"metric": observation.metric, "value": numeric, "max": max_value},
        )

    return None


class MetadataThresholdRule:
    """Evaluates min_threshold / max_threshold defined on an instrument's metadata."""

    name = "metadata_threshold"

    def __init__(self, severity: Severity = Severity.WARNING) -> None:
        self._severity = severity

    def evaluate(self, observation: Observation, spec: InstrumentSpec | None) -> Alert | None:
        if spec is None:
            return None
        raw_min = spec.metadata.get("min_threshold")
        raw_max = spec.metadata.get("max_threshold")
        min_val = float(raw_min) if _is_numeric(raw_min) else None
        max_val = float(raw_max) if _is_numeric(raw_max) else None
        if min_val is None and max_val is None:
            return None
        return _evaluate_bounds(
            rule_name=self.name,
            observation=observation,
            min_value=min_val,
            max_value=max_val,
            severity=self._severity,
        )


class FixedThresholdRule:
    """Applies a fixed numeric range check for a specific metric across all instruments."""

    def __init__(
        self,
        *,
        name: str,
        metric: str,
        min_value: float | None = None,
        max_value: float | None = None,
        severity: Severity = Severity.CRITICAL,
    ) -> None:
        self.name = name
        self._metric = metric
        self._min_value = min_value
        self._max_value = max_value
        self._severity = severity

    def evaluate(self, observation: Observation, spec: InstrumentSpec | None) -> Alert | None:
        if observation.metric != self._metric:
            return None
        return _evaluate_bounds(
            rule_name=self.name,
            observation=observation,
            min_value=self._min_value,
            max_value=self._max_value,
            severity=self._severity,
        )
