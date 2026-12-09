"""Core domain types and sharded fleet registry."""

from alice_eye.core.exceptions import (
    AdapterError,
    AliceEyeError,
    ConfigError,
    InstrumentRegistrationError,
    PipelineBackpressureError,
)
from alice_eye.core.models import (
    Alert,
    BackpressurePolicy,
    InstrumentHealth,
    InstrumentKind,
    InstrumentSpec,
    InstrumentStatus,
    Observation,
    Severity,
)
from alice_eye.core.registry import ShardedRegistry

__all__ = [
    "AdapterError",
    "Alert",
    "AliceEyeError",
    "BackpressurePolicy",
    "ConfigError",
    "InstrumentHealth",
    "InstrumentKind",
    "InstrumentRegistrationError",
    "InstrumentSpec",
    "InstrumentStatus",
    "Observation",
    "PipelineBackpressureError",
    "Severity",
    "ShardedRegistry",
]
