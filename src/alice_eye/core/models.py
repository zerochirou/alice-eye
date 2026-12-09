"""Core domain schemas for instruments, observations, health, and alerts."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class InstrumentKind(StrEnum):
    """Supported logical categories of surveillance instruments."""

    CAMERA = "camera"
    SENSOR = "sensor"
    NETWORK_PROBE = "network_probe"
    MARKET_FEED = "market_feed"
    CUSTOM = "custom"


class InstrumentStatus(StrEnum):
    """Operational lifecycle status of a single instrument."""

    PENDING = "pending"
    ACTIVE = "active"
    DEGRADED = "degraded"
    OFFLINE = "offline"
    STOPPED = "stopped"


class Severity(StrEnum):
    """Alert severity levels."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class BackpressurePolicy(StrEnum):
    """Behavior when the bounded ingestion queue reaches capacity."""

    DROP_OLDEST = "drop_oldest"
    DROP_NEWEST = "drop_newest"
    BLOCK = "block"


class InstrumentSpec(BaseModel):
    """Immutable specification describing a monitored instrument."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    kind: InstrumentKind = InstrumentKind.CUSTOM
    endpoint: str = Field(min_length=1)
    poll_interval_s: float = Field(default=1.0, gt=0.0)
    enabled: bool = True
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)


class Observation(BaseModel):
    """Single measurement or event captured from an instrument."""

    model_config = ConfigDict(frozen=True)

    instrument_id: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    value: float | int | str | bool
    unit: str = ""
    observed_at: datetime = Field(default_factory=utc_now)
    sequence: int = Field(default=0, ge=0)
    payload: dict[str, Any] = Field(default_factory=dict)


class Alert(BaseModel):
    """Notification produced when an observation or heartbeat breaches a rule."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    instrument_id: str = Field(min_length=1)
    rule_name: str = Field(min_length=1)
    severity: Severity
    message: str = Field(min_length=1)
    triggered_at: datetime = Field(default_factory=utc_now)
    context: dict[str, Any] = Field(default_factory=dict)


class InstrumentHealth(BaseModel):
    """Mutable health state tracked per instrument."""

    instrument_id: str = Field(min_length=1)
    status: InstrumentStatus = InstrumentStatus.PENDING
    last_seen_at: datetime | None = None
    consecutive_failures: int = Field(default=0, ge=0)
    last_error: str | None = None
