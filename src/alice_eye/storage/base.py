"""Storage sink interfaces for observations and alerts."""

from collections.abc import Sequence
from typing import Protocol

from alice_eye.core.models import Alert, Observation


class ObservationSink(Protocol):
    """Async destination for batched instrument observations."""

    async def write_observations(self, batch: Sequence[Observation]) -> None: ...

    async def close(self) -> None: ...


class AlertSink(Protocol):
    """Async destination for emitted surveillance alerts."""

    async def write_alerts(self, alerts: Sequence[Alert]) -> None: ...

    async def close(self) -> None: ...
