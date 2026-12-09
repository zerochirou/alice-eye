"""Bounded in-memory sink implementation for local runs and tests."""

from collections import deque
from collections.abc import Sequence

from alice_eye.core.models import Alert, Observation


class InMemoryRingSink:
    """Stores recent observations and alerts inside bounded ring buffers."""

    def __init__(self, capacity: int = 50_000) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._observations: deque[Observation] = deque(maxlen=capacity)
        self._alerts: deque[Alert] = deque(maxlen=capacity)

    async def write_observations(self, batch: Sequence[Observation]) -> None:
        self._observations.extend(batch)

    async def write_alerts(self, alerts: Sequence[Alert]) -> None:
        self._alerts.extend(alerts)

    async def close(self) -> None:
        return None

    def recent_observations(self, limit: int | None = None) -> list[Observation]:
        items = list(self._observations)
        return items[-limit:] if limit is not None else items

    def recent_alerts(self, limit: int | None = None) -> list[Alert]:
        items = list(self._alerts)
        return items[-limit:] if limit is not None else items
