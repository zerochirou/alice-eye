"""Thread-safe attendance cooldown/deduplication tracker for multi-stream cameras."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from uuid import UUID


class AttendanceCooldown:
    """Prevents duplicate attendance logs for the same person within a cooldown window."""

    def __init__(
        self,
        cooldown_seconds: float = 60.0,
        *,
        per_camera: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if cooldown_seconds < 0.0:
            raise ValueError("cooldown_seconds must be non-negative.")
        self._cooldown_s = cooldown_seconds
        self._per_camera = per_camera
        self._clock = clock
        self._lock = threading.Lock()
        self._last_seen: dict[tuple[UUID, str], float] = {}

    @property
    def cooldown_seconds(self) -> float:
        return self._cooldown_s

    def _key(self, user_id: UUID, camera_id: str) -> tuple[UUID, str]:
        return (user_id, camera_id if self._per_camera else "*")

    def try_acquire(self, user_id: UUID, camera_id: str) -> bool:
        """Atomically check cooldown and mark as recorded if eligible."""
        if self._cooldown_s <= 0.0:
            return True

        key = self._key(user_id, camera_id)
        now = self._clock()
        with self._lock:
            prev = self._last_seen.get(key)
            if prev is not None and (now - prev) < self._cooldown_s:
                return False
            self._last_seen[key] = now
            return True

    def release(self, user_id: UUID, camera_id: str) -> None:
        """Undo a prior acquisition (e.g. if database persistence failed)."""
        if self._cooldown_s <= 0.0:
            return
        key = self._key(user_id, camera_id)
        with self._lock:
            self._last_seen.pop(key, None)

    def clear(self) -> None:
        """Reset all tracked cooldown entries."""
        with self._lock:
            self._last_seen.clear()
