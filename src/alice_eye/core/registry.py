"""Deterministic sharded registry for large instrument fleets."""

import zlib
from collections.abc import Iterable

from alice_eye.core.exceptions import InstrumentRegistrationError
from alice_eye.core.models import (
    InstrumentHealth,
    InstrumentSpec,
    InstrumentStatus,
    utc_now,
)


class ShardedRegistry:
    """Partitions instruments across fixed shards for bounded concurrent polling."""

    def __init__(self, shard_count: int = 16) -> None:
        if shard_count < 1:
            raise ValueError("shard_count must be at least 1")
        self._shard_count = shard_count
        self._shards: list[dict[str, InstrumentSpec]] = [{} for _ in range(shard_count)]
        self._index: dict[str, int] = {}
        self._health: dict[str, InstrumentHealth] = {}

    @property
    def shard_count(self) -> int:
        return self._shard_count

    def shard_for(self, instrument_id: str) -> int:
        """Compute deterministic shard index using CRC32 so partitioning survives restarts."""
        digest = zlib.crc32(instrument_id.encode("utf-8"))
        return digest % self._shard_count

    def register(self, spec: InstrumentSpec, *, replace: bool = False) -> int:
        """Register an instrument into its deterministic shard and return the shard ID."""
        if spec.id in self._index and not replace:
            raise InstrumentRegistrationError(f"Instrument {spec.id!r} is already registered")

        shard_id = self.shard_for(spec.id)
        self._shards[shard_id][spec.id] = spec
        self._index[spec.id] = shard_id
        self._health.setdefault(spec.id, InstrumentHealth(instrument_id=spec.id))
        return shard_id

    def register_many(self, specs: Iterable[InstrumentSpec], *, replace: bool = False) -> None:
        """Register multiple instruments in sequence."""
        for spec in specs:
            self.register(spec, replace=replace)

    def unregister(self, instrument_id: str) -> bool:
        """Remove an instrument from its shard and health table."""
        shard_id = self._index.pop(instrument_id, None)
        if shard_id is None:
            return False
        self._shards[shard_id].pop(instrument_id, None)
        self._health.pop(instrument_id, None)
        return True

    def get(self, instrument_id: str) -> InstrumentSpec | None:
        shard_id = self._index.get(instrument_id)
        if shard_id is None:
            return None
        return self._shards[shard_id].get(instrument_id)

    def get_health(self, instrument_id: str) -> InstrumentHealth | None:
        return self._health.get(instrument_id)

    def record_success(self, instrument_id: str) -> None:
        health = self._health.get(instrument_id)
        if health is None:
            return
        health.status = InstrumentStatus.ACTIVE
        health.last_seen_at = utc_now()
        health.consecutive_failures = 0
        health.last_error = None

    def record_failure(
        self,
        instrument_id: str,
        error: str,
        *,
        offline_after: int = 3,
    ) -> InstrumentStatus:
        health = self._health.get(instrument_id)
        if health is None:
            raise InstrumentRegistrationError(f"Unknown instrument {instrument_id!r}")
        health.consecutive_failures += 1
        health.last_error = error
        if health.consecutive_failures >= offline_after:
            health.status = InstrumentStatus.OFFLINE
        else:
            health.status = InstrumentStatus.DEGRADED
        return health.status

    def shard_items(self, shard_id: int) -> list[InstrumentSpec]:
        """Return enabled instruments assigned to a given shard."""
        if not 0 <= shard_id < self._shard_count:
            raise IndexError(f"shard_id {shard_id} out of range 0..{self._shard_count - 1}")
        return [spec for spec in self._shards[shard_id].values() if spec.enabled]

    def list_all(self) -> list[InstrumentSpec]:
        """Return all registered instruments ordered by shard."""
        items: list[InstrumentSpec] = []
        for shard in self._shards:
            items.extend(shard.values())
        return items

    def shard_distribution(self) -> dict[int, int]:
        """Return instrument counts per shard for load-balance diagnostics."""
        return {shard_id: len(shard) for shard_id, shard in enumerate(self._shards)}

    def status_summary(self) -> dict[InstrumentStatus, int]:
        """Aggregate instrument counts by current health status."""
        summary: dict[InstrumentStatus, int] = {status: 0 for status in InstrumentStatus}
        for health in self._health.values():
            summary[health.status] += 1
        return summary

    def __len__(self) -> int:
        return len(self._index)
