"""In-process fleet telemetry counters."""

from dataclasses import asdict, dataclass


@dataclass(slots=True)
class FleetMetrics:
    """Tracks throughput, drops, errors, and alert counts for a runtime instance."""

    polls_succeeded: int = 0
    polls_failed: int = 0
    observations_ingested: int = 0
    observations_dropped: int = 0
    batches_flushed: int = 0
    alerts_emitted: int = 0
    sink_errors: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)
