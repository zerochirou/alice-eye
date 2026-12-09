"""Simulated instrument adapter for smoke testing and throughput checks."""

import random
from collections import defaultdict

from alice_eye.core.exceptions import AdapterError
from alice_eye.core.models import InstrumentSpec, Observation


class SimulatedAdapter:
    """Generates deterministic or jittered observations without external hardware."""

    def __init__(self, *, seed: int | None = 42) -> None:
        self._rng = random.Random(seed)
        self._sequences: defaultdict[str, int] = defaultdict(int)
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    async def connect(self) -> None:
        self._connected = True

    async def poll(self, spec: InstrumentSpec) -> list[Observation]:
        if spec.metadata.get("simulate_failure", False):
            raise AdapterError(f"Simulated poll failure for {spec.id}")

        self._sequences[spec.id] += 1
        metric = str(spec.metadata.get("metric", "signal_value"))
        unit = str(spec.metadata.get("unit", ""))
        base_value = float(spec.metadata.get("base_value", 50.0))
        jitter = float(spec.metadata.get("jitter", 5.0))
        delta = self._rng.uniform(-jitter, jitter) if jitter > 0 else 0.0

        observation = Observation(
            instrument_id=spec.id,
            metric=metric,
            value=round(base_value + delta, 4),
            unit=unit,
            sequence=self._sequences[spec.id],
            payload={"endpoint": spec.endpoint, "kind": spec.kind.value},
        )
        return [observation]

    async def close(self) -> None:
        self._connected = False
