"""Protocol and registry for instrument adapters."""

from typing import Protocol

from alice_eye.core.exceptions import AdapterError
from alice_eye.core.models import InstrumentKind, InstrumentSpec, Observation


class InstrumentAdapter(Protocol):
    """Connector contract for polling or reading from a surveillance instrument."""

    async def connect(self) -> None: ...

    async def poll(self, spec: InstrumentSpec) -> list[Observation]: ...

    async def close(self) -> None: ...


class AdapterRegistry:
    """Maps logical instrument kinds to shared adapter instances."""

    def __init__(self, default_adapter: InstrumentAdapter | None = None) -> None:
        self._adapters: dict[InstrumentKind, InstrumentAdapter] = {}
        self._default_adapter = default_adapter

    def register(self, kind: InstrumentKind, adapter: InstrumentAdapter) -> None:
        self._adapters[kind] = adapter

    def set_default(self, adapter: InstrumentAdapter) -> None:
        self._default_adapter = adapter

    def resolve(self, kind: InstrumentKind) -> InstrumentAdapter:
        adapter = self._adapters.get(kind, self._default_adapter)
        if adapter is None:
            raise AdapterError(f"No adapter registered for instrument kind {kind.value!r}")
        return adapter

    def _unique_adapters(self) -> list[InstrumentAdapter]:
        seen: dict[int, InstrumentAdapter] = {}
        for adapter in self._adapters.values():
            seen[id(adapter)] = adapter
        if self._default_adapter is not None:
            seen[id(self._default_adapter)] = self._default_adapter
        return list(seen.values())

    async def connect_all(self) -> None:
        for adapter in self._unique_adapters():
            await adapter.connect()

    async def close_all(self) -> None:
        for adapter in self._unique_adapters():
            await adapter.close()
