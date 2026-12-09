"""Shared pytest fixtures for alice-eye tests."""

from collections.abc import Callable
from typing import Any

import pytest

from alice_eye.core.models import InstrumentKind, InstrumentSpec


@pytest.fixture
def make_spec() -> Callable[..., InstrumentSpec]:
    def _factory(
        instrument_id: str = "inst-01",
        *,
        kind: InstrumentKind = InstrumentKind.SENSOR,
        poll_interval_s: float = 0.05,
        enabled: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> InstrumentSpec:
        return InstrumentSpec(
            id=instrument_id,
            name=f"Instrument {instrument_id}",
            kind=kind,
            endpoint=f"sim://{instrument_id}",
            poll_interval_s=poll_interval_s,
            enabled=enabled,
            metadata=metadata or {},
        )

    return _factory
