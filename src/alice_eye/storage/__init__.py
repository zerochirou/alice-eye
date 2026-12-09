"""Storage abstractions and built-in sinks."""

from alice_eye.storage.base import AlertSink, ObservationSink
from alice_eye.storage.memory import InMemoryRingSink

__all__ = ["AlertSink", "InMemoryRingSink", "ObservationSink"]
