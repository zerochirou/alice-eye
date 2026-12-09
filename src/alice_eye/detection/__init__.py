"""Surveillance detection rules and evaluation engine."""

from alice_eye.detection.engine import DetectionEngine
from alice_eye.detection.rules import (
    DetectionRule,
    FixedThresholdRule,
    MetadataThresholdRule,
)

__all__ = [
    "DetectionEngine",
    "DetectionRule",
    "FixedThresholdRule",
    "MetadataThresholdRule",
]
