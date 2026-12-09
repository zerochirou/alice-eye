"""Surveillance detection rules and evaluation engine."""

from alice_eye.detection.engine import DetectionEngine
from alice_eye.detection.face_rules import (
    CallbackAlertSink,
    CompositeAlertSink,
    FaceScheduleRule,
    LoggingAlertSink,
    WebhookAlertSink,
)
from alice_eye.detection.rules import (
    DetectionRule,
    FixedThresholdRule,
    MetadataThresholdRule,
)

__all__ = [
    "CallbackAlertSink",
    "CompositeAlertSink",
    "DetectionEngine",
    "DetectionRule",
    "FaceScheduleRule",
    "FixedThresholdRule",
    "LoggingAlertSink",
    "MetadataThresholdRule",
    "WebhookAlertSink",
]
