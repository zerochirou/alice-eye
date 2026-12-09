"""Custom face-recognition rules and alert actions for alice-eye.

Edit ``build_rules()`` and ``build_alert_sink()`` in this file, then run:
    uv run python scripts/run_custom_rules.py --config configs/cameras.example.toml
"""

from __future__ import annotations

from datetime import time

from alice_eye.core.models import Alert, Severity
from alice_eye.detection import (
    CallbackAlertSink,
    CompositeAlertSink,
    DetectionRule,
    FaceScheduleRule,
    LoggingAlertSink,
)
from alice_eye.storage.base import AlertSink


def on_alert(alert: Alert) -> None:
    """Custom action executed whenever any rule triggers."""
    print(f"[CUSTOM RULE] {alert.severity.value.upper()} | {alert.rule_name}: {alert.message}")


def build_rules() -> list[DetectionRule]:
    """Return the list of custom rules evaluated on every camera frame."""
    return [
        # Contoh 1: Jika orang tidak dikenal atau spoof terdeteksi di lobby pada jam malam (22:00-06:00)
        FaceScheduleRule(
            name="night_unknown_lobby",
            camera_ids=["cam-lobby"],
            target_values=["unknown", "spoof"],
            start_time=time(22, 0),
            end_time=time(6, 0),
            tz="Asia/Jakarta",
            cooldown_seconds=30.0,
            severity=Severity.CRITICAL,
            message_template="[{time}] Deteksi {value} di kamera {camera_id}",
        ),
        # Contoh 2: Jika 'azzam' terdeteksi di kamera mana saja pada jam kerja (08:00-17:00, Sen-Jum)
        FaceScheduleRule(
            name="azzam_work_hours",
            camera_ids=None,  # None = semua kamera
            target_values=["azzam"],
            start_time=time(8, 0),
            end_time=time(17, 0),
            days_of_week=[0, 1, 2, 3, 4],  # 0=Senin .. 6=Minggu
            tz="Asia/Jakarta",
            min_similarity=0.55,
            cooldown_seconds=60.0,
            severity=Severity.INFO,
            message_template="{full_name} terdeteksi di {camera_id} pukul {time}",
        ),
    ]


def build_alert_sink() -> AlertSink:
    """Return the sink(s) called when a rule emits an Alert."""
    return CompositeAlertSink(
        [
            LoggingAlertSink(),
            CallbackAlertSink(on_alert),
            # Uncomment untuk kirim ke webhook (Slack/Discord/n8n/backend Anda):
            # WebhookAlertSink("http://localhost:9000/alerts"),
        ]
    )
