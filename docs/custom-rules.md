# Panduan Custom Rules (`configs/custom_rules.py` & `scripts/run_custom_rules.py`)

`alice-eye` mendukung pembuatan **rules custom** menggunakan file Python terpisah tanpa harus mengubah kode inti pipeline.

## Komponen Utama

1. **[`src/alice_eye/detection/face_rules.py`](../src/alice_eye/detection/face_rules.py)**
   - `FaceScheduleRule`: rule berbasis wajah, kamera, jam lokal, hari, batas similarity, dan cooldown alert.
   - `LoggingAlertSink`: mencatat alert ke log terstruktur (`structlog`).
   - `CallbackAlertSink`: memanggil fungsi Python Anda (sync atau `async`) saat alert muncul.
   - `WebhookAlertSink`: mengirim payload JSON via HTTP POST ke endpoint eksternal (Slack, Discord, n8n, backend sendiri, dll.).
   - `CompositeAlertSink`: menggabungkan beberapa `AlertSink` sekaligus.
2. **[`configs/custom_rules.py`](../configs/custom_rules.py)**
   - File Python khusus tempat Anda mendefinisikan `build_rules()` dan `build_alert_sink()`.
3. **[`scripts/run_custom_rules.py`](../scripts/run_custom_rules.py)**
   - CLI runner untuk menjalankan kamera dari `--config` dengan rules dari `--rules-file`.

---

## Cara Menjalankan

Jalankan dengan file rules default (`configs/custom_rules.py`):

```bash
uv run python scripts/run_custom_rules.py \
  --config configs/cameras.example.toml \
  --rules-file configs/custom_rules.py \
  --pack buffalo_l
```

Opsi tambahan:
- `--no-db`: jalankan tanpa menulis ke PostgreSQL `attendance_logs`.
- `--duration 30`: berhenti otomatis setelah 30 detik.
- `--providers auto|cpu|coreml|cuda`: pilih backend ONNX Runtime.
- `--max-concurrent-inferences 4`: batas inferensi paralel antar kamera.

---

## Cara Membuat Rule di `configs/custom_rules.py`

### 1. Kondisi: *"Jika wajah X terdeteksi di kamera Y pada jam Z"*

Gunakan `FaceScheduleRule` di dalam `build_rules()`:

```python
from datetime import time
from alice_eye.core.models import Severity
from alice_eye.detection import FaceScheduleRule

FaceScheduleRule(
    name="server_room_after_hours",
    camera_ids=["cam-server-room"],          # None = berlaku untuk semua kamera
    target_values=["unknown", "spoof"],      # external_id (mis. "azzam"), "unknown", "spoof", atau "*"
    start_time=time(22, 0),                  # mendukung lintas tengah malam (22:00 -> 06:00)
    end_time=time(6, 0),
    days_of_week=[0, 1, 2, 3, 4, 5, 6],      # opsional: 0=Senin .. 6=Minggu
    tz="Asia/Jakarta",
    min_similarity=0.55,                     # opsional: filter minimal skor kecocokan
    cooldown_seconds=30.0,                   # jeda antar alert untuk (kamera, wajah) yang sama
    severity=Severity.CRITICAL,
    message_template="[{time}] {value} terdeteksi di {camera_id}",
)
```

Placeholder yang tersedia di `message_template`:
- `{rule_name}`
- `{camera_id}`
- `{value}` (`external_id` atau `"unknown"` / `"spoof"` / `"low_quality"`)
- `{full_name}`
- `{time}` (format `HH:MM:SS` sesuai `tz`)

### 2. Aksi ("Maka ..."): Callback, Webhook, atau Log

Atur di fungsi `build_alert_sink()`:

```python
from alice_eye.core.models import Alert
from alice_eye.detection import (
    CallbackAlertSink,
    CompositeAlertSink,
    LoggingAlertSink,
    WebhookAlertSink,
)

def on_alert(alert: Alert) -> None:
    print(f"ALERT {alert.rule_name} di {alert.instrument_id}: {alert.message}")

def build_alert_sink():
    return CompositeAlertSink([
        LoggingAlertSink(),
        CallbackAlertSink(on_alert),
        WebhookAlertSink("http://localhost:9000/alerts"),
    ])
```

### 3. Logika Bebas (Fully Custom `DetectionRule`)

Jika butuh logika di luar `FaceScheduleRule`, buat class yang mengimplementasikan metode `evaluate(self, observation, spec) -> Alert | None` langsung di `configs/custom_rules.py` dan masukkan instance-nya ke `build_rules()`.
