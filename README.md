# alice-eye

Modular Python framework for high-concurrency surveillance instrument ingestion, health tracking, and rule-based alerting.

## Directory Structure

```text
alice-eye/
├── configs/                # Fleet TOML definitions
├── deploy/                 # Dockerfile and Compose setup
├── docs/                   # Architecture and extension notes
├── scripts/                # Local lint, typecheck, and test runner
├── src/alice_eye/
│   ├── adapters/           # Protocol connectors and simulated adapter
│   ├── api/                # ASGI health and metrics endpoints
│   ├── config/             # Environment settings and TOML loader
│   ├── core/               # Domain models, exceptions, sharded registry
│   ├── detection/          # Rule evaluators and detection engine
│   ├── ingestion/          # Sharded heap supervisor and bounded queue pipeline
│   ├── observability/      # Structured logging and runtime counters
│   ├── storage/            # Observation/alert sink protocols and ring sink
│   ├── cli.py              # CLI commands (status, run, simulate)
│   └── runtime.py          # Runtime composition root
└── tests/                  # Unit and integration tests
```

## Quick Start

Sync the environment with `uv`:

```bash
uv sync
```

## CLI Commands

### 1. Core Fleet CLI (`alice-eye`)

Inspect fleet status from a TOML configuration:

```bash
uv run alice-eye status --config configs/instruments.example.toml
```

Run surveillance workers from a TOML config:

```bash
uv run alice-eye run --config configs/instruments.example.toml --duration 3.0
```

Run a local simulation across multiple shards:

```bash
uv run alice-eye simulate --count 200 --shards 16 --workers 128 --interval 0.5 --duration 2.0
```

### 2. Model Setup & Smoke Test

Download InsightFace (`buffalo_s`, `buffalo_l`, or `all`) and MiniFASNet anti-spoofing models:

```bash
uv run python scripts/download_models.py --pack all --models-dir models
```

Optional flags: `--skip-antispoof`, `--force`.

Smoke-test downloaded ONNX models (uses synthetic image if `--image` is omitted):

```bash
uv run python scripts/test_models.py --pack buffalo_s --models-dir models --image path/to/face.jpg
```

### 3. Face Enrollment & Single-Image Inference

Batch enroll persons from `persons/<person_id>/` folders:

```bash
uv run python scripts/enroll_persons.py persons/ --pack buffalo_l
```

Optional flags: `--models-dir`, `--min-face-size 80`, `--min-laplacian-var 50.0`, `--postgres-dsn`, `--qdrant-url`, `--dry-run`.

Run the 6-stage inference pipeline (`SCRFD -> Quality -> MiniFASNet -> ArcFace -> Qdrant`) on one image:

```bash
uv run python scripts/infer_image.py path/to/image.jpg --pack buffalo_l --providers auto
```

Optional flags: `--models-dir`, `--qdrant-url`, `--providers {auto,cpu,coreml,cuda,tensorrt}`.

### 4. API Server & Web Interface

Start the FastAPI inference server and Web UI (`http://127.0.0.1:8000`):

```bash
uv run python scripts/run_api.py --host 0.0.0.0 --port 8000 --pack buffalo_l
```

### 5. Camera & Webcam Runners

Run multi-stream RTSP/camera inference with attendance cooldown in Python:

```bash
uv run python scripts/run_cameras.py --config configs/cameras.example.toml --pack buffalo_l --max-concurrent-inferences 4 --providers auto
```

Optional flags: `--duration`, `--no-db`.

Run multi-stream cameras with custom Python rules (see [docs/custom-rules.md](docs/custom-rules.md)):

```bash
uv run python scripts/run_custom_rules.py --config configs/cameras.example.toml --rules-file configs/custom_rules.py --pack buffalo_l
```

Optional flags: `--duration`, `--no-db`, `--max-concurrent-inferences`, `--providers`.

Test real-time face inference on macOS desktop webcam:

```bash
uv run python scripts/test_webcam_mac.py --camera-index 0 --camera-id mac-webcam --pack buffalo_s --providers auto
```

Optional flags: `--duration`, `--no-db`, `--headless`.

### 6. Rust RTSP Sampler (`services/rtsp-sampler`)

Build the release binary:

```bash
cargo build --release --manifest-path services/rtsp-sampler/Cargo.toml
```

Run the parallel RTSP frame sampler with motion gating against the FastAPI server:

```bash
./services/rtsp-sampler/target/release/alice-rtsp-sampler \
  --config configs/cameras.example.toml \
  --api-url http://127.0.0.1:8000 \
  --motion-threshold 0.02 \
  --heartbeat-s 15.0 \
  --max-in-flight 8
```

Optional flags: `--sample-fps`, `--dry-run`, `--no-record`.

## Checks

```bash
./scripts/check.sh
```
