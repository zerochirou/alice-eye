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

Inspect fleet status from the example configuration:

```bash
uv run alice-eye status --config configs/instruments.example.toml
```

Run a local simulation across multiple shards:

```bash
uv run alice-eye simulate --count 200 --shards 16 --workers 128 --duration 2.0
```

Run with the example TOML fleet for 3 seconds:

```bash
uv run alice-eye run --config configs/instruments.example.toml --duration 3.0
```

## Checks

```bash
./scripts/check.sh
```
