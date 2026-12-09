# Architecture

`alice-eye` separates fleet discovery, concurrent polling, bounded ingestion, rule evaluation, and storage sinks behind typed interfaces so protocol-specific adapters can be attached without rewriting core scheduling logic.

## Module Layout

- `core/`: Immutable schemas (`InstrumentSpec`, `Observation`, `Alert`), health state (`InstrumentHealth`), domain exceptions, and `ShardedRegistry`.
- `config/`: `Settings` (`pydantic-settings` with `ALICE_EYE_` env prefix) and TOML fleet loader (`load_instrument_specs`).
- `adapters/`: `InstrumentAdapter` protocol, `AdapterRegistry` mapping `InstrumentKind` to shared connectors, and `SimulatedAdapter` for local load checks.
- `ingestion/`:
  - `FleetSupervisor` runs one min-heap scheduler per active shard and enforces a global `asyncio.Semaphore` worker limit plus exponential backoff on failures.
  - `IngestionPipeline` buffers incoming observations in a bounded `asyncio.Queue`, enforces backpressure (`drop_oldest`, `drop_newest`, or `block`), and flushes micro-batches.
- `detection/`: `DetectionRule` protocol, built-in threshold evaluators (`MetadataThresholdRule`, `FixedThresholdRule`), and `DetectionEngine`.
- `storage/`: `ObservationSink` / `AlertSink` async protocols and `InMemoryRingSink` bounded ring buffer.
- `observability/`: `configure_logging` (`structlog`) and `FleetMetrics`.
- `api/`: Minimal zero-dependency ASGI app exposing `/healthz`, `/readyz`, and `/metrics`.

## Extension Points

1. **Attach a protocol adapter**: Implement `connect()`, `poll(spec)`, and `close()` following `InstrumentAdapter`, then register it on `AdapterRegistry` by `InstrumentKind`.
2. **Attach external storage or broker sinks**: Implement `ObservationSink` and/or `AlertSink` and pass them to `SurveillanceRuntime`.
3. **Add custom surveillance rules**: Implement `DetectionRule.evaluate(observation, spec) -> Alert | None` and add it to `DetectionEngine`.
