"""Application settings and TOML instrument catalog loader."""

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from alice_eye.core.exceptions import ConfigError
from alice_eye.core.models import BackpressurePolicy, InstrumentSpec


class Settings(BaseSettings):
    """Runtime settings for scaling shards, workers, and ingestion queues."""

    model_config = SettingsConfigDict(
        env_prefix="ALICE_EYE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "alice-eye"
    environment: Literal["development", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    json_logs: bool = False

    shard_count: int = Field(default=16, ge=1, le=4096)
    max_concurrent_workers: int = Field(default=256, ge=1)
    poll_interval_s: float = Field(default=1.0, gt=0.0)
    shutdown_timeout_s: float = Field(default=10.0, gt=0.0)
    offline_failure_threshold: int = Field(default=3, ge=1)

    queue_maxsize: int = Field(default=10_000, ge=1)
    batch_size: int = Field(default=250, ge=1)
    flush_interval_s: float = Field(default=0.5, gt=0.0)
    backpressure_policy: BackpressurePolicy = BackpressurePolicy.DROP_OLDEST

    ring_sink_capacity: int = Field(default=50_000, ge=1)
    config_file: Path | None = None


def load_instrument_specs(path: Path) -> list[InstrumentSpec]:
    """Load instrument specifications from a TOML file containing an [[instruments]] table."""
    if not path.exists():
        raise ConfigError(f"Instrument config file not found: {path}")

    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Failed to parse TOML config {path}: {exc}") from exc

    entries = raw.get("instruments", [])
    if not isinstance(entries, list):
        raise ConfigError(f"Expected 'instruments' to be a list in {path}")

    specs: list[InstrumentSpec] = []
    for index, item in enumerate(entries):
        try:
            specs.append(InstrumentSpec.model_validate(item))
        except ValidationError as exc:
            raise ConfigError(
                f"Invalid instrument entry at index {index} in {path}: {exc}"
            ) from exc
    return specs
