"""Command-line interface for running and inspecting alice-eye."""

import argparse
import asyncio
import contextlib
import json
import signal
from collections.abc import Sequence
from pathlib import Path

from alice_eye.config.settings import Settings, load_instrument_specs
from alice_eye.core.models import InstrumentKind, InstrumentSpec
from alice_eye.observability.logging import configure_logging
from alice_eye.runtime import SurveillanceRuntime


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="alice-eye",
        description="High-concurrency surveillance instruments ingestion runner",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    status_parser = subparsers.add_parser("status", help="Show configuration and fleet summary")
    status_parser.add_argument("--config", type=Path, default=None, help="Path to TOML fleet file")

    run_parser = subparsers.add_parser("run", help="Run surveillance workers from a TOML config")
    run_parser.add_argument("--config", type=Path, required=True, help="Path to TOML fleet file")
    run_parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional run duration in seconds",
    )

    sim_parser = subparsers.add_parser("simulate", help="Simulate a massive instrument fleet")
    sim_parser.add_argument("--count", type=int, default=100, help="Number of instruments")
    sim_parser.add_argument("--shards", type=int, default=16, help="Number of shards")
    sim_parser.add_argument("--workers", type=int, default=128, help="Max concurrent poll workers")
    sim_parser.add_argument("--interval", type=float, default=0.5, help="Poll interval in seconds")
    sim_parser.add_argument("--duration", type=float, default=1.5, help="Simulation duration (s)")
    return parser


def _build_simulated_specs(count: int, interval_s: float) -> list[InstrumentSpec]:
    kinds = (
        InstrumentKind.SENSOR,
        InstrumentKind.CAMERA,
        InstrumentKind.NETWORK_PROBE,
    )
    specs: list[InstrumentSpec] = []
    for index in range(count):
        kind = kinds[index % len(kinds)]
        specs.append(
            InstrumentSpec(
                id=f"sim-{kind.value}-{index:05d}",
                name=f"Simulated {kind.value} {index}",
                kind=kind,
                endpoint=f"sim://fleet/{index}",
                poll_interval_s=interval_s,
                metadata={
                    "metric": "signal_level",
                    "base_value": 50.0,
                    "jitter": 8.0,
                    "min_threshold": 43.0,
                    "max_threshold": 57.0,
                },
            )
        )
    return specs


async def _run_with_signals(runtime: SurveillanceRuntime, duration_s: float | None) -> None:
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)

    await runtime.run(stop_event=stop_event, duration_s=duration_s)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    settings = Settings()
    configure_logging(settings.log_level, json_logs=settings.json_logs)

    if args.command == "status":
        runtime = SurveillanceRuntime(settings)
        config_path = args.config or settings.config_file
        if config_path is not None:
            runtime.register_instruments(load_instrument_specs(config_path))
        print(json.dumps(runtime.snapshot(), indent=2))
        return 0

    if args.command == "run":
        specs = load_instrument_specs(args.config)
        runtime = SurveillanceRuntime(settings)
        runtime.register_instruments(specs)
        asyncio.run(_run_with_signals(runtime, args.duration))
        print(json.dumps(runtime.snapshot(), indent=2))
        return 0

    if args.command == "simulate":
        sim_settings = settings.model_copy(
            update={
                "shard_count": args.shards,
                "max_concurrent_workers": args.workers,
            }
        )
        runtime = SurveillanceRuntime(sim_settings)
        runtime.register_instruments(_build_simulated_specs(args.count, args.interval))
        asyncio.run(_run_with_signals(runtime, args.duration))
        print(json.dumps(runtime.snapshot(), indent=2))
        return 0

    parser.print_help()
    return 1
