"""CLI runner for multi-stream camera inference with custom Python rules."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.util
import json
import signal
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from alice_eye.adapters.base import AdapterRegistry
from alice_eye.adapters.camera import CameraInferenceAdapter
from alice_eye.adapters.simulated import SimulatedAdapter
from alice_eye.config.settings import Settings, load_instrument_specs
from alice_eye.core.models import InstrumentKind
from alice_eye.detection import DetectionRule, LoggingAlertSink
from alice_eye.enrollment.extractor import InsightFaceExtractor
from alice_eye.inference import (
    AttendanceCooldown,
    CachedVectorSearcher,
    InferenceConfig,
    InferencePipeline,
    MiniFASNetDetector,
    build_onnx_session_options,
    resolve_onnx_providers,
)
from alice_eye.observability.logging import configure_logging
from alice_eye.runtime import SurveillanceRuntime
from alice_eye.storage.attendance import PostgresAttendanceRepository
from alice_eye.storage.base import AlertSink
from alice_eye.storage.database import init_postgres_schema, init_qdrant_collection


def _load_rules_module(rules_path: Path) -> Any:
    if not rules_path.exists():
        raise FileNotFoundError(f"Rules file not found: {rules_path}")
    spec = importlib.util.spec_from_file_location("alice_eye_custom_rules", rules_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load rules module from: {rules_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _extract_rules_and_sink(rules_path: Path) -> tuple[list[DetectionRule], AlertSink]:
    module = _load_rules_module(rules_path)
    build_rules = getattr(module, "build_rules", None)
    if not callable(build_rules):
        raise AttributeError(f"{rules_path} must define a callable build_rules()")
    rules = list(build_rules())

    build_sink = getattr(module, "build_alert_sink", None)
    alert_sink: AlertSink = build_sink() if callable(build_sink) else LoggingAlertSink()
    return rules, alert_sink


async def _run_until_stopped(runtime: SurveillanceRuntime, duration_s: float | None) -> None:
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)
    await runtime.run(stop_event=stop_event, duration_s=duration_s)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run multi-stream camera face inference with custom Python rules."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/cameras.example.toml"),
        help="Path to TOML camera fleet config.",
    )
    parser.add_argument(
        "--rules-file",
        type=Path,
        default=Path("configs/custom_rules.py"),
        help="Path to Python file defining build_rules() and optional build_alert_sink().",
    )
    parser.add_argument(
        "--pack",
        choices=["buffalo_s", "buffalo_l"],
        default=None,
        help="Optional InsightFace pack override (defaults to MODEL_PACK / .env).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional run duration in seconds.",
    )
    parser.add_argument(
        "--max-concurrent-inferences",
        type=int,
        default=4,
        help="Maximum concurrent inference executions across streams (default: 4).",
    )
    parser.add_argument(
        "--no-db",
        action="store_true",
        help="Run inference without writing attendance logs to PostgreSQL.",
    )
    parser.add_argument(
        "--providers",
        default=None,
        help="ONNX provider preset/list (auto, cpu, coreml, cuda, tensorrt).",
    )
    args = parser.parse_args()

    settings = Settings()
    configure_logging(settings.log_level, json_logs=settings.json_logs)

    rules, alert_sink = _extract_rules_and_sink(args.rules_file)

    inf_config = InferenceConfig()
    if args.pack is not None:
        inf_config = inf_config.model_copy(update={"model_pack": args.pack})
    if args.providers is not None:
        inf_config = inf_config.model_copy(update={"onnx_providers": args.providers})

    qdrant = QdrantClient(url=inf_config.qdrant_url)
    init_qdrant_collection(qdrant, collection_name=inf_config.qdrant_collection)

    attendance_repo: PostgresAttendanceRepository | None = None
    if not args.no_db:
        init_postgres_schema(inf_config.postgres_dsn)
        attendance_repo = PostgresAttendanceRepository(postgres_dsn=inf_config.postgres_dsn)

    providers = resolve_onnx_providers(inf_config.onnx_providers)
    sess_options = build_onnx_session_options(intra_op_threads=inf_config.onnx_intra_op_threads)
    extractor = InsightFaceExtractor(
        pack=inf_config.model_pack,
        models_dir=inf_config.models_dir,
        providers=providers,
        sess_options=sess_options,
    )
    liveness = MiniFASNetDetector(
        model_path=inf_config.models_dir / "antispoof" / "minifasnet_v2.onnx",
        crop_scale=inf_config.liveness_crop_scale,
        providers=providers,
        sess_options=sess_options,
    )
    searcher = CachedVectorSearcher(
        client=qdrant,
        collection_name=inf_config.qdrant_collection,
        refresh_interval_s=inf_config.vector_cache_ttl_s,
    )
    pipeline = InferencePipeline(
        extractor=extractor,
        liveness=liveness,
        searcher=searcher,
        config=inf_config,
    )
    cooldown = AttendanceCooldown(
        cooldown_seconds=inf_config.attendance_cooldown_s,
        per_camera=inf_config.cooldown_per_camera,
    )
    camera_adapter = CameraInferenceAdapter(
        pipeline=pipeline,
        attendance_repo=attendance_repo,
        cooldown=cooldown,
        max_concurrent_inferences=args.max_concurrent_inferences,
        motion_threshold=inf_config.motion_threshold,
    )

    adapters = AdapterRegistry(default_adapter=SimulatedAdapter())
    adapters.register(InstrumentKind.CAMERA, camera_adapter)

    specs = load_instrument_specs(args.config)
    runtime = SurveillanceRuntime(
        settings=settings,
        adapters=adapters,
        rules=rules,
        alert_sink=alert_sink,
    )
    runtime.register_instruments(specs)

    asyncio.run(_run_until_stopped(runtime, args.duration))
    print(json.dumps(runtime.snapshot(), indent=2))


if __name__ == "__main__":
    main()
