"""CLI runner for real-time multi-stream RTSP/camera face inference and attendance."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import signal
from pathlib import Path

from qdrant_client import QdrantClient

from alice_eye.adapters.base import AdapterRegistry
from alice_eye.adapters.camera import CameraInferenceAdapter
from alice_eye.adapters.simulated import SimulatedAdapter
from alice_eye.config.settings import Settings, load_instrument_specs
from alice_eye.core.models import InstrumentKind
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
from alice_eye.storage.database import init_postgres_schema, init_qdrant_collection


async def _run_until_stopped(runtime: SurveillanceRuntime, duration_s: float | None) -> None:
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)
    await runtime.run(stop_event=stop_event, duration_s=duration_s)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run multi-stream RTSP/camera face inference with attendance cooldown."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/cameras.example.toml"),
        help="Path to TOML camera fleet config.",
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
    runtime = SurveillanceRuntime(settings=settings, adapters=adapters)
    runtime.register_instruments(specs)

    asyncio.run(_run_until_stopped(runtime, args.duration))
    print(json.dumps(runtime.snapshot(), indent=2))


if __name__ == "__main__":
    main()
