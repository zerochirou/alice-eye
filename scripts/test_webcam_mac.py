"""Interactive macOS desktop webcam test runner with decoupled 30fps display + async inference."""

from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from qdrant_client import QdrantClient

from alice_eye.enrollment.extractor import InsightFaceExtractor
from alice_eye.inference import (
    AttendanceCooldown,
    CachedVectorSearcher,
    FaceDecision,
    FaceInferenceResult,
    InferenceConfig,
    InferencePipeline,
    MiniFASNetDetector,
    build_onnx_session_options,
    resolve_onnx_providers,
)
from alice_eye.storage.attendance import PostgresAttendanceRepository
from alice_eye.storage.database import init_postgres_schema, init_qdrant_collection

_DECISION_COLORS: dict[FaceDecision, tuple[int, int, int]] = {
    FaceDecision.MATCHED: (46, 204, 113),      # Green
    FaceDecision.UNKNOWN: (0, 165, 255),       # Orange
    FaceDecision.SPOOF: (60, 76, 231),         # Red
    FaceDecision.LOW_QUALITY: (160, 160, 160), # Gray
}


@dataclass
class _SharedInferenceState:
    lock: threading.Lock = field(default_factory=threading.Lock)
    pending_frame: np.ndarray | None = None  # type: ignore[type-arg]
    frame_event: threading.Event = field(default_factory=threading.Event)
    stop_event: threading.Event = field(default_factory=threading.Event)
    faces: list[FaceInferenceResult] = field(default_factory=list)
    recorded_flags: list[bool] = field(default_factory=list)
    cooldown_flags: list[bool] = field(default_factory=list)
    inference_ms: float = 0.0


def _draw_overlay(
    frame: np.ndarray,  # type: ignore[type-arg]
    faces: list[FaceInferenceResult],
    recorded_flags: list[bool],
    cooldown_flags: list[bool],
    display_fps: float,
    inference_ms: float,
) -> np.ndarray:  # type: ignore[type-arg]
    canvas = frame.copy()
    for face, recorded, skipped in zip(faces, recorded_flags, cooldown_flags, strict=True):
        x1, y1, x2, y2 = (int(v) for v in face.bbox)
        color = _DECISION_COLORS[face.decision]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        if face.decision == FaceDecision.MATCHED and face.match is not None:
            status_tag = " [LOGGED]" if recorded else (" [COOLDOWN]" if skipped else "")
            label = (
                f"{face.match.full_name} ({face.match.similarity:.2f}) "
                f"live={face.liveness_score or 0.0:.2f}{status_tag}"
            )
        elif face.decision == FaceDecision.SPOOF:
            label = f"SPOOF live={face.liveness_score or 0.0:.2f}"
        elif face.decision == FaceDecision.LOW_QUALITY:
            reason = face.quality_reason.value if face.quality_reason else "low_quality"
            label = f"LOW_QUALITY ({reason})"
        else:
            sim_str = (
                f" best={face.best_candidate_similarity:.2f}"
                if face.best_candidate_similarity is not None
                else ""
            )
            label = f"UNKNOWN live={face.liveness_score or 0.0:.2f}{sim_str}"

        text_y = max(24, y1 - 10)
        cv2.putText(
            canvas,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        canvas,
        f"alice-eye | {display_fps:.0f} fps | infer={inference_ms:.0f} ms | faces={len(faces)} | 'q' quit",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _inference_worker(
    state: _SharedInferenceState,
    pipeline: InferencePipeline,
    attendance_repo: PostgresAttendanceRepository | None,
    cooldown: AttendanceCooldown,
    camera_id: str,
    headless: bool,
) -> None:
    while not state.stop_event.is_set():
        if not state.frame_event.wait(timeout=0.1):
            continue
        with state.lock:
            frame = state.pending_frame
            state.pending_frame = None
            state.frame_event.clear()

        if frame is None:
            continue

        result = pipeline.infer_image(frame)
        recorded_flags: list[bool] = []
        cooldown_flags: list[bool] = []
        for face in result.faces:
            recorded = False
            skipped = False
            if (
                face.decision == FaceDecision.MATCHED
                and face.match is not None
                and face.match.user_id is not None
                and attendance_repo is not None
            ):
                if cooldown.try_acquire(face.match.user_id, camera_id):
                    try:
                        rec = attendance_repo.record_attendance(
                            user_id=face.match.user_id,
                            camera_id=camera_id,
                            confidence_score=face.match.similarity,
                            liveness_score=face.liveness_score or 0.0,
                        )
                        recorded = True
                        print(
                            f"[ATTENDANCE] id={rec.id} user={face.match.full_name} "
                            f"sim={face.match.similarity:.3f} live={face.liveness_score:.3f}"
                        )
                    except Exception:
                        cooldown.release(face.match.user_id, camera_id)
                        raise
                else:
                    skipped = True
            recorded_flags.append(recorded)
            cooldown_flags.append(skipped)

        infer_ms = result.timings_ms.get("total", 0.0)
        with state.lock:
            state.faces = result.faces
            state.recorded_flags = recorded_flags
            state.cooldown_flags = cooldown_flags
            state.inference_ms = infer_ms

        if headless and result.faces:
            summary = ", ".join(
                f"{f.decision.value}"
                + (f":{f.match.external_id}({f.match.similarity:.2f})" if f.match else "")
                for f in result.faces
            )
            print(f"[FRAME] {summary} ({infer_ms:.1f} ms)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test real-time face inference & attendance on macOS desktop webcam."
    )
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument("--camera-id", default="mac-webcam-01", help="Camera ID for logs.")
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
        help="Optional auto-stop duration in seconds.",
    )
    parser.add_argument(
        "--no-db",
        action="store_true",
        help="Skip PostgreSQL attendance_logs writes.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Print results to terminal without opening an OpenCV preview window.",
    )
    parser.add_argument(
        "--providers",
        default=None,
        help="ONNX provider preset/list (auto, cpu, coreml, cuda, tensorrt).",
    )
    args = parser.parse_args()

    cfg = InferenceConfig()
    if args.pack is not None:
        cfg = cfg.model_copy(update={"model_pack": args.pack})
    if args.providers is not None:
        cfg = cfg.model_copy(update={"onnx_providers": args.providers})

    qdrant = QdrantClient(url=cfg.qdrant_url)
    init_qdrant_collection(qdrant, collection_name=cfg.qdrant_collection)

    attendance_repo: PostgresAttendanceRepository | None = None
    if not args.no_db:
        init_postgres_schema(cfg.postgres_dsn)
        attendance_repo = PostgresAttendanceRepository(postgres_dsn=cfg.postgres_dsn)

    providers = resolve_onnx_providers(cfg.onnx_providers)
    sess_options = build_onnx_session_options(intra_op_threads=cfg.onnx_intra_op_threads)
    extractor = InsightFaceExtractor(
        pack=cfg.model_pack,
        models_dir=cfg.models_dir,
        providers=providers,
        sess_options=sess_options,
    )
    liveness = MiniFASNetDetector(
        model_path=cfg.models_dir / "antispoof" / "minifasnet_v2.onnx",
        crop_scale=cfg.liveness_crop_scale,
        providers=providers,
        sess_options=sess_options,
    )
    searcher = CachedVectorSearcher(
        client=qdrant,
        collection_name=cfg.qdrant_collection,
        refresh_interval_s=cfg.vector_cache_ttl_s,
    )
    pipeline = InferencePipeline(
        extractor=extractor,
        liveness=liveness,
        searcher=searcher,
        config=cfg,
    )
    cooldown = AttendanceCooldown(
        cooldown_seconds=cfg.attendance_cooldown_s,
        per_camera=cfg.cooldown_per_camera,
    )

    cap = cv2.VideoCapture(args.camera_index)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280.0)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720.0)
    if not cap.isOpened():
        print(
            f"ERROR: Could not open macOS camera index {args.camera_index}. "
            "Pastikan izin Kamera untuk Terminal/IDE aktif di System Settings -> Privacy & Security.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    state = _SharedInferenceState()
    worker = threading.Thread(
        target=_inference_worker,
        args=(state, pipeline, attendance_repo, cooldown, args.camera_id, args.headless),
        daemon=True,
    )
    worker.start()

    print(
        f"Webcam ready (index={args.camera_index}, pack={cfg.model_pack}, "
        f"cooldown={cfg.attendance_cooldown_s}s). Press 'q' to quit."
    )
    start_ts = time.monotonic()
    last_frame_ts = start_ts
    smooth_fps = 30.0
    try:
        while True:
            now = time.monotonic()
            if args.duration is not None and (now - start_ts) >= args.duration:
                break

            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                time.sleep(0.01)
                continue

            dt = max(1e-4, now - last_frame_ts)
            last_frame_ts = now
            smooth_fps = 0.9 * smooth_fps + 0.1 * (1.0 / dt)

            frame = np.asarray(raw_frame, dtype=np.uint8)
            with state.lock:
                # Always keep only the newest frame for the inference worker.
                state.pending_frame = frame
                state.frame_event.set()
                faces = list(state.faces)
                recorded_flags = list(state.recorded_flags)
                cooldown_flags = list(state.cooldown_flags)
                infer_ms = state.inference_ms

            if not args.headless:
                annotated = _draw_overlay(
                    frame,
                    faces,
                    recorded_flags,
                    cooldown_flags,
                    smooth_fps,
                    infer_ms,
                )
                cv2.imshow("alice-eye Mac Webcam Test", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            else:
                time.sleep(0.02)
    finally:
        state.stop_event.set()
        state.frame_event.set()
        worker.join(timeout=2.0)
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
