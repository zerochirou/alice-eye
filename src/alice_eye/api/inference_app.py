"""FastAPI application for frame upload, face verification, and attendance logging."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

from alice_eye.enrollment.extractor import InsightFaceExtractor
from alice_eye.enrollment.models import QualityConfig
from alice_eye.enrollment.repository import (
    EnrolledUserRecord,
    EnrollmentRepository,
    HybridEnrollmentRepository,
    UserDirectoryRepository,
)
from alice_eye.enrollment.service import compute_laplacian_variance, l2_normalize
from alice_eye.inference import (
    CachedVectorSearcher,
    FaceDecision,
    FaceMatch,
    InferenceConfig,
    InferencePipeline,
    MiniFASNetDetector,
    QualityFailureReason,
    build_onnx_session_options,
    resolve_onnx_providers,
)
from alice_eye.storage.attendance import (
    AttendanceRecord,
    AttendanceRepository,
    PostgresAttendanceRepository,
)
from alice_eye.storage.database import init_postgres_schema, init_qdrant_collection


class VerifyFaceItem(BaseModel):
    """Per-face verification result returned by POST /api/v1/verify."""

    bbox: tuple[float, float, float, float]
    det_score: float
    face_size: tuple[int, int]
    laplacian_var: float | None = None
    liveness_score: float | None = None
    is_live: bool | None = None
    decision: FaceDecision
    quality_reason: QualityFailureReason | None = None
    match: FaceMatch | None = None
    best_candidate_similarity: float | None = None
    attendance_log_id: int | None = None
    recorded_at: datetime | None = None


class VerifyFrameResponse(BaseModel):
    """Response payload for POST /api/v1/verify."""

    camera_id: str
    faces_detected: int
    matched_count: int
    attendance_recorded: int
    faces: list[VerifyFaceItem] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)


class AttendanceListResponse(BaseModel):
    """Response payload for GET /api/v1/attendance."""

    count: int
    records: list[AttendanceRecord] = Field(default_factory=list)


class SystemStatusResponse(BaseModel):
    """Response payload for GET /api/v1/status."""

    status: str
    model_pack: str
    similarity_threshold: float
    liveness_threshold: float
    min_face_size: int
    attendance_enabled: bool
    enrollment_enabled: bool


class EnrolledUserListResponse(BaseModel):
    """Response payload for GET /api/v1/users."""

    count: int
    users: list[EnrolledUserRecord] = Field(default_factory=list)


class EnrollResponse(BaseModel):
    """Response payload for POST /api/v1/enroll."""

    user_id: UUID
    qdrant_point_id: UUID
    external_id: str
    full_name: str
    role: str
    id_type: str
    model_pack: str
    face_size: tuple[int, int]
    laplacian_var: float


STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_inference_app(
    pipeline: InferencePipeline,
    attendance_repo: AttendanceRepository | None = None,
    enrollment_repo: EnrollmentRepository | None = None,
    user_directory_repo: UserDirectoryRepository | None = None,
) -> FastAPI:
    """Build a FastAPI app exposing face verification, enrollment, and attendance endpoints."""
    app = FastAPI(
        title="alice-eye Face Verification & Attendance API",
        version="0.1.0",
    )
    app.mount("/static", StaticFiles(directory=STATIC_DIR, check_dir=False), name="static")

    @app.get("/", include_in_schema=False)
    async def web_console() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Web UI assets not found.")
        return FileResponse(index_path)

    @app.get("/api/v1/status", response_model=SystemStatusResponse)
    async def system_status() -> SystemStatusResponse:
        cfg = pipeline.config
        return SystemStatusResponse(
            status="ok",
            model_pack=cfg.model_pack,
            similarity_threshold=cfg.similarity_threshold,
            liveness_threshold=cfg.liveness_threshold,
            min_face_size=cfg.min_face_size,
            attendance_enabled=attendance_repo is not None,
            enrollment_enabled=enrollment_repo is not None,
        )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/v1/verify", response_model=VerifyFrameResponse)
    async def verify_frame(
        file: Annotated[UploadFile, File(...)],
        camera_id: Annotated[str, Form()] = "api-upload",
        record_attendance: Annotated[bool, Form()] = True,
    ) -> VerifyFrameResponse:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
        decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if decoded is None:
            raise HTTPException(status_code=400, detail="Invalid or unreadable image file.")

        image = np.asarray(decoded, dtype=np.uint8)
        frame_result = await run_in_threadpool(pipeline.infer_image, image)

        items: list[VerifyFaceItem] = []
        matched_count = 0
        recorded_count = 0

        for face in frame_result.faces:
            log_id: int | None = None
            recorded_at: datetime | None = None

            if face.decision == FaceDecision.MATCHED and face.match is not None:
                matched_count += 1
                if (
                    record_attendance
                    and attendance_repo is not None
                    and face.match.user_id is not None
                ):
                    record = await run_in_threadpool(
                        attendance_repo.record_attendance,
                        user_id=face.match.user_id,
                        camera_id=camera_id,
                        confidence_score=face.match.similarity,
                        liveness_score=face.liveness_score or 0.0,
                    )
                    log_id = record.id
                    recorded_at = record.timestamp
                    recorded_count += 1

            items.append(
                VerifyFaceItem(
                    bbox=face.bbox,
                    det_score=face.det_score,
                    face_size=face.face_size,
                    laplacian_var=face.laplacian_var,
                    liveness_score=face.liveness_score,
                    is_live=face.is_live,
                    decision=face.decision,
                    quality_reason=face.quality_reason,
                    match=face.match,
                    best_candidate_similarity=face.best_candidate_similarity,
                    attendance_log_id=log_id,
                    recorded_at=recorded_at,
                )
            )

        return VerifyFrameResponse(
            camera_id=camera_id,
            faces_detected=len(items),
            matched_count=matched_count,
            attendance_recorded=recorded_count,
            faces=items,
            timings_ms=frame_result.timings_ms,
        )

    @app.get("/api/v1/attendance", response_model=AttendanceListResponse)
    async def list_attendance(
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
        camera_id: Annotated[str | None, Query()] = None,
        user_id: Annotated[UUID | None, Query()] = None,
    ) -> AttendanceListResponse:
        if attendance_repo is None:
            raise HTTPException(
                status_code=503,
                detail="Attendance repository is not configured.",
            )
        records = await run_in_threadpool(
            attendance_repo.list_recent,
            limit=limit,
            camera_id=camera_id,
            user_id=user_id,
        )
        return AttendanceListResponse(count=len(records), records=records)

    @app.get("/api/v1/users", response_model=EnrolledUserListResponse)
    async def list_users(
        limit: Annotated[int, Query(ge=1, le=500)] = 200,
    ) -> EnrolledUserListResponse:
        directory = user_directory_repo
        if directory is None and isinstance(enrollment_repo, HybridEnrollmentRepository):
            directory = enrollment_repo
        if directory is None:
            raise HTTPException(
                status_code=503,
                detail="User directory repository is not configured.",
            )
        users = await run_in_threadpool(directory.list_users, limit=limit)
        return EnrolledUserListResponse(count=len(users), users=users)

    @app.post("/api/v1/enroll", response_model=EnrollResponse)
    async def enroll_person(
        file: Annotated[UploadFile, File(...)],
        external_id: Annotated[str, Form()],
        full_name: Annotated[str, Form()],
        role: Annotated[str, Form()] = "member",
        id_type: Annotated[Literal["employee", "student", "visitor"], Form()] = "employee",
    ) -> EnrollResponse:
        if enrollment_repo is None:
            raise HTTPException(
                status_code=503,
                detail="Enrollment repository is not configured.",
            )

        clean_external_id = external_id.strip()
        clean_full_name = full_name.strip()
        clean_role = role.strip() or "member"
        if not clean_external_id or not clean_full_name:
            raise HTTPException(
                status_code=400,
                detail="external_id and full_name are required.",
            )

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
        decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if decoded is None:
            raise HTTPException(status_code=400, detail="Invalid or unreadable image file.")

        image = np.asarray(decoded, dtype=np.uint8)
        quality = QualityConfig(
            min_face_size=pipeline.config.min_face_size,
            min_laplacian_var=pipeline.config.min_laplacian_var,
            det_score_threshold=pipeline.config.det_score_threshold,
        )

        def _extract_and_save() -> EnrollResponse:
            detections = [
                d
                for d in pipeline.extractor.detect(image)
                if d.det_score >= quality.det_score_threshold
            ]
            if not detections:
                raise HTTPException(status_code=422, detail="No face detected in image.")
            if len(detections) > 1:
                raise HTTPException(
                    status_code=422,
                    detail="Multiple faces detected. Upload a photo with a single person.",
                )

            face = detections[0]
            face_w = round(face.bbox[2] - face.bbox[0])
            face_h = round(face.bbox[3] - face.bbox[1])
            if face_w < quality.min_face_size or face_h < quality.min_face_size:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Face too small ({face_w}x{face_h}px). "
                        f"Minimum is {quality.min_face_size}px."
                    ),
                )

            laplacian_var = compute_laplacian_variance(image, face.bbox)
            if laplacian_var < quality.min_laplacian_var:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Image too blurry (sharpness {laplacian_var:.1f} < "
                        f"{quality.min_laplacian_var:.1f})."
                    ),
                )

            if face.kps is None or face.kps.shape != (5, 2):
                raise HTTPException(status_code=422, detail="Face landmarks missing.")

            embedding = l2_normalize(pipeline.extractor.align_and_embed(image, face.kps))
            user_id, qdrant_point_id = enrollment_repo.save_enrollment(
                external_id=clean_external_id,
                full_name=clean_full_name,
                role=clean_role,
                id_type=id_type,
                model_pack=pipeline.extractor.model_pack,
                embedding=embedding,
            )
            if isinstance(pipeline.searcher, CachedVectorSearcher):
                pipeline.searcher.refresh()
            return EnrollResponse(
                user_id=user_id,
                qdrant_point_id=qdrant_point_id,
                external_id=clean_external_id,
                full_name=clean_full_name,
                role=clean_role,
                id_type=id_type,
                model_pack=pipeline.extractor.model_pack,
                face_size=(face_w, face_h),
                laplacian_var=round(laplacian_var, 2),
            )

        return await run_in_threadpool(_extract_and_save)

    return app


def build_default_inference_app(config: InferenceConfig | None = None) -> FastAPI:
    """Construct the FastAPI app wired to InsightFace, MiniFASNet, Qdrant, and PostgreSQL."""
    cfg = config or InferenceConfig()
    init_postgres_schema(cfg.postgres_dsn)
    qdrant = QdrantClient(url=cfg.qdrant_url)
    init_qdrant_collection(qdrant, collection_name=cfg.qdrant_collection)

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
    attendance_repo = PostgresAttendanceRepository(postgres_dsn=cfg.postgres_dsn)
    enrollment_repo = HybridEnrollmentRepository(
        postgres_dsn=cfg.postgres_dsn,
        qdrant_client=qdrant,
        collection_name=cfg.qdrant_collection,
    )
    return create_inference_app(
        pipeline=pipeline,
        attendance_repo=attendance_repo,
        enrollment_repo=enrollment_repo,
        user_directory_repo=enrollment_repo,
    )
