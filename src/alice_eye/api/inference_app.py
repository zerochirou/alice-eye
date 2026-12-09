"""FastAPI application for frame upload, face verification, and attendance logging."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated
from uuid import UUID

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

from alice_eye.enrollment.extractor import InsightFaceExtractor
from alice_eye.inference import (
    FaceDecision,
    FaceMatch,
    InferenceConfig,
    InferencePipeline,
    MiniFASNetDetector,
    QdrantVectorSearcher,
    QualityFailureReason,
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


def create_inference_app(
    pipeline: InferencePipeline,
    attendance_repo: AttendanceRepository | None = None,
) -> FastAPI:
    """Build a FastAPI app exposing face verification and attendance endpoints."""
    app = FastAPI(
        title="alice-eye Face Verification & Attendance API",
        version="0.1.0",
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

    return app


def build_default_inference_app(config: InferenceConfig | None = None) -> FastAPI:
    """Construct the FastAPI app wired to InsightFace, MiniFASNet, Qdrant, and PostgreSQL."""
    cfg = config or InferenceConfig()
    init_postgres_schema(cfg.postgres_dsn)
    qdrant = QdrantClient(url=cfg.qdrant_url)
    init_qdrant_collection(qdrant, collection_name=cfg.qdrant_collection)

    providers = resolve_onnx_providers(cfg.onnx_providers)
    extractor = InsightFaceExtractor(
        pack=cfg.model_pack,
        models_dir=cfg.models_dir,
        providers=providers,
    )
    liveness = MiniFASNetDetector(
        model_path=cfg.models_dir / "antispoof" / "minifasnet_v2.onnx",
        crop_scale=cfg.liveness_crop_scale,
        providers=providers,
    )
    searcher = QdrantVectorSearcher(client=qdrant, collection_name=cfg.qdrant_collection)
    pipeline = InferencePipeline(
        extractor=extractor,
        liveness=liveness,
        searcher=searcher,
        config=cfg,
    )
    attendance_repo = PostgresAttendanceRepository(postgres_dsn=cfg.postgres_dsn)
    return create_inference_app(pipeline=pipeline, attendance_repo=attendance_repo)
