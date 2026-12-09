"""Domain models for face inference outcomes."""

from __future__ import annotations

from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, Field


class FaceDecision(StrEnum):
    """Final per-face decision from the inference pipeline."""

    MATCHED = "matched"
    UNKNOWN = "unknown"
    SPOOF = "spoof"
    LOW_QUALITY = "low_quality"


class QualityFailureReason(StrEnum):
    """Reasons a detected face is rejected before liveness/recognition."""

    FACE_TOO_SMALL = "face_too_small"
    IMAGE_BLURRY = "image_blurry"
    MISSING_LANDMARKS = "missing_landmarks"


class FaceMatch(BaseModel):
    """Candidate match returned by cosine vector search."""

    user_id: UUID | None = None
    external_id: str
    full_name: str
    role: str | None = None
    similarity: float


class FaceInferenceResult(BaseModel):
    """Inference outcome for a single detected face."""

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


class FrameInferenceResult(BaseModel):
    """Aggregated inference results and stage latencies for one frame."""

    faces: list[FaceInferenceResult] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
