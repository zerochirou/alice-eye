"""Domain models for face enrollment and image quality validation."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, Field


class RejectionReason(StrEnum):
    """Reasons an enrollment image can be rejected."""

    IMAGE_UNREADABLE = "image_unreadable"
    NO_FACE_DETECTED = "no_face_detected"
    MULTIPLE_FACES_DETECTED = "multiple_faces_detected"
    FACE_TOO_SMALL = "face_too_small"
    IMAGE_BLURRY = "image_blurry"
    MISSING_LANDMARKS = "missing_landmarks"


class QualityConfig(BaseModel):
    """Thresholds for automatic enrollment image quality validation."""

    min_face_size: int = Field(default=80, ge=16)
    min_laplacian_var: float = Field(default=50.0, ge=0.0)
    det_score_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class ImageEvaluation(BaseModel):
    """Validation outcome for a single enrollment image."""

    path: Path
    accepted: bool
    reason: RejectionReason | None = None
    laplacian_var: float | None = None
    face_size: tuple[int, int] | None = None


class PersonEnrollmentResult(BaseModel):
    """Aggregated enrollment outcome for one person folder."""

    external_id: str
    full_name: str
    user_id: UUID | None = None
    qdrant_point_id: UUID | None = None
    accepted_count: int = 0
    rejected_count: int = 0
    evaluations: list[ImageEvaluation] = Field(default_factory=list)
    enrolled: bool = False
    error: str | None = None
