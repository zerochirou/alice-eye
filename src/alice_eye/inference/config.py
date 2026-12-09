"""Configuration for face inference thresholds and vector search."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from alice_eye.storage.database import QDRANT_COLLECTION


class InferenceConfig(BaseSettings):
    """Calibration thresholds and backend settings for the inference pipeline."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    similarity_threshold: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices(
            "SIMILARITY_THRESHOLD",
            "ALICE_EYE_SIMILARITY_THRESHOLD",
        ),
    )
    liveness_threshold: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices(
            "LIVENESS_THRESHOLD",
            "ALICE_EYE_LIVENESS_THRESHOLD",
        ),
    )
    det_score_threshold: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices(
            "DET_SCORE_THRESHOLD",
            "ALICE_EYE_DET_SCORE_THRESHOLD",
        ),
    )
    min_face_size: int = Field(
        default=80,
        ge=16,
        validation_alias=AliasChoices(
            "MIN_FACE_SIZE",
            "ALICE_EYE_MIN_FACE_SIZE",
        ),
    )
    min_laplacian_var: float = Field(
        default=50.0,
        ge=0.0,
        validation_alias=AliasChoices(
            "MIN_LAPLACIAN_VAR",
            "ALICE_EYE_MIN_LAPLACIAN_VAR",
        ),
    )
    liveness_crop_scale: float = Field(
        default=2.7,
        gt=1.0,
        validation_alias=AliasChoices(
            "LIVENESS_CROP_SCALE",
            "ALICE_EYE_LIVENESS_CROP_SCALE",
        ),
    )
    qdrant_url: str = Field(
        default="http://localhost:6333",
        validation_alias=AliasChoices(
            "QDRANT_URL",
            "ALICE_EYE_QDRANT_URL",
        ),
    )
    qdrant_collection: str = Field(
        default=QDRANT_COLLECTION,
        validation_alias=AliasChoices(
            "QDRANT_COLLECTION",
            "ALICE_EYE_QDRANT_COLLECTION",
        ),
    )
    postgres_dsn: str = Field(
        default="postgresql://alice:alice_secret@localhost:5432/alice_eye",
        validation_alias=AliasChoices(
            "POSTGRES_DSN",
            "ALICE_EYE_POSTGRES_DSN",
        ),
    )
    model_pack: Literal["buffalo_s", "buffalo_l"] = Field(
        default="buffalo_l",
        validation_alias=AliasChoices(
            "MODEL_PACK",
            "ALICE_EYE_MODEL_PACK",
        ),
    )
    models_dir: Path = Field(
        default=Path("models"),
        validation_alias=AliasChoices(
            "MODELS_DIR",
            "ALICE_EYE_MODELS_DIR",
        ),
    )
    attendance_cooldown_s: float = Field(
        default=60.0,
        ge=0.0,
        validation_alias=AliasChoices(
            "ATTENDANCE_COOLDOWN_S",
            "ALICE_EYE_ATTENDANCE_COOLDOWN_S",
        ),
    )
    cooldown_per_camera: bool = Field(
        default=True,
        validation_alias=AliasChoices(
            "COOLDOWN_PER_CAMERA",
            "ALICE_EYE_COOLDOWN_PER_CAMERA",
        ),
    )
    onnx_providers: str = Field(
        default="auto",
        validation_alias=AliasChoices(
            "ONNX_PROVIDERS",
            "ALICE_EYE_ONNX_PROVIDERS",
        ),
    )
    onnx_intra_op_threads: int | None = Field(
        default=None,
        ge=1,
        validation_alias=AliasChoices(
            "ONNX_INTRA_OP_THREADS",
            "ALICE_EYE_ONNX_INTRA_OP_THREADS",
        ),
    )
    motion_threshold: float = Field(
        default=0.015,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices(
            "MOTION_THRESHOLD",
            "ALICE_EYE_MOTION_THRESHOLD",
        ),
    )
    vector_cache_ttl_s: float = Field(
        default=30.0,
        ge=0.0,
        validation_alias=AliasChoices(
            "VECTOR_CACHE_TTL_S",
            "ALICE_EYE_VECTOR_CACHE_TTL_S",
        ),
    )
