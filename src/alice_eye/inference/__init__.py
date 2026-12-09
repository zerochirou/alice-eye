"""Face inference pipeline: detection, quality gate, liveness, embedding, and vector search."""

from alice_eye.inference.config import InferenceConfig
from alice_eye.inference.cooldown import AttendanceCooldown
from alice_eye.inference.liveness import LivenessDetector, MiniFASNetDetector, crop_for_liveness
from alice_eye.inference.models import (
    FaceDecision,
    FaceInferenceResult,
    FaceMatch,
    FrameInferenceResult,
    QualityFailureReason,
)
from alice_eye.inference.pipeline import InferencePipeline
from alice_eye.inference.providers import build_onnx_session_options, resolve_onnx_providers
from alice_eye.inference.search import (
    CachedVectorSearcher,
    QdrantVectorSearcher,
    VectorSearcher,
)

__all__ = [
    "AttendanceCooldown",
    "CachedVectorSearcher",
    "FaceDecision",
    "FaceInferenceResult",
    "FaceMatch",
    "FrameInferenceResult",
    "InferenceConfig",
    "InferencePipeline",
    "LivenessDetector",
    "MiniFASNetDetector",
    "QdrantVectorSearcher",
    "QualityFailureReason",
    "VectorSearcher",
    "build_onnx_session_options",
    "crop_for_liveness",
    "resolve_onnx_providers",
]
