"""Face enrollment module decoupled from UI for batch folder scanning and quality validation."""

from alice_eye.enrollment.extractor import DetectedFace, FaceExtractor, InsightFaceExtractor
from alice_eye.enrollment.models import (
    ImageEvaluation,
    PersonEnrollmentResult,
    QualityConfig,
    RejectionReason,
)
from alice_eye.enrollment.repository import EnrollmentRepository, HybridEnrollmentRepository
from alice_eye.enrollment.service import (
    EnrollmentService,
    compute_laplacian_variance,
    l2_normalize,
)

__all__ = [
    "DetectedFace",
    "EnrollmentRepository",
    "EnrollmentService",
    "FaceExtractor",
    "HybridEnrollmentRepository",
    "ImageEvaluation",
    "InsightFaceExtractor",
    "PersonEnrollmentResult",
    "QualityConfig",
    "RejectionReason",
    "compute_laplacian_variance",
    "l2_normalize",
]
