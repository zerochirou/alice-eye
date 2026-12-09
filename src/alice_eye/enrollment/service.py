"""Core face enrollment service with automatic quality checks and L2-normalized pooling."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from alice_eye.enrollment.extractor import FaceExtractor
from alice_eye.enrollment.models import (
    ImageEvaluation,
    PersonEnrollmentResult,
    QualityConfig,
    RejectionReason,
)
from alice_eye.enrollment.repository import EnrollmentRepository

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


def compute_laplacian_variance(
    image: NDArray[np.uint8],
    bbox: tuple[float, float, float, float] | None = None,
    reference_size: tuple[int, int] = (160, 160),
) -> float:
    """Compute scale-invariant Laplacian variance (sharpness) on the face crop."""
    region = image
    if bbox is not None:
        h, w = image.shape[:2]
        x1 = max(0, int(bbox[0]))
        y1 = max(0, int(bbox[1]))
        x2 = min(w, int(bbox[2]))
        y2 = min(h, int(bbox[3]))
        if x2 > x1 and y2 > y1:
            region = image[y1:y2, x1:x2]

    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    normalized = cv2.resize(gray, reference_size, interpolation=cv2.INTER_AREA)
    laplacian = cv2.Laplacian(normalized, cv2.CV_64F)
    return float(laplacian.var())


def l2_normalize(vector: NDArray[np.float32]) -> NDArray[np.float32]:
    """Return unit-length L2-normalized float32 vector."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("Cannot L2-normalize a zero-norm embedding vector.")
    return (arr / norm).astype(np.float32)


def _list_images(person_dir: Path) -> list[Path]:
    return sorted(
        p
        for p in person_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


class EnrollmentService:
    """Scans person folders, validates image quality, aligns faces, and persists embeddings."""

    def __init__(
        self,
        extractor: FaceExtractor,
        repository: EnrollmentRepository | None = None,
        quality: QualityConfig | None = None,
    ) -> None:
        self._extractor = extractor
        self._repository = repository
        self._quality = quality or QualityConfig()

    def evaluate_and_extract(
        self, image_path: Path
    ) -> tuple[ImageEvaluation, NDArray[np.float32] | None]:
        """Validate one image and return its evaluation plus 512-dim embedding if accepted."""
        raw = cv2.imread(str(image_path))
        if raw is None:
            return (
                ImageEvaluation(
                    path=image_path,
                    accepted=False,
                    reason=RejectionReason.IMAGE_UNREADABLE,
                ),
                None,
            )

        image = np.asarray(raw, dtype=np.uint8)
        detections = [
            d
            for d in self._extractor.detect(image)
            if d.det_score >= self._quality.det_score_threshold
        ]

        if not detections:
            return (
                ImageEvaluation(
                    path=image_path,
                    accepted=False,
                    reason=RejectionReason.NO_FACE_DETECTED,
                ),
                None,
            )

        if len(detections) > 1:
            return (
                ImageEvaluation(
                    path=image_path,
                    accepted=False,
                    reason=RejectionReason.MULTIPLE_FACES_DETECTED,
                ),
                None,
            )

        face = detections[0]
        face_w = round(face.bbox[2] - face.bbox[0])
        face_h = round(face.bbox[3] - face.bbox[1])
        face_size = (face_w, face_h)

        if face_w < self._quality.min_face_size or face_h < self._quality.min_face_size:
            return (
                ImageEvaluation(
                    path=image_path,
                    accepted=False,
                    reason=RejectionReason.FACE_TOO_SMALL,
                    face_size=face_size,
                ),
                None,
            )

        if face.kps is None:
            return (
                ImageEvaluation(
                    path=image_path,
                    accepted=False,
                    reason=RejectionReason.MISSING_LANDMARKS,
                    face_size=face_size,
                ),
                None,
            )

        lap_var = compute_laplacian_variance(image, face.bbox)
        if lap_var < self._quality.min_laplacian_var:
            return (
                ImageEvaluation(
                    path=image_path,
                    accepted=False,
                    reason=RejectionReason.IMAGE_BLURRY,
                    laplacian_var=lap_var,
                    face_size=face_size,
                ),
                None,
            )

        embedding = self._extractor.align_and_embed(image, face.kps)
        return (
            ImageEvaluation(
                path=image_path,
                accepted=True,
                laplacian_var=lap_var,
                face_size=face_size,
            ),
            embedding,
        )

    def enroll_person_folder(
        self,
        person_dir: Path,
        *,
        external_id: str | None = None,
        full_name: str | None = None,
        role: str = "member",
        id_type: str = "employee",
    ) -> PersonEnrollmentResult:
        """Process all images in one person folder, mean-pool + L2-normalize, and save."""
        resolved_external_id = external_id or person_dir.name
        resolved_name = full_name or person_dir.name.replace("_", " ").replace("-", " ").title()

        image_paths = _list_images(person_dir)
        evaluations: list[ImageEvaluation] = []
        embeddings: list[NDArray[np.float32]] = []

        for img_path in image_paths:
            evaluation, embedding = self.evaluate_and_extract(img_path)
            evaluations.append(evaluation)
            if evaluation.accepted and embedding is not None:
                embeddings.append(embedding)

        accepted_count = len(embeddings)
        rejected_count = len(evaluations) - accepted_count

        if not embeddings:
            return PersonEnrollmentResult(
                external_id=resolved_external_id,
                full_name=resolved_name,
                accepted_count=0,
                rejected_count=rejected_count,
                evaluations=evaluations,
                enrolled=False,
                error="No valid face images passed quality checks.",
            )

        mean_vector = np.mean(np.stack(embeddings, axis=0), axis=0).astype(np.float32)
        normalized_vector = l2_normalize(mean_vector)

        user_id = None
        qdrant_point_id = None
        if self._repository is not None:
            user_id, qdrant_point_id = self._repository.save_enrollment(
                external_id=resolved_external_id,
                full_name=resolved_name,
                role=role,
                id_type=id_type,
                model_pack=self._extractor.model_pack,
                embedding=normalized_vector,
            )

        return PersonEnrollmentResult(
            external_id=resolved_external_id,
            full_name=resolved_name,
            user_id=user_id,
            qdrant_point_id=qdrant_point_id,
            accepted_count=accepted_count,
            rejected_count=rejected_count,
            evaluations=evaluations,
            enrolled=True,
        )

    def enroll_root_folder(
        self,
        persons_dir: Path,
        *,
        role: str = "member",
        id_type: str = "employee",
    ) -> list[PersonEnrollmentResult]:
        """Scan all immediate subdirectories of persons_dir and enroll each person."""
        if not persons_dir.is_dir():
            raise FileNotFoundError(f"Persons directory not found: {persons_dir}")

        person_dirs = sorted(p for p in persons_dir.iterdir() if p.is_dir())
        return [
            self.enroll_person_folder(person_dir, role=role, id_type=id_type)
            for person_dir in person_dirs
        ]
