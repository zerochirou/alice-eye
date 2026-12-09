"""Unit tests for face enrollment quality validation, pooling, and L2 normalization."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4

import cv2
import numpy as np
from numpy.typing import NDArray
from qdrant_client import QdrantClient, models

from alice_eye.enrollment import (
    DetectedFace,
    EnrollmentService,
    QualityConfig,
    RejectionReason,
    l2_normalize,
)
from alice_eye.storage.database import EMBEDDING_DIM, QDRANT_COLLECTION, init_qdrant_collection


class StubExtractor:
    """Deterministic FaceExtractor stub for unit tests."""

    def __init__(self, detections_by_mean: dict[int, list[DetectedFace]] | None = None) -> None:
        self._detections_by_mean = detections_by_mean or {}
        self.embeddings: dict[int, NDArray[np.float32]] = {}

    @property
    def model_pack(self) -> str:
        return "buffalo_s"

    def detect(self, image: NDArray[np.uint8]) -> list[DetectedFace]:
        key = round(float(image.mean()))
        if key in self._detections_by_mean:
            return self._detections_by_mean[key]
        kps = np.array([[50, 50], [100, 50], [75, 80], [55, 110], [95, 110]], dtype=np.float32)
        return [DetectedFace(bbox=(20.0, 20.0, 140.0, 140.0), kps=kps, det_score=0.99)]

    def align_and_embed(
        self, image: NDArray[np.uint8], kps: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        rng = np.random.default_rng(int(image[0, 0, 0]) + 1)
        vec = rng.normal(size=EMBEDDING_DIM).astype(np.float32)
        return vec


class InMemoryHybridRepo:
    """Test repository that writes vectors to an in-memory QdrantClient."""

    def __init__(self) -> None:
        self.qdrant = QdrantClient(":memory:")
        init_qdrant_collection(self.qdrant)
        self.saved_records: list[dict[str, object]] = []

    def save_enrollment(
        self,
        *,
        external_id: str,
        full_name: str,
        role: str,
        id_type: str,
        model_pack: str,
        embedding: NDArray[np.float32],
    ) -> tuple[UUID, UUID]:
        user_id = uuid4()
        point_id = uuid4()
        self.saved_records.append(
            {
                "external_id": external_id,
                "full_name": full_name,
                "role": role,
                "id_type": id_type,
                "model_pack": model_pack,
                "embedding": embedding,
            }
        )
        self.qdrant.upsert(
            collection_name=QDRANT_COLLECTION,
            points=[
                models.PointStruct(
                    id=str(point_id),
                    vector=embedding.tolist(),
                    payload={"user_id": str(user_id), "external_id": external_id},
                )
            ],
        )
        return user_id, point_id


def _write_sharp_image(path: Path, seed_val: int = 10) -> None:
    """Create a high-contrast checkerboard image that passes Laplacian sharpness."""
    img = np.zeros((240, 240, 3), dtype=np.uint8)
    img[::2, ::2] = 255
    img[0, 0, 0] = seed_val
    cv2.imwrite(str(path), img)


def _write_blurry_image(path: Path) -> None:
    """Create a flat uniform image with zero Laplacian variance."""
    img = np.full((240, 240, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def test_quality_rejections(tmp_path: Path) -> None:
    kps = np.zeros((5, 2), dtype=np.float32)

    no_face_img = tmp_path / "no_face.png"
    _write_sharp_image(no_face_img, seed_val=1)

    multi_face_img = tmp_path / "multi_face.png"
    _write_sharp_image(multi_face_img, seed_val=2)

    small_face_img = tmp_path / "small_face.png"
    _write_sharp_image(small_face_img, seed_val=3)

    blurry_img = tmp_path / "blurry.png"
    _write_blurry_image(blurry_img)

    class CustomExtractor(StubExtractor):
        def detect(self, image: NDArray[np.uint8]) -> list[DetectedFace]:
            marker = int(image[0, 0, 0])
            if marker == 1:
                return []
            if marker == 2:
                return [
                    DetectedFace(bbox=(10, 10, 120, 120), kps=kps, det_score=0.9),
                    DetectedFace(bbox=(130, 10, 230, 120), kps=kps, det_score=0.9),
                ]
            if marker == 3:
                return [DetectedFace(bbox=(10, 10, 50, 50), kps=kps, det_score=0.9)]
            return [DetectedFace(bbox=(20, 20, 160, 160), kps=kps, det_score=0.9)]

    service = EnrollmentService(
        extractor=CustomExtractor(),
        quality=QualityConfig(min_face_size=80, min_laplacian_var=50.0),
    )

    ev_no_face, _ = service.evaluate_and_extract(no_face_img)
    assert not ev_no_face.accepted
    assert ev_no_face.reason == RejectionReason.NO_FACE_DETECTED

    ev_multi, _ = service.evaluate_and_extract(multi_face_img)
    assert not ev_multi.accepted
    assert ev_multi.reason == RejectionReason.MULTIPLE_FACES_DETECTED

    ev_small, _ = service.evaluate_and_extract(small_face_img)
    assert not ev_small.accepted
    assert ev_small.reason == RejectionReason.FACE_TOO_SMALL

    ev_blurry, _ = service.evaluate_and_extract(blurry_img)
    assert not ev_blurry.accepted
    assert ev_blurry.reason == RejectionReason.IMAGE_BLURRY


def test_folder_enrollment_mean_pooling_and_l2_normalization(tmp_path: Path) -> None:
    persons_dir = tmp_path / "persons"
    john_dir = persons_dir / "john" / "images"
    john_dir.mkdir(parents=True)

    _write_sharp_image(john_dir / "img1.png", seed_val=11)
    _write_sharp_image(john_dir / "img2.png", seed_val=22)
    _write_blurry_image(john_dir / "blurry.png")

    repo = InMemoryHybridRepo()
    service = EnrollmentService(
        extractor=StubExtractor(),
        repository=repo,
        quality=QualityConfig(min_face_size=80, min_laplacian_var=50.0),
    )

    results = service.enroll_root_folder(persons_dir)
    assert len(results) == 1
    res = results[0]
    assert res.enrolled is True
    assert res.external_id == "john"
    assert res.accepted_count == 2
    assert res.rejected_count == 1
    assert len(repo.saved_records) == 1

    saved_vec = repo.saved_records[0]["embedding"]
    assert isinstance(saved_vec, np.ndarray)
    assert saved_vec.shape == (EMBEDDING_DIM,)
    assert np.isclose(np.linalg.norm(saved_vec), 1.0, atol=1e-5)

    # Verify vector is queryable in Qdrant
    hits = repo.qdrant.query_points(QDRANT_COLLECTION, query=saved_vec.tolist(), limit=1)
    assert len(hits.points) == 1
    assert hits.points[0].payload is not None
    assert hits.points[0].payload["external_id"] == "john"
    assert hits.points[0].score > 0.999


def test_l2_normalize_unit_length() -> None:
    vec = np.array([3.0, 4.0], dtype=np.float32)
    normed = l2_normalize(vec)
    assert np.allclose(normed, np.array([0.6, 0.8], dtype=np.float32))
