"""Unit tests for the 6-stage face inference pipeline and threshold config."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import cv2
import numpy as np
from numpy.typing import NDArray
from pytest import MonkeyPatch

from alice_eye.enrollment.extractor import DetectedFace
from alice_eye.inference import (
    FaceDecision,
    FaceMatch,
    InferenceConfig,
    InferencePipeline,
    QdrantVectorSearcher,
    QualityFailureReason,
    crop_for_liveness,
)


class FakeExtractor:
    """Deterministic fake FaceExtractor for inference pipeline tests."""

    def __init__(self, faces: list[DetectedFace], embedding: NDArray[np.float32] | None = None):
        self._faces = faces
        self._embedding = (
            embedding
            if embedding is not None
            else np.ones(512, dtype=np.float32) / np.sqrt(512.0)
        )
        self.embed_calls = 0

    @property
    def model_pack(self) -> str:
        return "buffalo_s"

    def detect(self, image: NDArray[np.uint8]) -> list[DetectedFace]:
        return list(self._faces)

    def align_and_embed(
        self, image: NDArray[np.uint8], kps: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        self.embed_calls += 1
        return self._embedding


class FakeLiveness:
    """Deterministic fake LivenessDetector."""

    def __init__(self, score: float) -> None:
        self._score = score
        self.calls = 0

    def predict_liveness(
        self, image: NDArray[np.uint8], bbox: tuple[float, float, float, float]
    ) -> float:
        self.calls += 1
        return self._score


class FakeSearcher:
    """Deterministic fake VectorSearcher."""

    def __init__(self, matches: list[FaceMatch]) -> None:
        self._matches = matches
        self.calls = 0

    def search(self, embedding: NDArray[np.float32], *, limit: int = 1) -> list[FaceMatch]:
        self.calls += 1
        return list(self._matches[:limit])


def _sharp_image(width: int = 400, height: int = 400) -> NDArray[np.uint8]:
    rng = np.random.default_rng(42)
    img = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    return np.asarray(img, dtype=np.uint8)


def _blurry_image(width: int = 400, height: int = 400) -> NDArray[np.uint8]:
    img = np.full((height, width, 3), 128, dtype=np.uint8)
    return cv2.GaussianBlur(img, (15, 15), 0).astype(np.uint8)


def _valid_kps() -> NDArray[np.float32]:
    return np.array(
        [[140.0, 140.0], [220.0, 140.0], [180.0, 180.0], [150.0, 220.0], [210.0, 220.0]],
        dtype=np.float32,
    )


def test_inference_config_reads_env_file(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "SIMILARITY_THRESHOLD=0.62\nLIVENESS_THRESHOLD=0.91\nMIN_FACE_SIZE=96\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("SIMILARITY_THRESHOLD", raising=False)
    monkeypatch.delenv("LIVENESS_THRESHOLD", raising=False)
    monkeypatch.delenv("MIN_FACE_SIZE", raising=False)

    cfg = InferenceConfig(_env_file=env_file)  # type: ignore[call-arg]
    assert cfg.similarity_threshold == 0.62
    assert cfg.liveness_threshold == 0.91
    assert cfg.min_face_size == 96


def test_crop_for_liveness_handles_valid_and_empty_bbox() -> None:
    img = _sharp_image(300, 300)
    patch = crop_for_liveness(img, (100.0, 100.0, 180.0, 180.0), scale=2.7, target_size=(80, 80))
    assert patch is not None
    assert patch.shape == (80, 80, 3)

    assert crop_for_liveness(img, (100.0, 100.0, 100.0, 150.0)) is None


def test_pipeline_rejects_low_quality_and_short_circuits() -> None:
    small_face = DetectedFace(bbox=(10.0, 10.0, 50.0, 50.0), kps=_valid_kps(), det_score=0.95)
    liveness = FakeLiveness(score=0.99)
    searcher = FakeSearcher(matches=[])
    extractor = FakeExtractor(faces=[small_face])
    pipeline = InferencePipeline(extractor=extractor, liveness=liveness, searcher=searcher)

    res = pipeline.infer_image(_sharp_image())
    assert len(res.faces) == 1
    assert res.faces[0].decision == FaceDecision.LOW_QUALITY
    assert res.faces[0].quality_reason == QualityFailureReason.FACE_TOO_SMALL
    assert liveness.calls == 0
    assert extractor.embed_calls == 0
    assert searcher.calls == 0

    blurry_face = DetectedFace(bbox=(80.0, 80.0, 260.0, 260.0), kps=_valid_kps(), det_score=0.95)
    pipeline_blur = InferencePipeline(
        extractor=FakeExtractor(faces=[blurry_face]),
        liveness=liveness,
        searcher=searcher,
    )
    res_blur = pipeline_blur.infer_image(_blurry_image())
    assert res_blur.faces[0].decision == FaceDecision.LOW_QUALITY
    assert res_blur.faces[0].quality_reason == QualityFailureReason.IMAGE_BLURRY
    assert liveness.calls == 0


def test_pipeline_rejects_spoof_before_embedding() -> None:
    face = DetectedFace(bbox=(80.0, 80.0, 260.0, 260.0), kps=_valid_kps(), det_score=0.95)
    extractor = FakeExtractor(faces=[face])
    liveness = FakeLiveness(score=0.42)
    searcher = FakeSearcher(matches=[])
    pipeline = InferencePipeline(
        extractor=extractor,
        liveness=liveness,
        searcher=searcher,
        config=InferenceConfig(liveness_threshold=0.85),
    )

    res = pipeline.infer_image(_sharp_image())
    assert res.faces[0].decision == FaceDecision.SPOOF
    assert res.faces[0].is_live is False
    assert res.faces[0].liveness_score == 0.42
    assert extractor.embed_calls == 0
    assert searcher.calls == 0


def test_pipeline_returns_matched_and_unknown_based_on_similarity_threshold() -> None:
    face = DetectedFace(bbox=(80.0, 80.0, 260.0, 260.0), kps=_valid_kps(), det_score=0.95)
    candidate = FaceMatch(
        user_id=uuid4(),
        external_id="azzam",
        full_name="Azzam",
        role="employee",
        similarity=0.72,
    )

    matched_pipeline = InferencePipeline(
        extractor=FakeExtractor(faces=[face]),
        liveness=FakeLiveness(score=0.97),
        searcher=FakeSearcher(matches=[candidate]),
        config=InferenceConfig(similarity_threshold=0.50, liveness_threshold=0.85),
    )
    matched_res = matched_pipeline.infer_image(_sharp_image())
    assert matched_res.faces[0].decision == FaceDecision.MATCHED
    assert matched_res.faces[0].match is not None
    assert matched_res.faces[0].match.external_id == "azzam"

    strict_pipeline = InferencePipeline(
        extractor=FakeExtractor(faces=[face]),
        liveness=FakeLiveness(score=0.97),
        searcher=FakeSearcher(matches=[candidate]),
        config=InferenceConfig(similarity_threshold=0.80, liveness_threshold=0.85),
    )
    unknown_res = strict_pipeline.infer_image(_sharp_image())
    assert unknown_res.faces[0].decision == FaceDecision.UNKNOWN
    assert unknown_res.faces[0].match is None
    assert unknown_res.faces[0].best_candidate_similarity == 0.72


def test_qdrant_vector_searcher_maps_query_points() -> None:
    uid = uuid4()

    class StubQdrant:
        def query_points(self, **kwargs: object) -> SimpleNamespace:
            point = SimpleNamespace(
                score=0.81,
                payload={
                    "user_id": str(uid),
                    "external_id": "azzam",
                    "full_name": "Azzam",
                    "role": "employee",
                },
            )
            return SimpleNamespace(points=[point])

    searcher = QdrantVectorSearcher(client=StubQdrant())  # type: ignore[arg-type]
    matches = searcher.search(np.ones(512, dtype=np.float32), limit=1)
    assert len(matches) == 1
    assert matches[0].user_id == uid
    assert matches[0].external_id == "azzam"
    assert matches[0].similarity == 0.81
