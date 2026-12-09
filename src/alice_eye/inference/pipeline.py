"""End-to-end face inference pipeline:
Detection (SCRFD) -> Quality Filter -> Liveness (MiniFASNet)
-> Alignment & Embedding (ArcFace) -> Vector Search (Cosine).
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from alice_eye.enrollment.extractor import DetectedFace, FaceExtractor
from alice_eye.enrollment.service import compute_laplacian_variance, l2_normalize
from alice_eye.inference.config import InferenceConfig
from alice_eye.inference.liveness import LivenessDetector
from alice_eye.inference.models import (
    FaceDecision,
    FaceInferenceResult,
    FrameInferenceResult,
    QualityFailureReason,
)
from alice_eye.inference.search import VectorSearcher


class InferencePipeline:
    """Runs detection, quality gating, anti-spoofing, embedding, and vector matching."""

    def __init__(
        self,
        extractor: FaceExtractor,
        liveness: LivenessDetector,
        searcher: VectorSearcher,
        config: InferenceConfig | None = None,
    ) -> None:
        self._extractor = extractor
        self._liveness = liveness
        self._searcher = searcher
        self._config = config or InferenceConfig()

    @property
    def config(self) -> InferenceConfig:
        """Return active inference threshold configuration."""
        return self._config

    @property
    def extractor(self) -> FaceExtractor:
        """Return face detector and embedding extractor."""
        return self._extractor

    @property
    def searcher(self) -> VectorSearcher:
        """Return vector similarity searcher."""
        return self._searcher

    def infer_file(self, image_path: Path) -> FrameInferenceResult:
        """Load an image from disk and run the full inference pipeline."""
        raw = cv2.imread(str(image_path))
        if raw is None:
            raise ValueError(f"Could not read image: {image_path}")
        return self.infer_image(np.asarray(raw, dtype=np.uint8))

    def infer_image(self, image: NDArray[np.uint8]) -> FrameInferenceResult:
        """Run the 6-stage inference pipeline on a BGR image."""
        t_total_start = time.perf_counter()
        timings: dict[str, float] = {
            "detect": 0.0,
            "quality": 0.0,
            "liveness": 0.0,
            "embed": 0.0,
            "search": 0.0,
            "total": 0.0,
        }

        # 1. Detection (SCRFD)
        t0 = time.perf_counter()
        detections = [
            face
            for face in self._extractor.detect(image)
            if face.det_score >= self._config.det_score_threshold
        ]
        timings["detect"] = (time.perf_counter() - t0) * 1000.0

        results: list[FaceInferenceResult] = []
        for face in detections:
            results.append(self._process_face(image, face, timings))

        timings["total"] = (time.perf_counter() - t_total_start) * 1000.0
        return FrameInferenceResult(
            faces=results,
            timings_ms={k: round(v, 2) for k, v in timings.items()},
        )

    def _process_face(
        self,
        image: NDArray[np.uint8],
        face: DetectedFace,
        timings: dict[str, float],
    ) -> FaceInferenceResult:
        face_w = round(face.bbox[2] - face.bbox[0])
        face_h = round(face.bbox[3] - face.bbox[1])
        face_size = (face_w, face_h)

        # 2. Quality Filter
        t0 = time.perf_counter()
        if face_w < self._config.min_face_size or face_h < self._config.min_face_size:
            timings["quality"] += (time.perf_counter() - t0) * 1000.0
            return FaceInferenceResult(
                bbox=face.bbox,
                det_score=face.det_score,
                face_size=face_size,
                decision=FaceDecision.LOW_QUALITY,
                quality_reason=QualityFailureReason.FACE_TOO_SMALL,
            )

        if face.kps is None:
            timings["quality"] += (time.perf_counter() - t0) * 1000.0
            return FaceInferenceResult(
                bbox=face.bbox,
                det_score=face.det_score,
                face_size=face_size,
                decision=FaceDecision.LOW_QUALITY,
                quality_reason=QualityFailureReason.MISSING_LANDMARKS,
            )

        lap_var = compute_laplacian_variance(image, face.bbox)
        timings["quality"] += (time.perf_counter() - t0) * 1000.0
        if lap_var < self._config.min_laplacian_var:
            return FaceInferenceResult(
                bbox=face.bbox,
                det_score=face.det_score,
                face_size=face_size,
                laplacian_var=lap_var,
                decision=FaceDecision.LOW_QUALITY,
                quality_reason=QualityFailureReason.IMAGE_BLURRY,
            )

        # 3. Liveness Check (MiniFASNet)
        t0 = time.perf_counter()
        liveness_score = self._liveness.predict_liveness(image, face.bbox)
        timings["liveness"] += (time.perf_counter() - t0) * 1000.0
        is_live = liveness_score >= self._config.liveness_threshold
        if not is_live:
            return FaceInferenceResult(
                bbox=face.bbox,
                det_score=face.det_score,
                face_size=face_size,
                laplacian_var=lap_var,
                liveness_score=liveness_score,
                is_live=False,
                decision=FaceDecision.SPOOF,
            )

        # 4. Alignment + 5. Embedding (ArcFace)
        t0 = time.perf_counter()
        raw_embedding = self._extractor.align_and_embed(image, face.kps)
        embedding = l2_normalize(raw_embedding)
        timings["embed"] += (time.perf_counter() - t0) * 1000.0

        # 6. Vector Search (Cosine Similarity)
        t0 = time.perf_counter()
        candidates = self._searcher.search(embedding, limit=1)
        timings["search"] += (time.perf_counter() - t0) * 1000.0

        top_candidate = candidates[0] if candidates else None
        best_similarity = top_candidate.similarity if top_candidate is not None else None
        if (
            top_candidate is not None
            and top_candidate.similarity >= self._config.similarity_threshold
        ):
            return FaceInferenceResult(
                bbox=face.bbox,
                det_score=face.det_score,
                face_size=face_size,
                laplacian_var=lap_var,
                liveness_score=liveness_score,
                is_live=True,
                decision=FaceDecision.MATCHED,
                match=top_candidate,
                best_candidate_similarity=best_similarity,
            )

        return FaceInferenceResult(
            bbox=face.bbox,
            det_score=face.det_score,
            face_size=face_size,
            laplacian_var=lap_var,
            liveness_score=liveness_score,
            is_live=True,
            decision=FaceDecision.UNKNOWN,
            best_candidate_similarity=best_similarity,
        )
