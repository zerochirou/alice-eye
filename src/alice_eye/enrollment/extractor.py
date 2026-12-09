"""Face detection, 112x112 alignment, and 512-dim embedding extraction."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from insightface.app import FaceAnalysis  # type: ignore[import-untyped]
from insightface.utils import face_align  # type: ignore[import-untyped]
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class DetectedFace:
    """Minimal face detection output needed for quality checks and alignment."""

    bbox: tuple[float, float, float, float]
    kps: NDArray[np.float32] | None
    det_score: float


class FaceExtractor(Protocol):
    """Protocol for face detection, alignment, and 512-dim embedding extraction."""

    @property
    def model_pack(self) -> str: ...

    def detect(self, image: NDArray[np.uint8]) -> list[DetectedFace]: ...

    def align_and_embed(
        self, image: NDArray[np.uint8], kps: NDArray[np.float32]
    ) -> NDArray[np.float32]: ...


class InsightFaceExtractor:
    """InsightFace-backed detector, 112x112 aligner, and 512-dim ArcFace extractor."""

    def __init__(
        self,
        pack: Literal["buffalo_s", "buffalo_l"] = "buffalo_s",
        models_dir: Path = Path("models"),
        det_size: tuple[int, int] = (640, 640),
        providers: list[str] | None = None,
        sess_options: Any | None = None,
    ) -> None:
        self._pack = pack
        insightface_root = models_dir / "insightface"
        active_providers = providers or ["CPUExecutionProvider"]
        kwargs: dict[str, Any] = {}
        if sess_options is not None:
            kwargs["sess_options"] = sess_options
        self._app: Any = FaceAnalysis(
            name=pack,
            root=str(insightface_root),
            providers=active_providers,
            **kwargs,
        )
        self._app.prepare(ctx_id=-1, det_size=det_size)
        self._rec_model: Any = self._app.models["recognition"]

    @property
    def model_pack(self) -> str:
        return self._pack

    def detect(self, image: NDArray[np.uint8]) -> list[DetectedFace]:
        """Detect faces in a BGR image."""
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=".*`estimate` is deprecated.*",
                category=FutureWarning,
            )
            raw_faces = self._app.get(image)
        results: list[DetectedFace] = []
        for face in raw_faces:
            x1, y1, x2, y2 = (float(v) for v in face.bbox[:4])
            kps = np.asarray(face.kps, dtype=np.float32) if face.kps is not None else None
            results.append(
                DetectedFace(
                    bbox=(x1, y1, x2, y2),
                    kps=kps,
                    det_score=float(face.det_score),
                )
            )
        return results

    def align_and_embed(
        self, image: NDArray[np.uint8], kps: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """Align face to 112x112 pixels and extract a 512-dim float32 embedding."""
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=".*`estimate` is deprecated.*",
                category=FutureWarning,
            )
            aligned = face_align.norm_crop(image, landmark=kps, image_size=112, mode="arcface")
        feat = self._rec_model.get_feat(aligned)
        return np.asarray(feat, dtype=np.float32).reshape(-1)
