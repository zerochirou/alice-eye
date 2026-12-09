"""MiniFASNetV2 ONNX anti-spoofing (liveness) detector."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
from numpy.typing import NDArray


class LivenessDetector(Protocol):
    """Protocol for predicting face liveness probability in [0.0, 1.0]."""

    def predict_liveness(
        self,
        image: NDArray[np.uint8],
        bbox: tuple[float, float, float, float],
    ) -> float: ...


def crop_for_liveness(
    image: NDArray[np.uint8],
    bbox: tuple[float, float, float, float],
    scale: float = 2.7,
    target_size: tuple[int, int] = (80, 80),
) -> NDArray[np.uint8] | None:
    """Expand face bbox by scale factor, clamp to image bounds, and resize."""
    img_h, img_w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    box_w = x2 - x1
    box_h = y2 - y1
    if box_w <= 0.0 or box_h <= 0.0:
        return None

    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    clamped_scale = min((img_h - 1) / box_h, min((img_w - 1) / box_w, scale))
    if clamped_scale <= 0.0:
        return None

    new_w = box_w * clamped_scale
    new_h = box_h * clamped_scale
    nx1 = max(0, int(cx - new_w / 2.0))
    ny1 = max(0, int(cy - new_h / 2.0))
    nx2 = min(img_w - 1, int(cx + new_w / 2.0))
    ny2 = min(img_h - 1, int(cy + new_h / 2.0))
    if nx2 <= nx1 or ny2 <= ny1:
        return None

    crop = image[ny1 : ny2 + 1, nx1 : nx2 + 1]
    resized = cv2.resize(crop, target_size)
    return np.asarray(resized, dtype=np.uint8)


class MiniFASNetDetector:
    """ONNXRuntime wrapper for Silent-Face-Anti-Spoofing MiniFASNetV2."""

    # MiniFASNetV2 outputs 3 logits: [spoof_print, real, spoof_replay].
    _REAL_CLASS_INDEX = 1

    def __init__(
        self,
        model_path: Path = Path("models/antispoof/minifasnet_v2.onnx"),
        crop_scale: float = 2.7,
        providers: list[str] | None = None,
        sess_options: Any | None = None,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"MiniFASNet model not found at {model_path}")
        self._crop_scale = crop_scale
        active_providers = providers or ["CPUExecutionProvider"]
        self._session: Any = ort.InferenceSession(
            str(model_path),
            sess_options=sess_options,
            providers=active_providers,
        )
        self._input_name: str = self._session.get_inputs()[0].name
        self._output_name: str = self._session.get_outputs()[0].name

    def predict_liveness(
        self,
        image: NDArray[np.uint8],
        bbox: tuple[float, float, float, float],
    ) -> float:
        """Return the softmax probability that the face is live (real)."""
        patch = crop_for_liveness(image, bbox, scale=self._crop_scale, target_size=(80, 80))
        if patch is None:
            return 0.0

        blob = patch.transpose(2, 0, 1).astype(np.float32)[np.newaxis, ...]
        logits = np.asarray(
            self._session.run([self._output_name], {self._input_name: blob})[0][0],
            dtype=np.float32,
        )
        shifted = logits - np.max(logits)
        exp_logits = np.exp(shifted)
        probs = exp_logits / np.sum(exp_logits)
        return float(probs[self._REAL_CLASS_INDEX])
