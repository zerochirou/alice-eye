"""Smoke-test InsightFace (buffalo_s / buffalo_l) and MiniFASNetV2 ONNX inference."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis


def make_synthetic_face_image(width: int = 640, height: int = 480) -> np.ndarray:
    """Create a blank BGR image for pipeline smoke testing."""
    return np.zeros((height, width, 3), dtype=np.uint8)


def test_insightface(pack: str, models_dir: Path, image: np.ndarray) -> None:
    """Load InsightFace pack and run detection/embedding inference."""
    insightface_dir = models_dir / "insightface"
    providers = ["CPUExecutionProvider"]
    app = FaceAnalysis(name=pack, root=str(insightface_dir), providers=providers)
    app.prepare(ctx_id=-1, det_size=(640, 640))

    t0 = time.perf_counter()
    faces = app.get(image)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    print(f"[InsightFace:{pack}] Inference OK in {elapsed_ms:.1f} ms | faces detected: {len(faces)}")
    for idx, face in enumerate(faces):
        emb_shape = face.embedding.shape if face.embedding is not None else None
        print(f"  - Face #{idx}: bbox={face.bbox.astype(int).tolist()}, det_score={face.det_score:.3f}, emb={emb_shape}")


def test_minifasnet(models_dir: Path, image: np.ndarray) -> None:
    """Load MiniFASNetV2 ONNX and run anti-spoofing inference."""
    model_path = models_dir / "antispoof" / "minifasnet_v2.onnx"
    if not model_path.exists():
        raise FileNotFoundError(f"MiniFASNet model not found at {model_path}")

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]
    print(f"[MiniFASNet] Input: {input_meta.name} {input_meta.shape} | Output: {output_meta.name} {output_meta.shape}")

    # Resize to 80x80 RGB/BGR NCHW float32
    resized = cv2.resize(image, (80, 80))
    blob = resized.transpose(2, 0, 1).astype(np.float32)[np.newaxis, ...]

    t0 = time.perf_counter()
    outputs = session.run([output_meta.name], {input_meta.name: blob})
    elapsed_ms = (time.perf_counter() - t0) * 1000
    logits = outputs[0][0]
    exp_logits = np.exp(logits - np.max(logits))
    probs = exp_logits / np.sum(exp_logits)
    print(f"[MiniFASNet] Inference OK in {elapsed_ms:.1f} ms | probs={probs.round(4).tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test downloaded InsightFace and MiniFASNet models.")
    parser.add_argument(
        "--pack",
        choices=["buffalo_s", "buffalo_l"],
        default="buffalo_s",
        help="InsightFace model pack to test.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Root directory for downloaded models.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional path to a test image. Uses a synthetic image if omitted.",
    )
    args = parser.parse_args()

    if args.image is not None:
        image = cv2.imread(str(args.image))
        if image is None:
            raise ValueError(f"Could not read image: {args.image}")
    else:
        image = make_synthetic_face_image()

    test_insightface(args.pack, args.models_dir, image)
    test_minifasnet(args.models_dir, image)


if __name__ == "__main__":
    main()
