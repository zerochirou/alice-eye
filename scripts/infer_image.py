"""CLI script to run the 6-stage face inference pipeline on an image."""

from __future__ import annotations

import argparse
from pathlib import Path

from qdrant_client import QdrantClient

from alice_eye.enrollment.extractor import InsightFaceExtractor
from alice_eye.inference import (
    InferenceConfig,
    InferencePipeline,
    MiniFASNetDetector,
    QdrantVectorSearcher,
    resolve_onnx_providers,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run SCRFD -> Quality -> MiniFASNet -> ArcFace -> Qdrant inference."
    )
    parser.add_argument("image", type=Path, help="Path to the input image.")
    parser.add_argument(
        "--pack",
        choices=["buffalo_s", "buffalo_l"],
        default="buffalo_s",
        help="InsightFace model pack.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Directory containing downloaded models.",
    )
    parser.add_argument(
        "--qdrant-url",
        default=None,
        help="Optional Qdrant URL override (defaults to QDRANT_URL / .env).",
    )
    parser.add_argument(
        "--providers",
        default=None,
        help="ONNX provider preset/list (auto, cpu, coreml, cuda, tensorrt).",
    )
    args = parser.parse_args()

    config = InferenceConfig()
    if args.qdrant_url is not None:
        config = config.model_copy(update={"qdrant_url": args.qdrant_url})
    if args.providers is not None:
        config = config.model_copy(update={"onnx_providers": args.providers})

    providers = resolve_onnx_providers(config.onnx_providers)
    extractor = InsightFaceExtractor(
        pack=args.pack,
        models_dir=args.models_dir,
        providers=providers,
    )
    liveness = MiniFASNetDetector(
        model_path=args.models_dir / "antispoof" / "minifasnet_v2.onnx",
        crop_scale=config.liveness_crop_scale,
        providers=providers,
    )
    qdrant = QdrantClient(url=config.qdrant_url)
    searcher = QdrantVectorSearcher(client=qdrant, collection_name=config.qdrant_collection)

    pipeline = InferencePipeline(
        extractor=extractor,
        liveness=liveness,
        searcher=searcher,
        config=config,
    )
    result = pipeline.infer_file(args.image)

    print(
        f"Thresholds: similarity>={config.similarity_threshold:.2f}, "
        f"liveness>={config.liveness_threshold:.2f}, "
        f"min_face={config.min_face_size}px, "
        f"min_lap={config.min_laplacian_var:.1f}"
    )
    print(f"Faces detected: {len(result.faces)} | Timings (ms): {result.timings_ms}")
    for idx, face in enumerate(result.faces):
        parts = [
            f"decision={face.decision.value}",
            f"size={face.face_size[0]}x{face.face_size[1]}",
            f"det={face.det_score:.3f}",
        ]
        if face.laplacian_var is not None:
            parts.append(f"lap={face.laplacian_var:.1f}")
        if face.liveness_score is not None:
            parts.append(f"live={face.liveness_score:.3f}")
        if face.quality_reason is not None:
            parts.append(f"reason={face.quality_reason.value}")
        if face.match is not None:
            parts.append(
                f"match={face.match.full_name} ({face.match.external_id}) "
                f"sim={face.match.similarity:.4f}"
            )
        elif face.best_candidate_similarity is not None:
            parts.append(f"best_sim={face.best_candidate_similarity:.4f}")
        print(f"  Face #{idx}: " + ", ".join(parts))


if __name__ == "__main__":
    main()
