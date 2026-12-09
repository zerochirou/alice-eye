"""CLI script for batch face enrollment from a persons/<name>/images folder structure."""

from __future__ import annotations

import argparse
from pathlib import Path

from qdrant_client import QdrantClient

from alice_eye.enrollment import (
    EnrollmentService,
    HybridEnrollmentRepository,
    InsightFaceExtractor,
    QualityConfig,
)
from alice_eye.storage.database import init_postgres_schema, init_qdrant_collection


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scan persons/<person_id>/ folders, validate face quality, and enroll."
    )
    parser.add_argument(
        "persons_dir",
        type=Path,
        help="Root directory containing one subfolder per person (e.g. persons/john/).",
    )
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
        "--min-face-size",
        type=int,
        default=80,
        help="Minimum bounding-box width/height in pixels (default: 80).",
    )
    parser.add_argument(
        "--min-laplacian-var",
        type=float,
        default=50.0,
        help="Minimum Laplacian variance for sharpness check (default: 50.0).",
    )
    parser.add_argument(
        "--postgres-dsn",
        default="postgresql://alice:alice_secret@localhost:5432/alice_eye",
        help="PostgreSQL connection DSN.",
    )
    parser.add_argument(
        "--qdrant-url",
        default="http://localhost:6333",
        help="Qdrant HTTP URL.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and compute embeddings without writing to PostgreSQL or Qdrant.",
    )
    args = parser.parse_args()

    extractor = InsightFaceExtractor(pack=args.pack, models_dir=args.models_dir)
    repository: HybridEnrollmentRepository | None = None
    if not args.dry_run:
        init_postgres_schema(args.postgres_dsn)
        qdrant = QdrantClient(url=args.qdrant_url)
        init_qdrant_collection(qdrant)
        repository = HybridEnrollmentRepository(
            postgres_dsn=args.postgres_dsn,
            qdrant_client=qdrant,
        )

    service = EnrollmentService(
        extractor=extractor,
        repository=repository,
        quality=QualityConfig(
            min_face_size=args.min_face_size,
            min_laplacian_var=args.min_laplacian_var,
        ),
    )

    results = service.enroll_root_folder(args.persons_dir)
    for res in results:
        status = "ENROLLED" if res.enrolled else "SKIPPED"
        print(
            f"[{status}] {res.external_id} ({res.full_name}): "
            f"accepted={res.accepted_count}, rejected={res.rejected_count}"
        )
        for ev in res.evaluations:
            if not ev.accepted:
                details: list[str] = []
                if ev.laplacian_var is not None:
                    details.append(f"lap_var={ev.laplacian_var:.1f}")
                if ev.face_size is not None:
                    details.append(f"size={ev.face_size[0]}x{ev.face_size[1]}")
                suffix = f" ({', '.join(details)})" if details else ""
                print(f"  - REJECTED {ev.path.name}: {ev.reason}{suffix}")


if __name__ == "__main__":
    main()
