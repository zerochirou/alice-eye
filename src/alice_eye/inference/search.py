"""Cosine similarity vector search against Qdrant."""

from __future__ import annotations

from typing import Any, Protocol
from uuid import UUID

import numpy as np
from numpy.typing import NDArray
from qdrant_client import QdrantClient

from alice_eye.inference.models import FaceMatch
from alice_eye.storage.database import QDRANT_COLLECTION


class VectorSearcher(Protocol):
    """Protocol for nearest-neighbor cosine similarity search."""

    def search(self, embedding: NDArray[np.float32], *, limit: int = 1) -> list[FaceMatch]: ...


class QdrantVectorSearcher:
    """Queries Qdrant's cosine-distance face_embeddings collection."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str = QDRANT_COLLECTION,
    ) -> None:
        self._client = client
        self._collection = collection_name

    def search(self, embedding: NDArray[np.float32], *, limit: int = 1) -> list[FaceMatch]:
        """Return top-k face matches ordered by descending cosine similarity."""
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        response = self._client.query_points(
            collection_name=self._collection,
            query=vec.tolist(),
            limit=limit,
            with_payload=True,
        )
        matches: list[FaceMatch] = []
        for point in response.points:
            payload: dict[str, Any] = dict(point.payload or {})
            raw_user_id = payload.get("user_id")
            user_id = UUID(str(raw_user_id)) if raw_user_id is not None else None
            matches.append(
                FaceMatch(
                    user_id=user_id,
                    external_id=str(payload.get("external_id", "")),
                    full_name=str(payload.get("full_name", "")),
                    role=str(payload["role"]) if payload.get("role") is not None else None,
                    similarity=float(point.score),
                )
            )
        return matches
