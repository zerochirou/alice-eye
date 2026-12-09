"""Cosine similarity vector search against Qdrant with optional in-memory NumPy cache."""

from __future__ import annotations

import threading
import time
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


def _payload_to_match(payload: dict[str, Any], similarity: float) -> FaceMatch:
    raw_user_id = payload.get("user_id")
    user_id = UUID(str(raw_user_id)) if raw_user_id is not None else None
    return FaceMatch(
        user_id=user_id,
        external_id=str(payload.get("external_id", "")),
        full_name=str(payload.get("full_name", "")),
        role=str(payload["role"]) if payload.get("role") is not None else None,
        similarity=float(similarity),
    )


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
        return [
            _payload_to_match(dict(point.payload or {}), float(point.score))
            for point in response.points
        ]


class CachedVectorSearcher:
    """In-memory L2-normalized NumPy vector cache backed by Qdrant."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str = QDRANT_COLLECTION,
        *,
        refresh_interval_s: float = 30.0,
    ) -> None:
        self._client = client
        self._collection = collection_name
        self._refresh_interval_s = max(0.0, refresh_interval_s)
        self._fallback = QdrantVectorSearcher(client=client, collection_name=collection_name)
        self._lock = threading.Lock()
        self._matrix: NDArray[np.float32] | None = None
        self._payloads: list[dict[str, Any]] = []
        self._loaded_at: float = 0.0

    def refresh(self) -> int:
        """Reload all vectors and payloads from Qdrant into RAM."""
        vectors: list[NDArray[np.float32]] = []
        payloads: list[dict[str, Any]] = []
        offset: Any = None

        while True:
            points, next_offset = self._client.scroll(
                collection_name=self._collection,
                limit=500,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            for point in points:
                raw_vec = point.vector
                if raw_vec is None:
                    continue
                if isinstance(raw_vec, dict):
                    first = next(iter(raw_vec.values()), None)
                    if first is None:
                        continue
                    arr = np.asarray(first, dtype=np.float32).reshape(-1)
                else:
                    arr = np.asarray(raw_vec, dtype=np.float32).reshape(-1)
                norm = float(np.linalg.norm(arr))
                if norm <= 1e-12:
                    continue
                vectors.append((arr / norm).astype(np.float32))
                payloads.append(dict(point.payload or {}))

            if next_offset is None:
                break
            offset = next_offset

        matrix = (
            np.ascontiguousarray(np.vstack(vectors), dtype=np.float32)
            if vectors
            else np.empty((0, 0), dtype=np.float32)
        )
        with self._lock:
            self._matrix = matrix
            self._payloads = payloads
            self._loaded_at = time.monotonic()
        return len(payloads)

    def _ensure_loaded(self) -> tuple[NDArray[np.float32] | None, list[dict[str, Any]]]:
        now = time.monotonic()
        with self._lock:
            stale = (
                self._matrix is None
                or (
                    self._refresh_interval_s > 0.0
                    and (now - self._loaded_at) >= self._refresh_interval_s
                )
            )
            if not stale:
                return self._matrix, self._payloads

        self.refresh()
        with self._lock:
            return self._matrix, self._payloads

    def search(self, embedding: NDArray[np.float32], *, limit: int = 1) -> list[FaceMatch]:
        """Return top-k matches using vectorized cosine dot-product in RAM."""
        if self._refresh_interval_s == 0.0:
            return self._fallback.search(embedding, limit=limit)

        try:
            matrix, payloads = self._ensure_loaded()
        except Exception:
            return self._fallback.search(embedding, limit=limit)

        if matrix is None or matrix.size == 0 or not payloads:
            return []

        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12:
            return []
        query = (vec / norm).astype(np.float32)

        scores = matrix @ query
        k = min(max(1, limit), scores.shape[0])
        if k == 1:
            idx = int(np.argmax(scores))
            return [_payload_to_match(payloads[idx], float(scores[idx]))]

        top_indices = np.argpartition(scores, -k)[-k:]
        ordered = top_indices[np.argsort(scores[top_indices])[::-1]]
        return [_payload_to_match(payloads[int(i)], float(scores[int(i)])) for i in ordered]
