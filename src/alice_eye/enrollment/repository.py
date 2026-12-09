"""Hybrid PostgreSQL + Qdrant persistence for enrolled face embeddings."""

from __future__ import annotations

from typing import Protocol
from uuid import UUID, uuid4

import numpy as np
import psycopg
from numpy.typing import NDArray
from qdrant_client import QdrantClient, models

from alice_eye.storage.database import QDRANT_COLLECTION


class EnrollmentRepository(Protocol):
    """Persistence contract for storing enrolled users and normalized embeddings."""

    def save_enrollment(
        self,
        *,
        external_id: str,
        full_name: str,
        role: str,
        id_type: str,
        model_pack: str,
        embedding: NDArray[np.float32],
    ) -> tuple[UUID, UUID]: ...


class HybridEnrollmentRepository:
    """Persists relational metadata + BYTEA backup in PostgreSQL and vectors in Qdrant."""

    def __init__(
        self,
        postgres_dsn: str,
        qdrant_client: QdrantClient,
        collection_name: str = QDRANT_COLLECTION,
    ) -> None:
        self._dsn = postgres_dsn
        self._qdrant = qdrant_client
        self._collection = collection_name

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
        """Upsert user + face embedding into PostgreSQL and Qdrant."""
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        blob = vec.astype("<f4").tobytes()
        qdrant_point_id = uuid4()

        with psycopg.connect(self._dsn) as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO users (external_id, id_type, full_name, role, status)
                VALUES (%s, %s, %s, %s, 'active')
                ON CONFLICT (external_id) DO UPDATE
                    SET full_name = EXCLUDED.full_name,
                        role = EXCLUDED.role,
                        id_type = EXCLUDED.id_type
                RETURNING id
                """,
                (external_id, id_type, full_name, role),
            )
            row = cur.fetchone()
            assert row is not None
            user_id: UUID = row[0]

            cur.execute(
                "SELECT qdrant_point_id FROM face_embeddings WHERE user_id = %s LIMIT 1",
                (user_id,),
            )
            existing = cur.fetchone()
            if existing is not None:
                qdrant_point_id = existing[0]
                cur.execute(
                    """
                    UPDATE face_embeddings
                    SET embedding = %s, model_pack = %s, updated_at = NOW()
                    WHERE user_id = %s
                    """,
                    (blob, model_pack, user_id),
                )
            else:
                cur.execute(
                    """
                    INSERT INTO face_embeddings (user_id, qdrant_point_id, embedding, model_pack)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (user_id, qdrant_point_id, blob, model_pack),
                )
            conn.commit()

        self._qdrant.upsert(
            collection_name=self._collection,
            points=[
                models.PointStruct(
                    id=str(qdrant_point_id),
                    vector=vec.tolist(),
                    payload={
                        "user_id": str(user_id),
                        "external_id": external_id,
                        "full_name": full_name,
                        "role": role,
                        "status": "active",
                        "model_pack": model_pack,
                    },
                )
            ],
        )
        return user_id, qdrant_point_id
