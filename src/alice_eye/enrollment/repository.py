"""Hybrid PostgreSQL + Qdrant persistence for enrolled face embeddings."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol
from uuid import UUID, uuid4

import numpy as np
import psycopg
from numpy.typing import NDArray
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from alice_eye.storage.database import QDRANT_COLLECTION


class EnrolledUserRecord(BaseModel):
    """Summary of an enrolled user stored in PostgreSQL."""

    id: UUID
    external_id: str
    id_type: str
    full_name: str
    role: str
    status: str
    model_pack: str | None = None
    created_at: datetime


class UserDirectoryRepository(Protocol):
    """Read-only contract for listing enrolled users."""

    def list_users(self, *, limit: int = 200) -> list[EnrolledUserRecord]: ...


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

    def list_users(self, *, limit: int = 200) -> list[EnrolledUserRecord]:
        """Return enrolled users ordered newest-first with their active model pack."""
        query = """
            SELECT u.id, u.external_id, u.id_type, u.full_name, u.role, u.status,
                   fe.model_pack, u.created_at
            FROM users u
            LEFT JOIN LATERAL (
                SELECT model_pack
                FROM face_embeddings
                WHERE user_id = u.id
                ORDER BY updated_at DESC
                LIMIT 1
            ) fe ON TRUE
            ORDER BY u.created_at DESC
            LIMIT %s
        """
        with psycopg.connect(self._dsn) as conn, conn.cursor() as cur:
            cur.execute(query, (limit,))
            rows = cur.fetchall()
        return [
            EnrolledUserRecord(
                id=row[0],
                external_id=str(row[1]),
                id_type=str(row[2]),
                full_name=str(row[3]),
                role=str(row[4]),
                status=str(row[5]),
                model_pack=str(row[6]) if row[6] is not None else None,
                created_at=row[7],
            )
            for row in rows
        ]
