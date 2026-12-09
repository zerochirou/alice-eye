"""Hybrid PostgreSQL + Qdrant schema initialization helpers."""

from __future__ import annotations

from pathlib import Path

import psycopg
from qdrant_client import QdrantClient, models

EMBEDDING_DIM = 512
QDRANT_COLLECTION = "face_embeddings"
SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def init_postgres_schema(dsn: str, schema_path: Path = SCHEMA_PATH) -> None:
    """Execute the PostgreSQL relational schema DDL."""
    sql = schema_path.read_text(encoding="utf-8")
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(sql)


def init_qdrant_collection(
    client: QdrantClient,
    collection_name: str = QDRANT_COLLECTION,
    vector_size: int = EMBEDDING_DIM,
) -> None:
    """Ensure the Qdrant vector collection exists with 512-dim cosine distance."""
    if client.collection_exists(collection_name):
        return
    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE,
        ),
    )
