"""PostgreSQL repository for recording and querying attendance_logs."""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Any, Protocol
from uuid import UUID

import psycopg
from pydantic import BaseModel


def _clamp_unit(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class AttendanceRecord(BaseModel):
    """Single row from the PostgreSQL attendance_logs table."""

    id: int
    user_id: UUID
    camera_id: str
    timestamp: datetime
    confidence_score: float
    liveness_score: float
    snapshot_path: str | None = None
    full_name: str | None = None
    external_id: str | None = None
    role: str | None = None


class AttendanceRepository(Protocol):
    """Persistence contract for attendance logs."""

    def record_attendance(
        self,
        *,
        user_id: UUID,
        camera_id: str,
        confidence_score: float,
        liveness_score: float,
        snapshot_path: str | None = None,
    ) -> AttendanceRecord: ...

    def list_recent(
        self,
        *,
        limit: int = 50,
        camera_id: str | None = None,
        user_id: UUID | None = None,
    ) -> list[AttendanceRecord]: ...


class PostgresAttendanceRepository:
    """Writes and reads attendance_logs rows in PostgreSQL with connection reuse."""

    def __init__(self, postgres_dsn: str) -> None:
        self._dsn = postgres_dsn
        self._local = threading.local()
        self._conns: list[psycopg.Connection[Any]] = []
        self._conns_lock = threading.Lock()

    def _get_conn(self) -> psycopg.Connection[Any]:
        conn: psycopg.Connection[Any] | None = getattr(self._local, "conn", None)
        if conn is not None and not conn.closed:
            return conn
        conn = psycopg.connect(self._dsn)
        self._local.conn = conn
        with self._conns_lock:
            self._conns.append(conn)
        return conn

    def _reset_conn(self) -> None:
        conn: psycopg.Connection[Any] | None = getattr(self._local, "conn", None)
        self._local.conn = None
        if conn is not None and not conn.closed:
            conn.close()

    def close(self) -> None:
        """Close all cached PostgreSQL connections."""
        with self._conns_lock:
            conns = list(self._conns)
            self._conns.clear()
        for conn in conns:
            if not conn.closed:
                conn.close()

    def record_attendance(
        self,
        *,
        user_id: UUID,
        camera_id: str,
        confidence_score: float,
        liveness_score: float,
        snapshot_path: str | None = None,
    ) -> AttendanceRecord:
        """Insert one attendance log row and return the persisted record."""
        conf = _clamp_unit(confidence_score)
        live = _clamp_unit(liveness_score)
        try:
            conn = self._get_conn()
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO attendance_logs (
                        user_id, camera_id, confidence_score, liveness_score, snapshot_path
                    )
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING id, user_id, camera_id, timestamp,
                              confidence_score, liveness_score, snapshot_path
                    """,
                    (user_id, camera_id, conf, live, snapshot_path),
                )
                row = cur.fetchone()
                assert row is not None
                conn.commit()
        except psycopg.Error:
            self._reset_conn()
            raise
        return AttendanceRecord(
            id=int(row[0]),
            user_id=row[1],
            camera_id=str(row[2]),
            timestamp=row[3],
            confidence_score=float(row[4]),
            liveness_score=float(row[5]),
            snapshot_path=str(row[6]) if row[6] is not None else None,
        )

    def list_recent(
        self,
        *,
        limit: int = 50,
        camera_id: str | None = None,
        user_id: UUID | None = None,
    ) -> list[AttendanceRecord]:
        """Return recent attendance logs ordered newest-first."""
        clauses: list[str] = []
        params: list[object] = []
        if camera_id is not None:
            clauses.append("a.camera_id = %s")
            params.append(camera_id)
        if user_id is not None:
            clauses.append("a.user_id = %s")
            params.append(user_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        query = f"""
            SELECT a.id, a.user_id, a.camera_id, a.timestamp,
                   a.confidence_score, a.liveness_score, a.snapshot_path,
                   u.full_name, u.external_id, u.role
            FROM attendance_logs a
            LEFT JOIN users u ON u.id = a.user_id
            {where_sql}
            ORDER BY a.timestamp DESC
            LIMIT %s
        """
        try:
            conn = self._get_conn()
            with conn.cursor() as cur:
                cur.execute(query, params)
                rows = cur.fetchall()
            conn.rollback()
        except psycopg.Error:
            self._reset_conn()
            raise
        return [
            AttendanceRecord(
                id=int(row[0]),
                user_id=row[1],
                camera_id=str(row[2]),
                timestamp=row[3],
                confidence_score=float(row[4]),
                liveness_score=float(row[5]),
                snapshot_path=str(row[6]) if row[6] is not None else None,
                full_name=str(row[7]) if row[7] is not None else None,
                external_id=str(row[8]) if row[8] is not None else None,
                role=str(row[9]) if row[9] is not None else None,
            )
            for row in rows
        ]
