-- Hybrid Relational + Vector Schema for alice-eye
-- PostgreSQL stores relational records and binary embedding backups (BYTEA).
-- Qdrant stores 512-dim float32 vectors for high-speed cosine similarity search.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    external_id TEXT NOT NULL UNIQUE, -- employee_id or student_id
    id_type TEXT NOT NULL DEFAULT 'employee' CHECK (id_type IN ('employee', 'student', 'visitor')),
    full_name TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'member',
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'inactive', 'suspended')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS face_embeddings (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    qdrant_point_id UUID NOT NULL UNIQUE,
    embedding BYTEA NOT NULL, -- 512-dim float32 little-endian binary blob (2048 bytes)
    model_pack TEXT NOT NULL DEFAULT 'buffalo_s',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS attendance_logs (
    id BIGSERIAL PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    camera_id TEXT NOT NULL,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    confidence_score REAL NOT NULL CHECK (confidence_score >= 0.0 AND confidence_score <= 1.0),
    liveness_score REAL NOT NULL CHECK (liveness_score >= 0.0 AND liveness_score <= 1.0),
    snapshot_path TEXT
);

CREATE INDEX IF NOT EXISTS idx_users_external_id ON users (external_id);
CREATE INDEX IF NOT EXISTS idx_face_embeddings_user_id ON face_embeddings (user_id);
CREATE INDEX IF NOT EXISTS idx_attendance_logs_user_ts ON attendance_logs (user_id, timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_attendance_logs_camera_ts ON attendance_logs (camera_id, timestamp DESC);
