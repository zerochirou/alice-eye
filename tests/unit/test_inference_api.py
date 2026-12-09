"""Unit tests for FastAPI face verification and attendance logging endpoints."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID, uuid4

import cv2
import numpy as np
from fastapi.testclient import TestClient
from numpy.typing import NDArray

from alice_eye.api.inference_app import create_inference_app
from alice_eye.enrollment.extractor import DetectedFace
from alice_eye.enrollment.repository import EnrolledUserRecord
from alice_eye.inference import FaceMatch, InferenceConfig, InferencePipeline
from alice_eye.storage.attendance import AttendanceRecord


class FakeAttendanceRepo:
    """In-memory AttendanceRepository for API tests."""

    def __init__(self) -> None:
        self.records: list[AttendanceRecord] = []

    def record_attendance(
        self,
        *,
        user_id: UUID,
        camera_id: str,
        confidence_score: float,
        liveness_score: float,
        snapshot_path: str | None = None,
    ) -> AttendanceRecord:
        rec = AttendanceRecord(
            id=len(self.records) + 1,
            user_id=user_id,
            camera_id=camera_id,
            timestamp=datetime.now(tz=UTC),
            confidence_score=confidence_score,
            liveness_score=liveness_score,
            snapshot_path=snapshot_path,
        )
        self.records.insert(0, rec)
        return rec

    def list_recent(
        self,
        *,
        limit: int = 50,
        camera_id: str | None = None,
        user_id: UUID | None = None,
    ) -> list[AttendanceRecord]:
        filtered = self.records
        if camera_id is not None:
            filtered = [r for r in filtered if r.camera_id == camera_id]
        if user_id is not None:
            filtered = [r for r in filtered if r.user_id == user_id]
        return filtered[:limit]


class FakeExtractor:
    def __init__(self, faces: list[DetectedFace]) -> None:
        self._faces = faces

    @property
    def model_pack(self) -> str:
        return "buffalo_l"

    def detect(self, image: NDArray[np.uint8]) -> list[DetectedFace]:
        return list(self._faces)

    def align_and_embed(
        self, image: NDArray[np.uint8], kps: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        return np.ones(512, dtype=np.float32) / np.sqrt(512.0)


class FakeLiveness:
    def __init__(self, score: float) -> None:
        self._score = score

    def predict_liveness(
        self, image: NDArray[np.uint8], bbox: tuple[float, float, float, float]
    ) -> float:
        return self._score


class FakeSearcher:
    def __init__(self, matches: list[FaceMatch]) -> None:
        self._matches = matches

    def search(self, embedding: NDArray[np.float32], *, limit: int = 1) -> list[FaceMatch]:
        return list(self._matches[:limit])


def _encode_sharp_jpeg() -> bytes:
    rng = np.random.default_rng(7)
    img = rng.integers(0, 255, size=(320, 320, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return bytes(buf.tobytes())


def _sample_face() -> DetectedFace:
    kps = np.array(
        [[100.0, 100.0], [180.0, 100.0], [140.0, 140.0], [110.0, 180.0], [170.0, 180.0]],
        dtype=np.float32,
    )
    return DetectedFace(bbox=(60.0, 60.0, 220.0, 220.0), kps=kps, det_score=0.95)


def test_verify_records_attendance_on_match_and_lists_logs() -> None:
    uid = uuid4()
    repo = FakeAttendanceRepo()
    pipeline = InferencePipeline(
        extractor=FakeExtractor([_sample_face()]),
        liveness=FakeLiveness(0.98),
        searcher=FakeSearcher(
            [
                FaceMatch(
                    user_id=uid,
                    external_id="azzam",
                    full_name="Azzam",
                    role="employee",
                    similarity=0.85,
                )
            ]
        ),
        config=InferenceConfig(similarity_threshold=0.50, liveness_threshold=0.85),
    )
    client = TestClient(create_inference_app(pipeline=pipeline, attendance_repo=repo))

    assert client.get("/healthz").json() == {"status": "ok"}

    resp = client.post(
        "/api/v1/verify",
        files={"file": ("frame.jpg", _encode_sharp_jpeg(), "image/jpeg")},
        data={"camera_id": "lobby-cam-01", "record_attendance": "true"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["camera_id"] == "lobby-cam-01"
    assert body["faces_detected"] == 1
    assert body["matched_count"] == 1
    assert body["attendance_recorded"] == 1
    assert body["faces"][0]["decision"] == "matched"
    assert body["faces"][0]["attendance_log_id"] == 1
    assert body["faces"][0]["match"]["external_id"] == "azzam"

    logs_resp = client.get("/api/v1/attendance", params={"camera_id": "lobby-cam-01"})
    assert logs_resp.status_code == 200
    logs_body = logs_resp.json()
    assert logs_body["count"] == 1
    assert logs_body["records"][0]["user_id"] == str(uid)


def test_verify_skips_attendance_when_disabled_or_spoof() -> None:
    uid = uuid4()
    repo = FakeAttendanceRepo()
    pipeline = InferencePipeline(
        extractor=FakeExtractor([_sample_face()]),
        liveness=FakeLiveness(0.98),
        searcher=FakeSearcher(
            [FaceMatch(user_id=uid, external_id="azzam", full_name="Azzam", similarity=0.85)]
        ),
        config=InferenceConfig(similarity_threshold=0.50, liveness_threshold=0.85),
    )
    client = TestClient(create_inference_app(pipeline=pipeline, attendance_repo=repo))

    resp = client.post(
        "/api/v1/verify",
        files={"file": ("frame.jpg", _encode_sharp_jpeg(), "image/jpeg")},
        data={"camera_id": "lobby-cam-01", "record_attendance": "false"},
    )
    assert resp.status_code == 200
    assert resp.json()["matched_count"] == 1
    assert resp.json()["attendance_recorded"] == 0
    assert len(repo.records) == 0

    spoof_pipeline = InferencePipeline(
        extractor=FakeExtractor([_sample_face()]),
        liveness=FakeLiveness(0.30),
        searcher=FakeSearcher([]),
        config=InferenceConfig(similarity_threshold=0.50, liveness_threshold=0.85),
    )
    spoof_client = TestClient(create_inference_app(pipeline=spoof_pipeline, attendance_repo=repo))
    spoof_resp = spoof_client.post(
        "/api/v1/verify",
        files={"file": ("frame.jpg", _encode_sharp_jpeg(), "image/jpeg")},
    )
    assert spoof_resp.status_code == 200
    assert spoof_resp.json()["faces"][0]["decision"] == "spoof"
    assert spoof_resp.json()["attendance_recorded"] == 0
    assert len(repo.records) == 0


def test_verify_rejects_invalid_image_bytes() -> None:
    repo = FakeAttendanceRepo()
    pipeline = InferencePipeline(
        extractor=FakeExtractor([]),
        liveness=FakeLiveness(0.99),
        searcher=FakeSearcher([]),
    )
    client = TestClient(create_inference_app(pipeline=pipeline, attendance_repo=repo))

    bad_resp = client.post(
        "/api/v1/verify",
        files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")},
    )
    assert bad_resp.status_code == 400


class FakeEnrollmentRepo:
    """In-memory enrollment and user directory repository for API tests."""

    def __init__(self) -> None:
        self.users: list[EnrolledUserRecord] = []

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
        assert embedding.shape == (512,)
        uid = uuid4()
        pid = uuid4()
        self.users.insert(
            0,
            EnrolledUserRecord(
                id=uid,
                external_id=external_id,
                id_type=id_type,
                full_name=full_name,
                role=role,
                status="active",
                model_pack=model_pack,
                created_at=datetime.now(tz=UTC),
            ),
        )
        return uid, pid

    def list_users(self, *, limit: int = 200) -> list[EnrolledUserRecord]:
        return self.users[:limit]


def test_web_console_and_status_endpoints() -> None:
    pipeline = InferencePipeline(
        extractor=FakeExtractor([]),
        liveness=FakeLiveness(0.99),
        searcher=FakeSearcher([]),
    )
    client = TestClient(create_inference_app(pipeline=pipeline))

    html_resp = client.get("/")
    assert html_resp.status_code == 200
    assert "alice-eye" in html_resp.text

    css_resp = client.get("/static/app.css")
    assert css_resp.status_code == 200

    js_resp = client.get("/static/app.js")
    assert js_resp.status_code == 200

    status_resp = client.get("/api/v1/status")
    assert status_resp.status_code == 200
    status_body = status_resp.json()
    assert status_body["status"] == "ok"
    assert status_body["attendance_enabled"] is False
    assert status_body["enrollment_enabled"] is False


def test_enroll_and_list_users_endpoints() -> None:
    enroll_repo = FakeEnrollmentRepo()
    pipeline = InferencePipeline(
        extractor=FakeExtractor([_sample_face()]),
        liveness=FakeLiveness(0.99),
        searcher=FakeSearcher([]),
    )
    client = TestClient(
        create_inference_app(
            pipeline=pipeline,
            enrollment_repo=enroll_repo,
            user_directory_repo=enroll_repo,
        )
    )

    enroll_resp = client.post(
        "/api/v1/enroll",
        files={"file": ("face.jpg", _encode_sharp_jpeg(), "image/jpeg")},
        data={
            "external_id": "EMP-900",
            "full_name": "Siti Aminah",
            "role": "ops",
            "id_type": "employee",
        },
    )
    assert enroll_resp.status_code == 200
    body = enroll_resp.json()
    assert body["external_id"] == "EMP-900"
    assert body["full_name"] == "Siti Aminah"
    assert body["model_pack"] == "buffalo_l"

    users_resp = client.get("/api/v1/users")
    assert users_resp.status_code == 200
    users_body = users_resp.json()
    assert users_body["count"] == 1
    assert users_body["users"][0]["external_id"] == "EMP-900"


def test_enroll_rejects_image_without_face() -> None:
    enroll_repo = FakeEnrollmentRepo()
    pipeline = InferencePipeline(
        extractor=FakeExtractor([]),
        liveness=FakeLiveness(0.99),
        searcher=FakeSearcher([]),
    )
    client = TestClient(
        create_inference_app(
            pipeline=pipeline,
            enrollment_repo=enroll_repo,
            user_directory_repo=enroll_repo,
        )
    )

    resp = client.post(
        "/api/v1/enroll",
        files={"file": ("empty.jpg", _encode_sharp_jpeg(), "image/jpeg")},
        data={"external_id": "EMP-901", "full_name": "No Face"},
    )
    assert resp.status_code == 422
