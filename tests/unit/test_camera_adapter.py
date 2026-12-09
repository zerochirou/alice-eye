"""Unit tests for AttendanceCooldown and multi-stream CameraInferenceAdapter."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID, uuid4

import numpy as np
import pytest
from numpy.typing import NDArray

from alice_eye.adapters.base import AdapterRegistry
from alice_eye.adapters.camera import CameraInferenceAdapter
from alice_eye.config.settings import Settings
from alice_eye.core.models import InstrumentKind, InstrumentSpec
from alice_eye.enrollment.extractor import DetectedFace
from alice_eye.inference import AttendanceCooldown, FaceMatch, InferenceConfig, InferencePipeline
from alice_eye.runtime import SurveillanceRuntime
from alice_eye.storage.attendance import AttendanceRecord


class FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class FakeFrameGrabber:
    def __init__(self, frame: NDArray[np.uint8]) -> None:
        self._frame = frame
        self.released = False

    def grab_frame(self, endpoint: str) -> NDArray[np.uint8]:
        return self._frame

    def release(self, endpoint: str | None = None) -> None:
        self.released = True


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


class FakeAttendanceRepo:
    def __init__(self, *, fail: bool = False) -> None:
        self.records: list[AttendanceRecord] = []
        self._fail = fail

    def record_attendance(
        self,
        *,
        user_id: UUID,
        camera_id: str,
        confidence_score: float,
        liveness_score: float,
        snapshot_path: str | None = None,
    ) -> AttendanceRecord:
        if self._fail:
            raise RuntimeError("db unavailable")
        rec = AttendanceRecord(
            id=len(self.records) + 1,
            user_id=user_id,
            camera_id=camera_id,
            timestamp=datetime.now(tz=UTC),
            confidence_score=confidence_score,
            liveness_score=liveness_score,
            snapshot_path=snapshot_path,
        )
        self.records.append(rec)
        return rec

    def list_recent(
        self,
        *,
        limit: int = 50,
        camera_id: str | None = None,
        user_id: UUID | None = None,
    ) -> list[AttendanceRecord]:
        return list(self.records[:limit])


def _sharp_frame() -> NDArray[np.uint8]:
    rng = np.random.default_rng(123)
    return np.asarray(rng.integers(0, 255, size=(320, 320, 3), dtype=np.uint8), dtype=np.uint8)


def _sample_face() -> DetectedFace:
    kps = np.array(
        [[100.0, 100.0], [180.0, 100.0], [140.0, 140.0], [110.0, 180.0], [170.0, 180.0]],
        dtype=np.float32,
    )
    return DetectedFace(bbox=(60.0, 60.0, 220.0, 220.0), kps=kps, det_score=0.95)


def test_attendance_cooldown_window_and_scope() -> None:
    clock = FakeClock(100.0)
    uid = uuid4()

    cd = AttendanceCooldown(cooldown_seconds=60.0, per_camera=True, clock=clock)
    assert cd.try_acquire(uid, "cam-01") is True
    assert cd.try_acquire(uid, "cam-01") is False
    assert cd.try_acquire(uid, "cam-02") is True

    clock.now = 159.9
    assert cd.try_acquire(uid, "cam-01") is False
    clock.now = 160.0
    assert cd.try_acquire(uid, "cam-01") is True

    cd.release(uid, "cam-01")
    assert cd.try_acquire(uid, "cam-01") is True

    global_cd = AttendanceCooldown(cooldown_seconds=60.0, per_camera=False, clock=clock)
    assert global_cd.try_acquire(uid, "cam-01") is True
    assert global_cd.try_acquire(uid, "cam-02") is False


async def test_camera_adapter_deduplicates_and_releases_on_db_error() -> None:
    uid = uuid4()
    clock = FakeClock(10.0)
    repo = FakeAttendanceRepo()
    pipeline = InferencePipeline(
        extractor=FakeExtractor([_sample_face()]),
        liveness=FakeLiveness(0.99),
        searcher=FakeSearcher(
            [FaceMatch(user_id=uid, external_id="azzam", full_name="Azzam", similarity=0.88)]
        ),
        config=InferenceConfig(similarity_threshold=0.50, liveness_threshold=0.85),
    )
    grabber = FakeFrameGrabber(_sharp_frame())
    adapter = CameraInferenceAdapter(
        pipeline=pipeline,
        attendance_repo=repo,
        cooldown=AttendanceCooldown(60.0, per_camera=True, clock=clock),
        frame_grabber=grabber,
    )
    spec = InstrumentSpec(
        id="cam-01",
        name="Cam 01",
        kind=InstrumentKind.CAMERA,
        endpoint="rtsp://example/1",
    )

    obs1 = await adapter.poll(spec)
    assert len(obs1) == 1
    assert obs1[0].payload["attendance_recorded"] is True
    assert obs1[0].payload["cooldown_skipped"] is False
    assert len(repo.records) == 1

    obs2 = await adapter.poll(spec)
    assert obs2[0].payload["attendance_recorded"] is False
    assert obs2[0].payload["cooldown_skipped"] is True
    assert len(repo.records) == 1

    clock.now = 75.0
    obs3 = await adapter.poll(spec)
    assert obs3[0].payload["attendance_recorded"] is True
    assert len(repo.records) == 2

    await adapter.close()
    assert grabber.released is True


async def test_camera_adapter_releases_cooldown_when_db_fails() -> None:
    uid = uuid4()
    clock = FakeClock(10.0)
    failing_repo = FakeAttendanceRepo(fail=True)
    cooldown = AttendanceCooldown(60.0, per_camera=True, clock=clock)
    pipeline = InferencePipeline(
        extractor=FakeExtractor([_sample_face()]),
        liveness=FakeLiveness(0.99),
        searcher=FakeSearcher(
            [FaceMatch(user_id=uid, external_id="azzam", full_name="Azzam", similarity=0.88)]
        ),
        config=InferenceConfig(similarity_threshold=0.50, liveness_threshold=0.85),
    )
    adapter = CameraInferenceAdapter(
        pipeline=pipeline,
        attendance_repo=failing_repo,
        cooldown=cooldown,
        frame_grabber=FakeFrameGrabber(_sharp_frame()),
    )
    spec = InstrumentSpec(
        id="cam-01",
        name="Cam 01",
        kind=InstrumentKind.CAMERA,
        endpoint="rtsp://example/1",
    )

    with pytest.raises(RuntimeError, match="db unavailable"):
        await adapter.poll(spec)
    # Cooldown must be released so the next attempt is not blocked.
    assert cooldown.try_acquire(uid, "cam-01") is True


async def test_multistream_runtime_with_camera_adapter() -> None:
    uid = uuid4()
    repo = FakeAttendanceRepo()
    pipeline = InferencePipeline(
        extractor=FakeExtractor([_sample_face()]),
        liveness=FakeLiveness(0.99),
        searcher=FakeSearcher(
            [FaceMatch(user_id=uid, external_id="azzam", full_name="Azzam", similarity=0.85)]
        ),
        config=InferenceConfig(similarity_threshold=0.50, liveness_threshold=0.85),
    )
    adapter = CameraInferenceAdapter(
        pipeline=pipeline,
        attendance_repo=repo,
        cooldown=AttendanceCooldown(cooldown_seconds=60.0, per_camera=True),
        frame_grabber=FakeFrameGrabber(_sharp_frame()),
    )
    adapters = AdapterRegistry()
    adapters.register(InstrumentKind.CAMERA, adapter)

    runtime = SurveillanceRuntime(
        settings=Settings(shard_count=2, flush_interval_s=0.05),
        adapters=adapters,
    )
    runtime.register_instruments(
        [
            InstrumentSpec(
                id="cam-01",
                name="Cam 01",
                kind=InstrumentKind.CAMERA,
                endpoint="rtsp://example/1",
                poll_interval_s=0.05,
            ),
            InstrumentSpec(
                id="cam-02",
                name="Cam 02",
                kind=InstrumentKind.CAMERA,
                endpoint="rtsp://example/2",
                poll_interval_s=0.05,
            ),
        ]
    )

    await runtime.run(duration_s=0.2)
    # Two cameras with per_camera=True should each record at most once within 60s cooldown.
    recorded_cameras = {r.camera_id for r in repo.records}
    assert recorded_cameras == {"cam-01", "cam-02"}
    assert len(repo.records) == 2
