"""Unit tests for Python runtime optimizations (ONNX threads, vector cache, motion gate)."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

from alice_eye.adapters.camera import CameraInferenceAdapter, MotionGate
from alice_eye.core.models import InstrumentKind, InstrumentSpec
from alice_eye.inference import (
    CachedVectorSearcher,
    InferenceConfig,
    build_onnx_session_options,
)
from alice_eye.inference.models import FrameInferenceResult


class _FakeQdrantClient:
    def __init__(self, points: list[SimpleNamespace]) -> None:
        self._points = points
        self.scroll_calls = 0
        self.query_calls = 0

    def scroll(self, **kwargs: object) -> tuple[list[SimpleNamespace], None]:
        self.scroll_calls += 1
        return self._points, None

    def query_points(self, **kwargs: object) -> SimpleNamespace:
        self.query_calls += 1
        return SimpleNamespace(points=[])


def test_build_onnx_session_options_sets_threads() -> None:
    opts = build_onnx_session_options(intra_op_threads=3, inter_op_threads=1)
    assert opts.intra_op_num_threads == 3
    assert opts.inter_op_num_threads == 1

    auto_opts = build_onnx_session_options()
    assert 1 <= auto_opts.intra_op_num_threads <= 4


def test_cached_vector_searcher_uses_ram_and_refreshes() -> None:
    uid1 = str(uuid4())
    uid2 = str(uuid4())
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    client = _FakeQdrantClient(
        [
            SimpleNamespace(
                vector=v1.tolist(),
                payload={"user_id": uid1, "external_id": "azzam", "full_name": "Azzam"},
            ),
            SimpleNamespace(
                vector=v2.tolist(),
                payload={"user_id": uid2, "external_id": "budi", "full_name": "Budi"},
            ),
        ]
    )

    searcher = CachedVectorSearcher(client=client, refresh_interval_s=60.0)  # type: ignore[arg-type]
    matches = searcher.search(np.array([0.9, 0.1, 0.0, 0.0], dtype=np.float32), limit=2)
    assert len(matches) == 2
    assert matches[0].external_id == "azzam"
    assert matches[1].external_id == "budi"
    assert matches[0].similarity > matches[1].similarity
    assert client.scroll_calls == 1
    assert client.query_calls == 0

    # Cached second search does not hit Qdrant again
    _ = searcher.search(v2, limit=1)
    assert client.scroll_calls == 1

    # Explicit refresh reloads from Qdrant
    assert searcher.refresh() == 2
    assert client.scroll_calls == 2


def test_motion_gate_skips_static_frames() -> None:
    gate = MotionGate(threshold=0.02)
    static_frame = np.zeros((180, 320, 3), dtype=np.uint8)
    changed_frame = np.full((180, 320, 3), 255, dtype=np.uint8)

    assert gate.should_infer("cam-1", static_frame)[0] is True
    should_run, ratio = gate.should_infer("cam-1", static_frame)
    assert should_run is False
    assert ratio == 0.0
    assert gate.should_infer("cam-1", changed_frame)[0] is True


class _CountingGrabber:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = frames
        self._idx = 0

    def grab_frame(self, endpoint: str) -> np.ndarray:
        frame = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return frame

    def release(self, endpoint: str | None = None) -> None:
        return None


class _CountingPipeline:
    def __init__(self) -> None:
        self.config = InferenceConfig()
        self.calls = 0

    def infer_image(self, image: np.ndarray) -> FrameInferenceResult:
        self.calls += 1
        return FrameInferenceResult(faces=[], timings_ms={"total": 1.0})


@pytest.mark.asyncio
async def test_camera_adapter_motion_gate_skips_inference() -> None:
    static = np.zeros((120, 160, 3), dtype=np.uint8)
    moved = np.full((120, 160, 3), 200, dtype=np.uint8)
    pipeline = _CountingPipeline()
    adapter = CameraInferenceAdapter(
        pipeline=pipeline,  # type: ignore[arg-type]
        frame_grabber=_CountingGrabber([static, static, moved]),
        motion_threshold=0.02,
    )
    spec = InstrumentSpec(
        id="cam-lobby",
        name="Lobby",
        kind=InstrumentKind.CAMERA,
        endpoint="rtsp://example/lobby",
    )

    await adapter.poll(spec)
    assert pipeline.calls == 1

    obs_skipped = await adapter.poll(spec)
    assert pipeline.calls == 1
    assert obs_skipped[0].payload.get("motion_skipped") is True

    await adapter.poll(spec)
    assert pipeline.calls == 2
