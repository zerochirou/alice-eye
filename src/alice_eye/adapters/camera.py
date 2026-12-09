"""RTSP / camera frame grabber and real-time multi-stream inference adapter."""

from __future__ import annotations

import asyncio
import threading
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from alice_eye.core.exceptions import AdapterError
from alice_eye.core.models import InstrumentSpec, Observation
from alice_eye.inference.cooldown import AttendanceCooldown
from alice_eye.inference.models import FaceDecision
from alice_eye.inference.pipeline import InferencePipeline
from alice_eye.storage.attendance import AttendanceRepository


class FrameGrabber(Protocol):
    """Protocol for grabbing a BGR frame from a camera/RTSP endpoint."""

    def grab_frame(self, endpoint: str) -> NDArray[np.uint8]: ...

    def release(self, endpoint: str | None = None) -> None: ...


class OpenCVFrameGrabber:
    """Thread-safe OpenCV VideoCapture manager for RTSP streams, webcams, and video files."""

    def __init__(self, buffer_size: int = 1) -> None:
        self._buffer_size = buffer_size
        self._global_lock = threading.Lock()
        self._captures: dict[str, cv2.VideoCapture] = {}
        self._endpoint_locks: dict[str, threading.Lock] = {}

    @staticmethod
    def _parse_source(endpoint: str) -> int | str:
        stripped = endpoint.strip()
        if stripped.isdigit():
            return int(stripped)
        return stripped

    def _get_lock(self, endpoint: str) -> threading.Lock:
        with self._global_lock:
            lock = self._endpoint_locks.get(endpoint)
            if lock is None:
                lock = threading.Lock()
                self._endpoint_locks[endpoint] = lock
            return lock

    def _open_capture(self, endpoint: str) -> cv2.VideoCapture:
        source = self._parse_source(endpoint)
        cap = cv2.VideoCapture(source)
        if self._buffer_size > 0:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, float(self._buffer_size))
        if not cap.isOpened():
            cap.release()
            raise AdapterError(f"Unable to open video stream: {endpoint}")
        return cap

    def grab_frame(self, endpoint: str) -> NDArray[np.uint8]:
        """Read the latest frame from the endpoint, reopening once on transient failure."""
        lock = self._get_lock(endpoint)
        with lock:
            cap = self._captures.get(endpoint)
            if cap is None or not cap.isOpened():
                cap = self._open_capture(endpoint)
                self._captures[endpoint] = cap

            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                self._captures.pop(endpoint, None)
                cap = self._open_capture(endpoint)
                self._captures[endpoint] = cap
                ok, frame = cap.read()
                if not ok or frame is None:
                    cap.release()
                    self._captures.pop(endpoint, None)
                    raise AdapterError(f"Failed to read frame from stream: {endpoint}")

            return np.asarray(frame, dtype=np.uint8)

    def release(self, endpoint: str | None = None) -> None:
        """Release one or all cached VideoCapture handles."""
        with self._global_lock:
            targets = [endpoint] if endpoint is not None else list(self._captures.keys())
            for key in targets:
                cap = self._captures.pop(key, None)
                if cap is not None:
                    cap.release()


class MotionGate:
    """Cheap downscaled frame-diff filter to skip inference on static scenes."""

    def __init__(
        self,
        threshold: float = 0.015,
        *,
        sample_size: tuple[int, int] = (160, 90),
        pixel_diff_cutoff: int = 20,
    ) -> None:
        self._threshold = max(0.0, threshold)
        self._sample_size = sample_size
        self._pixel_diff_cutoff = pixel_diff_cutoff
        self._prev_frames: dict[str, NDArray[np.uint8]] = {}
        self._lock = threading.Lock()

    def should_infer(self, camera_id: str, frame: NDArray[np.uint8]) -> tuple[bool, float]:
        """Return (should_run_inference, motion_ratio) for the given camera frame."""
        if self._threshold <= 0.0:
            return True, 1.0

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = np.asarray(
            cv2.resize(gray, self._sample_size, interpolation=cv2.INTER_AREA),
            dtype=np.uint8,
        )
        with self._lock:
            prev = self._prev_frames.get(camera_id)
            self._prev_frames[camera_id] = small
            if prev is None or prev.shape != small.shape:
                return True, 1.0

        diff = cv2.absdiff(prev, small)
        changed = int(np.count_nonzero(diff > self._pixel_diff_cutoff))
        ratio = changed / float(small.size)
        return ratio >= self._threshold, ratio


class CameraInferenceAdapter:
    """InstrumentAdapter that runs 6-stage face inference and deduplicated attendance."""

    def __init__(
        self,
        pipeline: InferencePipeline,
        *,
        attendance_repo: AttendanceRepository | None = None,
        cooldown: AttendanceCooldown | None = None,
        frame_grabber: FrameGrabber | None = None,
        max_concurrent_inferences: int = 4,
        motion_threshold: float = 0.0,
    ) -> None:
        self._pipeline = pipeline
        self._attendance_repo = attendance_repo
        self._cooldown = cooldown or AttendanceCooldown(
            cooldown_seconds=pipeline.config.attendance_cooldown_s,
            per_camera=pipeline.config.cooldown_per_camera,
        )
        self._grabber: FrameGrabber = frame_grabber or OpenCVFrameGrabber()
        self._semaphore = asyncio.Semaphore(max(1, max_concurrent_inferences))
        self._motion_gate = MotionGate(threshold=motion_threshold)
        self._sequences: dict[str, int] = {}

    async def connect(self) -> None:
        """Streams are opened lazily per camera endpoint."""

    async def close(self) -> None:
        """Release all underlying video stream handles."""
        await asyncio.to_thread(self._grabber.release, None)

    def _next_sequence(self, instrument_id: str) -> int:
        seq = self._sequences.get(instrument_id, 0) + 1
        self._sequences[instrument_id] = seq
        return seq

    async def poll(self, spec: InstrumentSpec) -> list[Observation]:
        """Grab one frame from the camera/RTSP stream, infer faces, and record attendance."""
        frame = await asyncio.to_thread(self._grabber.grab_frame, spec.endpoint)
        should_infer, motion_ratio = self._motion_gate.should_infer(spec.id, frame)
        if not should_infer:
            return [
                Observation(
                    instrument_id=spec.id,
                    metric="camera_heartbeat",
                    value=1,
                    unit="frame",
                    sequence=self._next_sequence(spec.id),
                    payload={
                        "faces_detected": 0,
                        "motion_skipped": True,
                        "motion_ratio": round(motion_ratio, 4),
                    },
                )
            ]

        async with self._semaphore:
            result = await asyncio.to_thread(self._pipeline.infer_image, frame)

        if not result.faces:
            return [
                Observation(
                    instrument_id=spec.id,
                    metric="camera_heartbeat",
                    value=1,
                    unit="frame",
                    sequence=self._next_sequence(spec.id),
                    payload={
                        "faces_detected": 0,
                        "timings_ms": result.timings_ms,
                    },
                )
            ]

        observations: list[Observation] = []
        for face in result.faces:
            payload: dict[str, object] = {
                "decision": face.decision.value,
                "bbox": list(face.bbox),
                "det_score": face.det_score,
                "liveness_score": face.liveness_score,
                "laplacian_var": face.laplacian_var,
                "attendance_recorded": False,
                "cooldown_skipped": False,
                "timings_ms": result.timings_ms,
            }

            if face.decision == FaceDecision.MATCHED and face.match is not None:
                payload["external_id"] = face.match.external_id
                payload["full_name"] = face.match.full_name
                payload["similarity"] = face.match.similarity

                if self._attendance_repo is not None and face.match.user_id is not None:
                    acquired = self._cooldown.try_acquire(face.match.user_id, spec.id)
                    if acquired:
                        try:
                            record = await asyncio.to_thread(
                                self._attendance_repo.record_attendance,
                                user_id=face.match.user_id,
                                camera_id=spec.id,
                                confidence_score=face.match.similarity,
                                liveness_score=face.liveness_score or 0.0,
                            )
                        except Exception:
                            self._cooldown.release(face.match.user_id, spec.id)
                            raise
                        payload["attendance_recorded"] = True
                        payload["attendance_log_id"] = record.id
                    else:
                        payload["cooldown_skipped"] = True

                observations.append(
                    Observation(
                        instrument_id=spec.id,
                        metric="face_recognition",
                        value=face.match.external_id,
                        unit="cosine_similarity",
                        sequence=self._next_sequence(spec.id),
                        payload=payload,
                    )
                )
            else:
                if face.quality_reason is not None:
                    payload["quality_reason"] = face.quality_reason.value
                observations.append(
                    Observation(
                        instrument_id=spec.id,
                        metric="face_recognition",
                        value=face.decision.value,
                        unit="status",
                        sequence=self._next_sequence(spec.id),
                        payload=payload,
                    )
                )

        return observations
