"""ONNX Runtime execution provider resolution for CPU, CoreML, CUDA, and TensorRT."""

from __future__ import annotations

import os
from collections.abc import Sequence

import onnxruntime as ort  # type: ignore[import-untyped]


def build_onnx_session_options(
    *,
    intra_op_threads: int | None = None,
    inter_op_threads: int = 1,
) -> ort.SessionOptions:
    """Create SessionOptions tuned to prevent CPU thread oversubscription."""
    opts = ort.SessionOptions()
    cpu_count = os.cpu_count() or 4
    resolved_intra = (
        max(1, intra_op_threads)
        if intra_op_threads is not None
        else min(4, max(1, cpu_count // 2))
    )
    opts.intra_op_num_threads = resolved_intra
    opts.inter_op_num_threads = max(1, inter_op_threads)
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return opts

_PRESETS: dict[str, tuple[str, ...]] = {
    # Prefer GPU acceleration (TensorRT/CUDA) when available; stay on CPU on macOS
    # because dynamic-shape SCRFD incurs CoreML graph-partitioning overhead.
    "auto": ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"),
    "tensorrt": ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"),
    "cuda": ("CUDAExecutionProvider", "CPUExecutionProvider"),
    "coreml": ("CoreMLExecutionProvider", "CPUExecutionProvider"),
    "cpu": ("CPUExecutionProvider",),
}


def resolve_onnx_providers(
    spec: str | Sequence[str] = "auto",
    *,
    available: Sequence[str] | None = None,
) -> list[str]:
    """Resolve a provider preset or comma-separated list against available providers."""
    avail_list = list(available) if available is not None else list(ort.get_available_providers())
    avail_set = set(avail_list)

    if isinstance(spec, str):
        cleaned = spec.strip()
        lowered = cleaned.lower()
        if lowered in _PRESETS:
            candidates = list(_PRESETS[lowered])
        else:
            candidates = [part.strip() for part in cleaned.split(",") if part.strip()]
    else:
        candidates = [str(part).strip() for part in spec if str(part).strip()]

    resolved = [p for p in candidates if p in avail_set]
    if not resolved:
        return ["CPUExecutionProvider"] if "CPUExecutionProvider" in avail_set else avail_list[:1]
    if "CPUExecutionProvider" in avail_set and "CPUExecutionProvider" not in resolved:
        resolved.append("CPUExecutionProvider")
    return resolved
