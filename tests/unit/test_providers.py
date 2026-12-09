"""Unit tests for ONNX Runtime execution provider resolution."""

from __future__ import annotations

from pathlib import Path

from pytest import MonkeyPatch

from alice_eye.inference import InferenceConfig, resolve_onnx_providers


def test_resolve_auto_prefers_gpu_and_falls_back_to_cpu() -> None:
    assert resolve_onnx_providers(
        "auto",
        available=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
    ) == ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]

    assert resolve_onnx_providers(
        "auto",
        available=["CUDAExecutionProvider", "CPUExecutionProvider"],
    ) == ["CUDAExecutionProvider", "CPUExecutionProvider"]

    # On macOS, auto stays on CPUExecutionProvider (faster than CoreML on dynamic SCRFD).
    assert resolve_onnx_providers(
        "auto",
        available=["CoreMLExecutionProvider", "CPUExecutionProvider"],
    ) == ["CPUExecutionProvider"]


def test_resolve_explicit_presets_and_comma_list() -> None:
    mac_avail = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    assert resolve_onnx_providers("coreml", available=mac_avail) == [
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert resolve_onnx_providers("cpu", available=mac_avail) == ["CPUExecutionProvider"]

    # Missing requested provider gracefully falls back to CPUExecutionProvider.
    assert resolve_onnx_providers("cuda", available=mac_avail) == ["CPUExecutionProvider"]

    # Explicit comma-separated string always retains CPU fallback.
    assert resolve_onnx_providers(
        "CoreMLExecutionProvider",
        available=mac_avail,
    ) == ["CoreMLExecutionProvider", "CPUExecutionProvider"]


def test_inference_config_reads_onnx_providers_from_env(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("ONNX_PROVIDERS=coreml\n", encoding="utf-8")
    monkeypatch.delenv("ONNX_PROVIDERS", raising=False)
    monkeypatch.delenv("ALICE_EYE_ONNX_PROVIDERS", raising=False)

    cfg = InferenceConfig(_env_file=env_file)  # type: ignore[call-arg]
    assert cfg.onnx_providers == "coreml"
