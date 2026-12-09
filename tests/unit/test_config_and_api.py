"""Tests for TOML configuration loading and ASGI control-plane endpoints."""

import json
from pathlib import Path
from typing import Any

import pytest

from alice_eye.api.app import create_asgi_app
from alice_eye.config.settings import Settings, load_instrument_specs
from alice_eye.core.exceptions import ConfigError
from alice_eye.runtime import SurveillanceRuntime


def test_load_example_toml_config() -> None:
    example_path = Path("configs/instruments.example.toml")
    specs = load_instrument_specs(example_path)
    assert len(specs) == 3
    assert specs[0].id == "sensor-rack-01"


def test_missing_config_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_instrument_specs(tmp_path / "does_not_exist.toml")


async def _call_asgi(app: Any, method: str, path: str) -> tuple[int, dict[str, Any]]:
    messages: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        messages.append(message)

    scope = {"type": "http", "method": method, "path": path, "headers": []}
    await app(scope, receive, send)

    status = int(messages[0]["status"])
    body = json.loads(messages[1]["body"].decode("utf-8"))
    return status, body


async def test_asgi_endpoints() -> None:
    runtime = SurveillanceRuntime(Settings(shard_count=4))
    app = create_asgi_app(runtime)

    status, payload = await _call_asgi(app, "GET", "/healthz")
    assert status == 200
    assert payload == {"status": "ok"}

    status, payload = await _call_asgi(app, "GET", "/readyz")
    assert status == 200
    assert payload["instruments"] == 0

    status, payload = await _call_asgi(app, "GET", "/metrics")
    assert status == 200
    assert payload["shard_count"] == 4

    status, _ = await _call_asgi(app, "POST", "/healthz")
    assert status == 405

    status, _ = await _call_asgi(app, "GET", "/unknown")
    assert status == 404
