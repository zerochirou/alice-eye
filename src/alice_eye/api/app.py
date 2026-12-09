"""Minimal zero-dependency ASGI control-plane endpoints for health and metrics."""

import json
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from alice_eye.runtime import SurveillanceRuntime

Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


async def _send_json(send: Send, status_code: int, payload: dict[str, Any]) -> None:
    body = json.dumps(payload).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


def create_asgi_app(runtime: SurveillanceRuntime) -> ASGIApp:
    """Create an ASGI 3.0 callable exposing /healthz, /readyz, and /metrics."""

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return

        path = str(scope.get("path", "/"))
        method = str(scope.get("method", "GET")).upper()
        if method != "GET":
            await _send_json(send, 405, {"error": "method_not_allowed"})
            return

        if path == "/healthz":
            await _send_json(send, 200, {"status": "ok"})
            return

        if path == "/readyz":
            await _send_json(
                send,
                200,
                {"status": "ready", "instruments": len(runtime.registry)},
            )
            return

        if path == "/metrics":
            await _send_json(send, 200, runtime.snapshot())
            return

        await _send_json(send, 404, {"error": "not_found"})

    return app
