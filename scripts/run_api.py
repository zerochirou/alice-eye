"""CLI script to start the FastAPI face verification & attendance server."""

from __future__ import annotations

import argparse

import uvicorn

from alice_eye.api.inference_app import build_default_inference_app
from alice_eye.inference import InferenceConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the alice-eye FastAPI inference server.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument(
        "--pack",
        choices=["buffalo_s", "buffalo_l"],
        default=None,
        help="Optional InsightFace pack override (defaults to MODEL_PACK / .env).",
    )
    args = parser.parse_args()

    config = InferenceConfig()
    if args.pack is not None:
        config = config.model_copy(update={"model_pack": args.pack})

    app = build_default_inference_app(config=config)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
