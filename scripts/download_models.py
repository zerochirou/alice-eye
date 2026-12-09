"""Download InsightFace base model packs (buffalo_s / buffalo_l) and MiniFASNet anti-spoofing."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import requests
from insightface.app import FaceAnalysis

InsightFacePack = Literal["buffalo_s", "buffalo_l"]

MINIFASNET_URLS = [
    "https://huggingface.co/danelcsb/face/resolve/main/minifasnet_v2.onnx",
    "https://huggingface.co/garciafido/minifasnet-v2-anti-spoofing-onnx/resolve/main/MiniFASNetV2.onnx",
]


def download_insightface_pack(pack: InsightFacePack, models_dir: Path) -> Path:
    """Download and prepare an InsightFace model pack."""
    insightface_dir = models_dir / "insightface"
    insightface_dir.mkdir(parents=True, exist_ok=True)
    print(f"[InsightFace] Downloading/preparing pack '{pack}' in {insightface_dir}...")
    app = FaceAnalysis(
        name=pack,
        root=str(insightface_dir),
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=-1, det_size=(640, 640))
    pack_dir = insightface_dir / "models" / pack
    onnx_files = sorted(pack_dir.glob("*.onnx")) if pack_dir.exists() else []
    print(f"[InsightFace] Pack '{pack}' ready ({len(onnx_files)} ONNX models):")
    for f in onnx_files:
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  - {f.name} ({size_mb:.1f} MB)")
    return pack_dir


def download_minifasnet(models_dir: Path, force: bool = False) -> Path:
    """Download MiniFASNetV2 ONNX anti-spoofing model."""
    antispoof_dir = models_dir / "antispoof"
    antispoof_dir.mkdir(parents=True, exist_ok=True)
    target = antispoof_dir / "minifasnet_v2.onnx"

    if target.exists() and target.stat().st_size > 0 and not force:
        size_mb = target.stat().st_size / (1024 * 1024)
        print(f"[MiniFASNet] Already exists: {target} ({size_mb:.2f} MB)")
        return target

    last_err: Exception | None = None
    for url in MINIFASNET_URLS:
        print(f"[MiniFASNet] Downloading from {url}...")
        try:
            resp = requests.get(url, stream=True, timeout=60)
            resp.raise_for_status()
            tmp_path = target.with_suffix(".onnx.tmp")
            with tmp_path.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        fh.write(chunk)
            tmp_path.replace(target)
            size_mb = target.stat().st_size / (1024 * 1024)
            print(f"[MiniFASNet] Saved to {target} ({size_mb:.2f} MB)")
            return target
        except Exception as exc:
            last_err = exc
            print(f"[MiniFASNet] Failed from {url}: {exc}")

    raise RuntimeError(f"Failed to download MiniFASNetV2 from all mirrors: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download InsightFace (buffalo_s / buffalo_l) and MiniFASNet models."
    )
    parser.add_argument(
        "--pack",
        choices=["buffalo_s", "buffalo_l", "all"],
        default="buffalo_s",
        help="InsightFace model pack: buffalo_s (lightweight), buffalo_l (high accuracy), or all.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Root directory for downloaded models (default: models).",
    )
    parser.add_argument(
        "--skip-antispoof",
        action="store_true",
        help="Skip downloading MiniFASNet anti-spoofing model.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download of MiniFASNet model.",
    )
    args = parser.parse_args()

    packs: list[InsightFacePack] = (
        ["buffalo_s", "buffalo_l"] if args.pack == "all" else [args.pack]
    )
    for pack in packs:
        download_insightface_pack(pack, args.models_dir)

    if not args.skip_antispoof:
        download_minifasnet(args.models_dir, force=args.force)


if __name__ == "__main__":
    main()
