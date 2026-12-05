#!/usr/bin/env python3
"""Call the local Hunyuan3D-2GP Gradio API and save the GLB."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", default="out/3d")
    parser.add_argument("--name", default="asset")
    parser.add_argument("--url", default="http://127.0.0.1:8080/")
    parser.add_argument("--api-name", default="/generation_all")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--octree", type=int, default=256)
    parser.add_argument("--chunks", type=int, default=200000)
    parser.add_argument("--no-rembg", action="store_true")
    args = parser.parse_args()

    from gradio_client import Client, handle_file

    image = Path(args.image)
    if not image.exists():
        raise SystemExit(f"image not found: {image}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir = out_dir.parent / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    client = Client(args.url)
    started = time.time()
    result = client.predict(
        "",
        handle_file(str(image)),
        None,
        None,
        None,
        None,
        args.steps,
        args.guidance,
        args.seed,
        args.octree,
        not args.no_rembg,
        args.chunks,
        False,
        api_name=args.api_name,
    )
    elapsed = time.time() - started

    candidates = []
    if isinstance(result, (list, tuple)):
        for item in result:
            if isinstance(item, str) and Path(item).suffix.lower() in {".glb", ".obj", ".ply", ".stl"}:
                candidates.append(Path(item))
    elif isinstance(result, str) and Path(result).suffix.lower() in {".glb", ".obj", ".ply", ".stl"}:
        candidates.append(Path(result))

    if not candidates:
        print("No mesh path returned. API output was:")
        print(json.dumps(result, indent=2, default=str))
        print("Run `python -c \"from gradio_client import Client; Client('http://127.0.0.1:8080/').view_api()\"`")
        return 1

    saved = []
    for index, source in enumerate(candidates, start=1):
        suffix = source.suffix.lower()
        target = out_dir / f"{args.name}{'' if index == 1 else f'-{index}'}{suffix}"
        shutil.copy2(source, target)
        saved.append(str(target))
        print(f"SAVED {target}")

    record = {
        "image": str(image),
        "outputs": saved,
        "api_name": args.api_name,
        "steps": args.steps,
        "guidance": args.guidance,
        "seed": args.seed,
        "octree": args.octree,
        "chunks": args.chunks,
        "seconds": round(elapsed, 2),
    }
    manifest = manifest_dir / f"{args.name}-3d.json"
    manifest.write_text(json.dumps(record, indent=2))
    print(f"manifest: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
