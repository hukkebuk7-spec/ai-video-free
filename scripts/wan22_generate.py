#!/usr/bin/env python3
"""Generate short clips with Wan 2.2 TI2V-5B on a free 16 GB GPU."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch


NEGATIVE = (
    "blurry, low quality, worst quality, jpeg artifacts, watermark, text, logo, "
    "static image, frozen frame, distorted anatomy, extra limbs, bad hands, "
    "oversaturated, overexposed, flicker"
)

MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"


def pick_dtype(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float32":
        return torch.float32
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


def load_pipe(model_id: str, dtype: torch.dtype, offload: bool):
    from diffusers import AutoencoderKLWan, WanPipeline

    vae = AutoencoderKLWan.from_pretrained(
        model_id, subfolder="vae", torch_dtype=torch.float32
    )
    pipe = WanPipeline.from_pretrained(model_id, vae=vae, torch_dtype=dtype)
    if offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    try:
        pipe.vae.enable_slicing()
    except Exception:
        pass
    try:
        pipe.enable_attention_slicing()
    except Exception:
        pass
    return pipe


def read_prompts(args) -> list[dict]:
    if args.prompts_file:
        data = json.loads(Path(args.prompts_file).read_text())
        if not isinstance(data, list):
            raise SystemExit("prompts file must be a JSON list")
        prompts = []
        for item in data:
            if isinstance(item, str):
                prompts.append({"prompt": item})
            elif isinstance(item, dict) and item.get("prompt"):
                prompts.append(item)
            else:
                raise SystemExit("each prompt must be a string or {prompt: ...}")
        return prompts
    if not args.prompt:
        raise SystemExit("pass --prompt or --prompts-file")
    return [{"prompt": args.prompt}]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="")
    parser.add_argument("--prompts-file", default="")
    parser.add_argument("--out", default="out")
    parser.add_argument("--name", default="wan22")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--frames", type=int, default=49)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--no-offload", action="store_true")
    args = parser.parse_args()

    if args.height % 16 or args.width % 16:
        raise SystemExit("height and width must be multiples of 16")
    if args.frames % 4 != 1:
        raise SystemExit("frames must be 4n+1, for example 25, 49, 81, 121")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir = out_dir.parent / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required; enable a GPU runtime")

    dtype = pick_dtype(args.dtype)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"dtype: {dtype}, offload: {not args.no_offload}")
    print(f"model: {args.model}")

    t0 = time.time()
    pipe = load_pipe(args.model, dtype, offload=not args.no_offload)
    print(f"loaded in {time.time() - t0:.1f}s")

    prompts = read_prompts(args)
    records = []
    for index, item in enumerate(prompts, start=1):
        prompt = item["prompt"]
        height = int(item.get("height", args.height))
        width = int(item.get("width", args.width))
        frames = int(item.get("frames", args.frames))
        steps = int(item.get("steps", args.steps))
        guidance = float(item.get("guidance", args.guidance))
        seed = int(item.get("seed", args.seed + index - 1))
        name = item.get("name", f"{args.name}-{index:03d}")
        output = out_dir / f"{name}.mp4"

        if height % 16 or width % 16:
            raise SystemExit(f"{name}: height and width must be multiples of 16")
        if frames % 4 != 1:
            raise SystemExit(f"{name}: frames must be 4n+1")

        generator = torch.Generator(device="cpu").manual_seed(seed)
        started = time.time()
        print(f"[{index}/{len(prompts)}] {name}: {width}x{height}, {frames}f, {steps} steps")
        try:
            result = pipe(
                prompt=prompt,
                negative_prompt=NEGATIVE,
                height=height,
                width=width,
                num_frames=frames,
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=generator,
            )
        except torch.cuda.OutOfMemoryError:
            print("OOM: lower --height/--width/--frames or keep --no-offload off", file=sys.stderr)
            raise

        from diffusers.utils import export_to_video

        export_to_video(result.frames[0], str(output), fps=args.fps)
        elapsed = time.time() - started
        record = {
            "file": str(output),
            "prompt": prompt,
            "negative_prompt": NEGATIVE,
            "model": args.model,
            "width": width,
            "height": height,
            "frames": frames,
            "fps": args.fps,
            "steps": steps,
            "guidance": guidance,
            "seed": seed,
            "seconds": round(elapsed, 2),
            "gpu": torch.cuda.get_device_name(0),
        }
        records.append(record)
        manifest_dir.joinpath(f"{name}.json").write_text(json.dumps(record, indent=2))
        print(f"SAVED {output} in {elapsed:.1f}s")

    summary = manifest_dir / f"{args.name}-summary.json"
    summary.write_text(json.dumps(records, indent=2))
    print(f"summary: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
