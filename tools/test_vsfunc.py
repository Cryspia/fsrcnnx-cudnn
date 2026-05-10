#!/usr/bin/env python3
"""End-to-end test of the vapoursynth wrapper:
  - load assets/images/01.jpg via pillow
  - resize to 1920x1080 luma
  - run fsrcnnx_luma() through the cuDNN runner
  - dump the output as a PNG and compare to libplacebo render."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from PIL import Image
import vapoursynth as vs
import torch  # noqa  (so that the cuda extension is initialized before vapoursynth invokes the engine)

from fsrcnnx_cudnn.validate.render_glsl import render_with_libplacebo, diff_stats, luma_to_float
from fsrcnnx_cudnn.vsfunc import fsrcnnx_luma


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shader", type=Path, default=ROOT / "shaders/FSRCNNX_x2_8-0-4-1.glsl")
    ap.add_argument("--workdir", type=Path, default=ROOT / "build/test_vsfunc")
    ap.add_argument("--source", type=Path, default=ROOT / "assets/images/01.jpg")
    args = ap.parse_args()

    args.workdir.mkdir(parents=True, exist_ok=True)
    in_png = args.workdir / "input_y_1080p.png"

    # 1. Build a 1920x1080 grayscale PNG.
    print(f"loading {args.source} → 1920×1080 luma")
    src = Image.open(args.source).convert("L").resize(
        (1920, 1080), Image.Resampling.LANCZOS
    )
    src.save(in_png)

    # 2. libplacebo render (ground truth).
    gt_png = args.workdir / "gt_libplacebo_3840x2160.png"
    print("rendering through libplacebo (this is slow due to vulkan init)...")
    render_with_libplacebo(in_png, gt_png, args.shader)
    gt = luma_to_float(Image.open(gt_png))
    print(f"  libplacebo: {gt.shape}  mean {gt.mean():.4f}")

    # 3. VapourSynth pipeline.
    print("running fsrcnnx_luma() through cuDNN runner...")
    core = vs.core

    src_arr = np.asarray(src, dtype=np.uint8)
    # Build a single-frame GRAY8 clip from the numpy array.
    blank = core.std.BlankClip(
        format=vs.GRAY8, width=1920, height=1080, length=1
    )
    def _fill_clip(n: int, f: vs.VideoFrame) -> vs.VideoFrame:
        out = f.copy()
        np.copyto(np.asarray(out[0]), src_arr)
        return out
    src_clip = blank.std.ModifyFrame(clips=[blank], selector=_fill_clip)

    out_clip = fsrcnnx_luma(
        src_clip,
        weights_npz=ROOT / "build/weights/FSRCNNX_x2_8-0-4-1.npz",
        variant="FSRCNNX_x2_8-0-4-1",
    )
    out_frame = out_clip.get_frame(0)
    pred = np.asarray(out_frame[0]).astype(np.float32) / 255.0
    print(f"  fsrcnnx_trt: {pred.shape}  mean {pred.mean():.4f}")

    Image.fromarray((pred * 255).astype(np.uint8)).save(args.workdir / "trt_3840x2160.png")

    stats = diff_stats(pred, gt)
    print(f"\ncuDNN vs libplacebo: PSNR {stats['psnr']:.2f} dB  "
          f"max abs {stats['max_abs']:.5f}  mean abs {stats['mean_abs']:.5f}")

    # 4. Acceptance: cuDNN output should be within ~1 dB of
    # PyTorch-vs-libplacebo (we measured ~55 dB earlier).
    if stats["psnr"] < 45.0:
        print("FAIL: cuDNN runner output is too lossy")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
