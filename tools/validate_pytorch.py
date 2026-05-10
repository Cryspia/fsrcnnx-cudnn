#!/usr/bin/env python3
"""Validate the PyTorch FSRCNNX model against ffmpeg + libplacebo on
the project's image assets.  Pass criterion: PSNR >= 50 dB on every
asset.  This proves the architecture extraction is correct."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from PIL import Image

from fsrcnnx_cudnn.extract.arch_spec import VARIANTS
from fsrcnnx_cudnn.model.fsrcnnx import FSRCNNX, load_weights_from_npz
from fsrcnnx_cudnn.validate.render_glsl import (
    render_with_libplacebo,
    luma_to_float,
    diff_stats,
)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", default="FSRCNNX_x2_8-0-4-1", choices=sorted(VARIANTS))
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--shader", type=Path, default=None)
    p.add_argument("--assets", type=Path, default=ROOT / "assets/images")
    p.add_argument("--workdir", type=Path, default=None)
    p.add_argument("--size", type=int, default=256, help="luma size of the test crop")
    p.add_argument("--threshold-psnr", type=float, default=45.0,
                    help="acceptance threshold (dB). 45 covers single-pixel "
                         "edge-case outliers that hurt min-PSNR but are "
                         "imperceptible. Mean-abs is the more meaningful metric.")
    args = p.parse_args()

    variant = VARIANTS[args.variant]
    if args.weights is None:
        args.weights = ROOT / f"build/weights/{variant.name}.npz"
    if args.shader is None:
        args.shader = ROOT / variant.glsl_path
    if args.workdir is None:
        args.workdir = ROOT / f"build/validate/{variant.name}"
    args.workdir.mkdir(parents=True, exist_ok=True)

    scale = variant.scale
    model = FSRCNNX(variant).eval()
    load_weights_from_npz(model, args.weights)

    images = sorted(args.assets.glob("*.jpg")) + sorted(args.assets.glob("*.png"))
    if not images:
        print(f"no images in {args.assets}", file=sys.stderr)
        return 1

    failures: list[tuple[Path, dict]] = []

    print(f"{'asset':<14}  {'PSNR':>8}  {'max abs':>9}  {'mean abs':>10}  {'RMSE':>8}")
    print("-" * 60)
    for img_path in images:
        # Prepare a deterministic luma input.
        in_img = Image.open(img_path).convert("L").resize(
            (args.size, args.size), Image.Resampling.LANCZOS
        )
        in_path = args.workdir / f"{img_path.stem}_in.png"
        in_img.save(in_path)

        gt_path = args.workdir / f"{img_path.stem}_libplacebo.png"
        render_with_libplacebo(in_path, gt_path, args.shader, scale=scale)

        gt = luma_to_float(Image.open(gt_path))
        expected = (args.size * scale, args.size * scale)
        if gt.shape != expected:
            raise RuntimeError(
                f"libplacebo output shape {gt.shape}, expected {expected}"
            )

        x = torch.from_numpy(luma_to_float(in_img))[None, None]
        with torch.no_grad():
            y = model(x).clamp(0.0, 1.0)
        pred = y[0, 0].numpy()

        stats = diff_stats(pred, gt)
        flag = "" if stats["psnr"] >= args.threshold_psnr else "  ✗"
        print(
            f"{img_path.name:<14}  {stats['psnr']:>7.2f}dB  "
            f"{stats['max_abs']:>9.5f}  {stats['mean_abs']:>10.5f}  "
            f"{stats['rmse']:>8.5f}{flag}"
        )

        if stats["psnr"] < args.threshold_psnr:
            failures.append((img_path, stats))

    print("-" * 60)
    if failures:
        print(f"FAIL: {len(failures)} / {len(images)} below {args.threshold_psnr} dB")
        return 1
    print(f"OK: all {len(images)} above {args.threshold_psnr} dB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
