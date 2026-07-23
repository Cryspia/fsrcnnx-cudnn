#!/usr/bin/env python3
"""Validate the cuDNN runner against the PyTorch reference model —
*without* libplacebo.

Why this exists: `validate_pytorch.py` and `test_vsfunc.py` compare
against a live `ffmpeg + libplacebo` render as ground truth. That
render is only reproducible while the installed libplacebo behaves the
same way it did when the reference PSNR numbers were captured. On this
box a newer system libplacebo (6.338) lifts the output of any textured
image by a near-uniform ~0.036 (constant/flat images still match the
model exactly), which drags the libplacebo-based PSNR from the ~67 dB
recorded in the README down to ~28 dB — a ground-truth regression, not
an SR regression.

This harness sidesteps that entirely: it checks that the production
cuDNN-graph runner reproduces the PyTorch reference model bit-for-bit
enough to matter (the PyTorch model is a direct, deterministic port of
the shader weights). It needs no ffmpeg, no Vulkan, no libplacebo — so
it stays valid across library upgrades and is the right gate for
"did upgrading torch / cuDNN / cudnn-frontend break the runner?".

Pass criterion: PSNR >= --threshold-psnr (default 60 dB) on every
(variant, asset) pair. Observed baseline on the current stack is
71-75 dB across all four variants, so 60 dB is a comfortable floor
that still catches a real numeric break (a wrong fusion, layout, or
weight combine typically lands far below 40 dB)."""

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
from fsrcnnx_cudnn.model.cudnn_runner import FSRCNNXcuDNNRunner


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    d = a.astype(np.float64) - b.astype(np.float64)
    rmse = float(np.sqrt(np.mean(d * d)))
    return float(-20 * np.log10(rmse + 1e-12))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variants", nargs="*", default=sorted(VARIANTS),
                   choices=sorted(VARIANTS),
                   help="variants to check (default: all)")
    p.add_argument("--assets", type=Path, default=ROOT / "assets/images")
    p.add_argument("--weights-dir", type=Path, default=ROOT / "build/weights")
    p.add_argument("--size", type=int, default=192,
                   help="luma input size; the runner builds static graphs "
                        "for this H=W")
    p.add_argument("--threshold-psnr", type=float, default=60.0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    images = sorted(args.assets.glob("*.jpg")) + sorted(args.assets.glob("*.png"))
    if not images:
        print(f"no images in {args.assets}", file=sys.stderr)
        return 1

    failures: list[tuple[str, str, float]] = []
    print(f"stack: torch {torch.__version__}  cuda {torch.version.cuda}  "
          f"cudnn {torch.backends.cudnn.version()}")
    print(f"{'variant':<22} {'asset':<10} {'PSNR':>9}")
    print("-" * 44)

    for vname in args.variants:
        variant = VARIANTS[vname]
        weights = args.weights_dir / f"{variant.name}.npz"
        if not weights.exists():
            print(f"{vname:<22} SKIP (no weights at {weights})")
            continue

        model = FSRCNNX(variant).eval().to(args.device)
        load_weights_from_npz(model, weights)
        runner = FSRCNNXcuDNNRunner(
            weights, vname, H=args.size, W=args.size, device=args.device
        )

        for img_path in images:
            a = np.asarray(
                Image.open(img_path).convert("L").resize(
                    (args.size, args.size), Image.Resampling.LANCZOS
                ),
                dtype=np.float32,
            ) / 255.0

            x = torch.from_numpy(a)[None, None].to(args.device)
            with torch.no_grad():
                ref = model(x).clamp(0.0, 1.0).float().cpu().numpy()[0, 0]

            luma = (
                torch.from_numpy(a)[None, None]
                .to(args.device, torch.float16)
                .contiguous(memory_format=torch.channels_last)
            )
            with torch.no_grad():
                got = runner.forward(luma).clamp(0.0, 1.0).float().cpu().numpy()[0, 0]

            psnr = _psnr(got, ref)
            flag = "" if psnr >= args.threshold_psnr else "  ✗"
            print(f"{vname:<22} {img_path.name:<10} {psnr:>7.2f}dB{flag}")
            if psnr < args.threshold_psnr:
                failures.append((vname, img_path.name, psnr))

    print("-" * 44)
    if failures:
        print(f"FAIL: {len(failures)} pair(s) below {args.threshold_psnr} dB")
        for v, a, ps in failures:
            print(f"  {v} / {a}: {ps:.2f} dB")
        return 1
    print(f"OK: all pairs >= {args.threshold_psnr} dB "
          f"(runner faithfully reproduces the PyTorch reference)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
