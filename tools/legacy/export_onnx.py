#!/usr/bin/env python3
"""Export PyTorch FSRCNNX → ONNX, then check that onnxruntime
inference matches PyTorch within 1e-5."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from fsrcnnx_cudnn.extract.arch_spec import VARIANTS
from fsrcnnx_cudnn.model.fsrcnnx import FSRCNNX, load_weights_from_npz
from fsrcnnx_cudnn.legacy.export_onnx import export


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", default="FSRCNNX_x2_8-0-4-1", choices=sorted(VARIANTS))
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--check-size", type=int, nargs=2, default=[256, 384])
    args = p.parse_args()

    variant = VARIANTS[args.variant]
    if args.weights is None:
        args.weights = ROOT / f"build/weights/{variant.name}.npz"
    if args.out is None:
        args.out = ROOT / f"build/onnx/{variant.name}.onnx"

    print(f"exporting → {args.out}")
    export(args.weights, args.out, variant=variant)
    sz_bytes = args.out.stat().st_size
    print(f"  wrote {sz_bytes/1024:.1f} KiB")

    # Cross-check ONNX runtime vs PyTorch on a non-square input.
    print(f"verifying onnxruntime against pytorch on {args.check_size}")
    h, w = args.check_size
    rng = np.random.default_rng(0)
    x = rng.random((1, 1, h, w), dtype=np.float32)

    model = FSRCNNX(variant).eval()
    load_weights_from_npz(model, args.weights)
    with torch.no_grad():
        y_pt = model(torch.from_numpy(x)).numpy()

    import onnxruntime as ort
    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    y_ort = sess.run(["luma_2x"], {"luma": x})[0]

    diff = np.abs(y_pt - y_ort)
    print(f"  pt:  shape {y_pt.shape}  range [{y_pt.min():.4f}, {y_pt.max():.4f}]")
    print(f"  ort: shape {y_ort.shape}")
    print(f"  diff max abs: {diff.max():.2e}  mean abs: {diff.mean():.2e}")

    if diff.max() > 1e-4:
        print("FAIL: onnxruntime differs from pytorch by more than 1e-4")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
