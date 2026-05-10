#!/usr/bin/env python3
"""Extract FSRCNNX weights from .glsl into a .npz."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fsrcnnx_cudnn.extract.arch_spec import VARIANTS  # noqa: E402
from fsrcnnx_cudnn.extract.parse_glsl import parse_variant, to_npz  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--variant",
        default="FSRCNNX_x2_8-0-4-1",
        choices=sorted(VARIANTS),
        help="which shader variant to extract",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output .npz path (default: build/weights/<variant>.npz)",
    )
    args = p.parse_args()

    variant = VARIANTS[args.variant]
    if args.out is None:
        args.out = ROOT / f"build/weights/{variant.name}.npz"
    glsl_path = ROOT / variant.glsl_path
    if not glsl_path.exists():
        print(f"missing shader: {glsl_path}", file=sys.stderr)
        return 1

    print(f"parsing {variant.name} from {glsl_path}")
    weights = parse_variant(variant, glsl_path)
    print(f"  layers extracted: {len(weights)}")
    total = 0
    for name, pw in weights.items():
        n = pw.bias.size + pw.conv_w.size + (pw.prelu_slope.size if pw.prelu_slope is not None else 0)
        total += n
        skip = f"  skip_from={pw.layer.has_skip_from}" if pw.layer.has_skip_from else ""
        prelu = "  prelu" if pw.prelu_slope is not None else ""
        print(f"    {name:<18}  conv {tuple(pw.conv_w.shape)}  bias {pw.bias.shape[0]}  total {n}{prelu}{skip}")
    print(f"  total weights: {total}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    to_npz(weights, args.out)
    print(f"  wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
