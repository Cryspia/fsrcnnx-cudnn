"""Export the FSRCNNX PyTorch model to ONNX with dynamic H/W axes."""

from __future__ import annotations

from pathlib import Path

import torch

from ..extract.arch_spec import VARIANTS, VariantSpec
from ..model.fsrcnnx import FSRCNNX, load_weights_from_npz


def export(
    weights_npz: Path,
    out_path: Path,
    sample_size: tuple[int, int] = (256, 256),
    opset: int = 17,
    variant: VariantSpec = VARIANTS["FSRCNNX_x2_8-0-4-1"],
) -> None:
    """Build an FSRCNNX, load weights, and write to `out_path` as ONNX.

    Dynamic H, W on the input axis means a single .onnx file can be
    re-built into TRT engines for any frame size.
    """
    model = FSRCNNX(variant).eval()
    load_weights_from_npz(model, weights_npz)

    sample = torch.zeros(1, 1, *sample_size, dtype=torch.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (sample,),
        str(out_path),
        input_names=["luma"],
        output_names=["luma_2x"],
        dynamic_axes={
            "luma": {2: "h", 3: "w"},
            "luma_2x": {2: "h2", 3: "w2"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
