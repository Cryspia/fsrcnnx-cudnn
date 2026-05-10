"""Compile the FSRCNNX PyTorch model to a TensorRT engine via
torch_tensorrt, mirroring how vsrife builds its RIFE engines.

Engine cache key matches vsrife's convention so it's easy to reason
about staleness:
    {variant}_{H}x{W}_{precision}_GB10_trt-{trt_version}.ts

Precision policies, tried in this order until one meets the quality bar:
  bf16        -> {torch.bfloat16}
  bf16-mixed  -> {torch.bfloat16, torch.float32}
  fp16-mixed  -> {torch.float16, torch.float32}    (vsrife's default)
  fp32        -> {torch.float32}                   (last-resort baseline)

For Blackwell (GB10) we have working bf16 tensor cores; bf16's larger
exponent range avoids the overflow risk that plain fp16 has on
accumulator-sensitive reductions. We never downcast user-provided
weights — all that changes between policies is which dtype TRT is
allowed to pick when fusing kernels.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import tensorrt as trt
import torch
import torch_tensorrt

from ..extract.arch_spec import VARIANTS, VariantSpec
from ..model.fsrcnnx import FSRCNNX, load_weights_from_npz


PRECISION_POLICIES: dict[str, set] = {
    "bf16":       {torch.bfloat16},
    "bf16-mixed": {torch.bfloat16, torch.float32},
    "fp16-mixed": {torch.float16, torch.float32},
    "fp32":       {torch.float32},
}


@dataclass
class BuildConfig:
    weights_npz: Path
    out_dir: Path
    variant: VariantSpec = VARIANTS["FSRCNNX_x2_8-0-4-1"]
    precision: str = "fp16-mixed"
    sample_h: int = 1080
    sample_w: int = 1920
    workspace_size: int = 0
    # optimization_level=None lets TRT pick its default (typically 3).
    # Explicitly setting 3 has caused intermittent failures in
    # torch_tensorrt 2.11; leaving it None matches vsrife's default.
    optimization_level: int | None = None


def engine_path_for(cfg: BuildConfig, gpu_name: str = "GB10") -> Path:
    return cfg.out_dir / (
        f"{cfg.variant.name}_{cfg.sample_w}x{cfg.sample_h}"
        f"_{cfg.precision}_{gpu_name}_trt-{trt.__version__}.ts"
    )


def build(cfg: BuildConfig) -> Path:
    if cfg.precision not in PRECISION_POLICIES:
        raise ValueError(f"unknown precision policy: {cfg.precision}")

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = engine_path_for(cfg)

    if out_path.exists():
        return out_path

    device = torch.device("cuda")
    model = FSRCNNX(cfg.variant).eval().to(device)
    load_weights_from_npz(model, cfg.weights_npz)

    # `replicate` padding inside Conv2d requires the conv to be
    # CUDA-resident before export.
    sample = torch.zeros(1, 1, cfg.sample_h, cfg.sample_w, device=device, dtype=torch.float32)

    # torch_tensorrt 2.11 keeps the legacy compile path that vsrife uses.
    # Pass-through only the kwargs that are explicitly set — passing
    # `optimization_level=None` triggers a different code path
    # (engine_info packing) than omitting it, and the explicit-None
    # path fails with `ValueError: stoi` on this TRT version.
    program = torch.export.export(model, (sample,))
    compile_kwargs: dict = dict(
        min_block_size=1,
        # Letting TRT mix precisions per-layer is exactly the
        # "fp16 weights, fp32 accumulators where needed" model the
        # user asked for — TRT will accumulate in fp32 inside the
        # tensor cores even when the inputs are bf16/fp16.
        use_explicit_typing=False,
        enabled_precisions=PRECISION_POLICIES[cfg.precision],
    )
    if cfg.optimization_level is not None:
        compile_kwargs["optimization_level"] = cfg.optimization_level
    if cfg.workspace_size:
        compile_kwargs["workspace_size"] = cfg.workspace_size

    compiled = torch_tensorrt.dynamo.compile(program, (sample,), **compile_kwargs)

    torch_tensorrt.save(
        compiled,
        out_path,
        output_format="torchscript",
        inputs=(sample,),
    )
    return out_path


def load(engine_path: Path) -> torch.jit.ScriptModule:
    """Re-hydrate a saved TRT engine into something callable from
    Python.  Returns a torchscript module — call its `.forward(luma)`
    or invoke it like a regular nn.Module."""
    return torch.jit.load(str(engine_path)).eval()
