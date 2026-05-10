"""Render an image through the FSRCNNX shader using ffmpeg + libplacebo.

libplacebo is the same render backend mpv 0.40+ uses (`vo=gpu-next`),
so its execution of the user shader is the closest reproducible
ground truth we can get without standing up a full mpv instance.

The libplacebo filter requires output > 1.3 × input in both axes for
the FSRCNNX `//!WHEN` gate to fire; we ask for 2× output to match
the shader's `//!WIDTH LUMA.w 2 *`.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


def render_with_libplacebo(
    input_png: Path,
    output_png: Path,
    shader_path: Path,
    scale: int = 2,
) -> None:
    """Render `input_png` through `shader_path` at `scale`× resolution.
    `scale` must match the shader's intended factor (2/3/4)."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not on PATH")
    in_img = Image.open(input_png)
    w, h = in_img.size

    # libplacebo's internal scaling is opaque; we explicitly disable
    # `upscaler` and `downscaler` so any spatial change comes from the
    # shader itself.
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-i",
        str(input_png),
        "-vf",
        (
            f"libplacebo=w={w*scale}:h={h*scale}"
            f":custom_shader_path={shader_path}"
            ":upscaler=none:downscaler=none"
        ),
        "-frames:v",
        "1",
        "-update",
        "1",
        str(output_png),
    ]
    subprocess.run(cmd, check=True)


def luma_to_float(img: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(img, np.ndarray):
        arr = img
    else:
        arr = np.asarray(img.convert("L"))
    return arr.astype(np.float32) / 255.0


def diff_stats(pred: np.ndarray, gt: np.ndarray) -> dict:
    diff = pred - gt
    abs_d = np.abs(diff)
    rmse = float(np.sqrt(np.mean(diff * diff)))
    psnr = float(-20 * np.log10(rmse + 1e-12))
    return {
        "max_abs": float(abs_d.max()),
        "mean_abs": float(abs_d.mean()),
        "rmse": rmse,
        "psnr": psnr,
    }
