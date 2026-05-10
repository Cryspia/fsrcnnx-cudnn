# fsrcnnx_sr.vpy — drop-in FSRCNNX super-resolution for mpv.
#
# Layout this script expects (everything self-contained next to it):
#
#   <here>/fsrcnnx_sr.vpy              ← this file
#   <here>/fsrcnnx_cudnn/              ← the python package
#   <here>/weights/FSRCNNX_*.npz       ← weights for x2 / x3 / x4
#
# Drop the entire directory under your mpv config, e.g.
#   ~/.config/mpv/scripts/fsrcnnx-cudnn/
# and reference it from mpv.conf:
#   vf=vapoursynth=~~/scripts/fsrcnnx-cudnn/fsrcnnx_sr.vpy
#
# Target resolution selection (the upscale ratio):
#   FSRCNNX_TARGET_W and FSRCNNX_TARGET_H environment variables
#   override the defaults below. Set them in the shell that
#   launches mpv, or via a wrapper script that detects the display.
import os
import sys
from pathlib import Path

import vapoursynth as vs

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fsrcnnx_cudnn.vsfunc import fsrcnnx_yuv_auto


# Default target = 4K; override per-launch via env vars.
TARGET_W = int(os.environ.get("FSRCNNX_TARGET_W", "3840"))
TARGET_H = int(os.environ.get("FSRCNNX_TARGET_H", "2160"))

# Family selection. "16-layer" for best quality (recommended);
# "8-layer" is a fallback if the GPU is too slow for 16-layer at
# the source resolution of your content.
FAMILY = os.environ.get("FSRCNNX_FAMILY", "16-layer")


clip = video_in
clip = fsrcnnx_yuv_auto(
    clip,
    weights_dir=HERE / "weights",
    target_width=TARGET_W,
    target_height=TARGET_H,
    family=FAMILY,
)
clip.set_output()
