#!/usr/bin/env python3
"""Consolidated benchmark: for each FSRCNNX variant, time the cuDNN
runner and `ffmpeg + libplacebo` on the same source, and report
PSNR of the cuDNN output vs the libplacebo render.

The libplacebo render is the closest reproducible "ground truth"
for the FSRCNNX shader (it's the same renderer mpv 0.40+ uses);
PSNR(cuDNN vs libplacebo) is the relevant noise figure for users
who care how the cuDNN output deviates from what the original
shader would have produced.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from PIL import Image

from fsrcnnx_cudnn.extract.arch_spec import VARIANTS
from fsrcnnx_cudnn.model.cudnn_runner import FSRCNNXcuDNNRunner


# Per-variant test setup: pick a video + crop/resize so the source
# resolution * variant scale lines up at 4K-ish output.
VARIANT_SETUP = [
    # (variant, source W, source H, video file)
    ("FSRCNNX_x2_8-0-4-1",  1920, 1080, ROOT / "assets/videos/01.mp4"),
    ("FSRCNNX_x2_16-0-4-1", 1920, 1080, ROOT / "assets/videos/01.mp4"),
    ("FSRCNNX_x3_16-0-4-1", 1280,  720, ROOT / "assets/videos/01.mp4"),
    ("FSRCNNX_x4_16-0-4-1",  960,  540, ROOT / "assets/videos/01.mp4"),
]


def extract_y_frames(video: Path, w: int, h: int, n: int, work: Path) -> list[np.ndarray]:
    """ffmpeg-extract n Y-plane frames at WxH from video as raw uint8."""
    raw = work / f"y_{w}x{h}_{n}.raw"
    work.mkdir(parents=True, exist_ok=True)
    if not raw.exists() or raw.stat().st_size != w * h * n:
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
            "-i", str(video),
            "-vf", f"scale={w}:{h}:flags=lanczos,format=gray",
            "-vframes", str(n),
            "-f", "rawvideo", "-pix_fmt", "gray", str(raw),
        ]
        subprocess.run(cmd, check=True)
    blob = raw.read_bytes()
    bpf = w * h
    return [np.frombuffer(blob[i*bpf:(i+1)*bpf], dtype=np.uint8).reshape(h, w).copy() for i in range(n)]


def time_cudnn(runner, frames: list[np.ndarray], device: torch.device, warmup: int = 50) -> dict:
    gpu_frames = [
        torch.from_numpy(f.astype(np.float32) / 255.0).to(device)[None, None].half()
        for f in frames
    ]
    with torch.no_grad():
        for _ in range(warmup):
            _ = runner.forward(gpu_frames[0])
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in gpu_frames]
    ends = [torch.cuda.Event(enable_timing=True) for _ in gpu_frames]
    with torch.no_grad():
        for i, x in enumerate(gpu_frames):
            starts[i].record()
            _ = runner.forward(x)
            ends[i].record()
    torch.cuda.synchronize()
    ms = np.array([s.elapsed_time(e) for s, e in zip(starts, ends)])
    return {"ms_mean": float(ms.mean()), "ms_p95": float(np.percentile(ms, 95)),
            "fps": 1000.0 / float(ms.mean())}


def time_libplacebo(video: Path, shader: Path, src_w: int, src_h: int,
                     scale: int, loops: int = 4) -> dict:
    """ffmpeg + libplacebo: scale source down to (src_w, src_h),
    apply the shader at scale× output, sink to /dev/null. Wall time
    over (loops + 1) replays."""
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-stream_loop", str(loops),
        "-i", str(video),
        "-vf", (
            f"scale={src_w}:{src_h}:flags=lanczos,"
            f"libplacebo=w={src_w*scale}:h={src_h*scale}"
            f":custom_shader_path={shader}"
            ":upscaler=none:downscaler=none"
        ),
        "-an", "-f", "null", "-",
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    wall = time.time() - t0
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise RuntimeError(f"ffmpeg exited {proc.returncode}")
    # Frame count: probe + multiply by replays
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v",
         "-count_frames", "-show_entries", "stream=nb_read_frames",
         "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
        capture_output=True, text=True, check=True,
    )
    n_frames = int(probe.stdout.strip()) * (loops + 1)
    return {"ms_mean": wall * 1000.0 / n_frames,
            "fps": n_frames / wall, "frames": n_frames}


def psnr_cudnn_vs_libplacebo(runner, shader: Path, asset_image: Path,
                              src_w: int, src_h: int, scale: int,
                              work: Path, device: torch.device) -> dict:
    """Render one image through both paths and compute PSNR."""
    # 1. Build source PNG at exactly (src_w, src_h)
    in_png = work / f"src_{src_w}x{src_h}_{asset_image.stem}.png"
    Image.open(asset_image).convert("L").resize(
        (src_w, src_h), Image.Resampling.LANCZOS
    ).save(in_png)

    # 2. libplacebo render
    gt_png = work / f"gt_{runner.variant.name}_{asset_image.stem}.png"
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(in_png),
        "-vf", (f"libplacebo=w={src_w*scale}:h={src_h*scale}"
                f":custom_shader_path={shader}"
                ":upscaler=none:downscaler=none"),
        "-frames:v", "1", "-update", "1", str(gt_png),
    ]
    subprocess.run(cmd, check=True)
    gt = np.asarray(Image.open(gt_png).convert("L"), np.float32) / 255.0

    # 3. cuDNN render on the same input
    inp = np.asarray(Image.open(in_png).convert("L"), np.float32) / 255.0
    x = torch.from_numpy(inp)[None, None].to(device).half()
    with torch.no_grad():
        y = runner.forward(x).clamp(0, 1)
    pred = y[0, 0].cpu().float().numpy()

    diff = pred - gt
    rmse = float(np.sqrt(np.mean(diff * diff)))
    return {"psnr": -20 * np.log10(rmse + 1e-12),
            "max_abs": float(np.abs(diff).max()),
            "mean_abs": float(np.abs(diff).mean())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", type=int, default=240,
                    help="Number of luma frames to time on the cuDNN side.")
    ap.add_argument("--glsl-loops", type=int, default=4,
                    help="Replay count for the libplacebo timing pass.")
    ap.add_argument("--workdir", type=Path, default=ROOT / "build/bench_all")
    args = ap.parse_args()

    args.workdir.mkdir(parents=True, exist_ok=True)
    if not shutil.which("ffmpeg"):
        print("ffmpeg not on PATH", file=sys.stderr)
        return 1

    device = torch.device("cuda")
    asset_image = ROOT / "assets/images/01.jpg"

    print(f"\n  hardware     : {torch.cuda.get_device_name(0)}")
    print(f"  cuDNN runner : fp16 IO, fp16 intermediate, fp32 compute (accumulator)\n")

    rows = []
    for variant_name, src_w, src_h, video in VARIANT_SETUP:
        if not video.exists():
            print(f"  skip {variant_name}: {video} not found")
            continue
        v = VARIANTS[variant_name]
        scale = v.scale
        shader = ROOT / v.glsl_path
        weights = ROOT / f"build/weights/{variant_name}.npz"
        if not weights.exists():
            print(f"  skip {variant_name}: {weights} not found "
                  f"(run tools/extract_weights.py --variant {variant_name})")
            continue

        print(f"=== {variant_name}  source {src_w}×{src_h}  → output {src_w*scale}×{src_h*scale} ===")
        runner = FSRCNNXcuDNNRunner(weights, variant_name, H=src_h, W=src_w, device=device)

        # Collect frames once (cuDNN side)
        frames = extract_y_frames(video, src_w, src_h, args.frames, args.workdir)

        # cuDNN timing
        cu = time_cudnn(runner, frames, device)
        # libplacebo timing
        gl = time_libplacebo(video, shader, src_w, src_h, scale,
                              loops=args.glsl_loops)
        # cuDNN-vs-libplacebo PSNR on a representative image
        ps = psnr_cudnn_vs_libplacebo(runner, shader, asset_image,
                                       src_w, src_h, scale,
                                       args.workdir, device)

        rows.append((variant_name, src_w, src_h, scale, cu, gl, ps))
        print(f"  cuDNN: {cu['ms_mean']:.2f} ms ({cu['fps']:.0f} fps)   "
              f"GLSL: {gl['ms_mean']:.2f} ms ({gl['fps']:.0f} fps)   "
              f"PSNR(cuDNN vs GLSL): {ps['psnr']:.1f} dB\n")
        del runner; torch.cuda.empty_cache()

    print()
    print("=" * 100)
    print("FINAL TABLE")
    print(f"{'variant':<22} {'src':<10} {'tgt':<10} {'cuDNN':>14} {'GLSL':>14} {'speedup':>8} {'PSNR':>10}")
    print("-" * 100)
    for v, sw, sh, s, cu, gl, ps in rows:
        speedup = gl["ms_mean"] / cu["ms_mean"]
        print(f"{v:<22} {sw}×{sh:<5} {sw*s}×{sh*s:<5} "
              f"{cu['ms_mean']:>5.2f} ms ({cu['fps']:>3.0f} fps)  "
              f"{gl['ms_mean']:>5.2f} ms ({gl['fps']:>3.0f} fps)  "
              f"{speedup:>5.2f}× {ps['psnr']:>7.1f} dB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
