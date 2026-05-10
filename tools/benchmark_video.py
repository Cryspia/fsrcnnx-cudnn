#!/usr/bin/env python3
"""Benchmark per-frame GPU cost of FSRCNNX SR.

Two paths, both timed end-to-end on the same input video:

  GLSL  : ffmpeg + libplacebo applies the shader frame by frame to
          2× output (so the //!WHEN OUTPUT/LUMA > 1.3 gate fires) and
          sinks to /dev/null. Wall time over many frames; the
          ~1.5–2 s libplacebo Vulkan-init cost is amortized by
          looping the input video.

  TRT   : load the engine, copy the same number of luma frames to
          GPU once, run engine() under CUDA events with a generous
          warmup. Pure inference cost.

The numbers are comparable because both measure the per-frame GPU
work the SR step adds. They are NOT a proxy for "wall fps" inside a
real player chain — that depends on what else is on the GPU.

Earlier versions of this script used `mpv --vo=null --untimed` for
the GLSL path. That path silently skipped the shader because
`vo=null` does no rendering and `vf=scale` pre-matched OUTPUT to
LUMA so the WHEN gate failed; the resulting timing was just
decode+vf-chain overhead, not shader cost.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import torch_tensorrt  # noqa: F401

from fsrcnnx_cudnn.vsfunc import _load_engine, _parse_engine_shape
from fsrcnnx_cudnn.model.cudnn_runner import FSRCNNXcuDNNRunner


def extract_y_frames(video: Path, out_dir: Path, count: int, w: int, h: int) -> list[np.ndarray]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / "frames.raw"
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(video),
        "-vf", f"scale={w}:{h}:flags=lanczos,format=gray",
        "-vframes", str(count),
        "-f", "rawvideo", "-pix_fmt", "gray",
        str(raw),
    ]
    subprocess.run(cmd, check=True)
    blob = raw.read_bytes()
    bytes_per_frame = w * h
    frames = []
    for i in range(count):
        frame = np.frombuffer(blob[i*bytes_per_frame:(i+1)*bytes_per_frame], dtype=np.uint8).copy()
        frames.append(frame.reshape(h, w))
    return frames


def benchmark_cudnn(weights_npz: Path, variant: str,
                     frames: list[np.ndarray], device: torch.device, h: int, w: int,
                     warmup_iters: int = 50) -> dict:
    runner = FSRCNNXcuDNNRunner(weights_npz, variant, H=h, W=w, device=device)
    gpu_frames = [
        torch.from_numpy(f.astype(np.float32) / 255.0).to(device)[None, None].half()
        for f in frames
    ]
    with torch.no_grad():
        for _ in range(warmup_iters):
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
    per_frame_ms = np.array([s.elapsed_time(e) for s, e in zip(starts, ends)])
    return {
        "ms_per_frame_mean": float(per_frame_ms.mean()),
        "ms_per_frame_p50":  float(np.percentile(per_frame_ms, 50)),
        "ms_per_frame_p95":  float(np.percentile(per_frame_ms, 95)),
        "fps": 1000.0 / float(per_frame_ms.mean()),
        "n_iters": len(per_frame_ms),
    }


def benchmark_trt(engine_path: Path, frames: list[np.ndarray], device: torch.device,
                  warmup_iters: int = 50) -> dict:
    engine = _load_engine(engine_path, device)
    gpu_frames = [
        torch.from_numpy(f.astype(np.float32) / 255.0).to(device)[None, None]
        for f in frames
    ]

    # Plenty of warmup so cudnn algorithm selection, TRT context setup,
    # and any one-time graph captures are all done before timing.
    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = engine(gpu_frames[0])
    torch.cuda.synchronize()

    # CUDA events give per-iteration GPU time without Python overhead.
    starts = [torch.cuda.Event(enable_timing=True) for _ in gpu_frames]
    ends = [torch.cuda.Event(enable_timing=True) for _ in gpu_frames]
    with torch.no_grad():
        for i, x in enumerate(gpu_frames):
            starts[i].record()
            _ = engine(x)
            ends[i].record()
    torch.cuda.synchronize()
    per_frame_ms = np.array([s.elapsed_time(e) for s, e in zip(starts, ends)])
    return {
        "ms_per_frame_mean": float(per_frame_ms.mean()),
        "ms_per_frame_p50":  float(np.percentile(per_frame_ms, 50)),
        "ms_per_frame_p95":  float(np.percentile(per_frame_ms, 95)),
        "fps": 1000.0 / float(per_frame_ms.mean()),
        "n_iters": len(per_frame_ms),
    }


def benchmark_glsl_libplacebo(video: Path, shader: Path, out_w: int, out_h: int,
                               loops: int = 4) -> dict:
    """ffmpeg + libplacebo applies `shader` frame-by-frame to 2× output;
    -stream_loop replays the input several times to amortize the
    one-time Vulkan-device init."""
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-stream_loop", str(loops),
        "-i", str(video),
        "-vf", (
            f"libplacebo=w={out_w}:h={out_h}"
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

    # Probe input frame count so we can compute frames=loops*nb_frames.
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v",
         "-count_frames", "-show_entries", "stream=nb_read_frames",
         "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
        capture_output=True, text=True, check=True,
    )
    n_frames = int(probe.stdout.strip()) * (loops + 1)
    return {
        "ms_per_frame": wall * 1000.0 / n_frames,
        "fps": n_frames / wall,
        "wallclock_s": wall,
        "frames": n_frames,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", type=Path, default=ROOT / "assets/videos/01.mp4")
    ap.add_argument("--engine", type=Path,
                    default=ROOT / "build/engines/FSRCNNX_x2_8-0-4-1_1920x1080_fp16-mixed_GB10_trt-10.15.1.29.ts")
    ap.add_argument("--shader", type=Path, default=ROOT / "shaders/FSRCNNX_x2_8-0-4-1.glsl")
    ap.add_argument("--frames", type=int, default=240,
                    help="number of luma frames to time on the TRT side")
    ap.add_argument("--glsl-loops", type=int, default=8,
                    help="how many times to loop the input video for the GLSL path "
                         "(amortizes libplacebo's ~1.5s vulkan init)")
    ap.add_argument("--workdir", type=Path, default=ROOT / "build/bench")
    args = ap.parse_args()

    h, w = _parse_engine_shape(args.engine)
    print(f"engine : {args.engine.name}  ({w}x{h})")
    print(f"shader : {args.shader.name}")
    print(f"video  : {args.video}")
    print()

    frames = extract_y_frames(args.video, args.workdir, args.frames, w, h)
    device = torch.device("cuda")

    # Infer variant + weights path from the engine filename
    name = args.engine.name
    variant = "FSRCNNX_x2_16-0-4-1" if "16-0-4-1" in name else "FSRCNNX_x2_8-0-4-1"
    weights = ROOT / f"build/weights/{variant}.npz"

    print("--- TRT engine (CUDA events, with warmup) ---")
    trt_stats = benchmark_trt(args.engine, frames, device)
    print(f"  ms/frame mean {trt_stats['ms_per_frame_mean']:.2f}  "
          f"p50 {trt_stats['ms_per_frame_p50']:.2f}  "
          f"p95 {trt_stats['ms_per_frame_p95']:.2f}    fps {trt_stats['fps']:.1f}")
    print()

    print("--- cuDNN runner (CUDA events, with warmup) ---")
    cudnn_stats = benchmark_cudnn(weights, variant, frames, device, h=h, w=w)
    print(f"  ms/frame mean {cudnn_stats['ms_per_frame_mean']:.2f}  "
          f"p50 {cudnn_stats['ms_per_frame_p50']:.2f}  "
          f"p95 {cudnn_stats['ms_per_frame_p95']:.2f}    fps {cudnn_stats['fps']:.1f}")
    print()

    print(f"--- GLSL shader (ffmpeg + libplacebo, {args.glsl_loops + 1}× video loop) ---")
    glsl_stats = benchmark_glsl_libplacebo(args.video, args.shader, w * 2, h * 2,
                                            loops=args.glsl_loops)
    print(f"  {glsl_stats['frames']} frames in {glsl_stats['wallclock_s']:.2f} s    "
          f"ms/frame {glsl_stats['ms_per_frame']:.2f}    fps {glsl_stats['fps']:.1f}")
    print()
    print(f"speedup (cuDNN vs TRT):  {trt_stats['ms_per_frame_mean']/cudnn_stats['ms_per_frame_mean']:.2f}×")
    print(f"speedup (cuDNN vs GLSL): {glsl_stats['ms_per_frame']/cudnn_stats['ms_per_frame_mean']:.2f}×")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
