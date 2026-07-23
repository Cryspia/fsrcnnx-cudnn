# fsrcnnx-cudnn

Run mpv's hand-tuned FSRCNNX user shaders as a chain of cuDNN
graphs inside a VapourSynth filter graph — typically right after
a RIFE-style frame interpolator.

## Why

In a typical mpv chain that combines a TensorRT-compiled RIFE
interpolator with a libplacebo GLSL shader for super-resolution,
the two stages execute on different APIs (CUDA vs Vulkan) and at
different stages of the pipeline (vapoursynth filter vs
libplacebo render pass that has to land on every vsync). They
end up competing for the same GPU SMs at the same time, and the
context-switching plus vsync-deadline pressure can collapse
achieved frame rate well below what either stage costs alone.

This project moves the SR step into the same vapoursynth chain
as RIFE — same CUDA context, same async prefetch buffer — so it
does not contend with the libplacebo render pass. cuDNN's graph
API also fuses each (Conv + bias + skip + per-channel PReLU)
into a single tensor-core kernel, which is ~2–5× faster than the
GLSL shader path on this hardware (per-channel PReLU is outside
TensorRT's stock conv-epilogue fusion list, so it isn't fast on
that path either — see [LEGACY.md](./LEGACY.md) for that story).

## Variants

Default family: 16-layer.

| Variant                  | SR factor | Use case                                       |
|--------------------------|-----------|------------------------------------------------|
| `FSRCNNX_x2_8-0-4-1`     | 2×        | 8-layer fallback when 16-layer is too slow     |
| `FSRCNNX_x2_16-0-4-1`    | 2×        | 1080p source on 4K display                     |
| `FSRCNNX_x3_16-0-4-1`    | 3×        | 720p  source on 4K display                     |
| `FSRCNNX_x4_16-0-4-1`    | 4×        | 540p  source on 4K display                     |

A built-in `select_variant(target_*, source_*)` picks the right
factor automatically from the display vs source ratio (see Usage
below).

## Benchmarks

Hardware: NVIDIA GB10 (Blackwell aarch64). cuDNN runner numbers
timed end-to-end with CUDA events after warmup; GLSL through
`ffmpeg + libplacebo` over a long video loop. PSNR is the cuDNN
output measured against the libplacebo render of the same shader
on the same input — a direct "how much noise does our path add
relative to the original GLSL" figure.

cuDNN runner numerical format: **fp16 storage and intermediate
tensors, fp32 conv accumulator** (cuDNN's
`compute_data_type=FLOAT` on the conv ops). The same precision
mode mpv's GLSL path effectively runs in.

| Variant            | Source → Target | cuDNN runner          | GLSL through libplacebo | speedup | PSNR (cuDNN vs GLSL) |
|--------------------|-----------------|-----------------------|-------------------------|---------|----------------------|
| 8-layer x2         | 1080p → 4K      | **3.06 ms (326 fps)** | 9.54 ms (105 fps)       | 3.11×   | 55.6 dB              |
| 16-layer x2        | 1080p → 4K      | **5.21 ms (192 fps)** | 15.57 ms (64 fps)       | 2.99×   | 55.7 dB              |
| 16-layer x3        | 720p  → 4K      | **2.76 ms (362 fps)** | 11.83 ms (85 fps)       | 4.28×   | 55.5 dB              |
| 16-layer x4        | 540p  → 4K      | **1.66 ms (602 fps)** | 10.01 ms (100 fps)      | 6.03×   | 55.5 dB              |

PSNR ≥ 55 dB across all variants is well past the
"imperceptible" threshold (typically ≥ 40 dB).

### vsfunc end-to-end (4K YUV420P10 output)

The kernel-benchmark table above measures the cuDNN runner alone.
The `fsrcnnx_yuv` column is what mpv viewers actually pay per output
frame: cuDNN luma SR + chroma upsample + vapoursynth plane I/O.
Default chroma kernel is `Lanczos`. The GLSL column repeats the
kernel-benchmark figures for direct comparison.

| Variant            | Source → Target | cuDNN runner | **`fsrcnnx_yuv`** | GLSL via libplacebo | vsfunc vs GLSL |
|--------------------|-----------------|-------------:|------------------:|--------------------:|---------------:|
| 8-layer x2         | 1080p → 4K      |   3.06 ms    |   **8.17 ms**     |     9.54 ms         |   1.17×        |
| 16-layer x2        | 1080p → 4K      |   5.21 ms    |   **10.42 ms**    |    15.57 ms         |   **1.49×**    |
| 16-layer x3        | 720p  → 4K      |   2.76 ms    |   **6.92 ms**     |    11.83 ms         |   **1.71×**    |
| 16-layer x4        | 540p  → 4K      |   1.66 ms    |   **5.42 ms**     |    10.01 ms         |   **1.85×**    |

8-layer x2 is the closest case (~17% edge); bigger / higher-scale
variants pull ahead 1.5×–1.85×. Beyond the wall-time numbers,
running SR through vapoursynth (vs. as a libplacebo GLSL pass in
mpv's display chain) lets it pre-render ahead of vsync and frees
the `glsl-shaders=` slot — see [PERFORMANCE.md](./PERFORMANCE.md)
for the reasoning.

#### Choice of chroma kernel

Default `Lanczos` is the recommended choice on every system we've
benchmarked, including DGX Spark. zimg's NEON / AVX2 / AVX-512 path
runs chroma on CPU concurrently with the cuDNN luma SR on GPU — total
wall time is `max(CPU_chroma, GPU_SR)`, not their sum. After warmup
all kernels land within ~10% of each other.

Pass `chroma_kernel="Bicubic"` only when `fsrcnnx_yuv` is chained
with other CPU-heavy filters at high frame rate and you've measured
CPU bandwidth being the bottleneck — routing chroma through GPU
`F.interpolate` frees the CPU for the other filters' plane I/O. See
[PERFORMANCE.md](./PERFORMANCE.md#chroma-kernel-comparison-gb10) for
per-variant numbers and the warmup methodology.

For the highest-quality chroma — at the cost of a bit of speed —
pass `chroma_kernel="KrigBilateral"`. This routes chroma through a
CUDA port of [`KrigBilateral.glsl`](https://gist.github.com/igv/a015fc885d5c22e6891820ad89555637)
(Shiandow / igv's luma-guided kriging upscaler, the de-facto chroma
shader in the mpv community). It's the slowest of the available
options (~0.5 ms at 4K 4:2:0 vs ~0.1 ms for Bicubic) and ~1.8×
slower than running the original Vulkan GLSL inside mpv — but
visually identical to it. Recommended on any contemporary discrete
GPU with headroom in its frame budget. See
[PERFORMANCE.md](./PERFORMANCE.md#chroma-kernels) for the per-kernel
breakdown.

The CUDA kernel JIT-compiles via `nvcc` on first use (~18 s) and
caches the resulting `.so` under `~/.cache/torch_extensions/`.
Subsequent runs load it instantly. If first-playback stall is a
problem, trigger the compile ahead of time:

    python -c "from fsrcnnx_cudnn.chroma_krig import precompile; precompile()"

Requires `nvcc` (CUDA toolkit) and `ninja` (`pip install ninja`) on
`$PATH`.

## Quickstart — installing a release into mpv

If you don't want to build the weights yourself, grab the
pre-built release archive and drop it into your mpv config.

```bash
# 1. Download the release archive (replace VERSION when there is one).
curl -fsSL -o /tmp/fsrcnnx-cudnn.tar.gz \
    https://github.com/Cryspia/fsrcnnx-cudnn/releases/download/VERSION/fsrcnnx-cudnn-bundle.tar.gz

# 2. Extract under mpv's scripts/ directory. (Honors $MPV_HOME if set,
#    otherwise lives at ~/.config/mpv on Linux/macOS, %APPDATA%\mpv on Windows.)
mkdir -p ~/.config/mpv/scripts
tar -xzf /tmp/fsrcnnx-cudnn.tar.gz -C ~/.config/mpv/scripts/
```

That's it — no `mpv.conf` edits needed. The bundle ships a lua
script (`main.lua`) that mpv auto-loads from `scripts/`.
On every file load it:

1. Reads the source video's `(width, height)` and the display's
   `(display-width, display-height)` from mpv.
2. Computes an **aspect-preserving** target — the larger axis of
   an ultrawide / portrait display is ignored, since the video
   gets letterboxed/pillarboxed there and the extra area isn't
   actually used. So a 16:9 1080p source on a 21:9 5120×2160
   display gets variant x2 (effective 2× scale to 3840×2160),
   not x3 (which would target the full 5120 and waste compute on
   the unrendered margins).
3. Generates `fsrcnnx_current.vpy` with that target baked in.
4. Appends `@fsrcnnx:vapoursynth=fsrcnnx_current.vpy` to mpv's
   `vf` chain — composes cleanly with anything else you have in
   `mpv.conf` (RIFE etc.).

If mpv's display auto-detection picks the wrong monitor (multi-
display setups, virtual displays, weirder cases), override with
environment variables before launching mpv:

```bash
export FSRCNNX_TARGET_W=3840
export FSRCNNX_TARGET_H=2160
# Optional: FSRCNNX_FAMILY=8-layer  to use the smaller model
# Optional: FSRCNNX_DISABLE=1       to bypass entirely
mpv ...
```

Files extracted to `~/.config/mpv/scripts/fsrcnnx-cudnn/`:

```
fsrcnnx-cudnn/
├── main.lua         # mpv lua script — auto-detect + write vpy + set vf
├── fsrcnnx_sr.vpy           # static fallback .vpy (used when not loading via lua)
├── fsrcnnx_current.vpy      # ← regenerated by the lua on each file-load (gitignored)
├── fsrcnnx_cudnn/           # the Python package (so the vpy can import it)
└── weights/
    ├── FSRCNNX_x2_8-0-4-1.npz
    ├── FSRCNNX_x2_16-0-4-1.npz
    ├── FSRCNNX_x3_16-0-4-1.npz
    └── FSRCNNX_x4_16-0-4-1.npz
```

cuDNN graphs are built lazily on the first frame mpv plays.
There is no engine artifact to manage per shape / per GPU / per
cuDNN version — the heuristic engine picks tactics for whatever
GPU the runner runs on, on first call.

Required Python packages on the system (cuDNN frontend, etc.) —
see [Install Python deps](#install-python-deps).

### If you don't want the lua script

If you'd rather configure things manually, the bundle also
includes a static `fsrcnnx_sr.vpy` that doesn't need lua:

```bash
# Add to mpv.conf:
echo 'vf=vapoursynth=~~/scripts/fsrcnnx-cudnn/fsrcnnx_sr.vpy' \
    >> ~/.config/mpv/mpv.conf
# Set target dims via env vars (default 4K).
export FSRCNNX_TARGET_W=3840
export FSRCNNX_TARGET_H=2160
mpv ...
```

The static path doesn't pick up display dimensions automatically
or update on file load, so you have to set the env vars yourself.

## If you want to convert + test the weights yourself

This is the dev / debugging path; if the release archive works
for you, skip to "Use in your own mpv VapourSynth chain" below.

> Note: the project's `assets/` directory is gitignored — the
> validation and benchmark scripts read test images / videos from
> there, but we don't redistribute the ones we use locally. Drop
> your own at `assets/images/01.jpg` … `06.jpg` (any natural-image
> stills) and `assets/videos/01.mp4` (any short clip; the bench
> script uses it by default for x2 / x3 / x4 timings, rescaling
> to each variant's source resolution). See `ASSETS.md` for the
> full filename map.

```bash
# Pick a variant: x2_8-0-4-1, x2_16-0-4-1, x3_16-0-4-1, x4_16-0-4-1
V=FSRCNNX_x2_16-0-4-1

# 1. Extract weights from the pinned .glsl into a .npz.
python tools/extract_weights.py --variant $V

# 2. (Recommended) Verify the cuDNN runner reproduces the PyTorch
#    reference, for every variant + asset. No ffmpeg/libplacebo needed,
#    so it stays valid across torch / cuDNN / cudnn-frontend upgrades.
#    Pass criterion: PSNR >= 60 dB (baseline is 71-76 dB).
python tools/validate_runner.py

# 3. (Optional) Validate the PyTorch model matches libplacebo on
#    every project test image. Pass criterion: PSNR >= 45 dB.
#    NOTE: this compares against a live `ffmpeg + libplacebo` render.
#    A newer system libplacebo (e.g. 6.338) lifts textured-image shader
#    output by a near-uniform ~0.036, which drags this comparison to
#    ~28 dB and reports a FALSE FAIL — the SR code is fine (verified by
#    step 2). Prefer validate_runner.py for upgrade verification.
python tools/validate_pytorch.py --variant $V

# 4. (Optional) End-to-end vapoursynth wrapper test (also libplacebo-based;
#    same caveat as step 3).
python tools/test_vsfunc.py

# 5. Throughput + PSNR table for all 4 variants in one shot.
python tools/benchmark_all.py
```

## Install Python deps

```bash
pip install \
    torch 'cuda-version>=12' \
    nvidia-cudnn-frontend 'nvidia-cudnn-cu13>=9.19' \
    numpy pillow vapoursynth ninja
```

`ninja` is used by ``torch.utils.cpp_extension.load_inline`` to compile
the KrigBilateral CUDA kernels on first call (~10–20 s one-time cost,
cached under ``~/.cache/torch_extensions`` afterwards). Drop it if you
don't plan to use ``chroma_kernel='KrigBilateral'``.

For weight extraction (only when not using a release `.npz`) and
the libplacebo ground-truth validator:

```bash
pip install opencv-python-headless
# `ffmpeg` (with libplacebo enabled) on PATH is required for
# `tools/validate_pytorch.py` and `tools/benchmark_all.py`.
```

## Use in your own mpv VapourSynth chain

### Drop-in `.vpy` that just does FSRCNNX

This is the same `examples/fsrcnnx_sr.vpy` the release bundle
ships with. It auto-discovers its weights and python package
relative to its own location, and reads target resolution from
env vars.

```python
# fsrcnnx_sr.vpy
import os
import sys
from pathlib import Path

import vapoursynth as vs

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fsrcnnx_cudnn.vsfunc import fsrcnnx_yuv_auto

TARGET_W = int(os.environ.get("FSRCNNX_TARGET_W", "3840"))
TARGET_H = int(os.environ.get("FSRCNNX_TARGET_H", "2160"))
FAMILY   = os.environ.get("FSRCNNX_FAMILY", "16-layer")

clip = video_in
clip = fsrcnnx_yuv_auto(
    clip,
    weights_dir=HERE / "weights",
    target_width=TARGET_W,
    target_height=TARGET_H,
    family=FAMILY,
)
clip.set_output()
```

`select_variant` rules. The ratio is `min(target_w/source_w,
target_h/source_h)` — the **aspect-preserving** scale, so an
ultrawide display playing 16:9 content doesn't over-trigger SR
on the unrendered margins.

| effective ratio | variant chosen        |
|-----------------|-----------------------|
| `< 1.3`         | none (pass-through)   |
| `1.3 – 2.5`     | x2                    |
| `2.5 – 3.5`     | x3                    |
| `≥ 3.5`         | x4                    |

### Chaining with RIFE / other filters

The wrapper composes with anything else in the vapoursynth
chain. For example, with vsrife in front:

```python
import sys, vapoursynth as vs
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fsrcnnx_cudnn.vsfunc import fsrcnnx_yuv_auto

clip = video_in
# (RIFE / denoise / whatever — use the result here.)
clip = fsrcnnx_yuv_auto(
    clip,
    weights_dir=HERE / "weights",
    target_width=int(os.environ.get("FSRCNNX_TARGET_W", "3840")),
    target_height=int(os.environ.get("FSRCNNX_TARGET_H", "2160")),
)
clip.set_output()
```

### Manual variant selection

If you want explicit control instead of letting `select_variant`
pick:

```python
from fsrcnnx_cudnn.vsfunc import fsrcnnx_yuv

clip = fsrcnnx_yuv(
    clip,
    weights_npz="/path/to/FSRCNNX_x3_16-0-4-1.npz",
    variant="FSRCNNX_x3_16-0-4-1",
    target_width=3840, target_height=2160,
    min_ratio=2.3,    # match the variant's WHEN threshold (x2_8=1.3, x2_16=1.4, x3=2.3, x4=3.3)
)
```

Each runner instance is built for a fixed input shape; pass a
clip of a different resolution and it raises immediately. The
wrapper caches runners by `(weights, variant, H, W)`, so multiple
shapes within one session are fine.

## Architecture notes

All variants share an identical 4-stage topology with B parallel
feature/mapping branches (B = D / 4 = 2 for the 8-layer family,
4 for the 16-layer family):

| Layer            | Inputs                | Conv shape       | PReLU              |
|------------------|-----------------------|------------------|--------------------|
| feature_1..B     | LUMA (1)              | (4, 1, 5, 5)     | no                 |
| mapping_s_b      | concatenated (4B)     | (4, 4B, 3, 3)    | yes (linear on x3/x4 stage 4) |
| residual_1..B    | MODEL_1..B (4B)       | (4, 4B, 1, 1)    | yes; x3/x4 also have a shared input PReLU |
| sub_pixel_conv_i | RES_1..B (4B)         | (k, 4B, 3, 3)    | no                 |
| (aggregation)    | depth-to-space ×scale |                  |                    |

For x2 there's one sub_pixel_conv with k=4 (= 2²). For x3 there
are 3 sub_pixel convs with k=3 each. For x4 there are 4 with k=4
each. In every case the total channels into pixel-shuffle =
scale².

A few details worth knowing:

1. **Feature passes are linear.** FSRCNNX puts the first PReLU
   on the output of `mapping_1`, not on the feature passes
   themselves.
2. **Boundary handling.** mpv/libplacebo's `texOff` clamps to
   the nearest edge pixel on out-of-bounds reads. We replicate
   that by padding the input once (replicate-mode, by 7 px each
   side = the cumulative receptive field) and running all
   interior convs in valid mode. PSNR vs libplacebo unchanged
   from per-layer replicate.
3. **Pixel-shuffle channel order.** The aggregation pass picks
   `channel = sub_x*r + sub_y` (column-major sub-pixel index),
   whereas `nn.PixelShuffle` uses `channel = sub_y*r + sub_x`
   (row-major). We permute conv-output channels with
   `P[i] = (i % r) * r + (i // r)` right before
   `PixelShuffle(r)` so the model produces shader-equivalent
   output without modifying any weight.

x3 / x4 add two architectural quirks vs x2:

4. **mapping stage 4 is linear** (no PReLU). The activation that
   stage 4 lacks gets applied as the residual-input PReLU (next
   point).
5. **Residual has a per-channel input PReLU** with slopes shared
   across all 4 residual branches. Mathematically: a single
   PReLU with 4*B slopes on the mapping_4 output before each
   residual conv.

## cuDNN runner architecture

The runner builds **one cuDNN graph per conv layer** — seven
graphs total for the 8-layer and 16-layer x2 variants
(1 feature + 4 mappings + 1 residual + 1 sub-pixel). For x3/x4
there's one extra graph for the residual input PReLU (eight
total). Each conv graph contains exactly one conv + its epilogue
ops; cuDNN's heuristic engine fuses them into a single
tensor-core kernel.

Three architectural decisions had to be made for this to work:

1. **NHWC layout, not NCHW.** cuDNN's tensor-core conv engines
   require channels-last. The first probe at NCHW silently
   picked a non-tensor-core fallback that produced numerically
   *wrong* output for our small channel counts (max abs diff
   0.4). NHWC matches PyTorch byte-for-byte and unlocks tensor
   cores.

2. **Combine parallel branches into single fatter convs.** The
   natural "two parallel Conv 1→4 features" produces sub-aligned
   channel counts that fall off the tensor-core path entirely
   (single 1→4 conv was 6.6 ms with 65 MiB workspace). Widening
   to 1→4B by concatenating the parallel branches' weights
   drops it to 0.28 ms with 0 workspace. So at runtime we
   pre-combine: `feature` is one 1→4B conv, `mapping` is
   4B→4B per stage, `residual` is 4B→4B, sub_pixel is
   4B→scale². Mathematically identical — just
   `cat(W_1, ..., W_B, dim=0)`.

3. **One graph per conv, not one big graph.** cuDNN 9.19 refuses
   to fuse a graph with > 1 conv (the heuristic prints
   `mmaNodeCount > 1 && !MATMUL_DESCRIPTOR`). So we build the
   per-conv graphs and call them in sequence. Per-graph
   dispatch is ~13 µs; total dispatch cost is < 100 µs / frame,
   negligible vs the savings from PReLU fusion.

The boundary pre-pad, the slice between feature and residual,
and the final pixel-shuffle stay in PyTorch — they're
microsecond-scale next to the graph kernels.

The artifact we ship is just the `.npz` weights. No per-arch
engine binary, no per-cuDNN-version coupling — cuDNN's heuristic
picks tactics on first call for whatever GPU the runner runs on.

### x3/x4 footnote: the cuDNN-9.19 fusion bug

Conceptually the residual graph for x3/x4 should be: input
PReLU → conv → bias → skip add → output PReLU. cuDNN happily
*compiles* this, but on Blackwell sm_120 it produces
**numerically wrong** output (we measured max abs ≈ 0.14 on a
trivial test). Pulling the input PReLU out into its own
single-op graph and feeding the result to the residual graph
restores correctness. The extra dispatch costs ~13 µs / frame —
inside the noise. Worth being aware of if you write your own
cuDNN-frontend code and assume "it compiles, therefore it's
right."

## Project layout

```
fsrcnnx-cudnn/
├── shaders/                          # pinned upstream .glsl, sha256 in arch_spec
├── src/fsrcnnx_cudnn/
│   ├── extract/{arch_spec,parse_glsl}.py     # GLSL → PyTorch-shaped weights
│   ├── model/
│   │   ├── fsrcnnx.py                        # PyTorch reference model
│   │   └── cudnn_runner.py                   # production cuDNN-graph chain
│   ├── validate/render_glsl.py               # ffmpeg+libplacebo ground truth
│   ├── vsfunc.py                             # vapoursynth helpers (luma + yuv + auto)
│   └── legacy/{build_trt,export_onnx}.py     # TensorRT path; see LEGACY.md
├── tools/                                    # CLI wrappers (extract / validate / benchmark / test)
│   └── legacy/{build_trt,export_onnx}.py
├── examples/
│   ├── fsrcnnx_sr.vpy                        # static drop-in vapoursynth script (env-var target)
│   └── main.lua                      # mpv lua: auto-detect target + regenerate vpy per-file
├── assets/                                   # local test images + videos (gitignored)
└── LEGACY.md                                 # the TensorRT-path story
```

## Open follow-ups

- **Cross-architecture verification.** We've only tested on
  GB10 (`sm_120`). cuDNN's heuristic engine should adapt to
  other Blackwell / Hopper / Ampere GPUs without code changes,
  but if you're on a different architecture and something looks
  off, please open an issue with the variant + GPU + cuDNN
  version. Patches welcome — the runner code lives in one file
  (`src/fsrcnnx_cudnn/model/cudnn_runner.py`) and the
  per-variant arch is in `src/fsrcnnx_cudnn/extract/arch_spec.py`.
- **CUDA Graph capture** for the per-frame chain. Per-graph
  dispatch is ~13 µs; capturing the whole chain into a CUDA
  Graph would drop end-to-end overhead to a single launch.
- **Pre-combine weights once at .npz load time** to skip the
  small per-runner-construction `np.concatenate`. Only matters
  at script-load time; not per-frame.
- **fp8 storage with explicit per-tensor scaling.** A quick
  experiment swapping the cuDNN graph's `io_data_type` to
  `FP8_E4M3` / `FP8_E5M2` (fp32 accumulator unchanged) gives
  ~1.4–1.6× over fp16 on Blackwell tensor cores, but naive use
  produces NaNs on roughly half the output: PReLU's negative
  branch and the residual add both push activations outside
  fp8's representable range. Making this work requires per-conv
  amax calibration and explicit scale tensors in the cuDNN
  graph (the [FE FP8 fwd MHA sample](https://github.com/NVIDIA/cudnn-frontend/blob/main/samples/python/50_scaled_dot_product_attention_fp8_fwd.ipynb)
  has the pattern). End-to-end PSNR vs fp32 reference under
  naive scaling lands around 30–40 dB — well below the 67 dB
  fp16 baseline — so the engineering cost only pays off if a
  caller actually needs the latency headroom over fp16's
  already 142–441 fps numbers.

## Shader sources

| Shader file                       | Source                                                                                                       |
|-----------------------------------|--------------------------------------------------------------------------------------------------------------|
| `FSRCNNX_x2_8-0-4-1.glsl`         | [igv/FSRCNN-TensorFlow release 1.1 (official)](https://github.com/igv/FSRCNN-TensorFlow/releases/tag/1.1)    |
| `FSRCNNX_x2_16-0-4-1.glsl`        | [igv/FSRCNN-TensorFlow release 1.1 (official)](https://github.com/igv/FSRCNN-TensorFlow/releases/tag/1.1)    |
| `FSRCNNX_x3_16-0-4-1.glsl`        | [`awused/dotfiles`](https://github.com/awused/dotfiles/tree/master/mpv/.config/mpv/shaders/fsrcnnx) mirror   |
| `FSRCNNX_x4_16-0-4-1.glsl`        | [`awused/dotfiles`](https://github.com/awused/dotfiles/tree/master/mpv/.config/mpv/shaders/fsrcnnx) mirror   |

The igv project (igv, 2017–2021) released x2 in two depths
officially. x3 and x4 are not in any igv release at the time of
writing; we use the awused/dotfiles mirror, which preserves the
upstream form. SHA-256 hashes pinned in
`src/fsrcnnx_cudnn/extract/arch_spec.py`.

## Legacy: TensorRT engine path

The first version of this project compiled the model as a
TensorRT torchscript engine. That path is preserved under
`legacy/` for reference and reproducible benchmarks but is no
longer the recommended way to run the project. See
[LEGACY.md](./LEGACY.md) for the full story (why we switched,
performance numbers, how to use it if you still want to).

## License

LGPL-3.0-or-later, matching the upstream FSRCNNX shaders. The
shader files in `shaders/` are verbatim copies of the upstream
LGPL-3.0-licensed shaders and retain their original headers; the
project code is also offered under LGPL-3.0-or-later. See
`LICENSE` for the full text.
