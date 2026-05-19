# Performance notes

Detailed measurements + analysis behind the headline numbers in the
[main README](./README.md). Not needed to use the project — only if
you're picking a chroma kernel for an unusual hardware/chain setup,
or looking for the floor / why-this-matters reasoning.

[简体中文](./PERFORMANCE.zh-CN.md)

## vsfunc wrapper rewrite — where ~30 ms went

| Path                                       | 4K out / frame | Notes                                            |
|--------------------------------------------|---------------:|--------------------------------------------------|
| Naive vsfunc (pre-2026 implementations)    |   ~30 ms       | CPU normalize/denormalize + per-plane sync       |
| `fsrcnnx_yuv` after the helper rewrite     |    5–11 ms     | GPU normalize + int16 direct buffer write        |

The 3-4× speedup applies to **every chroma kernel**, not just the
default. Source planes upload, GPU normalize on a single pass, run
the cuDNN runner on luma, quantize to int16, and download via a
`torch.from_numpy(buffer.view(np.int16)).copy_(gpu_tensor)` trick
that *aliases* the vapoursynth destination buffer — no
`.cpu().numpy().astype(uint16).copyto(dst)` chain that bounces 4K
data through CPU memory three times. The bounce alone costs
~25 ms / frame on a 20-core ARM, vs ~5 ms direct.

The remaining ~5 ms / 4K frame is split between the cuDNN engine
(~3 ms) and the vapoursynth frame buffer first-touch (~2 ms —
paging in 12 MB of fresh output frame memory). This is the floor
for any vsfunc producing 4K output on this hardware.

## Chroma kernels

`fsrcnnx_yuv(..., chroma_kernel=...)` accepts three classes of chroma
upscaler, with substantially different cost/quality tradeoffs:

- **`Lanczos`** (default) and other zimg kernels — CPU upscale via
  `core.resize`. Vapoursynth's frame-parallel scheduler overlaps the
  CPU resize with the GPU luma SR, so wall time is approximately
  `max(luma_gpu, chroma_cpu)` rather than their sum.
- **`Bicubic` / `Bilinear` / `Point`** — GPU upscale via
  `F.interpolate` (cuDNN-backed). Stays inside the fused ModifyFrame
  callback so chroma work shares the GPU pipeline with the luma SR;
  doesn't get the CPU/GPU parallelism the zimg path enjoys.
- **`KrigBilateral`** — GPU upscale via a hand-written CUDA port of
  Shiandow/igv's [`KrigBilateral.glsl`](https://gist.github.com/igv/a015fc885d5c22e6891820ad89555637)
  mpv user shader: a luma-guided kriging upscaler that reads the
  post-SR luma to recover chroma detail at high-frequency color
  edges. Highest quality, slowest, also stays in the fused callback.

### End-to-end SR throughput

1080p YUV420P10 → 4K YUV420P10, single full `fsrcnnx_yuv` call,
median of 30 timed frames after 10 warmup:

| Variant       | `Lanczos` | `Bicubic` | `KrigBilateral` |
|---------------|----------:|----------:|----------------:|
| 8-layer x2    |  14.0 ms  |  13.1 ms  |        14.0 ms  |
| 16-layer x2   |  15.6 ms  |  14.1 ms  |        16.0 ms  |
| 16-layer x3   |  21.4 ms  |  20.9 ms  |        21.9 ms  |
| 16-layer x4   |  28.6 ms  |  28.0 ms  |        30.0 ms  |

The ~0.3-1 ms gap between `Lanczos` and `Bicubic` is mostly
vapoursynth multi-filter scheduling in the slow path's
`ShufflePlanes → resize each plane → merge` topology, not kernel
compute itself. `KrigBilateral` adds another ~1-2 ms vs the simpler
kernels: its luma-guided algorithm requires a stage-1 `LOWRES_Y`
pass over the post-SR luma that Bicubic and Bilinear skip
entirely.

### Single chroma op throughput

Just the chroma upscale, no FSRCNNX in the loop, fp16 internal:

| Workload                | post-SR luma | chroma in → out         | KrigBilateral | Bicubic  |
|-------------------------|-------------:|-------------------------|--------------:|---------:|
| 4K out, 4:2:0, FSRCNNX×2|    2160×3840 | 540×960 → 1080×1920     |  0.51 ms      | 0.117 ms |
| 4K out, 4:2:2, FSRCNNX×2|    2160×3840 | 1080×960 → 2160×1920    |  0.93 ms      | 0.266 ms |
| 4K out, 4:4:4, FSRCNNX×2|    2160×3840 | 540×960 → 2160×3840     |  1.76 ms      | 0.553 ms |
| 8K out, 4:2:0, FSRCNNX×4|    4320×7680 | 540×960 → 2160×3840     |  2.07 ms      | 0.549 ms |

Note the last two rows: Bicubic costs the same (0.55 ms) because
`F.interpolate` only touches the chroma planes, while KrigBilateral
diverges (1.76 vs 2.07 ms) because its stage-1 reads from the
post-SR luma — a bigger luma plane raises its cost even when chroma
I/O is identical. KrigBilateral is roughly 3.5-4.5× Bicubic across
the table.

### Output quality

`KrigBilateral` is the highest-quality option by a wide margin
because of the luma guidance. Numbers on the
[rtings chroma-444 test pattern](https://www.rtings.com/images/test-materials/2017/chroma-444.png)
(1280×720, downsampled to 4:2:0, upscaled back to 4:4:4 with each
kernel, converted to RGB and compared against the original):

| Kernel                      | U PSNR    | V PSNR    |
|-----------------------------|----------:|----------:|
| Bicubic                     | 18.6 dB   | 18.6 dB   |
| **KrigBilateral (CUDA)**    | **30.1 dB** | **32.3 dB** |
| KrigBilateral (mpv Vulkan)  | ~30 dB    | ~32 dB    |

The ~12 dB improvement over the simpler kernels is visually
substantial — sharper color edges, no chroma blur on text and
saturated boundaries.

Visual comparison against the mpv GLSL original (`--vo=gpu
--gpu-api=vulkan` rendering the same `.glsl` file, same source
chroma): **PSNR 49.85 dB / mean |Δ| = 0.47 in RGB 0-255 / 91.7% of
pixels exact-match within ±1**. Well above the typical
"visually lossless" threshold (~40-45 dB); the residual is fp16
rounding plus mpv's output dithering.

### KrigBilateral vs the Vulkan GLSL original

Single chroma op, same machine (GB10):

| Implementation               | Stage 1+2 | Stage 3 | Total    |
|------------------------------|----------:|--------:|---------:|
| mpv GLSL (Vulkan, libplacebo)|   ~0.05 ms|  0.24 ms|  0.29 ms |
| **This package (CUDA fp16)** |    0.16 ms|  0.34 ms|  0.51 ms |

GLSL is ~1.8× the kernel speed of our CUDA implementation — mostly
because GLSL's per-pixel access goes through hardware texture units
(clamp-to-edge addressing + texture cache + free bilinear) that the
CUDA compute path doesn't reach as cheaply. Persistent
`cudaTextureObject_t` setup with per-frame torch-tensor backing
isn't a clean fit for the vapoursynth frame model, so we stay with
`__ldg` + manual clamp.

The kernel-level gap is small in absolute terms — 0.22 ms,
~1.3% of a 60 fps frame budget. Going the other direction —
*running the GLSL inside this CUDA pipeline via* `vs-placebo` —
turns out to cost much more than the kernel save: (a) `vs-placebo`
requires YUV420P16, forcing a 10→16→10 conversion round-trip in
the chain, and (b) the shader runs in an independent Vulkan
context with no shared GPU memory with our PyTorch/cuDNN tensors,
so frames have to round-trip CPU memory between the cuDNN luma
SR and the GLSL chroma stage. End-to-end SR with the two
arrangements (1080p YUV420P10 → 4K, 8-layer x2):

| Pipeline                                              | Total       |
|------------------------------------------------------|------------:|
| **CUDA FSRCNNX + CUDA KrigBilateral (this project)** | **15.7 ms** |
| CUDA FSRCNNX + GLSL KrigBilateral via `vs-placebo`   |   23.1 ms   |

The GLSL detour costs **+7.4 ms / +47%** end-to-end despite the
shader itself being 0.22 ms faster. The cross-API round-trip
dominates. CUDA wins as long as the rest of the pipeline is
also CUDA.

### When to pick which

- **Default `Lanczos`**: every system we've benchmarked, including
  DGX Spark. The CPU/GPU parallelism gives it a small edge on any
  setup where the CPU isn't already contended. After warmup all
  three GPU kernels (`Bicubic`/`Bilinear`/`Point`) land within ~10%
  of `Lanczos`.
- **`Bicubic`**: when `fsrcnnx_yuv` is chained with other
  CPU-heavy filters at high frame rate and you've *measured* CPU
  saturation. Routing chroma through GPU frees CPU bandwidth for
  the other filters' plane I/O.
- **`KrigBilateral`**: content where chroma quality matters
  (anime, synthetic graphics, text-heavy sources, anything with
  saturated color edges) AND you have ~1-2 ms/frame of slack in
  the frame budget. At 4K 60 fps that's ~6-12% of the budget on
  contemporary hardware — easy to afford on modern discrete GPUs
  (Ampere/Ada/Blackwell tested via Blackwell here).

### First-run JIT compile (`KrigBilateral` only)

The KrigBilateral CUDA kernel JIT-compiles via `nvcc` +
`torch.utils.cpp_extension.load_inline` on first call, reading
`src/fsrcnnx_cudnn/csrc/chroma_krig.cu`. Compile takes ~18 s on
GB10; the resulting `.so` is cached under
`~/.cache/torch_extensions/py<X>_cu<Y>/fsrcnnx_krig_cuda/` and
every subsequent invocation reuses it in <0.1 s.

To pre-compile from a shell — e.g. as a post-install hook or
before the user opens mpv:

    python -c "from fsrcnnx_cudnn.chroma_krig import precompile; precompile()"

Requires `nvcc` (any CUDA toolkit matching your PyTorch build)
and `ninja` (`pip install ninja`) on `$PATH`.

Numbers throughout this section are 3-run averages with
`warm=25, n=30` per measurement (`warm=10, n=30` for the e2e
table). First-call latency is higher; allow ≥ 20 frames of warmup
before trusting the timing of any new vapoursynth filter graph.

## Hardware sketch

The benchmarks ran on a DGX Spark (Grace+Blackwell, NVLink-C2C
unified memory between CPU and GPU). The CPU chroma path runs in
parallel with the cuDNN luma SR on GPU — combined wall time is
`max(CPU_chroma, GPU_SR)`, not their sum. Grace's 20-core ARM with
zimg NEON keeps up here. Kernel-choice tradeoffs on other hardware:

- **Discrete PCIe GPU + strong x86 desktop CPU.** GPU chroma
  kernels pay ~1-2 ms PCIe round-trip per chroma plane; CPU
  `Lanczos` via zimg AVX2/AVX-512 takes 2-3 ms at chroma
  resolution. The CPU path's relative advantage is even bigger on
  these systems — Lanczos default is the right call.
- **DGX Spark / Grace ARM CPU.** Lanczos via zimg NEON parallelises
  cleanly with the cuDNN SR work; we measure <1 ms/frame difference
  versus GPU `Bicubic` in either direction on the chained
  `rife_yuv` 60 fps test. Pick `Bicubic` only if the surrounding
  filter graph has measurably starved the CPU.
- **High-end GPU + chroma quality matters.** If your GPU has frame
  budget to spare (~1-2 ms slack at 4K 60 fps is plenty), switch
  the default to `KrigBilateral` instead of Lanczos for visibly
  cleaner chroma on saturated edges / text / animation. The CPU
  parallelism advantage of Lanczos doesn't get you more than ~1 ms;
  KrigBilateral's quality gain (12+ dB chroma PSNR over Bicubic on
  the rtings test) is worth that 1 ms when you can afford it.

## Why vapoursynth-cuDNN over libplacebo-GLSL

The [vsfunc-vs-GLSL column in the main README](./README.md#benchmarks)
shows 1.17× to 1.85× speedups, growing with model size. Three
reasons drive this beyond the wall-time numbers:

1. **Tensor cores beat general compute on dense conv.** Blackwell
   tensor cores execute fp16 mma instructions; Vulkan compute
   shaders (libplacebo's GLSL backend) get general-purpose CUDA
   core throughput. For dense 3×3 convs at the channel widths
   FSRCNNX uses, the kernel-level gap is ~3-6× — exactly what the
   "speedup" column in the main benchmark shows. The bigger the
   model, the wider the gap.

2. **vapoursynth pre-renders ahead of display.** mpv pulls frames
   from the vapoursynth filter graph into its frame queue. FSRCNNX
   work happens whenever the queue has slack — typically several
   frames ahead of when the pixel will be on screen, decoupled
   from vsync. GLSL runs in the *critical* per-frame display path
   (must finish before the vsync deadline). Buffer cushion
   translates directly to stutter resilience under load spikes.

3. **Frees up `glsl-shaders=`.** debanding, sharpening, custom
   looks — anything that wants a libplacebo shader slot. Once SR
   is out of mpv's GLSL chain you have more headroom there without
   per-frame budget pressure, and libplacebo's display pipeline
   itself has more SM share to work with.

A note on contention: cuDNN-in-vapoursynth and libplacebo's
remaining Vulkan work still share the same GPU SMs, so they aren't
fully concurrent (we observe a few-ms cost from chaining `rife_yuv`
+ `fsrcnnx_yuv` vs each alone). The win is not "no contention" —
it's that each individual kernel does the same work in less time
(point 1) and it doesn't block vsync (point 2).
