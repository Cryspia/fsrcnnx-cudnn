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

## Chroma kernel comparison (GB10)

After the rewrite, per-frame wall time is dominated by the luma
path; the chroma kernel barely shows through. Across all 4 SR
variants:

| `chroma_kernel`         | 8-layer x2 | 16-layer x2 | 16-layer x3 | 16-layer x4 | Path                            |
|-------------------------|-----------:|------------:|------------:|------------:|---------------------------------|
| `Bicubic` (GPU)         |  7.57 ms   |  9.95 ms    |  6.66 ms    |  4.93 ms    | PyTorch `F.interpolate`         |
| **`Lanczos`** (CPU/zimg)|  **8.17 ms** |  **10.42 ms** |  **6.92 ms** |  **5.42 ms** | `core.resize.Lanczos` — default |

Vapoursynth's frame-parallel scheduler runs CPU chroma resize
concurrently with GPU luma SR, so wall time is approximately
`max(luma_gpu, chroma_cpu) + small pipeline overhead`. Luma GPU
dominates on every variant. The ~0.3-0.6 ms residual gap between
the two kernels is mostly vapoursynth multi-filter scheduling
overhead in the slow path's `ShufflePlanes → resize each plane →
merge` topology, not the kernel compute itself.

Numbers are 3-run averages with `warm=25, n=30` per measurement.
First-call latency is higher; allow ≥ 20 frames of warmup before
trusting the timing of any new vapoursynth filter graph.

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
