# Legacy: TensorRT engine path

The first implementation of this project compiled the FSRCNNX
model as a TensorRT torchscript engine via
`torch_tensorrt.dynamo.compile`. The runtime artifact was a
per-shape, per-precision-policy, per-GPU, per-TRT-version `.ts`
file containing the serialized engine.

This path is **kept under `legacy/` for reference and
reproducible comparison benchmarks**. It is not the recommended
way to run the project — the cuDNN runner described in the main
[README](./README.md) is faster, simpler to ship, and works
across architectures without code changes.

## Performance

Same hardware as the main README (NVIDIA GB10 / Blackwell aarch64).

| Variant            | TRT engine (fp16-mixed)    | cuDNN runner (default)   |
|--------------------|----------------------------|--------------------------|
| 8-layer x2         | 6.42 ms / frame (156 fps)  | 3.06 ms / frame (326 fps)|
| 16-layer x2        | 24.57 ms / frame (41 fps)  | 5.21 ms / frame (192 fps)|

The TRT engine is ~2× slower than cuDNN on 8-layer and ~4.7× slower
on 16-layer.

## Why TRT lost

The cause is per-channel PReLU activation. TRT's
`IConvolutionLayer` fuses ReLU / leaky-ReLU / sigmoid / tanh into
the conv epilogue, but **not per-channel PReLU** (which needs a
per-output-channel slope multiply, an op pattern outside TRT's
stock fusion list). PReLU runs as a separate `LtMulSele` myelin
kernel that reads + rewrites the entire feature map every layer.

Profiling at 1080p shows where the time goes:

| Kernel category               | 8-layer | 16-layer |
|-------------------------------|---------|----------|
| Per-channel PReLU activation  | 51%     | 70%      |
| Real conv (`implicit_gemm`)   | 33%     | 21%      |
| Slice / concat / replicate    | 11%     |  8%      |

Confirming bandwidth-bound (memory traffic, not GEMM compute):
fp32 inference is exactly 1.9× slower than fp16, matching the
2× byte ratio almost exactly. If we were compute-bound the ratio
would be 4–8× thanks to tensor cores. We were saturating memory
bandwidth on the activation tensors between layers, not GPU
FLOPS.

Things that didn't help on the TRT path:

- `optimization_level=5` (max): no measurable change.
- `enabled_precisions={fp8_e4m3fn, fp16, fp32}`: no change. TRT
  picked the same fp16 tactics; fp8 only matters when GEMM is
  the bottleneck, which it isn't here.
- `enabled_precisions={fp8_e4m3fn}` alone: actually slower
  (12.4 ms). TRT lacks fp8 tactics for some op patterns and
  burns time on precision conversions.
- Decomposing PReLU manually as `relu(x) - slope * relu(-x)`:
  TRT compiles to the same myelin kernel.
- Constant-slope `leaky_relu` (sacrificing the per-channel slope):
  fuses cleanly, gives a 1.07× speedup. Quality regression
  visible. Not worth it.

cuDNN's graph API on the other hand fuses each (Conv + bias +
skip + per-channel PReLU) into a single tensor-core kernel
through its heuristic engine — exactly the missing piece.

## Other TRT engine quirks

- **bf16 engine balloons to ~60 MiB** vs fp16-mixed's 5.8 MiB
  for the same model. TRT 10.15 keeps a wider tactic-candidate
  set in bf16 mode when bf16 isn't natively supported for some
  op patterns. fp32 is the smallest (~0.3 MiB) because TRT
  compiles the simpler graph more compactly.
- **fp16-mixed dominates** on this workload: 77+ dB PSNR vs
  FP32, smallest engine, fastest inference. Was the recommended
  default before we abandoned the path entirely.

## Using the legacy TRT path

Extra dependencies on top of the cuDNN install:

```bash
pip install \
    'torch-tensorrt>=2.11' 'tensorrt>=10' \
    onnx onnxruntime onnxscript
```

Build an engine for your target shape and precision, then pass
its path to `fsrcnnx_yuv()`:

```bash
python tools/legacy/build_trt.py --variant FSRCNNX_x2_8-0-4-1 \
    --shape 1080 1920 \
    --precisions fp16-mixed bf16 bf16-mixed fp32
# Engines written under build/engines/.
```

```python
from fsrcnnx_cudnn.vsfunc import fsrcnnx_yuv

clip = fsrcnnx_yuv(
    clip,
    engine_path="/path/to/FSRCNNX_x2_8-0-4-1_1920x1080_fp16-mixed_GB10_trt-10.15.1.29.ts",
    target_width=3840, target_height=2160, min_ratio=1.3,
)
```

When you might still want this path:

- Your environment doesn't have cuDNN frontend ≥ 1.23 / cuDNN ≥ 9.19.
- You need single-launch inference and can't use CUDA Graph
  capture for some reason.
- You're benchmarking against this path.

If none of those apply, use the cuDNN runner.

## Layout

The legacy code is intentionally segregated:

```
src/fsrcnnx_cudnn/legacy/
├── build_trt.py        # torch_tensorrt.dynamo.compile wrapper
└── export_onnx.py      # ONNX export (dependency for the TRT build)

tools/legacy/
├── build_trt.py        # CLI for the above
└── export_onnx.py
```

The vapoursynth wrapper in `src/fsrcnnx_cudnn/vsfunc.py` accepts
an `engine_path=` keyword for the TRT path; everything else
defaults to the cuDNN runner.
