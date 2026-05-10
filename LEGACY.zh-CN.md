# Legacy：TensorRT engine 路径

项目最早的实现是用 `torch_tensorrt.dynamo.compile` 把 FSRCNNX
模型编译成 TensorRT torchscript engine。运行时 artifact 是按
形状 / 精度策略 / GPU / TRT 版本独立的 `.ts` 文件，里面是序列化
的 TRT engine。

这条路径**保留在 `legacy/` 下作为对比基线**，不是项目推荐的
运行方式。主 [README.zh-CN.md](./README.zh-CN.md) 里的 cuDNN runner 更快、更
便于分发，跨架构无需改代码。

## 性能

同硬件（NVIDIA GB10 / Blackwell aarch64）。

| Variant            | TRT engine (fp16-mixed)    | cuDNN runner (默认)       |
|--------------------|----------------------------|---------------------------|
| 8 层 x2            | 6.42 ms / 帧 (156 fps)     | 3.06 ms / 帧 (326 fps)    |
| 16 层 x2           | 24.57 ms / 帧 (41 fps)     | 5.21 ms / 帧 (192 fps)    |

8 层 TRT 比 cuDNN 慢 ~2×，16 层慢 ~4.7×。

## 为什么 TRT 输了

原因是逐通道 PReLU。TRT 的 `IConvolutionLayer` 只把 ReLU /
leaky-ReLU / sigmoid / tanh 融合进 conv 的 epilogue，**不含
逐通道 PReLU**（需要把每个输出通道乘一个学习到的 slope，超出
TRT 内置融合模式的范围）。所以每层 PReLU 都跑成单独的
`LtMulSele` myelin kernel，把整个 feature map 读一遍写一遍。

1080p 上的 profile：

| Kernel 类别                    | 8 层    | 16 层    |
|--------------------------------|---------|----------|
| 逐通道 PReLU 激活              | 51%     | 70%      |
| 真 conv（`implicit_gemm`）     | 33%     | 21%      |
| Slice / concat / replicate     | 11%     |  8%      |

进一步证实是「带宽 bound」而不是「GEMM 计算 bound」：fp32 推理
12.3 ms vs fp16 6.5 ms —— 比例 1.9×，几乎正好等于 fp32 / fp16
每元素字节比 2.0。如果是计算 bound，tensor core 给的差距应该是
4–8×。这说明卡的不是 FLOPS，是 SM 之间穿梭的中间张量内存带宽。

试过但**没用**的招：

- `optimization_level=5`：6.50 ms（默认 6.51）—— 没差。
- `enabled_precisions={fp8_e4m3fn, fp16, fp32}`：6.48 ms ——
  TRT 选的还是 fp16 tactic；fp8 只有在 GEMM 是瓶颈时才会有用。
- `enabled_precisions={fp8_e4m3fn}` 单独用：12.4 ms，反而慢了，
  因为逐通道 PReLU 和 replicate path 在 fp8 上没有可用 tactic，
  TRT 要不停地做精度转换。
- 把 PReLU 拆成 `relu(x) - slope * relu(-x)`：6.53 ms。TRT 编出
  来还是同一个 myelin kernel。
- 把逐通道 PReLU 换成「定常 slope 的 leaky_relu」：5.96 ms
  （1.07×）。TRT 把它真正融合进 conv epilogue。但这改了模型
  输出，是画质退步，不值得。

cuDNN graph API 的 heuristic engine 直接把（Conv + bias + skip
+ 逐通道 PReLU）融合成一个 tensor-core kernel —— 正是 TRT 缺的
那一块。

## TRT engine 的其他古怪现象

- **bf16 engine 体积异常膨胀到 ~60 MiB**，而 fp16-mixed 只有
  5.8 MiB。TRT 10.15 在 bf16 路径上多保留了 tactic 候选和
  fallback 数据（有些 op 模式没有 bf16 native 实现）。fp32
  反而最小（~0.3 MiB），因为 TRT 编出来的 graph 更紧凑。
- **fp16-mixed 在每个指标上都最优**：vs FP32 PSNR 77+ dB、
  engine 最小、推理最快。还在用 TRT 路径的时候，这是默认。

## 怎么用 legacy TRT 路径

需要在 cuDNN 安装的基础上额外装：

```bash
pip install \
    'torch-tensorrt>=2.11' 'tensorrt>=10' \
    onnx onnxruntime onnxscript
```

按目标分辨率和精度 build engine，然后把路径传给
`fsrcnnx_yuv()`：

```bash
python tools/legacy/build_trt.py --variant FSRCNNX_x2_8-0-4-1 \
    --shape 1080 1920 \
    --precisions fp16-mixed bf16 bf16-mixed fp32
# Engine 写到 build/engines/ 下
```

```python
from fsrcnnx_cudnn.vsfunc import fsrcnnx_yuv

clip = fsrcnnx_yuv(
    clip,
    engine_path="/path/to/FSRCNNX_x2_8-0-4-1_1920x1080_fp16-mixed_GB10_trt-10.15.1.29.ts",
    target_width=3840, target_height=2160, min_ratio=1.3,
)
```

什么情况下你可能仍然需要它：

- 你的环境没有 cuDNN frontend ≥ 1.23 / cuDNN ≥ 9.19。
- 你需要单次 launch 推理，且 CUDA Graph capture 因为某种原因
  不可用。
- 你在拿这条路径做 benchmark。

如果上面这些都不适用，请用 cuDNN runner。

## 文件位置

Legacy 代码刻意和主路径分离：

```
src/fsrcnnx_cudnn/legacy/
├── build_trt.py        # torch_tensorrt.dynamo.compile 包装
└── export_onnx.py      # ONNX 导出（TRT build 的依赖）

tools/legacy/
├── build_trt.py        # 上面的 CLI
└── export_onnx.py
```

`src/fsrcnnx_cudnn/vsfunc.py` 接受 `engine_path=` 关键字进
TRT 路径，其他参数都默认走 cuDNN runner。
