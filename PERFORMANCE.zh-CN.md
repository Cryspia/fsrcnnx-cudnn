# 性能笔记

主 [README](./README.zh-CN.md) 里那张大表的详细测量 + 分析背景。
正常用项目不需要看这个——只在以下情况下有用：异常硬件 / 链路上要
选 chroma kernel；想知道当前下限是什么、为什么这样做。

[English](./PERFORMANCE.md)

## vsfunc 重写——~30 ms 去哪了

| 路径                                         | 4K 单帧 | 备注                                  |
|----------------------------------------------|--------:|---------------------------------------|
| 朴素 vsfunc 实现（2026 之前的版本）          | ~30 ms  | CPU normalize/denormalize + 三次 sync  |
| 重写 helper 后的 `fsrcnnx_yuv`               |  5–11 ms | GPU normalize + int16 直写 buffer     |

3-4× 提速对**所有 chroma kernel 都生效**，不只默认。源平面上传、
GPU normalize 一遍过、luma 走 cuDNN runner、量化成 int16，再用
`torch.from_numpy(buffer.view(np.int16)).copy_(gpu_tensor)` 把
vapoursynth 目标 buffer 当成 torch CPU 张量的别名直接灌进去——
绕开 `.cpu().numpy().astype(uint16).copyto(dst)` 这条让 4K 数据
在 CPU 内存里来回搬三次的链。光这一项 4K 单帧就省 ~25 ms。

剩下的 ~5 ms / 4K 帧分给 cuDNN 引擎（~3 ms）和 vapoursynth 帧
buffer 首次触发（~2 ms —— 12 MB 输出帧内存的 page-in）。这是这台
硬件上任何输出 4K 的 vsfunc 的物理下限。

## Chroma kernel 上采器

`fsrcnnx_yuv(..., chroma_kernel=...)` 接受三类 chroma 上采，
画质 / 性能权衡明显不同：

- **`Lanczos`**（默认）以及其他 zimg kernel —— CPU 上采，走
  `core.resize`。vapoursynth 的帧并行调度让 CPU resize 和 GPU
  luma SR 同时跑，总 wall time 约等于 `max(luma_gpu, chroma_cpu)`，
  不是相加。
- **`Bicubic` / `Bilinear` / `Point`** —— GPU 上采，走
  `F.interpolate`（cuDNN 后端）。留在 fused ModifyFrame callback
  里，chroma 和 luma SR 共享同一条 GPU pipeline；拿不到 zimg 路径
  的那种 CPU/GPU 并行红利。
- **`KrigBilateral`** —— GPU 上采，手写 CUDA 移植了 Shiandow / igv
  的 [`KrigBilateral.glsl`](https://gist.github.com/igv/a015fc885d5c22e6891820ad89555637)
  mpv user shader：一个 luma-guided kriging 上采器，用 SR 后的
  luma 引导 chroma 在高频颜色边缘的细节恢复。画质最高，最慢，
  也留在 fused callback 里。

### 端到端 SR 耗时

1080p YUV420P10 → 4K YUV420P10，单次完整 `fsrcnnx_yuv` 调用，
warmup 10 帧后取连续 30 帧中位数：

| Variant       | `Lanczos`   | `Bicubic`   | `KrigBilateral`  |
|---------------|------------:|------------:|-----------------:|
| 8-layer x2    |   14.0 ms   |   13.1 ms   |        14.0 ms   |
| 16-layer x2   |   15.6 ms   |   14.1 ms   |        16.0 ms   |
| 16-layer x3   |   21.4 ms   |   20.9 ms   |        21.9 ms   |
| 16-layer x4   |   28.6 ms   |   28.0 ms   |        30.0 ms   |

`Lanczos` 和 `Bicubic` 之间 ~0.3-1 ms 的差距主要是 vapoursynth
慢路径里 `ShufflePlanes → 逐平面 resize → merge` 的多 filter 调度
开销，不是 kernel 本身。`KrigBilateral` 比简单 kernel 又多
~1-2 ms：它的 luma-guided 算法 stage 1 要从 SR 后 luma 算
`LOWRES_Y`，这一步 Bicubic / Bilinear 完全不做。

### 单独 chroma 一步耗时

只跑 chroma 上采，不含 FSRCNNX，fp16 内部计算：

| 工作量                  | SR 后 luma   | chroma 输入 → 输出      | KrigBilateral | Bicubic  |
|------------------------|-------------:|------------------------|--------------:|---------:|
| 4K 输出, 4:2:0, FSRCNNX×2 |  2160×3840 | 540×960 → 1080×1920    |   0.51 ms     | 0.117 ms |
| 4K 输出, 4:2:2, FSRCNNX×2 |  2160×3840 | 1080×960 → 2160×1920   |   0.93 ms     | 0.266 ms |
| 4K 输出, 4:4:4, FSRCNNX×2 |  2160×3840 | 540×960 → 2160×3840    |   1.76 ms     | 0.553 ms |
| 8K 输出, 4:2:0, FSRCNNX×4 |  4320×7680 | 540×960 → 2160×3840    |   2.07 ms     | 0.549 ms |

留意最后两行：Bicubic 耗时相同 (0.55 ms)——`F.interpolate` 只摸
chroma 那两个平面；KrigBilateral 耗时不同 (1.76 vs 2.07 ms)——它
的 stage-1 从 SR 后 luma 取样，luma 越大越贵，即使 chroma 输入
输出一样。KrigBilateral 在整张表上大致是 Bicubic 的 3.5-4.5 倍。

### 画质

`KrigBilateral` 是画质最高的——领先幅度很大，靠的就是 luma
引导。在
[rtings chroma-444 测试图](https://www.rtings.com/images/test-materials/2017/chroma-444.png)
(1280×720，先降到 4:2:0、再用不同 kernel 上采回 4:4:4，转 RGB
后和原图对比)：

| Kernel                       | U PSNR    | V PSNR    |
|------------------------------|----------:|----------:|
| Bicubic                      | 18.6 dB   | 18.6 dB   |
| **KrigBilateral (CUDA)**     | **30.1 dB** | **32.3 dB** |
| KrigBilateral (mpv Vulkan)   | ~30 dB    | ~32 dB    |

~12 dB 的提升在视觉上很显著——色彩边缘更锐利、文字和饱和色块
边界没有 chroma 模糊。

直接和 mpv 跑 GLSL 原版的输出对比（同一张图、同一份 chroma 输入，
mpv `--vo=gpu --gpu-api=vulkan` + .glsl shader 渲染出来的 RGB）：
**PSNR 49.85 dB / RGB 0-255 平均 |Δ| = 0.47 / 91.7% 像素 ±1 内
精确匹配**。远超"视觉无损"的典型阈值 (~40-45 dB)。剩余残差来自
fp16 舍入 + mpv 输出端的 dithering。

### KrigBilateral vs Vulkan GLSL 原版

单跑 chroma 这一步，同一台机器（GB10）：

| 实现                                  | Stage 1+2 | Stage 3   | 总计    |
|--------------------------------------|----------:|----------:|--------:|
| mpv GLSL (Vulkan, libplacebo)         |  ~0.05 ms |   0.24 ms | 0.29 ms |
| **本项目 (CUDA fp16)**                 |   0.16 ms |   0.34 ms | 0.51 ms |

GLSL 的 kernel 比 CUDA 快 ~1.8×。差距主要来自**架构层面** ——
GLSL 每像素访问走硬件纹理单元（自带 clamp-to-edge / 纹理缓存 /
免费双线性），CUDA 这边走不到这么便宜的等价物。要在 vapoursynth
+ PyTorch tensor 这套帧模型上跨帧持久化 `cudaTextureObject_t` 也不
干净，所以我们用 `__ldg` + 手动 clamp。

**kernel 本身的差距已经很小**——0.22 ms，60 fps 预算的 ~1.3%。
**反向操作的 overhead 反而很贵** —— 如果要把 GLSL kernel 塞进
当前的 CUDA pipeline，得通过 `vs-placebo`：(a) 它要求 YUV420P16
输入，链路里要多一次 10→16→10 转换；(b) shader 跑在独立的 Vulkan
上下文里，跟我们的 PyTorch / cuDNN tensor 不共享 GPU 内存，每帧
都要在 cuDNN luma SR 和 GLSL chroma stage 之间走 CPU 内存绕一圈。
两种方案在 1080p YUV420P10 → 4K，8-layer x2 SR 端到端的开销：

| Pipeline                                              | 总耗时       |
|------------------------------------------------------|------------:|
| **CUDA FSRCNNX + CUDA KrigBilateral（本项目）**        | **15.7 ms** |
| CUDA FSRCNNX + GLSL KrigBilateral 通过 `vs-placebo`    |   23.1 ms   |

换 GLSL 端到端要多付 **+7.4 ms / +47%**，尽管 GLSL kernel 自己
快 0.22 ms —— 跨 API 来回的 overhead 把 kernel 优势完全吃掉。只要
管线其他部分都在 CUDA 上，**留在 CUDA 才是更快的方案**。

### 怎么选

- **默认 `Lanczos`**：所有测过的硬件上都是推荐选项，包括 DGX Spark。
  CPU/GPU 并行让它在任何 CPU 未饱和的场景上都占小便宜。warmup 之后
  三个 GPU kernel（`Bicubic`/`Bilinear`/`Point`）都在 `Lanczos`
  的 ~10% 范围内。
- **`Bicubic`**：只有当 `fsrcnnx_yuv` 同时和其他 CPU-heavy filter
  链在一起（高帧率下 RIFE、denoise 等），并且**实测**到 CPU 是
  瓶颈时才用。GPU `F.interpolate` 把 chroma 搬走，让出 CPU 带宽给
  其他 filter 的平面 I/O。
- **`KrigBilateral`**：对 chroma 画质有要求的内容（动画、合成图形、
  文字密集源、所有有饱和色彩边缘的内容）且 frame budget 还有
  ~1-2 ms/帧 富余时用。4K 60 fps 上是预算的 ~6-12%，当代独显
  （Ampere/Ada/Blackwell，本机用 Blackwell 实测）都吃得下。

### 首次 JIT 编译（仅 `KrigBilateral`）

KrigBilateral CUDA kernel 在首次调用时通过 `nvcc` +
`torch.utils.cpp_extension.load_inline` 编译，读取
`src/fsrcnnx_cudnn/csrc/chroma_krig.cu`。GB10 上 ~18 秒；产物
缓存到 `~/.cache/torch_extensions/py<X>_cu<Y>/fsrcnnx_krig_cuda/`，
之后每次调用都从缓存秒加载（<0.1 秒）。

要从 shell 提前编译（比如做成 post-install hook 或者用户开 mpv 前
触发），命令是：

    python -c "from fsrcnnx_cudnn.chroma_krig import precompile; precompile()"

需要系统上有 `nvcc`（任何匹配你 PyTorch 的 CUDA toolkit）和
`ninja`（`pip install ninja`）在 `$PATH` 上。

本节所有数据是 3 次运行的平均（`warm=25, n=30`，e2e 表 `warm=10,
n=30`）。首次调用延迟更高，跑任何新的 vapoursynth 滤镜图前给
≥ 20 帧 warmup 再读时间数据。

## 硬件背景

测试机是 DGX Spark（Grace+Blackwell，NVLink-C2C，CPU/GPU 统一
内存）。CPU chroma 路径和 GPU 上的 cuDNN luma SR 是并行跑的——
合并 wall-time 是 `max(CPU_chroma, GPU_SR)`，不是相加。Grace 那
20 核 ARM + zimg NEON 在这里完全跟得上。其他硬件上 kernel 选择
的权衡：

- **PCIe 独显 + 强 x86 桌面 CPU**：GPU chroma kernel 每帧多
  ~1-2 ms PCIe 上下行；强 CPU 跑 zimg Lanczos（AVX2/AVX-512）
  chroma 分辨率上 2-3 ms。CPU 路径相对优势在这种机器上更明显——
  Lanczos 默认更合适。
- **DGX Spark / Grace ARM CPU**：zimg NEON 跑 Lanczos 跟 cuDNN
  SR 并行得很干净；在链 `rife_yuv` 60 fps 输出的测试里，Bicubic
  和 Lanczos 之间任一方向的差都 <1 ms/帧。只有当周边 filter 图
  实测把 CPU 饿到时才挑 `Bicubic`。
- **高端 GPU + 想要更好画质**：如果 GPU 还有 frame budget 富余
  （4K 60 fps 上 ~1-2 ms 空间就够），把默认从 Lanczos 换成
  `KrigBilateral`——饱和色彩边缘 / 文字 / 动画上 chroma 明显更
  干净。Lanczos 那点 CPU/GPU 并行的优势顶多省 ~1 ms；
  KrigBilateral 在 rtings 测试上的画质提升（chroma PSNR 比
  Bicubic 高 12+ dB）值这 1 ms。

## 为什么 vapoursynth-cuDNN 优于 libplacebo-GLSL

主 README 那张 vsfunc-vs-GLSL 表显示 1.17×–1.85× 加速，模型越大
差距越大。除了 wall time 数字之外有三条原因：

1. **dense conv 上 tensor core 比通用 compute 快得多。** Blackwell
   tensor core 跑 fp16 mma 指令，Vulkan compute shader（libplacebo
   的 GLSL 后端）只能拿到通用 CUDA core 吞吐。FSRCNNX 那种通道
   宽度的 3×3 dense conv，kernel 层面差距 ~3-6×——主 benchmark 表
   speedup 列直接体现。模型越大差距越大。

2. **vapoursynth 提前于显示渲染。** mpv 从 vapoursynth filter
   graph 往自己的 frame queue 里拉帧，FSRCNNX 在队列有空位时就
   跑——通常比像素真正上屏**早好几帧**，跟 vsync 解耦。GLSL 是
   在**关键路径**上跑（必须在 vsync 前完成）；这里多出来的 buffer
   直接转化为抗抖动能力。

3. **`glsl-shaders=` 那个 slot 腾出来了**。debanding、sharpening、
   custom look 等 libplacebo shader 都需要这个 slot；SR 让出去
   之后单帧预算里也有更多空间放它们，libplacebo 的 display
   pipeline 自己也能拿回更多 SM 份额。

关于争抢的事先说明一下：cuDNN-in-vapoursynth 跟 libplacebo 剩下
的 Vulkan 部分仍然共享同一组 GPU SM，**不是真正完全并行**——实测
`rife_yuv → fsrcnnx_yuv` chain 比单独跑任一个多花几 ms。这条路
的赢面**不是「零争抢」**，而是 (1) 每个 kernel 自己用更短时间做
完同样的工作，再加 (2) 不再阻塞 vsync 关键路径。
