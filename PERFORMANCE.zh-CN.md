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

## chroma kernel 对比（GB10）

重写之后单帧预算被 luma 路径主导，chroma kernel 选择基本盖在 luma
下面看不太出来。跨 4 个 SR variant 的数据：

| `chroma_kernel`         | 8 层 x2  | 16 层 x2 | 16 层 x3 | 16 层 x4 | 路径                                |
|-------------------------|---------:|---------:|---------:|---------:|-------------------------------------|
| `Bicubic` (GPU)         |  7.57 ms |  9.95 ms |  6.66 ms |  4.93 ms | PyTorch `F.interpolate`             |
| **`Lanczos`** (CPU/zimg)| **8.17 ms** | **10.42 ms** | **6.92 ms** | **5.42 ms** | `core.resize.Lanczos` —— 默认 |

vapoursynth 帧并行调度让 CPU chroma resize 跟 GPU luma SR 并行
跑，wall ≈ `max(luma_gpu, chroma_cpu) + 少量管线开销`。每个
variant 上 luma GPU 都是大头。两个 kernel 之间剩下 ~0.3-0.6 ms
的差主要是慢路径里 `ShufflePlanes → 逐平面 resize → merge` 的
vapoursynth 多 filter 调度开销，不是 kernel 本身计算差。

数据是 3 次运行的平均（`warm=25, n=30`）。首次调用延迟更高，跑
任何新的 vapoursynth 滤镜图前给 ≥ 20 帧 warmup 再读时间数据。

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
