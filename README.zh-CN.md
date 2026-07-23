# fsrcnnx-cudnn

把 mpv 的手工调优 FSRCNNX user shader 以 cuDNN graph 链的形式
跑在 VapourSynth 滤镜链里 —— 通常接在 RIFE 类的插帧节点后面。

## 动机

在「TRT 编译的 RIFE 插帧」+「libplacebo 里跑的 GLSL 超分 shader」
共存的典型 mpv 链路里，两段实际上跑在不同的 API（CUDA vs Vulkan）
和不同的流水线位置（vapoursynth 滤镜 vs 必须在每个 vsync 之前完成
的 libplacebo 渲染 pass）。它们最终在同一组 GPU SM 上同时排队，
跨 API 上下文切换 + vsync 死线压力会把实际帧率压低到远低于两段
单独跑时的开销。

本项目把超分这一步搬到 RIFE 同一条 vapoursynth 链里跑 —— 同一
个 CUDA context、同一个异步 prefetch 缓冲 —— 不再和 libplacebo
的渲染 pass 抢资源。同时 cuDNN 的 graph API 把每段（Conv +
bias + skip + 逐通道 PReLU）融合成一个 tensor-core kernel，比
GLSL shader 路径快 ~2–5×（逐通道 PReLU 也不在 TensorRT 自带
conv epilogue 融合列表里，所以 TRT 路径同样不快 —— 这段故事见
[LEGACY.zh-CN.md](./LEGACY.zh-CN.md)）。

## Variants

默认家族：16 层。

| Variant                  | SR 倍数 | 适用场景                     |
|--------------------------|---------|------------------------------|
| `FSRCNNX_x2_8-0-4-1`     | 2×      | 16 层跑不动时的 8 层 fallback |
| `FSRCNNX_x2_16-0-4-1`    | 2×      | 1080p 源 + 4K 显示器         |
| `FSRCNNX_x3_16-0-4-1`    | 3×      | 720p 源 + 4K 显示器          |
| `FSRCNNX_x4_16-0-4-1`    | 4×      | 540p 源 + 4K 显示器          |

`select_variant(target_*, source_*)` 会按显示与源分辨率的比例
自动挑选合适的 SR 倍数（用法见下文）。

## Benchmark

测试硬件：NVIDIA GB10 (Blackwell aarch64)。cuDNN runner 数据
端到端 CUDA event 计时（warmup 之后）；GLSL 数据走
`ffmpeg + libplacebo`，长视频循环回放。PSNR 是同一张输入分别
经 cuDNN runner 和 libplacebo 渲染后的差值，直接反映
「相对原版 GLSL 我们引入了多少噪声」。

cuDNN runner 的数值格式：**fp16 存储 / 中间张量，fp32 conv
累加器**（cuDNN conv op 的 `compute_data_type=FLOAT`）。和 mpv
GLSL 路径事实上的精度模式一致。

| Variant            | 源 → 目标       | cuDNN runner          | GLSL (libplacebo)       | 加速     | PSNR (cuDNN vs GLSL) |
|--------------------|-----------------|-----------------------|-------------------------|----------|----------------------|
| 8 层 x2            | 1080p → 4K      | **3.06 ms (326 fps)** | 9.54 ms (105 fps)       | 3.11×    | 55.6 dB              |
| 16 层 x2           | 1080p → 4K      | **5.21 ms (192 fps)** | 15.57 ms (64 fps)       | 2.99×    | 55.7 dB              |
| 16 层 x3           | 720p  → 4K      | **2.76 ms (362 fps)** | 11.83 ms (85 fps)       | 4.28×    | 55.5 dB              |
| 16 层 x4           | 540p  → 4K      | **1.66 ms (602 fps)** | 10.01 ms (100 fps)      | 6.03×    | 55.5 dB              |

PSNR ≥ 55 dB 远超「人眼无法分辨」的阈值（通常 ≥ 40 dB 即可）。

### vsfunc 端到端（4K YUV420P10 输出）

上面那张表测的是 cuDNN runner 自己。`fsrcnnx_yuv` 那列才是 mpv
用户每输出帧实际要付的成本：cuDNN luma SR + chroma 上采 +
vapoursynth 平面 I/O。默认 chroma kernel 是 `Lanczos`。GLSL
那列重复 kernel benchmark 表里的数据方便直接对比：

| Variant            | 源 → 目标       | cuDNN runner | **`fsrcnnx_yuv`** | GLSL libplacebo | vsfunc vs GLSL |
|--------------------|-----------------|-------------:|------------------:|----------------:|---------------:|
| 8 层 x2            | 1080p → 4K      |   3.06 ms    |   **8.17 ms**     |     9.54 ms     |   1.17×        |
| 16 层 x2           | 1080p → 4K      |   5.21 ms    |   **10.42 ms**    |    15.57 ms     |   **1.49×**    |
| 16 层 x3           | 720p  → 4K      |   2.76 ms    |   **6.92 ms**     |    11.83 ms     |   **1.71×**    |
| 16 层 x4           | 540p  → 4K      |   1.66 ms    |   **5.42 ms**     |    10.01 ms     |   **1.85×**    |

8 层 x2 是差距最小的一档（约 17%）；其他档位 1.5×–1.85× 领先。
除了 wall time 之外，把 SR 跑在 vapoursynth 里（而不是 mpv 显示
链上的 GLSL pass）能提前于 vsync 渲染、腾出 `glsl-shaders=`
slot ——详见 [PERFORMANCE.zh-CN.md](./PERFORMANCE.zh-CN.md)。

#### chroma kernel 怎么选

默认 `Lanczos` 是所有测试过的硬件上的推荐选项，包括 DGX Spark。
zimg 的 NEON / AVX2 / AVX-512 路径让 chroma 在 CPU 上跑、和 cuDNN
luma SR 在 GPU 上并行 —— 总 wall-time 是 `max(CPU_chroma, GPU_SR)`，
不是相加。warmup 之后所有 kernel 之间差距都在 ~10% 以内。

只有当 `fsrcnnx_yuv` 同时和其他 CPU-heavy filter 链在一起（高帧率
下 RIFE、denoise 等），并且**实测**到 CPU 是瓶颈时，才传
`chroma_kernel="Bicubic"` —— GPU `F.interpolate` 把 chroma 搬走，
CPU 让给其他 filter 的平面 I/O。具体每 variant 的数据 + warmup
方法学见 [PERFORMANCE.zh-CN.md](./PERFORMANCE.zh-CN.md#chroma-kernel-对比gb10)。

如果想要**最高画质的 chroma**（代价是略慢一点），传
`chroma_kernel="KrigBilateral"`。这是把
[`KrigBilateral.glsl`](https://gist.github.com/igv/a015fc885d5c22e6891820ad89555637)
（Shiandow / igv 在 mpv 圈子的事实标准 luma-guided kriging chroma
上采）移植到 CUDA 的版本。是所有可选 kernel 里最慢的（4K 4:2:0
上 ~0.5 ms，相比 Bicubic 的 ~0.1 ms），也比直接在 mpv 里跑 Vulkan
GLSL 原版慢约 1.8×——但**画质和 GLSL 视觉无法区分**。建议：任何
当代独显，只要 frame budget 还有富余就值得用。每 kernel 细节见
[PERFORMANCE.zh-CN.md](./PERFORMANCE.zh-CN.md#chroma-kernel-上采器)。

CUDA kernel 在首次调用时通过 `nvcc` JIT 编译（~18 秒），编译产物
缓存到 `~/.cache/torch_extensions/`，后续启动秒加载。如果想避免
"第一次播放卡 18 秒"的体验，可以提前手动触发编译：

    python -c "from fsrcnnx_cudnn.chroma_krig import precompile; precompile()"

需要系统上有 `nvcc`（CUDA toolkit）和 `ninja`（`pip install ninja`）
在 `$PATH` 上。

## 快速开始 — 把 release 装进 mpv

如果不想自己 build 权重，直接下 release 压缩包扔进 mpv 配置
即可：

```bash
# 1. 下 release 压缩包（VERSION 替换为实际版本号）
curl -fsSL -o /tmp/fsrcnnx-cudnn.tar.gz \
    https://github.com/Cryspia/fsrcnnx-cudnn/releases/download/VERSION/fsrcnnx-cudnn-bundle.tar.gz

# 2. 解压到 mpv 的 scripts/ 目录下（认 $MPV_HOME；
#    Linux/macOS 默认 ~/.config/mpv，Windows 默认 %APPDATA%\mpv）
mkdir -p ~/.config/mpv/scripts
tar -xzf /tmp/fsrcnnx-cudnn.tar.gz -C ~/.config/mpv/scripts/
```

完事 —— **不用改 `mpv.conf`**。bundle 里有一个 lua 脚本
（`main.lua`），mpv 会自动从 `scripts/` 目录加载。每
打开一个文件，它会：

1. 从 mpv 读源视频的 `(width, height)` 和显示器的
   `(display-width, display-height)`。
2. 算出**保持视频长宽比**的目标尺寸 —— 异形屏（带鱼屏 / 竖屏）
   超出视频长宽比的那一边会被忽略，因为视频在这一边其实是
   黑边，并不会被实际绘制。所以 16:9 的 1080p 源在 21:9
   5120×2160 的带鱼屏上会选 x2（实际放大到 3840×2160），不会
   选 x3（那样会按 5120 算并把多出来的算力浪费在不渲染的两边）。
3. 用算好的目标尺寸生成 `fsrcnnx_current.vpy`。
4. 把 `@fsrcnnx:vapoursynth=fsrcnnx_current.vpy` append 到
   mpv 的 `vf` 链 —— 和 `mpv.conf` 里别的 vf（RIFE 等）能干净
   组合。

如果 mpv 自动检测到的是错的显示器（多显示器、虚拟显示器、其他
怪情况），用环境变量手动覆盖：

```bash
export FSRCNNX_TARGET_W=3840
export FSRCNNX_TARGET_H=2160
# 可选：FSRCNNX_FAMILY=8-layer    用 8 层小模型
# 可选：FSRCNNX_DISABLE=1         整个跳过，纯直通
mpv ...
```

解压后的目录结构（`~/.config/mpv/scripts/fsrcnnx-cudnn/`）：

```
fsrcnnx-cudnn/
├── main.lua         # mpv lua —— 自动读取尺寸 + 写 vpy + 设 vf
├── fsrcnnx_sr.vpy           # 静态备用 .vpy（不走 lua 时使用）
├── fsrcnnx_current.vpy      # ← 由 lua 在每次文件加载时重写（gitignore）
├── fsrcnnx_cudnn/           # Python 包（让 vpy 能 import 到）
└── weights/
    ├── FSRCNNX_x2_8-0-4-1.npz
    ├── FSRCNNX_x2_16-0-4-1.npz
    ├── FSRCNNX_x3_16-0-4-1.npz
    └── FSRCNNX_x4_16-0-4-1.npz
```

cuDNN graph 在 mpv 播第一帧时懒加载构建。**不需要管理任何按
形状 / GPU / cuDNN 版本生成的 engine 文件** —— heuristic
engine 在第一次执行时按当前 GPU 自动选 tactic。

系统上还需要一些 Python 包（cuDNN frontend 等），见
[安装 Python 依赖](#安装-python-依赖)。

### 不想用 lua 脚本

bundle 里同时附了一个静态的 `fsrcnnx_sr.vpy`，不走 lua 也能用：

```bash
# 加到 mpv.conf
echo 'vf=vapoursynth=~~/scripts/fsrcnnx-cudnn/fsrcnnx_sr.vpy' \
    >> ~/.config/mpv/mpv.conf
# 用 env 设目标分辨率（默认 4K）
export FSRCNNX_TARGET_W=3840
export FSRCNNX_TARGET_H=2160
mpv ...
```

静态路径不会自动读显示器尺寸，也不会随每个文件更新，需要你
自己设 env。

## 想自己转换 + 验证权重

这是开发 / 调试路径。如果 release 压缩包够用，跳到下文
「在你自己的 mpv VapourSynth 链里使用」即可。

> 注意：项目的 `assets/` 目录在 .gitignore 里 —— 校验和
> benchmark 脚本会从这里读测试图 / 视频，但我们不分发自己用
> 的那些原文件。如果你要跑这些工具，自己丢几张图到
> `assets/images/01.jpg` … `06.jpg`（任何自然图都行），以及
> 一段 1080p 24fps 视频到 `assets/videos/01.mp4`（benchmark
> 默认拿这一段，内部会按需缩放给 x3 / x4 用）。详见 `ASSETS.md`。

```bash
# 选 variant：x2_8-0-4-1, x2_16-0-4-1, x3_16-0-4-1, x4_16-0-4-1
V=FSRCNNX_x2_16-0-4-1

# 1. 从 .glsl 提取权重到 .npz
python tools/extract_weights.py --variant $V

# 2.（推荐）验证 cuDNN runner 是否复现 PyTorch 参考模型，覆盖
#     所有 variant + 测试图。不依赖 ffmpeg/libplacebo，因此在
#     torch / cuDNN / cudnn-frontend 升级后依然有效。阈值 60 dB
#    （基线 71-76 dB）。
python tools/validate_runner.py

# 3.（可选）验证 PyTorch 模型在每张测试图上和 libplacebo 对得上
#     PSNR 阈值 45 dB。
#     注意：这一步对比的是实时 `ffmpeg + libplacebo` 渲染。较新的
#     系统 libplacebo（如 6.338）会把有纹理图像的 shader 输出整体
#     抬亮约 0.036，导致对比掉到 ~28 dB 而误报 FAIL —— SR 代码本身
#     没问题（第 2 步已验证）。升级验证请优先用 validate_runner.py。
python tools/validate_pytorch.py --variant $V

# 4.（可选）端到端 vapoursynth wrapper 测试（同样基于 libplacebo，
#     注意事项同第 3 步）
python tools/test_vsfunc.py

# 5. 一键跑所有 4 个 variant 的吞吐 + PSNR 对比
python tools/benchmark_all.py
```

## 安装 Python 依赖

```bash
pip install \
    torch 'cuda-version>=12' \
    nvidia-cudnn-frontend 'nvidia-cudnn-cu13>=9.19' \
    numpy pillow vapoursynth
```

如果你要从 `.glsl` 自己提取权重（用 release 里的 `.npz` 就不
需要），并跑 libplacebo 真值校验：

```bash
pip install opencv-python-headless
# `tools/validate_pytorch.py` 和 `tools/benchmark_all.py` 用
# ffmpeg + libplacebo，PATH 里得有启用了 libplacebo 的 ffmpeg。
```

## 在你自己的 mpv VapourSynth 链里使用

### 直接拿来用的 `.vpy`（只做超分）

下面就是 release bundle 里附带的 `examples/fsrcnnx_sr.vpy`。
它会按自己所在路径自动找权重和 Python 包，目标分辨率读 env：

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

`select_variant` 选择规则。ratio 用的是
`min(target_w/source_w, target_h/source_h)` —— **保持视频长
宽比**的放大倍数，所以带鱼屏 / 异形屏播 16:9 内容时不会因为
两侧黑边而误触发更高倍 SR。

| 等效 ratio       | 选中的 variant       |
|------------------|----------------------|
| `< 1.3`          | 不超分（直通）       |
| `1.3 – 2.5`      | x2                   |
| `2.5 – 3.5`      | x3                   |
| `≥ 3.5`          | x4                   |

### 串接 RIFE / 其他滤镜

只要保持 `clip = ...(clip, ...)` 链式调用，自定义需要什么前置
就接上什么。比如前面接 vsrife：

```python
import os, sys, vapoursynth as vs
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fsrcnnx_cudnn.vsfunc import fsrcnnx_yuv_auto

clip = video_in
# (RIFE / 降噪 / 别的步骤 —— 把它们的输出赋给 clip。)
clip = fsrcnnx_yuv_auto(
    clip,
    weights_dir=HERE / "weights",
    target_width=int(os.environ.get("FSRCNNX_TARGET_W", "3840")),
    target_height=int(os.environ.get("FSRCNNX_TARGET_H", "2160")),
)
clip.set_output()
```

### 手动指定 variant

如果不想让 `select_variant` 自动选：

```python
from fsrcnnx_cudnn.vsfunc import fsrcnnx_yuv

clip = fsrcnnx_yuv(
    clip,
    weights_npz="/path/to/FSRCNNX_x3_16-0-4-1.npz",
    variant="FSRCNNX_x3_16-0-4-1",
    target_width=3840, target_height=2160,
    min_ratio=2.3,    # 配合 variant 的 WHEN 阈值（x2_8=1.3, x2_16=1.4, x3=2.3, x4=3.3）
)
```

每个 runner 实例按一个固定输入分辨率构建；传进其他分辨率的
clip 会直接抛错。Wrapper 按 `(weights, variant, H, W)` 缓存
runner，所以同一会话内多个分辨率没问题。

## 网络结构说明

所有 variant 共用一致的 4 阶段拓扑，B 个并行的 feature/mapping
分支（B = D / 4 = 2 对应 8 层家族，4 对应 16 层家族）：

| 层               | 输入                  | conv 形状        | PReLU                  |
|------------------|-----------------------|------------------|------------------------|
| feature_1..B     | LUMA (1)              | (4, 1, 5, 5)     | 无                     |
| mapping_s_b      | 4B 通道拼接           | (4, 4B, 3, 3)    | 有（x3/x4 stage 4 例外，是线性）|
| residual_1..B    | MODEL_1..B (4B)       | (4, 4B, 1, 1)    | 有；x3/x4 还多一个共享的输入 PReLU |
| sub_pixel_conv_i | RES_1..B (4B)         | (k, 4B, 3, 3)    | 无                     |
| (aggregation)    | depth-to-space ×scale |                  |                        |

x2 是 1 个 sub_pixel_conv，k=4（= 2²）。x3 是 3 个，每个 k=3。
x4 是 4 个，每个 k=4。任何情况下进 pixel-shuffle 的总通道数 =
scale²。

值得记住的几个细节：

1. **feature pass 是纯线性的。** FSRCNNX 把第一个 PReLU 放在
   `mapping_1` 的输出上，feature pass 自己没有激活函数。
2. **边界处理。** mpv/libplacebo 的 `texOff` 越界采样自动
   `CLAMP_TO_EDGE`。我们的复刻：在输入处一次
   `F.pad(replicate)`（按累计感受野填充每边 7 px），后续所有
   conv 都用 valid 模式。PSNR vs libplacebo 完全保留。
3. **Pixel-shuffle 通道顺序。** Aggregation pass 用
   `channel = sub_x*r + sub_y`（列主序），而 `nn.PixelShuffle`
   用 `channel = sub_y*r + sub_x`（行主序）。我们在
   `PixelShuffle(r)` 之前把 conv 输出按
   `P[i] = (i % r) * r + (i // r)` 重排，效果等价 shader，
   且不改任何权重。

x3 / x4 比 x2 多两个架构差异：

4. **mapping stage 4 是线性的**（无 PReLU）。stage 4 缺的那个
   激活会作为 residual-input PReLU 应用（下一条）。
5. **Residual 多了一个逐通道输入 PReLU**，slope 在所有 4 个
   residual 分支之间共享。数学上：在 mapping_4 输出送进每个
   residual conv 之前，套一个 4*B 个 slope 的 PReLU。

## cuDNN runner 架构

Runner **每个 conv 层一个 cuDNN graph** —— 8 层和 16 层 x2 共
7 个 graph（1 feature + 4 mapping + 1 residual + 1 sub-pixel）。
x3/x4 多一个 residual input PReLU 单独 graph，共 8 个。每个
conv graph 只含 1 个 conv + 它的 epilogue ops；cuDNN heuristic
engine 把每个 graph 内部融合成一个 tensor-core kernel。

支持这件事跑通的三个架构决策：

1. **NHWC 而不是 NCHW。** cuDNN tensor-core conv engine 要求
   channels-last。第一次 probe 用 NCHW，cuDNN 默默选了一个非
   tensor-core 的 fallback，对小通道数甚至**算错了**
   （max abs 0.4）。换成 NHWC 之后和 PyTorch 逐字节相等。

2. **把并行分支合并成更宽的单 conv。** 自然写法
   「两个并行 1→4 feature conv」的通道数没对齐 tensor core 要
   求（单个 1→4 conv 是 6.6 ms / 65 MiB workspace 的 fallback）。
   把分支权重 concat 成一个 1→4B conv 之后掉到 0.28 ms / 0
   workspace。所以 runner 把所有可合并的层都合并：
   `feature` 是 1 个 1→4B conv，`mapping` 是 4B→4B、`residual`
   也是 4B→4B，`sub_pixel` 是 4B→scale²。数学等价，仅仅是
   `cat(W_1, ..., W_B, dim=0)`。

3. **每个 conv 一个 graph，不是一个大 graph。** cuDNN 9.19
   拒绝融合「一个 graph 里 > 1 个 conv」的情况（heuristic 报错
   `mmaNodeCount > 1 && !MATMUL_DESCRIPTOR`）。所以我们建多个
   graph 顺序调用。每个 graph 的 dispatch overhead 大约 13 µs，
   总共 < 100 µs / 帧，相对 PReLU 融合的收益完全可以忽略。

边界处理（输入端一次 `F.pad(replicate)`、feature 和 residual
之间用 PyTorch 切片）和 pixel-shuffle 留在 PyTorch 里 —— 这些
op 都是微秒级，和 graph 本身的开销不在一个数量级。

最终发布物只有 `.npz` 权重 —— 没有按架构、按 cuDNN 版本预编译
的 engine 文件。cuDNN heuristic 在第一次执行时按当前 GPU 自动
选 tactic。

### x3/x4 的脚注：cuDNN 9.19 的融合 bug

理论上 x3/x4 的 residual graph 应该是：input PReLU → conv →
bias → skip add → output PReLU。cuDNN 看上去**编译通过**，但
在 Blackwell sm_120 上输出**数值错误**（小测例 max abs ≈ 0.14）。
把 input PReLU 单独拉出来跑一个 graph，输出再喂进 residual
graph，结果就对了。多一次 dispatch 大概 13 µs / 帧，可以忽略。
如果你自己写 cuDNN-frontend 代码，注意「编译通过 ≠ 计算正确」。

## 仓库结构

```
fsrcnnx-cudnn/
├── shaders/                          # 上游 .glsl 副本，sha256 钉在 arch_spec
├── src/fsrcnnx_cudnn/
│   ├── extract/{arch_spec,parse_glsl}.py     # GLSL → PyTorch 张量
│   ├── model/
│   │   ├── fsrcnnx.py                        # PyTorch reference
│   │   └── cudnn_runner.py                   # 生产 cuDNN-graph 链
│   ├── validate/render_glsl.py               # ffmpeg+libplacebo 地面真值
│   ├── vsfunc.py                             # vapoursynth 帮手（luma + yuv + auto）
│   └── legacy/{build_trt,export_onnx}.py     # TensorRT 路径，见 LEGACY.zh-CN.md
├── tools/                                    # CLI 包装
│   └── legacy/{build_trt,export_onnx}.py
├── examples/
│   ├── fsrcnnx_sr.vpy                        # 直接拿来用的静态 vapoursynth 脚本（env 设目标）
│   └── main.lua                      # mpv lua：自动检测 + 每文件重写 vpy
├── assets/                                   # 本地测试图 + 视频（.gitignore）
└── LEGACY.zh-CN.md                           # TensorRT 路径的故事
```

## 后续可做

- **跨架构验证。** 我们只在 GB10（`sm_120`）上测过。cuDNN
  heuristic engine 应该能在其他 Blackwell / Hopper / Ampere
  上自动适配，无需改代码 —— 如果你在别的架构上跑出问题，
  请提 issue 附上 variant + GPU + cuDNN 版本，或者直接修了
  发 PR。Runner 全部代码就在一个文件里
  （`src/fsrcnnx_cudnn/model/cudnn_runner.py`），各 variant
  的网络结构在 `src/fsrcnnx_cudnn/extract/arch_spec.py`。
- **CUDA Graph capture** 把每帧的 graph 链合成一次 launch。
  目前每个 graph 的 dispatch ~13 µs，capture 之后整条链子变
  成一次 launch。
- **`.npz` 加载时一次合并权重**，避免 runner 构造时小量的
  `np.concatenate`。只影响脚本启动时间，不是每帧。
- **fp8 存储 + 显式 per-tensor scaling。** 把 cuDNN 图的
  `io_data_type` 换成 `FP8_E4M3` / `FP8_E5M2`（fp32 累加器
  不变），在 Blackwell tensor core 上比 fp16 快 ~1.4–1.6×，
  但裸切会导致大约一半输出 NaN —— PReLU 的负向分支和残差加
  都会把激活值推出 fp8 的动态范围。要走通这条路得做逐 conv
  amax 标定，并在 cuDNN graph 里挂上显式的 scale tensor
  （[FE FP8 fwd MHA sample](https://github.com/NVIDIA/cudnn-frontend/blob/main/samples/python/50_scaled_dot_product_attention_fp8_fwd.ipynb)
  有现成的写法）。在朴素 scaling 下端到端 PSNR vs fp32 ref
  只有 30–40 dB，比 fp16 的 67 dB 基线差一档；考虑到 fp16
  本身已经是 142–441 fps，只有真的要再压延迟的场景才值得做。

## Shader 来源

| Shader 文件                       | 来源                                                                                                       |
|-----------------------------------|------------------------------------------------------------------------------------------------------------|
| `FSRCNNX_x2_8-0-4-1.glsl`         | [igv/FSRCNN-TensorFlow release 1.1（官方）](https://github.com/igv/FSRCNN-TensorFlow/releases/tag/1.1)     |
| `FSRCNNX_x2_16-0-4-1.glsl`        | [igv/FSRCNN-TensorFlow release 1.1（官方）](https://github.com/igv/FSRCNN-TensorFlow/releases/tag/1.1)     |
| `FSRCNNX_x3_16-0-4-1.glsl`        | [`awused/dotfiles`](https://github.com/awused/dotfiles/tree/master/mpv/.config/mpv/shaders/fsrcnnx) 镜像   |
| `FSRCNNX_x4_16-0-4-1.glsl`        | [`awused/dotfiles`](https://github.com/awused/dotfiles/tree/master/mpv/.config/mpv/shaders/fsrcnnx) 镜像   |

igv 项目（2017–2021）官方发布了 x2 的两个深度。x3 / x4 截至本
文档写作时没有 igv 官方 release，我们用 awused/dotfiles 的
镜像（保留了上游原始格式）。SHA-256 摘要钉在
`src/fsrcnnx_cudnn/extract/arch_spec.py`。

## Legacy：TensorRT engine 路径

最初的实现把模型编译成 TensorRT torchscript engine。这条路径
保留在 `legacy/` 下作为对比基线，不再是项目推荐的运行方式。
完整故事（为什么换掉、性能数据、还要用怎么用）见
[LEGACY.zh-CN.md](./LEGACY.zh-CN.md)。

## 许可证

LGPL-3.0-or-later，与上游 FSRCNNX shader 一致。`shaders/` 目录
下的 `.glsl` 是上游 LGPL-3.0 文件的 verbatim 副本，原始头部注释
完整保留；项目代码也按 LGPL-3.0-or-later 发布。完整 LGPL 文本
见 `LICENSE`。
