"""VapourSynth integration: run FSRCNNX as a chain of cuDNN graphs
inside the filter graph. Mirrors vsrife's frame-to-tensor /
tensor-to-frame pattern so it composes cleanly with vsrife.

Two entry points:

  fsrcnnx_luma(clip, weights, variant) -> clip
      Input: 1-plane luma clip (vs.GRAY, float32 [0,1] or 16/8-bit
      integer that we'll normalize). Output: same plane, 2× spatial.

  fsrcnnx_yuv(clip, weights, variant) -> clip
      Input: YUV clip (any subsampling). Output: 2× spatial in both
      luma and chroma. Luma runs through the cuDNN runner; chroma
      is bicubic-upscaled via core.resize so the output keeps the
      same 4:2:0 / 4:2:2 / 4:4:4 ratio.

Static shape: each runner is built for a specific (H, W). For
multiple resolutions, instantiate separate runners.

For backwards compatibility this module also still accepts an
`engine_path` argument that uses the older TRT-engine path
(slower, no longer the default).
"""

from __future__ import annotations

import re
from pathlib import Path
from threading import Lock

import numpy as np
import torch
import torch.nn.functional as F
# Importing torch_tensorrt registers the TensorRT torchscript custom
# class. Without this import, `torch.jit.load` of an engine .ts file
# fails with `Unknown type name __torch__.torch.classes.tensorrt.Engine`.
import torch_tensorrt  # noqa: F401
import vapoursynth as vs

from .chroma_krig import krig_bilateral_chroma


_ENGINE_SHAPE_RE = re.compile(r"_(?P<w>\d+)x(?P<h>\d+)_")


def _parse_engine_shape(engine_path: Path) -> tuple[int, int]:
    """Pull (h, w) out of the engine filename.  Filename format:
    `FSRCNNX_x2_8-0-4-1_{W}x{H}_{precision}_{gpu}_trt-{ver}.ts`."""
    m = _ENGINE_SHAPE_RE.search(engine_path.name)
    if not m:
        raise ValueError(f"can't parse W×H from engine path: {engine_path}")
    return int(m.group("h")), int(m.group("w"))


_engine_cache: dict[Path, torch.jit.ScriptModule] = {}
_engine_lock = Lock()


def _load_engine(engine_path: Path, device: torch.device) -> torch.jit.ScriptModule:
    with _engine_lock:
        cached = _engine_cache.get(engine_path)
        if cached is not None:
            return cached
        engine = torch.jit.load(str(engine_path)).to(device).eval()
        _engine_cache[engine_path] = engine
        return engine


# cuDNN runner cache, keyed by (weights, variant, H, W).
_runner_cache: dict[tuple, "object"] = {}
_runner_lock = Lock()


def _load_cudnn_runner(weights_npz: Path, variant_name: str,
                        H: int, W: int, device: torch.device):
    from .model.cudnn_runner import FSRCNNXcuDNNRunner
    key = (str(weights_npz), variant_name, H, W, str(device))
    with _runner_lock:
        cached = _runner_cache.get(key)
        if cached is not None:
            return cached
        runner = FSRCNNXcuDNNRunner(weights_npz, variant_name, H=H, W=W, device=device)
        # cuDNN graph warmup with zeros — first forward call compiles
        # the cuDNN execution plan (~50-200 ms one-shot per shape).
        # Doing it here amortises the cost onto filter-load time
        # instead of mpv's first inference request.
        with torch.inference_mode():
            _z = torch.zeros(1, 1, H, W, dtype=torch.float32, device=device)
            runner.forward(_z).clamp_(0, 1)
            torch.cuda.synchronize(device=device)
        _runner_cache[key] = runner
        return runner


def _max_for_format(fmt: vs.VideoFormat) -> float:
    """1.0 for float, otherwise full-range max for an integer format."""
    if fmt.sample_type == vs.FLOAT:
        return 1.0
    return float((1 << fmt.bits_per_sample) - 1)


def _frame_y_to_tensor(frame: vs.VideoFrame, device: torch.device) -> torch.Tensor:
    """Pull the Y plane (or the only plane of a GRAY clip) into a
    (1, 1, H, W) float32 tensor in [0, 1]. Normalization runs on the
    GPU after upload — at 4K the alternative `arr.astype(fp32)/1023`
    on the CPU is 5+ ms per plane on a 20-core ARM, while the GPU
    pass is sub-millisecond and overlaps with kernel work."""
    arr = np.asarray(frame[0])
    fmt = frame.format
    t = torch.from_numpy(arr).to(device, non_blocking=True)
    if fmt.sample_type == vs.FLOAT:
        return t.float()[None, None]
    return (t.float() / _max_for_format(fmt))[None, None]


def _write_plane_gpu(
    tensor: torch.Tensor, dst_frame: vs.VideoFrame, plane_idx: int,
) -> None:
    """Write a 2D tensor (already on GPU, fp32 in [0, 1] for ints or
    fp32 native for float formats) into `dst_frame[plane_idx]`.

    Path that avoids CPU pixel work: quantize on GPU into int16 (which
    is bit-equivalent to uint16 for any sub-16-bit YUV — common formats
    8/10/12-bit all fit comfortably under int16's 32767 ceiling), wrap
    the destination plane buffer as a torch CPU tensor that *aliases*
    vapoursynth's frame memory, and `copy_` directly from GPU into
    that buffer. Saves the two CPU passes that the obvious
    `.cpu().numpy().astype().copyto(...)` chain otherwise costs.

    For the rare 16-bit-full / float formats we fall back to
    `.cpu().numpy().astype()` which has to land in CPU memory anyway.
    """
    fmt = dst_frame.format
    arr = np.asarray(dst_frame[plane_idx])

    if fmt.sample_type == vs.FLOAT:
        # float formats: write the fp32 tensor directly.
        dst_t = torch.from_numpy(arr)
        dst_t.copy_(tensor)
        return

    max_val = _max_for_format(fmt)
    if arr.itemsize == 1:
        # 8-bit YUV: destination plane is uint8. PyTorch supports uint8
        # GPU→CPU copy_ directly, so we don't need the int16 reinterpret
        # trick (which would halve the plane width).
        q = (tensor * max_val + 0.5).clamp_(0, max_val).to(torch.uint8)
        dst_t = torch.from_numpy(arr)
        dst_t.copy_(q)
    elif fmt.bits_per_sample <= 12:
        # int16 trick: max representable = 32767, plenty of headroom for
        # 10/12-bit YUV (max 4095). Reinterpret the uint16 destination
        # buffer as int16 — same bit layout in [0, 32767]. Same byte
        # count per element so the shape is preserved.
        q = (tensor * max_val + 0.5).clamp_(0, max_val).to(torch.int16)
        dst_t = torch.from_numpy(arr.view(np.int16))
        dst_t.copy_(q)
    else:
        # 16-bit-full: int16 overflows; round-trip via int32 + astype.
        q = (tensor * max_val + 0.5).clamp_(0, max_val).to(torch.int32)
        np.copyto(arr, q.cpu().numpy().astype(arr.dtype))


def _tensor_to_frame_y(tensor: torch.Tensor, dst_frame: vs.VideoFrame) -> vs.VideoFrame:
    """Write a (1, 1, H, W) tensor back into the dst_frame's Y plane,
    quantizing to dst_frame.format. See `_write_plane_gpu` for the
    direct-buffer pattern that keeps the writeback off the CPU."""
    t = tensor.squeeze(0).squeeze(0).clamp_(0.0, 1.0)
    _write_plane_gpu(t, dst_frame, 0)
    return dst_frame


def _wrap_cudnn(clip: vs.VideoNode, runner, dev: torch.device) -> vs.VideoNode:
    """Wrap a FSRCNNXcuDNNRunner as a per-frame VapourSynth callback."""
    scale = runner.scale
    # keep=True (BlankClip's "all-frames-share-one-buffer" memory
    # optimisation) is unsafe when ModifyFrame's selector writes
    # in-place: under CF>1, two worker threads can land in
    # _inference simultaneously with the SAME f[1] backing buffer
    # → both write through it → bottom-rows corruption on whichever
    # frame happens to land second. keep=False forces a fresh
    # output buffer per request, eliminating the race.
    out_clip = clip.std.BlankClip(
        width=clip.width * scale, height=clip.height * scale,
        length=clip.num_frames, keep=False,
    )

    @torch.inference_mode()
    def _inference(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
        src = f[0]
        x = _frame_y_to_tensor(src, dev)  # already (1, 1, H, W) float32 [0,1]
        y = runner.forward(x).float()
        return _tensor_to_frame_y(y, f[1])

    out = out_clip.std.ModifyFrame(clips=[clip, out_clip], selector=_inference)
    # Copy frame props (mpv's `_MP_IMAGE`, `_Matrix`, HDR mastering, …)
    # from the source clip onto the upscaled output. BlankClip-derived
    # frames don't carry these by default, and missing `_MP_IMAGE`
    # specifically crashes mpv's vf_vapoursynth filter chain.
    return out.std.CopyFrameProps(prop_src=clip)


def _gate_passes(
    clip_w: int, clip_h: int,
    target_w: int | None, target_h: int | None,
    min_ratio: float,
) -> bool:
    """Reproduce the shader's `//!WHEN OUTPUT.w/LUMA.w > R AND
    OUTPUT.h/LUMA.h > R` gate. `R` is 1.3 in the 8-layer shader and
    1.4 in the 16-layer one; we expose it as `min_ratio` since the
    caller may want to tune. If neither target is given, default to
    "always apply" (target_h/w of None means we don't have display
    info and trust the caller)."""
    if target_w is None and target_h is None:
        return True
    if target_w is not None and clip_w > 0:
        if target_w / clip_w <= min_ratio:
            return False
    if target_h is not None and clip_h > 0:
        if target_h / clip_h <= min_ratio:
            return False
    return True


def fsrcnnx_luma(
    clip: vs.VideoNode,
    weights_npz: str | Path | None = None,
    variant: str | None = None,
    *,
    engine_path: str | Path | None = None,
    device: str | torch.device = "cuda",
    target_width: int | None = None,
    target_height: int | None = None,
    min_ratio: float = 1.3,
) -> vs.VideoNode:
    """2× super-resolve a luma-only (vs.GRAY) clip. Output keeps the
    same pixel format; the spatial dims are doubled.

    Two backends, choose ONE:
      * Default (recommended): pass `weights_npz` + `variant`. We
        build cuDNN graphs at the clip's resolution. ~2× faster
        than the TRT path, no engine artifact to ship per shape.
      * Legacy: pass `engine_path` to load a pre-built TRT
        torchscript engine.

    `target_width` / `target_height` reproduce the shader's
    `//!WHEN OUTPUT/LUMA > min_ratio` gate. Pass your final display
    resolution and we skip SR (return clip unchanged) if the
    display is not at least `min_ratio` × the source. Default
    `min_ratio` is 1.3, matching `FSRCNNX_x2_8-0-4-1.glsl`; the
    16-layer shader uses 1.4 — pass `min_ratio=1.4` if you're
    using that variant.
    """
    if clip.format is None or clip.format.color_family != vs.GRAY:
        raise vs.Error("fsrcnnx_luma: input clip must be GRAY (single plane)")

    if not _gate_passes(clip.width, clip.height, target_width, target_height, min_ratio):
        return clip

    dev = torch.device(device)

    use_cudnn = engine_path is None
    if use_cudnn:
        if weights_npz is None or variant is None:
            raise vs.Error(
                "fsrcnnx_luma: pass either (weights_npz + variant) for cuDNN "
                "backend, or engine_path for legacy TRT backend"
            )
        runner = _load_cudnn_runner(Path(weights_npz), variant, clip.height, clip.width, dev)
        return _wrap_cudnn(clip, runner, dev)

    # Legacy TRT path
    engine_path = Path(engine_path)
    eng_h, eng_w = _parse_engine_shape(engine_path)
    if (clip.height, clip.width) != (eng_h, eng_w):
        raise vs.Error(
            f"fsrcnnx_luma: engine was built for {eng_w}×{eng_h}, "
            f"clip is {clip.width}×{clip.height}"
        )
    engine = _load_engine(engine_path, dev)

    # Output clip: same format, 2× width and 2× height. keep=False —
    # see _wrap_cudnn comment: BlankClip(keep=True) shares the same
    # buffer across the whole clip, which races under ModifyFrame
    # CF>1 (concurrent selector calls write through the SAME f[1]).
    out_clip = clip.std.BlankClip(
        width=clip.width * 2,
        height=clip.height * 2,
        length=clip.num_frames,
        keep=False,
    )

    @torch.inference_mode()
    def _inference(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
        src = f[0]
        x = _frame_y_to_tensor(src, dev)
        y = engine(x)
        # Write into the second (mutable) frame, which has the
        # 2× dimensions.
        return _tensor_to_frame_y(y, f[1].copy())

    out = out_clip.std.ModifyFrame(clips=[clip, out_clip], selector=_inference)
    return out.std.CopyFrameProps(prop_src=clip)


def select_variant(target_width: int, target_height: int,
                    source_width: int, source_height: int,
                    family: str = "16-layer") -> str | None:
    """Pick the best FSRCNNX variant for a (source → target) upscale.

    The shaders come in three SR factors (x2 / x3 / x4). For a given
    (source, target) pair, we want the largest factor whose
    `factor × source` fits inside `target` — that minimizes the
    amount of leftover work mpv's bicubic chroma path has to do
    afterwards, while keeping all SR work on the (faster, sharper)
    learned model.

    The ratio used for selection is `min(target_w/source_w,
    target_h/source_h)` — the smaller of the two axes. This is
    the *aspect-preserving* upscale ratio: if the source is
    letterboxed or pillarboxed onto the display (e.g. a 16:9 video
    on an ultrawide 21:9 panel), only the smaller dimension fills
    the screen so the larger one is unused. Using `min` here picks
    the variant that matches the actually-rendered area; using
    `max` would over-trigger SR on ultrawide displays (selecting
    x3 when x2 is enough for the visible video, etc.).

    Selection:
        ratio < 1.3        → None (skip SR; matches shader WHEN gate)
        1.3 ≤ ratio < 2.5  → x2
        2.5 ≤ ratio < 3.5  → x3
        3.5 ≤ ratio        → x4

    `family` is `"16-layer"` (default; recommended) or `"8-layer"`
    (only x2 exists; faster but lower quality on tight budgets).
    Returns the variant name from `VARIANTS`, or `None` if SR
    should be skipped (gate fails).
    """
    if source_width <= 0 or source_height <= 0:
        return None
    rw = target_width / source_width
    rh = target_height / source_height
    ratio = min(rw, rh)

    if ratio < 1.3:
        return None

    if family == "8-layer":
        # 8-layer only ships x2; refuse if user asks for higher scale.
        if ratio >= 2.5:
            raise vs.Error(
                f"8-layer family only has x2 ({ratio:.2f}× requested); "
                f"either crank up the target OR switch family='16-layer'."
            )
        return "FSRCNNX_x2_8-0-4-1"

    if family != "16-layer":
        raise vs.Error(f"unknown family {family!r}; expected '8-layer' or '16-layer'")

    if ratio < 2.5:
        return "FSRCNNX_x2_16-0-4-1"
    if ratio < 3.5:
        return "FSRCNNX_x3_16-0-4-1"
    return "FSRCNNX_x4_16-0-4-1"


def fsrcnnx_yuv_auto(
    clip: vs.VideoNode,
    weights_dir: str | Path,
    target_width: int,
    target_height: int,
    *,
    family: str = "16-layer",
    device: str | torch.device = "cuda",
    chroma_kernel: str = "Lanczos",
    output_subsampling: tuple[int, int] | None = None,
) -> vs.VideoNode:
    """Convenience wrapper around `fsrcnnx_yuv` that picks the right
    variant automatically based on `source / target` ratio.

    `weights_dir` should contain `.npz` files named exactly
    `{variant}.npz` (e.g. `FSRCNNX_x3_16-0-4-1.npz`).

    If the source/target ratio is below 1.3 (display not meaningfully
    larger than source) we skip SR entirely and pass the clip through
    untouched — matching upstream shader behaviour."""
    variant = select_variant(target_width, target_height, clip.width, clip.height, family=family)
    if variant is None:
        return clip
    weights_path = Path(weights_dir) / f"{variant}.npz"
    if not weights_path.exists():
        raise vs.Error(f"missing weights for selected variant: {weights_path}")
    return fsrcnnx_yuv(
        clip,
        weights_npz=weights_path,
        variant=variant,
        device=device,
        chroma_kernel=chroma_kernel,
        target_width=target_width,
        target_height=target_height,
        output_subsampling=output_subsampling,
    )


_GPU_CHROMA_MODES = {"Bilinear": "bilinear", "Bicubic": "bicubic", "Point": "nearest"}
_KRIG_KERNEL = "KrigBilateral"
# Chroma kernels that require the all-GPU fused path (cuDNN backend +
# integer YUV). Includes the F.interpolate fast modes and the kriging
# upscaler. Used to gate `output_subsampling` overrides and to choose
# the per-frame callback branch.
_GPU_CHROMA_KERNELS = frozenset(_GPU_CHROMA_MODES) | {_KRIG_KERNEL}


def fsrcnnx_yuv(
    clip: vs.VideoNode,
    weights_npz: str | Path | None = None,
    variant: str | None = None,
    *,
    engine_path: str | Path | None = None,
    device: str | torch.device = "cuda",
    chroma_kernel: str = "Lanczos",
    target_width: int | None = None,
    target_height: int | None = None,
    min_ratio: float = 1.3,
    output_subsampling: tuple[int, int] | None = None,
) -> vs.VideoNode:
    """2× / 3× / 4× super-resolve a YUV clip. Luma runs through
    FSRCNNX (cuDNN or legacy TRT); chroma is upscaled to preserve
    subsampling.

    ``chroma_kernel``: default ``Lanczos`` (zimg CPU). Pass
    ``Bicubic`` / ``Bilinear`` / ``Point`` to route chroma through
    GPU ``F.interpolate`` when the CPU is contended by other
    filters. Pass ``KrigBilateral`` for the high-quality luma-guided
    kriging upscaler (CUDA port of igv's ``KrigBilateral.glsl``).
    See PERFORMANCE.md for the measurement breakdown. The
    ``KrigBilateral`` and ``Bicubic`` / ``Bilinear`` / ``Point``
    modes all require the all-GPU fused path: cuDNN backend (no
    ``engine_path``) and integer YUV with ≤12 bits per sample.

    `target_width` / `target_height` / `min_ratio` reproduce the
    shader's `//!WHEN OUTPUT/LUMA > min_ratio` gate. See
    `fsrcnnx_luma` for details. If the gate fails the input clip is
    returned unchanged (no upscale anywhere).

    `output_subsampling`: optional ``(sub_w, sub_h)`` override for
    output chroma subsampling. ``None`` (default) keeps the input
    clip's subsampling. Use case: caller feeds 4:4:4 (e.g. RGB→YUV
    chain that skipped chroma downsample) but the consumer wants
    4:2:0 — pass ``(1, 1)`` to fold the chroma resize into the same
    fused F.interpolate as the SR pass. When input chroma already
    sits at the target output chroma resolution this becomes an
    identity resample (one fewer chroma round-trip).
    """
    if clip.format is None or clip.format.color_family != vs.YUV:
        raise vs.Error("fsrcnnx_yuv: input clip must be YUV")
    if not _gate_passes(clip.width, clip.height, target_width, target_height, min_ratio):
        return clip
    if clip.format.num_planes != 3:
        raise vs.Error(f"fsrcnnx_yuv: expected 3 planes, got {clip.format.num_planes}")
    if output_subsampling is not None and chroma_kernel not in _GPU_CHROMA_KERNELS:
        raise vs.Error(
            "fsrcnnx_yuv: output_subsampling override requires a GPU "
            "chroma kernel (Bicubic / Bilinear / Point / KrigBilateral); "
            f"got {chroma_kernel!r}. The split path resizes chroma via "
            "vapoursynth zimg and would need a separate resampler to "
            "fold the subsampling change in."
        )
    if chroma_kernel == _KRIG_KERNEL:
        # KrigBilateral is luma-guided and lives entirely in the fused
        # GPU callback (it needs SR'd luma as the guide signal). The
        # split path can't supply that, and zimg has no equivalent, so
        # we hard-require the fused path's preconditions here rather
        # than silently downgrading.
        if engine_path is not None:
            raise vs.Error(
                "fsrcnnx_yuv: chroma_kernel='KrigBilateral' requires the "
                "cuDNN backend (drop `engine_path`)."
            )
        if clip.format.sample_type != vs.INTEGER:
            raise vs.Error(
                "fsrcnnx_yuv: chroma_kernel='KrigBilateral' requires an "
                "integer YUV input."
            )
        if clip.format.bits_per_sample > 12:
            raise vs.Error(
                "fsrcnnx_yuv: chroma_kernel='KrigBilateral' supports "
                "≤12 bits per sample (8/10/12-bit YUV)."
            )

    core = vs.core
    dev = torch.device(device)
    use_cudnn = engine_path is None

    # Fused (all-GPU) path: cuDNN backend + GPU-supported chroma kernel
    # + integer YUV (most streaming content). Single ModifyFrame
    # callback uploads YUV once, runs luma SR + GPU chroma upsample,
    # writes back via the int16 direct-buffer trick — no CPU pixel
    # passes. Serial on the GPU. Not necessarily faster than the
    # split path: zimg chroma running on CPU often overlaps with the
    # GPU luma SR (heterogeneous parallelism) and wins on overall
    # latency; pick this path when CPU is contended or when the
    # caller specifically wants a single-stream GPU pipeline.
    fast_kernel = _GPU_CHROMA_MODES.get(chroma_kernel)
    use_krig = chroma_kernel == _KRIG_KERNEL
    can_fast = (
        use_cudnn
        and (fast_kernel is not None or use_krig)
        and clip.format.bits_per_sample <= 12
        and clip.format.sample_type == vs.INTEGER
    )

    if can_fast:
        runner = _load_cudnn_runner(
            Path(weights_npz), variant, clip.height, clip.width, dev,
        )
        scale = runner.scale
        out_w = clip.width * scale
        out_h = clip.height * scale
        if output_subsampling is not None:
            sub_w, sub_h = output_subsampling
        else:
            sub_w, sub_h = clip.format.subsampling_w, clip.format.subsampling_h
        chroma_w_out = out_w >> sub_w
        chroma_h_out = out_h >> sub_h

        in_sub = (clip.format.subsampling_w, clip.format.subsampling_h)
        if output_subsampling is not None and output_subsampling != in_sub:
            out_format = core.query_video_format(
                clip.format.color_family,
                clip.format.sample_type,
                clip.format.bits_per_sample,
                sub_w, sub_h,
            )
            # keep=False to avoid the ModifyFrame CF>1 race on shared
            # output buffer (see _wrap_cudnn comment).
            out_clip = core.std.BlankClip(
                clip=clip, width=out_w, height=out_h,
                format=out_format.id, length=clip.num_frames, keep=False,
            )
        else:
            out_clip = core.std.BlankClip(
                clip=clip, width=out_w, height=out_h,
                length=clip.num_frames, keep=False,
            )
        max_val = float((1 << clip.format.bits_per_sample) - 1)
        # ColorRange-aware normalisation for krig's luma guide. limited
        # (TV) Y in [16..235] · 2^(bps-8), full (PC) Y in [0..2^bps-1].
        # The bilateral similarity threshold inside krig is calibrated
        # for guides in [0, 1]; if we feed it raw-scaled limited Y
        # (which only covers ~85% of [0, 1]) the threshold is effectively
        # wider relative to the data range. Range-normalising stretches
        # limited Y to [0, 1] so similar-luma weighting matches full.
        _bps = clip.format.bits_per_sample
        _LIMITED_Y_LO_8  = 16
        _LIMITED_Y_HI_8  = 235
        _y_offset_lim = float(_LIMITED_Y_LO_8 << (_bps - 8))
        _y_scale_lim  = float((_LIMITED_Y_HI_8 - _LIMITED_Y_LO_8) << (_bps - 8))
        _y_offset_norm_lim = _y_offset_lim / max_val
        _y_scale_norm_lim  = _y_scale_lim  / max_val

        @torch.inference_mode()
        def _fused(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
            src, dst = f[0], f[1]
            y_arr = np.asarray(src[0])
            u_arr = np.asarray(src[1])
            v_arr = np.asarray(src[2])

            y_gpu = torch.from_numpy(y_arr).to(dev, non_blocking=True)
            u_gpu = torch.from_numpy(u_arr).to(dev, non_blocking=True)
            v_gpu = torch.from_numpy(v_arr).to(dev, non_blocking=True)

            # Normalize all three planes to [0, 1] on GPU before any
            # processing, so _write_plane_gpu's dequantize math lines up.
            y_norm = (y_gpu.float() / max_val)[None, None]
            u_norm = (u_gpu.float() / max_val)[None, None]
            v_norm = (v_gpu.float() / max_val)[None, None]

            y_sr = runner.forward(y_norm).clamp_(0.0, 1.0)

            if use_krig:
                # KrigBilateral's CUDA kernel is fp16-native. Pre-allocate
                # fp16 output buffers so krig_bilateral_chroma writes
                # straight into them (zero-copy mode, no internal
                # torch.stack). y_sr is already fp16 from the cuDNN
                # runner; u_norm/v_norm get cast inside the wrapper.
                # Range-normalise the luma guide per source's
                # _ColorRange so similarity weighting matches full vs.
                # limited input. Missing prop ⇒ limited (BT.709 default).
                # Math stays in fp16 — both constants are exactly
                # representable up to the precision the guide needs, so
                # the extra fp32 round-trip would be pure overhead.
                cr = int(src.props.get("_ColorRange", 1))
                if cr == 0:  # full
                    y_sr_guide = y_sr
                else:        # limited (default)
                    y_sr_guide = (
                        (y_sr - _y_offset_norm_lim) / _y_scale_norm_lim
                    ).clamp_(0.0, 1.0)
                u_up = torch.empty((1, 1, chroma_h_out, chroma_w_out),
                                    device=dev, dtype=torch.float16)
                v_up = torch.empty_like(u_up)
                krig_bilateral_chroma(
                    y_sr_guide, u_norm, v_norm, u_out=u_up, v_out=v_up,
                )
                u_up.clamp_(0.0, 1.0)
                v_up.clamp_(0.0, 1.0)
            else:
                interp_kw = dict(size=(chroma_h_out, chroma_w_out), mode=fast_kernel)
                if fast_kernel != "nearest":
                    interp_kw["align_corners"] = False
                u_up = F.interpolate(u_norm, **interp_kw).clamp_(0.0, 1.0)
                v_up = F.interpolate(v_norm, **interp_kw).clamp_(0.0, 1.0)

            _write_plane_gpu(y_sr.squeeze(0).squeeze(0), dst, 0)
            _write_plane_gpu(u_up.squeeze(0).squeeze(0), dst, 1)
            _write_plane_gpu(v_up.squeeze(0).squeeze(0), dst, 2)
            return dst

        out = out_clip.std.ModifyFrame(clips=[clip, out_clip], selector=_fused)
        # Copy frame props from source to upscaled output. mpv's
        # vf_vapoursynth tags incoming frames with `_MP_IMAGE` and
        # expects to round-trip it; without this the chain crashes.
        return out.std.CopyFrameProps(prop_src=clip)

    # Split (heterogeneous-parallel) path: split planes, fsrcnnx_luma
    # on Y (GPU), vapoursynth resize on chroma (CPU/zimg). The CPU
    # chroma resize runs concurrently with the GPU luma SR — at 4K
    # this typically wins on wall-clock vs. the all-GPU fused path
    # because we're using cores that would otherwise idle. Hits when
    # caller passed engine_path (legacy TRT) or chose a chroma kernel
    # PyTorch's F.interpolate doesn't implement (Lanczos etc.).
    y = core.std.ShufflePlanes(clip, planes=0, colorfamily=vs.GRAY)
    u = core.std.ShufflePlanes(clip, planes=1, colorfamily=vs.GRAY)
    v = core.std.ShufflePlanes(clip, planes=2, colorfamily=vs.GRAY)

    y_sr = fsrcnnx_luma(
        y, weights_npz=weights_npz, variant=variant,
        engine_path=engine_path, device=device,
    )
    scale = y_sr.width // y.width
    chroma_w = u.width * scale
    chroma_h = u.height * scale
    resize_fn = getattr(core.resize, chroma_kernel)
    u_sr = resize_fn(u, width=chroma_w, height=chroma_h)
    v_sr = resize_fn(v, width=chroma_w, height=chroma_h)

    out = core.std.ShufflePlanes(
        clips=[y_sr, u_sr, v_sr],
        planes=[0, 0, 0],
        colorfamily=vs.YUV,
    )
    return out.std.CopyFrameProps(prop_src=clip)
