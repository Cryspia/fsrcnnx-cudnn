"""KrigBilateral chroma upscaler — PyTorch reference port of Shiandow's
KrigBilateral.glsl (the canonical mpv user shader, as packaged by igv).

Original GLSL: https://gist.github.com/igv/a015fc885d5c22e6891820ad89555637

Algorithm in three stages, mirroring the GLSL three-pass structure:

  1. LOWRES_Y: downsample the (post-FSRCNNX) luma to the *input* chroma
     grid using a Blackman-windowed 1-D pass per axis (separable),
     producing per-input-chroma-sample (E[Y], Var(Y)).
  2. Guide luma: bilinearly resample luma to the *output* chroma grid
     to obtain the scalar `y` used as the bilateral guide for each
     output pixel.
  3. For each output chroma pixel: gather a 3×3 input-chroma
     neighborhood (replicate-padded), build an 8×8 kriging covariance
     system (Gaussian spatial kernel × bilateral term over luma
     differences, plus a rank-1 trend term in the centered guide
     residual), solve, project the kriging weights onto the 3×3
     chroma neighborhood, and emit U,V.

Output is at (h_out, w_out) which the caller picks. For the
`fsrcnnx_yuv` integration, h_out / w_out = output luma resolution
shifted by the input clip's subsampling — i.e., the output keeps
input subsampling without a follow-up resize.

Hyperparameters are hardcoded to the GLSL defaults (noise=0.05,
radius=1, taps=3 → 3×3 neighborhood). Expose as kwargs only if a
need arises.

Two CUDA kernels carry the load (compiled lazily on first call via
``torch.utils.cpp_extension.load_inline``, cached under
``~/.cache/torch_extensions``):

  * ``lowres_y_kernel`` does stage 1 — a 2-D Blackman integration
    that produces (E[Y], Var(Y)) at the chroma input grid. Equivalent
    to the GLSL's two separable 1-D passes; we fuse them into one.
  * ``krig_kernel`` does stage 3 — 1 thread per output chroma pixel,
    ``M[8][8]`` in registers, fully unrolled Gaussian elimination,
    chroma projection. Matches the GLSL fragment shader's per-pixel
    cost model. Stage 2 (bilinear guide luma) stays as a single
    ``F.interpolate`` call before the kernel.

Runtime dependency: ``ninja`` (the build driver
``torch.utils.cpp_extension.load_inline`` uses); ``nvcc`` is needed
once for the first-time compile but is already on the system for any
CUDA torch install.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# GLSL defaults.
_NOISE = 0.05
_RADIUS_SQ = 1.0
_EPS = 1e-8


def _blackman_kernel(x: torch.Tensor) -> torch.Tensor:
    """Three-term Blackman-Harris-style window from the GLSL:

        Kernel(x) = dot(vec3(0.42659, -0.49656, 0.076849),
                        cos(vec3(0,1,2) * π * (x + 1)))

    Support is |x| ≤ 1 in output-pixel units; caller must mask outside.
    """
    pi = math.pi
    return (
        0.42659
        - 0.49656 * torch.cos(pi * (x + 1.0))
        + 0.076849 * torch.cos(2.0 * pi * (x + 1.0))
    )


def _blackman_resample_matrix(in_len: int, out_len: int,
                              device: torch.device, dtype: torch.dtype
                              ) -> torch.Tensor:
    """Precompute the (out_len, in_len) Blackman resample matrix that
    mirrors KrigBilateral.glsl pass 1/2. Each row holds the weights
    that produce a single output sample as a linear combination of
    input samples. Rows are normalized so weights sum to 1 (the GLSL
    `avg /= W` step)."""
    out_pos = (torch.arange(out_len, device=device, dtype=dtype) + 0.5) / out_len
    in_pos = (torch.arange(in_len, device=device, dtype=dtype) + 0.5) / in_len
    # Distance from each output texel center to each input texel center,
    # in OUTPUT-pixel units (the GLSL `rel` variable).
    diff = (in_pos[None, :] - out_pos[:, None]) * out_len  # (out_len, in_len)
    in_support = diff.abs() < 1.0
    w = _blackman_kernel(diff)
    w = torch.where(in_support, w, torch.zeros_like(w))
    w = w / w.sum(dim=-1, keepdim=True).clamp_min(_EPS)
    return w


_BLACKMAN_TAPS_CACHE: dict[tuple, tuple[torch.Tensor, int, int]] = {}


def _blackman_taps_1d(in_len: int, out_len: int,
                      device: torch.device, dtype: torch.dtype
                      ) -> tuple[torch.Tensor, int, int] | None:
    """Precompute the 1-D Blackman taps for an integer-ratio strided
    resample ``in_len → out_len`` along one axis. Returns
    ``(taps, stride, padding)`` or ``None`` for a non-integer ratio.

    The Blackman taps are translation-invariant in stride units (one
    kernel applies to every output sample), so the per-output cost in
    the CUDA kernel is just ``K = 2*R`` reads × multiply-add.
    """
    if in_len % out_len != 0:
        return None
    R = in_len // out_len
    K = 2 * R
    P = R - 1
    key = (in_len, out_len, str(device), str(dtype))
    cached = _BLACKMAN_TAPS_CACHE.get(key)
    if cached is not None:
        return cached
    j = torch.arange(K, dtype=dtype, device=device)
    # Position of input tap `j` relative to its output texel center, in
    # OUTPUT-pixel units (the GLSL `rel` variable).
    rel = (j - P - (R / 2.0 - 0.5)) / R
    w = _blackman_kernel(rel)
    w = torch.where(rel.abs() < 1.0, w, torch.zeros_like(w))
    w = (w / w.sum().clamp_min(_EPS)).contiguous()
    _BLACKMAN_TAPS_CACHE[key] = (w, R, P)
    return w, R, P


def _lowres_y_blackman(
    y_hi: torch.Tensor, h_c: int, w_c: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Produce (E[Y], Var(Y)) on the (h_c, w_c) chroma grid from `y_hi`.

    Mathematically equivalent to the GLSL's two separable 1-D Blackman
    passes (the 2-D Blackman kernel factors as the outer product of the
    two 1-D taps, and the variance bookkeeping collapses to
    ``E[Y²] - E[Y]²``). For integer ratios the work runs in one fused
    CUDA kernel that does both axes in a single pass; non-integer
    ratios fall back to the dense einsum path.
    """
    device = y_hi.device
    dtype = y_hi.dtype
    h_hi, w_hi = y_hi.shape[-2], y_hi.shape[-1]

    taps_h = _blackman_taps_1d(h_hi, h_c, device, torch.float32)
    taps_w = _blackman_taps_1d(w_hi, w_c, device, torch.float32)
    if (taps_h is not None and taps_w is not None
            and y_hi.is_cuda and dtype in (torch.float16, torch.float32)):
        w_h, stride_h, pad_h = taps_h
        w_w, stride_w, pad_w = taps_w
        y_flat = y_hi[0, 0].to(torch.float16).contiguous()
        ey_out = torch.empty((h_c, w_c), device=device, dtype=torch.float16)
        var_out = torch.empty_like(ey_out)
        ext = _get_cuda_ext()
        ext.lowres_y_launch(
            y_flat, w_h, w_w, ey_out, var_out,
            h_hi, w_hi, h_c, w_c,
            w_h.shape[0], w_w.shape[0], pad_h, pad_w, stride_h, stride_w,
        )
        return ey_out[None, None], var_out[None, None]

    # Non-integer / non-CUDA fallback: original separable einsum path.
    pair_full = torch.cat([y_hi, y_hi * y_hi], dim=1)
    w_h = _blackman_resample_matrix(h_hi, h_c, device, dtype)
    pair_h = torch.einsum('oi,bcij->bcoj', w_h, pair_full)
    p1_mean = pair_h[:, 0:1]
    p1_var = (pair_h[:, 1:2] - p1_mean ** 2).abs()
    pair_for_p2 = torch.cat([p1_mean, p1_mean ** 2, p1_var], dim=1)
    w_w = _blackman_resample_matrix(w_hi, w_c, device, dtype)
    pair_w = torch.einsum('oi,bcji->bcjo', w_w, pair_for_p2)
    final_mean = pair_w[:, 0:1]
    width_var_contribution = (pair_w[:, 1:2] - final_mean ** 2).abs()
    p1_var_resampled = pair_w[:, 2:3]
    return final_mean, width_var_contribution + p1_var_resampled



# ---------------------------------------------------------------------------
# Native CUDA path (the production backend)
# ---------------------------------------------------------------------------
# 1 thread = 1 output chroma pixel. The 8×8 covariance matrix `M` and the
# 8-vector `b` live in thread-local registers; Gaussian elimination is fully
# unrolled at compile time. Neighbor loads go through `__ldg` (read-only
# cache) with manual clamp on the input chroma indices — equivalent to the
# GLSL TMU's clamp-to-edge addressing mode. We match the upstream GLSL's
# unpivoted elimination and skip pivoting; numerical robustness comes from
# a tiny ridge added to `M[k][k]`.

_cuda_ext = None


def _get_cuda_ext():
    """Resolve the KrigBilateral CUDA extension. Prefers the AOT-built
    ``_krig_cuda`` module shipped with the wheel; falls back to a one-time
    JIT compile via ``torch.utils.cpp_extension.load_inline`` reading the
    ``.cu`` source bundled in ``csrc/``. Caches the result module-level.

    Cold-start cost:
      * AOT path: 0 (the .so is already loaded by the time Python imports
        this package).
      * JIT fallback: ~15-25 s the first run on a new (Python, CUDA, GPU
        arch) combination; subsequent runs reload instantly from
        ``~/.cache/torch_extensions``.
    """
    global _cuda_ext
    if _cuda_ext is not None:
        return _cuda_ext

    # AOT path — prebuilt extension shipped in the wheel.
    try:
        from . import _krig_cuda    # type: ignore[attr-defined]
        _cuda_ext = _krig_cuda
        return _cuda_ext
    except ImportError:
        pass

    # JIT fallback — compile from the bundled .cu source.
    from importlib import resources
    from torch.utils.cpp_extension import load_inline

    cu_src = (resources.files(__package__) / 'csrc' / 'chroma_krig.cu').read_text()
    cpp_decl = (
        '#include <torch/extension.h>\n'
        'void krig_launch(\n'
        '    torch::Tensor y_hi, torch::Tensor ey, torch::Tensor var,\n'
        '    torch::Tensor u_in, torch::Tensor v_in,\n'
        '    torch::Tensor u_out, torch::Tensor v_out,\n'
        '    int64_t H_hi, int64_t W_hi,\n'
        '    int64_t h_in, int64_t w_in, int64_t h_out, int64_t w_out,\n'
        '    double scale_y, double scale_x,\n'
        '    double guide_scale_y, double guide_scale_x);\n'
        'void lowres_y_launch(\n'
        '    torch::Tensor y_hi, torch::Tensor w_h, torch::Tensor w_w,\n'
        '    torch::Tensor ey_out, torch::Tensor var_out,\n'
        '    int64_t H_hi, int64_t W_hi, int64_t h_out, int64_t w_out,\n'
        '    int64_t K_h, int64_t K_w, int64_t pad_h, int64_t pad_w,\n'
        '    int64_t stride_h, int64_t stride_w);\n'
    )
    _cuda_ext = load_inline(
        name='fsrcnnx_krig_cuda',
        cpp_sources=cpp_decl,
        cuda_sources=cu_src,
        functions=['krig_launch', 'lowres_y_launch'],
        extra_cuda_cflags=['-O3', '--use_fast_math', '-lineinfo'],
        verbose=False,
    )
    return _cuda_ext


def precompile() -> None:
    """Eagerly trigger the JIT compile so that the first chroma frame
    doesn't pay the ~18 s nvcc cost. Idempotent — safe to call from a
    setup hook, CI step, or one-liner before playback::

        python -c "from fsrcnnx_cudnn.chroma_krig import precompile; precompile()"
    """
    _get_cuda_ext()


def _krig_chroma_cuda(
    y_hi: torch.Tensor,
    uv_in: torch.Tensor,
    h_out: int,
    w_out: int,
) -> torch.Tensor:
    """Native CUDA stage 3, sandwiched between stages 1 (Blackman LOWRES_Y
    in PyTorch) and 2 (bilinear guide via F.interpolate). Single-batch."""
    assert y_hi.is_cuda and uv_in.is_cuda
    assert y_hi.shape[0] == 1 and uv_in.shape[0] == 1
    in_dtype = uv_in.dtype
    y_hi_h = y_hi.to(torch.float16)
    uv_in_h = uv_in.to(torch.float16)

    h_in, w_in = uv_in_h.shape[-2], uv_in_h.shape[-1]
    H_hi, W_hi = y_hi_h.shape[-2], y_hi_h.shape[-1]
    ey_in, var_in = _lowres_y_blackman(y_hi_h, h_in, w_in)

    y_hi_c = y_hi_h[0, 0].contiguous()
    ey_c = ey_in[0, 0].contiguous()
    var_c = var_in[0, 0].contiguous()
    u_c = uv_in_h[0, 0].contiguous()
    v_c = uv_in_h[0, 1].contiguous()
    u_out_t = torch.empty((h_out, w_out), device=y_hi.device, dtype=torch.float16)
    v_out_t = torch.empty_like(u_out_t)

    ext = _get_cuda_ext()
    ext.krig_launch(
        y_hi_c, ey_c, var_c, u_c, v_c,
        u_out_t, v_out_t,
        H_hi, W_hi,
        h_in, w_in, h_out, w_out,
        h_in / float(h_out), w_in / float(w_out),
        H_hi / float(h_out), W_hi / float(w_out),
    )

    out = torch.stack([u_out_t, v_out_t], dim=0)[None]
    return out.to(in_dtype)



def krig_bilateral_chroma(
    y_hi: torch.Tensor,
    uv_in: torch.Tensor,
    h_out: int,
    w_out: int,
) -> torch.Tensor:
    """Upscale chroma `uv_in` (1, 2, h_in, w_in) → (1, 2, h_out, w_out)
    guided by `y_hi` (1, 1, H_hi, W_hi). Values in [0, 1].

    Runs the two CUDA kernels defined above. The caller (``fsrcnnx_yuv``)
    already guarantees the preconditions: cuDNN backend, integer YUV,
    single-batch frame.
    """
    if not (y_hi.is_cuda and uv_in.is_cuda):
        raise RuntimeError(
            "krig_bilateral_chroma requires CUDA tensors; got "
            f"y_hi.device={y_hi.device}, uv_in.device={uv_in.device}"
        )
    if y_hi.shape[0] != 1:
        raise RuntimeError(
            "krig_bilateral_chroma is single-batch (vapoursynth feeds one "
            f"frame at a time); got y_hi.shape={tuple(y_hi.shape)}"
        )
    return _krig_chroma_cuda(y_hi, uv_in, h_out, w_out)
