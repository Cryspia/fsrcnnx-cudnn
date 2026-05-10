"""Parse FSRCNNX .glsl into PyTorch-shaped weight tensors.

Walks each `//!HOOK ...` pass, locates the `vec4 hook() { ... }` body,
extracts:
  - the bias (the first `vec4 res = vec4(...);` initializer)
  - the per-(kernel-position, input-bind) conv weights (each
    `res += {vec4|mat4}(...) * INPUT_texOff(...)` line)
  - skip connections (`res += FEATURE{1,2}_texOff(0);` lines with no
    coefficient — these are identity adds, not learned weights)
  - the PReLU slope (the `res = max(...) + vec4(...) * min(...)` line)

and reshapes them to PyTorch Conv2d/PReLU layouts.

Input convention (GLSL):
  texOff(vec2(x, y)) samples at horizontal offset x, vertical offset y.
  Outer loop is x (column), inner loop is y (row).

Output convention (PyTorch):
  Conv2d.weight has shape (out_ch, in_ch, kh, kw).
  kh varies vertically, kw horizontally.
  We store kw = x_offset + center_w, kh = y_offset + center_h.

For multi-input passes, mat4 is column-major: mat4(c0r0, c0r1, c0r2,
c0r3, c1r0, ...).  Column j is the contribution of input channel j
(of that bind) to all 4 output rows. So
    weight[out_ch=i, in_ch=(bind_offset + j), kh, kw] = mat4_args[j*4 + i]
where bind_offset is the cumulative channel offset of the bind in
the concatenated input ordering (0 for first bind, 4 for second, ...).
"""

from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .arch_spec import LayerSpec, VariantSpec, expected_weight_count


# A floating point literal: optional sign, digits, optional fraction, optional exponent.
_FLOAT_RE = r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"


def _vec_re(n: int) -> re.Pattern:
    """`vecN(f0, f1, ..., f_{N-1})` with N capture groups."""
    fields = r"\s*,\s*".join([rf"({_FLOAT_RE})"] * n)
    return re.compile(rf"vec{n}\s*\(\s*{fields}\s*\)")


def _mat_re(rows: int, cols: int) -> re.Pattern:
    """`mat{cols}x{rows}(...)` (or `matN(...)` when rows==cols).
    Captures rows*cols floats in column-major order."""
    n = rows * cols
    fields = r"\s*,\s*".join([_FLOAT_RE] * n)
    if rows == cols:
        # Square matrix: GLSL allows both `matN` and `matNxN` spellings.
        prefix = rf"mat{cols}(?:x{rows})?"
    else:
        prefix = rf"mat{cols}x{rows}"
    return re.compile(rf"{prefix}\s*\(\s*({fields})\s*\)")


# Cache compiled regex by (rows, cols) — most layers reuse the same shapes.
_VEC_CACHE: dict[int, re.Pattern] = {}
_MAT_CACHE: dict[tuple[int, int], re.Pattern] = {}


def _vec(n: int) -> re.Pattern:
    if n not in _VEC_CACHE:
        _VEC_CACHE[n] = _vec_re(n)
    return _VEC_CACHE[n]


def _mat(rows: int, cols: int) -> re.Pattern:
    key = (rows, cols)
    if key not in _MAT_CACHE:
        _MAT_CACHE[key] = _mat_re(rows, cols)
    return _MAT_CACHE[key]


# Backwards-compatible aliases (used in code that hasn't been refactored).
_VEC4_RE = _vec(4)
_MAT4_RE = _mat(4, 4)

# A texOff invocation. Supports both vec2(x,y) and the bare `0` form
# used by 1x1 convolutions.
_TEXOFF_RE = re.compile(
    rf"([A-Z][A-Z0-9_]*)_texOff\s*\(\s*(?:vec2\s*\(\s*({_FLOAT_RE})\s*,\s*({_FLOAT_RE})\s*\)|0)\s*\)"
)

# Header directives.
_DIRECTIVE_RE = re.compile(r"^//!\s*(\w+)\s*(.*?)\s*$")


@dataclass
class PassWeights:
    """Raw, decoded weights for one shader pass before they're reshaped
    to PyTorch tensors. The skip-bind (if any) is encoded in the
    LayerSpec, not here — it's a structural connection, not a weight."""
    layer: LayerSpec
    bias: np.ndarray                                # (out_ch,)
    conv_w: np.ndarray                              # (out_ch, in_ch, kh, kw)
    prelu_slope: np.ndarray | None                  # (out_ch,)


def _split_passes(src: str) -> list[tuple[dict, str]]:
    """Split the .glsl into (header_dict, body) tuples, one per shader pass."""
    # Find every `//!HOOK ...` line; each marks the start of a pass.
    hook_starts = [m.start() for m in re.finditer(r"^//!HOOK\b", src, re.MULTILINE)]
    if not hook_starts:
        raise ValueError("no //!HOOK passes found")

    pass_blocks = []
    for i, start in enumerate(hook_starts):
        end = hook_starts[i + 1] if i + 1 < len(hook_starts) else len(src)
        block = src[start:end]
        header, body = _split_header_body(block)
        pass_blocks.append((header, body))
    return pass_blocks


def _split_header_body(block: str) -> tuple[dict, str]:
    """Pull out //! directives until we hit `vec4 hook()`. Capture the
    body between the matching braces."""
    header: dict = {"BIND": []}
    lines = block.splitlines(keepends=True)

    body_start = None
    for i, line in enumerate(lines):
        m = _DIRECTIVE_RE.match(line)
        if m:
            key, value = m.group(1), m.group(2)
            if key == "BIND":
                header["BIND"].append(value.strip())
            else:
                header[key] = value.strip()
            continue
        if "vec4 hook" in line:
            body_start = i
            break
    if body_start is None:
        raise ValueError(f"no `vec4 hook()` in pass:\n{block[:200]}...")

    # Body is from { to matching }.
    body_text = "".join(lines[body_start:])
    open_brace = body_text.index("{")
    depth = 0
    end = None
    for j, ch in enumerate(body_text[open_brace:], start=open_brace):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = j
                break
    if end is None:
        raise ValueError("unterminated hook() body")
    body = body_text[open_brace + 1 : end]
    return header, body


def _parse_pass_body(body: str, layer: LayerSpec) -> PassWeights:
    """Decode the body of one pass into PassWeights."""
    out_n = layer.out_channels
    bias_re = _vec(out_n)
    # Square mat for multi-input conv lines: rows = out_n, cols = 4 (per bind).
    matw_re = _mat(out_n, 4)
    vecw_re = _vec(out_n)

    # ----- bias: first `vec{N} res = vec{N}(...)` initializer ------------------
    bias_match = re.search(rf"vec{out_n}\s+res\s*=\s*{bias_re.pattern}", body)
    if bias_match is None:
        raise ValueError(f"{layer.name}: no `vec{out_n} res = vec{out_n}(...)` bias line")
    bias = np.array([float(bias_match.group(i + 1)) for i in range(out_n)], dtype=np.float32)

    # ----- conv weights ---------------------------------------------------
    # Walk lines; match mat4 or vec4 followed by *some*_texOff.
    conv_w = np.zeros(
        (layer.out_channels, layer.in_channels, layer.kernel_h, layer.kernel_w),
        dtype=np.float32,
    )
    bind_offsets = _bind_channel_offsets(layer)

    center_h = layer.kernel_h // 2
    center_w = layer.kernel_w // 2

    saw_skip = False

    # Find every `res += <factor> * <bind>_texOff(...)` OR
    # `res += <bind>_texOff(...)` (skip line) OR
    # `res += <factor> * resN`  (used in x3/x4 residual passes where
    # input is pre-PReLU'd into a local `resN` variable).
    # Iterate by line so we don't accidentally cross statements.
    for raw_line in body.split(";"):
        if "+=" not in raw_line:
            continue
        # Recognize x3/x4 residual conv lines: factor `* resN` (no texOff).
        # 1×1 conv → single kernel position (0, 0).
        m_res = re.search(rf"res\s*\+=\s*(.+?)\s*\*\s*res(\d+)\s*$", raw_line.strip())
        if m_res and "_texOff" not in raw_line:
            factor_text = m_res.group(1)
            res_idx = int(m_res.group(2))
            bind_name = f"MODEL{res_idx}"
            if bind_name not in bind_offsets:
                raise ValueError(
                    f"{layer.name}: `res{res_idx}` references {bind_name} "
                    f"not in spec binds {layer.binds}"
                )
            ic_offset = bind_offsets[bind_name]
            kh = layer.kernel_h // 2
            kw = layer.kernel_w // 2
            m4 = matw_re.search(factor_text)
            if not m4:
                raise ValueError(f"{layer.name}: cannot parse conv factor: {factor_text!r}")
            vals = [float(s.strip()) for s in m4.group(1).split(",")]
            for col_in in range(4):
                for row_out in range(out_n):
                    conv_w[row_out, ic_offset + col_in, kh, kw] = vals[col_in * out_n + row_out]
            continue
        if "_texOff" not in raw_line:
            continue

        # Detect skip: `res += FOO_texOff(0)` with no preceding factor.
        # Any line that has `+=` and `_texOff` but no `vec4(` or `mat4(`
        # is an identity skip.
        if "vec4(" not in raw_line and "mat4" not in raw_line:
            tex_match = _TEXOFF_RE.search(raw_line)
            if tex_match is None:
                raise ValueError(f"{layer.name}: skip line did not parse: {raw_line.strip()!r}")
            bind_name = tex_match.group(1)
            if layer.has_skip_from is None:
                raise ValueError(
                    f"{layer.name}: unexpected skip from {bind_name}; spec says no skip"
                )
            if bind_name != layer.has_skip_from:
                raise ValueError(
                    f"{layer.name}: skip is from {bind_name} but spec expects {layer.has_skip_from}"
                )
            saw_skip = True
            continue

        tex_match = _TEXOFF_RE.search(raw_line)
        if tex_match is None:
            continue
        bind_name = tex_match.group(1)
        if tex_match.group(2) is None:
            # texOff(0) — 1x1 conv kernel center
            x_off = 0.0
            y_off = 0.0
        else:
            x_off = float(tex_match.group(2))
            y_off = float(tex_match.group(3))

        kw = int(x_off) + center_w
        kh = int(y_off) + center_h
        if not (0 <= kw < layer.kernel_w and 0 <= kh < layer.kernel_h):
            raise ValueError(
                f"{layer.name}: kernel offset ({x_off},{y_off}) out of range for "
                f"{layer.kernel_h}x{layer.kernel_w} kernel"
            )

        if bind_name not in bind_offsets:
            raise ValueError(
                f"{layer.name}: texOff references bind {bind_name} not in spec binds {layer.binds}"
            )
        ic_offset = bind_offsets[bind_name]

        # Multi-input multi-output: matNxM(...)
        m_match = matw_re.search(raw_line)
        if m_match:
            # Column-major: 4 columns (input channels) × out_n rows (outputs).
            vals = [float(s.strip()) for s in m_match.group(1).split(",")]
            assert len(vals) == 4 * out_n, (
                f"{layer.name}: mat had {len(vals)} args, expected {4*out_n}"
            )
            for col_in in range(4):
                for row_out in range(out_n):
                    conv_w[row_out, ic_offset + col_in, kh, kw] = vals[col_in * out_n + row_out]
            continue

        # Single-input multi-output: vecN(...) (only the LUMA-fed feature passes).
        v_match = vecw_re.search(raw_line)
        if v_match:
            ic_count_for_bind = _bind_channels(layer, bind_name)
            assert ic_count_for_bind == 1, (
                f"{layer.name}: vec-only line on bind {bind_name} "
                f"with {ic_count_for_bind} channels"
            )
            for row_out in range(out_n):
                conv_w[row_out, ic_offset, kh, kw] = float(v_match.group(row_out + 1))
            continue

        raise ValueError(f"{layer.name}: unparseable conv line: {raw_line.strip()!r}")

    # ----- PReLU slope ----------------------------------------------------
    prelu_slope = None
    if layer.has_prelu:
        # `res = max(res, vec{N}(0.0)) + vec{N}(s0,...) * min(res, vec{N}(0.0))`
        prelu_match = re.search(
            rf"res\s*=\s*max\s*\(\s*res\s*,\s*vec{out_n}\s*\([^)]*\)\s*\)\s*\+\s*"
            rf"{_vec(out_n).pattern}\s*\*\s*min\s*\(\s*res\s*,\s*vec{out_n}\s*\([^)]*\)\s*\)",
            body,
        )
        if prelu_match is None:
            raise ValueError(f"{layer.name}: has_prelu=True but no PReLU pattern found")
        prelu_slope = np.array(
            [float(prelu_match.group(i + 1)) for i in range(out_n)], dtype=np.float32
        )

    if layer.has_skip_from is not None and not saw_skip:
        raise ValueError(
            f"{layer.name}: spec says skip from {layer.has_skip_from}, "
            f"but no `res += {layer.has_skip_from}_texOff(0)` line found"
        )

    return PassWeights(
        layer=layer,
        bias=bias,
        conv_w=conv_w,
        prelu_slope=prelu_slope,
    )


def _bind_channel_offsets(layer: LayerSpec) -> dict[str, int]:
    """Map each non-skip bind to its starting channel offset in the
    concatenated input ordering of the conv. The skip-bind (if any)
    is not part of the conv input — it's added pre-activation as an
    identity residual — so we exclude it from the offsets table.
    LUMA contributes 1 channel; every other bind contributes 4."""
    offsets: dict[str, int] = {}
    cur = 0
    for bind in layer.binds:
        if bind == layer.has_skip_from:
            continue
        offsets[bind] = cur
        cur += _bind_channels(layer, bind)
    return offsets


def _bind_channels(layer: LayerSpec, bind: str) -> int:
    return 1 if bind == "LUMA" else 4


def _extract_residual_input_slopes(body: str, branches: int) -> np.ndarray:
    """For x3/x4 residual passes, the body has 4 vec4 PReLUs at the
    top applied to res1..res4 (the MODEL inputs). The slopes are
    shared across all 4 residual branches, so extract just the
    first occurrence's slopes and concat them into one (4*branches,)
    array. Order matches the MODEL_concat ordering used downstream
    (MODEL1 first, then MODEL2, ...)."""
    slopes: list[np.ndarray] = []
    for i in range(1, branches + 1):
        m = re.search(
            rf"res{i}\s*=\s*max\s*\(\s*res{i}\s*,\s*vec4\s*\([^)]*\)\s*\)\s*\+\s*"
            rf"{_vec(4).pattern}\s*\*\s*min\s*\(\s*res{i}\s*,\s*vec4\s*\([^)]*\)\s*\)",
            body,
        )
        if m is None:
            raise ValueError(
                f"x3/x4 residual: could not find input PReLU for res{i}"
            )
        slopes.append(np.array([float(m.group(j + 1)) for j in range(4)], dtype=np.float32))
    return np.concatenate(slopes, axis=0)


def parse_variant(variant: VariantSpec, glsl_path: Path) -> "OrderedDict[str, PassWeights]":
    """Top-level entry point.  Reads the .glsl and produces an
    ordered mapping of layer.name -> PassWeights."""
    src = glsl_path.read_text()

    pass_blocks = _split_passes(src)

    # Match parsed passes by //!DESC to LayerSpec.  The aggregation pass
    # is skipped (no weights).
    layers_by_desc: dict[str, LayerSpec] = {ly.desc: ly for ly in variant.layers}

    out: OrderedDict[str, PassWeights] = OrderedDict()
    seen_descs: list[str] = []
    # Side-channel: capture the shared residual input-PReLU slopes
    # (x3/x4 only) the first time we see them.
    extras: dict[str, np.ndarray] = {}
    branches = sum(1 for ly in variant.layers if ly.name.startswith("feature"))
    for header, body in pass_blocks:
        desc = header.get("DESC", "")
        seen_descs.append(desc)
        if desc == "aggregation":
            continue
        if desc not in layers_by_desc:
            raise ValueError(
                f"shader pass with DESC={desc!r} has no LayerSpec; spec descs: "
                f"{sorted(layers_by_desc)}"
            )
        layer = layers_by_desc[desc]
        if layer.name in out:
            raise ValueError(f"duplicate pass for layer {layer.name}")

        # Sanity: //!BIND order must match the spec's binds.
        if tuple(header["BIND"]) != layer.binds:
            raise ValueError(
                f"{layer.name}: //!BIND order is {header['BIND']} but spec says {layer.binds}"
            )

        # x3/x4 only: extract the shared residual input-PReLU slopes the
        # first time we hit a residual pass.
        if (
            getattr(variant, "has_residual_input_prelu", False)
            and layer.name == "residual_1"
            and "residual_input_prelu.prelu_slope" not in extras
        ):
            extras["residual_input_prelu.prelu_slope"] = (
                _extract_residual_input_slopes(body, branches)
            )

        pw = _parse_pass_body(body, layer)

        # Element-count audit.
        n_actual = pw.bias.size + pw.conv_w.size + (
            pw.prelu_slope.size if pw.prelu_slope is not None else 0
        )
        n_expected = expected_weight_count(layer)
        if n_actual != n_expected:
            raise ValueError(
                f"{layer.name}: extracted {n_actual} weights, spec expected {n_expected}"
            )

        out[layer.name] = pw

    # Verify every spec layer was covered.
    missing = [ly.name for ly in variant.layers if ly.name not in out]
    if missing:
        raise ValueError(f"layers in spec but not in shader: {missing}")

    # Stash extras (e.g. shared residual input-PReLU) on the
    # OrderedDict so to_npz can write them at the same level as
    # layer weights.
    out._extras = extras  # type: ignore[attr-defined]
    return out


def to_npz(weights: "OrderedDict[str, PassWeights]", out_path: Path) -> None:
    """Persist extracted weights to a .npz file.  Keys are
    "{layer}.{kind}" where kind ∈ {bias, conv_w, prelu_slope, skip_idx}."""
    arrays: dict[str, np.ndarray] = {}
    for name, pw in weights.items():
        arrays[f"{name}.bias"] = pw.bias
        arrays[f"{name}.conv_w"] = pw.conv_w
        if pw.prelu_slope is not None:
            arrays[f"{name}.prelu_slope"] = pw.prelu_slope
    # Extras (e.g. residual input-PReLU shared across branches in x3/x4).
    extras = getattr(weights, "_extras", {})
    for k, v in extras.items():
        arrays[k] = v
    np.savez(out_path, **arrays)
