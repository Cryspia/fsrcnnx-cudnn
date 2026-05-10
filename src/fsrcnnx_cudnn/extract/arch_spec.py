"""Architecture metadata for each FSRCNNX shader variant.

Decoded by hand from `shaders/FSRCNNX_x2_8-0-4-1.glsl` (igv 2017–2021,
LGPL-3.0). Each LayerSpec records the topology of one shader pass —
inputs, output, kernel, and where the weights live in source-line
order. The extractor walks the .glsl per LayerSpec and turns the
inline GLSL constants into PyTorch-shaped tensors.

GLSL-to-PyTorch conventions to keep in mind:

  * `vec2(x, y)` in `LUMA_texOff` is (column-offset, row-offset).
    GLSL outer/inner loop is column-major (outer = x = column,
    inner = y = row).

  * `vec4 res = vec4(b0, b1, b2, b3)` is the bias for 4 output
    channels — there is always exactly one such initializer per pass.

  * For one-input-channel passes (feature map 1/2):
        res += vec4(w0, w1, w2, w3) * float(LUMA_texOff(...))
    `vec4(w0, w1, w2, w3)` is a column of 4 weights, one per output
    channel, for that kernel position.

  * For multi-input-channel passes (mapping/residual/sub-pixel):
        res += mat4(...) * IN_texOff(...)
    GLSL `mat4` is column-major: `mat4(c0r0, c0r1, c0r2, c0r3,
    c1r0, ..., c3r3)`. Column j is the contribution of input
    channel j to all four output channels:
        weight[out_ch=i, in_ch=j, kh, kw] = mat4_args[j*4 + i]

  * PReLU activation:
        res = max(res, 0) + slope * min(res, 0)
    `slope` is `vec4(s0, s1, s2, s3)` — per-output-channel slope.
    All conv passes EXCEPT `sub_pixel_conv` end with a PReLU.

  * Sub-band residual passes have an additive skip from the matching
    feature map (`res += FEATURE{1,2}_texOff(0)`). This is a +1 bias
    on those input channels at the kernel center; equivalently, an
    extra concatenated identity input. We model the skip explicitly
    in the PyTorch module, NOT as part of the conv weights.

  * The aggregation pass is a depth-to-space pixel-shuffle with
    SHADER ORDERING: `channel = sub_x * 2 + sub_y`, where
    sub_x ∈ {0,1} (column within 2×2 block) and sub_y ∈ {0,1} (row).
    PyTorch's nn.PixelShuffle uses `channel = sub_y * r + sub_x`
    (row-major). We swap channels [1] and [2] when emitting the
    final layer so PyTorch PixelShuffle produces shader-equivalent
    output.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LayerSpec:
    name: str
    desc: str               # matches the //!DESC line in the shader
    save_target: str        # the //!SAVE name (or 'OUTPUT' for aggregation)
    binds: tuple[str, ...]  # //!BIND inputs in order (each is 4 channels except LUMA which is 1)
    in_channels: int        # total summed input channels
    out_channels: int       # always 4 for FSRCNNX (//!COMPONENTS 4) except final
    kernel_h: int
    kernel_w: int
    has_prelu: bool
    has_skip_from: str | None = None  # source-bind name added at kernel center, before activation


@dataclass(frozen=True)
class VariantSpec:
    name: str
    glsl_path: str          # relative to repo root
    sha256: str
    layers: tuple[LayerSpec, ...]
    pixel_shuffle_order: str = "shader_xy"  # see arch_spec docstring
    # `//!WHEN OUTPUT/LUMA > when_threshold` — what the upstream
    # shader uses to gate itself. x2_8 = 1.3, x2_16 = 1.4,
    # x3_16 = 2.3, x4_16 = 3.3.
    when_threshold: float = 1.3
    # SR scale factor (output dims = scale × input). 2/3/4.
    scale: int = 2
    # x3/x4 residuals apply a per-channel PReLU to MODEL_concat
    # BEFORE the residual conv (with slopes shared across all 4
    # residual branches). x2 has no such input PReLU. We extract
    # the 16 shared slopes once from residual_1's body.
    has_residual_input_prelu: bool = False


# ---------------------------------------------------------------------------
# FSRCNNX_x2_8-0-4-1: 1080p-friendly 8-mapping-layer variant.
# 14 conv passes total + 1 aggregation pass.
# ---------------------------------------------------------------------------
LAYERS_8_0_4_1: tuple[LayerSpec, ...] = (
    # --- feature extraction (LUMA -> 4ch x 2 branches, LINEAR — no activation) ---
    # FSRCNNX puts the first PReLU on the output of mapping_1, not on
    # the feature passes themselves. So the feature layers are purely
    # affine (conv + bias).
    LayerSpec("feature1", "feature map 1", "FEATURE1",
              binds=("LUMA",), in_channels=1, out_channels=4,
              kernel_h=5, kernel_w=5, has_prelu=False),
    LayerSpec("feature2", "feature map 2", "FEATURE2",
              binds=("LUMA",), in_channels=1, out_channels=4,
              kernel_h=5, kernel_w=5, has_prelu=False),

    # --- 4 mapping pairs, each pair: (in1+in2 = 8ch) -> 4ch each pass ---
    # mapping 1: FEATURE{1,2} -> MODEL2{1,2}
    LayerSpec("mapping_1_1", "mapping 1_1", "MODEL21",
              binds=("FEATURE1", "FEATURE2"), in_channels=8, out_channels=4,
              kernel_h=3, kernel_w=3, has_prelu=True),
    LayerSpec("mapping_1_2", "mapping 1_2", "MODEL22",
              binds=("FEATURE1", "FEATURE2"), in_channels=8, out_channels=4,
              kernel_h=3, kernel_w=3, has_prelu=True),

    # mapping 2: MODEL2{1,2} -> MODEL{1,2}
    LayerSpec("mapping_2_1", "mapping 2_1", "MODEL1",
              binds=("MODEL21", "MODEL22"), in_channels=8, out_channels=4,
              kernel_h=3, kernel_w=3, has_prelu=True),
    LayerSpec("mapping_2_2", "mapping 2_2", "MODEL2",
              binds=("MODEL21", "MODEL22"), in_channels=8, out_channels=4,
              kernel_h=3, kernel_w=3, has_prelu=True),

    # mapping 3: MODEL{1,2} -> MODEL2{1,2} (overwrites earlier MODEL21/22)
    LayerSpec("mapping_3_1", "mapping 3_1", "MODEL21",
              binds=("MODEL1", "MODEL2"), in_channels=8, out_channels=4,
              kernel_h=3, kernel_w=3, has_prelu=True),
    LayerSpec("mapping_3_2", "mapping 3_2", "MODEL22",
              binds=("MODEL1", "MODEL2"), in_channels=8, out_channels=4,
              kernel_h=3, kernel_w=3, has_prelu=True),

    # mapping 4: MODEL2{1,2} -> MODEL{1,2}
    LayerSpec("mapping_4_1", "mapping 4_1", "MODEL1",
              binds=("MODEL21", "MODEL22"), in_channels=8, out_channels=4,
              kernel_h=3, kernel_w=3, has_prelu=True),
    LayerSpec("mapping_4_2", "mapping 4_2", "MODEL2",
              binds=("MODEL21", "MODEL22"), in_channels=8, out_channels=4,
              kernel_h=3, kernel_w=3, has_prelu=True),

    # --- sub-band residuals: 1x1 conv from MODEL{1,2} + identity skip from FEATURE{1,2} ---
    # `binds` includes the skip source (mirrors //!BIND in the .glsl);
    # `has_skip_from` marks which one is identity-only (no learned weights),
    # and `in_channels` counts only the conv inputs.
    LayerSpec("residual_1", "sub-band residuals 1", "RES1",
              binds=("MODEL1", "MODEL2", "FEATURE1"), in_channels=8, out_channels=4,
              kernel_h=1, kernel_w=1, has_prelu=True, has_skip_from="FEATURE1"),
    LayerSpec("residual_2", "sub-band residuals 2", "RES2",
              binds=("MODEL1", "MODEL2", "FEATURE2"), in_channels=8, out_channels=4,
              kernel_h=1, kernel_w=1, has_prelu=True, has_skip_from="FEATURE2"),

    # --- sub-pixel conv: 3x3 from RES{1,2} -> 4ch (no activation) ---
    # Named with _1 suffix for consistency with x3 / x4 variants which
    # have multiple sub-pixel convs. x2 always has exactly one.
    LayerSpec("sub_pixel_conv_1", "sub-pixel convolution 1", "SUBCONV1",
              binds=("RES1", "RES2"), in_channels=8, out_channels=4,
              kernel_h=3, kernel_w=3, has_prelu=False),

    # The aggregation pass is a depth-to-space, no learned weights.
)

VARIANT_8_0_4_1 = VariantSpec(
    name="FSRCNNX_x2_8-0-4-1",
    glsl_path="shaders/FSRCNNX_x2_8-0-4-1.glsl",
    sha256="e800dbc5c1c95185cc82216c597724533ff5f2880179f256eef600f03e8dc2ae",
    layers=LAYERS_8_0_4_1,
)


def expected_weight_count(layer: LayerSpec) -> int:
    """Number of float values the extractor expects to find in the .glsl
    for one pass: bias + (out * in * kh * kw) conv weights + (prelu slope * out)."""
    n = layer.out_channels                                # bias
    n += layer.out_channels * layer.in_channels * layer.kernel_h * layer.kernel_w
    if layer.has_prelu:
        n += layer.out_channels                           # PReLU slope
    return n


# ---------------------------------------------------------------------------
# FSRCNNX_x2_16-0-4-1: same topology as 8-0-4-1 but doubled in width.
# 4 feature branches × 4 mapping outputs × 4 stages = 16 mapping passes.
# 25 conv passes total + 1 aggregation pass.
# ---------------------------------------------------------------------------
def _build_layers_n_branch(branches: int, scale: int = 2) -> tuple[LayerSpec, ...]:
    """Generate the LayerSpec table for a D = (4 * branches) variant.

    The 4-stage feature/mapping/residual pattern is identical between
    all variants — only the branch count and the sub_pixel topology
    change. `scale ∈ {2, 3, 4}` selects the SR factor.
    """
    _scale_arg = scale  # closure-friendly alias used below
    layers: list[LayerSpec] = []

    # Feature extraction (LUMA → 4ch per branch, linear).
    for b in range(1, branches + 1):
        layers.append(
            LayerSpec(
                f"feature{b}", f"feature map {b}", f"FEATURE{b}",
                binds=("LUMA",), in_channels=1, out_channels=4,
                kernel_h=5, kernel_w=5, has_prelu=False,
            )
        )

    in_ch = 4 * branches  # all mapping passes take the concat of `branches` feature/model maps

    # Stage 1: FEATURE{1..N} → MODEL2{1..N}
    feature_binds = tuple(f"FEATURE{i}" for i in range(1, branches + 1))
    for b in range(1, branches + 1):
        layers.append(LayerSpec(
            f"mapping_1_{b}", f"mapping 1_{b}", f"MODEL2{b}",
            binds=feature_binds, in_channels=in_ch, out_channels=4,
            kernel_h=3, kernel_w=3, has_prelu=True,
        ))

    # Stage 2: MODEL2{1..N} → MODEL{1..N}
    model2_binds = tuple(f"MODEL2{i}" for i in range(1, branches + 1))
    for b in range(1, branches + 1):
        layers.append(LayerSpec(
            f"mapping_2_{b}", f"mapping 2_{b}", f"MODEL{b}",
            binds=model2_binds, in_channels=in_ch, out_channels=4,
            kernel_h=3, kernel_w=3, has_prelu=True,
        ))

    # Stage 3: MODEL{1..N} → MODEL2{1..N}
    model_binds = tuple(f"MODEL{i}" for i in range(1, branches + 1))
    for b in range(1, branches + 1):
        layers.append(LayerSpec(
            f"mapping_3_{b}", f"mapping 3_{b}", f"MODEL2{b}",
            binds=model_binds, in_channels=in_ch, out_channels=4,
            kernel_h=3, kernel_w=3, has_prelu=True,
        ))

    # Stage 4: MODEL2{1..N} → MODEL{1..N}.
    # Architectural quirk: x2 has PReLU on stage-4 mappings; x3/x4
    # omit it (the activation lives only on the residual that
    # follows). Detected directly from upstream shader source.
    stage4_has_prelu = (_scale_arg == 2)
    for b in range(1, branches + 1):
        layers.append(LayerSpec(
            f"mapping_4_{b}", f"mapping 4_{b}", f"MODEL{b}",
            binds=model2_binds, in_channels=in_ch, out_channels=4,
            kernel_h=3, kernel_w=3, has_prelu=stage4_has_prelu,
        ))

    # Residuals: 1×1 from MODEL{1..N} + identity skip from FEATURE{i}
    for b in range(1, branches + 1):
        layers.append(LayerSpec(
            f"residual_{b}", f"sub-band residuals {b}", f"RES{b}",
            binds=model_binds + (f"FEATURE{b}",),
            in_channels=in_ch, out_channels=4,
            kernel_h=1, kernel_w=1, has_prelu=True,
            has_skip_from=f"FEATURE{b}",
        ))

    # Sub-pixel convs: scale=2 → 1 conv with 4 outputs;
    #                   scale=3 → 3 convs with 3 outputs each;
    #                   scale=4 → 4 convs with 4 outputs each.
    # Total channels produced by all sub_pixel convs = scale².
    res_binds = tuple(f"RES{i}" for i in range(1, branches + 1))
    if _scale_arg == 2:
        layers.append(LayerSpec(
            "sub_pixel_conv_1", "sub-pixel convolution 1", "SUBCONV1",
            binds=res_binds, in_channels=in_ch, out_channels=4,
            kernel_h=3, kernel_w=3, has_prelu=False,
        ))
    else:
        sp_components = 3 if _scale_arg == 3 else 4
        for i in range(1, _scale_arg + 1):
            layers.append(LayerSpec(
                f"sub_pixel_conv_{i}",
                f"sub-pixel convolution {i}",
                f"SUBCONV{i}",
                binds=res_binds, in_channels=in_ch, out_channels=sp_components,
                kernel_h=3, kernel_w=3, has_prelu=False,
            ))
    return tuple(layers)


# Sanity: re-derive the 8-layer table and assert it matches the
# hand-written one. Belt-and-braces — if this assert ever fires, it
# means the generator and the literal table have drifted apart, and
# the bug is almost certainly in the generator.
_GENERATED_8_0_4_1 = _build_layers_n_branch(2)
assert _GENERATED_8_0_4_1 == LAYERS_8_0_4_1, (
    "_build_layers_n_branch(2) drifted from the hand-written 8-0-4-1 table"
)


VARIANT_16_0_4_1 = VariantSpec(
    name="FSRCNNX_x2_16-0-4-1",
    glsl_path="shaders/FSRCNNX_x2_16-0-4-1.glsl",
    # igv's official 1.1 release (newer than awused/dotfiles mirror).
    sha256="d5a24a271e5d9a3f7f7a053b150c460a44c25b3cf7f770857d57cc3a2e1c9965",
    layers=_build_layers_n_branch(4, scale=2),
    when_threshold=1.4,
    scale=2,
)


VARIANT_x3_16_0_4_1 = VariantSpec(
    name="FSRCNNX_x3_16-0-4-1",
    glsl_path="shaders/FSRCNNX_x3_16-0-4-1.glsl",
    sha256="ec9d8ce68882154a391c7c60f248e8b7ff5ab69df1c82ed39bf62c39f075a443",
    layers=_build_layers_n_branch(4, scale=3),
    when_threshold=2.3,
    scale=3,
    has_residual_input_prelu=True,
)

VARIANT_x4_16_0_4_1 = VariantSpec(
    name="FSRCNNX_x4_16-0-4-1",
    glsl_path="shaders/FSRCNNX_x4_16-0-4-1.glsl",
    sha256="e4625da715ed683c041cde033ba9e5925b41a417f05c8e4f5f3d9583ebdd1afb",
    layers=_build_layers_n_branch(4, scale=4),
    when_threshold=3.3,
    scale=4,
    has_residual_input_prelu=True,
)


VARIANTS: dict[str, VariantSpec] = {
    VARIANT_8_0_4_1.name: VARIANT_8_0_4_1,
    VARIANT_16_0_4_1.name: VARIANT_16_0_4_1,
    VARIANT_x3_16_0_4_1.name: VARIANT_x3_16_0_4_1,
    VARIANT_x4_16_0_4_1.name: VARIANT_x4_16_0_4_1,
}


def variant_branches(variant: VariantSpec) -> int:
    """Infer branch count from the spec — the number of `feature*`
    layers. 8-0-4-1 has 2, 16-0-4-1 has 4."""
    return sum(1 for ly in variant.layers if ly.name.startswith("feature"))
