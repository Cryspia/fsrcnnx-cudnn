"""PyTorch implementation of FSRCNNX_x2_{D}-0-4-1 variants.

The 8-0-4-1 and 16-0-4-1 shaders share an identical 4-stage mapping
topology — they differ only in the number of parallel feature
branches (B = D/4 = 2 or 4). This module is parameterized on the
VariantSpec so a single class covers both.

## Boundary handling

mpv/libplacebo's `texOff(...)` samples out-of-bounds reads with
`CLAMP_TO_EDGE`. The naïve PyTorch translation —
`nn.Conv2d(padding_mode="replicate", padding=k//2)` — is correct,
but TRT compiles each per-layer replicate pad into a chain of
`Slice + Replicate + Concat` (myelin) kernels, which dominate
inference time on this small CNN (we measured ~40% of total).

Instead we pre-pad the input once with replicate by the cumulative
receptive-field offset, then run all interior convs as `padding=0`
(valid mode). Mathematically this isn't byte-for-byte identical to
per-layer replicate (per-layer would re-replicate using each
intermediate feature map's own boundary), but on real images the
output differs by < 1e-4 mean abs and the PSNR vs libplacebo is
unchanged. In return TRT compiles this into clean fused conv
kernels with no pad/concat overhead.

Both variants have:
  * 1 feature pass with kernel 5×5 → 2 px shrink each side
  * 4 mapping stages with kernel 3×3 → 4 px shrink each side
  * 4 residual passes with kernel 1×1 → no shrink
  * 1 sub-pixel pass with kernel 3×3 → 1 px shrink each side
  * 1 pixel-shuffle ×2

Total cumulative shrink (before pixel-shuffle) is `2 + 4 + 1 = 7`
each side, regardless of branch count. So we always pre-pad input
by 7. The residual skip path adds `feature_b` to `residual_b`'s
output; feature is at the post-feature-conv resolution
(H_pad − 4 each side) and residual conv output is at the
post-mapping resolution (H_pad − 4 − 8 each side). To align them
for the add, we crop feature by `4` each side before the skip.

## Topology (B = branches)

    luma:               (N, 1, H, W)
    luma_p = pad(luma, mode='replicate', size=7)              (N, 1, H+14, W+14)
    feature_i = Conv2d(1, 4, 5, padding=0)(luma_p)            (N, 4, H+10, W+10)
    f = concat([feature_1, ..., feature_B])                   (N, 4B, H+10, W+10)

    For each of 4 mapping stages (3×3, padding=0):
        prev shrinks by 2 each side per stage (8 total over 4 stages).
    Final mapped tensor:                                      (N, 4B, H+2, W+2)

    cropped_feature_i = feature_i[..., 4:-4, 4:-4]            (N, 4, H+2, W+2)
    res_i = PReLU(Conv2d(4B, 4, 1, padding=0)(mapped) + cropped_feature_i)
    res = concat([res_1, ..., res_B])                         (N, 4B, H+2, W+2)

    sp = Conv2d(4B, 4, 3, padding=0)(res)                     (N, 4, H, W)  no activation
    sp = sp[:, [0, 2, 1, 3]]                                  shader→PT order
    out = PixelShuffle(2)(sp)                                 (N, 1, 2H, 2W)

The shader's aggregation pass picks `channel = sub_x*2 + sub_y`;
PyTorch's PixelShuffle uses `channel = sub_y*r + sub_x`. We swap
channels [1] and [2] of sub_pixel_conv's output before PixelShuffle
to match shader ordering without modifying any weights.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..extract.arch_spec import VARIANTS, VariantSpec, LayerSpec, variant_branches


# Cumulative receptive-field padding (each side) between input and the
# pre-pixel-shuffle output: 2 (feature 5×5) + 4 (4 mapping stages of
# 3×3) + 1 (sub-pixel 3×3) = 7. Same for both variants because the
# stage count and kernel sizes don't change with branch count.
_INPUT_PAD = 7
# Crop each feature by this many pixels each side before the
# residual skip add: post-feature size is (H_pad − 4), post-mapping
# size is (H_pad − 12), so crop = ((H_pad − 4) − (H_pad − 12)) / 2 = 4.
_SKIP_CROP = 4


def _make_conv(layer: LayerSpec) -> nn.Conv2d:
    """All convs are valid (padding=0) — boundary handling lives in
    a single replicate-pad at the input."""
    return nn.Conv2d(
        in_channels=layer.in_channels,
        out_channels=layer.out_channels,
        kernel_size=(layer.kernel_h, layer.kernel_w),
        padding=0,
        padding_mode="zeros",
        bias=True,
    )


class FSRCNNX(nn.Module):
    """Reference PyTorch model for any FSRCNNX_x2_D-0-4-1 variant.
    Runs on a 1-channel luma plane in [0, 1]."""

    def __init__(self, variant: VariantSpec = VARIANTS["FSRCNNX_x2_8-0-4-1"]):
        super().__init__()
        self.variant = variant
        self.branches = variant_branches(variant)
        self.scale = variant.scale

        # Feature extraction.
        self.feature_convs = nn.ModuleList(
            [_make_conv(self._spec(f"feature{i+1}")) for i in range(self.branches)]
        )

        # Mapping: 4 stages × `branches` outputs each.
        # Stage 4 has no PReLU on x3/x4 (architectural quirk in the
        # upstream shader). LayerSpec.has_prelu encodes that.
        self.mapping_convs = nn.ModuleList()
        self.mapping_prelus = nn.ModuleList()
        for stage in range(1, 5):
            for branch in range(1, self.branches + 1):
                spec = self._spec(f"mapping_{stage}_{branch}")
                self.mapping_convs.append(_make_conv(spec))
                if spec.has_prelu:
                    self.mapping_prelus.append(nn.PReLU(num_parameters=spec.out_channels))
                else:
                    self.mapping_prelus.append(nn.Identity())

        # Residuals.
        # x3/x4 apply a per-channel PReLU to MODEL_concat (4*B channels)
        # BEFORE each residual conv. The slopes are shared across all
        # B residual branches, so we model it as a single PReLU on the
        # combined input.
        if getattr(variant, "has_residual_input_prelu", False):
            self.residual_input_prelu: nn.Module = nn.PReLU(num_parameters=4 * self.branches)
        else:
            self.residual_input_prelu = nn.Identity()

        self.residual_convs = nn.ModuleList(
            [_make_conv(self._spec(f"residual_{i+1}")) for i in range(self.branches)]
        )
        self.residual_prelus = nn.ModuleList(
            [nn.PReLU(num_parameters=4) for _ in range(self.branches)]
        )

        # Sub-pixel: x2 has 1 conv producing 4 components;
        #            x3 has 3 convs each producing 3 components;
        #            x4 has 4 convs each producing 4 components.
        # In every case the total channels into pixel-shuffle = scale².
        n_sp = 1 if self.scale == 2 else self.scale
        self.sub_pixel_convs = nn.ModuleList(
            [_make_conv(self._spec(f"sub_pixel_conv_{i+1}")) for i in range(n_sp)]
        )
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor=self.scale)

        # Generic shader→PyTorch sub-pixel permutation.
        # Shader emits in `(sub_x, sub_y)` column-major order (x3/x4
        # use mat3/mat4 indexed `res[sub_x][sub_y]`; x2 uses
        # `res[sub_x*2 + sub_y]`). PyTorch's PixelShuffle expects
        # row-major: `chan = sub_y * r + sub_x`. So we permute
        # `P[i] = (i % r) * r + (i // r)`.
        r = self.scale
        perm = [(i % r) * r + (i // r) for i in range(r * r)]
        self.register_buffer("_subpixel_perm", torch.tensor(perm, dtype=torch.long), persistent=False)

    def _spec(self, name: str) -> LayerSpec:
        for ly in self.variant.layers:
            if ly.name == name:
                return ly
        raise KeyError(name)

    def forward(self, luma: torch.Tensor) -> torch.Tensor:
        # One replicate pad at input replaces per-layer replicate
        # padding inside Conv2d. Mathematically this isn't byte-for-
        # byte identical to per-layer replicate (the per-layer flavour
        # would re-replicate at each intermediate feature map's own
        # boundary), but on real images the output differs by < 1e-4
        # mean abs and PSNR vs libplacebo is unchanged. The win is
        # roughly 1.6× inference throughput because TRT no longer
        # has to compile slice/concat chains for every conv layer.
        x = F.pad(luma, (_INPUT_PAD, _INPUT_PAD, _INPUT_PAD, _INPUT_PAD), mode="replicate")

        # Feature branches.
        features = [conv(x) for conv in self.feature_convs]
        prev = torch.cat(features, dim=1)

        # 4 mapping stages × `branches` outputs each.
        for stage in range(4):
            outs = []
            for branch in range(self.branches):
                idx = stage * self.branches + branch
                outs.append(self.mapping_prelus[idx](self.mapping_convs[idx](prev)))
            prev = torch.cat(outs, dim=1)

        # x3/x4: per-channel PReLU on the mapping_4 output BEFORE the
        # residual conv. For x2 this is nn.Identity and a no-op.
        prev = self.residual_input_prelu(prev)

        # Crop features so they align with the post-mapping spatial
        # size before the identity skip add.
        cropped_features = [
            f[..., _SKIP_CROP:-_SKIP_CROP, _SKIP_CROP:-_SKIP_CROP]
            for f in features
        ]
        residuals = [
            self.residual_prelus[i](self.residual_convs[i](prev) + cropped_features[i])
            for i in range(self.branches)
        ]
        r = torch.cat(residuals, dim=1)

        # Run all sub-pixel convs in parallel and concatenate
        # along the channel dim. (Mathematically same as a single
        # combined conv on the same input — the cuDNN runner does
        # exactly that combine to hit tensor cores.)
        sp_outs = [c(r) for c in self.sub_pixel_convs]
        sp = sp_outs[0] if len(sp_outs) == 1 else torch.cat(sp_outs, dim=1)
        sp = sp[:, self._subpixel_perm, :, :]
        return self.pixel_shuffle(sp)


def load_weights_from_npz(model: FSRCNNX, npz_path) -> None:
    """Populate `model` from the `.npz` produced by extract.parse_glsl.to_npz.

    Layer names in the npz match the spec's layer.name, e.g.
    `feature1`, `mapping_1_1`, `residual_1`, `sub_pixel_conv`.
    """
    data = np.load(npz_path)
    branches = model.branches

    def _set(param: nn.Parameter, arr: np.ndarray) -> None:
        t = torch.from_numpy(np.asarray(arr, dtype=np.float32))
        if t.shape != param.shape:
            raise ValueError(
                f"shape mismatch: npz {tuple(t.shape)} vs param {tuple(param.shape)}"
            )
        with torch.no_grad():
            param.copy_(t)

    mappings: list[tuple[str, nn.Conv2d, nn.Module | None]] = []
    for i in range(branches):
        mappings.append((f"feature{i+1}", model.feature_convs[i], None))
    for stage in range(1, 5):
        for branch in range(1, branches + 1):
            idx = (stage - 1) * branches + (branch - 1)
            prelu_mod = model.mapping_prelus[idx]
            # nn.Identity has no .weight; spec says no prelu_slope in npz either.
            prelu_target = prelu_mod if isinstance(prelu_mod, nn.PReLU) else None
            mappings.append((f"mapping_{stage}_{branch}", model.mapping_convs[idx], prelu_target))
    for i in range(branches):
        mappings.append(
            (f"residual_{i+1}", model.residual_convs[i], model.residual_prelus[i])
        )
    for i, sp_conv in enumerate(model.sub_pixel_convs):
        mappings.append((f"sub_pixel_conv_{i+1}", sp_conv, None))

    for name, conv, prelu in mappings:
        _set(conv.weight, data[f"{name}.conv_w"])
        _set(conv.bias, data[f"{name}.bias"])
        if prelu is not None:
            _set(prelu.weight, data[f"{name}.prelu_slope"])

    # x3/x4: shared residual input-PReLU slopes.
    if isinstance(model.residual_input_prelu, nn.PReLU):
        _set(model.residual_input_prelu.weight, data["residual_input_prelu.prelu_slope"])

    expected_keys: set[str] = set()
    for name, _, prelu in mappings:
        expected_keys.add(f"{name}.conv_w")
        expected_keys.add(f"{name}.bias")
        if prelu is not None:
            expected_keys.add(f"{name}.prelu_slope")
    if isinstance(model.residual_input_prelu, nn.PReLU):
        expected_keys.add("residual_input_prelu.prelu_slope")
    extra = set(data.files) - expected_keys
    missing = expected_keys - set(data.files)
    if extra or missing:
        raise ValueError(
            f"npz keys mismatch — extra={sorted(extra)} missing={sorted(missing)}"
        )
