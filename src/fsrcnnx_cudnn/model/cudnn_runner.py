"""Production runtime for FSRCNNX as a chain of cuDNN graphs.

Why cuDNN graphs and not TRT engines:
    1) On Blackwell sm_120 cuDNN's heuristic engine fuses
       Conv + Bias + per-channel-PReLU into a single tensor-core
       kernel; TRT's `IConvolutionLayer` only fuses the standard
       activations (ReLU / sigmoid / tanh / leaky_relu — NOT
       per-channel PReLU). On the test hardware the cuDNN chain
       runs the 8-layer model in 3.0 ms vs 6.4 ms for the TRT
       engine and 7.6 ms for the GLSL shader.
    2) cuDNN's heuristic picks tactics per-architecture
       automatically — there's no per-arch tactic cache to ship,
       and the same code works across Ampere / Hopper / Blackwell
       at whatever speed cuDNN finds best for that GPU.
    3) The artifact we distribute is just the .npz weights
       (a few thousand floats, version-independent). No
       per-architecture engine binary, no per-TRT-version coupling.

Architectural refactor that's required for tensor-core utilization:
    The natural "two parallel Conv 1→4 features" layout produces
    sub-aligned channel counts that fall off the tensor-core path
    (we measured 6.6 ms for one such conv vs 0.28 ms when widened
    to 1→8). So at runtime we *combine* parallel branches into a
    single fatter conv:
        feature: 1 conv 1 → 4*B          (was B convs of 1 → 4)
        mapping: 1 conv 4*B → 4*B  per stage
        residual: 1 conv 4*B → 4*B
    The combined weight matrix is just `cat(W_1, W_2, ..., W_B,
    dim=0)`; mathematically identical to the original parallel
    layout, just a graph-level rewrite.

Boundary handling:
    Same as the PyTorch reference — one `F.pad(..., mode='replicate')`
    by the cumulative receptive-field offset (7 px each side) at
    the input. All convs are valid (padding=0). The feature tensor
    is sliced (in PyTorch, between graphs) to align with the
    mapping output's spatial size before the residual skip add.

Limitations:
    - Static shape: each cuDNN graph is built for one (H, W). For
      multiple resolutions, build separate runners.
    - Fixed-shape, channels-last NHWC fp16. The vapoursynth
      adapter takes care of dtype/layout conversion at the
      boundary.
"""

from __future__ import annotations

from pathlib import Path
from threading import Lock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..extract.arch_spec import VARIANTS, VariantSpec, variant_branches


_INPUT_PAD = 7   # cumulative receptive-field offset (each side), same for all variants
_SKIP_CROP = 4   # crop applied to feature before residual skip add


def _nhwc_stride(N: int, C: int, H: int, W: int) -> list[int]:
    return [H * W * C, 1, W * C, C]


def _cl(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous(memory_format=torch.channels_last)


def _layer_index(variant: VariantSpec, name: str) -> int:
    for i, ly in enumerate(variant.layers):
        if ly.name == name:
            return i
    raise KeyError(name)


def _combine_weights(weights: list[np.ndarray], biases: list[np.ndarray]
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Concat parallel-branch weights+biases along the output-channel
    axis. weights[i] is (C_OUT_i, C_IN, kh, kw); biases[i] is (C_OUT_i,)."""
    W = np.concatenate(weights, axis=0)
    b = np.concatenate(biases, axis=0)
    return W, b


class _LazyImports:
    """Defer importing cudnn until first instantiation. Lets people
    import this module on machines without cudnn-frontend installed
    just to inspect the project."""
    _cudnn = None

    @classmethod
    def cudnn(cls):
        if cls._cudnn is None:
            import cudnn as _c
            cls._cudnn = _c
        return cls._cudnn


class FSRCNNXcuDNNRunner:
    """Runs FSRCNNX forward via 7-graph cuDNN chain (8-layer) or
    7-graph chain (16-layer — same number of graphs, just wider
    channels).

    Static shape: pass H, W of the input luma plane at construction;
    all internal graphs are built once for those dimensions.

    Output is a (1, 1, 2H, 2W) channels-last fp16 tensor. The caller
    is responsible for whatever recombination with chroma.
    """

    def __init__(self, weights_npz: Path | str, variant_name: str,
                 H: int, W: int, device: str | torch.device = "cuda"):
        self.cudnn = _LazyImports.cudnn()
        self.device = torch.device(device)
        self.variant = VARIANTS[variant_name]
        self.B = variant_branches(self.variant)
        self.CFAT = 4 * self.B
        self.scale = self.variant.scale
        self.has_residual_input_prelu = getattr(
            self.variant, "has_residual_input_prelu", False
        )
        self.H = H
        self.W = W
        self._build_weights(weights_npz)
        self._build_buffers()
        # forward() uses shared internal buffers (_buf_feat / _buf_map /
        # _buf_out etc.) — concurrent calls (vapoursynth ModifyFrame with
        # CF>1) race on these. The fused vsfunc path's surrounding krig
        # + write_plane work happens to serialize enough that the race
        # window is unobservable, but the split / wrap_cudnn path
        # invokes forward back-to-back from worker threads with nothing
        # between them and the bottom ~13% of the 4K output gets
        # corrupted on roughly every other frame. Serialize at the
        # runner level so any caller — fused, split, dispatcher prewarm
        # — sees consistent output.
        self._forward_lock = Lock()
        # Thread-safety design: cudnn.pygraph.execute writes shared
        # internal `_buf_feat / _buf_map / _buf_sp` tensors in place,
        # and concurrent ModifyFrame callers (vapoursynth CF>1) race
        # on these. We serialise three layers:
        #   1) CPU lock around the whole forward.
        #   2) Private CUDA stream that ALL forward() calls funnel
        #      through, so cuDNN graph executes + torch pixel_shuffle +
        #      clone happen on the same stream → stream-internal
        #      ordering naturally serialises shared-buffer access
        #      across callers.
        #   3) cuDNN handle bound to that private stream (via
        #      set_stream); without this, cudnn.pygraph.execute uses an
        #      internal default stream that isn't ordered against our
        #      private one, defeating layer 2 on the cuDNN side.
        # The bug this prevents: bottom ~13% of the upscaled Y output
        # gets corrupted on roughly every (CF)th frame when forward()
        # is invoked concurrently from multiple threads, because the
        # next caller's _g_sp.execute can overwrite _buf_sp on the GPU
        # while the previous caller's pixel_shuffle + clone is still
        # reading it.
        self._cudnn_handle = self.cudnn.create_handle()
        self._forward_stream = torch.cuda.Stream(device=self.device)
        self.cudnn.set_stream(
            self._cudnn_handle, self._forward_stream.cuda_stream)
        self._build_graphs()

    # ------------------------------------------------------------------
    # Weight loading + combining
    # ------------------------------------------------------------------
    def _build_weights(self, npz_path: Path | str) -> None:
        data = np.load(str(npz_path))

        # Combined feature: 1 → 4B, 5×5
        W_feat, b_feat = _combine_weights(
            [data[f"feature{i+1}.conv_w"] for i in range(self.B)],
            [data[f"feature{i+1}.bias"] for i in range(self.B)],
        )

        # 4 mapping stages, each combining B parallel convs → 4B → 4B, 3×3.
        # Stage 4 has no PReLU on x3/x4 (linear); detect via spec.
        Wm, bm, sm = [], [], []
        for stage in range(1, 5):
            W_s, b_s = _combine_weights(
                [data[f"mapping_{stage}_{i+1}.conv_w"] for i in range(self.B)],
                [data[f"mapping_{stage}_{i+1}.bias"] for i in range(self.B)],
            )
            spec = self.variant.layers[_layer_index(self.variant, f"mapping_{stage}_1")]
            if spec.has_prelu:
                s_s = np.concatenate(
                    [data[f"mapping_{stage}_{i+1}.prelu_slope"] for i in range(self.B)],
                    axis=0,
                )
            else:
                s_s = None
            Wm.append(W_s); bm.append(b_s); sm.append(s_s)

        # Combined residual: 4B → 4B, 1×1
        W_res, b_res = _combine_weights(
            [data[f"residual_{i+1}.conv_w"] for i in range(self.B)],
            [data[f"residual_{i+1}.bias"] for i in range(self.B)],
        )
        s_res = np.concatenate(
            [data[f"residual_{i+1}.prelu_slope"] for i in range(self.B)],
            axis=0,
        )
        # x3/x4: residual input PReLU (16 slopes, shared across branches).
        s_res_input = (
            data["residual_input_prelu.prelu_slope"]
            if self.has_residual_input_prelu
            else None
        )

        # Sub-pixel: combine `scale` parallel convs into one fat conv
        # 4B → scale². For x2 there's only one sub_pixel_conv with 4
        # outputs; for x3 there are 3 (each 3 outputs); x4 has 4 (each 4).
        n_sp = 1 if self.scale == 2 else self.scale
        W_sps = [data[f"sub_pixel_conv_{i+1}.conv_w"] for i in range(n_sp)]
        b_sps = [data[f"sub_pixel_conv_{i+1}.bias"] for i in range(n_sp)]
        W_sp = np.concatenate(W_sps, axis=0)
        b_sp = np.concatenate(b_sps, axis=0)
        # Shape sanity: combined output channels must equal scale².
        assert W_sp.shape[0] == self.scale ** 2, (
            f"sub_pixel combined out_ch {W_sp.shape[0]} != scale² {self.scale**2}"
        )

        # Push to GPU as channels-last fp16
        def to_gpu(arr: np.ndarray, shape_hint: tuple[int, ...] | None = None) -> torch.Tensor:
            t = torch.from_numpy(arr.astype(np.float32)).to(self.device).half()
            if shape_hint is not None:
                t = t.reshape(*shape_hint)
            return _cl(t)

        self._Wf = to_gpu(W_feat)
        self._bf = to_gpu(b_feat, (1, self.CFAT, 1, 1))
        self._Wm = [to_gpu(w) for w in Wm]
        self._bm = [to_gpu(b, (1, self.CFAT, 1, 1)) for b in bm]
        # mapping_4 has no PReLU on x3/x4. Kept None to skip.
        self._sm = [
            (to_gpu(s, (1, self.CFAT, 1, 1)) if s is not None else None)
            for s in sm
        ]
        self._Wr = to_gpu(W_res)
        self._br = to_gpu(b_res, (1, self.CFAT, 1, 1))
        self._sr = to_gpu(s_res, (1, self.CFAT, 1, 1))
        self._sr_input = (
            to_gpu(s_res_input, (1, self.CFAT, 1, 1))
            if s_res_input is not None else None
        )
        self._Ws = to_gpu(W_sp)
        # b_sp has scale² entries; reshape accordingly.
        self._bs = to_gpu(b_sp, (1, self.scale ** 2, 1, 1))

        # Generic shader→PyTorch sub-pixel permutation:
        # P[i] = (i % r) * r + (i // r), where r = scale.
        r = self.scale
        self._perm = torch.tensor(
            [(i % r) * r + (i // r) for i in range(r * r)],
            dtype=torch.long, device=self.device,
        )

    # ------------------------------------------------------------------
    # Persistent intermediate / output buffers
    # ------------------------------------------------------------------
    def _build_buffers(self) -> None:
        H_PAD = self.H + 2 * _INPUT_PAD          # 14 wider
        W_PAD = self.W + 2 * _INPUT_PAD
        H_FEAT = H_PAD - 4
        W_FEAT = W_PAD - 4

        def alloc(shape):
            return torch.empty(*shape, device=self.device, dtype=torch.float16,
                                ).contiguous(memory_format=torch.channels_last)

        self._buf_feat = alloc((1, self.CFAT, H_FEAT, W_FEAT))
        self._buf_map = []
        Hm, Wm = H_FEAT, W_FEAT
        for _ in range(4):
            Hm -= 2; Wm -= 2
            self._buf_map.append(alloc((1, self.CFAT, Hm, Wm)))
        self._buf_res = alloc((1, self.CFAT, Hm, Wm))
        # Sub-pixel produces scale² channels, then pixel-shuffle to scale×.
        self._buf_sp = alloc((1, self.scale ** 2, Hm - 2, Wm - 2))
        # Final output: scale × source spatial.
        self._buf_out = alloc((1, 1, self.H * self.scale, self.W * self.scale))

        self._H_PAD = H_PAD
        self._W_PAD = W_PAD
        self._H_FEAT = H_FEAT
        self._W_FEAT = W_FEAT

    # ------------------------------------------------------------------
    # cuDNN graph construction
    # ------------------------------------------------------------------
    def _make_graph_conv_bias(self, C_IN, C_OUT, K, H, W):
        c = self.cudnn
        g = c.pygraph(io_data_type=c.data_type.HALF, intermediate_data_type=c.data_type.HALF,
                       compute_data_type=c.data_type.FLOAT, handle=self._cudnn_handle)
        def t(name, shape):
            return g.tensor(name=name, dim=list(shape), stride=_nhwc_stride(*shape), data_type=c.data_type.HALF)
        x = t("x", (1, C_IN, H, W)); Wt = t("W", (C_OUT, C_IN, K, K)); bt = t("b", (1, C_OUT, 1, 1))
        out = g.bias(input=g.conv_fprop(image=x, weight=Wt, padding=[0,0], stride=[1,1], dilation=[1,1],
                                         compute_data_type=c.data_type.FLOAT), bias=bt)
        out.set_output(True).set_data_type(c.data_type.HALF).set_stride(_nhwc_stride(1, C_OUT, H-K+1, W-K+1))
        g.validate(); g.build_operation_graph()
        g.create_execution_plans([c.heur_mode.A, c.heur_mode.FALLBACK])
        g.check_support(); g.build_plans(c.build_plan_policy.HEURISTICS_CHOICE)
        ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device=self.device)
        return g, dict(x=x, W=Wt, b=bt, out=out), ws

    def _make_graph_conv_bias_prelu(self, C_IN, C_OUT, K, H, W):
        c = self.cudnn
        g = c.pygraph(io_data_type=c.data_type.HALF, intermediate_data_type=c.data_type.HALF,
                       compute_data_type=c.data_type.FLOAT, handle=self._cudnn_handle)
        def t(name, shape):
            return g.tensor(name=name, dim=list(shape), stride=_nhwc_stride(*shape), data_type=c.data_type.HALF)
        x = t("x", (1, C_IN, H, W)); Wt = t("W", (C_OUT, C_IN, K, K))
        bt = t("b", (1, C_OUT, 1, 1)); st = t("s", (1, C_OUT, 1, 1))
        biased = g.bias(input=g.conv_fprop(image=x, weight=Wt, padding=[0,0], stride=[1,1], dilation=[1,1],
                                            compute_data_type=c.data_type.FLOAT), bias=bt)
        pos = g.relu(input=biased)
        neg = g.relu(input=g.neg(input=biased))
        out = g.sub(a=pos, b=g.mul(a=st, b=neg))
        out.set_output(True).set_data_type(c.data_type.HALF).set_stride(_nhwc_stride(1, C_OUT, H-K+1, W-K+1))
        g.validate(); g.build_operation_graph()
        g.create_execution_plans([c.heur_mode.A, c.heur_mode.FALLBACK])
        g.check_support(); g.build_plans(c.build_plan_policy.HEURISTICS_CHOICE)
        ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device=self.device)
        return g, dict(x=x, W=Wt, b=bt, s=st, out=out), ws

    def _make_graph_conv_bias_skip_prelu(self, C_IN, C_OUT, K, H, W):
        """Residual graph: conv + bias + skip + output PReLU."""
        c = self.cudnn
        H_OUT, W_OUT = H - K + 1, W - K + 1
        g = c.pygraph(io_data_type=c.data_type.HALF, intermediate_data_type=c.data_type.HALF,
                       compute_data_type=c.data_type.FLOAT, handle=self._cudnn_handle)
        def t(name, shape):
            return g.tensor(name=name, dim=list(shape), stride=_nhwc_stride(*shape), data_type=c.data_type.HALF)
        x = t("x", (1, C_IN, H, W)); Wt = t("W", (C_OUT, C_IN, K, K))
        bt = t("b", (1, C_OUT, 1, 1))
        skip = t("skip", (1, C_OUT, H_OUT, W_OUT)); st = t("s", (1, C_OUT, 1, 1))
        biased = g.bias(input=g.conv_fprop(image=x, weight=Wt, padding=[0,0], stride=[1,1], dilation=[1,1],
                                            compute_data_type=c.data_type.FLOAT), bias=bt)
        summed = g.add(a=biased, b=skip)
        pos = g.relu(input=summed)
        neg = g.relu(input=g.neg(input=summed))
        out = g.sub(a=pos, b=g.mul(a=st, b=neg))
        out.set_output(True).set_data_type(c.data_type.HALF).set_stride(_nhwc_stride(1, C_OUT, H_OUT, W_OUT))
        g.validate(); g.build_operation_graph()
        g.create_execution_plans([c.heur_mode.A, c.heur_mode.FALLBACK])
        g.check_support(); g.build_plans(c.build_plan_policy.HEURISTICS_CHOICE)
        ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device=self.device)
        return g, dict(x=x, W=Wt, b=bt, skip=skip, s=st, out=out), ws

    def _make_graph_per_channel_prelu(self, C, H, W):
        """Standalone per-channel PReLU graph (used for x3/x4 residual
        input PReLU). cuDNN 9.19 has a bug fusing pre-conv pointwise
        + conv that mis-computes results, so we run the input PReLU
        as a separate graph and feed its output into the residual
        graph."""
        c = self.cudnn
        g = c.pygraph(io_data_type=c.data_type.HALF, intermediate_data_type=c.data_type.HALF,
                       compute_data_type=c.data_type.FLOAT, handle=self._cudnn_handle)
        def t(name, shape):
            return g.tensor(name=name, dim=list(shape), stride=_nhwc_stride(*shape), data_type=c.data_type.HALF)
        x = t("x", (1, C, H, W))
        s = t("s", (1, C, 1, 1))
        relu_x = g.relu(input=x)
        neg_part = g.sub(a=x, b=relu_x)
        slope_neg = g.mul(a=s, b=neg_part)
        out = g.add(a=relu_x, b=slope_neg)
        out.set_output(True).set_data_type(c.data_type.HALF).set_stride(_nhwc_stride(1, C, H, W))
        g.validate(); g.build_operation_graph()
        g.create_execution_plans([c.heur_mode.A, c.heur_mode.FALLBACK])
        g.check_support(); g.build_plans(c.build_plan_policy.HEURISTICS_CHOICE)
        ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device=self.device)
        return g, dict(x=x, s=s, out=out), ws

    def _build_graphs(self) -> None:
        # Feature: 1 → CFAT, 5×5
        self._g_feat, self._h_feat, self._ws_feat = \
            self._make_graph_conv_bias(1, self.CFAT, 5, self._H_PAD, self._W_PAD)

        # 4 mapping stages: CFAT → CFAT, 3×3.
        # Stages 1-3 always have PReLU. Stage 4 has PReLU on x2 only;
        # x3/x4 leave it linear (the PReLU is applied as the residual
        # input PReLU instead).
        self._g_map = []
        self._h_map = []
        self._ws_map = []
        Hm, Wm = self._H_FEAT, self._W_FEAT
        for stage_i in range(4):
            stage4_no_prelu = (stage_i == 3 and self._sm[3] is None)
            if stage4_no_prelu:
                g, h, ws = self._make_graph_conv_bias(self.CFAT, self.CFAT, 3, Hm, Wm)
            else:
                g, h, ws = self._make_graph_conv_bias_prelu(self.CFAT, self.CFAT, 3, Hm, Wm)
            self._g_map.append(g); self._h_map.append(h); self._ws_map.append(ws)
            Hm -= 2; Wm -= 2

        # x3/x4 only: standalone per-channel PReLU on residual input.
        # We can't fuse this into the residual graph because cuDNN
        # 9.19 has a bug that miscomputes pre-conv pointwise + conv.
        if self.has_residual_input_prelu:
            self._g_res_in, self._h_res_in, self._ws_res_in = \
                self._make_graph_per_channel_prelu(self.CFAT, Hm, Wm)
            # Buffer for residual-input-PReLU output.
            self._buf_res_in = torch.empty(
                1, self.CFAT, Hm, Wm, device=self.device, dtype=torch.float16,
            ).contiguous(memory_format=torch.channels_last)

        # Residual: CFAT → CFAT, 1×1, conv + bias + skip + PReLU.
        self._g_res, self._h_res, self._ws_res = \
            self._make_graph_conv_bias_skip_prelu(self.CFAT, self.CFAT, 1, Hm, Wm)

        # Sub-pixel: CFAT → scale², 3×3, no activation
        self._g_sp, self._h_sp, self._ws_sp = \
            self._make_graph_conv_bias(self.CFAT, self.scale ** 2, 3, Hm, Wm)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def forward(self, luma: torch.Tensor) -> torch.Tensor:
        """Run the chain. `luma` must be a (1, 1, H, W) fp16 tensor on
        `self.device`, channels-last (or contiguous — we re-clone if
        not). Returns (1, 1, 2H, 2W) channels-last fp16.

        Serialised via `self._forward_lock` — concurrent calls would
        race on shared internal buffers (_buf_feat / _buf_map / _buf_sp
        / _buf_out). See the lock-init comment for the corruption
        symptom this prevents.
        """
        if luma.shape != (1, 1, self.H, self.W):
            raise ValueError(
                f"FSRCNNXcuDNNRunner expects shape (1, 1, {self.H}, {self.W}), got {tuple(luma.shape)}"
            )
        if luma.dtype != torch.float16:
            luma = luma.half()

        with self._forward_lock:
            caller_stream = torch.cuda.current_stream(self.device)
            # Caller may have just queued writes to `luma` on its own
            # stream — make our private stream wait for that before we
            # start reading.
            self._forward_stream.wait_stream(caller_stream)
            with torch.cuda.stream(self._forward_stream):
                out = self._forward_locked(luma)
            # Make the caller's stream wait for our clone to complete
            # before downstream ops read `out`.
            caller_stream.wait_stream(self._forward_stream)
            return out

    def _forward_locked(self, luma: torch.Tensor) -> torch.Tensor:
        # Pre-pad with replicate.
        x = _cl(F.pad(luma, (_INPUT_PAD,) * 4, mode="replicate"))

        h = self._cudnn_handle  # set_stream'd to torch current stream
        # Graph 1: feature
        self._g_feat.execute(
            {self._h_feat["x"]: x, self._h_feat["W"]: self._Wf, self._h_feat["b"]: self._bf,
             self._h_feat["out"]: self._buf_feat},
            self._ws_feat, handle=h,
        )

        # Graphs 2-5: mapping stages
        prev = self._buf_feat
        for i in range(4):
            args = {
                self._h_map[i]["x"]: prev,
                self._h_map[i]["W"]: self._Wm[i],
                self._h_map[i]["b"]: self._bm[i],
                self._h_map[i]["out"]: self._buf_map[i],
            }
            if self._sm[i] is not None:
                args[self._h_map[i]["s"]] = self._sm[i]
            self._g_map[i].execute(args, self._ws_map[i], handle=h)
            prev = self._buf_map[i]

        # x3/x4: separate graph for residual input PReLU.
        if self.has_residual_input_prelu:
            self._g_res_in.execute(
                {self._h_res_in["x"]: prev,
                 self._h_res_in["s"]: self._sr_input,
                 self._h_res_in["out"]: self._buf_res_in},
                self._ws_res_in, handle=h,
            )
            prev = self._buf_res_in

        # Crop feature for residual skip — PyTorch slice + contiguous.
        cropped = _cl(self._buf_feat[..., _SKIP_CROP:-_SKIP_CROP, _SKIP_CROP:-_SKIP_CROP])

        # Graph: residual conv + bias + skip + output PReLU
        self._g_res.execute(
            {self._h_res["x"]: prev,
             self._h_res["W"]: self._Wr, self._h_res["b"]: self._br,
             self._h_res["skip"]: cropped, self._h_res["s"]: self._sr,
             self._h_res["out"]: self._buf_res},
            self._ws_res, handle=h,
        )

        # Graph 7: sub-pixel conv
        self._g_sp.execute(
            {self._h_sp["x"]: self._buf_res,
             self._h_sp["W"]: self._Ws, self._h_sp["b"]: self._bs,
             self._h_sp["out"]: self._buf_sp},
            self._ws_sp, handle=h,
        )

        # Channel permute + pixel-shuffle to scale × resolution.
        # Clone before returning — the result aliases `self._buf_sp`,
        # which the next forward() will overwrite. The CPU lock is
        # released as soon as we return, so without the clone a parallel
        # caller could start the next forward and mutate the returned
        # view mid-read. (The clone is on the current CUDA stream and
        # serialised by the lock above; safe even across threads.)
        return F.pixel_shuffle(
            self._buf_sp[:, self._perm], self.scale).clone()
