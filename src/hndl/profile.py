"""Static, allocation-free, zero-compute profiler for HNDL ResolvedPlans."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any

from .matching import _ALWAYS_STATELESS_OPS
from .registry import Registry
from .resolver import _propagate_dtypes
from .types import (FLOW_BLOCK_OP, GRAD_BLOCK_OP, JVP_BLOCK_OP, LOOP_OP, MOE_BLOCK_OP, ROUTE_BLOCK_OP,
                    STRUCTURED_OPS, TTT_BLOCK_OP, _collect_loop_defaults, _has_loop, _resolve_loop_steps,
                    batch_multiple, jvp_primal_ports, moe_block_router_dim)

if TYPE_CHECKING:
    from .types import ResolvedPlan

DTYPE_SIZES: dict[str, int] = {
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
    "float64": 8,
    "int64": 8,
    "int32": 4,
    "int16": 2,
    "int8": 1,
    "uint8": 1,
    "bool": 1,
}


@dataclass(frozen=True)
class NodeProfile:
    """Zero-compute profile metrics for a single resolved graph node."""

    id: str
    op: str
    total_parameters: int
    active_parameters: int
    forward_flops: int
    activation_bytes: int
    kv_cache_bytes: int

    @property
    def flops(self) -> int:
        return self.forward_flops

    @property
    def state_bytes(self) -> int:
        return self.kv_cache_bytes


@dataclass(frozen=True)
class PlanProfile:
    """Zero-compute static profile for an entire ResolvedPlan."""

    total_parameters: int
    active_parameters: int
    forward_flops: int
    peak_activation_bytes: int
    kv_cache_bytes: int
    nodes: tuple[NodeProfile, ...] = ()
    _by_id: dict[str, NodeProfile] = field(default_factory=dict, repr=False)

    cache_capacity: int | None = None
    absorbed_mla_nodes: tuple[str, ...] = ()
    applied_parameters: int | None = None
    _reusable_kv_bytes: int = field(default=0, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.applied_parameters is None:
            object.__setattr__(self, "applied_parameters", self.active_parameters)

    def __getitem__(self, node_id: str) -> NodeProfile:
        return self._by_id[node_id]

    def __contains__(self, node_id: str) -> bool:
        return node_id in self._by_id

    @property
    def flops(self) -> int:
        return self.forward_flops

    @property
    def state_bytes(self) -> int:
        return self.kv_cache_bytes

    @property
    def training_flops(self) -> int:
        """Analytical training FLOPs (standard 3x forward pass with backward autograd)."""
        return 3 * self.forward_flops

    def summary(self) -> str:
        """Human-readable formatted summary of static plan profile."""
        lines = [
            "============================================================",
            "                   HNDL Static Plan Profile                 ",
            "============================================================",
            f"  Total Parameters:       {self.total_parameters:>14,d}",
            f"  Active Parameters:      {self.active_parameters:>14,d}",
        ]
        if self.applied_parameters is not None and self.applied_parameters != self.active_parameters:
            lines.append(f"  Applied Parameters:     {self.applied_parameters:>14,d}")
        lines.extend([
            f"  Forward FLOPs:          {self.forward_flops:>14,d}",
            f"  Training FLOPs (est):   {self.training_flops:>14,d}",
            f"  Peak Activation Memory: {self._format_bytes(self.peak_activation_bytes):>14}",
            f"  KV / Recurrent State:   {self._format_bytes(self.kv_cache_bytes):>14}",
            f"  Cache capacity:         {self.cache_capacity if self.cache_capacity is not None else 'per-node sequence length'}",
            f"  Absorbed MLA nodes:     {', '.join(self.absorbed_mla_nodes) or 'none'}",
            "============================================================",
        ])
        return "\n".join(lines)

    __str__ = summary

    @staticmethod
    def _format_bytes(num_bytes: int) -> str:
        for unit in ("B", "KB", "MB", "GB", "TB"):
            if abs(num_bytes) < 1024.0 or unit == "TB":
                return f"{num_bytes:.2f} {unit}" if unit != "B" else f"{num_bytes} B"
            num_bytes /= 1024.0
        return f"{num_bytes:.2f} B"


def _resolve_dim(dim: Any, batch_size: int, seq_lens: Mapping[str, int]) -> int:
    if isinstance(dim, int):
        return dim
    if dim == "B":
        return batch_size
    multiple = batch_multiple(dim)
    if multiple is not None:
        return multiple * batch_size
    if isinstance(dim, str) and dim in seq_lens:
        return seq_lens[dim]
    return 1


def _resolve_shape(shape: tuple[Any, ...], batch_size: int, seq_lens: Mapping[str, int]) -> tuple[int, ...]:
    return tuple(_resolve_dim(d, batch_size, seq_lens) for d in shape)


def _compute_node_parameters(
    alias: str,
    args: dict[str, Any],
    in_shapes: dict[str, tuple[int, ...]],
    out_shapes: dict[str, tuple[int, ...]],
) -> tuple[int, int]:
    """Calculate (total_parameters, active_parameters) analytically without PyTorch."""
    if alias == "linear":
        din = in_shapes["x"][-1]
        dout = args.get("out_features") or out_shapes["out"][-1]
        bias = args.get("bias", True)
        params = din * dout + (dout if bias else 0)
        return params, params

    if alias in ("conv", "conv2d"):
        cin = in_shapes["x"][1]
        cout = args.get("out_channels", out_shapes["out"][1])
        k = args.get("kernel_size", 1)
        kh, kw = (k, k) if isinstance(k, int) else (int(k[0]), int(k[1]))
        groups = args.get("groups", 1)
        bias = args.get("bias", True)
        params = cout * (cin // groups) * kh * kw + (cout if bias else 0)
        return params, params

    if alias == "conv3d":
        cin = in_shapes["x"][1]
        cout = args.get("out_channels", out_shapes["out"][1])
        k = args.get("kernel_size", (1, 1, 1))
        if isinstance(k, int):
            kt = kh = kw = k
        elif len(k) == 1:
            kt = kh = kw = int(k[0])
        else:
            kt, kh, kw = int(k[0]), int(k[1]), int(k[2])
        groups = args.get("groups", 1)
        bias = args.get("bias", True)
        params = cout * (cin // groups) * kt * kh * kw + (cout if bias else 0)
        return params, params

    if alias == "conv1d":
        channels_last = args.get("channels_last", False)
        cin = in_shapes["x"][-1] if channels_last else in_shapes["x"][1]
        cout = args.get("out_channels", out_shapes["out"][-1] if channels_last else out_shapes["out"][1])
        k = args.get("kernel_size", 1)
        groups = args.get("groups", 1)
        bias = args.get("bias", True)
        params = cout * (cin // groups) * k + (cout if bias else 0)
        return params, params

    if alias in ("deconv", "deconv2d", "conv_transpose2d"):
        cin = in_shapes["x"][1]
        cout = args.get("out_channels", out_shapes["out"][1])
        k = args.get("kernel_size", 1)
        kh, kw = (k, k) if isinstance(k, int) else (int(k[0]), int(k[1]))
        groups = args.get("groups", 1)
        bias = args.get("bias", True)
        params = cin * (cout // groups) * kh * kw + (cout if bias else 0)
        return params, params

    if alias in ("deconv1d", "conv_transpose1d"):
        channels_last = args.get("channels_last", False)
        cin = in_shapes["x"][-1] if channels_last else in_shapes["x"][1]
        cout = args.get("out_channels", out_shapes["out"][-1] if channels_last else out_shapes["out"][1])
        k = args.get("kernel_size", 1)
        groups = args.get("groups", 1)
        bias = args.get("bias", True)
        params = cin * (cout // groups) * k + (cout if bias else 0)
        return params, params

    if alias in ("deconv3d", "conv_transpose3d"):
        cin = in_shapes["x"][1]
        cout = args.get("out_channels", out_shapes["out"][1])
        k = args.get("kernel_size", (1, 1, 1))
        if isinstance(k, int):
            kt = kh = kw = k
        elif len(k) == 1:
            kt = kh = kw = int(k[0])
        else:
            kt, kh, kw = int(k[0]), int(k[1]), int(k[2])
        groups = args.get("groups", 1)
        bias = args.get("bias", True)
        params = cin * (cout // groups) * kt * kh * kw + (cout if bias else 0)
        return params, params

    if alias == "embedding":
        num_emb = args["num_embeddings"]
        emb_dim = args.get("dim") or out_shapes["out"][-1]
        params = num_emb * emb_dim
        return params, params

    if alias == "parameter":
        shape = args.get("shape") or out_shapes["out"][1:]
        count = math.prod(shape)
        return count, count

    if alias == "cls_token":
        dim = in_shapes["x"][-1]
        return dim, dim

    if alias == "pos_embed":
        max_len = args.get("max_len") or in_shapes["x"][1]
        dim = in_shapes["x"][-1]
        params = max_len * dim
        return params, params

    if alias == "rope":
        mode = str(args.get("mode", "axial"))
        if mode == "axial":
            return 0, 0
        x_s = in_shapes["x"]
        heads = int(args.get("heads", 1))
        head_dim = x_s[3] if len(x_s) == 4 else (x_s[2] // heads)
        partial = float(args.get("partial_rotary_factor", 1.0))
        rotary_dim = head_dim if partial == 1.0 else int(head_dim * partial + 1e-9)
        if "coords" in in_shapes:
            coord_dim = in_shapes["coords"][2]
        elif args.get("grid_shape"):
            coord_dim = len(args["grid_shape"])
        elif tuple(args.get("spatial_shape", (0, 0))) != (0, 0):
            coord_dim = 2
        else:
            coord_dim = 1
        if mode == "mixed":
            params = heads * (rotary_dim // 2) * coord_dim
            return params, params
        block_size = int(args.get("block_size", 2))
        num_blocks = rotary_dim // block_size
        if mode == "commuting_ap":
            params = heads * num_blocks * block_size * block_size
            return params, params
        params = heads * num_blocks * (block_size * block_size + coord_dim)
        return params, params

    if alias == "rms_norm":
        dim = in_shapes["x"][1] if args.get("channel_first", False) else in_shapes["x"][-1]
        affine = args.get("affine", True)
        params = dim if affine else 0
        return params, params

    if alias == "layer_norm":
        dim = in_shapes["x"][-1]
        affine = args.get("affine", True)
        bias = args.get("bias", True)
        params = (dim + (dim if bias else 0)) if affine else 0
        return params, params

    if alias in ("group_norm", "batch_norm"):
        c = in_shapes["x"][1]
        affine = args.get("affine", True)
        params = (2 * c) if affine else 0
        return params, params

    if alias == "instance_norm":
        c = in_shapes["x"][1]
        affine = args.get("affine", False)
        params = (2 * c) if affine else 0
        return params, params

    if alias == "adaln_zero":
        d = in_shapes["x"][-1]
        d_cond = in_shapes["cond"][-1]
        gate = args.get("gate", True)
        dim_mult = 3 if gate else 2
        params = d_cond * (dim_mult * d) + (dim_mult * d)
        return params, params

    if alias == "grn":
        c = in_shapes["x"][1]
        params = 2 * c
        return params, params

    if alias == "dy_tanh":
        dim = args.get("dim") or in_shapes["x"][-1]
        affine = args.get("affine", True)
        learn_shift = bool(args.get("learn_shift", False))
        params = 1 + (1 if learn_shift else 0) + (2 * dim if affine else 0)
        return params, params

    if alias == "snake":
        c = int(args.get("channels") or args.get("dim") or 0)
        if c <= 0:
            x_shape = in_shapes["x"]
            c = x_shape[1] if len(x_shape) == 4 else x_shape[-1]
        return c, c

    if alias == "learned_scale":
        shape = in_shapes["x"]
        count = shape[1 if len(shape) >= 4 else -1] if args.get("per_channel") else 1
        return count, count

    if alias == "hopfield":
        patterns = int(args.get("patterns", 1))
        d = in_shapes["x"][-1]
        params = patterns * d
        return params, params

    if alias == "product_key_experts":
        d = in_shapes["x"][-1]
        subkeys = int(args["subkeys"])
        heads = int(args.get("heads", 4))
        top_k = int(args.get("top_k", 8))
        key_dim = int(args.get("key_dim", 32))
        query_norm = str(args.get("query_norm", "layer_norm"))
        num_experts = subkeys * subkeys
        query_proj = d * (heads * key_dim)
        if query_norm == "layer_norm":
            q_norm = 2 * key_dim
        elif query_norm == "rms_norm":
            q_norm = key_dim
        else:
            q_norm = 0
        subkey_banks = heads * subkeys * key_dim
        router_params = query_proj + q_norm + subkey_banks
        total = router_params + 2 * num_experts * d
        active_experts = min(num_experts, heads * top_k)
        active = router_params + 2 * active_experts * d
        return total, active

    if alias == "spatial_attention":
        c = in_shapes["x"][1]
        reduction = int(args.get("reduction", 8))
        query_ch = c // reduction
        params = 2 * (c * query_ch + query_ch) + (c * c + c) + 1
        return params, params

    if alias == "feed_forward":
        din = in_shapes["x"][-1]
        hidden = args.get("hidden") or args.get("hidden_features") or (din * args.get("expansion", 4))
        dout = args.get("out_features") or din
        bias = args.get("bias", True)
        fc1 = din * hidden + (hidden if bias else 0)
        fc2 = hidden * dout + (dout if bias else 0)
        params = fc1 + fc2
        return params, params

    if alias == "swiglu":
        din = in_shapes["x"][-1]
        hidden = args.get("hidden") or args.get("hidden_features") or (din * args.get("expansion", 4))
        dout = args.get("out_features") or din
        bias = args.get("bias", False)
        w_gate = din * hidden + (hidden if bias else 0)
        w_up = din * hidden + (hidden if bias else 0)
        w_down = hidden * dout + (dout if bias else 0)
        params = w_gate + w_up + w_down
        return params, params

    if alias == "attention":
        d = in_shapes["x"][-1]
        heads = args["heads"]
        head_dim = args.get("head_dim", 0) or (d // heads)
        kv_heads = args.get("kv_heads", 0) or heads
        bias = args.get("bias", True)
        qkv_bias = bias and args.get("qkv_bias", True)
        out_bias = bias and args.get("out_bias", True)
        q_dim = heads * head_dim
        kv_dim = kv_heads * head_dim
        q_proj = d * q_dim + (q_dim if qkv_bias else 0)
        k_proj = d * kv_dim + (kv_dim if qkv_bias else 0)
        v_proj = d * kv_dim + (kv_dim if qkv_bias else 0)
        o_proj = q_dim * d + (d if out_bias else 0)
        qk_norm = args.get("qk_norm", "none")
        qk_params = (2 * head_dim) if qk_norm == "rms_norm" else 0
        rpb = args.get("relative_position_bias", False)
        rpb_params = 0
        if rpb:
            sh = args.get("spatial_shape", (0, 0))
            h, w = (sh, sh) if isinstance(sh, int) else (sh[0], sh[1])
            rpb_params = (2 * h - 1) * (2 * w - 1) * heads
        output_gate = str(args.get("output_gate", "none"))
        if output_gate == "head":
            gate_params = d * heads + (heads if qkv_bias else 0)
        elif output_gate == "elementwise":
            gate_params = d * q_dim + (q_dim if qkv_bias else 0)
        else:
            gate_params = 0
        sink_params = heads if args.get("attention_sinks", False) else 0
        total = q_proj + k_proj + v_proj + o_proj + qk_params + rpb_params + gate_params + sink_params
        return total, total

    if alias == "sdpa":
        if args.get("attention_sinks", False):
            heads = int(args["heads"])
            return heads, heads
        return 0, 0

    if alias == "linear_attention":
        d = in_shapes["x"][-1]
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (d // heads))
        kv_heads = int(args.get("kv_heads", 0) or heads)
        qkv_bias = bool(args.get("qkv_bias", False))
        out_bias = bool(args.get("out_bias", True))
        q_dim = heads * head_dim
        kv_dim = kv_heads * head_dim
        q_proj = d * q_dim + (q_dim if qkv_bias else 0)
        k_proj = d * kv_dim + (kv_dim if qkv_bias else 0)
        v_proj = d * kv_dim + (kv_dim if qkv_bias else 0)
        o_proj = q_dim * d + (d if out_bias else 0)
        total = q_proj + k_proj + v_proj + o_proj
        return total, total

    if alias == "masked_attention":
        d = in_shapes["x"][-1]
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (d // heads))
        kv_heads = int(args.get("kv_heads", 0) or heads)
        bias = bool(args.get("bias", True))
        q_dim = heads * head_dim
        kv_dim = kv_heads * head_dim
        q_proj = d * q_dim + (q_dim if bias else 0)
        k_proj = d * kv_dim + (kv_dim if bias else 0)
        v_proj = d * kv_dim + (kv_dim if bias else 0)
        o_proj = q_dim * d + (d if bias else 0)
        qk_norm = str(args.get("qk_norm", "none"))
        if qk_norm == "rms_norm":
            qk_params = 2 * head_dim
        elif qk_norm == "layer_norm":
            qk_params = 4 * head_dim
        else:
            qk_params = 0
        total = q_proj + k_proj + v_proj + o_proj + qk_params
        return total, total

    if alias == "ark_attention":
        d = in_shapes["x"][-1]
        heads = int(args["heads"])
        kv_heads = int(args.get("kv_heads", 0) or heads)
        head_dim = int(args.get("head_dim", 0) or (d // heads))
        v_head_dim = int(args.get("v_head_dim", 0) or head_dim)
        lora_rank = int(args.get("lora_rank", 32))
        qk_norm = bool(args.get("qk_norm", True))
        use_decay = bool(args.get("use_decay", True))
        bias = bool(args.get("bias", False))
        router_bias = bool(args.get("router_bias", False))

        q_dim = heads * head_dim
        kv_k_dim = kv_heads * head_dim
        kv_v_dim = kv_heads * v_head_dim
        o_dim = heads * v_head_dim

        q_proj = d * q_dim + (q_dim if bias else 0)
        k_proj = d * kv_k_dim + (kv_k_dim if bias else 0)
        v_proj = d * kv_v_dim + (kv_v_dim if bias else 0)
        lora = (d * lora_rank + lora_rank * q_dim + d * lora_rank + lora_rank * kv_k_dim) if lora_rank > 0 else 0
        qk_params = (4 * head_dim) if qk_norm else 0
        router_p = d * kv_heads + (kv_heads if router_bias else 0)
        f_proj_p = (d * kv_heads + kv_heads) if use_decay else 0
        o_norm_p = v_head_dim
        g_proj_p = d * o_dim + (o_dim if bias else 0)
        o_proj_p = o_dim * d + (d if bias else 0)
        total = q_proj + k_proj + v_proj + lora + qk_params + router_p + f_proj_p + o_norm_p + g_proj_p + o_proj_p
        return total, total

    if alias == "cross_attention":
        d = in_shapes["x"][-1]
        d_cross = in_shapes["context"][-1]
        heads = args["heads"]
        head_dim = args.get("head_dim", 0) or (d // heads)
        kv_heads = args.get("kv_heads", 0) or heads
        bias = args.get("bias", True)
        qkv_bias = bias and args.get("qkv_bias", True)
        out_bias = bias and args.get("out_bias", True)
        q_dim = heads * head_dim
        kv_dim = kv_heads * head_dim
        q_proj = d * q_dim + (q_dim if qkv_bias else 0)
        k_proj = d_cross * kv_dim + (kv_dim if qkv_bias else 0)
        v_proj = d_cross * kv_dim + (kv_dim if qkv_bias else 0)
        o_proj = q_dim * d + (d if out_bias else 0)
        qk_params = (2 * head_dim) if args.get("qk_norm", "none") == "rms_norm" else 0
        total = q_proj + k_proj + v_proj + o_proj + qk_params
        return total, total

    if alias == "joint_attention":
        d_x = in_shapes["x"][-1]
        d_ctx = in_shapes["context"][-1]
        heads = args["heads"]
        head_dim = args.get("head_dim", 0) or (d_x // heads)
        bias = args.get("bias", True)
        qkv_bias = bias and args.get("qkv_bias", True)
        out_bias = bias and args.get("out_bias", True)
        inner = heads * head_dim
        qkv_x = 3 * (d_x * inner + (inner if qkv_bias else 0))
        qkv_c = 3 * (d_ctx * inner + (inner if qkv_bias else 0))
        o_x = inner * d_x + (d_x if out_bias else 0)
        o_c = inner * d_ctx + (d_ctx if out_bias else 0)
        qk_params = (4 * head_dim) if args.get("qk_norm", "none") == "rms_norm" else 0
        total = qkv_x + qkv_c + o_x + o_c + qk_params
        return total, total

    if alias == "latent_attention":
        d = in_shapes["x"][-1]
        heads = int(args["heads"])
        kv_lora_rank = int(args["kv_lora_rank"])
        q_lora_rank = int(args.get("q_lora_rank", 0))
        qk_nope_head_dim = int(args.get("qk_nope_head_dim", 0) or (d // heads))
        qk_rope_head_dim = int(args.get("qk_rope_head_dim", 0))
        v_head_dim = int(args.get("v_head_dim", 0) or qk_nope_head_dim)
        bias = bool(args.get("bias", False))
        total_qk_dim = qk_nope_head_dim + qk_rope_head_dim

        kv_down = d * kv_lora_rank + (kv_lora_rank if bias else 0)
        kv_norm = kv_lora_rank
        k_up = kv_lora_rank * (heads * qk_nope_head_dim) + ((heads * qk_nope_head_dim) if bias else 0)
        v_up = kv_lora_rank * (heads * v_head_dim) + ((heads * v_head_dim) if bias else 0)
        k_rope = (d * qk_rope_head_dim + (qk_rope_head_dim if bias else 0)) if qk_rope_head_dim > 0 else 0

        if q_lora_rank > 0:
            q_down = d * q_lora_rank + (q_lora_rank if bias else 0)
            q_norm = q_lora_rank
            q_up = q_lora_rank * (heads * total_qk_dim) + ((heads * total_qk_dim) if bias else 0)
        else:
            q_down = 0
            q_norm = 0
            q_up = d * (heads * total_qk_dim) + ((heads * total_qk_dim) if bias else 0)

        o_proj = (heads * v_head_dim) * d + (d if bias else 0)
        total = kv_down + kv_norm + k_up + v_up + k_rope + q_down + q_norm + q_up + o_proj
        return total, total

    if alias == "gated_delta_attention":
        d = in_shapes["x"][-1]
        heads = int(args["heads"])
        v_heads = int(args.get("v_heads", 0) or heads)
        head_dim = int(args.get("head_dim", 0) or (d // v_heads))
        qk_inner_dim = heads * head_dim
        v_inner_dim = v_heads * head_dim
        conv_size = int(args.get("conv_size", 4))
        bias = bool(args.get("bias", False))
        decay_kind = str(args.get("decay_kind", "channel"))
        rule = str(args.get("rule", "delta"))
        use_dt_bias = bool(args.get("dt_bias", False))
        gate_rank = int(args.get("gate_rank", 0) or max(head_dim, max(1, d // 16)))

        q_proj = d * qk_inner_dim + (qk_inner_dim if bias else 0)
        k_proj = d * qk_inner_dim + (qk_inner_dim if bias else 0)
        v_proj = d * v_inner_dim + (v_inner_dim if bias else 0)
        if rule == "dplr":
            kappa_proj = d * qk_inner_dim + (qk_inner_dim if bias else 0)
            total_conv = 3 * qk_inner_dim + v_inner_dim
            conv_params = (conv_size * total_conv + total_conv) if conv_size > 0 else 0
            lr_params = d * gate_rank + gate_rank * v_inner_dim + v_inner_dim
        else:
            kappa_proj = 0
            total_conv = 2 * qk_inner_dim + v_inner_dim
            conv_params = (conv_size * total_conv + total_conv) if conv_size > 0 else 0
            lr_params = d * v_heads + (v_heads if bias else 0)

        if decay_kind == "channel":
            alpha_down = d * gate_rank
            alpha_up = gate_rank * v_inner_dim + v_inner_dim
            a_log = v_heads * head_dim
            dt_bias_p = (v_heads * head_dim) if use_dt_bias else 0
        else:
            alpha_down = 0
            alpha_up = d * v_heads + (v_heads if bias else 0)
            a_log = v_heads
            dt_bias_p = v_heads if use_dt_bias else 0

        gate_down = d * gate_rank
        gate_up = gate_rank * v_inner_dim
        rms_norm_w = v_heads * head_dim
        o_proj = v_inner_dim * d + (d if bias else 0)

        total = (
            q_proj + k_proj + v_proj + kappa_proj + conv_params + lr_params
            + alpha_down + alpha_up + a_log + dt_bias_p + gate_down + gate_up + rms_norm_w + o_proj
        )
        return total, total

    if alias in ("mamba2", "ssd"):
        d_model = int(args.get("d_model", 0) or in_shapes["x"][-1])
        d_state = int(args.get("d_state", 64))
        d_conv = int(args.get("d_conv", 4))
        heads = int(args.get("heads", 8))
        head_dim = int(args.get("head_dim", 64))
        bias = bool(args.get("bias", False))
        conv_bias = bool(args.get("conv_bias", True))

        inner_dim = heads * head_dim
        bc_dim = heads * d_state
        in_proj_dim = 2 * inner_dim + 2 * bc_dim + heads
        in_proj = d_model * in_proj_dim + (in_proj_dim if bias else 0)

        conv_dim = inner_dim + 2 * bc_dim
        conv_params = (d_conv * conv_dim + (conv_dim if conv_bias else 0)) if d_conv > 0 else 0
        a_log = heads
        dt_bias = heads
        d_param = heads
        norm = inner_dim
        out_proj = inner_dim * d_model + (d_model if bias else 0)

        total = in_proj + conv_params + a_log + dt_bias + d_param + norm + out_proj
        return total, total

    if alias == "mamba3":
        d_model = int(args.get("d_model", 0) or in_shapes["x"][-1])
        d_state = int(args.get("d_state", 16))
        expand = int(args.get("expand", 2))
        heads = int(args.get("heads", 4))
        head_dim = int(args.get("head_dim", 0) or ((expand * d_model) // heads))
        mimo_rank = int(args.get("mimo_rank", 1))
        rotary_state = bool(args.get("rotary_state", True))
        bias = bool(args.get("bias", False))

        inner_dim = heads * head_dim
        x_dim = inner_dim * mimo_rank
        bc_dim = heads * d_state * mimo_rank
        theta_dim = heads * (d_state // 2) if rotary_state else 0
        in_proj_dim = inner_dim + x_dim + 2 * bc_dim + 2 * heads + theta_dim
        in_proj = d_model * in_proj_dim + (in_proj_dim if bias else 0)

        a_log = heads
        dt_bias = heads
        lambda_bias = heads
        theta_bias = theta_dim
        d_param = heads
        mimo_out = (heads * head_dim * mimo_rank) if mimo_rank > 1 else 0
        norm = inner_dim
        out_proj = inner_dim * d_model + (d_model if bias else 0)

        total = in_proj + a_log + dt_bias + lambda_bias + theta_bias + d_param + mimo_out + norm + out_proj
        return total, total

    if alias == "moe":
        d = in_shapes["x"][-1]
        experts = int(args["experts"])
        hidden = int(args["hidden"])
        top_k = int(args["top_k"])
        expert_kind = str(args.get("expert_kind", "mlp"))
        bias = bool(args.get("bias", True))

        router = d * experts
        if expert_kind == "swiglu":
            per_expert = 3 * d * hidden + ((2 * hidden + d) if bias else 0)
        else:
            per_expert = 2 * d * hidden + ((hidden + d) if bias else 0)

        total = router + experts * per_expert
        active = router + top_k * per_expert
        return total, active

    if alias == "transformer_block":
        d = in_shapes["x"][-1]
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (d // heads))
        kv_heads = int(args.get("kv_heads", 0) or heads)
        bias = bool(args.get("bias", True))
        qkv_bias = bias and bool(args.get("qkv_bias", True))
        out_bias = bias and bool(args.get("out_bias", True))
        norm = str(args.get("norm") or args.get("norm_kind", "layer_norm"))
        ffn_kind = str(args.get("ffn_kind", "mlp"))
        mlp_ratio = int(args.get("mlp_ratio", 4))
        hidden_dim = int(args.get("hidden") or args.get("hidden_dim", 0) or (d * mlp_ratio))
        layer_scale = bool(args.get("layer_scale", False))
        sandwich_norm = bool(args.get("sandwich_norm", False))

        norm_params = d if norm == "rms_norm" else (d + (d if bias else 0))
        norm_count = 4 if sandwich_norm else 2
        norms = norm_count * norm_params

        q_dim = heads * head_dim
        kv_dim = kv_heads * head_dim
        attn = (d * q_dim + (q_dim if qkv_bias else 0) +
                2 * (d * kv_dim + (kv_dim if qkv_bias else 0)) +
                q_dim * d + (d if out_bias else 0))
        if args.get("qk_norm", "none") == "rms_norm":
            attn += 2 * head_dim

        if ffn_kind == "swiglu":
            ffn = 3 * d * hidden_dim + ((2 * hidden_dim + d) if bias else 0)
        else:
            ffn = d * hidden_dim + (hidden_dim if bias else 0) + hidden_dim * d + (d if bias else 0)

        gamma = (2 * d) if layer_scale else 0
        total = norms + attn + ffn + gamma
        return total, total

    if alias == "resblock":
        kind = str(args.get("kind", "basic"))
        in_ch = in_shapes["x"][1]
        out_ch = out_shapes["out"][1]
        stride = int(args.get("stride", 1))
        norm = str(args.get("norm", "batch_norm"))
        bias = norm == "none"
        norm_p = 2 if norm in ("batch_norm", "group_norm") else 0

        total = 0
        if kind == "bottleneck":
            mid_ch = max(1, out_ch // int(args.get("bottleneck_ratio", 4)))
            # conv1: 1x1 in_ch -> mid_ch
            total += in_ch * mid_ch * 1 * 1 + (mid_ch if bias else 0) + norm_p * mid_ch
            # conv2: 3x3 mid_ch -> mid_ch
            total += mid_ch * mid_ch * 3 * 3 + (mid_ch if bias else 0) + norm_p * mid_ch
            # conv3: 1x1 mid_ch -> out_ch
            total += mid_ch * out_ch * 1 * 1 + (out_ch if bias else 0) + norm_p * out_ch
        else:
            # basic: two 3x3 convs
            total += in_ch * out_ch * 3 * 3 + (out_ch if bias else 0) + norm_p * out_ch
            total += out_ch * out_ch * 3 * 3 + (out_ch if bias else 0) + norm_p * out_ch

        # shortcut
        if stride != 1 or in_ch != out_ch:
            total += in_ch * out_ch * 1 * 1 + (out_ch if bias else 0) + norm_p * out_ch

        return total, total

    if alias == "patch_embed":
        cin = in_shapes["x"][1]
        cout = out_shapes["out"][-1]
        p = args.get("patch_size", 16)
        ph, pw = (p, p) if isinstance(p, int) else (p[0], p[1])
        bias = args.get("bias", True)
        norm = args.get("norm", False)
        params = cout * cin * ph * pw + (cout if bias else 0)
        if norm:
            params += 2 * cout
        return params, params

    if alias == "query_merge":
        dim = in_shapes["x0"][-1]
        return dim, dim

    if alias == "quantize":
        if str(args.get("mode", "bsq")) == "vq":
            stages = int(args.get("stages", 1))
            num_codes = int(args.get("num_codes", 256))
            d = in_shapes["x"][-1]
            params = stages * num_codes * d
            return params, params
        return 0, 0

    if alias == "mesa_scan":
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (in_shapes["q"][2] // heads))
        params = heads * head_dim
        return params, params

    return 0, 0


def _compute_node_flops(
    alias: str,
    args: dict[str, Any],
    in_shapes: dict[str, tuple[int, ...]],
    out_shapes: dict[str, tuple[int, ...]],
) -> int:
    """Calculate forward FLOPs analytically (standard: 1 MAC = 2 FLOPs)."""
    out_s = next(iter(out_shapes.values()))
    out_elements = math.prod(out_s)

    if alias == "linear":
        din = in_shapes["x"][-1]
        dout = out_s[-1]
        num_tokens = math.prod(out_s[:-1])
        flops = 2 * num_tokens * din * dout
        if args.get("weight_norm", "none") != "none":
            flops += 3 * din * dout
        if args.get("weight_quant", "none") != "none":
            flops += 4 * din * dout
        return flops

    if alias == "hadamard":
        d = in_shapes["x"][-1]
        if d <= 1:
            return 0
        tokens = math.prod(in_shapes["x"][:-1])
        return tokens * d * (int(round(math.log2(d))) + 1)

    if alias == "embedding":
        if args.get("weight_norm", "none") == "l2":
            return 3 * out_elements
        return out_elements

    if alias == "int_remap":
        return out_elements

    if alias == "ngram_hash":
        b, t = in_shapes["ids"]
        heads = int(args.get("heads", 1))
        ngram = int(args.get("ngram", 2))
        return 2 * heads * b * t * ngram

    if alias == "conv1d":
        channels_last = args.get("channels_last", False)
        b = in_shapes["x"][0]
        lout = out_s[1] if channels_last else out_s[-1]
        cin = in_shapes["x"][-1] if channels_last else in_shapes["x"][1]
        cout = out_s[-1] if channels_last else out_s[1]
        k = args.get("kernel_size", 1)
        groups = args.get("groups", 1)
        return 2 * b * lout * cout * (cin // groups) * k

    if alias in ("conv", "conv2d"):
        b = in_shapes["x"][0]
        cin = in_shapes["x"][1]
        cout = out_s[1]
        hout, wout = out_s[2], out_s[3]
        k = args.get("kernel_size", 1)
        kh, kw = (k, k) if isinstance(k, int) else (int(k[0]), int(k[1]))
        groups = args.get("groups", 1)
        return 2 * b * hout * wout * cout * (cin // groups) * kh * kw

    if alias in ("deconv", "deconv2d", "conv_transpose2d"):
        b = in_shapes["x"][0]
        cin = in_shapes["x"][1]
        hin, win = in_shapes["x"][2], in_shapes["x"][3]
        cout = out_s[1]
        k = args.get("kernel_size", 1)
        kh, kw = (k, k) if isinstance(k, int) else (int(k[0]), int(k[1]))
        groups = args.get("groups", 1)
        return 2 * b * hin * win * cin * (cout // groups) * kh * kw

    if alias in ("deconv1d", "conv_transpose1d"):
        channels_last = args.get("channels_last", False)
        b = in_shapes["x"][0]
        lin = in_shapes["x"][1] if channels_last else in_shapes["x"][-1]
        cin = in_shapes["x"][-1] if channels_last else in_shapes["x"][1]
        cout = out_s[-1] if channels_last else out_s[1]
        k = args.get("kernel_size", 1)
        groups = args.get("groups", 1)
        return 2 * b * lin * cin * (cout // groups) * k

    if alias == "conv3d":
        b = in_shapes["x"][0]
        cin = in_shapes["x"][1]
        cout = out_s[1]
        tout, hout, wout = out_s[2], out_s[3], out_s[4]
        k = args.get("kernel_size", (1, 1, 1))
        if isinstance(k, int):
            kt = kh = kw = k
        elif len(k) == 1:
            kt = kh = kw = int(k[0])
        else:
            kt, kh, kw = int(k[0]), int(k[1]), int(k[2])
        groups = args.get("groups", 1)
        return 2 * b * tout * hout * wout * cout * (cin // groups) * kt * kh * kw

    if alias in ("deconv3d", "conv_transpose3d"):
        b = in_shapes["x"][0]
        cin = in_shapes["x"][1]
        tin, hin, win = in_shapes["x"][2], in_shapes["x"][3], in_shapes["x"][4]
        cout = out_s[1]
        k = args.get("kernel_size", (1, 1, 1))
        if isinstance(k, int):
            kt = kh = kw = k
        elif len(k) == 1:
            kt = kh = kw = int(k[0])
        else:
            kt, kh, kw = int(k[0]), int(k[1]), int(k[2])
        groups = args.get("groups", 1)
        return 2 * b * tin * hin * win * cin * (cout // groups) * kt * kh * kw

    if alias == "matmul":
        sa = in_shapes["a"]
        m = sa[-2] if not args.get("transpose_a") else sa[-1]
        k_dim = sa[-1] if not args.get("transpose_a") else sa[-2]
        n_dim = out_s[-1]
        batch_elems = math.prod(out_s[:-2])
        return 2 * batch_elems * m * k_dim * n_dim

    if alias == "einsum":
        lhs, _ = args["equation"].split("->")
        a_sub, b_sub = lhs.split(",")
        dims: dict[str, int] = {}
        for sym, ext in zip(a_sub, in_shapes["a"]):
            dims[sym] = ext
        for sym, ext in zip(b_sub, in_shapes["b"]):
            dims[sym] = ext
        return 2 * math.prod(dims.values())

    if alias == "feed_forward":
        din = in_shapes["x"][-1]
        hidden = int(args.get("hidden") or args.get("hidden_features") or (din * args.get("expansion", 4)))
        dout = int(args.get("out_features") or out_s[-1])
        tokens = math.prod(in_shapes["x"][:-1])
        return 2 * tokens * (din * hidden + hidden * dout)

    if alias == "swiglu":
        din = in_shapes["x"][-1]
        hidden = int(args.get("hidden") or args.get("hidden_features") or (din * args.get("expansion", 4)))
        dout = int(args.get("out_features") or out_s[-1])
        tokens = math.prod(in_shapes["x"][:-1])
        return 2 * tokens * (2 * din * hidden + hidden * dout)

    if alias == "patch_embed":
        b, cin = in_shapes["x"][0], in_shapes["x"][1]
        n_patches, dim = out_s[1], out_s[2]
        p = args.get("patch_size", 16)
        ph, pw = (p, p) if isinstance(p, int) else (int(p[0]), int(p[1]))
        return 2 * b * n_patches * dim * cin * ph * pw

    if alias == "resblock":
        kind = str(args.get("kind", "basic"))
        b, in_ch, hin, win = in_shapes["x"]
        _, out_ch, hout, wout = out_s
        stride = int(args.get("stride", 1))
        norm = str(args.get("norm", "batch_norm"))
        norm_mult = 8 if norm in ("batch_norm", "group_norm") else 0

        flops = 0
        if kind == "bottleneck":
            mid_ch = max(1, out_ch // int(args.get("bottleneck_ratio", 4)))
            # conv1 (1x1, stride 1) + norm1
            flops += 2 * b * hin * win * mid_ch * in_ch + norm_mult * b * mid_ch * hin * win
            # conv2 (3x3, stride) + norm2
            flops += 2 * b * hout * wout * mid_ch * mid_ch * 9 + norm_mult * b * mid_ch * hout * wout
            # conv3 (1x1, stride 1) + norm3
            flops += 2 * b * hout * wout * out_ch * mid_ch + norm_mult * b * out_ch * hout * wout
        else:
            # conv1 (3x3, stride) + norm1
            flops += 2 * b * hout * wout * out_ch * in_ch * 9 + norm_mult * b * out_ch * hout * wout
            # conv2 (3x3, stride 1) + norm2
            flops += 2 * b * hout * wout * out_ch * out_ch * 9 + norm_mult * b * out_ch * hout * wout

        if stride != 1 or in_ch != out_ch:
            flops += 2 * b * hout * wout * out_ch * in_ch + norm_mult * b * out_ch * hout * wout

        # Residual add
        flops += b * out_ch * hout * wout
        return flops

    if alias in ("attention", "masked_attention", "cross_attention"):
        b = in_shapes["x"][0]
        t = in_shapes["x"][1]
        d = in_shapes["x"][2]
        heads = args["heads"]
        head_dim = args.get("head_dim", 0) or (d // heads)
        kv_heads = args.get("kv_heads", 0) or heads
        ctx_shape = in_shapes.get("context", in_shapes["x"])
        t_kv = ctx_shape[1]
        d_cross = ctx_shape[2]
        chunk_size = int(args.get("chunk_size", 0)) if alias == "attention" else 0
        attention_sinks = bool(args.get("attention_sinks", False)) if alias == "attention" else False

        qkv_projs = 2 * b * t * d * (heads * head_dim) + 2 * 2 * b * t_kv * d_cross * (kv_heads * head_dim)
        if chunk_size > 0:
            n_full, rem = divmod(t, chunk_size)
            if args.get("causal", False):
                pairs = n_full * (chunk_size * (chunk_size + 1) // 2) + rem * (rem + 1) // 2
            else:
                pairs = n_full * (chunk_size * chunk_size) + rem * rem
        else:
            pairs = t * t_kv
        qk_matmul = 2 * b * heads * pairs * head_dim
        softmax_flops = 3 * b * heads * (pairs + (t if attention_sinks else 0))
        attn_v_matmul = 2 * b * heads * pairs * head_dim
        out_proj = 2 * b * t * (heads * head_dim) * d
        gate_flops = 0
        if alias == "attention":
            output_gate = str(args.get("output_gate", "none"))
            if output_gate == "head":
                gate_flops = 2 * b * t * d * heads + 4 * b * t * heads + b * t * (heads * head_dim)
            elif output_gate == "elementwise":
                gate_flops = 2 * b * t * d * (heads * head_dim) + 5 * b * t * (heads * head_dim)
        return qkv_projs + qk_matmul + softmax_flops + attn_v_matmul + out_proj + gate_flops

    if alias == "sdpa":
        b, t, dq = in_shapes["q"]
        t_kv = in_shapes["k"][1]
        dv = in_shapes["v"][2]
        heads = int(args["heads"])
        kv_heads = int(args.get("kv_heads", 0) or heads)
        head_dim = int(args.get("head_dim", 0) or (dq // heads))
        v_head_dim = int(args.get("v_head_dim", 0) or (dv // kv_heads))
        chunk_size = int(args.get("chunk_size", 0))
        attention_sinks = bool(args.get("attention_sinks", False))
        if chunk_size > 0:
            n_full, rem = divmod(t, chunk_size)
            if args.get("causal", False):
                pairs = n_full * (chunk_size * (chunk_size + 1) // 2) + rem * (rem + 1) // 2
            else:
                pairs = n_full * (chunk_size * chunk_size) + rem * rem
        else:
            pairs = t * t_kv
        qk_matmul = 2 * b * heads * pairs * head_dim
        softmax_flops = 3 * b * heads * (pairs + (t if attention_sinks else 0))
        attn_v_matmul = 2 * b * heads * pairs * v_head_dim
        bias_flops = (b * heads * pairs) if ("attn_bias" in in_shapes or "log_decay" in in_shapes) else 0
        path_flops = 0
        if "path_w" in in_shapes and t > 0:
            wy_c = min(32, t)
            n_wy = (t + wy_c - 1) // wy_c
            # Intra-chunk WY/UT Householder setup (U, L, triangular solve, Q_tilde, K_tilde)
            intra_kv = b * kv_heads * t * (head_dim + 6 * wy_c * head_dim + wy_c * (head_dim + wy_c))
            intra_q = b * heads * t * wy_c * (4 * head_dim + 2 * wy_c)
            # Inter-chunk key propagation across chunks (k_hist <- k_hist @ H^(c)^T on kv_heads)
            inter_kv = 0
            for c_idx in range(1, n_wy - 1):
                inter_kv += 4 * b * kv_heads * (c_idx * wy_c) * wy_c * head_dim
            path_flops = intra_kv + intra_q + inter_kv
        return qk_matmul + softmax_flops + attn_v_matmul + bias_flops + path_flops

    if alias == "log_linear_scan":
        b, t, dq = in_shapes["q"]
        dv = in_shapes["v"][2]
        dl = in_shapes["lam"][2]
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (dq // heads))
        v_head_dim = int(args.get("v_head_dim", 0) or (dv // heads))
        levels = int(args.get("max_levels", 0) or (dl // heads))
        normalize = bool(args.get("normalize", False))
        active_levels = min(levels, max(1, math.ceil(math.log2(max(2, t)))))
        diag_flops = b * heads * t * (2 * head_dim + 2 * v_head_dim)
        dyadic_flops = active_levels * 2 * b * heads * t * head_dim * v_head_dim
        norm_flops = (active_levels * 2 * b * heads * t * head_dim + b * heads * t * v_head_dim) if normalize else 0
        decay_flops = (3 * active_levels * b * heads * t) if "log_decay" in in_shapes else 0
        return diag_flops + dyadic_flops + norm_flops + decay_flops

    if alias == "mesa_scan":
        b, t, dq = in_shapes["q"]
        dv = in_shapes["v"][2]
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (dq // heads))
        v_head_dim = int(args.get("v_head_dim", 0) or (dv // heads))
        cg_steps = int(args.get("cg_steps", 4))
        chunk_size = min(t, int(args.get("chunk_size", 64))) if t > 0 else 1
        gram_flops = 2 * b * heads * t * (head_dim * head_dim + v_head_dim * head_dim)
        per_cg = 2 * b * heads * t * (head_dim * head_dim + 2 * chunk_size * head_dim + 3 * head_dim)
        readout = 2 * b * heads * t * (head_dim * v_head_dim + chunk_size * (head_dim + v_head_dim))
        return gram_flops + cg_steps * per_cg + readout

    if alias == "block_sparse_attention":
        b, t, dq = in_shapes["q"]
        dv = in_shapes["v"][2]
        heads = int(args["heads"])
        kv_heads = int(args.get("kv_heads", 0) or heads)
        head_dim = int(args.get("head_dim", 0) or (dq // heads))
        v_head_dim = int(args.get("v_head_dim", 0) or (dv // kv_heads))
        pattern = str(args.get("pattern", "topk"))
        causal = bool(args.get("causal", True))
        router_flops = 0

        if pattern == "topk":
            block_size = int(args.get("block_size", 16))
            top_k = int(args.get("top_k", 2))
            n_blk = math.ceil(t / block_size) if t > 0 else 0
            if "block_scores" not in in_shapes:
                router_flops = (
                    b * kv_heads * t * head_dim
                    + b * heads * t * head_dim
                    + 2 * b * kv_heads * t * n_blk * head_dim
                )
            elif in_shapes["block_scores"][1] == heads and heads != kv_heads:
                router_flops = b * heads * t * n_blk
            if causal:
                active_pairs = 0
                for blk_idx in range(n_blk):
                    blk_len = min(block_size, t - blk_idx * block_size)
                    past_keys = min(top_k, blk_idx) * block_size
                    active_pairs += blk_len * past_keys + blk_len * (blk_len + 1) // 2
            else:
                active_pairs = t * min(t, top_k * block_size)
        elif pattern == "block_causal":
            block_sizes = tuple(int(v) for v in args.get("block_sizes", ()))
            active_pairs = 0
            prefix = 0
            for sz in block_sizes:
                prefix += sz
                active_pairs += sz * prefix
        elif pattern == "staircase":
            block_size = int(args.get("block_size", 16))
            half = t // 2
            active_pairs = 0
            prior = 0
            pos = 0
            while pos < half:
                blk_len = min(block_size, half - pos)
                active_pairs += 2 * blk_len * (prior + blk_len)
                prior += blk_len
                pos += blk_len
        elif pattern == "neighborhood":
            grid_shape = tuple(int(v) for v in args.get("grid_shape", ()))
            window_size = tuple(int(v) for v in args.get("window_size", ()))
            ndim = len(grid_shape)
            stride = tuple(int(v) for v in args.get("stride", ())) or (1,) * ndim
            dilation = tuple(int(v) for v in args.get("dilation", ())) or (1,) * ndim
            if not causal:
                active_pairs = t * math.prod(window_size)
            else:
                lt_sums = []
                for g, w, st, dl in zip(grid_shape, window_size, stride, dilation):
                    s_lt = 0
                    for i_ax in range(g):
                        r = i_ax % dl
                        sub = i_ax // dl
                        sub_len = (g - 1 - r) // dl + 1
                        raw_start = (sub // st) * st + (st // 2) - (w // 2)
                        start = min(max(raw_start, 0), sub_len - w)
                        s_lt += sub - start
                    lt_sums.append(s_lt)
                if ndim == 1:
                    active_pairs = lt_sums[0] + grid_shape[0]
                elif ndim == 2:
                    active_pairs = (
                        lt_sums[0] * grid_shape[1] * window_size[1]
                        + grid_shape[0] * (lt_sums[1] + grid_shape[1])
                    )
                else:
                    active_pairs = (
                        lt_sums[0] * grid_shape[1] * grid_shape[2] * window_size[1] * window_size[2]
                        + grid_shape[0] * lt_sums[1] * grid_shape[2] * window_size[2]
                        + grid_shape[0] * grid_shape[1] * (lt_sums[2] + grid_shape[2])
                    )
        else:
            frames, height, width = (int(v) for v in args.get("grid_shape", (1, 1, 1)))
            sink_frames = int(args.get("sink_frames", 1))
            spatial = height * width
            max_band = int(math.floor(math.log2(max(frames - 1, 1))))
            h_span, w_span = height, width
            h_spans = [h_span]
            w_spans = [w_span]
            for _ in range(max_band):
                if h_span >= w_span:
                    h_span = max(1, (h_span + 1) // 2)
                else:
                    w_span = max(1, (w_span + 1) // 2)
                h_spans.append(h_span)
                w_spans.append(w_span)

            def _axis_pairs(length, span):
                q_cnt, rem = divmod(length, span)
                return q_cnt * span * span + rem * rem

            active_pairs = 0
            for fi in range(frames):
                for fj in range(frames):
                    if causal and fj > fi:
                        continue
                    if fi == fj:
                        active_pairs += (spatial * (spatial + 1) // 2) if causal else (spatial * spatial)
                    elif fj < sink_frames:
                        active_pairs += spatial * spatial
                    else:
                        band = min(max_band, int(math.floor(math.log2(abs(fi - fj)))))
                        active_pairs += _axis_pairs(height, h_spans[band]) * _axis_pairs(width, w_spans[band])

        sparse_sdpa = b * heads * active_pairs * (2 * head_dim + 2 * v_head_dim + 3)
        return router_flops + sparse_sdpa

    if alias == "quantize":
        x_s = in_shapes["x"]
        tokens = math.prod(x_s[:-1])
        d = x_s[-1]
        elems = tokens * d
        mode = str(args.get("mode", "bsq"))
        if mode == "bsq":
            return 6 * elems
        if mode == "lfq":
            return 2 * elems
        if mode == "fsq":
            return 8 * elems
        if mode == "absmax":
            return 6 * elems
        stages = int(args.get("stages", 1))
        num_codes = int(args.get("num_codes", 256))
        return stages * (2 * tokens * num_codes * d + 3 * tokens * num_codes + 2 * elems)

    if alias == "linear_attention":
        b, t, d = in_shapes["x"]
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (d // heads))
        kv_heads = int(args.get("kv_heads", 0) or heads)
        q_dim = heads * head_dim
        kv_dim = kv_heads * head_dim

        qkv_projs = 2 * b * t * d * (q_dim + 2 * kv_dim)
        feature_flops = 2 * b * t * (q_dim + kv_dim)
        # Associative O(T * D_h^2): K^T V + sum(K) + Q @ S + Q @ z + norm division
        kv_assoc = 2 * b * kv_heads * t * head_dim * head_dim + b * kv_heads * t * head_dim
        q_readout = 2 * b * heads * t * head_dim * head_dim + 3 * b * heads * t * head_dim
        out_proj = 2 * b * t * q_dim * d
        return qkv_projs + feature_flops + kv_assoc + q_readout + out_proj

    if alias == "ark_attention":
        b, t, d = in_shapes["x"]
        heads = int(args["heads"])
        kv_heads = int(args.get("kv_heads", 0) or heads)
        head_dim = int(args.get("head_dim", 0) or (d // heads))
        v_head_dim = int(args.get("v_head_dim", 0) or head_dim)
        lora_rank = int(args.get("lora_rank", 32))
        use_decay = bool(args.get("use_decay", True))
        target_kv_ratio = float(args.get("target_kv_ratio", 0.1))
        chunk_size = int(args.get("chunk_size", 64))

        q_dim = heads * head_dim
        kv_k_dim = kv_heads * head_dim
        kv_v_dim = kv_heads * v_head_dim
        o_dim = heads * v_head_dim

        qkv_projs = 2 * b * t * d * (q_dim + kv_k_dim + kv_v_dim)
        lora_flops = (2 * b * t * (2 * d * lora_rank + lora_rank * (q_dim + kv_k_dim))) if lora_rank > 0 else 0
        router_and_decay = 2 * b * t * d * kv_heads * (2 if use_decay else 1)
        exp_n = min(t, max(1, math.ceil(target_kv_ratio * t))) if target_kv_ratio > 0.0 else 0
        exp_attn = (2 * b * heads * t * exp_n * (head_dim + v_head_dim) + 3 * b * heads * t * exp_n)
        c = min(t, chunk_size)
        lin_attn = (
            2 * b * kv_heads * t * head_dim * v_head_dim
            + 2 * b * heads * t * (head_dim * v_head_dim + c * (head_dim + v_head_dim))
        )
        out_gate = 5 * b * t * o_dim + 2 * b * t * d * o_dim + 9 * b * t * o_dim + 2 * b * t * o_dim * d
        return qkv_projs + lora_flops + router_and_decay + exp_attn + lin_attn + out_gate

    if alias == "joint_attention":
        b, tx, d_x = in_shapes["x"]
        _, tc, d_ctx = in_shapes["context"]
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (d_x // heads))
        inner = heads * head_dim
        t_total = tx + tc

        projs_x = 4 * 2 * b * tx * d_x * inner
        projs_c = 4 * 2 * b * tc * d_ctx * inner
        qk_matmul = 2 * b * heads * t_total * t_total * head_dim
        softmax_flops = 3 * b * heads * t_total * t_total
        attn_v_matmul = 2 * b * heads * t_total * t_total * head_dim
        return projs_x + projs_c + qk_matmul + softmax_flops + attn_v_matmul

    if alias == "latent_attention":
        b, t, d = in_shapes["x"]
        heads = int(args["heads"])
        kv_lora_rank = int(args["kv_lora_rank"])
        q_lora_rank = int(args.get("q_lora_rank", 0))
        d_nope = int(args.get("qk_nope_head_dim", 0) or (d // heads))
        d_rope = int(args.get("qk_rope_head_dim", 0))
        d_v = int(args.get("v_head_dim", 0) or d_nope)
        total_qk_dim = d_nope + d_rope

        kv_down = 2 * b * t * d * kv_lora_rank + 5 * b * t * kv_lora_rank
        k_up = 2 * b * t * kv_lora_rank * (heads * d_nope)
        v_up = 2 * b * t * kv_lora_rank * (heads * d_v)
        k_rope = (2 * b * t * d * d_rope) if d_rope > 0 else 0
        if q_lora_rank > 0:
            q_projs = (
                2 * b * t * d * q_lora_rank
                + 5 * b * t * q_lora_rank
                + 2 * b * t * q_lora_rank * (heads * total_qk_dim)
            )
        else:
            q_projs = 2 * b * t * d * (heads * total_qk_dim)
        qk_matmul = 2 * b * heads * t * t * total_qk_dim
        softmax_flops = 3 * b * heads * t * t
        attn_v_matmul = 2 * b * heads * t * t * d_v
        out_proj = 2 * b * t * (heads * d_v) * d
        return kv_down + k_up + v_up + k_rope + q_projs + qk_matmul + softmax_flops + attn_v_matmul + out_proj

    if alias == "gated_delta_attention":
        b, t, d = in_shapes["x"]
        heads = int(args["heads"])
        v_heads = int(args.get("v_heads", 0) or heads)
        head_dim = int(args.get("head_dim", 0) or (d // v_heads))
        qk_inner_dim = heads * head_dim
        v_inner_dim = v_heads * head_dim
        conv_size = int(args.get("conv_size", 4))
        decay_kind = str(args.get("decay_kind", "channel"))
        rule = str(args.get("rule", "delta"))
        gate_rank = int(args.get("gate_rank", 0) or max(head_dim, max(1, d // 16)))

        if rule == "dplr":
            total_qkv = 3 * qk_inner_dim + v_inner_dim
            qkv_projs = 2 * b * t * d * total_qkv
            conv_flops = (2 * b * t * total_qkv * conv_size) if conv_size > 0 else 0
            lr_projs = 2 * b * t * (d * gate_rank + gate_rank * v_inner_dim)
            recurrence = 9 * b * t * v_heads * head_dim * head_dim
        else:
            total_qkv = 2 * qk_inner_dim + v_inner_dim
            qkv_projs = 2 * b * t * d * total_qkv
            conv_flops = (2 * b * t * total_qkv * conv_size) if conv_size > 0 else 0
            lr_projs = 2 * b * t * d * v_heads
            # Delta-rule state decay + v_pred + rank-1 update + readout per step
            recurrence = 7 * b * t * v_heads * head_dim * head_dim
        if decay_kind == "channel":
            alpha_projs = 2 * b * t * (d * gate_rank + gate_rank * v_inner_dim)
        else:
            alpha_projs = 2 * b * t * d * v_heads
        gate_projs = 2 * b * t * (d * gate_rank + gate_rank * v_inner_dim)
        norm_flops = 5 * b * t * v_inner_dim
        o_proj = 2 * b * t * v_inner_dim * d
        return qkv_projs + conv_flops + lr_projs + alpha_projs + gate_projs + recurrence + norm_flops + o_proj

    if alias == "delta_scan":
        b, t, dq = in_shapes["q"]
        dv = in_shapes["v"][2]
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (dq // heads))
        v_head_dim = int(args.get("v_head_dim", 0) or (dv // heads))
        return 7 * b * t * heads * head_dim * v_head_dim

    if alias == "ema_scan":
        b, t, d = in_shapes["x"]
        return 4 * b * t * d

    if alias == "boundary_pack":
        b, t, d = in_shapes["x"]
        k = int(args["max_chunks"])
        return b * t * (2 + max(1, math.ceil(math.log2(max(2, t))))) + 2 * b * k * d

    if alias in ("mamba2", "ssd"):
        b, t, _ = in_shapes["x"]
        d_model = int(args.get("d_model", 0) or in_shapes["x"][-1])
        d_state = int(args.get("d_state", 64))
        d_conv = int(args.get("d_conv", 4))
        heads = int(args.get("heads", 8))
        head_dim = int(args.get("head_dim", 64))
        inner_dim = heads * head_dim
        bc_dim = heads * d_state
        in_proj_dim = 2 * inner_dim + 2 * bc_dim + heads
        conv_dim = inner_dim + 2 * bc_dim

        in_proj = 2 * b * t * d_model * in_proj_dim
        conv_flops = (2 * b * t * conv_dim * d_conv) if d_conv > 0 else 0
        # State update (decay + outer product) and readout contraction per step
        ssm_flops = 4 * b * t * heads * head_dim * d_state
        norm_and_gate = 6 * b * t * inner_dim
        out_proj = 2 * b * t * inner_dim * d_model
        return in_proj + conv_flops + ssm_flops + norm_and_gate + out_proj

    if alias == "mamba3":
        b, t, _ = in_shapes["x"]
        d_model = int(args.get("d_model", 0) or in_shapes["x"][-1])
        d_state = int(args.get("d_state", 16))
        expand = int(args.get("expand", 2))
        heads = int(args.get("heads", 4))
        head_dim = int(args.get("head_dim", 0) or ((expand * d_model) // heads))
        mimo_rank = int(args.get("mimo_rank", 1))
        rotary_state = bool(args.get("rotary_state", True))
        inner_dim = heads * head_dim
        x_dim = inner_dim * mimo_rank
        bc_dim = heads * d_state * mimo_rank
        theta_dim = heads * (d_state // 2) if rotary_state else 0
        in_proj_dim = inner_dim + x_dim + 2 * bc_dim + 2 * heads + theta_dim

        in_proj = 2 * b * t * d_model * in_proj_dim
        rot_flops = (6 * b * t * 2 * bc_dim) if rotary_state else 0
        # Trapezoidal state update + rank-R outer product + readout contraction per step
        ssm_flops = (3 + 4 * mimo_rank) * b * t * heads * head_dim * d_state
        mimo_combine = (2 * b * t * inner_dim * mimo_rank) if mimo_rank > 1 else 0
        norm_and_gate = 6 * b * t * inner_dim
        out_proj = 2 * b * t * inner_dim * d_model
        return in_proj + rot_flops + ssm_flops + mimo_combine + norm_and_gate + out_proj

    if alias == "adaln_zero":
        b, t, d = in_shapes["x"]
        cond_s = in_shapes["cond"]
        d_cond = cond_s[-1]
        cond_tokens = math.prod(cond_s[:-1])
        gate = bool(args.get("gate", True))
        dim_mult = 3 if gate else 2
        cond_proj = 2 * cond_tokens * d_cond * (dim_mult * d) + 8 * cond_tokens * d_cond
        norm_flops = 8 * b * t * d
        modulate = 2 * b * t * d
        return cond_proj + norm_flops + modulate

    if alias == "fourier_features":
        x_s = in_shapes["x"]
        tokens = math.prod(x_s[:-1])
        d_in = x_s[-1]
        k = int(args["num_frequencies"])
        if args.get("basis", "fourier") == "dct":
            # k * pi * x + cos + separable outer products across D axes
            return tokens * (2 * d_in * k + out_s[-1])
        return 2 * tokens * d_in * k + 2 * tokens * k

    if alias == "rfft":
        x_s = in_shapes["x"]
        rank = len(x_s)
        dims = args.get("dims", (-1,))
        fft_volume = math.prod(x_s[int(d) + rank if int(d) < 0 else int(d)] for d in dims)
        if fft_volume <= 1:
            return 0
        return int(round(2.5 * math.prod(x_s) * math.log2(fft_volume)))

    if alias == "irfft":
        out_full = out_shapes["out"]
        sizes = args.get("sizes", ())
        fft_volume = math.prod(int(sz) for sz in sizes) if sizes else 1
        if fft_volume <= 1:
            return 0
        return int(round(2.5 * math.prod(out_full) * math.log2(fft_volume)))

    if alias == "hopfield":
        tokens = math.prod(in_shapes["x"][:-1])
        d = in_shapes["x"][-1]
        patterns = int(args["patterns"])
        steps = int(args.get("steps", 1))
        normalize = bool(args.get("normalize", True))
        norm_flops = (8 * tokens * d) if normalize else 0
        per_step = 4 * tokens * d * patterns + 4 * tokens * patterns
        return norm_flops + steps * per_step

    if alias == "product_key_experts":
        tokens = math.prod(in_shapes["x"][:-1])
        d = in_shapes["x"][-1]
        subkeys = int(args["subkeys"])
        heads = int(args.get("heads", 4))
        top_k = int(args.get("top_k", 8))
        key_dim = int(args.get("key_dim", 32))
        query_norm = str(args.get("query_norm", "layer_norm"))
        k_sub = min(top_k, subkeys)
        q_proj_flops = 2 * tokens * d * (heads * key_dim)
        norm_mult = 8 if query_norm == "layer_norm" else (5 if query_norm == "rms_norm" else 0)
        q_norm_flops = norm_mult * tokens * heads * key_dim
        subkey_flops = 2 * tokens * heads * subkeys * key_dim
        cartesian_and_softmax = tokens * heads * (k_sub * k_sub + 3 * top_k)
        expert_flops = 4 * tokens * heads * top_k * d + 2 * tokens * heads * top_k
        return q_proj_flops + q_norm_flops + subkey_flops + cartesian_and_softmax + expert_flops

    if alias == "token_select":
        b, t, _ = in_shapes["x"]
        k = int(args["k"])
        gate = str(args.get("gate", "sigmoid"))
        select_flops = b * t * max(1, math.ceil(math.log2(max(2, t))))
        if gate == "sigmoid":
            gate_flops = 4 * b * k
        elif gate == "softmax":
            gate_flops = 3 * b * t
        else:
            gate_flops = 0
        return select_flops + gate_flops

    if alias == "token_scatter":
        b, k, d = in_shapes["update"]
        has_weights = "weights" in in_shapes
        mode = str(args.get("mode", "add"))
        scale_flops = (b * k * d) if has_weights else 0
        add_flops = (b * k * d) if mode == "add" else 0
        return scale_flops + add_flops

    if alias == "spatial_attention":
        b, c, h, w = in_shapes["x"]
        n = h * w
        reduction = int(args.get("reduction", 8))
        q_ch = c // reduction
        projs = 2 * b * n * c * (2 * q_ch + c)
        energy = 2 * b * n * n * q_ch
        softmax_flops = 3 * b * n * n
        attended = 2 * b * n * n * c
        residual = 2 * b * n * c
        return projs + energy + softmax_flops + attended + residual

    if alias == "moe":
        d = in_shapes["x"][-1]
        experts = int(args["experts"])
        hidden = int(args["hidden"])
        top_k = int(args["top_k"])
        expert_kind = str(args.get("expert_kind", "mlp"))
        tokens = math.prod(in_shapes["x"][:-1])

        router_flops = 2 * tokens * d * experts
        mult = 3 if expert_kind == "swiglu" else 2
        expert_flops = top_k * (mult * 2 * tokens * d * hidden)
        return router_flops + expert_flops

    if alias == "transformer_block":
        d = in_shapes["x"][-1]
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (d // heads))
        kv_heads = int(args.get("kv_heads", 0) or heads)
        mlp_ratio = int(args.get("mlp_ratio", 4))
        hidden_dim = int(args.get("hidden", 0) or (d * mlp_ratio))
        ffn_kind = str(args.get("ffn_kind", "mlp"))
        b, t = in_shapes["x"][0], in_shapes["x"][1]

        q_dim = heads * head_dim
        kv_dim = kv_heads * head_dim
        qkv_projs = 2 * b * t * d * (q_dim + 2 * kv_dim)
        scores = 2 * b * heads * t * t * head_dim
        softmax = 3 * b * heads * t * t
        attn_v = 2 * b * heads * t * t * head_dim
        attn_out = 2 * b * t * q_dim * d
        attn_total = qkv_projs + scores + softmax + attn_v + attn_out

        norm_kind = str(args.get("norm", "layer_norm"))
        norm_mult = 5 if norm_kind == "rms_norm" else 8
        norm_count = 4 if args.get("sandwich_norm", False) else 2
        norms = norm_count * norm_mult * b * t * d
        mult = 3 if ffn_kind == "swiglu" else 2
        ffn = mult * 2 * b * t * d * hidden_dim
        return attn_total + norms + ffn

    if alias == "sinkhorn":
        iters = int(args.get("iters", 20))
        return (8 * iters + 1) * out_elements

    if alias == "birkhoff_mix":
        n = int(args.get("n", 4))
        n_fact = in_shapes["x"][-1]
        tokens = math.prod(in_shapes["x"][:-1])
        return tokens * (3 * n_fact + 2 * n_fact * n * n)

    if alias == "query_merge":
        tokens = math.prod(out_s[:-1])
        k = int(args.get("input_count", len(in_shapes)))
        d = out_s[-1]
        norm_flops = (5 * tokens * k * d) if args.get("norm", "rms_norm") == "rms_norm" else 0
        return norm_flops + 4 * tokens * k * d + 3 * tokens * k

    if alias == "stack":
        return out_elements

    if alias == "pixel_shuffle" and args.get("blur", False):
        return 4 * out_elements

    if alias in ("haar_dwt", "haar_idwt"):
        return 2 * int(args.get("dims", 3)) * out_elements

    if alias == "rope":
        mode = str(args.get("mode", "axial"))
        x_s = in_shapes["x"]
        heads = int(args.get("heads", 1))
        skip_prefix = int(args.get("skip_prefix", 0))
        partial = float(args.get("partial_rotary_factor", 1.0))
        if len(x_s) == 4:
            b, h_eff, t, head_dim = x_s
        else:
            b, t, d = x_s
            h_eff = heads
            head_dim = d // heads
        rot_t = max(0, t - skip_prefix)
        rotary_dim = head_dim if partial == 1.0 else int(head_dim * partial + 1e-9)
        rot_elems = b * h_eff * rot_t * rotary_dim
        if mode == "axial":
            return 2 * rot_elems
        if "coords" in in_shapes:
            coord_dim = in_shapes["coords"][2]
            b_c = b
        elif args.get("grid_shape"):
            coord_dim = len(args["grid_shape"])
            b_c = 1
        elif tuple(args.get("spatial_shape", (0, 0))) != (0, 0):
            coord_dim = 2
            b_c = 1
        else:
            coord_dim = 1
            b_c = 1
        if mode == "mixed":
            angle_flops = 2 * b_c * heads * rot_t * (rotary_dim // 2) * coord_dim
            return angle_flops + 4 * rot_elems
        block_size = int(args.get("block_size", 2))
        num_blocks = rotary_dim // block_size
        # Matrix exponential per block (~20 * b^3) + block matmul (2 * b^2 per token-block)
        gen_flops = (2 * b_c * heads * rot_t * num_blocks * coord_dim) if mode == "commuting_ld" else 0
        exp_flops = b_c * heads * rot_t * num_blocks * (20 * block_size**3)
        apply_flops = 2 * b * h_eff * rot_t * num_blocks * block_size * block_size
        return gen_flops + exp_flops + apply_flops

    if alias in (
        "stop_grad", "shift", "gather_axis", "patch_unfold", "patch_fold", "fold_batch", "unfold_batch",
        "flip", "repeat", "parameter", "slice", "pixel_unshuffle",
    ):
        return 0

    if alias in ("zeros_like", "cumsum"):
        return out_elements

    if alias == "rms_norm":
        return 5 * out_elements

    if alias in ("layer_norm", "group_norm", "batch_norm", "instance_norm", "adaptive_norm"):
        return 8 * out_elements

    if alias in ("gelu", "silu", "mish", "dy_tanh", "erf"):
        return 8 * out_elements

    if alias == "log":
        return 4 * out_elements

    if alias == "sqrt":
        return 2 * out_elements

    if alias in ("relu", "clamp", "where", "floor"):
        return 1 * out_elements

    if alias in ("add", "sub", "mul", "broadcast_add", "broadcast_mul", "broadcast_sub"):
        return 1 * out_elements

    if alias == "broadcast_div":
        return (2 if args.get("eps", 0.0) != 0.0 else 1) * out_elements

    return 2 * out_elements


def _compute_kv_cache_bytes(
    alias: str,
    args: Mapping[str, Any],
    in_shapes: dict[str, tuple[int, ...]],
    dtype_size: int,
    capacity: int | None,
    absorbed: bool,
) -> int:
    """Estimate persistent decoder state, excluding model-owned rotary tables."""
    if alias in ("attention", "transformer_block", "cross_attention"):
        batch, _, width = in_shapes["x"]
        positions = capacity or in_shapes.get("context", in_shapes["x"])[1]
        window = args.get("window_size", 0)
        chunk = args.get("chunk_size", 0) if alias == "attention" else 0
        if chunk and args.get("causal"):
            positions = min(chunk, positions)
        elif window and args.get("causal"):
            positions = min(window, positions)
        heads = args["heads"]
        head_dim = args.get("head_dim", 0) or width // heads
        kv_heads = args.get("kv_heads", 0) or heads
        return 2 * batch * kv_heads * head_dim * positions * dtype_size

    if alias == "sdpa":
        if not args.get("causal", False):
            return 0
        batch, _, dq = in_shapes["q"]
        dv = in_shapes["v"][2]
        positions = capacity or in_shapes["k"][1]
        chunk = int(args.get("chunk_size", 0))
        window = int(args.get("window_size", 0))
        if chunk:
            positions = min(chunk, positions)
        elif window:
            positions = min(window, positions)
        heads = int(args["heads"])
        kv_heads = int(args.get("kv_heads", 0) or heads)
        head_dim = int(args.get("head_dim", 0) or (dq // heads))
        v_head_dim = int(args.get("v_head_dim", 0) or (dv // kv_heads))
        kv_bytes = batch * kv_heads * (head_dim + v_head_dim) * positions * dtype_size
        # PaTH Attention (path_w/path_beta) reflects cached keys in-place with zero extra cache state.
        if "log_decay" in in_shapes:
            calc_size = 8 if dtype_size == 8 else 4
            kv_bytes += batch * heads * (positions + 1) * calc_size
        return kv_bytes

    if alias == "log_linear_scan":
        batch, _, dq = in_shapes["q"]
        dv = in_shapes["v"][2]
        dl = in_shapes["lam"][2]
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (dq // heads))
        v_head_dim = int(args.get("v_head_dim", 0) or (dv // heads))
        levels = int(args.get("max_levels", 0) or (dl // heads))
        calc_size = 8 if dtype_size == 8 else 4
        s_bytes = batch * heads * levels * head_dim * v_head_dim * calc_size
        z_bytes = (batch * heads * levels * head_dim * calc_size) if args.get("normalize", False) else 0
        return s_bytes + z_bytes

    if alias == "mesa_scan":
        batch, _, dq = in_shapes["q"]
        dv = in_shapes["v"][2]
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (dq // heads))
        v_head_dim = int(args.get("v_head_dim", 0) or (dv // heads))
        calc_size = 8 if dtype_size == 8 else 4
        return batch * heads * (head_dim * head_dim + v_head_dim * head_dim) * calc_size

    if alias == "cumsum":
        x_shape = in_shapes["x"]
        rank = len(x_shape)
        dim = int(args.get("dim", 1))
        resolved = dim + rank if dim < 0 else dim
        if rank == 3 and resolved == 1:
            return x_shape[0] * x_shape[2] * dtype_size
        return 0

    if alias == "shift":
        x_shape = in_shapes["x"]
        rank = len(x_shape)
        dim = int(args.get("dim", 1))
        resolved = dim + rank if dim < 0 else dim
        if rank == 3 and resolved == 1:
            steps = int(args.get("steps", 1))
            return x_shape[0] * steps * x_shape[2] * dtype_size
        return 0

    if alias == "latent_attention":
        batch, length, width = in_shapes["x"]
        rotary = args.get("qk_rope_head_dim", 0)
        if absorbed:
            channels = args["kv_lora_rank"] + rotary
        else:
            heads = args["heads"]
            content = args.get("qk_nope_head_dim", 0) or width // heads
            value = args.get("v_head_dim", 0) or content
            channels = heads * (content + rotary + value)
        return batch * (capacity or length) * channels * dtype_size

    if alias == "ark_attention":
        batch, length, width = in_shapes["x"]
        positions = capacity or length
        heads = int(args["heads"])
        kv_heads = int(args.get("kv_heads", 0) or heads)
        head_dim = int(args.get("head_dim", 0) or (width // heads))
        v_head_dim = int(args.get("v_head_dim", 0) or head_dim)
        use_decay = bool(args.get("use_decay", True))
        target_kv_ratio = float(args.get("target_kv_ratio", 0.1))
        kv_cap = (
            min(positions, max(1, math.ceil(target_kv_ratio * positions)))
            if target_kv_ratio > 0.0
            else positions
        )
        calc_size = 8 if dtype_size == 8 else 4
        v_mean = batch * kv_heads * head_dim * v_head_dim * calc_size
        log_z = batch * kv_heads * head_dim * calc_size
        cum_log_f = (batch * kv_heads * calc_size) if use_decay else 0
        kv_k = batch * kv_heads * kv_cap * head_dim * dtype_size
        kv_v = batch * kv_heads * kv_cap * v_head_dim * dtype_size
        kv_log_f = (batch * kv_heads * kv_cap * calc_size) if use_decay else 0
        kv_pos = batch * kv_heads * kv_cap * 4
        kv_len = batch * kv_heads * 4
        return v_mean + log_z + cum_log_f + kv_k + kv_v + kv_log_f + kv_pos + kv_len

    if alias == "linear_attention":
        if not args.get("causal", False):
            return 0
        batch, _, width = in_shapes["x"]
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (width // heads))
        kv_heads = int(args.get("kv_heads", 0) or heads)
        calc_size = max(4, dtype_size)
        s_bytes = batch * kv_heads * head_dim * head_dim * calc_size
        z_bytes = batch * kv_heads * head_dim * calc_size
        return s_bytes + z_bytes

    if alias == "gated_delta_attention":
        batch, _, width = in_shapes["x"]
        heads = int(args["heads"])
        v_heads = int(args.get("v_heads", 0) or heads)
        head_dim = int(args.get("head_dim", 0) or (width // v_heads))
        qk_inner_dim = heads * head_dim
        v_inner_dim = v_heads * head_dim
        rule = str(args.get("rule", "delta"))
        recurrent_state = batch * v_heads * head_dim ** 2 * max(4, dtype_size)
        conv_channels = (3 * qk_inner_dim + v_inner_dim) if rule == "dplr" else (2 * qk_inner_dim + v_inner_dim)
        history = max(0, args.get("conv_size", 4) - 1)
        return recurrent_state + batch * conv_channels * history * dtype_size

    if alias == "delta_scan":
        batch, _, dq = in_shapes["q"]
        dv = in_shapes["v"][2]
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (dq // heads))
        v_head_dim = int(args.get("v_head_dim", 0) or (dv // heads))
        return batch * heads * head_dim * v_head_dim * max(4, dtype_size)

    if alias == "ema_scan":
        batch, _, width = in_shapes["x"]
        return batch * width * max(4, dtype_size)

    if alias in ("mamba2", "ssd"):
        batch = in_shapes["x"][0]
        heads = args.get("heads", 8)
        head_dim = args.get("head_dim", 64)
        d_state = args.get("d_state", 64)
        recurrent_state = batch * heads * head_dim * d_state * max(4, dtype_size)
        conv_channels = heads * (head_dim + 2 * d_state)
        history = max(0, args.get("d_conv", 4) - 1)
        return recurrent_state + batch * conv_channels * history * dtype_size

    if alias == "mamba3":
        batch = in_shapes["x"][0]
        d_model = int(args.get("d_model", 0) or in_shapes["x"][-1])
        expand = int(args.get("expand", 2))
        heads = int(args.get("heads", 4))
        head_dim = int(args.get("head_dim", 0) or ((expand * d_model) // heads))
        d_state = int(args.get("d_state", 16))
        rotary_state = bool(args.get("rotary_state", True))
        calc_size = max(4, dtype_size)
        h_and_bx = 2 * batch * heads * head_dim * d_state * calc_size
        theta_acc = (batch * heads * (d_state // 2) * calc_size) if rotary_state else 0
        return h_and_bx + theta_acc

    if alias == "ngram_hash":
        batch = in_shapes["ids"][0]
        history = max(0, int(args.get("ngram", 2)) - 1)
        return batch * history * DTYPE_SIZES["int64"]

    if alias == "conv1d":
        if args.get("causal") and args.get("channels_last") and int(args.get("stride", 1)) == 1:
            batch = in_shapes["x"][0]
            in_ch = in_shapes["x"][-1]
            left_pad = int(args.get("dilation", 1)) * (int(args.get("kernel_size", 1)) - 1)
            return batch * in_ch * left_pad * dtype_size
        return 0

    if alias == "conv3d":
        if args.get("causal_temporal"):
            st = args.get("stride", (1, 1, 1))
            st_t = int(st) if isinstance(st, int) else int(st[0])
            if st_t == 1:
                k = args.get("kernel_size", (1, 1, 1))
                kt = int(k) if isinstance(k, int) else int(k[0])
                dil = args.get("dilation", (1, 1, 1))
                d_t = int(dil) if isinstance(dil, int) else int(dil[0])
                left_pad = d_t * (kt - 1)
                batch, in_ch, _, h_in, w_in = in_shapes["x"]
                return batch * in_ch * left_pad * h_in * w_in * dtype_size
        return 0

    return 0


def _is_builtin_spec(spec) -> bool:
    """True when ``spec`` comes from HNDL's built-in operator catalog (eager or inspection)."""
    if spec is None:
        return False
    module = getattr(spec, "module", None)
    if module is None or getattr(module, "_subgraph_plan", None) is not None:
        return False
    return getattr(module, "__module__", "").startswith("hndl.operators.")


def _add_linear_params(
    params: dict[str, tuple[int, ...]], prefix: str, din: int, dout: int, bias: bool
) -> None:
    params[f"{prefix}weight"] = (dout, din)
    if bias:
        params[f"{prefix}bias"] = (dout,)


def _static_node_state(
    alias: str,
    args: Mapping[str, Any],
    in_shapes: dict[str, tuple[int, ...]],
    out_shapes: dict[str, tuple[int, ...]],
) -> tuple[dict[str, tuple[int, ...]], dict[str, tuple[tuple[int, ...], str]]] | None:
    """Return exact ``(params, persistent_buffers)`` shapes for flat built-in ops without torch.

    Returns ``None`` when the operator uses parametrizations (e.g. ``spectral_norm``) or is not
    covered statically, signaling ``_tied_parameter_counts`` to fall back to meta-device ``torch``.
    """
    params: dict[str, tuple[int, ...]] = {}
    buffers: dict[str, tuple[tuple[int, ...], str]] = {}

    if alias == "linear":
        if args.get("spectral_norm", False):
            return None
        din = in_shapes["x"][-1]
        dout = int(args.get("out_features") or out_shapes["out"][-1])
        _add_linear_params(params, "", din, dout, bool(args.get("bias", True)))
        return params, buffers

    if alias == "embedding":
        num_emb = int(args["num_embeddings"])
        emb_dim = int(args.get("dim") or out_shapes["out"][-1])
        params["weight"] = (num_emb, emb_dim)
        return params, buffers

    if alias in ("conv", "conv2d"):
        if args.get("spectral_norm", False):
            return None
        cin = in_shapes["x"][1]
        cout = int(args.get("out_channels") or out_shapes["out"][1])
        k = args.get("kernel_size", 1)
        kh, kw = (k, k) if isinstance(k, int) else (int(k[0]), int(k[1]))
        groups = int(args.get("groups", 1))
        params["weight"] = (cout, cin // groups, kh, kw)
        if args.get("bias", True):
            params["bias"] = (cout,)
        return params, buffers

    if alias == "conv1d":
        if args.get("spectral_norm", False):
            return None
        channels_last = bool(args.get("channels_last", False))
        cin = in_shapes["x"][-1] if channels_last else in_shapes["x"][1]
        cout = int(args.get("out_channels") or (out_shapes["out"][-1] if channels_last else out_shapes["out"][1]))
        k = int(args.get("kernel_size", 1))
        groups = int(args.get("groups", 1))
        params["weight"] = (cout, cin // groups, k)
        if args.get("bias", True):
            params["bias"] = (cout,)
        return params, buffers

    if alias in ("deconv", "deconv2d", "conv_transpose2d"):
        if args.get("spectral_norm", False):
            return None
        cin = in_shapes["x"][1]
        cout = int(args.get("out_channels") or out_shapes["out"][1])
        k = args.get("kernel_size", 1)
        kh, kw = (k, k) if isinstance(k, int) else (int(k[0]), int(k[1]))
        groups = int(args.get("groups", 1))
        params["weight"] = (cin, cout // groups, kh, kw)
        if args.get("bias", True):
            params["bias"] = (cout,)
        return params, buffers

    if alias in ("deconv1d", "conv_transpose1d"):
        if args.get("spectral_norm", False):
            return None
        channels_last = bool(args.get("channels_last", False))
        cin = in_shapes["x"][-1] if channels_last else in_shapes["x"][1]
        cout = int(args.get("out_channels") or (out_shapes["out"][-1] if channels_last else out_shapes["out"][1]))
        k = int(args.get("kernel_size", 1))
        groups = int(args.get("groups", 1))
        params["weight"] = (cin, cout // groups, k)
        if args.get("bias", True):
            params["bias"] = (cout,)
        return params, buffers

    if alias == "conv3d":
        if args.get("spectral_norm", False):
            return None
        cin = in_shapes["x"][1]
        cout = int(args.get("out_channels") or out_shapes["out"][1])
        k = args.get("kernel_size", (1, 1, 1))
        if isinstance(k, int):
            kt = kh = kw = k
        elif len(k) == 1:
            kt = kh = kw = int(k[0])
        else:
            kt, kh, kw = int(k[0]), int(k[1]), int(k[2])
        groups = int(args.get("groups", 1))
        params["weight"] = (cout, cin // groups, kt, kh, kw)
        if args.get("bias", True):
            params["bias"] = (cout,)
        return params, buffers

    if alias in ("deconv3d", "conv_transpose3d"):
        if args.get("spectral_norm", False):
            return None
        cin = in_shapes["x"][1]
        cout = int(args.get("out_channels") or out_shapes["out"][1])
        k = args.get("kernel_size", (1, 1, 1))
        if isinstance(k, int):
            kt = kh = kw = k
        elif len(k) == 1:
            kt = kh = kw = int(k[0])
        else:
            kt, kh, kw = int(k[0]), int(k[1]), int(k[2])
        groups = int(args.get("groups", 1))
        params["weight"] = (cin, cout // groups, kt, kh, kw)
        if args.get("bias", True):
            params["bias"] = (cout,)
        return params, buffers

    if alias == "rms_norm":
        if args.get("affine", True):
            dim = in_shapes["x"][1] if args.get("channel_first", False) else in_shapes["x"][-1]
            params["weight"] = (dim,)
        return params, buffers

    if alias == "layer_norm":
        dim = in_shapes["x"][-1]
        if args.get("affine", True):
            params["weight"] = (dim,)
            if args.get("bias", True):
                params["bias"] = (dim,)
        return params, buffers

    if alias == "group_norm":
        c = in_shapes["x"][1]
        if args.get("affine", True):
            params["weight"] = (c,)
            params["bias"] = (c,)
        return params, buffers

    if alias == "batch_norm":
        c = in_shapes["x"][1]
        if args.get("affine", True):
            params["weight"] = (c,)
            params["bias"] = (c,)
        if args.get("track_running_stats", True):
            buffers["running_mean"] = ((c,), "float")
            buffers["running_var"] = ((c,), "float")
            buffers["num_batches_tracked"] = ((), "int64")
        return params, buffers

    if alias == "instance_norm":
        c = in_shapes["x"][1]
        if args.get("affine", False):
            params["weight"] = (c,)
            params["bias"] = (c,)
        return params, buffers

    if alias == "adaln_zero":
        d = in_shapes["x"][-1]
        d_cond = in_shapes["cond"][-1]
        dim_mult = 3 if args.get("gate", True) else 2
        _add_linear_params(params, "modulation.", d_cond, dim_mult * d, True)
        return params, buffers

    if alias == "grn":
        c = in_shapes["x"][1]
        params["gamma"] = (1, c, 1, 1)
        params["beta"] = (1, c, 1, 1)
        return params, buffers

    if alias == "dy_tanh":
        dim = int(args.get("dim") or in_shapes["x"][-1])
        params["alpha"] = ()
        if args.get("learn_shift", False):
            params["shift"] = ()
        if args.get("affine", True):
            params["gamma"] = (dim,)
            params["beta"] = (dim,)
        return params, buffers

    if alias == "snake":
        c = int(args.get("channels") or args.get("dim") or 0)
        if c <= 0:
            x_shape = in_shapes["x"]
            c = x_shape[1] if len(x_shape) == 4 else x_shape[-1]
        params["alpha"] = (c,)
        return params, buffers

    if alias == "learned_scale":
        if args.get("per_channel", False):
            x_s = in_shapes["x"]
            axis = 1 if len(x_s) >= 4 else len(x_s) - 1
            params["gamma"] = tuple(width if i == axis else 1 for i, width in enumerate(x_s))
        else:
            params["gamma"] = (1,)
        return params, buffers

    if alias == "parameter":
        shape = tuple(int(d) for d in (args.get("shape") or out_shapes["out"][1:]))
        params["weight"] = (1, *shape)
        return params, buffers

    if alias == "cls_token":
        params["token"] = (1, 1, in_shapes["x"][-1])
        return params, buffers

    if alias == "pos_embed":
        max_len = int(args.get("max_len") or in_shapes["x"][1])
        params["weight"] = (max_len, in_shapes["x"][-1])
        return params, buffers

    if alias == "hopfield":
        params["stored"] = (int(args.get("patterns", 1)), in_shapes["x"][-1])
        return params, buffers

    if alias == "query_merge":
        params["query"] = (in_shapes["x0"][-1],)
        return params, buffers

    if alias == "quantize":
        if str(args.get("mode", "bsq")) == "vq":
            params["codebooks"] = (int(args.get("stages", 1)), int(args.get("num_codes", 256)), in_shapes["x"][-1])
        return params, buffers

    if alias == "log_linear_scan":
        return params, buffers

    if alias == "mesa_scan":
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (in_shapes["q"][2] // heads))
        params["lambda_raw"] = (heads, head_dim)
        return params, buffers

    if alias == "rope":
        mode = str(args.get("mode", "axial"))
        if mode == "axial":
            return params, buffers
        x_s = in_shapes["x"]
        heads = int(args.get("heads", 1))
        head_dim = x_s[3] if len(x_s) == 4 else (x_s[2] // heads)
        partial = float(args.get("partial_rotary_factor", 1.0))
        rotary_dim = head_dim if partial == 1.0 else int(head_dim * partial + 1e-9)
        if "coords" in in_shapes:
            coord_dim = in_shapes["coords"][2]
        elif args.get("grid_shape"):
            coord_dim = len(args["grid_shape"])
        elif tuple(args.get("spatial_shape", (0, 0))) != (0, 0):
            coord_dim = 2
        else:
            coord_dim = 1
        if mode == "mixed":
            params["freqs"] = (heads, rotary_dim // 2, coord_dim)
            return params, buffers
        block_size = int(args.get("block_size", 2))
        num_blocks = rotary_dim // block_size
        params["skew_bases"] = (heads, num_blocks, block_size, block_size)
        if mode == "commuting_ld":
            params["axis_scales"] = (heads, num_blocks, coord_dim)
        return params, buffers

    if alias == "patch_embed":
        cin = in_shapes["x"][1]
        cout = out_shapes["out"][-1]
        p = args.get("patch_size", 16)
        ph, pw = (p, p) if isinstance(p, int) else (int(p[0]), int(p[1]))
        params["proj.weight"] = (cout, cin, ph, pw)
        params["proj.bias"] = (cout,)
        return params, buffers

    if alias == "feed_forward":
        din = in_shapes["x"][-1]
        hidden = int(args.get("hidden") or args.get("hidden_features") or (din * args.get("expansion", 4)))
        dout = int(args.get("out_features") or din)
        bias = bool(args.get("bias", True))
        _add_linear_params(params, "up.", din, hidden, bias)
        _add_linear_params(params, "down.", hidden, dout, bias)
        return params, buffers

    if alias == "swiglu":
        din = in_shapes["x"][-1]
        hidden = int(args.get("hidden") or args.get("hidden_features") or (din * args.get("expansion", 4)))
        dout = int(args.get("out_features") or din)
        bias = bool(args.get("bias", False))
        _add_linear_params(params, "gate.", din, hidden, bias)
        _add_linear_params(params, "up.", din, hidden, bias)
        _add_linear_params(params, "down.", hidden, dout, bias)
        return params, buffers

    if alias == "attention":
        d = in_shapes["x"][-1]
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (d // heads))
        kv_heads = int(args.get("kv_heads", 0) or heads)
        bias = bool(args.get("bias", True))
        qkv_bias = bias and bool(args.get("qkv_bias", True))
        out_bias = bias and bool(args.get("out_bias", True))
        q_dim = heads * head_dim
        kv_dim = kv_heads * head_dim
        if args.get("relative_position_bias", False):
            sh = args.get("spatial_shape", (0, 0))
            h, w = (sh, sh) if isinstance(sh, int) else (int(sh[0]), int(sh[1]))
            params["relative_position_bias_table"] = ((2 * h - 1) * (2 * w - 1), heads)
        _add_linear_params(params, "q_proj.", d, q_dim, qkv_bias)
        _add_linear_params(params, "k_proj.", d, kv_dim, qkv_bias)
        _add_linear_params(params, "v_proj.", d, kv_dim, qkv_bias)
        _add_linear_params(params, "o_proj.", q_dim, d, out_bias)
        output_gate = str(args.get("output_gate", "none"))
        if output_gate == "head":
            _add_linear_params(params, "gate_proj.", d, heads, qkv_bias)
        elif output_gate == "elementwise":
            _add_linear_params(params, "gate_proj.", d, q_dim, qkv_bias)
        if str(args.get("qk_norm", "none")) == "rms_norm":
            params["q_norm.weight"] = (head_dim,)
            params["k_norm.weight"] = (head_dim,)
        if args.get("attention_sinks", False):
            params["sinks"] = (heads,)
        return params, buffers

    if alias == "sdpa":
        if args.get("attention_sinks", False):
            params["sinks"] = (int(args["heads"]),)
        return params, buffers

    if alias == "linear_attention":
        d = in_shapes["x"][-1]
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (d // heads))
        kv_heads = int(args.get("kv_heads", 0) or heads)
        qkv_bias = bool(args.get("qkv_bias", False))
        out_bias = bool(args.get("out_bias", True))
        q_dim = heads * head_dim
        kv_dim = kv_heads * head_dim
        _add_linear_params(params, "q_proj.", d, q_dim, qkv_bias)
        _add_linear_params(params, "k_proj.", d, kv_dim, qkv_bias)
        _add_linear_params(params, "v_proj.", d, kv_dim, qkv_bias)
        _add_linear_params(params, "o_proj.", q_dim, d, out_bias)
        return params, buffers

    if alias == "masked_attention":
        d = in_shapes["x"][-1]
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (d // heads))
        kv_heads = int(args.get("kv_heads", 0) or heads)
        bias = bool(args.get("bias", True))
        q_dim = heads * head_dim
        kv_dim = kv_heads * head_dim
        _add_linear_params(params, "q_proj.", d, q_dim, bias)
        _add_linear_params(params, "k_proj.", d, kv_dim, bias)
        _add_linear_params(params, "v_proj.", d, kv_dim, bias)
        _add_linear_params(params, "o_proj.", q_dim, d, bias)
        qk_norm = str(args.get("qk_norm", "none"))
        if qk_norm == "rms_norm":
            params["q_norm.weight"] = (head_dim,)
            params["k_norm.weight"] = (head_dim,)
        elif qk_norm == "layer_norm":
            params["q_norm.weight"] = (head_dim,)
            params["q_norm.bias"] = (head_dim,)
            params["k_norm.weight"] = (head_dim,)
            params["k_norm.bias"] = (head_dim,)
        return params, buffers

    if alias == "cross_attention":
        d = in_shapes["x"][-1]
        d_cross = in_shapes["context"][-1]
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (d // heads))
        kv_heads = int(args.get("kv_heads", 0) or heads)
        bias = bool(args.get("bias", True))
        qkv_bias = bias and bool(args.get("qkv_bias", True))
        out_bias = bias and bool(args.get("out_bias", True))
        q_dim = heads * head_dim
        kv_dim = kv_heads * head_dim
        _add_linear_params(params, "q_proj.", d, q_dim, qkv_bias)
        _add_linear_params(params, "k_proj.", d_cross, kv_dim, qkv_bias)
        _add_linear_params(params, "v_proj.", d_cross, kv_dim, qkv_bias)
        _add_linear_params(params, "o_proj.", q_dim, d, out_bias)
        if str(args.get("qk_norm", "none")) == "rms_norm":
            params["q_norm.weight"] = (head_dim,)
            params["k_norm.weight"] = (head_dim,)
        return params, buffers

    if alias == "transformer_block":
        d = in_shapes["x"][-1]
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (d // heads))
        kv_heads = int(args.get("kv_heads", 0) or heads)
        bias = bool(args.get("bias", True))
        qkv_bias = bias and bool(args.get("qkv_bias", True))
        out_bias = bias and bool(args.get("out_bias", True))
        norm = str(args.get("norm") or args.get("norm_kind", "layer_norm"))
        ffn_kind = str(args.get("ffn_kind", "mlp"))
        mlp_ratio = int(args.get("mlp_ratio", 4))
        hidden_dim = int(args.get("hidden") or args.get("hidden_dim", 0) or (d * mlp_ratio))
        if args.get("layer_scale", False):
            params["gamma1"] = (d,)
            params["gamma2"] = (d,)
        norm_names = ("norm1", "norm2", "norm1_post", "norm2_post") if args.get("sandwich_norm", False) else ("norm1", "norm2")
        for nm in norm_names:
            params[f"{nm}.weight"] = (d,)
            if norm != "rms_norm" and bias:
                params[f"{nm}.bias"] = (d,)
        q_dim = heads * head_dim
        kv_dim = kv_heads * head_dim
        _add_linear_params(params, "attn.q_proj.", d, q_dim, qkv_bias)
        _add_linear_params(params, "attn.k_proj.", d, kv_dim, qkv_bias)
        _add_linear_params(params, "attn.v_proj.", d, kv_dim, qkv_bias)
        _add_linear_params(params, "attn.o_proj.", q_dim, d, out_bias)
        if str(args.get("qk_norm", "none")) == "rms_norm":
            params["attn.q_norm.weight"] = (head_dim,)
            params["attn.k_norm.weight"] = (head_dim,)
        if ffn_kind == "swiglu":
            _add_linear_params(params, "ffn.gate.", d, hidden_dim, bias)
            _add_linear_params(params, "ffn.up.", d, hidden_dim, bias)
            _add_linear_params(params, "ffn.down.", hidden_dim, d, bias)
        else:
            _add_linear_params(params, "ffn.up.", d, hidden_dim, bias)
            _add_linear_params(params, "ffn.down.", hidden_dim, d, bias)
        return params, buffers

    if alias == "moe":
        d = in_shapes["x"][-1]
        experts = int(args["experts"])
        hidden = int(args["hidden"])
        expert_kind = str(args.get("expert_kind", "mlp"))
        bias = bool(args.get("bias", True))
        params["router.weight"] = (experts, d)
        for idx in range(experts):
            pfx = f"experts.{idx}."
            if expert_kind == "swiglu":
                _add_linear_params(params, f"{pfx}gate.", d, hidden, bias)
                _add_linear_params(params, f"{pfx}up.", d, hidden, bias)
                _add_linear_params(params, f"{pfx}down.", hidden, d, bias)
            else:
                _add_linear_params(params, f"{pfx}up.", d, hidden, bias)
                _add_linear_params(params, f"{pfx}down.", hidden, d, bias)
        return params, buffers

    return None


def _submodule_prefixes(
    params: Mapping[str, Any], buffers: Mapping[str, Any]
) -> set[str]:
    prefixes: set[str] = set()
    for name in (*params.keys(), *buffers.keys()):
        parts = name.split(".")
        for i in range(1, len(parts)):
            prefixes.add(".".join(parts[:i]))
    return prefixes


def _apply_static_ties(
    node,
    cur_params: dict[str, tuple[tuple[str, str], tuple[int, ...], str]],
    cur_bufs: dict[str, tuple[tuple[str, str], tuple[int, ...], str]],
    cur_submods: set[str],
    node_params: Mapping[str, dict[str, tuple[tuple[str, str], tuple[int, ...], str]]],
    node_bufs: Mapping[str, dict[str, tuple[tuple[str, str], tuple[int, ...], str]]],
    node_submods: Mapping[str, set[str]],
) -> bool:
    for target_p, source_ref in node.parameter_ties.items():
        if "." not in source_ref:
            return False
        source_node_id, source_p = source_ref.split(".", 1)
        if source_node_id not in node_params:
            return False
        src_params = node_params[source_node_id]
        src_bufs = node_bufs[source_node_id]
        src_submods = node_submods[source_node_id]

        if target_p == "*" or target_p.endswith(".*"):
            if source_p != "*" and not source_p.endswith(".*"):
                return False
            target_prefix = "" if target_p == "*" else target_p[:-1]
            source_prefix = "" if source_p == "*" else source_p[:-1]
            if target_prefix and target_prefix[:-1] not in cur_submods:
                return False
            if source_prefix and source_prefix[:-1] not in src_submods:
                return False
            t_params = {
                name[len(target_prefix):]: (name, entry)
                for name, entry in cur_params.items()
                if target_prefix == "" or name.startswith(target_prefix)
            }
            s_params = {
                name[len(source_prefix):]: (name, entry)
                for name, entry in src_params.items()
                if source_prefix == "" or name.startswith(source_prefix)
            }
            t_bufs = {
                name[len(target_prefix):]: (name, entry)
                for name, entry in cur_bufs.items()
                if target_prefix == "" or name.startswith(target_prefix)
            }
            s_bufs = {
                name[len(source_prefix):]: (name, entry)
                for name, entry in src_bufs.items()
                if source_prefix == "" or name.startswith(source_prefix)
            }
            if set(t_params) != set(s_params) or set(t_bufs) != set(s_bufs):
                return False
            for t_map, s_map, dst in ((t_params, s_params, cur_params), (t_bufs, s_bufs, cur_bufs)):
                for rel, (t_full, (_, t_shape, t_dtype)) in t_map.items():
                    _, s_entry = s_map[rel]
                    _, s_shape, s_dtype = s_entry
                    if s_shape != t_shape or s_dtype != t_dtype:
                        return False
                    dst[t_full] = s_entry
            continue

        if target_p in cur_params and source_p in src_params:
            _, t_shape, t_dtype = cur_params[target_p]
            s_entry = src_params[source_p]
            _, s_shape, s_dtype = s_entry
            if s_shape != t_shape or s_dtype != t_dtype:
                return False
            cur_params[target_p] = s_entry
        elif target_p in cur_bufs and source_p in src_bufs:
            _, t_shape, t_dtype = cur_bufs[target_p]
            s_entry = src_bufs[source_p]
            _, s_shape, s_dtype = s_entry
            if s_shape != t_shape or s_dtype != t_dtype:
                return False
            cur_bufs[target_p] = s_entry
        else:
            return False
    return True


def _static_plan_state(
    sub_plan: ResolvedPlan,
    registry: Registry,
    seq_lens: Mapping[str, int],
    *,
    scope_prefix: str = "",
) -> tuple[
    dict[str, tuple[tuple[str, str], tuple[int, ...], str]],
    dict[str, tuple[tuple[str, str], tuple[int, ...], str]],
] | None:
    """Resolve static parameter/buffer maps for a body plan with GraphModule key layout."""
    sub_specs = {n.id: (None if n.op in STRUCTURED_OPS else registry.by_identity(n.op)) for n in sub_plan.nodes}
    node_params: dict[str, dict[str, tuple[tuple[str, str], tuple[int, ...], str]]] = {}
    node_bufs: dict[str, dict[str, tuple[tuple[str, str], tuple[int, ...], str]]] = {}
    node_submods: dict[str, set[str]] = {}
    all_params: dict[str, tuple[tuple[str, str], tuple[int, ...], str]] = {}
    all_bufs: dict[str, tuple[tuple[str, str], tuple[int, ...], str]] = {}

    for sub in sub_plan.nodes:
        sub_scope = f"{scope_prefix}{sub.id}/"
        if sub.op in (GRAD_BLOCK_OP, JVP_BLOCK_OP):
            inner = _static_plan_state(sub.body, registry, seq_lens, scope_prefix=f"{sub_scope}fn/")
            if inner is None:
                return None
            inner_p, inner_b = inner
            cur_params = {f"fn.{k}": v for k, v in inner_p.items()}
            cur_bufs = {f"fn.{k}": v for k, v in inner_b.items()}
        elif sub.op in STRUCTURED_OPS:
            return None
        else:
            spec = sub_specs[sub.id]
            if not _is_builtin_spec(spec):
                return None
            if sub.op in _ALWAYS_STATELESS_OPS:
                raw_params, raw_bufs = {}, {}
            else:
                ins = {p: _resolve_shape(s, 1, seq_lens) for p, s in sub.input_shapes.items()}
                outs = {p: _resolve_shape(s, 1, seq_lens) for p, s in sub.output_shapes.items()}
                state = _static_node_state(spec.alias, sub.args, ins, outs)
                if state is None:
                    return None
                raw_params, raw_bufs = state
            cur_params = {name: ((sub_scope, name), shape, "float") for name, shape in raw_params.items()}
            cur_bufs = {name: ((sub_scope, f"buf:{name}"), shape, dt) for name, (shape, dt) in raw_bufs.items()}
        cur_submods = _submodule_prefixes(cur_params, cur_bufs)
        if sub.parameter_ties:
            if not _apply_static_ties(sub, cur_params, cur_bufs, cur_submods, node_params, node_bufs, node_submods):
                return None
        node_params[sub.id] = cur_params
        node_bufs[sub.id] = cur_bufs
        node_submods[sub.id] = cur_submods
        for k, v in cur_params.items():
            all_params[f"nodes.n_{sub.id}.{k}"] = v
        for k, v in cur_bufs.items():
            all_bufs[f"nodes.n_{sub.id}.{k}"] = v
    return all_params, all_bufs


def _conditional_param_prefixes(
    sub_plan: ResolvedPlan,
    registry: Registry,
    *,
    prefix: str = "",
) -> tuple[str, ...]:
    """Return parameter-name prefixes inside ``sub_plan`` whose weights are conditionally routed."""
    prefixes: list[str] = []
    for sub in sub_plan.nodes:
        node_pfx = f"{prefix}nodes.n_{sub.id}."
        if sub.op == MOE_BLOCK_OP:
            if int(sub.args["top_k"]) < int(sub.args["experts"]):
                prefixes.append(f"{node_pfx}experts.")
            elif sub.body is not None:
                for idx in range(int(sub.args["experts"])):
                    prefixes.extend(_conditional_param_prefixes(sub.body, registry, prefix=f"{node_pfx}experts.{idx}."))
        elif sub.op == ROUTE_BLOCK_OP:
            if sub.branches and len(sub.branches) > 1:
                prefixes.append(f"{node_pfx}branches.")
            elif sub.branches:
                prefixes.extend(_conditional_param_prefixes(sub.branches[0], registry, prefix=f"{node_pfx}branches.0."))
        elif sub.op in (GRAD_BLOCK_OP, JVP_BLOCK_OP) and sub.body is not None:
            prefixes.extend(_conditional_param_prefixes(sub.body, registry, prefix=f"{node_pfx}fn."))
        elif sub.op == LOOP_OP and sub.body is not None:
            prefixes.extend(_conditional_param_prefixes(sub.body, registry, prefix=f"{node_pfx}body."))
        elif sub.op == TTT_BLOCK_OP and sub.body is not None:
            prefixes.extend(_conditional_param_prefixes(sub.body, registry, prefix=f"{node_pfx}memory."))
        elif sub.op == FLOW_BLOCK_OP and sub.body is not None:
            prefixes.extend(_conditional_param_prefixes(sub.body, registry, prefix=f"{node_pfx}conditioner."))
        elif sub.op not in STRUCTURED_OPS:
            spec = registry.by_identity(sub.op)
            if spec.alias == "moe" and int(sub.args["top_k"]) < int(sub.args["experts"]):
                prefixes.append(f"{node_pfx}experts.")
    return tuple(prefixes)


def _try_static_tied_parameter_counts(
    plan, registry, specs, involved: set[str], seq_lens: Mapping[str, int]
) -> tuple[dict[str, int], int, int] | None:
    """Resolve ties analytically for built-in flat ops and grad_block without importing ``torch``.

    Returns ``None`` on any custom op, unsupported structured op, or invalid tie so the
    caller can fall back to the authoritative meta-device ``hndl.torch`` probe.
    """
    node_params: dict[str, dict[str, tuple[tuple[str, str], tuple[int, ...], str]]] = {}
    node_bufs: dict[str, dict[str, tuple[tuple[str, str], tuple[int, ...], str]]] = {}
    node_submods: dict[str, set[str]] = {}
    counts: dict[str, int] = {}
    seen: set[tuple[str, str]] = set()
    always_active: set[tuple[str, str]] = set()
    shared = 0
    shared_active = 0

    for node in plan.nodes:
        if node.id not in involved or node.op == LOOP_OP:
            continue
        spec = specs[node.id]
        if node.op in (GRAD_BLOCK_OP, JVP_BLOCK_OP):
            inner = _static_plan_state(node.body, registry, seq_lens, scope_prefix=f"{node.id}/fn/")
            if inner is None:
                return None
            inner_p, inner_b = inner
            cur_params = {f"fn.{k}": v for k, v in inner_p.items()}
            cur_bufs = {f"fn.{k}": v for k, v in inner_b.items()}
        elif node.op in STRUCTURED_OPS:
            return None
        else:
            if not _is_builtin_spec(spec):
                return None
            ins = {p: _resolve_shape(s, 1, seq_lens) for p, s in node.input_shapes.items()}
            outs = {p: _resolve_shape(s, 1, seq_lens) for p, s in node.output_shapes.items()}
            state = _static_node_state(spec.alias, node.args, ins, outs)
            if state is None:
                return None
            raw_params, raw_bufs = state
            cur_params = {
                name: ((node.id, name), shape, "float") for name, shape in raw_params.items()
            }
            cur_bufs = {
                name: ((node.id, f"buf:{name}"), shape, dtype_tag) for name, (shape, dtype_tag) in raw_bufs.items()
            }
        cur_submods = _submodule_prefixes(cur_params, cur_bufs)

        if not _apply_static_ties(node, cur_params, cur_bufs, cur_submods, node_params, node_bufs, node_submods):
            return None

        node_params[node.id] = cur_params
        node_bufs[node.id] = cur_bufs
        node_submods[node.id] = cur_submods

        # Mirror nn.Module.named_parameters(remove_duplicate=True) semantics within each node.
        cond_prefixes = (
            _conditional_param_prefixes(node.body, registry, prefix="fn.")
            if node.op in (GRAD_BLOCK_OP, JVP_BLOCK_OP) and node.body is not None
            else ()
        )
        local_seen: set[tuple[str, str]] = set()
        node_total = 0
        for name, (pid, shape, _) in cur_params.items():
            if pid in local_seen:
                continue
            local_seen.add(pid)
            numel = math.prod(shape)
            node_total += numel
            if pid in seen:
                shared += numel
            seen.add(pid)
            if spec is not None and spec.alias == "moe" and name.startswith("experts.") and node.args["top_k"] < node.args["experts"]:
                continue
            if cond_prefixes and name.startswith(cond_prefixes):
                continue
            if pid in always_active:
                shared_active += numel
            always_active.add(pid)
        counts[node.id] = node_total

    return counts, shared, shared_active


def _tied_parameter_counts(plan, registry, specs, seq_lens: Mapping[str, int] | None = None):
    """Probe just the connected tie participants, sharing metadata-only parameters."""
    involved = set()
    for node in plan.nodes:
        if node.parameter_ties:
            involved.add(node.id)
            involved.update(ref.split(".", 1)[0] for ref in node.parameter_ties.values())
    if not involved:
        return {}, 0, 0

    static = _try_static_tied_parameter_counts(plan, registry, specs, involved, seq_lens or {})
    if static is not None:
        return static

    from .torch import (DTYPES, FlowBlockModule, GradBlockModule, JVPBlockModule, MoEBlockModule, RouteBlockModule,
                        TTTBlockModule, construct, _tie_parameters)

    counts = {}
    layers = {}
    seen, always_active = set(), set()
    shared, shared_active = 0, 0
    with registry.activated():
        for node in plan.nodes:
            if node.id not in involved or node.op == LOOP_OP:
                continue
            spec = specs[node.id]
            if node.op == MOE_BLOCK_OP:
                layer = MoEBlockModule(node, device="meta", registry=registry, _allow_meta=True)
            elif node.op == ROUTE_BLOCK_OP:
                layer = RouteBlockModule(node, device="meta", registry=registry, _allow_meta=True)
            elif node.op == TTT_BLOCK_OP:
                layer = TTTBlockModule(node, device="meta", registry=registry, _allow_meta=True)
            elif node.op == FLOW_BLOCK_OP:
                layer = FlowBlockModule(node, device="meta", registry=registry, _allow_meta=True)
            elif node.op == GRAD_BLOCK_OP:
                layer = GradBlockModule(node, device="meta", registry=registry, _allow_meta=True)
            elif node.op == JVP_BLOCK_OP:
                layer = JVPBlockModule(node, device="meta", registry=registry, _allow_meta=True)
            else:
                layer = construct(spec, node, "meta", DTYPES[plan.dtype])
            _tie_parameters(layer, node, layers, compute_dtype=DTYPES[plan.dtype])
            layers["n_" + node.id] = layer
            parameters = dict(layer.named_parameters())
            counts[node.id] = sum(p.numel() for p in parameters.values())
            cond_prefixes = (
                _conditional_param_prefixes(node.body, registry, prefix="fn.")
                if node.op in (GRAD_BLOCK_OP, JVP_BLOCK_OP) and node.body is not None
                else ()
            )
            for name, p in parameters.items():
                if p in seen:
                    shared += p.numel()
                seen.add(p)
                # A routed expert or branch can be inactive at one site and active at
                # another. Only subtract duplicates guaranteed to participate.
                if (
                    (node.op == MOE_BLOCK_OP or (spec is not None and spec.alias == "moe"))
                    and name.startswith("experts.")
                    and node.args["top_k"] < node.args["experts"]
                ):
                    continue
                if (
                    node.op == ROUTE_BLOCK_OP
                    and name.startswith("branches.")
                    and len(node.branches) > 1
                ):
                    continue
                if cond_prefixes and name.startswith(cond_prefixes):
                    continue
                if p in always_active:
                    shared_active += p.numel()
                always_active.add(p)
    return counts, shared, shared_active


def profile_plan(
    plan: ResolvedPlan,
    batch_size: int = 1,
    sequence_lengths: Mapping[str, int] | None = None,
    *,
    cache_capacity: int | None = None,
    absorbed_mla: bool | Collection[str] = False,
    loop_steps: int | Mapping[str, int] | None = None,
    _resolved_loop_steps: Mapping[str, int] | None = None,
    _prefix: str = "",
) -> PlanProfile:
    """Profile a plan at a given inference cache capacity, MLA mode, and loop steps."""
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if cache_capacity is not None and (type(cache_capacity) is not int or cache_capacity <= 0):
        raise ValueError("cache_capacity must be a positive integer")
    seq_lens = sequence_lengths or {}
    registry = plan.registry or Registry.builtins()
    specs = {node.id: (None if node.op in STRUCTURED_OPS else registry.by_identity(node.op)) for node in plan.nodes}
    dtypes = _propagate_dtypes(plan, plan.nodes, specs)
    mla = {node.id for node in plan.nodes if specs[node.id] is not None and specs[node.id].alias == "latent_attention"}
    if isinstance(absorbed_mla, bool):
        absorbed = mla if absorbed_mla else set()
    elif isinstance(absorbed_mla, Collection) and not isinstance(absorbed_mla, str):
        absorbed = set(absorbed_mla)
        if not absorbed <= mla:
            raise ValueError("absorbed_mla must name latent_attention nodes in the plan")
    else:
        raise ValueError("absorbed_mla must be a boolean or a collection of latent_attention node IDs")
    loop_step_map = (
        dict(_resolved_loop_steps) if _resolved_loop_steps is not None else _resolve_loop_steps(_collect_loop_defaults(plan), loop_steps)
    )

    counts, shared, shared_active = _tied_parameter_counts(plan, registry, specs, seq_lens)
    public = {entry["ref"] for entry in plan.outputs.values()}
    last_consumer = {ref: i for i, node in enumerate(plan.nodes) for ref in node.inputs.values()}
    ref_bytes = {
        f"input:{name}": math.prod(_resolve_shape(entry["shape"], batch_size, seq_lens)) * DTYPE_SIZES[entry["dtype"]]
        for name, entry in plan.inputs.items()
    }
    live = peak = sum(ref_bytes.values())
    profiles = []
    applied_total = 0
    reusable = 0
    for i, node in enumerate(plan.nodes):
        ins = {p: _resolve_shape(s, batch_size, seq_lens) for p, s in node.input_shapes.items()}
        outs = {p: _resolve_shape(s, batch_size, seq_lens) for p, s in node.output_shapes.items()}
        if node.op == LOOP_OP:
            alias = "loop"
            steps = loop_step_map[_prefix + node.id]
            body_prof = profile_plan(
                node.body,
                batch_size=ins[node.args["state_ports"][0]][0],
                sequence_lengths=seq_lens,
                cache_capacity=cache_capacity,
                absorbed_mla=absorbed_mla if isinstance(absorbed_mla, bool) else False,
                _resolved_loop_steps=loop_step_map,
                _prefix=_prefix + node.id + "/",
            )
            total = body_prof.total_parameters
            active = body_prof.active_parameters
            applied_total += steps * (body_prof.applied_parameters if body_prof.applied_parameters is not None else active)
            flops = steps * body_prof.forward_flops
            kv_mode = node.args.get("kv_mode", "per_iteration")
            state = steps * body_prof.kv_cache_bytes
            if kv_mode == "reuse_first":
                # Only self-attention reads the shared store. A nested reuse
                # scope owns its state and shadows any enclosing store.
                state -= (steps - 1) * body_prof._reusable_kv_bytes
            else:
                reusable += steps * body_prof._reusable_kv_bytes
            peak = max(peak, live + body_prof.peak_activation_bytes)
        elif node.op == MOE_BLOCK_OP:
            alias = "moe_block"
            num_experts = int(node.args["experts"])
            top_k = int(node.args["top_k"])
            granularity = str(node.args["granularity"])
            router_bias = bool(node.args.get("router_bias", False))
            x_shape = ins["x"]
            rdim = moe_block_router_dim(x_shape, granularity)
            router_params = rdim * num_experts + (num_experts if router_bias else 0)
            routed_items = math.prod(x_shape[:-1]) if granularity == "token" else x_shape[0]
            body_prof = profile_plan(
                node.body,
                batch_size=routed_items,
                sequence_lengths=seq_lens,
                cache_capacity=cache_capacity,
                absorbed_mla=absorbed_mla if isinstance(absorbed_mla, bool) else False,
                _resolved_loop_steps=loop_step_map,
                _prefix=_prefix + node.id + "/",
            )
            total = router_params + num_experts * body_prof.total_parameters
            active = router_params + top_k * body_prof.active_parameters
            if node.id in counts:
                inactive = total - active
                total = counts[node.id]
                active = max(0, total - inactive)
            body_applied = body_prof.applied_parameters if body_prof.applied_parameters is not None else body_prof.active_parameters
            applied_total += router_params + top_k * body_applied
            router_flops = 2 * routed_items * rdim * num_experts
            flops = router_flops + top_k * body_prof.forward_flops
            state = num_experts * body_prof.kv_cache_bytes
            if top_k == num_experts:
                reusable += num_experts * body_prof._reusable_kv_bytes
            peak = max(peak, live + body_prof.peak_activation_bytes)
        elif node.op == ROUTE_BLOCK_OP:
            alias = "route_block"
            granularity = str(node.args["granularity"])
            x_shape = ins["x"]
            routed_items = math.prod(x_shape[:-1]) if granularity == "token" else x_shape[0]
            num_branches = len(node.branches)
            branch_profs = [
                profile_plan(
                    branch,
                    batch_size=routed_items,
                    sequence_lengths=seq_lens,
                    cache_capacity=cache_capacity,
                    absorbed_mla=absorbed_mla if isinstance(absorbed_mla, bool) else False,
                    _resolved_loop_steps=loop_step_map,
                    _prefix=f"{_prefix}{node.id}/branches.{idx}/",
                )
                for idx, branch in enumerate(node.branches)
            ]
            # Total parameters sum all branches; active parameters and forward FLOPs
            # report expected per-item cost under balanced 1-of-M dispatch (mean across branches).
            total = sum(bp.total_parameters for bp in branch_profs)
            active = round(sum(bp.active_parameters for bp in branch_profs) / num_branches)
            if node.id in counts:
                inactive = total - active
                total = counts[node.id]
                active = max(0, total - inactive)
            applied_branches = [
                bp.applied_parameters if bp.applied_parameters is not None else bp.active_parameters
                for bp in branch_profs
            ]
            applied_total += round(sum(applied_branches) / num_branches)
            flops = round(sum(bp.forward_flops for bp in branch_profs) / num_branches)
            state = sum(bp.kv_cache_bytes for bp in branch_profs)
            if num_branches == 1:
                reusable += branch_profs[0]._reusable_kv_bytes
            peak = max(peak, live + max(bp.peak_activation_bytes for bp in branch_profs))
        elif node.op == TTT_BLOCK_OP:
            alias = "ttt_block"
            q_shape = ins["q"]
            b_size, seq_len = q_shape[0], q_shape[1]
            body_prof = profile_plan(
                node.body,
                batch_size=b_size * seq_len,
                sequence_lengths=seq_lens,
                cache_capacity=cache_capacity,
                absorbed_mla=absorbed_mla if isinstance(absorbed_mla, bool) else False,
                _resolved_loop_steps=loop_step_map,
                _prefix=_prefix + node.id + "/",
            )
            total = body_prof.total_parameters
            active = body_prof.active_parameters
            if node.id in counts:
                inactive = total - active
                total = counts[node.id]
                active = max(0, total - inactive)
            body_applied = body_prof.applied_parameters if body_prof.applied_parameters is not None else body_prof.active_parameters
            applied_total += body_applied
            # Chunk read (1x) + inner forward & backward (2x) ~= 3x memory subgraph FLOPs.
            flops = 3 * body_prof.forward_flops
            has_momentum = ("momentum" in node.inputs) or (float(node.args.get("default_momentum", 0.0)) > 0.0)
            state_copies = 2 if has_momentum else 1
            state = state_copies * b_size * body_prof.total_parameters * DTYPE_SIZES[plan.dtype]
            peak = max(peak, live + body_prof.peak_activation_bytes)
        elif node.op == FLOW_BLOCK_OP:
            alias = "flow_block"
            x_shape = ins["x"]
            body_prof = profile_plan(
                node.body,
                batch_size=x_shape[0],
                sequence_lengths=seq_lens,
                cache_capacity=cache_capacity,
                absorbed_mla=absorbed_mla if isinstance(absorbed_mla, bool) else False,
                _resolved_loop_steps=loop_step_map,
                _prefix=_prefix + node.id + "/",
            )
            total = body_prof.total_parameters
            active = body_prof.active_parameters
            if node.id in counts:
                inactive = total - active
                total = counts[node.id]
                active = max(0, total - inactive)
            body_applied = body_prof.applied_parameters if body_prof.applied_parameters is not None else body_prof.active_parameters
            applied_total += body_applied
            active_elems = x_shape[0] * max(0, x_shape[1] - 1) * x_shape[2]
            affine_flops_per_elem = 8 if node.args.get("scale_clamp") is not None else 5
            flops = body_prof.forward_flops + affine_flops_per_elem * active_elems
            state = body_prof.kv_cache_bytes
            peak = max(peak, live + body_prof.peak_activation_bytes)
        elif node.op == GRAD_BLOCK_OP:
            alias = "grad_block"
            x_shape = ins["x"]
            body_prof = profile_plan(
                node.body,
                batch_size=x_shape[0],
                sequence_lengths=seq_lens,
                cache_capacity=cache_capacity,
                absorbed_mla=absorbed_mla if isinstance(absorbed_mla, bool) else False,
                _resolved_loop_steps=loop_step_map,
                _prefix=_prefix + node.id + "/",
            )
            total = body_prof.total_parameters
            active = body_prof.active_parameters
            if node.id in counts:
                inactive = total - active
                total = counts[node.id]
                active = max(0, total - inactive)
            body_applied = body_prof.applied_parameters if body_prof.applied_parameters is not None else body_prof.active_parameters
            applied_total += body_applied
            flops = 3 * body_prof.forward_flops
            state = 0
            peak = max(peak, live + body_prof.peak_activation_bytes)
        elif node.op == JVP_BLOCK_OP:
            alias = "jvp_block"
            first_primal = jvp_primal_ports(int(node.args.get("num_primals", 1)))[0]
            x_shape = ins[first_primal]
            body_prof = profile_plan(
                node.body,
                batch_size=x_shape[0],
                sequence_lengths=seq_lens,
                cache_capacity=cache_capacity,
                absorbed_mla=absorbed_mla if isinstance(absorbed_mla, bool) else False,
                _resolved_loop_steps=loop_step_map,
                _prefix=_prefix + node.id + "/",
            )
            total = body_prof.total_parameters
            active = body_prof.active_parameters
            if node.id in counts:
                inactive = total - active
                total = counts[node.id]
                active = max(0, total - inactive)
            body_applied = body_prof.applied_parameters if body_prof.applied_parameters is not None else body_prof.active_parameters
            applied_total += body_applied
            flops = 3 * body_prof.forward_flops
            state = 0
            peak = max(peak, live + body_prof.peak_activation_bytes)
        else:
            spec = specs[node.id]
            alias = spec.alias
            if node.id in absorbed and node.args.get("bias", False):
                raise ValueError(f"absorbed_mla requires bias=False at {node.id!r}")
            sub_plan = getattr(getattr(spec, "module", None), "_subgraph_plan", None)
            if sub_plan is not None:
                sub_prof = profile_plan(
                    sub_plan,
                    batch_size=batch_size,
                    sequence_lengths=seq_lens,
                    cache_capacity=cache_capacity,
                    absorbed_mla=absorbed_mla if isinstance(absorbed_mla, bool) else False,
                )
                total = sub_prof.total_parameters
                active = sub_prof.active_parameters
                if node.id in counts:
                    inactive = total - active
                    total = counts[node.id]
                    active = max(0, total - inactive)
                applied_total += sub_prof.applied_parameters if sub_prof.applied_parameters is not None else active
                flops = sub_prof.forward_flops
                state = sub_prof.kv_cache_bytes
                reusable += sub_prof._reusable_kv_bytes
                peak = max(peak, live + sub_prof.peak_activation_bytes)
            else:
                total, active = _compute_node_parameters(alias, node.args, ins, outs)
                if node.id in counts:
                    # Meta construction also covers custom nodes used in a tie.
                    inactive = total - active
                    total = counts[node.id]
                    active = max(0, total - inactive)
                applied_total += active
                flops = _compute_node_flops(alias, node.args, ins, outs)
                state = _compute_kv_cache_bytes(alias, node.args, ins, DTYPE_SIZES[plan.dtype],
                                                cache_capacity, node.id in absorbed)
                if alias in ("attention", "transformer_block"):
                    reusable += state
        outputs = {}
        for port, shape in outs.items():
            ref = f"node:{node.id}/{port}"
            outputs[ref] = math.prod(shape) * DTYPE_SIZES[dtypes[ref]]
        output_bytes = sum(outputs.values())
        profiles.append(NodeProfile(node.id, alias, total, active, flops, output_bytes, state))

        ref_bytes.update(outputs)
        live += output_bytes
        peak = max(live, peak)
        for ref in set(node.inputs.values()) | outputs.keys():
            if last_consumer.get(ref, i) == i and ref not in public:
                live -= ref_bytes.pop(ref)

    total = sum(p.total_parameters for p in profiles) - shared
    active = min(total, sum(p.active_parameters for p in profiles) - shared_active)
    has_loops = _has_loop(plan.nodes)
    applied = max(active, applied_total) if (has_loops or shared > 0) else active
    return PlanProfile(
        total_parameters=total,
        active_parameters=active,
        forward_flops=sum(p.forward_flops for p in profiles),
        peak_activation_bytes=peak,
        kv_cache_bytes=sum(p.kv_cache_bytes for p in profiles),
        nodes=tuple(profiles),
        _by_id={p.id: p for p in profiles},
        cache_capacity=cache_capacity,
        absorbed_mla_nodes=tuple(sorted(absorbed)),
        applied_parameters=applied,
        _reusable_kv_bytes=reusable,
    )
