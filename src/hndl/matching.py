"""Deterministic, torch-free name-then-structure IR weight matching for HNDL plans."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Mapping
from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Any

from .types import moe_block_router_dim

if TYPE_CHECKING:
    from .types import ResolvedNode, ResolvedPlan

__all__ = [
    "NodeMatch",
    "PlanAlignment",
    "align_plans",
]

# Built-in operator identities that never register parameters or persistent buffers
# under any argument configuration. Unknown/custom/subgraph ops are treated as
# stateful so they always participate in alignment.
_ALWAYS_STATELESS_OPS: frozenset[str] = frozenset({
    "adaptive_avg_pool2d@1",
    "adaptive_norm@1",
    "add@1",
    "avg_pool2d@1",
    "birkhoff_mix@1",
    "block_sparse_attention@1",
    "boundary_pack@1",
    "broadcast_add@1",
    "broadcast_div@1",
    "broadcast_mul@1",
    "broadcast_sub@1",
    "cast@1",
    "chunk@1",
    "clamp@1",
    "concat@1",
    "constant@1",
    "cumsum@1",
    "delta_scan@1",
    "dropout@1",
    "einsum@1",
    "elu@1",
    "ema_scan@1",
    "erf@1",
    "flatten@1",
    "flip@1",
    "floor@1",
    "fold_batch@1",
    "gather_axis@1",
    "gather_token@1",
    "gelu@1",
    "global_avg_pool@1",
    "grid_sample@1",
    "haar_dwt@1",
    "haar_idwt@1",
    "hadamard@1",
    "hardswish@1",
    "identity@1",
    "irfft@1",
    "l2_norm@1",
    "leaky_relu@1",
    "log@1",
    "log_linear_scan@1",
    "matmul@1",
    "max_pool2d@1",
    "mean@1",
    "mish@1",
    "mul@1",
    "ngram_hash@1",
    "pad@1",
    "patch_fold@1",
    "patch_unfold@1",
    "permute@1",
    "pixel_shuffle@1",
    "pixel_unshuffle@1",
    "pool_tokens@1",
    "quick_gelu@1",
    "relu@1",
    "repeat@1",
    "reshape@1",
    "rfft@1",
    "scale@1",
    "shift@1",
    "sigmoid@1",
    "silu@1",
    "sinkhorn@1",
    "slice@1",
    "softmax@1",
    "softplus@1",
    "split@1",
    "sqrt@1",
    "stack@1",
    "stochastic_depth@1",
    "stop_grad@1",
    "sub@1",
    "sum@1",
    "tanh@1",
    "token_scatter@1",
    "token_select@1",
    "transpose@1",
    "unfold_batch@1",
    "upsample@1",
    "where@1",
    "zeros_like@1",
})

_RE_AUTO_ID = re.compile(r"^n[0-9]+$")
_RE_SCOPED_AUTO_ID = re.compile(r"^.+_n[0-9]+$")
_AMBIGUITY_EPS = 1e-6
_MAX_ANCHORS_PER_DIR = 8


def _json_plain(value: Any) -> Any:
    """Recursively convert mappings/tuples into plain JSON-serializable objects."""
    if isinstance(value, Mapping):
        return {str(k): _json_plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_plain(item) for item in value]
    return value


@dataclass(frozen=True)
class NodeMatch:
    """One matched source-to-target node pair produced by :func:`align_plans`."""

    source_node: str
    target_node: str
    tier: int
    score: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_node": self.source_node,
            "target_node": self.target_node,
            "tier": int(self.tier),
            "score": float(self.score),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PlanAlignment:
    """Full alignment result between a source :class:`ResolvedPlan` and a target plan."""

    matches: tuple[NodeMatch, ...]
    unmatched_target: tuple[str, ...]
    unmatched_source: tuple[str, ...]
    ambiguous: tuple[dict[str, Any], ...]
    semantic_identical: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "matches": [m.to_dict() for m in self.matches],
            "unmatched_target": list(self.unmatched_target),
            "unmatched_source": list(self.unmatched_source),
            "ambiguous": [_json_plain(entry) for entry in self.ambiguous],
            "semantic_identical": bool(self.semantic_identical),
        }

    def target_to_source(self) -> dict[str, NodeMatch]:
        return {m.target_node: m for m in self.matches}


def _is_stateful_node(node: ResolvedNode) -> bool:
    """Whether ``node`` holds parameters or persistent buffers."""
    op = node.op
    if op in _ALWAYS_STATELESS_OPS:
        return False
    if op in ("group_norm@1", "layer_norm@1", "rms_norm@1"):
        return bool(node.args.get("affine", True))
    if op == "instance_norm@1":
        return bool(node.args.get("affine", False))
    if op == "batch_norm@1":
        return bool(node.args.get("affine", True) or node.args.get("track_running_stats", True))
    if op == "rope@1":
        return str(node.args.get("mode", "axial")) != "axial"
    if op == "quantize@1":
        return str(node.args.get("mode", "bsq")) == "vq"
    if op == "sdpa@1":
        return bool(node.args.get("attention_sinks", False))
    if op in ("grad_block@1", "jvp_block@1"):
        return any(_is_stateful_node(n) for n in node.body.nodes) if node.body is not None else False
    return True


def _non_batch_shapes(shapes: Mapping[str, tuple[int | str, ...]]) -> tuple[tuple[str, tuple[int | str, ...]], ...]:
    return tuple((port, tuple(shape[1:])) for port, shape in sorted(shapes.items()))


def _param_shape_signature(node: ResolvedNode) -> tuple[Any, ...]:
    """Canonical hashable signature of weight/buffer-shaping dimensions for ``node``.

    Two nodes with the same operator and equal signature have compatible core
    parameter shapes (while allowing optional additive parameters such as
    ``bias=False -> True`` so partial-node transfers succeed cleanly).
    """
    op = node.op
    args = node.args
    in_s = node.input_shapes
    out_s = node.output_shapes

    if op == "linear@1":
        in_f = args.get("in_features") or in_s["x"][-1]
        out_f = args.get("out_features") or out_s["out"][-1]
        return (op, int(in_f), int(out_f))

    if op in ("conv2d@1", "conv_transpose2d@1"):
        cin = int(in_s["x"][1])
        cout = int(out_s["out"][1])
        k = args.get("kernel_size", (1, 1))
        k_pair = (int(k), int(k)) if isinstance(k, int) else (int(k[0]), int(k[1]))
        groups = int(args.get("groups", 1))
        return (op, cin, cout, k_pair, groups)

    if op in ("conv1d@1", "conv_transpose1d@1"):
        cl = bool(args.get("channels_last", False))
        cin = int(in_s["x"][-1] if cl else in_s["x"][1])
        cout = int(out_s["out"][-1] if cl else out_s["out"][1])
        k = int(args.get("kernel_size", 1))
        groups = int(args.get("groups", 1))
        return (op, cin, cout, k, groups)

    if op in ("conv3d@1", "deconv3d@1", "conv_transpose3d@1"):
        cin = int(in_s["x"][1])
        cout = int(out_s["out"][1])
        k = args.get("kernel_size", (1, 1, 1))
        if isinstance(k, int):
            k_triple = (int(k), int(k), int(k))
        elif len(k) == 1:
            k_triple = (int(k[0]), int(k[0]), int(k[0]))
        else:
            k_triple = (int(k[0]), int(k[1]), int(k[2]))
        groups = int(args.get("groups", 1))
        return (op, cin, cout, k_triple, groups)

    if op == "embedding@1":
        num_emb = int(args["num_embeddings"])
        dim = int(args.get("dim") or out_s["out"][-1])
        return (op, num_emb, dim)

    if op == "int_remap@1":
        return (op, int(args["vocab_size"]), int(args["target_size"]))

    if op == "pos_embed@1":
        max_len = int(args.get("max_len") or in_s["x"][1])
        dim = int(in_s["x"][-1])
        return (op, max_len, dim)

    if op == "parameter@1":
        shape = tuple(int(d) for d in (args.get("shape") or out_s["out"][1:]))
        return (op, shape)

    if op == "rope@1":
        mode = str(args.get("mode", "axial"))
        x_s = in_s["x"]
        heads = int(args.get("heads", 1))
        head_dim = int(x_s[3]) if len(x_s) == 4 else (int(x_s[2]) // heads)
        partial = float(args.get("partial_rotary_factor", 1.0))
        rotary_dim = head_dim if partial == 1.0 else int(head_dim * partial + 1e-9)
        if "coords" in in_s:
            coord_dim = int(in_s["coords"][2])
        elif args.get("grid_shape"):
            coord_dim = len(args["grid_shape"])
        elif tuple(args.get("spatial_shape", (0, 0))) != (0, 0):
            coord_dim = 2
        else:
            coord_dim = 1
        block_size = int(args.get("block_size", 2))
        return (op, mode, heads, rotary_dim, coord_dim, block_size)

    if op == "cls_token@1":
        return (op, int(in_s["x"][-1]))

    if op == "query_merge@1":
        return (op, int(in_s["x0"][-1]))

    if op == "quantize@1":
        mode = str(args.get("mode", "bsq"))
        d = int(in_s["x"][-1])
        if mode == "vq":
            return (op, mode, int(args.get("stages", 1)), int(args.get("num_codes", 256)), d)
        return (op, mode, d)

    if op == "rms_norm@1":
        if bool(args.get("channel_first", False)):
            return (op, int(in_s["x"][1]), True)
        return (op, int(in_s["x"][-1]))

    if op == "layer_norm@1":
        return (op, int(in_s["x"][-1]))

    if op in ("group_norm@1", "batch_norm@1", "instance_norm@1", "grn@1"):
        return (op, int(in_s["x"][1]))

    if op == "dynamic_tanh@1":
        dim = int(args.get("dim") or in_s["x"][-1])
        return (op, dim)

    if op == "snake@1":
        c = int(args.get("channels") or args.get("dim") or 0)
        if c <= 0:
            x_s = in_s["x"]
            c = int(x_s[1] if len(x_s) == 4 else x_s[-1])
        return (op, c)

    if op == "learned_scale@1":
        per_ch = bool(args.get("per_channel", False))
        if per_ch:
            x = in_s["x"]
            axis = 1 if len(x) >= 4 else len(x) - 1
            shape = tuple(int(w) if i == axis else 1 for i, w in enumerate(x))
            return (op, True, shape)
        return (op, False, (1,))

    if op == "hopfield@1":
        return (op, int(args.get("patterns", 1)), int(in_s["x"][-1]))

    if op == "product_key_experts@1":
        d = int(in_s["x"][-1])
        subkeys = int(args["subkeys"])
        heads = int(args.get("heads", 4))
        key_dim = int(args.get("key_dim", 32))
        query_norm = str(args.get("query_norm", "layer_norm"))
        return (op, d, subkeys, heads, key_dim, query_norm)

    if op == "spatial_attention@1":
        return (op, int(in_s["x"][1]), int(args.get("reduction", 8)))

    if op == "adaln_zero@1":
        return (op, int(in_s["x"][-1]), int(in_s["cond"][-1]), bool(args.get("gate", True)))

    if op in ("feed_forward@1", "swiglu@1"):
        din = int(in_s["x"][-1])
        hidden = int(args.get("hidden") or args.get("hidden_features") or (din * args.get("expansion", 4)))
        dout = int(args.get("out_features") or out_s["out"][-1])
        return (op, din, hidden, dout)

    if op == "sdpa@1":
        return (op, int(args["heads"]), bool(args.get("attention_sinks", False)))

    if op in ("attention@1", "masked_attention@1"):
        d = int(in_s["x"][-1])
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (d // heads))
        kv_heads = int(args.get("kv_heads", 0) or heads)
        output_gate = str(args.get("output_gate", "none"))
        attention_sinks = bool(args.get("attention_sinks", False))
        # Even when the table sizes match, changing the grid changes the
        # relative offset represented by each row.
        sig: tuple[Any, ...] = (op, d, heads, head_dim, kv_heads)
        if args.get("relative_position_bias"):
            sig = (*sig, tuple(args["spatial_shape"]))
        if output_gate != "none":
            sig = (*sig, output_gate)
        if attention_sinks:
            sig = (*sig, ("sinks", True))
        return sig

    if op == "linear_attention@1":
        d = int(in_s["x"][-1])
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (d // heads))
        kv_heads = int(args.get("kv_heads", 0) or heads)
        return (op, d, heads, head_dim, kv_heads)

    if op == "mesa_scan@1":
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (int(in_s["q"][2]) // heads))
        return (op, heads, head_dim)

    if op == "ark_attention@1":
        d = int(in_s["x"][-1])
        heads = int(args["heads"])
        kv_heads = int(args.get("kv_heads", 0) or heads)
        head_dim = int(args.get("head_dim", 0) or (d // heads))
        v_head_dim = int(args.get("v_head_dim", 0) or head_dim)
        lora_rank = int(args.get("lora_rank", 32))
        return (op, d, heads, kv_heads, head_dim, v_head_dim, lora_rank)

    if op == "loop@1":
        body_sig = tuple((n.op, _param_shape_signature(n)) for n in node.body.nodes) if node.body is not None else ()
        return (
            op,
            tuple(args.get("state_ports", ())),
            tuple(args.get("const_ports", ())),
            args.get("step_input"),
            args.get("halt_port"),
            body_sig,
        )

    if op == "moe_block@1":
        x_s = in_s["x"]
        gran = str(args.get("granularity", "sample"))
        router_dim = moe_block_router_dim(x_s, gran)
        experts = int(args["experts"])
        body_sig = tuple((n.op, _param_shape_signature(n)) for n in node.body.nodes) if node.body is not None else ()
        return (
            op,
            router_dim,
            experts,
            gran,
            tuple(args.get("const_ports", ())),
            body_sig,
        )

    if op == "route_block@1":
        gran = str(args.get("granularity", "token"))
        branch_sigs = tuple(
            tuple((n.op, _param_shape_signature(n)) for n in branch.nodes)
            for branch in (node.branches or ())
        )
        return (
            op,
            len(branch_sigs),
            gran,
            tuple(args.get("const_ports", ())),
            tuple(node.outputs),
            branch_sigs,
        )

    if op == "ttt_block@1":
        body_sig = tuple((n.op, _param_shape_signature(n)) for n in node.body.nodes) if node.body is not None else ()
        return (
            op,
            int(in_s["q"][-1]),
            int(in_s["v"][-1]),
            body_sig,
        )

    if op == "flow_block@1":
        body_sig = tuple((n.op, _param_shape_signature(n)) for n in node.body.nodes) if node.body is not None else ()
        return (
            op,
            bool(args.get("reverse", False)),
            args.get("scale_clamp"),
            tuple(args.get("const_ports", ())),
            tuple(node.body.outputs) if node.body is not None else (),
            body_sig,
        )

    if op == "grad_block@1":
        body_sig = tuple((n.op, _param_shape_signature(n)) for n in node.body.nodes) if node.body is not None else ()
        return (
            op,
            tuple(args.get("const_ports", ())),
            body_sig,
        )

    if op == "jvp_block@1":
        body_sig = tuple((n.op, _param_shape_signature(n)) for n in node.body.nodes) if node.body is not None else ()
        return (
            op,
            int(args.get("num_primals", 1)),
            tuple(args.get("const_ports", ())),
            body_sig,
        )

    if op == "cross_attention@1":
        d = int(in_s["x"][-1])
        d_ctx = int(in_s["context"][-1])
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (d // heads))
        kv_heads = int(args.get("kv_heads", 0) or heads)
        return (op, d, d_ctx, heads, head_dim, kv_heads)

    if op == "mmdit_attention@1":
        dx = int(in_s["x"][-1])
        dc = int(in_s["context"][-1])
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (dx // heads))
        return (op, dx, dc, heads, head_dim)

    if op == "latent_attention@1":
        d = int(in_s["x"][-1])
        heads = int(args["heads"])
        kv_lora = int(args["kv_lora_rank"])
        q_lora = int(args.get("q_lora_rank", 0))
        qk_nope = int(args.get("qk_nope_head_dim", 0) or (d // heads))
        qk_rope = int(args.get("qk_rope_head_dim", 0))
        v_hd = int(args.get("v_head_dim", 0) or qk_nope)
        return (op, d, heads, kv_lora, q_lora, qk_nope, qk_rope, v_hd)

    if op == "gated_delta_attention@1":
        d = int(in_s["x"][-1])
        heads = int(args["heads"])
        v_heads_arg = int(args.get("v_heads", 0))
        eff_v_heads = v_heads_arg if v_heads_arg > 0 else heads
        head_dim = int(args.get("head_dim", 0) or (d // eff_v_heads))
        conv_size = int(args.get("conv_size", 4))
        decay_kind = str(args.get("decay_kind", "channel"))
        gate_rank = int(args.get("gate_rank", 0) or max(head_dim, max(1, d // 16)))
        rule = str(args.get("rule", "delta"))
        use_dt_bias = bool(args.get("dt_bias", False))
        base = (op, d, heads, head_dim, conv_size, decay_kind, gate_rank)
        if rule == "delta" and eff_v_heads == heads and not use_dt_bias:
            return base
        if eff_v_heads == heads and not use_dt_bias:
            return (*base, rule)
        return (*base, rule, eff_v_heads, use_dt_bias)

    if op == "ssd@1":
        d_model = int(args.get("d_model", 0) or in_s["x"][-1])
        d_state = int(args.get("d_state", 64))
        d_conv = int(args.get("d_conv", 4))
        heads = int(args.get("heads", 8))
        head_dim = int(args.get("head_dim", 64))
        return (op, d_model, d_state, d_conv, heads, head_dim)

    if op == "mamba3@1":
        d_model = int(args.get("d_model", 0) or in_s["x"][-1])
        d_state = int(args.get("d_state", 16))
        expand = int(args.get("expand", 2))
        heads = int(args.get("heads", 4))
        head_dim = int(args.get("head_dim", 0) or ((expand * d_model) // heads))
        mimo_rank = int(args.get("mimo_rank", 1))
        rotary_state = bool(args.get("rotary_state", True))
        return (op, d_model, d_state, heads, head_dim, mimo_rank, rotary_state)

    if op == "moe@1":
        d = int(in_s["x"][-1])
        experts = int(args["experts"])
        hidden = int(args["hidden"])
        expert_kind = str(args.get("expert_kind", "mlp"))
        return (op, d, experts, hidden, expert_kind)

    if op == "transformer_block@1":
        d = int(in_s["x"][-1])
        heads = int(args["heads"])
        head_dim = int(args.get("head_dim", 0) or (d // heads))
        kv_heads = int(args.get("kv_heads", 0) or heads)
        norm = str(args.get("norm") or args.get("norm_kind", "layer_norm"))
        ffn_kind = str(args.get("ffn_kind", "mlp"))
        mlp_ratio = int(args.get("mlp_ratio", 4))
        hidden_dim = int(args.get("hidden") or args.get("hidden_dim", 0) or (d * mlp_ratio))
        return (op, d, heads, head_dim, kv_heads, hidden_dim, norm, ffn_kind)

    if op == "resblock@1":
        kind = str(args.get("kind", "basic"))
        in_ch = int(in_s["x"][1])
        out_ch = int(out_s["out"][1])
        norm = str(args.get("norm", "batch_norm"))
        ratio = int(args.get("bottleneck_ratio", 4)) if kind == "bottleneck" else 0
        return (op, kind, in_ch, out_ch, norm, ratio)

    if op == "patch_embed@1":
        cin = int(in_s["x"][1])
        cout = int(out_s["out"][-1])
        p = args.get("patch_size", 16)
        p_pair = (int(p), int(p)) if isinstance(p, int) else (int(p[0]), int(p[1]))
        return (op, cin, cout, p_pair)

    if op == "fourier_features@1":
        return (op, int(args["num_frequencies"]), int(in_s["x"][-1]), str(args.get("basis", "fourier")))

    if op == "sinusoidal_embed@1":
        features = int(args.get("features") or args.get("dim") or out_s["out"][-1])
        # Equal-sized persistent frequency buffers depend on the period.
        return (op, features, int(in_s["x"][-1]), float(args.get("max_period", 10000.0)))

    if op == "coordinate_grid@1":
        return (op, int(args["height"]), int(args["width"]))

    if op == "pretrained@1":
        return (
            op,
            str(args.get("provider", "")),
            str(args.get("component", "")),
            str(args.get("output", "features")),
            str(args.get("layer", "")),
            tuple(str(x) for x in args.get("layers", ())),
            str(args.get("readout", "")),
            _non_batch_shapes(in_s),
            _non_batch_shapes(out_s),
        )

    return (op, _non_batch_shapes(in_s), _non_batch_shapes(out_s))


def _hard_gate(u: ResolvedNode, v: ResolvedNode) -> bool:
    """Hard compatibility gate between source node ``u`` and target node ``v``."""
    if u.op != v.op:
        return False
    if u.op == "pretrained@1":
        if (
            u.args.get("provider", "") != v.args.get("provider", "")
            or u.args.get("readout", "") != v.args.get("readout", "")
            or u.args.get("layer", "") != v.args.get("layer", "")
            or tuple(u.args.get("layers", ())) != tuple(v.args.get("layers", ()))
            or u.args.get("component", "") != v.args.get("component", "")
            or u.args.get("output", "features") != v.args.get("output", "features")
        ):
            return False
    return _param_shape_signature(u) == _param_shape_signature(v)


def _is_explicit_node_id(node: ResolvedNode) -> bool:
    """Whether ``node.id`` was explicitly named (safe for Tier 1 exact-ID matching)."""
    source = node.source if isinstance(node.source, Mapping) else {}
    if "explicit_name" in source:
        return bool(source["explicit_name"])
    if _RE_AUTO_ID.match(node.id) or _RE_SCOPED_AUTO_ID.match(node.id):
        return False
    macros = source.get("macros")
    if macros:
        for call in macros:
            m_name = str(call.get("macro", ""))
            m_scope = call.get("scope")
            if not isinstance(m_scope, str) or re.fullmatch(rf"{re.escape(m_name)}_[0-9]+", m_scope):
                return False
    return True


def _macro_chain(node: ResolvedNode) -> tuple[tuple[str, str | None], ...]:
    """Macro/scope chain with global ``<macro>_<call_idx>`` counters stripped."""
    source = node.source if isinstance(node.source, Mapping) else {}
    macros = source.get("macros")
    if macros:
        chain: list[tuple[str, str | None]] = []
        for call in macros:
            m_name = str(call.get("macro", ""))
            m_scope = call.get("scope")
            if isinstance(m_scope, str):
                if re.fullmatch(rf"{re.escape(m_name)}_[0-9]+", m_scope):
                    m_scope = None
            else:
                m_scope = None
            chain.append((m_name, m_scope))
        return tuple(chain)
    match = re.fullmatch(r"(.+)_n[0-9]+", node.id)
    if match is not None:
        return (("__scope__", match.group(1)),)
    return ()


def _iter_pos(node: ResolvedNode) -> tuple[int, ...]:
    """Loop iteration indices, dropping upper bounds so growing ``range(N)`` preserves prefix."""
    source = node.source if isinstance(node.source, Mapping) else {}
    iterations = source.get("iterations")
    if not iterations:
        return ()
    return tuple(int(level[0]) for level in iterations)


def _legacy_macro_body_indices(plan: ResolvedPlan) -> dict[str, int]:
    """Reconstruct per-macro-call body indices for saved plans without ``macro_body_index``."""
    counts: dict[Any, int] = {}
    indices: dict[str, int] = {}
    for node in plan.nodes:
        source = node.source if isinstance(node.source, Mapping) else {}
        macros = source.get("macros")
        if not macros:
            continue
        if "macro_body_index" in source and source["macro_body_index"] is not None:
            indices[node.id] = int(source["macro_body_index"])
            continue
        # Every macro invocation has a unique scope sequence in source["macros"].
        frame_key = tuple(
            (call.get("macro"), call.get("scope"), call.get("line"), call.get("column"))
            for call in macros
        )
        idx = counts.get(frame_key, 0)
        counts[frame_key] = idx + 1
        indices[node.id] = idx
    return indices


def _local_id(node: ResolvedNode, body_indices: Mapping[str, int]) -> Any:
    """Canonical local identity within a macro, loop, or scope."""
    source = node.source if isinstance(node.source, Mapping) else {}
    local_name = source.get("local_name")
    if isinstance(local_name, str) and local_name:
        return ("name", local_name)
    macros = source.get("macros")
    if macros:
        prefix = "_".join(str(call["scope"]) for call in macros if call.get("scope")) + "_"
        if prefix != "_" and node.id.startswith(prefix):
            tail = node.id[len(prefix):]
            if tail and not _RE_AUTO_ID.match(tail):
                return ("name", tail)
        body_idx = source.get("macro_body_index")
        if body_idx is None:
            body_idx = body_indices.get(node.id)
        if body_idx is not None:
            return ("body", int(body_idx), node.op)
        return None
    iters = source.get("iterations")
    if iters and not _RE_AUTO_ID.match(node.id) and not _RE_SCOPED_AUTO_ID.match(node.id):
        suffix = "_".join(str(level[0]) for level in iters)
        if node.id.endswith(f"_{suffix}") and len(node.id) > len(suffix) + 1:
            return ("name", node.id[: -(len(suffix) + 1)])
        if node.id.endswith(suffix) and len(node.id) > len(suffix):
            return ("name", node.id[: -len(suffix)])
    return None


def _canonical_tier2_key(
    node: ResolvedNode,
    body_indices: Mapping[str, int],
    sig: tuple[Any, ...],
) -> tuple[Any, ...] | None:
    """Build the Tier 2 canonical key, or ``None`` for bare top-level auto-named nodes."""
    m_chain = _macro_chain(node)
    i_pos = _iter_pos(node)
    l_id = _local_id(node, body_indices)
    if not m_chain and not i_pos and l_id is None:
        return None
    return (m_chain, i_pos, l_id, node.op, sig)


class _PlanDAG:
    """Topological graph view of a :class:`ResolvedPlan` for Tier 3 structural scoring."""

    def __init__(self, plan: ResolvedPlan) -> None:
        self.plan = plan
        self.node_by_id: dict[str, ResolvedNode] = {n.id: n for n in plan.nodes}
        self.topo_index: dict[str, int] = {n.id: i for i, n in enumerate(plan.nodes)}
        self.parents: dict[str, list[str]] = {}
        self.children: dict[str, list[str]] = {}

        for name in plan.inputs:
            v = f"input:{name}"
            self.parents[v] = []
            self.children[v] = []
        for node in plan.nodes:
            self.parents[node.id] = []
            self.children[node.id] = []
        for name in plan.outputs:
            v = f"output:{name}"
            self.parents[v] = []
            self.children[v] = []

        def add_edge(src: str, dst: str) -> None:
            if src not in self.children:
                self.children[src] = []
                self.parents.setdefault(src, [])
            if dst not in self.parents:
                self.parents[dst] = []
                self.children.setdefault(dst, [])
            if src not in self.parents[dst]:
                self.parents[dst].append(src)
            if dst not in self.children[src]:
                self.children[src].append(dst)

        for node in plan.nodes:
            for ref in node.inputs.values():
                if ref.startswith("input:"):
                    add_edge(ref, node.id)
                elif ref.startswith("node:"):
                    src_id = ref[5:].split("/", 1)[0]
                    add_edge(src_id, node.id)

        for name, entry in plan.outputs.items():
            ref = entry["ref"]
            dst = f"output:{name}"
            if ref.startswith("input:"):
                add_edge(ref, dst)
            elif ref.startswith("node:"):
                src_id = ref[5:].split("/", 1)[0]
                add_edge(src_id, dst)

        # Longest-path DAG depth (invariant to prepending/appending parallel branches)
        self.dag_depth: dict[str, int] = {f"input:{name}": 0 for name in plan.inputs}
        for node in plan.nodes:
            self.dag_depth[node.id] = 1 + max((self.dag_depth.get(p, 0) for p in self.parents[node.id]), default=0)
        max_depth = max((self.dag_depth[n.id] for n in plan.nodes), default=1)
        denom = max(1, max_depth - 1)
        self.norm_depth: dict[str, float] = {
            n.id: (self.dag_depth[n.id] - 1) / denom for n in plan.nodes
        }

        # 0-hop structural labels for Weisfeiler-Lehman neighborhoods
        self.l0: dict[str, Any] = {}
        for name, entry in plan.inputs.items():
            self.l0[f"input:{name}"] = ("INPUT", name, tuple(entry["shape"][1:]))
        for name, entry in plan.outputs.items():
            self.l0[f"output:{name}"] = ("OUTPUT", name, tuple(entry["shape"][1:]))
        for node in plan.nodes:
            self.l0[node.id] = (
                node.op,
                _non_batch_shapes(node.input_shapes),
                _non_batch_shapes(node.output_shapes),
            )

        # Combined 1-hop + 2-hop upstream/downstream WL neighborhood multiset
        self.wl_neighborhood: dict[str, Counter[Any]] = {}
        for node in plan.nodes:
            nid = node.id
            bag: Counter[Any] = Counter()
            for p in self.parents[nid]:
                lp = self.l0[p]
                bag[("up1", lp)] += 1
                for gp in self.parents[p]:
                    bag[("up2", lp, self.l0[gp])] += 1
            for c in self.children[nid]:
                lc = self.l0[c]
                bag[("down1", lc)] += 1
                for gc in self.children[c]:
                    bag[("down2", lc, self.l0[gc])] += 1
            self.wl_neighborhood[nid] = bag

    def vertex_op(self, v: str) -> str:
        node = self.node_by_id.get(v)
        if node is not None:
            return node.op
        return v

    def anchor_coordinates(
        self,
        vertex: str,
        anchor_map: Mapping[str, str],
        *,
        backward: bool,
    ) -> dict[str, tuple[int, tuple[str, ...]]]:
        """Shortest directed distance & deterministic op-chain to nearest anchors."""
        neighbors = self.parents if backward else self.children
        visited: dict[str, tuple[int, tuple[str, ...]]] = {vertex: (0, ())}
        queue: deque[str] = deque([vertex])
        found: dict[str, tuple[int, tuple[str, ...]]] = {}

        while queue:
            curr = queue.popleft()
            dist, chain = visited[curr]
            for nxt in neighbors.get(curr, ()):
                ndist = dist + 1
                # Intermediate ops along path strictly between vertex and anchor
                next_chain = chain if curr == vertex else (
                    (self.vertex_op(curr),) + chain if backward else chain + (self.vertex_op(curr),)
                )
                prev = visited.get(nxt)
                if prev is None:
                    visited[nxt] = (ndist, next_chain)
                    queue.append(nxt)
                elif prev[0] == ndist and next_chain < prev[1]:
                    visited[nxt] = (ndist, next_chain)
                if nxt in anchor_map:
                    label = anchor_map[nxt]
                    existing = found.get(label)
                    if existing is None or (ndist, next_chain) < existing:
                        found[label] = (ndist, next_chain)

        if len(found) > _MAX_ANCHORS_PER_DIR:
            nearest = sorted(found.items(), key=lambda item: (item[1][0], item[0]))[:_MAX_ANCHORS_PER_DIR]
            return dict(nearest)
        return found


def _multiset_jaccard(c1: Counter[Any], c2: Counter[Any]) -> float:
    if not c1 and not c2:
        return 1.0
    if not c1 or not c2:
        return 0.0
    inter = sum((c1 & c2).values())
    union = sum((c1 | c2).values())
    return inter / union if union > 0 else 0.0


def _anchor_similarity(
    anc_u: Mapping[str, tuple[int, tuple[str, ...]]],
    desc_u: Mapping[str, tuple[int, tuple[str, ...]]],
    anc_v: Mapping[str, tuple[int, tuple[str, ...]]],
    desc_v: Mapping[str, tuple[int, tuple[str, ...]]],
) -> float:
    """Proximity-weighted anchor-relative DAG coordinate similarity in [0, 1]."""
    num = 0.0
    den = 0.0
    for tag, map_u, map_v in (("anc", anc_u, anc_v), ("desc", desc_u, desc_v)):
        keys = set(map_u) | set(map_v)
        for label in keys:
            in_u = label in map_u
            in_v = label in map_v
            if in_u and in_v:
                d1, chain1 = map_u[label]
                d2, chain2 = map_v[label]
                w = 1.0 / min(d1, d2)
                dist_sim = 1.0 / (1.0 + abs(d1 - d2))
                if chain1 == chain2:
                    chain_sim = 1.0
                else:
                    c1 = Counter(chain1)
                    c1[(tag, label)] += 1
                    c2 = Counter(chain2)
                    c2[(tag, label)] += 1
                    chain_sim = _multiset_jaccard(c1, c2)
                num += w * (0.65 * dist_sim + 0.35 * chain_sim)
                den += w
            else:
                d = map_u[label][0] if in_u else map_v[label][0]
                den += 1.0 / d
    return (num / den) if den > 0.0 else 0.5


def _context_similarity(
    u: ResolvedNode,
    v: ResolvedNode,
    u_body: Mapping[str, int],
    v_body: Mapping[str, int],
) -> float:
    """Macro/loop/binding/args context similarity in [0, 1]."""
    # 1. Macro + scope + local identity (0.35)
    mc_u = _macro_chain(u)
    mc_v = _macro_chain(v)
    if not mc_u and not mc_v:
        macro_sim = 1.0
    elif not mc_u or not mc_v:
        macro_sim = 0.0
    else:
        if mc_u == mc_v:
            chain_sim = 1.0
        else:
            names_u = Counter(m for m, _ in mc_u)
            names_v = Counter(m for m, _ in mc_v)
            chain_sim = 0.6 * _multiset_jaccard(names_u, names_v)
        loc_u = _local_id(u, u_body)
        loc_v = _local_id(v, v_body)
        if loc_u is not None and loc_u == loc_v:
            loc_sim = 1.0
        elif loc_u is None and loc_v is None:
            loc_sim = 0.5
        else:
            loc_sim = 0.0
        macro_sim = 0.65 * chain_sim + 0.35 * loc_sim

    # 2. Loop iteration position (0.25)
    iter_u = _iter_pos(u)
    iter_v = _iter_pos(v)
    if not iter_u and not iter_v:
        iter_sim = 1.0
    elif not iter_u or not iter_v:
        iter_sim = 0.0
    elif iter_u == iter_v:
        iter_sim = 1.0
    elif len(iter_u) == len(iter_v):
        iter_sim = 1.0 / (1.0 + sum(abs(a - b) for a, b in zip(iter_u, iter_v)))
    else:
        iter_sim = 0.25 / (1.0 + abs(len(iter_u) - len(iter_v)))

    # 3. Binding variable name (0.15)
    src_u = u.source if isinstance(u.source, Mapping) else {}
    src_v = v.source if isinstance(v.source, Mapping) else {}
    bind_u = src_u.get("binding")
    bind_v = src_v.get("binding")
    if bind_u is None and bind_v is None:
        bind_sim = 1.0
    elif bind_u == bind_v:
        bind_sim = 1.0
    else:
        bind_sim = 0.0

    # 4. Operator args overlap (0.25)
    all_keys = set(u.args.keys()) | set(v.args.keys())
    if not all_keys:
        args_sim = 1.0
    else:
        same = sum(1 for k in all_keys if k in u.args and k in v.args and u.args[k] == v.args[k])
        args_sim = same / len(all_keys)

    return 0.35 * macro_sim + 0.25 * iter_sim + 0.15 * bind_sim + 0.25 * args_sim


def _iter_diff(u: ResolvedNode, v: ResolvedNode) -> int:
    iu = _iter_pos(u)
    iv = _iter_pos(v)
    if iu == iv:
        return 0
    if len(iu) == len(iv):
        return sum(abs(a - b) for a, b in zip(iu, iv))
    return 1000 + abs(len(iu) - len(iv)) * 100 + sum(iu) + sum(iv)


def _hungarian_max_weight(weights: list[list[int]]) -> list[tuple[int, int]]:
    """Exact maximum-weight bipartite matching via 1-indexed Hungarian algorithm (pure Python)."""
    n = len(weights)
    if n == 0:
        return []
    max_w = max(max(row) for row in weights)
    cost = [[max_w - w for w in row] for row in weights]
    inf = (max_w + 1) * (n + 2)

    u = [0] * (n + 1)
    v = [0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            row = cost[i0 - 1]
            u_i0 = u[i0]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row[j - 1] - u_i0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs = [(p[j] - 1, j - 1) for j in range(1, n + 1) if p[j] > 0]
    pairs.sort()
    return pairs


def align_plans(
    source_plan: ResolvedPlan,
    target_plan: ResolvedPlan,
    *,
    min_similarity: float = 0.45,
    strict_ambiguous: bool = False,
) -> PlanAlignment:
    """Align stateful nodes of ``source_plan`` to ``target_plan`` using a 4-tier IR matcher.

    Tiers:
        - **Tier 0**: Exact ``semantic_digest`` fast-path.
        - **Tier 1**: Exact explicit ``node.id`` match (defers auto-generated IDs).
        - **Tier 2**: Unique canonical macro/loop/scope key match.
        - **Tier 3**: Structural DAG similarity + exact-integer Hungarian maximum-weight
          bipartite matching with deterministic tie-breaking and an ambiguity guard.
    """
    if not (0.0 <= min_similarity <= 1.0):
        raise ValueError(f"min_similarity must be in [0.0, 1.0], got {min_similarity!r}")

    source_nodes = [n for n in source_plan.nodes if _is_stateful_node(n)]
    target_nodes = [n for n in target_plan.nodes if _is_stateful_node(n)]

    # Tier 0: Semantic digest fast-path
    if source_plan.semantic_digest == target_plan.semantic_digest:
        matches = tuple(
            NodeMatch(
                source_node=node.id,
                target_node=node.id,
                tier=0,
                score=1.0,
                reason="semantic_digest identical",
            )
            for node in target_nodes
        )
        return PlanAlignment(
            matches=matches,
            unmatched_target=(),
            unmatched_source=(),
            ambiguous=(),
            semantic_identical=True,
        )

    matched_by_target: dict[str, NodeMatch] = {}
    matched_sources: set[str] = set()
    matched_targets: set[str] = set()

    source_by_id = {n.id: n for n in source_nodes}
    src_sigs = {n.id: _param_shape_signature(n) for n in source_nodes}
    tgt_sigs = {n.id: _param_shape_signature(n) for n in target_nodes}

    # Tier 1: Exact explicit node.id match (passing hard gate)
    for t_node in target_nodes:
        s_node = source_by_id.get(t_node.id)
        if s_node is None:
            continue
        if not (_is_explicit_node_id(s_node) and _is_explicit_node_id(t_node)):
            continue
        if not _hard_gate(s_node, t_node):
            continue
        matched_by_target[t_node.id] = NodeMatch(
            source_node=s_node.id,
            target_node=t_node.id,
            tier=1,
            score=1.0,
            reason="explicit node id",
        )
        matched_sources.add(s_node.id)
        matched_targets.add(t_node.id)

    # Tier 2: Canonical macro/loop/scope key match (unique 1-to-1 only)
    src_body = _legacy_macro_body_indices(source_plan)
    tgt_body = _legacy_macro_body_indices(target_plan)

    src_by_key: dict[tuple[Any, ...], list[ResolvedNode]] = {}
    for s_node in source_nodes:
        if s_node.id in matched_sources:
            continue
        key = _canonical_tier2_key(s_node, src_body, src_sigs[s_node.id])
        if key is not None:
            src_by_key.setdefault(key, []).append(s_node)

    tgt_by_key: dict[tuple[Any, ...], list[ResolvedNode]] = {}
    for t_node in target_nodes:
        if t_node.id in matched_targets:
            continue
        key = _canonical_tier2_key(t_node, tgt_body, tgt_sigs[t_node.id])
        if key is not None:
            tgt_by_key.setdefault(key, []).append(t_node)

    for key, t_list in tgt_by_key.items():
        if len(t_list) != 1:
            continue
        s_list = src_by_key.get(key)
        if not s_list or len(s_list) != 1:
            continue
        s_node, t_node = s_list[0], t_list[0]
        if not _hard_gate(s_node, t_node):
            continue
        matched_by_target[t_node.id] = NodeMatch(
            source_node=s_node.id,
            target_node=t_node.id,
            tier=2,
            score=1.0,
            reason="canonical macro/loop key",
        )
        matched_sources.add(s_node.id)
        matched_targets.add(t_node.id)

    # Tier 3: Structural DAG similarity + Hungarian maximum-weight bipartite matching
    rem_sources = [n for n in source_nodes if n.id not in matched_sources]
    rem_targets = [n for n in target_nodes if n.id not in matched_targets]
    ambiguous_entries: list[dict[str, Any]] = []

    if rem_sources and rem_targets:
        src_dag = _PlanDAG(source_plan)
        tgt_dag = _PlanDAG(target_plan)

        # Build shared fixed anchors: external inputs, external outputs, Tier 1-2 matches
        src_anchors: dict[str, str] = {}
        tgt_anchors: dict[str, str] = {}

        shared_inputs = sorted(set(source_plan.inputs) & set(target_plan.inputs))
        for name in shared_inputs:
            label = f"in:{name}"
            src_anchors[f"input:{name}"] = label
            tgt_anchors[f"input:{name}"] = label

        shared_outputs = sorted(set(source_plan.outputs) & set(target_plan.outputs))
        for name in shared_outputs:
            label = f"out:{name}"
            src_anchors[f"output:{name}"] = label
            tgt_anchors[f"output:{name}"] = label

        for idx, t_node in enumerate(target_nodes):
            m = matched_by_target.get(t_node.id)
            if m is not None:
                label = f"match:{idx}"
                src_anchors[m.source_node] = label
                tgt_anchors[m.target_node] = label

        # Partition remaining unmatched nodes into disjoint hard-gate buckets
        src_buckets: dict[tuple[Any, ...], list[ResolvedNode]] = {}
        for s_node in rem_sources:
            src_buckets.setdefault((s_node.op, src_sigs[s_node.id]), []).append(s_node)

        tgt_buckets: dict[tuple[Any, ...], list[ResolvedNode]] = {}
        for t_node in rem_targets:
            tgt_buckets.setdefault((t_node.op, tgt_sigs[t_node.id]), []).append(t_node)

        # Precompute anchor coordinates only for nodes participating in non-empty buckets
        active_buckets = [b for b in tgt_buckets if b in src_buckets]
        src_anc_coords: dict[str, dict[str, tuple[int, tuple[str, ...]]]] = {}
        src_desc_coords: dict[str, dict[str, tuple[int, tuple[str, ...]]]] = {}
        tgt_anc_coords: dict[str, dict[str, tuple[int, tuple[str, ...]]]] = {}
        tgt_desc_coords: dict[str, dict[str, tuple[int, tuple[str, ...]]]] = {}

        for bucket_key in active_buckets:
            b_src = src_buckets[bucket_key]
            b_tgt = tgt_buckets[bucket_key]

            for s_node in b_src:
                if s_node.id not in src_anc_coords:
                    src_anc_coords[s_node.id] = src_dag.anchor_coordinates(s_node.id, src_anchors, backward=True)
                    src_desc_coords[s_node.id] = src_dag.anchor_coordinates(s_node.id, src_anchors, backward=False)
            for t_node in b_tgt:
                if t_node.id not in tgt_anc_coords:
                    tgt_anc_coords[t_node.id] = tgt_dag.anchor_coordinates(t_node.id, tgt_anchors, backward=True)
                    tgt_desc_coords[t_node.id] = tgt_dag.anchor_coordinates(t_node.id, tgt_anchors, backward=False)

            scores: dict[tuple[str, str], float] = {}
            for u in b_src:
                u_anc = src_anc_coords[u.id]
                u_desc = src_desc_coords[u.id]
                u_wl = src_dag.wl_neighborhood[u.id]
                u_depth = src_dag.norm_depth[u.id]
                for v in b_tgt:
                    if not _hard_gate(u, v):
                        continue
                    anc_sim = _anchor_similarity(u_anc, u_desc, tgt_anc_coords[v.id], tgt_desc_coords[v.id])
                    wl_sim = _multiset_jaccard(u_wl, tgt_dag.wl_neighborhood[v.id])
                    ctx_sim = _context_similarity(u, v, src_body, tgt_body)
                    depth_sim = max(0.0, 1.0 - abs(u_depth - tgt_dag.norm_depth[v.id]))
                    total = 0.40 * anc_sim + 0.25 * wl_sim + 0.20 * ctx_sim + 0.15 * depth_sim
                    total = min(1.0, max(0.0, total))
                    if total >= min_similarity:
                        scores[(u.id, v.id)] = total

            if not scores:
                continue

            # Build exact-integer weight matrix encoding deterministic tie-breaking:
            # (round(score, 9), -abs(iter_diff), -abs(topo_diff), reverse_lex(u.id, v.id))
            m = len(b_src)
            n = len(b_tgt)
            k = max(m, n)

            valid_pairs: list[tuple[int, int, float, int, int]] = []
            max_iter_pen = 0
            max_topo_pen = 0
            for i, u in enumerate(b_src):
                for j, v in enumerate(b_tgt):
                    sc = scores.get((u.id, v.id))
                    if sc is None:
                        continue
                    i_pen = _iter_diff(u, v)
                    t_pen = abs(src_dag.topo_index[u.id] - tgt_dag.topo_index[v.id])
                    if i_pen > max_iter_pen:
                        max_iter_pen = i_pen
                    if t_pen > max_topo_pen:
                        max_topo_pen = t_pen
                    valid_pairs.append((i, j, sc, i_pen, t_pen))

            if not valid_pairs:
                continue

            # Lexicographic rank of (u.id, v.id): smaller tuple -> larger reverse_lex integer
            lex_sorted = sorted((b_src[i].id, b_tgt[j].id) for i, j, _, _, _ in valid_pairs)
            num_pairs = len(lex_sorted)
            rev_lex_rank = {pair: num_pairs - idx for idx, pair in enumerate(lex_sorted)}

            m1 = k * (num_pairs + 2)
            m2 = m1 * (k * (max_topo_pen + 1) + 2)
            m3 = m2 * (k * (max_iter_pen + 1) + 2)

            weight_matrix = [[0] * k for _ in range(k)]
            valid_map: dict[tuple[int, int], float] = {}
            for i, j, sc, i_pen, t_pen in valid_pairs:
                s_int = round(sc * 1_000_000_000)
                if s_int == 0:
                    s_int = 1  # Ensure allowed score==0.0 (when min_similarity==0) beats dummy 0
                iter_val = max_iter_pen - i_pen
                topo_val = max_topo_pen - t_pen
                lex_val = rev_lex_rank[(b_src[i].id, b_tgt[j].id)]
                weight_matrix[i][j] = s_int * m3 + iter_val * m2 + topo_val * m1 + lex_val
                valid_map[(i, j)] = sc

            assignment = [(i, j) for i, j in _hungarian_max_weight(weight_matrix) if (i, j) in valid_map]
            if not assignment:
                continue

            # Ambiguity guard on the optimal matching: a matched pair (u, v) is ambiguous
            # if an alternative equal-weight (within 1e-6) match or 2-swap exists among
            # candidates sharing the same (macro_chain, iter_pos).
            src_pos = {u.id: (_macro_chain(u), _iter_pos(u)) for u in b_src}
            tgt_pos = {v.id: (_macro_chain(v), _iter_pos(v)) for v in b_tgt}
            matched_u_to_v = {b_src[i].id: (b_tgt[j].id, valid_map[(i, j)]) for i, j in assignment}
            matched_v_to_u = {b_tgt[j].id: (b_src[i].id, valid_map[(i, j)]) for i, j in assignment}

            ambig_pairs: set[tuple[str, str]] = set()
            for i, j in assignment:
                u = b_src[i]
                v = b_tgt[j]
                sc = valid_map[(i, j)]

                # Source-side competing target candidates with equal macro/iter position
                src_tied: list[str] = []
                for v2 in b_tgt:
                    if v2.id == v.id or tgt_pos[v2.id] != tgt_pos[v.id]:
                        continue
                    sc_alt = scores.get((u.id, v2.id))
                    if sc_alt is None or abs(sc - sc_alt) > _AMBIGUITY_EPS:
                        continue
                    partner = matched_v_to_u.get(v2.id)
                    if partner is None:
                        src_tied.append(v2.id)
                    else:
                        u2_id, sc2 = partner
                        sc_swap = scores.get((u2_id, v.id))
                        if sc_swap is not None and (sc_alt + sc_swap) >= (sc + sc2) - 2.0 * _AMBIGUITY_EPS:
                            src_tied.append(v2.id)
                if src_tied:
                    cands = sorted([v.id, *src_tied])
                    ambig_pairs.add((u.id, v.id))
                    ambiguous_entries.append({
                        "side": "source",
                        "node": u.id,
                        "candidates": cands,
                        "score": round(sc, 6),
                        "hint": f"Add explicit name=\"...\" to disambiguate matching for source node {u.id!r} among {cands}",
                    })

                # Target-side competing source candidates with equal macro/iter position
                tgt_tied: list[str] = []
                for u2 in b_src:
                    if u2.id == u.id or src_pos[u2.id] != src_pos[u.id]:
                        continue
                    sc_alt = scores.get((u2.id, v.id))
                    if sc_alt is None or abs(sc - sc_alt) > _AMBIGUITY_EPS:
                        continue
                    partner = matched_u_to_v.get(u2.id)
                    if partner is None:
                        tgt_tied.append(u2.id)
                    else:
                        v2_id, sc2 = partner
                        sc_swap = scores.get((u.id, v2_id))
                        if sc_swap is not None and (sc_alt + sc_swap) >= (sc + sc2) - 2.0 * _AMBIGUITY_EPS:
                            tgt_tied.append(u2.id)
                if tgt_tied:
                    cands = sorted([u.id, *tgt_tied])
                    ambig_pairs.add((u.id, v.id))
                    ambiguous_entries.append({
                        "side": "target",
                        "node": v.id,
                        "candidates": cands,
                        "score": round(sc, 6),
                        "hint": f"Add explicit name=\"...\" to disambiguate matching for target node {v.id!r} among {cands}",
                    })

            for i, j in assignment:
                u = b_src[i]
                v = b_tgt[j]
                if (u.id, v.id) in ambig_pairs:
                    continue
                matched_by_target[v.id] = NodeMatch(
                    source_node=u.id,
                    target_node=v.id,
                    tier=3,
                    score=float(valid_map[(i, j)]),
                    reason="structural DAG match",
                )
                matched_sources.add(u.id)
                matched_targets.add(v.id)

    ambiguous_entries.sort(key=lambda item: (item["side"], item["node"]))
    if ambiguous_entries and strict_ambiguous:
        summary = "; ".join(f"{e['side']}={e['node']} -> {e['candidates']}" for e in ambiguous_entries)
        raise ValueError(
            f"Ambiguous weight alignment detected ({summary}). "
            'Add explicit name="..." to disambiguate symmetric unnamed branches.'
        )

    ordered_matches = tuple(matched_by_target[n.id] for n in target_nodes if n.id in matched_by_target)
    unmatched_target = tuple(n.id for n in target_nodes if n.id not in matched_targets)
    unmatched_source = tuple(n.id for n in source_nodes if n.id not in matched_sources)

    return PlanAlignment(
        matches=ordered_matches,
        unmatched_target=unmatched_target,
        unmatched_source=unmatched_source,
        ambiguous=tuple(ambiguous_entries),
        semantic_identical=False,
    )
