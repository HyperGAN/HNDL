"""Static-export preparation for HNDL PyTorch graphs (torch.export and ONNX)."""

from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import Mapping
import copy
import keyword
import math
from types import MappingProxyType
from typing import Any

import torch
from torch import nn
from torch.nn.utils import parametrize

from .errors import HNDLError
from .inference import _kv_reuse_scope
from .operators._attention_backend import clear_attention_cache, prepare_attention
from .operators._equalized import EqualLinear
from .operators._packing import clear_packed
from .operators.attention import (
    Attention,
    _causal_bias,
    _chunk_bias,
    _local_window_2d_rel_pos_index,
    _local_window_2d_tables,
    _window_bias,
    _window_bias_2d,
)
from .operators.block_sparse_attention import (
    BlockSparseAttention,
    _block_causal_bias as _bsa_block_causal_bias,
    _neighborhood_bias as _bsa_neighborhood_bias,
    _radial_bias as _bsa_radial_bias,
    _staircase_bias as _bsa_staircase_bias,
)
from .operators.drop_path import DropPath
from .operators.dropout import Dropout
from .operators.embedding import Embedding
from .operators.feed_forward import FeedForward
from .operators.latent_attention import LatentAttention
from .operators.linear import Linear
from .operators.mesa_scan import MesaScan, _strict_tril_mask as _mesa_strict_tril_mask
from .operators.moe import MixtureOfExperts
from .operators.resblock import ResBlock
from .operators.rope import RoPE, _resolve_rotary_dim, _static_nd_coords, compute_rope_tables
from .operators.sdpa import (
    SDPA,
    _causal_bias as _sdpa_causal_bias,
    _chunk_bias as _sdpa_chunk_bias,
    _window_bias as _sdpa_window_bias,
)
from .operators.sinusoidal_embed import SinusoidalEmbed
from .operators.stop_grad import StopGrad
from .operators.transformer_block import TransformerBlock
from .types import FLOW_BLOCK_OP, GRAD_BLOCK_OP, JVP_BLOCK_OP, LOOP_OP, MOE_BLOCK_OP, ROUTE_BLOCK_OP, TTT_BLOCK_OP

__all__ = ["ExportModule", "prepare_for_export"]


def _one(result: Any, port: str) -> torch.Tensor:
    if isinstance(result, torch.Tensor):
        return result
    if isinstance(result, dict):
        if result.keys() != {port}:
            raise HNDLError("E_RUNTIME", f"expected exactly the output port {port!r}")
        return result[port]
    if isinstance(result, (tuple, list)):
        if len(result) != 1:
            raise HNDLError("E_RUNTIME", "expected one output tensor")
        return result[0]
    return result


def _many(result: Any, ports: tuple[str, ...]) -> tuple[torch.Tensor, ...]:
    if isinstance(result, dict):
        if result.keys() != set(ports):
            raise HNDLError("E_RUNTIME", f"expected exactly the output ports {ports!r}")
        return tuple(result[port] for port in ports)
    if not isinstance(result, (tuple, list)) or len(result) != len(ports):
        raise HNDLError("E_RUNTIME", f"expected the output ports {ports!r}")
    return tuple(result)


def _broadcast_halt_weight(weight: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    while weight.ndim < target.ndim:
        weight = weight.unsqueeze(-1)
    return weight


class _FrozenAffine(nn.Module):
    """Eval-mode BatchNorm folded into a static channel-wise affine transform."""

    def __init__(self, scale: torch.Tensor, offset: torch.Tensor, rank: int | None = None):
        super().__init__()
        self.rank = rank
        if rank is not None and rank >= 2:
            shape = (1, scale.numel()) + (1,) * (rank - 2)
            scale = scale.reshape(shape)
            offset = offset.reshape(shape)
        self.register_buffer("scale", scale.detach().clone())
        self.register_buffer("offset", offset.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.rank is not None:
            return x * self.scale + self.offset
        shape = (1, self.scale.numel()) + (1,) * (x.ndim - 2)
        return x * self.scale.reshape(shape) + self.offset.reshape(shape)

    def extra_repr(self) -> str:
        return f"channels={self.scale.numel()}, rank={self.rank}"


class _ExportSubgraph(nn.Module):
    """Straight-line static subgraph module for nested loop bodies and MoE experts."""

    def __init__(self, nodes: nn.ModuleDict, plan, runtime_dtype: torch.dtype, source_code: str):
        super().__init__()
        self.nodes = nodes
        self.plan = plan
        self._runtime_dtype = runtime_dtype
        self.source_code = source_code

    def _apply(self, fn, recurse=True):
        res = super()._apply(fn, recurse=recurse)
        probe = fn(torch.empty(0, dtype=self._runtime_dtype))
        if (probe.is_floating_point() or probe.is_complex()) and self._runtime_dtype != probe.dtype:
            self._runtime_dtype = probe.dtype
        return res


class _UnrolledLoopModule(nn.Module):
    """Static fixed-step unrolled execution of a LoopModule sharing one lowered body."""

    def __init__(
        self,
        *,
        node_id: str,
        body: nn.Module,
        steps: int,
        state_ports: tuple[str, ...],
        const_ports: tuple[str, ...],
        step_input: str | None,
        step_dtype: str,
        halt_port: str | None,
        halt_mode: str,
        halt_threshold: float,
        kv_mode: str,
        body_input_sources: tuple[tuple[int, int], ...],
        single_body_out: bool,
        body_output_order: tuple[str, ...],
    ):
        super().__init__()
        self.node_id = node_id
        self.body = body
        self.steps = int(steps)
        self.state_ports = state_ports
        self.const_ports = const_ports
        self.step_input = step_input
        self.step_dtype = step_dtype
        self.halt_port = halt_port
        self.halt_mode = halt_mode
        self.halt_threshold = float(halt_threshold)
        self.kv_mode = kv_mode
        self._body_input_sources = body_input_sources
        self._single_body_out = single_body_out
        self._body_output_index = {port: idx for idx, port in enumerate(body_output_order)}

    def _assemble_inputs(self, state_vals, const_vals, step_tensor):
        result = []
        for kind, idx in self._body_input_sources:
            if kind == 0:
                result.append(state_vals[idx])
            elif kind == 1:
                result.append(const_vals[idx])
            else:
                result.append(step_tensor)
        return tuple(result)

    def forward(self, *inputs: torch.Tensor):
        n_state = len(self.state_ports)
        state_vals = list(inputs[:n_state])
        const_vals = inputs[n_state:]
        batch = state_vals[0].shape[0]
        device = state_vals[0].device

        use_reuse = self.kv_mode == "reuse_first"
        reuse_store: dict[Any, Any] | None = {} if use_reuse else None

        use_halt = self.halt_port is not None
        use_early_exit = use_halt and self.halt_mode == "early_exit"
        remaining = None
        accum = None
        cum_halt = None
        halted = None

        step_tensor_dtype = (
            torch.int64 if self.step_dtype == "int64" else state_vals[0].dtype
        ) if self.step_input is not None else None

        for step_idx in range(self.steps):
            step_tensor = (
                torch.full((batch, 1), step_idx, device=device, dtype=step_tensor_dtype)
                if self.step_input is not None
                else None
            )
            body_inputs = self._assemble_inputs(state_vals, const_vals, step_tensor)
            if use_reuse:
                mode = "record" if step_idx == 0 else "reuse"
                with _kv_reuse_scope((mode, reuse_store, {})):
                    raw = self.body(*body_inputs)
            else:
                raw = self.body(*body_inputs)

            if self._single_body_out:
                next_states = [raw]
                halt_val = None
            elif isinstance(raw, dict):
                next_states = [raw[port] for port in self.state_ports]
                halt_val = raw[self.halt_port] if use_halt else None
            else:
                next_states = [raw[self._body_output_index[port]] for port in self.state_ports]
                halt_val = raw[self._body_output_index[self.halt_port]] if use_halt else None

            if not use_halt:
                state_vals = next_states
            elif use_early_exit:
                h_prob = halt_val.clamp(0.0, 1.0)
                if remaining is None:
                    remaining = torch.ones_like(h_prob)
                    cum_halt = torch.zeros_like(h_prob)
                    halted = torch.zeros(h_prob.shape, dtype=torch.bool, device=h_prob.device)
                already_halted = halted
                state_vals = [
                    torch.where(_broadcast_halt_weight(already_halted, nxt), prev, nxt)
                    for prev, nxt in zip(state_vals, next_states)
                ]
                p_t = remaining * h_prob
                cum_halt = cum_halt + p_t
                remaining = remaining - p_t
                halted = already_halted | (cum_halt >= self.halt_threshold)
            else:
                h_prob = halt_val.clamp(0.0, 1.0)
                if remaining is None:
                    remaining = torch.ones_like(h_prob)
                if step_idx < self.steps - 1:
                    p_t = remaining * h_prob
                    remaining = remaining - p_t
                else:
                    p_t = remaining
                if accum is None:
                    accum = [_broadcast_halt_weight(p_t, s) * s for s in next_states]
                else:
                    accum = [a + _broadcast_halt_weight(p_t, s) * s for a, s in zip(accum, next_states)]
                state_vals = next_states

        final_states = accum if (use_halt and not use_early_exit) else state_vals
        return final_states[0] if n_state == 1 else tuple(final_states)

    def extra_repr(self) -> str:
        parts = [f"steps={self.steps}", f"kv_mode={self.kv_mode!r}"]
        if self.step_input is not None:
            parts.append(f"step_input={self.step_input!r}")
        if self.halt_port is not None:
            parts.append(f"halt_port={self.halt_port!r}, halt_mode={self.halt_mode!r}")
        return ", ".join(parts)


class ExportModule(nn.Module):
    """Static-export module with explicit named forward arguments and metadata.

    Produced by :func:`prepare_for_export`. Keeps ``self.nodes["n_<id>"]``
    paths writable (so callers can wrap sensitive nodes for selective mixed
    precision) and exposes read-only ``export_metadata``.
    """

    def __init__(
        self,
        *,
        nodes: nn.ModuleDict,
        plan,
        input_names: tuple[str, ...],
        output_names: tuple[str, ...],
        export_metadata: Mapping[str, Mapping[str, Any]],
        source_code: str,
        opset: int | None = None,
        checked_graph: nn.Module | None = None,
    ):
        super().__init__()
        self.nodes = nodes
        self.plan = plan
        self.input_names = input_names
        self.output_names = output_names
        self.export_metadata = MappingProxyType(
            {path: MappingProxyType(dict(entry)) for path, entry in export_metadata.items()}
        )
        self.source_code = source_code
        self.opset = opset
        if checked_graph is not None:
            # Keep checked graph off _modules so nodes are not registered twice.
            object.__setattr__(self, "_checked_graph", checked_graph)

    def _apply(self, fn, recurse=True):
        checked = self.__dict__.get("_checked_graph")
        if checked is not None:
            checked._apply(fn, recurse=recurse)
            if recurse:
                for module in self._modules.values():
                    if module is not None and module is not checked.nodes:
                        module._apply(fn)
            for key, param in self._parameters.items():
                if param is not None:
                    self._parameters[key] = nn.Parameter(fn(param.data), requires_grad=param.requires_grad)
            for key, buf in self._buffers.items():
                if buf is not None:
                    self._buffers[key] = fn(buf)
            return self
        return super()._apply(fn, recurse=recurse)

    def train(self, mode: bool = True):
        super().train(mode)
        checked = self.__dict__.get("_checked_graph")
        if checked is not None:
            checked.train(mode)
        return self

    def __getitem__(self, key: str) -> nn.Module:
        if not isinstance(key, str):
            raise TypeError("ExportModule lookup expects a string node ID or binding name")
        node_key = f"n_{key}"
        if node_key in self.nodes:
            return self.nodes[node_key]
        for node in self.plan.nodes:
            if isinstance(node.source, Mapping) and node.source.get("binding") == key:
                return self.nodes[f"n_{node.id}"]
        raise KeyError(key)

    def extra_repr(self) -> str:
        return f"inputs={self.input_names}, outputs={self.output_names}"


def _valid_arg_names(names: tuple[str, ...]) -> tuple[str, ...]:
    used: set[str] = {"self"}
    result: list[str] = []
    for index, name in enumerate(names):
        if name.isidentifier() and not keyword.iskeyword(name) and name not in used:
            arg = name
        else:
            arg = f"_hndl_in_{index}"
            while arg in used:
                arg += "_"
        used.add(arg)
        result.append(arg)
    return tuple(result)


def _emit_straight_line_forward(
    plan,
    port_orders: Mapping[str, tuple[str, ...]],
    input_names: tuple[str, ...],
    arg_names: tuple[str, ...],
    *,
    multi_output_as_tuple: bool,
) -> str:
    refs = {f"input:{name}": arg for name, arg in zip(input_names, arg_names)}
    lines = [f"def forward(self, {', '.join(arg_names)}):"]
    lines.append("    nodes = self.nodes")
    output_refs = {entry["ref"] for entry in plan.outputs.values()}
    last_use: dict[str, int] = {}
    for index, node in enumerate(plan.nodes):
        for ref in node.inputs.values():
            last_use[ref] = index

    for index, node in enumerate(plan.nodes):
        bound = [refs[node.inputs[port]] for port in port_orders[node.id]]
        call = f"nodes[{f'n_{node.id}'!r}]({', '.join(bound)})"
        variables = []
        for port_index, port in enumerate(node.outputs):
            variable = f"v{index}_{port_index}"
            refs[f"node:{node.id}/{port}"] = variable
            variables.append(variable)
        if len(variables) == 1:
            v = variables[0]
            lines.append(f"    {v} = {call}")
            lines.append(f"    if not isinstance({v}, _Tensor):")
            lines.append(f"        {v} = _one({v}, {node.outputs[0]!r})")
        else:
            lines.append(f"    {', '.join(variables)} = _many({call}, {tuple(node.outputs)!r})")

        dead = {
            ref
            for ref in node.inputs.values()
            if last_use.get(ref) == index and ref not in output_refs and ref.startswith("node:")
        }
        dead.update(
            f"node:{node.id}/{port}"
            for port in node.outputs
            if f"node:{node.id}/{port}" not in last_use and f"node:{node.id}/{port}" not in output_refs
        )
        if dead:
            lines.append("    del " + ", ".join(refs[ref] for ref in sorted(dead)))

    outputs = [(name, refs[entry["ref"]]) for name, entry in plan.outputs.items()]
    if len(outputs) == 1:
        lines.append(f"    return {outputs[0][1]}")
    elif multi_output_as_tuple:
        lines.append("    return (" + ", ".join(value for _, value in outputs) + ",)")
    else:
        lines.append("    return {" + ", ".join(f"{name!r}: {value}" for name, value in outputs) + "}")
    return "\n".join(lines) + "\n"


def _emit_checked_wrapper_forward(arg_names: tuple[str, ...]) -> str:
    joined = ", ".join(arg_names)
    return (
        f"def forward(self, {joined}):\n"
        f"    return self._checked_graph({joined})\n"
    )


def _compile_export_class(base_cls: type[nn.Module], class_name: str, source: str) -> type[nn.Module]:
    namespace = {"_one": _one, "_many": _many, "_Tensor": torch.Tensor}
    exec(compile(source, "<hndl export graph>", "exec"), namespace)
    return type(class_name, (base_cls,), {"forward": namespace["forward"], "__module__": __name__})


def _has_forward_hooks(module: nn.Module) -> bool:
    return bool(module._forward_hooks or module._forward_pre_hooks)


def _bn_affine_params(bn: nn.modules.batchnorm._BatchNorm) -> tuple[torch.Tensor, torch.Tensor]:
    mean = bn.running_mean.detach().to(torch.float64)
    var = bn.running_var.detach().to(torch.float64)
    inv_std = torch.rsqrt(var + float(bn.eps))
    if bn.affine and bn.weight is not None:
        gamma = bn.weight.detach().to(torch.float64)
    else:
        gamma = torch.ones_like(mean)
    if bn.affine and bn.bias is not None:
        beta = bn.bias.detach().to(torch.float64)
    else:
        beta = torch.zeros_like(mean)
    scale = gamma * inv_std
    shift = beta - mean * scale
    return scale, shift


def _can_fold_bn_into_producer(producer: nn.Module, bn: nn.Module, producer_out_rank: int | None) -> bool:
    if not isinstance(bn, nn.modules.batchnorm._BatchNorm):
        return False
    if not bn.track_running_stats or bn.running_mean is None or bn.running_var is None:
        return False
    if _has_forward_hooks(producer) or _has_forward_hooks(bn):
        return False
    if parametrize.is_parametrized(producer):
        return False
    if isinstance(producer, EqualLinear) and producer.equalized:
        return False
    if getattr(producer, "weight_norm", "none") != "none":
        return False
    if getattr(producer, "weight_quant", "none") != "none":
        return False
    if isinstance(producer, nn.Conv2d):
        return getattr(producer, "padding_mode", "zeros") == "zeros" and producer.out_channels == bn.num_features
    if isinstance(producer, nn.Conv3d):
        return getattr(producer, "padding_mode", "zeros") == "zeros" and producer.out_channels == bn.num_features
    if isinstance(producer, nn.Conv1d):
        return (
            not getattr(producer, "channels_last", False)
            and getattr(producer, "padding_mode", "zeros") == "zeros"
            and producer.out_channels == bn.num_features
        )
    if isinstance(producer, nn.ConvTranspose2d):
        return getattr(producer, "padding_mode", "zeros") == "zeros" and producer.out_channels == bn.num_features
    if isinstance(producer, nn.ConvTranspose3d):
        return getattr(producer, "padding_mode", "zeros") == "zeros" and producer.out_channels == bn.num_features
    if isinstance(producer, nn.ConvTranspose1d):
        return (
            not getattr(producer, "channels_last", False)
            and getattr(producer, "padding_mode", "zeros") == "zeros"
            and producer.out_channels == bn.num_features
        )
    if isinstance(producer, nn.Linear):
        rank = producer_out_rank if producer_out_rank is not None else getattr(bn, "rank", None)
        return rank == 2 and producer.out_features == bn.num_features
    return False


def _fold_bn_into_producer(producer: nn.Module, bn: nn.modules.batchnorm._BatchNorm) -> None:
    """Fold eval BatchNorm into preceding Conv/Deconv/Linear without mutating shared tensors."""
    with torch.no_grad():
        scale, shift = _bn_affine_params(bn)
        w = producer.weight.detach()
        w_dtype = w.dtype
        w_f64 = w.to(torch.float64)

        if isinstance(producer, nn.Conv2d):
            new_w = (w_f64 * scale.view(-1, 1, 1, 1)).to(w_dtype)
        elif isinstance(producer, nn.Conv3d):
            new_w = (w_f64 * scale.view(-1, 1, 1, 1, 1)).to(w_dtype)
        elif isinstance(producer, nn.Conv1d):
            new_w = (w_f64 * scale.view(-1, 1, 1)).to(w_dtype)
        elif isinstance(producer, nn.ConvTranspose2d):
            groups = producer.groups
            in_per_g = producer.in_channels // groups
            out_per_g = producer.out_channels // groups
            new_w = (
                w_f64.view(groups, in_per_g, out_per_g, *w.shape[2:])
                * scale.view(groups, 1, out_per_g, 1, 1)
            ).reshape(w.shape).to(w_dtype)
        elif isinstance(producer, nn.ConvTranspose3d):
            groups = producer.groups
            in_per_g = producer.in_channels // groups
            out_per_g = producer.out_channels // groups
            new_w = (
                w_f64.view(groups, in_per_g, out_per_g, *w.shape[2:])
                * scale.view(groups, 1, out_per_g, 1, 1, 1)
            ).reshape(w.shape).to(w_dtype)
        elif isinstance(producer, nn.ConvTranspose1d):
            groups = producer.groups
            in_per_g = producer.in_channels // groups
            out_per_g = producer.out_channels // groups
            new_w = (
                w_f64.view(groups, in_per_g, out_per_g, w.shape[2])
                * scale.view(groups, 1, out_per_g, 1)
            ).reshape(w.shape).to(w_dtype)
        elif isinstance(producer, nn.Linear):
            new_w = (w_f64 * scale.view(-1, 1)).to(w_dtype)
        else:
            raise TypeError(f"Unsupported BN fusion producer: {type(producer).__name__}")

        if producer.bias is not None:
            b_f64 = producer.bias.detach().to(torch.float64)
        else:
            b_f64 = torch.zeros(bn.num_features, device=w.device, dtype=torch.float64)
        new_b = (b_f64 * scale + shift).to(w_dtype)

        # Replace with brand-new independent Parameters so tied weights elsewhere stay untouched.
        producer.weight = nn.Parameter(new_w.contiguous(), requires_grad=False)
        producer.bias = nn.Parameter(new_b.contiguous(), requires_grad=False)


def _fold_standalone_bn(bn: nn.modules.batchnorm._BatchNorm, rank: int | None = None) -> _FrozenAffine:
    with torch.no_grad():
        scale, shift = _bn_affine_params(bn)
        target_dtype = bn.weight.dtype if bn.weight is not None else bn.running_mean.dtype
        effective_rank = rank if rank is not None else getattr(bn, "rank", None)
        return _FrozenAffine(scale.to(target_dtype), shift.to(target_dtype), rank=effective_rank)


def _fold_parametrizations_recursive(module: nn.Module) -> bool:
    """Fold spectral_norm (and any PyTorch weight parametrization) without mutating shared classes or originals."""
    folded = False
    for child in module.modules():
        if parametrize.is_parametrized(child):
            effective_attrs: dict[str, torch.Tensor] = {}
            is_param: dict[str, bool] = {}
            with torch.no_grad():
                for attr in list(child.parametrizations.keys()):
                    param_list = child.parametrizations[attr]
                    orig = getattr(param_list, "original", None)
                    is_param[attr] = isinstance(orig, nn.Parameter) or not isinstance(orig, torch.Tensor)
                    effective_attrs[attr] = getattr(child, attr).detach().clone()
            # Restore the original unparametrized class on THIS instance only.
            # Never call parametrize.remove_parametrizations(), which mutates
            # the Parametrized* class shared with the caller's live model.
            orig_cls = child.__class__.__bases__[0]
            child.__class__ = orig_cls
            del child._modules["parametrizations"]
            for attr, val in effective_attrs.items():
                if is_param[attr]:
                    child.register_parameter(attr, nn.Parameter(val, requires_grad=False))
                else:
                    child.register_buffer(attr, val)
            folded = True
    return folded


def _fold_equal_linear_module(module: EqualLinear) -> nn.Linear:
    with torch.no_grad():
        new_w = (module.weight.detach() * module._scale).clone().contiguous()
        new_b = None if module.bias is None else module.bias.detach().clone().contiguous()
    plain = nn.Linear(
        module.in_features,
        module.out_features,
        bias=(new_b is not None),
        device=new_w.device,
        dtype=new_w.dtype,
    )
    plain.weight = nn.Parameter(new_w, requires_grad=False)
    if new_b is not None:
        plain.bias = nn.Parameter(new_b, requires_grad=False)
    return plain


def _fold_equal_linear_recursive(module: nn.Module) -> tuple[nn.Module, bool]:
    if isinstance(module, EqualLinear) and module.equalized and not _has_forward_hooks(module):
        return _fold_equal_linear_module(module), True
    if (
        isinstance(module, Linear)
        and (module.weight_norm != "none" or module.weight_quant != "none")
        and not _has_forward_hooks(module)
    ):
        with torch.no_grad():
            new_w = module.effective_weight().detach().clone().contiguous()
            new_b = None if module.bias is None else module.bias.detach().clone().contiguous()
        plain = nn.Linear(
            module.in_features,
            module.out_features,
            bias=(new_b is not None),
            device=new_w.device,
            dtype=new_w.dtype,
        )
        plain.weight = nn.Parameter(new_w, requires_grad=False)
        if new_b is not None:
            plain.bias = nn.Parameter(new_b, requires_grad=False)
        return plain, True
    if isinstance(module, Embedding) and module.weight_norm != "none" and not _has_forward_hooks(module):
        with torch.no_grad():
            new_w = module.effective_weight().detach().clone().contiguous()
        plain = nn.Embedding(
            module.num_embeddings,
            module.embedding_dim,
            device=new_w.device,
            dtype=new_w.dtype,
        )
        plain.weight = nn.Parameter(new_w, requires_grad=False)
        return plain, True
    folded = False
    for name, child in list(module._modules.items()):
        if child is None:
            continue
        new_child, child_folded = _fold_equal_linear_recursive(child)
        if child_folded:
            folded = True
            if new_child is not child:
                module._modules[name] = new_child
    return module, folded


def _fold_resblock_bn(block: ResBlock) -> bool:
    folded = False
    pairs = [("conv1", "norm1"), ("conv2", "norm2")]
    if getattr(block, "kind", "basic") == "bottleneck":
        pairs.append(("conv3", "norm3"))
    for conv_name, norm_name in pairs:
        conv = getattr(block, conv_name, None)
        norm = getattr(block, norm_name, None)
        if conv is not None and norm is not None and _can_fold_bn_into_producer(conv, norm, 4):
            _fold_bn_into_producer(conv, norm)
            setattr(block, norm_name, nn.Identity())
            folded = True
    shortcut = getattr(block, "shortcut", None)
    if isinstance(shortcut, nn.Sequential) and len(shortcut) == 2:
        sc_conv, sc_norm = shortcut[0], shortcut[1]
        if _can_fold_bn_into_producer(sc_conv, sc_norm, 4):
            _fold_bn_into_producer(sc_conv, sc_norm)
            shortcut[1] = nn.Identity()
            folded = True
    return folded


def _strip_training_ops_recursive(module: nn.Module) -> tuple[nn.Module, bool]:
    if isinstance(module, (Dropout, nn.Dropout, DropPath, StopGrad)) and not _has_forward_hooks(module):
        return nn.Identity(), True
    stripped = False
    if isinstance(module, FeedForward) and isinstance(module.dropout, nn.Dropout) and not _has_forward_hooks(module.dropout):
        module.dropout = nn.Identity()
        stripped = True
    if hasattr(module, "dropout") and isinstance(getattr(module, "dropout"), float) and module.dropout > 0.0:
        module.dropout = 0.0
        stripped = True
    for name, child in list(module._modules.items()):
        if child is None:
            continue
        new_child, child_stripped = _strip_training_ops_recursive(child)
        if child_stripped:
            stripped = True
            if new_child is not child:
                module._modules[name] = new_child
    return module, stripped


def _infer_module_device_dtype(module: nn.Module, fallback_device: torch.device, fallback_dtype: torch.dtype):
    for tensor in (*module.parameters(), *module.buffers()):
        if tensor.is_floating_point():
            return tensor.device, tensor.dtype
    for tensor in (*module.parameters(), *module.buffers()):
        return tensor.device, fallback_dtype
    return fallback_device, fallback_dtype


def _freeze_attention_caches(attn: Attention, seq_len: int | None, device: torch.device, dtype: torch.dtype) -> None:
    dev, dt = _infer_module_device_dtype(attn, device, dtype)
    positions = seq_len
    if positions is None and attn.spatial_shape != (0, 0):
        positions = attn.spatial_shape[0] * attn.spatial_shape[1]

    with torch.no_grad():
        if attn.rope and positions is not None:
            spatial = (0, 0) if attn.relative_position_bias else attn.spatial_shape
            cos, sin = compute_rope_tables(
                positions,
                attn.head_dim,
                dev,
                dt,
                theta=attn.rope_theta,
                rope_scaling=attn.rope_scaling,
                rope_scale=attn.rope_scale,
                spatial_shape=spatial,
            )
            attn.register_buffer("_frozen_rope_cos", cos.detach().clone())
            attn.register_buffer("_frozen_rope_sin", sin.detach().clone())

        is_2d_window = attn.window_size > 0 and attn.window_mode == "2d"
        window_2d_full = is_2d_window and attn.window_size >= max(attn.spatial_shape)
        use_local_2d = is_2d_window and not window_2d_full and attn._window_2d_mode == "local"

        if use_local_2d:
            height, width = attn.spatial_shape
            row_idx, col_idx, row_valid, col_valid = _local_window_2d_tables(height, width, attn.window_size, dev)
            attn.register_buffer("_win2d_row_idx", row_idx.detach().clone())
            attn.register_buffer("_win2d_col_idx", col_idx.detach().clone())
            attn.register_buffer("_win2d_row_valid", row_valid.detach().clone())
            attn.register_buffer("_win2d_col_valid", col_valid.detach().clone())
            if attn.relative_position_bias:
                rel_idx = _local_window_2d_rel_pos_index(height, width, attn.window_size, dev)
                k_size = 2 * attn.window_size - 1
                rpb = (
                    attn.relative_position_bias_table.detach()
                    .to(device=dev, dtype=dt)[rel_idx]
                    .transpose(0, 1)
                    .reshape(1, attn.heads, 1, k_size * k_size)
                    .contiguous()
                )
                attn.register_buffer("_win2d_rel_pos_bias", rpb)
                if "relative_position_index" in attn._buffers:
                    attn._buffers["relative_position_index"] = None
        elif positions is not None:
            mask = None
            if attn.relative_position_bias:
                mask = attn.position_bias().detach().to(device=dev, dtype=dt)
                if attn.causal:
                    mask = mask + _causal_bias(positions, dev, dt)
            if attn.chunk_size > 0:
                c_mask = _chunk_bias(positions, dev, dt, attn.chunk_size, attn.causal)
                mask = c_mask if mask is None else mask + c_mask
            elif attn.window_size > 0 and not window_2d_full:
                if attn.window_mode == "2d":
                    height, width = attn.spatial_shape
                    w_mask = _window_bias_2d(height, width, dev, dt, attn.window_size)
                else:
                    w_mask = _window_bias(positions, dev, dt, attn.window_size, attn.causal)
                mask = w_mask if mask is None else mask + w_mask
            if mask is None and attn.causal and (attn.logit_softcap > 0.0 or attn.attention_sinks):
                mask = _causal_bias(positions, dev, dt)
            if mask is not None:
                attn.register_buffer("_frozen_attn_mask", mask.detach().clone())

    attn._rope_cache.clear()
    attn._mask_cache.clear()
    attn._causal_cache.clear()
    attn._win2d_cache.clear()


def _freeze_leaf_caches(
    module: nn.Module,
    *,
    input_shapes: Mapping[str, tuple[Any, ...]] | None,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    x_shape = input_shapes.get("x") if input_shapes else None
    seq_len: int | None = None
    if x_shape is not None:
        if isinstance(module, RoPE) and len(x_shape) == 4 and isinstance(x_shape[2], int):
            seq_len = x_shape[2]
        elif len(x_shape) >= 2 and isinstance(x_shape[1], int):
            seq_len = x_shape[1]

    if isinstance(module, SDPA):
        q_shape = input_shapes.get("q") if input_shapes else None
        q_len = q_shape[1] if (q_shape is not None and len(q_shape) >= 2 and isinstance(q_shape[1], int)) else None
        if q_len is not None:
            with torch.no_grad():
                mask = None
                if module.chunk_size > 0:
                    mask = _sdpa_chunk_bias(q_len, device, dtype, module.chunk_size, module.causal)
                elif module.window_size > 0:
                    mask = _sdpa_window_bias(q_len, device, dtype, module.window_size, module.causal)
                elif module.causal and (module.logit_softcap > 0.0 or module.attention_sinks) and not module._extra_ports:
                    mask = _sdpa_causal_bias(q_len, device, dtype)
                if mask is not None:
                    module.register_buffer("_frozen_attn_mask", mask.detach().clone())
        module._mask_cache.clear()
        module._causal_cache.clear()
        return
    if isinstance(module, MesaScan):
        q_shape = input_shapes.get("q") if input_shapes else None
        q_len = q_shape[1] if (q_shape is not None and len(q_shape) >= 2 and isinstance(q_shape[1], int)) else None
        if q_len is not None and q_len > 1:
            dev, _ = _infer_module_device_dtype(module, device, dtype)
            eff_c = min(module.chunk_size, q_len)
            with torch.no_grad():
                mask = _mesa_strict_tril_mask(eff_c, dev)
            module.register_buffer("_frozen_strict_tril", mask.detach().clone())
        module._strict_tril_cache.clear()
        return
    if isinstance(module, BlockSparseAttention):
        q_shape = input_shapes.get("q") if input_shapes else None
        q_len = q_shape[1] if (q_shape is not None and len(q_shape) >= 2 and isinstance(q_shape[1], int)) else None
        if q_len is not None and module.pattern in ("block_causal", "radial", "staircase", "neighborhood"):
            with torch.no_grad():
                if module.pattern == "block_causal":
                    mask = _bsa_block_causal_bias(module.block_sizes, device, dtype)
                elif module.pattern == "staircase":
                    mask = _bsa_staircase_bias(q_len, module.block_size, device, dtype)
                elif module.pattern == "neighborhood":
                    mask = _bsa_neighborhood_bias(
                        module.grid_shape,
                        module.window_size,
                        module.stride,
                        module.dilation,
                        module.causal,
                        device,
                        dtype,
                    )
                else:
                    mask = _bsa_radial_bias(module.grid_shape, module.sink_frames, module.causal, device, dtype)
                module.register_buffer("_frozen_attn_mask", mask.detach().clone())
        module._mask_cache.clear()
        return
    if isinstance(module, Attention):
        _freeze_attention_caches(module, seq_len, device, dtype)
        return
    if isinstance(module, TransformerBlock):
        _freeze_attention_caches(module.attn, seq_len, device, dtype)
        return
    if isinstance(module, RoPE):
        if x_shape is None or seq_len is None:
            return
        if module._has_coords:
            module._cache.clear()
            return
        rot_len = seq_len - int(getattr(module, "skip_prefix", 0))
        if rot_len <= 0:
            module._cache.clear()
            return
        if module.mode != "axial":
            dev, dt = _infer_module_device_dtype(module, device, dtype)
            calc_dtype = torch.float64 if dt == torch.float64 else torch.float32
            with torch.no_grad():
                coords = _static_nd_coords(rot_len, module.spatial_shape, module.grid_shape, dev, calc_dtype)
            module.register_buffer("_frozen_rope_coords", coords.detach().clone())
            module._cache.clear()
            return
        head_dim = x_shape[3] if len(x_shape) == 4 else (x_shape[2] // module.heads)
        if not isinstance(head_dim, int):
            return
        rotary_dim = _resolve_rotary_dim(head_dim, float(getattr(module, "partial_rotary_factor", 1.0)))
        with torch.no_grad():
            cos, sin = compute_rope_tables(
                rot_len,
                rotary_dim,
                device,
                dtype,
                theta=module.theta,
                rope_scaling=module.rope_scaling,
                rope_scale=module.rope_scale,
                spatial_shape=module.spatial_shape,
                grid_shape=module.grid_shape,
                axes_dims=getattr(module, "axes_dims", ()),
            )
        module.register_buffer("_frozen_rope_cos", cos.detach().clone())
        module.register_buffer("_frozen_rope_sin", sin.detach().clone())
        module._cache.clear()
        return
    if isinstance(module, LatentAttention):
        if module.qk_rope_head_dim > 0 and seq_len is not None:
            dev, dt = _infer_module_device_dtype(module, device, dtype)
            with torch.no_grad():
                cos_4d, sin_4d = compute_rope_tables(
                    seq_len,
                    module.qk_rope_head_dim,
                    dev,
                    dt,
                    theta=module.rope_theta,
                    rope_scaling=module.rope_scaling,
                    rope_scale=module.rope_scale,
                    spatial_shape=module.spatial_shape,
                )
            module.register_buffer("_frozen_rope_cos", cos_4d[0, 0].detach().clone())
            module.register_buffer("_frozen_rope_sin", sin_4d[0, 0].detach().clone())
            module._cache.clear()
        return
    if isinstance(module, SinusoidalEmbed):
        dev, dt = _infer_module_device_dtype(module, device, dtype)
        calc_dtype = torch.float64 if dt == torch.float64 else torch.float32
        d_per = module.features // (2 * module.D_in)
        with torch.no_grad():
            if d_per > 1:
                freqs = torch.exp(
                    -math.log(module.max_period)
                    * torch.arange(d_per, device=dev, dtype=calc_dtype)
                    / (d_per - 1)
                )
            else:
                freqs = torch.ones(1, device=dev, dtype=calc_dtype)
        module.register_buffer("_frozen_freqs", freqs.detach().clone())
        module._freq_cache.clear()
        return


def _configure_and_lower_graph(
    graph_mod,
    *,
    path_prefix: str,
    loop_paths: Mapping[Any, tuple[str, str]],
    resolved_loop_steps: Mapping[str, int],
    moe_dispatch: str,
    window_2d_mode: str,
    unroll_loops: bool,
    fold_weights: bool,
    strip_training_ops: bool,
    strip_checks: bool,
    freeze_caches: bool,
    runtime_device: torch.device,
    runtime_dtype: torch.dtype,
    metadata: dict[str, dict[str, Any]],
) -> tuple[nn.ModuleDict, dict[str, bool]]:
    from .torch import (
        FlowBlockModule,
        GradBlockModule,
        GraphModule,
        JVPBlockModule,
        LoopModule,
        MoEBlockModule,
        RouteBlockModule,
        TTTBlockModule,
    )

    plan = graph_mod.plan
    node_modules: OrderedDict[str, nn.Module] = OrderedDict()
    folded_flags: dict[str, bool] = {}

    # Copy references from locked _NodeModules into a plain mutable OrderedDict.
    for node in plan.nodes:
        key = f"n_{node.id}"
        node_modules[key] = graph_mod.nodes[key]
        folded_flags[node.id] = False

    # Pass 1: Recursively lower structured nodes (LoopModule, MoEBlockModule, nested GraphModules)
    # and configure operator-level static dispatch / 2D window modes.
    target_win2d = "local" if window_2d_mode in ("local", "unfold") else "dense"
    for node in plan.nodes:
        key = f"n_{node.id}"
        layer = node_modules[key]
        node_path = f"{path_prefix}nodes.{key}"

        if node.op == LOOP_OP and isinstance(layer, LoopModule):
            if not unroll_loops:
                raise HNDLError(
                    "E_UNSUPPORTED",
                    f"Loop node {node.id!r} cannot be kept dynamic for static export; pass unroll_loops=True",
                )
            canonical_path, _ = loop_paths.get(layer, (node.id, node.id))
            steps = resolved_loop_steps.get(canonical_path, layer.default_steps)
            body_nodes, _ = _configure_and_lower_graph(
                layer.body,
                path_prefix=f"{node_path}.body.",
                loop_paths=loop_paths,
                resolved_loop_steps=resolved_loop_steps,
                moe_dispatch=moe_dispatch,
                window_2d_mode=window_2d_mode,
                unroll_loops=unroll_loops,
                fold_weights=fold_weights,
                strip_training_ops=strip_training_ops,
                strip_checks=strip_checks,
                freeze_caches=freeze_caches,
                runtime_device=runtime_device,
                runtime_dtype=runtime_dtype,
                metadata=metadata,
            )
            if strip_checks:
                body_arg_names = _valid_arg_names(layer.body._input_names)
                body_src = _emit_straight_line_forward(
                    layer.body.plan,
                    layer.body._port_orders,
                    layer.body._input_names,
                    body_arg_names,
                    multi_output_as_tuple=True,
                )
                body_cls = _compile_export_class(_ExportSubgraph, "ExportSubgraph", body_src)
                lowered_body: nn.Module = body_cls(body_nodes, layer.body.plan, runtime_dtype, body_src)
            else:
                _replace_locked_nodes(layer.body, body_nodes)
                layer.body.rebind_state()
                lowered_body = layer.body
            node_modules[key] = _UnrolledLoopModule(
                node_id=layer.node_id,
                body=lowered_body,
                steps=steps,
                state_ports=layer.state_ports,
                const_ports=layer.const_ports,
                step_input=layer.step_input,
                step_dtype=layer.step_dtype,
                halt_port=layer.halt_port,
                halt_mode=layer.halt_mode,
                halt_threshold=layer.halt_threshold,
                kv_mode=layer.kv_mode,
                body_input_sources=layer._body_input_sources,
                single_body_out=layer._single_body_out,
                body_output_order=tuple(layer.body.plan.outputs),
            )
            continue

        if node.op == MOE_BLOCK_OP and isinstance(layer, MoEBlockModule):
            if moe_dispatch == "padded" and layer.top_k < layer.num_experts:
                raise HNDLError(
                    "E_UNSUPPORTED",
                    f"MoEBlockModule {node.id!r} (top_k={layer.top_k} < experts={layer.num_experts}) "
                    "does not support moe_dispatch='padded'; use moe_dispatch='dense'",
                )
            block_mode = "dense" if moe_dispatch == "dense" else "auto"
            layer.configure_dispatch(block_mode)
            if block_mode == "dense" and layer.top_k < layer.num_experts:
                dev, _ = _infer_module_device_dtype(layer, runtime_device, runtime_dtype)
                layer.register_buffer(
                    "_export_expert_ids",
                    torch.arange(layer.num_experts, device=dev, dtype=torch.int64).view(1, 1, layer.num_experts),
                )
            lowered_experts = nn.ModuleList()
            for idx, expert in enumerate(layer.experts):
                exp_nodes, _ = _configure_and_lower_graph(
                    expert,
                    path_prefix=f"{node_path}.experts.{idx}.",
                    loop_paths=loop_paths,
                    resolved_loop_steps=resolved_loop_steps,
                    moe_dispatch=moe_dispatch,
                    window_2d_mode=window_2d_mode,
                    unroll_loops=unroll_loops,
                    fold_weights=fold_weights,
                    strip_training_ops=strip_training_ops,
                    strip_checks=strip_checks,
                    freeze_caches=freeze_caches,
                    runtime_device=runtime_device,
                    runtime_dtype=runtime_dtype,
                    metadata=metadata,
                )
                if strip_checks:
                    exp_arg_names = _valid_arg_names(expert._input_names)
                    exp_src = _emit_straight_line_forward(
                        expert.plan,
                        expert._port_orders,
                        expert._input_names,
                        exp_arg_names,
                        multi_output_as_tuple=False,
                    )
                    exp_cls = _compile_export_class(_ExportSubgraph, "ExportSubgraph", exp_src)
                    lowered_experts.append(exp_cls(exp_nodes, expert.plan, runtime_dtype, exp_src))
                else:
                    _replace_locked_nodes(expert, exp_nodes)
                    expert.rebind_state()
                    lowered_experts.append(expert)
            layer.experts = lowered_experts
            continue

        if node.op == ROUTE_BLOCK_OP and isinstance(layer, RouteBlockModule):
            layer.configure_dispatch("dense")
            if strip_checks:
                layer._skip_bounds_check = True
            lowered_branches = nn.ModuleList()
            for idx, branch in enumerate(layer.branches):
                br_nodes, _ = _configure_and_lower_graph(
                    branch,
                    path_prefix=f"{node_path}.branches.{idx}.",
                    loop_paths=loop_paths,
                    resolved_loop_steps=resolved_loop_steps,
                    moe_dispatch=moe_dispatch,
                    window_2d_mode=window_2d_mode,
                    unroll_loops=unroll_loops,
                    fold_weights=fold_weights,
                    strip_training_ops=strip_training_ops,
                    strip_checks=strip_checks,
                    freeze_caches=freeze_caches,
                    runtime_device=runtime_device,
                    runtime_dtype=runtime_dtype,
                    metadata=metadata,
                )
                if strip_checks:
                    br_arg_names = _valid_arg_names(branch._input_names)
                    br_src = _emit_straight_line_forward(
                        branch.plan,
                        branch._port_orders,
                        branch._input_names,
                        br_arg_names,
                        multi_output_as_tuple=not layer._single_out,
                    )
                    br_cls = _compile_export_class(_ExportSubgraph, "ExportSubgraph", br_src)
                    lowered_branches.append(br_cls(br_nodes, branch.plan, runtime_dtype, br_src))
                else:
                    _replace_locked_nodes(branch, br_nodes)
                    branch.rebind_state()
                    lowered_branches.append(branch)
            layer.branches = lowered_branches
            continue

        if node.op == TTT_BLOCK_OP and isinstance(layer, TTTBlockModule):
            mem_nodes, _ = _configure_and_lower_graph(
                layer.memory,
                path_prefix=f"{node_path}.memory.",
                loop_paths=loop_paths,
                resolved_loop_steps=resolved_loop_steps,
                moe_dispatch=moe_dispatch,
                window_2d_mode=window_2d_mode,
                unroll_loops=unroll_loops,
                fold_weights=fold_weights,
                strip_training_ops=strip_training_ops,
                strip_checks=strip_checks,
                freeze_caches=freeze_caches,
                runtime_device=runtime_device,
                runtime_dtype=runtime_dtype,
                metadata=metadata,
            )
            if strip_checks:
                mem_arg_names = _valid_arg_names(layer.memory._input_names)
                mem_src = _emit_straight_line_forward(
                    layer.memory.plan,
                    layer.memory._port_orders,
                    layer.memory._input_names,
                    mem_arg_names,
                    multi_output_as_tuple=False,
                )
                mem_cls = _compile_export_class(_ExportSubgraph, "ExportSubgraph", mem_src)
                layer.memory = mem_cls(mem_nodes, layer.memory.plan, runtime_dtype, mem_src)
            else:
                _replace_locked_nodes(layer.memory, mem_nodes)
                layer.memory.rebind_state()
            continue

        if node.op == FLOW_BLOCK_OP and isinstance(layer, FlowBlockModule):
            cond = layer.conditioner
            cond_nodes, _ = _configure_and_lower_graph(
                cond,
                path_prefix=f"{node_path}.conditioner.",
                loop_paths=loop_paths,
                resolved_loop_steps=resolved_loop_steps,
                moe_dispatch=moe_dispatch,
                window_2d_mode=window_2d_mode,
                unroll_loops=unroll_loops,
                fold_weights=fold_weights,
                strip_training_ops=strip_training_ops,
                strip_checks=strip_checks,
                freeze_caches=freeze_caches,
                runtime_device=runtime_device,
                runtime_dtype=runtime_dtype,
                metadata=metadata,
            )
            if strip_checks:
                cond_arg_names = _valid_arg_names(cond._input_names)
                cond_src = _emit_straight_line_forward(
                    cond.plan,
                    cond._port_orders,
                    cond._input_names,
                    cond_arg_names,
                    multi_output_as_tuple=not layer._single_cond_out,
                )
                cond_cls = _compile_export_class(_ExportSubgraph, "ExportSubgraph", cond_src)
                layer.conditioner = cond_cls(cond_nodes, cond.plan, runtime_dtype, cond_src)
            else:
                _replace_locked_nodes(cond, cond_nodes)
                cond.rebind_state()
            continue

        if (node.op == GRAD_BLOCK_OP and isinstance(layer, GradBlockModule)) or (
            node.op == JVP_BLOCK_OP and isinstance(layer, JVPBlockModule)
        ):
            fn_mod = layer.fn
            fn_nodes, _ = _configure_and_lower_graph(
                fn_mod,
                path_prefix=f"{node_path}.fn.",
                loop_paths=loop_paths,
                resolved_loop_steps=resolved_loop_steps,
                moe_dispatch=moe_dispatch,
                window_2d_mode=window_2d_mode,
                unroll_loops=unroll_loops,
                fold_weights=fold_weights,
                strip_training_ops=strip_training_ops,
                strip_checks=strip_checks,
                freeze_caches=freeze_caches,
                runtime_device=runtime_device,
                runtime_dtype=runtime_dtype,
                metadata=metadata,
            )
            if strip_checks:
                fn_arg_names = _valid_arg_names(fn_mod._input_names)
                fn_src = _emit_straight_line_forward(
                    fn_mod.plan,
                    fn_mod._port_orders,
                    fn_mod._input_names,
                    fn_arg_names,
                    multi_output_as_tuple=False,
                )
                fn_cls = _compile_export_class(_ExportSubgraph, "ExportSubgraph", fn_src)
                layer.fn = fn_cls(fn_nodes, fn_mod.plan, runtime_dtype, fn_src)
            else:
                _replace_locked_nodes(fn_mod, fn_nodes)
                fn_mod.rebind_state()
            continue

        if isinstance(layer, GraphModule):
            sub_nodes, _ = _configure_and_lower_graph(
                layer,
                path_prefix=f"{node_path}.",
                loop_paths=loop_paths,
                resolved_loop_steps=resolved_loop_steps,
                moe_dispatch=moe_dispatch,
                window_2d_mode=window_2d_mode,
                unroll_loops=unroll_loops,
                fold_weights=fold_weights,
                strip_training_ops=strip_training_ops,
                strip_checks=strip_checks,
                freeze_caches=freeze_caches,
                runtime_device=runtime_device,
                runtime_dtype=runtime_dtype,
                metadata=metadata,
            )
            if strip_checks:
                sub_arg_names = _valid_arg_names(layer._input_names)
                sub_src = _emit_straight_line_forward(
                    layer.plan,
                    layer._port_orders,
                    layer._input_names,
                    sub_arg_names,
                    multi_output_as_tuple=False,
                )
                sub_cls = _compile_export_class(_ExportSubgraph, "ExportSubgraph", sub_src)
                node_modules[key] = sub_cls(sub_nodes, layer.plan, runtime_dtype, sub_src)
            else:
                _replace_locked_nodes(layer, sub_nodes)
                layer.rebind_state()
            continue

        # Configure operator-level dispatch/window modes on leaf and composite modules.
        for child in layer.modules():
            if isinstance(child, MixtureOfExperts):
                child.configure_dispatch(moe_dispatch)
            elif isinstance(child, Attention) and child.window_size > 0 and child.window_mode == "2d":
                child.configure_window_2d(target_win2d)

    # Pass 2: Fold weights (spectral_norm, EqualLinear, ResBlock BN, graph-level Conv/Deconv/Linear + BN, standalone BN).
    if fold_weights:
        for node in plan.nodes:
            key = f"n_{node.id}"
            layer = node_modules[key]
            if isinstance(layer, (_UnrolledLoopModule, MoEBlockModule, RouteBlockModule, TTTBlockModule, FlowBlockModule, GradBlockModule, JVPBlockModule, _ExportSubgraph, GraphModule)):
                continue
            if _fold_parametrizations_recursive(layer):
                folded_flags[node.id] = True
            new_layer, eq_folded = _fold_equal_linear_recursive(layer)
            if eq_folded:
                node_modules[key] = new_layer
                layer = new_layer
                folded_flags[node.id] = True
            if isinstance(layer, ResBlock) and _fold_resblock_bn(layer):
                folded_flags[node.id] = True

        # Count consumers of every node output ref for safe single-consumer BN fusion.
        consumer_counts: Counter[str] = Counter()
        for node in plan.nodes:
            for ref in node.inputs.values():
                consumer_counts[ref] += 1
        graph_output_refs = {entry["ref"] for entry in plan.outputs.values()}
        nodes_by_id = {node.id: node for node in plan.nodes}

        for node in plan.nodes:
            key = f"n_{node.id}"
            layer = node_modules[key]
            if not isinstance(layer, nn.modules.batchnorm._BatchNorm):
                continue
            if not layer.track_running_stats or layer.running_mean is None or layer.running_var is None:
                continue
            if _has_forward_hooks(layer):
                continue
            in_ref = node.inputs.get("x")
            fused = False
            if (
                in_ref is not None
                and in_ref.startswith("node:")
                and consumer_counts[in_ref] == 1
                and in_ref not in graph_output_refs
            ):
                prod_id, _, prod_port = in_ref.removeprefix("node:").partition("/")
                prod_node = nodes_by_id.get(prod_id)
                prod_layer = node_modules.get(f"n_{prod_id}")
                if prod_node is not None and prod_layer is not None and prod_port in prod_node.output_shapes:
                    out_rank = len(prod_node.output_shapes[prod_port])
                    if _can_fold_bn_into_producer(prod_layer, layer, out_rank):
                        _fold_bn_into_producer(prod_layer, layer)
                        node_modules[key] = nn.Identity()
                        folded_flags[prod_id] = True
                        folded_flags[node.id] = True
                        fused = True
            if not fused:
                in_shape = node.input_shapes.get("x")
                rank = len(in_shape) if in_shape is not None else getattr(layer, "rank", None)
                node_modules[key] = _fold_standalone_bn(layer, rank=rank)
                folded_flags[node.id] = True

    # Pass 3: Strip training-only ops (Dropout, DropPath, StopGrad).
    if strip_training_ops:
        for node in plan.nodes:
            key = f"n_{node.id}"
            layer = node_modules[key]
            if isinstance(layer, (_UnrolledLoopModule, MoEBlockModule, RouteBlockModule, TTTBlockModule, FlowBlockModule, GradBlockModule, JVPBlockModule, _ExportSubgraph, GraphModule)):
                continue
            new_layer, stripped = _strip_training_ops_recursive(layer)
            if stripped:
                node_modules[key] = new_layer
                folded_flags[node.id] = True

    # Pass 4: Pre-stack dense MixtureOfExperts weights and freeze derived lookup caches.
    for node in plan.nodes:
        key = f"n_{node.id}"
        layer = node_modules[key]
        if isinstance(layer, (_UnrolledLoopModule, MoEBlockModule, RouteBlockModule, TTTBlockModule, FlowBlockModule, GradBlockModule, JVPBlockModule, _ExportSubgraph, GraphModule)):
            continue
        if moe_dispatch == "dense":
            for child in layer.modules():
                if isinstance(child, MixtureOfExperts):
                    child._freeze_export_weights()
        if freeze_caches:
            _freeze_leaf_caches(
                layer,
                input_shapes=node.input_shapes,
                device=runtime_device,
                dtype=runtime_dtype,
            )

    # Record metadata for every node in topological order.
    for node in plan.nodes:
        key = f"n_{node.id}"
        node_path = f"{path_prefix}nodes.{key}"
        binding = node.source.get("binding") if isinstance(node.source, Mapping) else None
        metadata[node_path] = {
            "node_id": node.id,
            "binding": binding,
            "op": graph_mod._alias(node.op),
            "folded": bool(folded_flags[node.id]),
            "input_shapes": {p: tuple(s) for p, s in node.input_shapes.items()},
            "output_shapes": {p: tuple(s) for p, s in node.output_shapes.items()},
        }

    return nn.ModuleDict(node_modules), folded_flags


def _replace_locked_nodes(graph_mod, new_nodes: nn.ModuleDict) -> None:
    """Update a cloned GraphModule's locked _NodeModules entries in place."""
    nodes = graph_mod.nodes
    nodes._locked = False
    try:
        for key, module in new_nodes.items():
            nodes._modules[key] = module
    finally:
        nodes._locked = True


def _normalize_example_inputs(model, example_inputs) -> tuple[torch.Tensor, ...]:
    names = tuple(model.plan.inputs)
    if isinstance(example_inputs, Mapping):
        if set(example_inputs) != set(names):
            raise HNDLError("E_BINDING", f"example_inputs must provide exactly {names}")
        values = tuple(example_inputs[name] for name in names)
    elif isinstance(example_inputs, torch.Tensor):
        values = (example_inputs,)
    elif isinstance(example_inputs, (tuple, list)):
        values = tuple(example_inputs)
    else:
        raise HNDLError("E_BINDING", "example_inputs must be a tensor, a tuple/list of tensors, or a named mapping")
    if len(values) != len(names) or not all(isinstance(v, torch.Tensor) for v in values):
        raise HNDLError("E_BINDING", f"example_inputs requires tensor inputs {names}")
    return values


def prepare_for_export(
    model: nn.Module,
    example_inputs=None,
    *,
    moe_dispatch: str = "dense",
    window_2d_mode: str = "local",
    unroll_loops: bool = True,
    loop_steps: int | Mapping[str, int] | None = None,
    fold_weights: bool = True,
    strip_training_ops: bool = True,
    strip_checks: bool = True,
    freeze_caches: bool = True,
    opset: int | None = None,
) -> ExportModule:
    """Return a non-mutating, eval-mode static-export module for ``torch.export`` and ONNX.

    The caller's live ``GraphModule`` / ``Network`` and its parameters, buffers,
    training state, and ``PreparedNetwork`` caches are never mutated.
    """
    from .prepared import PreparedNetwork
    from .torch import GraphModule

    source_model = model.source if isinstance(model, PreparedNetwork) else model
    if not isinstance(source_model, GraphModule):
        raise HNDLError("E_ARGUMENT", "prepare_for_export expects a built HNDL GraphModule, Network, or PreparedNetwork")

    if moe_dispatch not in ("dense", "padded", "auto"):
        raise HNDLError("E_ARGUMENT", f"moe_dispatch must be 'dense', 'padded', or 'auto', got {moe_dispatch!r}")
    if window_2d_mode not in ("local", "unfold", "dense"):
        raise HNDLError("E_ARGUMENT", f"window_2d_mode must be 'local', 'unfold', or 'dense', got {window_2d_mode!r}")
    for flag_name, flag_val in (
        ("unroll_loops", unroll_loops),
        ("fold_weights", fold_weights),
        ("strip_training_ops", strip_training_ops),
        ("strip_checks", strip_checks),
        ("freeze_caches", freeze_caches),
    ):
        if type(flag_val) is not bool:
            raise HNDLError("E_ARGUMENT", f"{flag_name} must be a boolean")
    if opset is not None and (type(opset) is not int or opset < 14):
        raise HNDLError("E_ARGUMENT", f"opset must be an integer >= 14 or None, got {opset!r}")

    example_values = _normalize_example_inputs(source_model, example_inputs) if example_inputs is not None else None
    resolved_steps = source_model._resolve_loop_steps(loop_steps) if (loop_steps is not None or source_model._loop_nodes) else {}

    # Deep-copy into eval mode without touching the caller's live model.
    cloned = copy.deepcopy(source_model)
    clear_packed(cloned)
    prepare_attention(cloned, backend="reference")
    clear_attention_cache(cloned)
    for child in cloned.modules():
        if getattr(child, "_hndl_fused_kernels", False) or getattr(child, "_hndl_fused_core", None) is not None:
            child._hndl_fused_kernels = False
            child._hndl_fused_core = None
            child._hndl_fused_kernels_requested = "reference"
            child._hndl_fused_kernel_backend = "reference"
            child.__dict__.pop("_hndl_fused_kernel_fallback_reason", None)
    cloned.eval()
    for param in cloned.parameters():
        param.requires_grad_(False)

    runtime_device = cloned._runtime_device
    runtime_dtype = cloned._runtime_dtype
    if example_values is not None:
        if len({v.device for v in example_values}) != 1:
            raise HNDLError("E_UNSUPPORTED", "example_inputs must reside on one device")
        ex_device = example_values[0].device
        if ex_device != runtime_device:
            raise HNDLError(
                "E_RUNTIME",
                f"example_inputs device {ex_device} does not match model device {runtime_device}",
            )

    metadata: dict[str, dict[str, Any]] = {}
    lowered_nodes, _ = _configure_and_lower_graph(
        cloned,
        path_prefix="",
        loop_paths=cloned._loop_paths,
        resolved_loop_steps=resolved_steps,
        moe_dispatch=moe_dispatch,
        window_2d_mode=window_2d_mode,
        unroll_loops=unroll_loops,
        fold_weights=fold_weights,
        strip_training_ops=strip_training_ops,
        strip_checks=strip_checks,
        freeze_caches=freeze_caches,
        runtime_device=runtime_device,
        runtime_dtype=runtime_dtype,
        metadata=metadata,
    )

    input_names = tuple(cloned.plan.inputs)
    output_names = tuple(cloned.plan.outputs)
    arg_names = _valid_arg_names(input_names)

    if strip_checks:
        source_code = _emit_straight_line_forward(
            cloned.plan,
            cloned._port_orders,
            input_names,
            arg_names,
            multi_output_as_tuple=False,
        )
        export_cls = _compile_export_class(ExportModule, "ExportModule", source_code)
        result = export_cls(
            nodes=lowered_nodes,
            plan=cloned.plan,
            input_names=input_names,
            output_names=output_names,
            export_metadata=metadata,
            source_code=source_code,
            opset=opset,
        )
    else:
        _replace_locked_nodes(cloned, lowered_nodes)
        cloned.rebind_state()
        source_code = _emit_checked_wrapper_forward(arg_names)
        export_cls = _compile_export_class(ExportModule, "ExportModule", source_code)
        result = export_cls(
            nodes=cloned.nodes,
            plan=cloned.plan,
            input_names=input_names,
            output_names=output_names,
            export_metadata=metadata,
            source_code=source_code,
            opset=opset,
            checked_graph=cloned,
        )

    result.eval()
    for param in result.parameters():
        param.requires_grad_(False)
    return result
