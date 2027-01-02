"""Conservative sequence contracts and generated incremental execution."""

from __future__ import annotations

import torch

from .errors import HNDLError


_get_tracing_state = torch._C._get_tracing_state

_TOKENWISE = frozenset({
    "embedding", "int_remap", "linear", "relu", "gelu", "silu", "sigmoid", "tanh", "elu", "erf",
    "leaky_relu", "quick_gelu", "hardswish", "mish", "softplus", "clamp",
    "identity", "dropout", "drop_path",
    "layer_norm", "rms_norm", "l2_norm", "softmax", "sinkhorn", "dy_tanh", "learned_scale",
    "scale", "cast", "add", "sub", "mul", "broadcast_mul", "broadcast_add", "broadcast_sub", "broadcast_div", "where",
    "zeros_like", "stop_grad", "birkhoff_mix", "hadamard", "matmul", "einsum", "transpose", "repeat", "sum", "mean",
    "sqrt", "log", "floor", "parameter", "slice",
    "swiglu", "feed_forward", "moe", "product_key_experts", "adaptive_norm", "adaln_zero", "split",
    "chunk", "concat", "stack", "flip", "rfft", "irfft", "query_merge", "quantize", "sinusoidal_embed", "cumsum", "shift",
    "upsample",
})


def _axes_info(model, *, input_axes=None):
    from .torch import (
        FlowBlockModule,
        GradBlockModule,
        JVPBlockModule,
        LoopModule,
        MoEBlockModule,
        RouteBlockModule,
        TTTBlockModule,
    )
    from .types import (
        FLOW_BLOCK_OP,
        GRAD_BLOCK_OP,
        JVP_BLOCK_OP,
        LOOP_OP,
        MOE_BLOCK_OP,
        ROUTE_BLOCK_OP,
        TTT_BLOCK_OP,
    )

    if input_axes is None:
        axes = {}
        for name, entry in model.plan.inputs.items():
            rank = len(entry["shape"])
            if rank == 3 or (rank == 2 and entry["dtype"] in {"int32", "int64"}):
                axes[f"input:{name}"] = 1
            elif rank == 5:
                axes[f"input:{name}"] = 2
        if not axes:
            raise HNDLError(
                "E_UNSUPPORTED",
                "incremental graphs require rank-3 sequence inputs, rank-2 token IDs, or rank-5 video inputs",
            )
    else:
        axes = dict(input_axes)
    stateful = False
    for node in model.plan.nodes:
        layer = model.nodes["n_" + node.id]
        if node.op == LOOP_OP and isinstance(layer, LoopModule):
            streaming = [port for port, ref in node.inputs.items() if ref in axes]
            body_input_axes = {f"input:{port}": axes[node.inputs[port]] for port in streaming}
            body_axes, body_stateful = _axes_info(layer.body, input_axes=body_input_axes)
            layer._hndl_stream_input_axes = body_input_axes
            if body_stateful:
                if not streaming:
                    raise HNDLError("E_UNSUPPORTED", f"cached node {node.id!r} must consume a sequence")
                stateful = True
            for port, shape in node.output_shapes.items():
                body_out_ref = layer.body.plan.outputs[port]["ref"]
                if body_out_ref in body_axes:
                    body_axis = body_axes[body_out_ref]
                    expected_rank = 5 if body_axis == 2 else 3
                    if len(shape) != expected_rank:
                        raise HNDLError("E_UNSUPPORTED", f"loop {node.id!r} must preserve the sequence axis")
                    axes[f"node:{node.id}/{port}"] = body_axis
            continue
        if node.op == MOE_BLOCK_OP and isinstance(layer, MoEBlockModule):
            streaming = [port for port, ref in node.inputs.items() if ref in axes]
            if not streaming:
                continue
            if layer.granularity != "token":
                raise HNDLError(
                    "E_UNSUPPORTED",
                    f"moe_block {node.id!r} with granularity={layer.granularity!r} has no verified incremental sequence contract",
                )
            # Tokenwise moe_block flattens [B, T, D] -> [B*T, D] so experts must be stateless tokenwise ops.
            for sub in layer.experts[0].plan.nodes:
                sub_layer = layer.experts[0].nodes["n_" + sub.id]
                if getattr(sub_layer, "_supports_inference_cache", False) or sub.op in (LOOP_OP, GRAD_BLOCK_OP, JVP_BLOCK_OP):
                    raise HNDLError(
                        "E_UNSUPPORTED",
                        f"moe_block {node.id!r} containing stateful or looped expert ops has no incremental sequence contract",
                    )
            input_shape = node.input_shapes[streaming[0]]
            out_shape = node.output_shapes["out"]
            if len(out_shape) != 3 or out_shape[1] != input_shape[1]:
                raise HNDLError("E_UNSUPPORTED", f"moe_block {node.id!r} must preserve the sequence axis")
            axes[f"node:{node.id}/out"] = 1
            continue
        if node.op == ROUTE_BLOCK_OP and isinstance(layer, RouteBlockModule):
            streaming = [port for port, ref in node.inputs.items() if ref in axes]
            if not streaming:
                continue
            if layer.granularity != "token":
                raise HNDLError(
                    "E_UNSUPPORTED",
                    f"route_block {node.id!r} with granularity={layer.granularity!r} has no verified incremental sequence contract",
                )
            if "x" not in streaming or "route_ids" not in streaming:
                raise HNDLError(
                    "E_UNSUPPORTED",
                    f"route_block {node.id!r} requires sequence inputs on both 'x' and 'route_ids'",
                )
            for port, per_tok in zip(layer.const_ports, layer._const_per_token):
                if per_tok and port not in streaming:
                    raise HNDLError(
                        "E_UNSUPPORTED",
                        f"route_block {node.id!r} per-token const port {port!r} must carry the sequence axis",
                    )
                if not per_tok and port in streaming:
                    raise HNDLError(
                        "E_UNSUPPORTED",
                        f"route_block {node.id!r} per-sample const port {port!r} cannot vary along the sequence axis",
                    )

            def _check_stateless_branch(graph_mod):
                for sub in graph_mod.plan.nodes:
                    sub_layer = graph_mod.nodes["n_" + sub.id]
                    if getattr(sub_layer, "_supports_inference_cache", False) or sub.op == LOOP_OP:
                        raise HNDLError(
                            "E_UNSUPPORTED",
                            f"route_block {node.id!r} containing stateful or looped branch ops has no incremental sequence contract",
                        )
                    if sub.op == MOE_BLOCK_OP and isinstance(sub_layer, MoEBlockModule):
                        _check_stateless_branch(sub_layer.experts[0])
                    elif sub.op == ROUTE_BLOCK_OP and isinstance(sub_layer, RouteBlockModule):
                        for nested_br in sub_layer.branches:
                            _check_stateless_branch(nested_br)
                    elif sub.op == TTT_BLOCK_OP and isinstance(sub_layer, TTTBlockModule):
                        raise HNDLError(
                            "E_UNSUPPORTED",
                            f"route_block {node.id!r} containing ttt_block {sub.id!r} has no incremental sequence contract",
                        )
                    elif sub.op == FLOW_BLOCK_OP and isinstance(sub_layer, FlowBlockModule):
                        raise HNDLError(
                            "E_UNSUPPORTED",
                            f"route_block {node.id!r} containing flow_block {sub.id!r} has no incremental sequence contract",
                        )
                    elif sub.op == GRAD_BLOCK_OP and isinstance(sub_layer, GradBlockModule):
                        raise HNDLError(
                            "E_UNSUPPORTED",
                            f"route_block {node.id!r} containing grad_block {sub.id!r} has no incremental sequence contract",
                        )
                    elif sub.op == JVP_BLOCK_OP and isinstance(sub_layer, JVPBlockModule):
                        raise HNDLError(
                            "E_UNSUPPORTED",
                            f"route_block {node.id!r} containing jvp_block {sub.id!r} has no incremental sequence contract",
                        )

            for branch in layer.branches:
                _check_stateless_branch(branch)
            x_shape = node.input_shapes["x"]
            for port, out_shape in node.output_shapes.items():
                if len(out_shape) != 3 or out_shape[1] != x_shape[1]:
                    raise HNDLError("E_UNSUPPORTED", f"route_block {node.id!r} must preserve the sequence axis")
                axes[f"node:{node.id}/{port}"] = 1
            continue
        if node.op == TTT_BLOCK_OP and isinstance(layer, TTTBlockModule):
            streaming = [port for port, ref in node.inputs.items() if ref in axes]
            if not streaming:
                raise HNDLError("E_UNSUPPORTED", f"cached node {node.id!r} must consume a sequence")
            if set(streaming) != set(node.inputs):
                raise HNDLError(
                    "E_UNSUPPORTED",
                    f"incremental ttt_block {node.id!r} requires sequence inputs on all connected ports",
                )
            q_shape = node.input_shapes["q"]
            out_shape = node.output_shapes["out"]
            if len(out_shape) != 3 or out_shape[1] != q_shape[1]:
                raise HNDLError("E_UNSUPPORTED", f"ttt_block {node.id!r} must preserve the sequence axis")
            stateful = True
            axes[f"node:{node.id}/out"] = 1
            continue
        if node.op == FLOW_BLOCK_OP and isinstance(layer, FlowBlockModule):
            raise HNDLError(
                "E_UNSUPPORTED",
                f"flow_block {node.id!r} has no incremental forward sequence contract; use block.inverse() or invert_flow() for KV-cached sampling",
            )
        if node.op == GRAD_BLOCK_OP and isinstance(layer, GradBlockModule):
            raise HNDLError(
                "E_UNSUPPORTED",
                f"grad_block {node.id!r} has no incremental sequence contract under InferenceCache",
            )
        if node.op == JVP_BLOCK_OP and isinstance(layer, JVPBlockModule):
            raise HNDLError(
                "E_UNSUPPORTED",
                f"jvp_block {node.id!r} has no incremental sequence contract under InferenceCache",
            )
        if getattr(layer, "_subgraph_plan", None) is not None and hasattr(layer, "submodel"):
            streaming = [port for port, ref in node.inputs.items() if ref in axes]
            sub_input_axes = {f"input:{port}": axes[node.inputs[port]] for port in streaming}
            sub_axes, sub_stateful = _axes_info(layer.submodel, input_axes=sub_input_axes)
            layer._hndl_stream_input_axes = sub_input_axes
            if sub_stateful:
                if not streaming:
                    raise HNDLError("E_UNSUPPORTED", f"cached node {node.id!r} must consume a sequence")
                stateful = True
            for port, shape in node.output_shapes.items():
                sub_out_ref = layer.submodel.plan.outputs[port]["ref"]
                if sub_out_ref in sub_axes:
                    axes[f"node:{node.id}/{port}"] = sub_axes[sub_out_ref]
            continue
        alias = model.plan.registry.by_identity(node.op).alias
        cached = getattr(layer, "_supports_inference_cache", False)
        builtin = type(layer).__module__.startswith(("hndl.operators.", "torch.nn."))
        if not ((builtin and (cached or alias in _TOKENWISE))
                or getattr(layer, "_hndl_streaming_safe", False)):
            raise HNDLError("E_UNSUPPORTED", f"{alias} {node.id!r} has no verified incremental sequence contract")
        streaming = [port for port, ref in node.inputs.items() if ref in axes]
        if alias == "parameter":
            # Parameter emits a static [B, *shape] tensor independent of streaming chunk length.
            continue
        if not streaming:
            if cached:
                raise HNDLError("E_UNSUPPORTED", f"cached node {node.id!r} must consume a sequence")
            continue
        stream_axes = {axes[node.inputs[port]] for port in streaming}
        if len(stream_axes) != 1:
            raise HNDLError("E_UNSUPPORTED", f"{alias} {node.id!r} received conflicting streaming axes")
        stream_axis = next(iter(stream_axes))
        input_shape = node.input_shapes[streaming[0]]
        if alias == "sdpa":
            if stream_axis != 1:
                raise HNDLError("E_UNSUPPORTED", f"incremental sdpa {node.id!r} requires rank-3 sequence inputs")
            if not getattr(layer, "causal", False):
                raise HNDLError("E_UNSUPPORTED", f"incremental sdpa {node.id!r} requires causal=True")
            if ("path_w" in node.inputs) != ("path_beta" in node.inputs):
                raise HNDLError("E_ARGUMENT", f"incremental sdpa {node.id!r} requires path_w and path_beta together")
            if "attn_bias" in node.inputs:
                raise HNDLError("E_UNSUPPORTED", f"incremental sdpa {node.id!r} does not support explicit attn_bias")
            if set(streaming) != set(node.inputs):
                raise HNDLError("E_UNSUPPORTED", f"incremental sdpa {node.id!r} requires sequence inputs on all connected ports")
        elif alias in {"ema_scan", "delta_scan", "log_linear_scan", "mesa_scan"}:
            if stream_axis != 1:
                raise HNDLError("E_UNSUPPORTED", f"incremental {alias} {node.id!r} requires rank-3 sequence inputs")
            if set(streaming) != set(node.inputs):
                raise HNDLError("E_UNSUPPORTED", f"incremental {alias} {node.id!r} requires sequence inputs on all connected ports")
        elif alias in {"cumsum", "shift"}:
            if not cached and (layer.dim % len(input_shape)) in {0, stream_axis}:
                raise HNDLError("E_UNSUPPORTED", f"incremental {alias} cannot mix the batch or sequence axis")
        elif alias in {"flip", "slice"}:
            if (layer.dim % len(input_shape)) in {0, stream_axis}:
                raise HNDLError("E_UNSUPPORTED", f"incremental {alias} cannot mix the batch or sequence axis")
        elif alias == "repeat":
            if (layer.dim % len(input_shape)) in {0, stream_axis}:
                raise HNDLError("E_UNSUPPORTED", "incremental repeat cannot mix the batch or sequence axis")
        elif alias in {"broadcast_sub", "broadcast_div"}:
            if len(streaming) == 1:
                other = "b" if streaming[0] == "a" else "a"
                if node.input_shapes[other][stream_axis] != 1:
                    raise HNDLError(
                        "E_UNSUPPORTED",
                        f"incremental {alias} non-streaming operand must have extent 1 along the sequence axis",
                    )
        elif alias in {"rfft", "irfft"}:
            rank = len(input_shape)
            if any((d % rank) in {0, stream_axis} for d in layer.dims):
                raise HNDLError("E_UNSUPPORTED", f"incremental {alias} cannot mix the batch or sequence axis")
            if alias == "irfft" and len(streaming) != len(node.inputs):
                raise HNDLError("E_UNSUPPORTED", "incremental irfft requires both real and imag to carry the sequence axis")
        elif alias == "rope":
            if (
                stream_axis != 1
                or getattr(layer, "spatial_shape", (0, 0)) != (0, 0)
                or getattr(layer, "grid_shape", ())
                or getattr(layer, "axes_dims", ())
                or getattr(layer, "skip_prefix", 0) > 0
                or getattr(layer, "mode", "axial") != "axial"
                or getattr(layer, "rope_scaling", "none") == "yarn"
                or "coords" in node.inputs
            ):
                raise HNDLError(
                    "E_UNSUPPORTED",
                    f"incremental rope {node.id!r} requires a length-independent, one-dimensional axial frequency schedule",
                )
        elif alias in {"split", "chunk", "concat", "softmax", "l2_norm"}:
            axis = getattr(layer, "dim", getattr(layer, "axis", -1))
            rank = len(input_shape)
            if axis % rank in {0, stream_axis}:
                raise HNDLError("E_UNSUPPORTED", f"incremental {alias} cannot mix the batch or sequence axis")
            if alias == "concat" and len(streaming) != len(node.inputs):
                raise HNDLError("E_UNSUPPORTED", f"incremental {alias} requires all inputs to carry the sequence axis")
        elif alias == "stack":
            out_rank = len(node.output_shapes["out"])
            axis = layer.axis + out_rank if layer.axis < 0 else layer.axis
            if axis in {0, stream_axis}:
                raise HNDLError("E_UNSUPPORTED", "incremental stack cannot mix the batch or sequence axis")
            if len(streaming) != len(node.inputs):
                raise HNDLError("E_UNSUPPORTED", "incremental stack requires all inputs to carry the sequence axis")
        elif alias == "sinkhorn":
            if stream_axis >= len(input_shape) - 2:
                raise HNDLError("E_UNSUPPORTED", "incremental sinkhorn cannot mix the batch or sequence axis")
        elif alias == "birkhoff_mix":
            if stream_axis != 1 or len(input_shape) < 3:
                raise HNDLError("E_UNSUPPORTED", "incremental birkhoff_mix requires a sequence axis")
        elif alias == "query_merge":
            if stream_axis != 1 or len(input_shape) < 3 or len(streaming) != len(node.inputs):
                raise HNDLError("E_UNSUPPORTED", "incremental query_merge requires all inputs to carry the sequence axis")
        elif alias == "matmul":
            if stream_axis >= len(input_shape) - 2 or len(streaming) != len(node.inputs):
                raise HNDLError("E_UNSUPPORTED", "incremental matmul cannot mix the batch or sequence axis")
        elif alias == "einsum":
            a_sub, b_sub, out_sub = layer._a_sub, layer._b_sub, layer._out_sub
            if len(streaming) == 2:
                valid_stream = (
                    len(a_sub) > stream_axis
                    and len(b_sub) > stream_axis
                    and len(out_sub) > stream_axis
                    and b_sub[stream_axis] == a_sub[stream_axis]
                    and out_sub[stream_axis] == a_sub[stream_axis]
                    and a_sub.count(a_sub[stream_axis]) == 1
                    and b_sub.count(a_sub[stream_axis]) == 1
                    and out_sub.count(a_sub[stream_axis]) == 1
                )
            else:
                s_sub, c_sub = (a_sub, b_sub) if streaming[0] == "a" else (b_sub, a_sub)
                valid_stream = (
                    len(s_sub) > stream_axis
                    and len(out_sub) > stream_axis
                    and out_sub[stream_axis] == s_sub[stream_axis]
                    and s_sub[stream_axis] not in c_sub
                    and s_sub.count(s_sub[stream_axis]) == 1
                    and out_sub.count(s_sub[stream_axis]) == 1
                )
            if not valid_stream:
                raise HNDLError(
                    "E_UNSUPPORTED",
                    f"incremental einsum {node.id!r} cannot contract or mix the batch or sequence axis",
                )
        elif alias == "transpose":
            if layer.dim0 in {0, stream_axis} or layer.dim1 in {0, stream_axis}:
                raise HNDLError("E_UNSUPPORTED", "incremental transpose cannot mix the batch or sequence axis")
        elif alias in {"sum", "mean"}:
            if layer.dim in {0, stream_axis}:
                raise HNDLError("E_UNSUPPORTED", f"incremental {alias} cannot mix the batch or sequence axis")
        elif alias == "learned_scale":
            if layer.gamma.ndim > stream_axis and layer.gamma.shape[stream_axis] != 1:
                raise HNDLError("E_UNSUPPORTED", "incremental learned_scale cannot depend on sequence length")
        elif alias == "adaln_zero":
            if stream_axis != 1:
                raise HNDLError("E_UNSUPPORTED", f"incremental adaln_zero {node.id!r} requires rank-3 sequence inputs")
            if len(node.input_shapes["cond"]) == 3 and len(streaming) != 2:
                raise HNDLError(
                    "E_UNSUPPORTED",
                    f"adaln_zero {node.id!r} with rank-3 cond requires both x and cond to stream along the sequence axis",
                )
        elif alias == "conv1d":
            if stream_axis != 1 or not (layer.causal and layer.channels_last and layer.stride[0] == 1):
                raise HNDLError(
                    "E_UNSUPPORTED",
                    "incremental conv1d requires causal=True, channels_last=True, and stride=1",
                )
        elif alias == "conv3d":
            if stream_axis != 2 or not (layer.causal_temporal and layer.stride[0] == 1):
                raise HNDLError(
                    "E_UNSUPPORTED",
                    "incremental conv3d requires rank-5 inputs streaming on axis 2 with causal_temporal=True and temporal stride 1",
                )
        elif alias == "upsample":
            sf = getattr(layer, "scale_factors", ())
            scale_t = sf[0] if len(sf) == 3 else getattr(layer, "_int_scale_factor", 2)
            if stream_axis != 2 or len(input_shape) != 5 or scale_t != 1 or layer.mode != "nearest":
                raise HNDLError(
                    "E_UNSUPPORTED",
                    f"incremental upsample {node.id!r} requires rank-5 inputs with temporal scale 1 and mode='nearest'",
                )
        if cached:
            stateful = True
        for port, shape in node.output_shapes.items():
            tokenwise_ids = (stream_axis == 1 and len(input_shape) == len(shape) == 2
                             and alias in {"cast", "identity", "dropout", "int_remap", "ngram_hash"})
            quantize_vq_ids = (
                stream_axis == 1
                and alias == "quantize"
                and port == "indices"
                and len(shape) == len(input_shape) - 1
                and len(shape) >= 2
            )
            if stream_axis == 2:
                rank_ok = len(shape) == 5
            else:
                rank_ok = (len(shape) == 3) if alias == "adaptive_norm" else (len(shape) >= 3)
            if (not rank_ok and not tokenwise_ids and not quantize_vq_ids) or shape[stream_axis] != input_shape[stream_axis]:
                raise HNDLError("E_UNSUPPORTED", f"{alias} {node.id!r} must preserve the sequence axis")
            axes[f"node:{node.id}/{port}"] = stream_axis
    return axes, stateful


def _axes(model):
    axes, stateful = _axes_info(model)
    if not stateful:
        raise HNDLError("E_UNSUPPORTED", "the graph has no incremental stateful operator")
    return axes


def _shape(expected, ref, axes, count):
    if ref not in axes or not isinstance(expected, tuple):
        return expected
    result = list(expected)
    result[axes[ref]] = count
    return tuple(result)


def _check(model, value, expected, dtype, port, ref, axes, count, batch):
    if ref in axes:
        port = (port[0], _shape(port[1], ref, axes, count), port[2])
    model._check(value, _shape(expected, ref, axes, count), dtype, port, batch)


def _checked(model, inputs, cache, axes, count):
    leading = inputs[0]
    batch = leading.shape[0] if isinstance(leading, torch.Tensor) and leading.ndim else None
    _, _, incoming, nodes, outgoing = model._resolve_shapes(batch)
    values = {}
    for (_, ref, expected, dtype, port), value in zip(incoming, inputs):
        _check(model, value, expected, dtype, port, ref, axes, count, batch)
        values[ref] = value
    for layer, ins, outs, ports, port_set, node_id in nodes:
        bound = []
        for ref, expected, dtype, port in ins:
            value = values[ref]
            _check(model, value, expected, dtype, port, ref, axes, count, batch)
            bound.append(value)
        try:
            result = (layer(*bound, cache=cache, node_id=node_id)
                      if getattr(layer, "_supports_inference_cache", False) else layer(*bound))
        except Exception as error:
            model._annotate_failure(node_id, error, bound, batch, after_validation=False)
            raise
        for (ref, expected, dtype, port), value in zip(outs, model._split_result(result, ports, port_set, node_id)):
            _check(model, value, expected, dtype, port, ref, axes, count, batch)
            values[ref] = value
    results = {}
    for name, ref, expected, dtype, port in outgoing:
        value = values[ref]
        _check(model, value, expected, dtype, port, ref, axes, count, batch)
        results[name] = value
    return next(iter(results.values())) if model._single_output else results


def execute_nested(model, inputs, cache, *, single=False, input_axes=None):
    """Run a loop body or registered subgraph inside an already-active InferenceCache session."""
    from . import torch as runtime
    from .prepared import execution_module

    generation = runtime._watch_generation
    token = (model._preparation_epoch, generation)
    if getattr(model, "_stream_token", None) != token:
        axes, _ = _axes_info(model, input_axes=input_axes)
        model._stream_axes = axes
        object.__setattr__(model, "_stream_executor", execution_module(model, cached=True))
        model._stream_validated = set()
        model._stream_token = token
    axes = model._stream_axes
    counts = {value.shape[axes[f"input:{name}"]]
              for name, value in zip(model._input_names, inputs) if f"input:{name}" in axes}
    if counts:
        if len(counts) != 1 or next(iter(counts)) < 1:
            raise HNDLError("E_RUNTIME", "incremental sequence inputs must have the same positive chunk length")
        count = next(iter(counts))
    else:
        count = 0
    signature = model._signature(inputs)
    if signature not in model._stream_validated:
        result = _checked(model, inputs, cache, axes, count)
        if len(model._stream_validated) >= 64:
            model._stream_validated.clear()
        model._stream_validated.add(signature)
    else:
        exec_mod = model._stream_executor
        if (exec_mod._can_direct_forward
                and not any(exec_mod._hook_dicts)
                and not _get_tracing_state()):
            result = exec_mod._forward_fast(cache, *inputs)
        else:
            result = exec_mod.forward(cache, *inputs)
    if model._single_output:
        return result if single else runtime.OutputDict({next(iter(model.plan.outputs)): result})
    return runtime.OutputDict(result)


def execute(model, inputs, cache, *, single):
    """Validate a streaming signature once, then call its generated executor."""
    from . import torch as runtime
    from .inference import InferenceCache
    from .prepared import execution_module

    if not isinstance(cache, InferenceCache):
        raise HNDLError("E_RUNTIME", "cache must be an InferenceCache instance")
    if runtime._is_compiling():
        raise HNDLError("E_UNSUPPORTED", "incremental decoding is eager-only; compile the full-sequence executor separately")
    cache._begin_call(model, inputs)
    success = False
    try:
        generation = runtime._watch_generation
        token = (model._preparation_epoch, generation)
        stores_already_checked = (
            cache._graph_guard is not None
            and cache._stream_verified_token == token
        )
        if getattr(model, "_stream_token", None) != token or (
            not stores_already_checked and model._stores_changed()
        ):
            model._verify_state("build")
            model._stream_axes = _axes(model)
            object.__setattr__(model, "_stream_executor", execution_module(model, cached=True))
            model._stream_validated = set()
            model._stream_token = token
        axes = model._stream_axes
        if len(inputs) == 1:
            axis = axes.get(f"input:{model._input_names[0]}")
            count = inputs[0].shape[axis] if axis is not None else 0
            if count < 1:
                raise HNDLError("E_RUNTIME", "incremental sequence inputs must have the same positive chunk length")
        else:
            counts = {value.shape[axes[f"input:{name}"]]
                      for name, value in zip(model._input_names, inputs) if f"input:{name}" in axes}
            if len(counts) != 1 or next(iter(counts)) < 1:
                raise HNDLError("E_RUNTIME", "incremental sequence inputs must have the same positive chunk length")
            count = next(iter(counts))
        signature = model._signature(inputs)
        if signature not in model._stream_validated:
            result = _checked(model, inputs, cache, axes, count)
            model._verify_state("forward")
            model._state_checked(runtime._watch_generation)
            if len(model._stream_validated) >= 64:
                model._stream_validated.clear()
            model._stream_validated.add(signature)
        else:
            exec_mod = model._stream_executor
            if (exec_mod._can_direct_forward
                    and not any(exec_mod._hook_dicts)
                    and not _get_tracing_state()):
                result = exec_mod._forward_fast(cache, *inputs)
            else:
                result = exec_mod.forward(cache, *inputs)
            if generation != runtime._watch_generation:
                model._verify_state("forward")
                model._state_checked(runtime._watch_generation)
        if cache._graph_guard is not None and generation == runtime._watch_generation:
            cache._stream_verified_token = token
        success = True
        if model._single_output:
            return result if single else runtime.OutputDict({next(iter(model.plan.outputs)): result})
        return runtime.OutputDict(result)
    finally:
        cache._end_call(success)
