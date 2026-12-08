"""Standalone zero-dependency PyTorch code generation from ResolvedPlan."""

from __future__ import annotations

import keyword
from typing import TYPE_CHECKING

from .errors import HNDLError
from ._source_bundle import SourceBundle
from .types import LOOP_OP, _has_loop, plain
from ._version import __version__

if TYPE_CHECKING:
    from .types import ResolvedPlan


def _constructor(spec, node, kwargs, bundle, submodels) -> str:
    """Return the PyTorch expression that constructs this node."""
    alias = spec.alias if spec.module.__module__.startswith("hndl.operators.") else ""
    if alias == "linear" and not kwargs.get("equalized") and not kwargs.get("spectral_norm"):
        in_f = kwargs["in_features"]
        out_f = kwargs["out_features"]
        bias = kwargs.get("bias", True)
        return f"nn.Linear({in_f}, {out_f}, bias={bias})"

    if alias == "relu":
        return "nn.ReLU()"

    if alias == "gelu":
        approx = kwargs.get("approximate", "none")
        return f"nn.GELU(approximate={repr(approx)})"

    if alias == "silu":
        return "nn.SiLU()"

    if alias == "sigmoid":
        return "nn.Sigmoid()"

    if alias == "tanh":
        return "nn.Tanh()"

    if alias == "dropout":
        p = kwargs.get("p", 0.5)
        return f"nn.Dropout(p={p})"

    if alias == "embedding":
        num_emb = kwargs.get("num_embeddings")
        emb_dim = kwargs.get("dim") or kwargs.get("embedding_dim")
        return f"nn.Embedding({num_emb}, {emb_dim})"

    if alias == "flatten":
        start_dim = kwargs.get("start_dim", 1)
        end_dim = kwargs.get("end_dim", -1)
        return f"nn.Flatten(start_dim={start_dim}, end_dim={end_dim})"

    if alias == "layer_norm":
        norm_shape = kwargs.get("D") or kwargs.get("normalized_shape") or node.input_shapes.get("x", [None])[-1]
        eps = kwargs.get("eps", 1e-5)
        elementwise_affine = kwargs.get("affine", kwargs.get("elementwise_affine", True))
        bias = kwargs.get("bias", True)
        return f"nn.LayerNorm({norm_shape}, eps={eps}, elementwise_affine={elementwise_affine}, bias={bias})"

    if alias == "rms_norm" and not kwargs.get("zero_centered"):
        norm_shape = kwargs.get("D") or kwargs.get("normalized_shape") or node.input_shapes.get("x", [None])[-1]
        eps = kwargs.get("eps", 1e-6)
        elementwise_affine = kwargs.get("affine", kwargs.get("elementwise_affine", True))
        return f"nn.RMSNorm({norm_shape}, eps={eps}, elementwise_affine={elementwise_affine})"

    inner_plan = getattr(spec.module, "_subgraph_plan", None)
    if inner_plan is not None:
        sub_cls_name = f"Submodel_{spec.alias}"
        if sub_cls_name not in submodels:
            submodels[sub_cls_name] = _model_source(inner_plan, sub_cls_name, bundle, submodels, True)
        return f"{sub_cls_name}()"

    if alias == "pretrained":
        raise ValueError("the model requires its registered checkpoint provider")
    cls_name = bundle.include(spec.module)
    args = ", ".join(f"{k}={v!r}" for k, v in kwargs.items())
    return f"{cls_name}({args})"


def _ref_expr(ref):
    if ref.startswith("input:"):
        return ref.removeprefix("input:")
    node, port = ref.removeprefix("node:").split("/", 1)
    return f"t_{node}_{port}"


def _custom_outputs(result, ports):
    if isinstance(result, dict) and set(result) == set(ports):
        return tuple(result[port] for port in ports)
    if isinstance(result, (tuple, list)) and len(result) == len(ports):
        return tuple(result)
    if len(ports) == 1:
        return (result,)
    raise ValueError(f"Expected values for output ports {ports}")


def _loop_cell_source() -> str:
    return "\n".join([
        "class _LoopCell(torch.nn.Module):",
        "    def __init__(self, body: torch.nn.Module):",
        "        super().__init__()",
        "        self.body = body",
        "",
        "    def forward(self, *args, **kwargs):",
        "        return self.body(*args, **kwargs)",
        "",
    ])


def _emit_loop_forward(node, output_lines, loop_count, bundle):
    nid = node.id
    state_ports = tuple(node.args["state_ports"])
    const_ports = tuple(node.args["const_ports"])
    default_steps = int(node.args["steps"])
    step_input = node.args.get("step_input")
    step_dtype = node.args.get("step_dtype", "int64")
    backprop_steps = node.args.get("backprop_steps")
    halt_port = node.args.get("halt_port")
    halt_mode = node.args.get("halt_mode", "ponder")
    halt_threshold = float(node.args.get("halt_threshold", 0.99))
    kv_mode = node.args.get("kv_mode", "per_iteration")

    out_shapes = [str(list(s)) for s in node.output_shapes.values()]
    output_lines.append(f"        # [{nid}] loop(x{default_steps}) -> shape {', '.join(out_shapes)}")
    if loop_count == 1:
        output_lines.append("        if loop_steps is None:")
        output_lines.append(f"            _steps = {default_steps}")
        output_lines.append("        elif isinstance(loop_steps, dict):")
        output_lines.append(f"            _steps = int(loop_steps.get({nid!r}, {default_steps}))")
        output_lines.append("        else:")
        output_lines.append("            _steps = int(loop_steps)")
    else:
        output_lines.append("        if loop_steps is None:")
        output_lines.append(f"            _steps = {default_steps}")
        output_lines.append("        elif isinstance(loop_steps, dict):")
        output_lines.append(f"            _steps = int(loop_steps.get({nid!r}, {default_steps}))")
        output_lines.append("        else:")
        output_lines.append("            raise ValueError('Multiple loop nodes require a dict for loop_steps')")
    output_lines.append("        if _steps < 1:")
    output_lines.append("            raise ValueError('loop_steps must be a positive integer')")

    for port in state_ports:
        output_lines.append(f"        _s_{nid}_{port} = {_ref_expr(node.inputs[port])}")
    for port in const_ports:
        output_lines.append(f"        _c_{nid}_{port} = {_ref_expr(node.inputs[port])}")

    if backprop_steps is not None:
        output_lines.append(
            f"        _ng_until = (_steps - {backprop_steps}) if (self.training and torch.is_grad_enabled() and _steps > {backprop_steps}) else 0"
        )
        output_lines.append("        _grad_was_enabled = torch.is_grad_enabled()")
    if halt_port is not None:
        output_lines.append(f"        _use_early = ({halt_mode == 'early_exit'!r}) and (not self.training)")
        output_lines.append("        _rem = None")
        output_lines.append("        _accum = None")
        output_lines.append("        _cum_halt = None")
        output_lines.append("        _halted = None")
    kv_ctx_name = None
    if kv_mode == "reuse_first":
        from .inference import _kv_reuse_ctx
        kv_ctx_name = f"{bundle.include(_kv_reuse_ctx)}()"
        output_lines.append("        _kv_store = {}")

    body_in_names = list(node.body.inputs.keys())
    body_out_names = list(node.body.outputs.keys())
    nested_loop = _has_loop(node.body.nodes)
    first_state_var = f"_s_{nid}_{state_ports[0]}"

    output_lines.append("        for _step in range(_steps):")
    if backprop_steps is not None:
        output_lines.append("            if _ng_until > 0 and _step == _ng_until:")
        for port in state_ports:
            output_lines.append(f"                _s_{nid}_{port} = _s_{nid}_{port}.detach()")
        if halt_port is not None:
            output_lines.append("                if _rem is not None:")
            output_lines.append("                    _rem = _rem.detach()")
            output_lines.append("                if _accum is not None:")
            output_lines.append("                    _accum = [_a.detach() for _a in _accum]")
    if step_input is not None:
        dt_expr = "torch.int64" if step_dtype == "int64" else f"{first_state_var}.dtype"
        output_lines.append(
            f"            _step_t = torch.full(({first_state_var}.shape[0], 1), _step, device={first_state_var}.device, dtype={dt_expr})"
        )
    call_parts = []
    for pname in body_in_names:
        if pname in state_ports:
            call_parts.append(f"_s_{nid}_{pname}")
        elif pname in const_ports:
            call_parts.append(f"_c_{nid}_{pname}")
        else:
            call_parts.append("_step_t")
    if nested_loop:
        call_parts.append("loop_steps=loop_steps if isinstance(loop_steps, dict) else None")
    body_call = f"self.nodes['n_{nid}']({', '.join(call_parts)})"

    indent = "            "
    if kv_ctx_name is not None:
        output_lines.append(f"{indent}_kv_tok = {kv_ctx_name}.set(('record' if _step == 0 else 'reuse', _kv_store, {{}}))")
        output_lines.append(f"{indent}try:")
        indent += "    "
    if backprop_steps is not None:
        output_lines.append(f"{indent}with torch.set_grad_enabled(_grad_was_enabled and _step >= _ng_until):")
        indent += "    "
    output_lines.append(f"{indent}_body_out = {body_call}")
    if kv_ctx_name is not None:
        # Unwind try block back to loop body indent
        try_indent = "            "
        output_lines.append(f"{try_indent}finally:")
        output_lines.append(f"{try_indent}    {kv_ctx_name}.reset(_kv_tok)")

    if len(body_out_names) == 1:
        output_lines.append("            _next_states = [_body_out]")
        if halt_port is not None:
            output_lines.append("            _halt_val = None")
    else:
        unpack_vars = ", ".join(f"_bo_{p}" for p in body_out_names)
        output_lines.append(f"            {unpack_vars} = _body_out")
        output_lines.append("            _next_states = [" + ", ".join(f"_bo_{p}" for p in state_ports) + "]")
        if halt_port is not None:
            output_lines.append(f"            _halt_val = _bo_{halt_port}")

    if halt_port is None:
        for idx, port in enumerate(state_ports):
            output_lines.append(f"            _s_{nid}_{port} = _next_states[{idx}]")
    else:
        output_lines.append("            _h_prob = _halt_val.clamp(0.0, 1.0)")
        output_lines.append("            if _use_early:")
        output_lines.append("                if _rem is None:")
        output_lines.append("                    _rem = torch.ones_like(_h_prob)")
        output_lines.append("                    _cum_halt = torch.zeros_like(_h_prob)")
        output_lines.append("                    _halted = torch.zeros(_h_prob.shape, dtype=torch.bool, device=_h_prob.device)")
        output_lines.append("                _prev_states = [" + ", ".join(f"_s_{nid}_{p}" for p in state_ports) + "]")
        output_lines.append("                _already = _halted")
        for idx, port in enumerate(state_ports):
            output_lines.append("                _m = _already")
            output_lines.append(f"                while _m.ndim < _next_states[{idx}].ndim:")
            output_lines.append("                    _m = _m.unsqueeze(-1)")
            output_lines.append(f"                _s_{nid}_{port} = torch.where(_m, _prev_states[{idx}], _next_states[{idx}])")
        output_lines.append("                _p_t = _rem * _h_prob")
        output_lines.append("                _cum_halt = _cum_halt + _p_t")
        output_lines.append("                _rem = _rem - _p_t")
        output_lines.append(f"                _halted = _already | (_cum_halt >= {halt_threshold!r})")
        output_lines.append("                if bool(_halted.all().item()):")
        output_lines.append("                    break")
        output_lines.append("            else:")
        output_lines.append("                if _rem is None:")
        output_lines.append("                    _rem = torch.ones_like(_h_prob)")
        output_lines.append("                if _step < _steps - 1:")
        output_lines.append("                    _p_t = _rem * _h_prob")
        output_lines.append("                    _rem = _rem - _p_t")
        output_lines.append("                else:")
        output_lines.append("                    _p_t = _rem")
        output_lines.append("                _weighted = []")
        output_lines.append("                for _ns in _next_states:")
        output_lines.append("                    _w = _p_t")
        output_lines.append("                    while _w.ndim < _ns.ndim:")
        output_lines.append("                        _w = _w.unsqueeze(-1)")
        output_lines.append("                    _weighted.append(_w * _ns)")
        output_lines.append("                if _accum is None:")
        output_lines.append("                    _accum = _weighted")
        output_lines.append("                else:")
        output_lines.append("                    _accum = [_a + _wn for _a, _wn in zip(_accum, _weighted)]")
        for idx, port in enumerate(state_ports):
            output_lines.append(f"                _s_{nid}_{port} = _next_states[{idx}]")

    if halt_port is None:
        for port in state_ports:
            output_lines.append(f"        t_{nid}_{port} = _s_{nid}_{port}")
    else:
        output_lines.append("        _final = _accum if (not _use_early) else [" + ", ".join(f"_s_{nid}_{p}" for p in state_ports) + "]")
        for idx, port in enumerate(state_ports):
            output_lines.append(f"        t_{nid}_{port} = _final[{idx}]")


def _model_source(plan, class_name, bundle, submodels, is_submodule):
    from .registry import Registry
    from .torch import _symbol_values

    registry = plan.registry or Registry.builtins()
    specs = {node.id: None if node.op == LOOP_OP else registry.by_identity(node.op) for node in plan.nodes}
    plan_has_loop = _has_loop(plan.nodes)
    direct_loop_count = sum(1 for node in plan.nodes if node.op == LOOP_OP)
    node_calls = {}
    for node in plan.nodes:
        if node.op == LOOP_OP:
            if "_LoopCell" not in submodels:
                submodels["_LoopCell"] = _loop_cell_source()
            sub_cls_name = f"Submodel_{node.id}"
            if sub_cls_name in submodels:
                sub_cls_name = f"Submodel_{class_name}_{node.id}"
            submodels[sub_cls_name] = _model_source(node.body, sub_cls_name, bundle, submodels, True)
            node_calls[node.id] = f"_LoopCell({sub_cls_name}())"
            continue
        spec = specs[node.id]
        kwargs = {name: arg.default for name, arg in spec.args.items() if arg.since is not None}
        kwargs.update(node.args)
        symbols = _symbol_values(spec, node)
        kwargs.update((name, symbols[name]) for name in spec.init_symbols)
        kwargs.update((name, dict(getattr(node, name))) for name in spec.init_shapes)
        try:
            node_calls[node.id] = _constructor(spec, node, kwargs, bundle, submodels)
        except (OSError, TypeError, ValueError, KeyError, SyntaxError) as exc:
            raise HNDLError("E_UNSUPPORTED", f"Cannot emit standalone {spec.alias}: {exc}", node=node.id) from exc

    output_lines = []
    output_lines.append(f"class {class_name}(torch.nn.Module):")
    output_lines.append("    def __init__(self):")
    output_lines.append("        super().__init__()")
    output_lines.append("        self.nodes = nn.ModuleDict()")

    if plan.nodes:
        output_lines.extend([
            "        original_dtype = torch.get_default_dtype()",
            f"        torch.set_default_dtype(torch.{plan.dtype})",
            "        try:",
        ])
        for node in plan.nodes:
            output_lines.append(f"            self.nodes['n_{node.id}'] = {node_calls[node.id]}")
        output_lines.extend([
            "        finally:",
            "            torch.set_default_dtype(original_dtype)",
            f"        self.to(dtype=torch.{plan.dtype})",
        ])

    for node in plan.nodes:
        for target, ref in node.parameter_ties.items():
            source_node, source = ref.split(".", 1)
            if target == "*" or target.endswith(".*"):
                t_prefix = "" if target == "*" else target[:-1]
                s_prefix = "" if source == "*" else source[:-1]
                output_lines.append(f"        _src, _dst = self.nodes['n_{source_node}'], self.nodes['n_{node.id}']")
                output_lines.append("        for _name, _val in (*_src.named_parameters(remove_duplicate=False), *_src.named_buffers(remove_duplicate=False)):")
                if s_prefix:
                    output_lines.append(f"            if not _name.startswith({s_prefix!r}):")
                    output_lines.append("                continue")
                output_lines.append("            _sp, _, _sa = _name.rpartition('.')")
                output_lines.append("            if _sa in getattr(_src.get_submodule(_sp) if _sp else _src, '_non_persistent_buffers_set', ()):" )
                output_lines.append("                continue")
                if s_prefix or t_prefix:
                    output_lines.append(f"            _dst_name = {t_prefix!r} + _name[{len(s_prefix)}:]")
                else:
                    output_lines.append("            _dst_name = _name")
                output_lines.append("            _dp, _, _da = _dst_name.rpartition('.')")
                output_lines.append("            setattr(_dst.get_submodule(_dp) if _dp else _dst, _da, _val)")
            elif all(p.isidentifier() and not keyword.iskeyword(p) for p in (target, source)):
                output_lines.append(f"        self.nodes['n_{node.id}'].{target} = self.nodes['n_{source_node}'].{source}")
            else:
                # ModuleList and ParameterList register numeric attribute names.
                target_module, _, target_name = f"nodes.n_{node.id}.{target}".rpartition(".")
                source_module, _, source_name = f"nodes.n_{source_node}.{source}".rpartition(".")
                output_lines.append(f"        setattr(self.get_submodule({target_module!r}), {target_name!r}, "
                                    f"getattr(self.get_submodule({source_module!r}), {source_name!r}))")

    output_lines.append("")

    from .torch import _apply_initializer, _prepare_parameter_settings
    for node in plan.nodes:
        if (not node.initialization["overrides"] and not node.trainability["overrides"]
                and node.trainability["default"] is None):
            continue
        prepare = bundle.include(_prepare_parameter_settings)
        apply = bundle.include(_apply_initializer)
        settings = (f"SimpleNamespace(id={node.id!r}, initialization={plain(node.initialization)!r}, "
                    f"trainability={plain(node.trainability)!r})")
        output_lines += [
            f"        settings = {settings}",
            "        with torch.no_grad():",
            f"            for param, name, value, flag in {prepare}(self.nodes['n_{node.id}'], settings, torch.{plan.dtype}):",
            "                if value is not None:",
            f"                    {apply}(param, value, name, settings.id)",
            "                if flag is not None:",
            "                    param.requires_grad_(flag)",
        ]

    # Forward method
    input_names = list(plan.inputs.keys())
    sig_inputs = ", ".join(input_names)
    if plan_has_loop:
        output_lines.append(f"    def forward(self, {sig_inputs}, *, loop_steps=None):")
    else:
        output_lines.append(f"    def forward(self, {sig_inputs}):")

    for node in plan.nodes:
        if node.op == LOOP_OP:
            _emit_loop_forward(node, output_lines, direct_loop_count, bundle)
            continue
        spec = specs[node.id]
        port_order = spec.input_ports_for(node.args)
        call_args = ", ".join(_ref_expr(node.inputs[port]) for port in port_order)
        call_expr = f"self.nodes['n_{node.id}']({call_args})"

        out_shapes = [str(list(s)) for s in node.output_shapes.values()]
        shape_comment = f"# [{node.id}] {spec.alias} -> shape {', '.join(out_shapes)}"
        output_lines.append(f"        {shape_comment}")

        out_vars = ", ".join(f"t_{node.id}_{port}" for port in node.outputs)
        if spec.module.__module__.startswith("hndl.operators.") or getattr(spec.module, "_subgraph_plan", None):
            if len(node.outputs) == 1 and spec.returns_tuple(node.args):
                out_vars += ","
            output_lines.append(f"        {out_vars} = {call_expr}")
        else:
            split = bundle.include(_custom_outputs)
            output_lines.append(f"        {out_vars}, = {split}({call_expr}, {tuple(node.outputs)!r})")

    outputs = {name: _ref_expr(entry["ref"]) for name, entry in plan.outputs.items()}
    if len(outputs) == 1:
        result = next(iter(outputs.values()))
    elif is_submodule:
        result = "(" + ", ".join(outputs.values()) + ")"
    else:
        result = "{" + ", ".join(f"{name!r}: {expr}" for name, expr in outputs.items()) + "}"
    output_lines.append(f"        return {result}")

    output_lines.append("")
    return "\n".join(output_lines)


def to_python_source(plan: ResolvedPlan, class_name: str = "Model", *, is_submodule: bool = False) -> str:
    """Emit a standalone, self-contained PyTorch module from a resolved plan."""
    if not class_name.isidentifier() or keyword.iskeyword(class_name):
        raise ValueError("class_name must be a Python identifier")
    bundle = SourceBundle()
    submodels = {}
    model = _model_source(plan, class_name, bundle, submodels, is_submodule)
    return "\n".join([
        f"# Generated by HNDL v{__version__}; standalone PyTorch model",
        "from __future__ import annotations",
        "from types import SimpleNamespace",
        "import torch",
        "from torch import nn",
        "",
        *bundle.render(), *submodels.values(), model,
    ])
