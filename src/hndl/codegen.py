"""Standalone zero-dependency PyTorch code generation from ResolvedPlan."""

from __future__ import annotations

import keyword
from typing import TYPE_CHECKING

from .errors import HNDLError
from ._source_bundle import SourceBundle
from .types import (EXTERNAL_OUTPUT, FLOW_BLOCK_OP, GRAD_BLOCK_OP, JVP_BLOCK_OP, LOOP_OP, MOE_BLOCK_OP,
                    ROUTE_BLOCK_OP, STRUCTURED_OPS, TTT_BLOCK_OP, _collect_loop_defaults, _has_loop,
                    _resolve_loop_steps, jvp_primal_ports, jvp_tangent_ports, moe_block_router_dim, plain)
from ._version import __version__

if TYPE_CHECKING:
    from .types import ResolvedPlan


def _constructor(spec, node, kwargs, bundle, submodels) -> str:
    """Return the PyTorch expression that constructs this node."""
    alias = spec.alias if spec.module.__module__.startswith("hndl.operators.") else ""
    if (alias == "linear" and not kwargs.get("equalized") and not kwargs.get("spectral_norm")
            and kwargs.get("weight_norm", "none") == "none"
            and kwargs.get("weight_quant", "none") == "none"):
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

    if alias == "embedding" and kwargs.get("weight_norm", "none") == "none":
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

    if alias == "rms_norm" and not kwargs.get("zero_centered") and not kwargs.get("channel_first"):
        norm_shape = kwargs.get("D") or kwargs.get("normalized_shape") or node.input_shapes.get("x", [None])[-1]
        eps = kwargs.get("eps", 1e-6)
        elementwise_affine = kwargs.get("affine", kwargs.get("elementwise_affine", True))
        return f"nn.RMSNorm({norm_shape}, eps={eps}, elementwise_affine={elementwise_affine})"

    if alias == "pixel_shuffle" and not kwargs.get("blur"):
        upscale_factor = kwargs["upscale_factor"]
        return f"nn.PixelShuffle({upscale_factor})"

    if alias == "pixel_unshuffle" and kwargs.get("temporal_factor", 1) == 1 and len(node.input_shapes["x"]) == 4:
        downscale_factor = kwargs["downscale_factor"]
        return f"nn.PixelUnshuffle({downscale_factor})"

    inner_plan = getattr(spec.module, "_subgraph_plan", None)
    if inner_plan is not None:
        sub_cls_name = _submodel(inner_plan, spec.alias, bundle, submodels)
        return f"{sub_cls_name}()"

    if alias == "pretrained":
        raise ValueError("the model requires its registered checkpoint provider")
    cls_name = bundle.include(spec.module)
    args = ", ".join(f"{k}={v!r}" for k, v in kwargs.items())
    return f"{cls_name}({args})"


def _submodel(plan, name, bundle, submodels, prefix=""):
    base = f"Submodel_{name}"
    cls = base
    index = 1
    while cls in submodels:
        cls = f"{base}_{index}"
        index += 1
    # Reserve the name before descending into bodies with their own local IDs.
    submodels[cls] = ""
    submodels[cls] = _model_source(plan, cls, bundle, submodels, True, prefix)
    return cls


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


def _moe_block_source(bundle) -> str:
    from .inference import _suspend_kv_reuse
    suspend = bundle.include(_suspend_kv_reuse)
    return "\n".join([
        "class _MoEBlock(torch.nn.Module):",
        "    def __init__(",
        "        self,",
        "        expert_cls,",
        "        num_experts: int,",
        "        top_k: int,",
        "        router_dim: int,",
        "        granularity: str,",
        "        scoring: str,",
        "        routed_scaling_factor: float,",
        "        router_bias: bool,",
        "        const_per_token: tuple[bool, ...],",
        "        expert_output_shape: tuple[int, ...],",
        "        has_nested_loop: bool = False,",
        "    ):",
        "        super().__init__()",
        "        self.num_experts = num_experts",
        "        self.top_k = top_k",
        "        self.granularity = granularity",
        "        self.scoring = scoring",
        "        self.routed_scaling_factor = routed_scaling_factor",
        "        self.const_per_token = const_per_token",
        "        self.expert_output_shape = expert_output_shape",
        "        self.has_nested_loop = has_nested_loop",
        "        self.router = nn.Linear(router_dim, num_experts, bias=router_bias)",
        "        self.experts = nn.ModuleList([expert_cls() for _ in range(num_experts)])",
        "",
        "    def forward(self, *inputs, loop_steps=None):",
        "        x = inputs[0]",
        "        const_vals = inputs[1:]",
        "        if self.granularity == 'token':",
        "            if x.ndim == 3:",
        "                B, T, D = x.shape",
        "                N = B * T",
        "                flat_x = x.reshape(N, D)",
        "            else:",
        "                B = x.shape[0]",
        "                T = None",
        "                N = B",
        "                flat_x = x",
        "            router_feat = flat_x",
        "        else:",
        "            N = x.shape[0]",
        "            T = None",
        "            flat_x = x",
        "            if x.ndim == 2:",
        "                router_feat = x",
        "            elif x.ndim == 3:",
        "                router_feat = x.mean(dim=1)",
        "            elif x.ndim == 4:",
        "                router_feat = x.mean(dim=(2, 3))",
        "            else:",
        "                router_feat = x.mean(dim=tuple(range(2, x.ndim)))",
        "        if N == 0:",
        "            prefix = x.shape[:2] if T is not None else x.shape[:1]",
        "            return x.reshape(*prefix, *self.expert_output_shape)",
        "        logits = self.router(router_feat)",
        "        if self.top_k == self.num_experts:",
        "            if self.scoring == 'sigmoid':",
        "                scores = torch.sigmoid(logits)",
        "                weights = scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-6)",
        "            else:",
        "                shifted = logits - logits.detach().max(dim=-1, keepdim=True).values",
        "                ex = torch.exp(shifted)",
        "                weights = ex / ex.sum(dim=-1, keepdim=True)",
        "            if self.routed_scaling_factor != 1.0:",
        "                weights = weights * self.routed_scaling_factor",
        "            if self.granularity == 'token' and T is not None:",
        "                dense_consts = tuple(",
        "                    c.reshape(N, c.shape[-1])",
        "                    if per_tok",
        "                    else c.unsqueeze(1).expand(B, T, c.shape[-1]).reshape(N, c.shape[-1])",
        "                    for c, per_tok in zip(const_vals, self.const_per_token)",
        "                )",
        "            else:",
        "                dense_consts = const_vals",
        "            out = None",
        "            for e, expert in enumerate(self.experts):",
        "                if self.has_nested_loop:",
        "                    y_e = expert(flat_x, *dense_consts, loop_steps=loop_steps)",
        "                else:",
        "                    y_e = expert(flat_x, *dense_consts)",
        "                w_e = weights[:, e].reshape((N,) + (1,) * (y_e.ndim - 1)).to(y_e.dtype)",
        "                term = y_e * w_e",
        "                out = term if out is None else out + term",
        "        else:",
        "            top_vals, top_idx = torch.topk(logits, self.top_k, dim=-1)",
        "            if self.scoring == 'sigmoid':",
        "                scores = torch.sigmoid(top_vals)",
        "                weights = scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-6)",
        "            else:",
        "                weights = torch.softmax(top_vals, dim=-1)",
        "            if self.routed_scaling_factor != 1.0:",
        "                weights = weights * self.routed_scaling_factor",
        "            if self.granularity == 'token' and T is not None:",
        "                flat_consts = tuple(",
        "                    c.reshape(N, c.shape[-1]) if per_tok else c",
        "                    for c, per_tok in zip(const_vals, self.const_per_token)",
        "                )",
        "            else:",
        "                flat_consts = const_vals",
        "            out = None",
        "            for e, expert in enumerate(self.experts):",
        "                item_idx, k_pos = torch.where(top_idx == e)",
        "                if item_idx.numel() == 0:",
        "                    continue",
        "                x_e = flat_x[item_idx]",
        "                if flat_consts:",
        "                    if self.granularity == 'token' and T is not None:",
        "                        sample_idx = None",
        "                        c_list = []",
        "                        for c, per_tok in zip(flat_consts, self.const_per_token):",
        "                            if per_tok:",
        "                                c_list.append(c[item_idx])",
        "                            else:",
        "                                if sample_idx is None:",
        "                                    sample_idx = torch.div(item_idx, T, rounding_mode='floor')",
        "                                c_list.append(c[sample_idx])",
        "                        expert_inputs = (x_e, *c_list)",
        "                    else:",
        "                        expert_inputs = (x_e, *(c[item_idx] for c in flat_consts))",
        "                else:",
        "                    expert_inputs = (x_e,)",
        f"                with {suspend}():",
        "                    if self.has_nested_loop:",
        "                        y_e = expert(*expert_inputs, loop_steps=loop_steps)",
        "                    else:",
        "                        y_e = expert(*expert_inputs)",
        "                w_e = weights[item_idx, k_pos].reshape((item_idx.shape[0],) + (1,) * (y_e.ndim - 1)).to(y_e.dtype)",
        "                contrib = y_e * w_e",
        "                if out is None:",
        "                    out = contrib.new_zeros((N, *y_e.shape[1:]))",
        "                elif contrib.dtype != out.dtype:",
        "                    contrib = contrib.to(out.dtype)",
        "                out = out.index_add(0, item_idx, contrib)",
        "        if T is not None:",
        "            out = out.reshape(B, T, *out.shape[1:])",
        "        return out",
        "",
    ])


def _route_block_source(bundle) -> str:
    from .inference import _suspend_kv_reuse
    suspend = bundle.include(_suspend_kv_reuse)
    return "\n".join([
        "class _RouteBlock(torch.nn.Module):",
        "    def __init__(",
        "        self,",
        "        branch_classes,",
        "        granularity: str,",
        "        const_per_token: tuple[bool, ...],",
        "        branch_output_shapes: tuple[tuple[int, ...], ...],",
        "        branch_output_dtypes: tuple[tuple[bool, torch.dtype], ...],",
        "        compute_dtype: torch.dtype,",
        "        num_outputs: int,",
        "        branch_has_loop: tuple[bool, ...],",
        "        node_id: str,",
        "    ):",
        "        super().__init__()",
        "        self.node_id = node_id",
        "        self.num_branches = len(branch_classes)",
        "        self.granularity = granularity",
        "        self.const_per_token = const_per_token",
        "        self.branch_output_shapes = branch_output_shapes",
        "        self.branch_output_dtypes = branch_output_dtypes",
        "        self._compute_dtype = compute_dtype",
        "        self._single_out = num_outputs == 1",
        "        self.branch_has_loop = branch_has_loop",
        "        self._dispatch = 'auto'",
        "        self.branches = nn.ModuleList([cls() for cls in branch_classes])",
        "",
        "    def _apply(self, fn, recurse=True):",
        "        super()._apply(fn, recurse=recurse)",
        "        probe = fn(torch.empty(0, dtype=self._compute_dtype))",
        "        if probe.is_floating_point() or probe.is_complex():",
        "            self._compute_dtype = probe.dtype",
        "        return self",
        "",
        "    def configure_dispatch(self, mode: str = 'auto'):",
        "        if mode not in ('auto', 'sparse', 'dense'):",
        "            raise ValueError(\"_RouteBlock dispatch must be 'auto', 'sparse', or 'dense'\")",
        "        self._dispatch = mode",
        "        return self",
        "",
        "    def forward(self, *inputs, loop_steps=None):",
        "        x = inputs[0]",
        "        route_ids = inputs[1]",
        "        const_vals = inputs[2:]",
        "        if self.granularity == 'token':",
        "            if x.ndim == 3:",
        "                B, T, D = x.shape",
        "                N = B * T",
        "                flat_x = x.reshape(N, D)",
        "                flat_ids = route_ids.reshape(N)",
        "            else:",
        "                B = x.shape[0]",
        "                T = None",
        "                N = B",
        "                flat_x = x",
        "                flat_ids = route_ids.reshape(N)",
        "        else:",
        "            N = x.shape[0]",
        "            T = None",
        "            flat_x = x",
        "            flat_ids = route_ids.reshape(N)",
        "        if N == 0:",
        "            prefix = x.shape[:2] if T is not None else x.shape[:1]",
        "            outs = []",
        "            for s, (is_comp, fixed_dt) in zip(self.branch_output_shapes, self.branch_output_dtypes):",
        "                out_dt = self._compute_dtype if is_comp else fixed_dt",
        "                if x.is_floating_point() and out_dt.is_floating_point:",
        "                    t = x.reshape(*prefix, *s)",
        "                    outs.append(t if t.dtype == out_dt else t.to(out_dt))",
        "                else:",
        "                    outs.append(torch.empty((*prefix, *s), device=x.device, dtype=out_dt))",
        "            return outs[0] if self._single_out else tuple(outs)",
        "        compiling = torch.compiler.is_compiling()",
        "        use_dense = (self._dispatch == 'dense') or (self._dispatch == 'auto' and compiling)",
        "        if not compiling:",
        "            min_id = int(flat_ids.min().item())",
        "            max_id = int(flat_ids.max().item())",
        "            if min_id < 0 or max_id >= self.num_branches:",
        "                raise RuntimeError(f'route_block {self.node_id!r} route_ids values must lie in [0, {self.num_branches}), got range [{min_id}, {max_id}]')",
        "        if use_dense:",
        "            if self.granularity == 'token' and T is not None:",
        "                dense_consts = tuple(",
        "                    c.reshape(N, c.shape[-1])",
        "                    if per_tok",
        "                    else c.unsqueeze(1).expand(B, T, c.shape[-1]).reshape(N, c.shape[-1])",
        "                    for c, per_tok in zip(const_vals, self.const_per_token)",
        "                )",
        "            else:",
        "                dense_consts = const_vals",
        "            outs = None",
        f"            with {suspend}():",
        "                for m, branch in enumerate(self.branches):",
        "                    if self.branch_has_loop[m]:",
        "                        raw_m = branch(flat_x, *dense_consts, loop_steps=loop_steps)",
        "                    else:",
        "                        raw_m = branch(flat_x, *dense_consts)",
        "                    b_outs = (raw_m,) if self._single_out else tuple(raw_m)",
        "                    mask_bool = flat_ids == m",
        "                    if outs is None:",
        "                        outs = []",
        "                        for y_m in b_outs:",
        "                            mask_k = mask_bool.reshape((N,) + (1,) * (y_m.ndim - 1))",
        "                            outs.append((y_m & mask_k) if y_m.dtype == torch.bool else (y_m * mask_k.to(y_m.dtype)))",
        "                    else:",
        "                        for k, y_m in enumerate(b_outs):",
        "                            mask_k = mask_bool.reshape((N,) + (1,) * (y_m.ndim - 1))",
        "                            if y_m.dtype == torch.bool:",
        "                                outs[k] = outs[k] | (y_m & mask_k)",
        "                            else:",
        "                                outs[k] = outs[k] + y_m * mask_k.to(y_m.dtype)",
        "        else:",
        "            if self.granularity == 'token' and T is not None:",
        "                flat_consts = tuple(",
        "                    c.reshape(N, c.shape[-1]) if per_tok else c",
        "                    for c, per_tok in zip(const_vals, self.const_per_token)",
        "                )",
        "            else:",
        "                flat_consts = const_vals",
        "            outs = None",
        "            for m, branch in enumerate(self.branches):",
        "                item_idx = torch.nonzero(flat_ids == m, as_tuple=False).squeeze(-1)",
        "                if item_idx.numel() == 0:",
        "                    continue",
        "                x_m = flat_x[item_idx]",
        "                if flat_consts:",
        "                    if self.granularity == 'token' and T is not None:",
        "                        sample_idx = None",
        "                        c_list = []",
        "                        for c, per_tok in zip(flat_consts, self.const_per_token):",
        "                            if per_tok:",
        "                                c_list.append(c[item_idx])",
        "                            else:",
        "                                if sample_idx is None:",
        "                                    sample_idx = torch.div(item_idx, T, rounding_mode='floor')",
        "                                c_list.append(c[sample_idx])",
        "                        branch_inputs = (x_m, *c_list)",
        "                    else:",
        "                        branch_inputs = (x_m, *(c[item_idx] for c in flat_consts))",
        "                else:",
        "                    branch_inputs = (x_m,)",
        f"                with {suspend}():",
        "                    if self.branch_has_loop[m]:",
        "                        raw_m = branch(*branch_inputs, loop_steps=loop_steps)",
        "                    else:",
        "                        raw_m = branch(*branch_inputs)",
        "                b_outs = (raw_m,) if self._single_out else tuple(raw_m)",
        "                if outs is None:",
        "                    outs = [y_m.new_zeros((N, *y_m.shape[1:])) for y_m in b_outs]",
        "                for k, y_m in enumerate(b_outs):",
        "                    if y_m.dtype != outs[k].dtype:",
        "                        y_m = y_m.to(outs[k].dtype)",
        "                    outs[k] = outs[k].index_copy(0, item_idx, y_m)",
        "        if T is not None:",
        "            outs = [o.reshape(B, T, *o.shape[1:]) for o in outs]",
        "        return outs[0] if self._single_out else tuple(outs)",
        "",
    ])


def _ttt_block_source() -> str:
    return "\n".join([
        "class _TTTBlock(torch.nn.Module):",
        "    def __init__(",
        "        self,",
        "        memory_cls,",
        "        chunk_size: int,",
        "        loss: str,",
        "        huber_delta: float,",
        "        grad_clip: float | None,",
        "        default_lr: float,",
        "        default_decay: float,",
        "        default_momentum: float,",
        "        bound_ports: tuple[str, ...],",
        "        out_features: int,",
        "    ):",
        "        super().__init__()",
        "        self.chunk_size = chunk_size",
        "        self.loss = loss",
        "        self.huber_delta = huber_delta",
        "        self.grad_clip = grad_clip",
        "        self.default_lr = default_lr",
        "        self.default_decay = default_decay",
        "        self.default_momentum = default_momentum",
        "        self.bound_ports = bound_ports",
        "        self.out_features = out_features",
        "        self.memory = memory_cls()",
        "",
        "    def forward(self, *inputs):",
        "        mapping = dict(zip(self.bound_ports, inputs))",
        "        q = mapping['q']",
        "        k = mapping['k']",
        "        v = mapping['v']",
        "        lr_t = mapping.get('lr')",
        "        decay_t = mapping.get('decay')",
        "        mom_t = mapping.get('momentum')",
        "        B, T, _ = q.shape",
        "        if B == 0 or T == 0:",
        "            return q.new_zeros((B, T, self.out_features))",
        "        use_mom = (mom_t is not None) or (self.default_momentum > 0.0)",
        "        C = self.chunk_size",
        "        unique_params = dict(self.memory.named_parameters())",
        "        id_to_canon = {id(p): name for name, p in unique_params.items()}",
        "        alias_map = tuple(",
        "            (name, id_to_canon[id(p)])",
        "            for name, p in self.memory.named_parameters(remove_duplicate=False)",
        "            if name != id_to_canon[id(p)]",
        "        )",
        "        buffers = dict(self.memory.named_buffers())",
        "        fast_params = {n: p.unsqueeze(0).expand(B, *p.shape) for n, p in unique_params.items()}",
        "        mom_state = {n: torch.zeros_like(fp) for n, fp in fast_params.items()} if use_mom else None",
        "        memory_mod = self.memory",
        "        loss_kind = self.loss",
        "        huber_delta = self.huber_delta",
        "",
        "        def _expand(params):",
        "            if not alias_map:",
        "                return params",
        "            full = dict(params)",
        "            for alias_name, canon_name in alias_map:",
        "                full[alias_name] = params[canon_name]",
        "            return full",
        "",
        "        def _eval_one(params, x_b):",
        "            return torch.func.functional_call(memory_mod, (_expand(params), buffers), (x_b,), tie_weights=False)",
        "",
        "        def _loss_one(params, k_b, v_b):",
        "            pred = torch.func.functional_call(memory_mod, (_expand(params), buffers), (k_b,), tie_weights=False)",
        "            if loss_kind == 'huber':",
        "                return torch.nn.functional.huber_loss(pred, v_b, reduction='mean', delta=huber_delta)",
        "            return torch.nn.functional.mse_loss(pred, v_b, reduction='mean')",
        "",
        "        read_fn = torch.func.vmap(_eval_one)",
        "        grad_fn = torch.func.vmap(torch.func.grad(_loss_one))",
        "        outs = []",
        "        for t0 in range(0, T, C):",
        "            t1 = min(T, t0 + C)",
        "            outs.append(read_fn(fast_params, q[:, t0:t1]))",
        "            if t1 < T:",
        "                k_c = k[:, t0:t1]",
        "                v_c = v[:, t0:t1]",
        "                if torch.is_grad_enabled():",
        "                    grads = grad_fn(fast_params, k_c, v_c)",
        "                elif torch.is_inference_mode_enabled():",
        "                    with torch.inference_mode(False), torch.enable_grad():",
        "                        fp_g = {n: p.detach().clone() for n, p in fast_params.items()}",
        "                        buf_g = {n: b.detach().clone() for n, b in buffers.items()}",
        "                        def _loss_inf(params, k_b, v_b):",
        "                            pred = torch.func.functional_call(memory_mod, (_expand(params), buf_g), (k_b,), tie_weights=False)",
        "                            if loss_kind == 'huber':",
        "                                return torch.nn.functional.huber_loss(pred, v_b, reduction='mean', delta=huber_delta)",
        "                            return torch.nn.functional.mse_loss(pred, v_b, reduction='mean')",
        "                        grads = torch.func.vmap(torch.func.grad(_loss_inf))(fp_g, k_c.detach().clone(), v_c.detach().clone())",
        "                    grads = {n: g.detach() for n, g in grads.items()}",
        "                else:",
        "                    with torch.enable_grad():",
        "                        grads = grad_fn(fast_params, k_c, v_c)",
        "                    grads = {n: g.detach() for n, g in grads.items()}",
        "                if self.grad_clip is not None:",
        "                    acc_dtype = torch.float64 if any(g.dtype == torch.float64 for g in grads.values()) else torch.float32",
        "                    sq_norms = [g.to(acc_dtype).reshape(B, -1).square().sum(dim=-1) for g in grads.values()]",
        "                    total_norm = (torch.stack(sq_norms, dim=0).sum(dim=0) + 1e-12).sqrt()",
        "                    clip_coef = (self.grad_clip / total_norm).clamp(max=1.0)",
        "                    grads = {n: g * clip_coef.reshape((B,) + (1,) * (g.ndim - 1)).to(g.dtype) for n, g in grads.items()}",
        "                lr_c = lr_t[:, t0:t1, 0].mean(dim=1) if lr_t is not None else self.default_lr",
        "                dc_c = decay_t[:, t0:t1, 0].mean(dim=1) if decay_t is not None else self.default_decay",
        "                mm_c = mom_t[:, t0:t1, 0].mean(dim=1) if mom_t is not None else self.default_momentum",
        "                new_fast = {}",
        "                new_mom = {} if use_mom else None",
        "                for name, p in fast_params.items():",
        "                    g = grads[name]",
        "                    vs = (B,) + (1,) * (p.ndim - 1)",
        "                    lr_v = lr_c.reshape(vs).to(p.dtype) if isinstance(lr_c, torch.Tensor) else lr_c",
        "                    dc_v = dc_c.reshape(vs).to(p.dtype) if isinstance(dc_c, torch.Tensor) else dc_c",
        "                    if use_mom:",
        "                        mm_v = mm_c.reshape(vs).to(p.dtype) if isinstance(mm_c, torch.Tensor) else mm_c",
        "                        s = mm_v * mom_state[name] - lr_v * g",
        "                        new_mom[name] = s",
        "                        new_fast[name] = (1.0 - dc_v) * p + s",
        "                    else:",
        "                        new_fast[name] = (1.0 - dc_v) * p - lr_v * g",
        "                fast_params, mom_state = new_fast, new_mom",
        "        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)",
        "",
    ])


def _flow_block_source(bundle) -> str:
    return "\n".join([
        "class _FlowBlock(torch.nn.Module):",
        "    def __init__(",
        "        self,",
        "        cond_cls,",
        "        reverse: bool,",
        "        scale_clamp: float | None,",
        "        const_ports: tuple[str, ...],",
        "        single_cond_out: bool,",
        "        has_loop: bool,",
        "    ):",
        "        super().__init__()",
        "        self.reverse = bool(reverse)",
        "        self.scale_clamp = None if scale_clamp is None else float(scale_clamp)",
        "        self.const_ports = tuple(const_ports)",
        "        self._single_cond_out = bool(single_cond_out)",
        "        self._has_loop = bool(has_loop)",
        "        self.conditioner = cond_cls()",
        "",
        "    def _unpack_cond(self, raw):",
        "        if self._single_cond_out:",
        "            return raw.chunk(2, dim=-1)",
        "        if isinstance(raw, dict):",
        "            return raw['mu'], raw['log_scale']",
        "        return raw[0], raw[1]",
        "",
        "    def _clamp_log_scale(self, ls: torch.Tensor) -> torch.Tensor:",
        "        if self.scale_clamp is None:",
        "            return ls",
        "        return self.scale_clamp * torch.tanh(ls / self.scale_clamp)",
        "",
        "    def _bind_inverse_consts(self, const_args, const, const_kwargs):",
        "        if not self.const_ports:",
        "            if const_args or const is not None or const_kwargs:",
        "                raise ValueError('FlowBlock accepts no const inputs')",
        "            return ()",
        "        bound = {}",
        "        if const is not None:",
        "            for key, val in const.items():",
        "                if key not in self.const_ports:",
        "                    raise ValueError(f'Unknown const port {key!r}; expected {self.const_ports}')",
        "                bound[key] = val",
        "        if len(const_args) > len(self.const_ports):",
        "            raise ValueError(f'Too many positional const inputs: expected {len(self.const_ports)}, got {len(const_args)}')",
        "        for key, val in zip(self.const_ports, const_args):",
        "            if key in bound:",
        "                raise ValueError(f'Duplicate const input {key!r}')",
        "            bound[key] = val",
        "        for key, val in const_kwargs.items():",
        "            if key not in self.const_ports:",
        "                raise ValueError(f'Unknown const port {key!r}; expected {self.const_ports}')",
        "            if key in bound:",
        "                raise ValueError(f'Duplicate const input {key!r}')",
        "            bound[key] = val",
        "        missing = [p for p in self.const_ports if p not in bound]",
        "        if missing:",
        "            raise ValueError(f'Missing const input(s): {missing}')",
        "        return tuple(bound[p] for p in self.const_ports)",
        "",
        "    def _run_cond(self, u_in, const_vals, loop_steps):",
        "        if self._has_loop:",
        "            return self.conditioner(u_in, *const_vals, loop_steps=loop_steps)",
        "        return self.conditioner(u_in, *const_vals)",
        "",
        "    def forward(self, x, *const_vals, loop_steps=None):",
        "        if x.shape[0] == 0:",
        "            z_empty = x + 0 if x.requires_grad else x.clone()",
        "            return z_empty, x.new_zeros((0, 1))",
        "        u = x.flip(1) if self.reverse else x",
        "        u_shift = torch.cat((torch.zeros_like(u[:, :1]), u[:, :-1]), dim=1)",
        "        raw = self._run_cond(u_shift, const_vals, loop_steps)",
        "        mu_raw, ls_raw = self._unpack_cond(raw)",
        "        acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32",
        "        u_acc = u.to(acc_dtype)",
        "        mu_tail = mu_raw[:, 1:].to(acc_dtype)",
        "        ls_tail = self._clamp_log_scale(ls_raw[:, 1:].to(acc_dtype))",
        "        z_tail = (u_acc[:, 1:] - mu_tail) * torch.exp(-ls_tail)",
        "        z_scan = torch.cat((u_acc[:, :1], z_tail), dim=1).to(x.dtype)",
        "        log_det = (-ls_tail.sum(dim=(1, 2))).unsqueeze(-1).to(x.dtype)",
        "        z = z_scan.flip(1) if self.reverse else z_scan",
        "        return z, log_det",
        "",
        "    def inverse(self, z, *const_args, const=None, loop_steps=None, **const_kwargs):",
        "        const_vals = self._bind_inverse_consts(const_args, const, const_kwargs)",
        "        B, T, D = z.shape",
        "        if B == 0:",
        "            return z + 0 if z.requires_grad else z.clone()",
        "        z_scan = z.flip(1) if self.reverse else z",
        "        if T <= 1:",
        "            x_scan = z_scan + 0 if z_scan.requires_grad else z_scan.clone()",
        "            return x_scan.flip(1) if self.reverse else x_scan",
        "        acc_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32",
        "        if not torch.is_grad_enabled():",
        "            x_scan = torch.empty_like(z_scan)",
        "            x_scan[:, 0] = z_scan[:, 0]",
        "            u_buf = torch.zeros_like(z_scan)",
        "            for t in range(1, T):",
        "                u_buf[:, t] = x_scan[:, t - 1]",
        "                raw = self._run_cond(u_buf, const_vals, loop_steps)",
        "                mu_all, ls_all = self._unpack_cond(raw)",
        "                mu_acc = mu_all[:, t].to(acc_dtype)",
        "                ls_acc = self._clamp_log_scale(ls_all[:, t].to(acc_dtype))",
        "                x_scan[:, t] = (mu_acc + torch.exp(ls_acc) * z_scan[:, t].to(acc_dtype)).to(z.dtype)",
        "        else:",
        "            recovered = [z_scan[:, :1]]",
        "            zeros_1 = torch.zeros_like(z_scan[:, :1])",
        "            for t in range(1, T):",
        "                parts = [zeros_1, *recovered]",
        "                if t < T - 1:",
        "                    parts.append(torch.zeros((B, T - 1 - t, D), device=z.device, dtype=z.dtype))",
        "                u_buf = torch.cat(parts, dim=1)",
        "                raw = self._run_cond(u_buf, const_vals, loop_steps)",
        "                mu_all, ls_all = self._unpack_cond(raw)",
        "                mu_acc = mu_all[:, t:t + 1].to(acc_dtype)",
        "                ls_acc = self._clamp_log_scale(ls_all[:, t:t + 1].to(acc_dtype))",
        "                x_t = (mu_acc + torch.exp(ls_acc) * z_scan[:, t:t + 1].to(acc_dtype)).to(z.dtype)",
        "                recovered.append(x_t)",
        "            x_scan = torch.cat(recovered, dim=1)",
        "        return x_scan.flip(1) if self.reverse else x_scan",
        "",
    ])


def _grad_block_source() -> str:
    return "\n".join([
        "from contextlib import nullcontext as _grad_nullcontext",
        "from torch.nn.attention import SDPBackend as _GradSDPBackend, sdpa_kernel as _grad_sdpa_kernel",
        "",
        "",
        "class _GradBlock(torch.nn.Module):",
        "    def __init__(self, fn_cls, create_graph: str, has_loop: bool, out_tail_shape: tuple[int, ...]):",
        "        super().__init__()",
        "        self.create_graph = str(create_graph)",
        "        self._has_loop = bool(has_loop)",
        "        self._out_tail_shape = tuple(out_tail_shape)",
        "        self.fn = fn_cls()",
        "",
        "    def _run_fn(self, x_req, const_vals, loop_steps):",
        "        if self._has_loop:",
        "            return self.fn(x_req, *const_vals, loop_steps=loop_steps)",
        "        return self.fn(x_req, *const_vals)",
        "",
        "    def forward(self, x, *const_vals, loop_steps=None):",
        "        if x.shape[0] == 0:",
        "            out_empty = x.new_zeros((0, *self._out_tail_shape))",
        "            grad_empty = (x * 0) if (torch.is_grad_enabled() and x.requires_grad) else torch.zeros_like(x)",
        "            return out_empty, grad_empty",
        "        outer_grad = torch.is_grad_enabled()",
        "        if self.create_graph == 'auto':",
        "            cg = outer_grad",
        "        elif self.create_graph == 'always':",
        "            cg = True",
        "        else:",
        "            cg = False",
        "        retain = cg or outer_grad",
        "        if torch.is_inference_mode_enabled():",
        "            with torch.inference_mode(False), torch.enable_grad():",
        "                x_req = x.detach().clone().requires_grad_(True)",
        "                c_in = tuple(c.detach().clone() for c in const_vals)",
        "                cm = _grad_sdpa_kernel(_GradSDPBackend.MATH) if cg else _grad_nullcontext()",
        "                with cm:",
        "                    out = self._run_fn(x_req, c_in, loop_steps)",
        "                    if not out.requires_grad:",
        "                        grad_x = torch.zeros_like(x_req)",
        "                    else:",
        "                        grad_x = torch.autograd.grad(",
        "                            out.sum(), x_req, create_graph=cg, retain_graph=cg, allow_unused=True",
        "                        )[0]",
        "                        if grad_x is None:",
        "                            grad_x = torch.zeros_like(x_req)",
        "                if not cg:",
        "                    out = out.detach()",
        "                    grad_x = grad_x.detach()",
        "            return out, grad_x",
        "        with torch.enable_grad():",
        "            if not outer_grad and not cg:",
        "                x_req = x.detach().requires_grad_(True)",
        "                c_in = tuple(c.detach() for c in const_vals)",
        "            else:",
        "                x_req = x if x.requires_grad else x.detach().requires_grad_(True)",
        "                c_in = const_vals",
        "            cm = _grad_sdpa_kernel(_GradSDPBackend.MATH) if cg else _grad_nullcontext()",
        "            with cm:",
        "                out = self._run_fn(x_req, c_in, loop_steps)",
        "                if not out.requires_grad:",
        "                    grad_x = torch.zeros_like(x_req)",
        "                else:",
        "                    grad_x = torch.autograd.grad(",
        "                        out.sum(), x_req, create_graph=cg, retain_graph=retain, allow_unused=True",
        "                    )[0]",
        "                    if grad_x is None:",
        "                        grad_x = torch.zeros_like(x_req)",
        "            if not outer_grad and not cg:",
        "                out = out.detach()",
        "                grad_x = grad_x.detach()",
        "        return out, grad_x",
        "",
    ])


def _jvp_block_source() -> str:
    return "\n".join([
        "from contextlib import nullcontext as _jvp_nullcontext",
        "from torch.func import jvp as _jvp_func_jvp",
        "from torch.overrides import TorchFunctionMode as _JVPFunctionMode",
        "",
        "",
        "class _JVPAlignDualTangentMode(_JVPFunctionMode):",
        "    def __torch_function__(self, func, types, args=(), kwargs=None):",
        "        out = func(*args, **(kwargs or {}))",
        "        if isinstance(out, torch.Tensor):",
        "            if out.dtype in (torch.float16, torch.bfloat16):",
        "                p, t = torch.autograd.forward_ad.unpack_dual(out)",
        "                if t is not None and t.dtype != p.dtype:",
        "                    return torch.autograd.forward_ad.make_dual(p, t.to(p.dtype))",
        "            return out",
        "        if isinstance(out, tuple):",
        "            changed = False",
        "            items = []",
        "            for item in out:",
        "                if isinstance(item, torch.Tensor) and item.dtype in (torch.float16, torch.bfloat16):",
        "                    p, t = torch.autograd.forward_ad.unpack_dual(item)",
        "                    if t is not None and t.dtype != p.dtype:",
        "                        items.append(torch.autograd.forward_ad.make_dual(p, t.to(p.dtype)))",
        "                        changed = True",
        "                        continue",
        "                items.append(item)",
        "            if changed:",
        "                return tuple(items)",
        "        return out",
        "",
        "",
        "class _JVPBlock(torch.nn.Module):",
        "    def __init__(self, fn_cls, num_primals: int, stop_tangent_grad: bool, has_loop: bool, out_tail_shape: tuple[int, ...]):",
        "        super().__init__()",
        "        self.num_primals = int(num_primals)",
        "        self.stop_tangent_grad = bool(stop_tangent_grad)",
        "        self._has_loop = bool(has_loop)",
        "        self._out_tail_shape = tuple(out_tail_shape)",
        "        self.fn = fn_cls()",
        "",
        "    def _run_fn(self, fn_inputs, loop_steps):",
        "        if self._has_loop:",
        "            return self.fn(*fn_inputs, loop_steps=loop_steps)",
        "        return self.fn(*fn_inputs)",
        "",
        "    def forward(self, *inputs, loop_steps=None):",
        "        k = self.num_primals",
        "        primals = inputs[:k]",
        "        tangents = inputs[k : 2 * k]",
        "        const_vals = inputs[2 * k :]",
        "        if primals[0].shape[0] == 0:",
        "            out_empty = primals[0].new_zeros((0, *self._out_tail_shape))",
        "            dout_empty = primals[0].new_zeros((0, *self._out_tail_shape))",
        "            if torch.is_grad_enabled():",
        "                dep = None",
        "                for t in (*primals, *const_vals):",
        "                    if t.requires_grad:",
        "                        z = t.sum() * 0",
        "                        dep = z if dep is None else (dep + z)",
        "                if dep is not None:",
        "                    out_empty = out_empty + dep",
        "                if not self.stop_tangent_grad:",
        "                    tdep = dep",
        "                    for t in tangents:",
        "                        if t.requires_grad:",
        "                            z = t.sum() * 0",
        "                            tdep = z if tdep is None else (tdep + z)",
        "                    if tdep is not None:",
        "                        dout_empty = dout_empty + tdep",
        "            return out_empty, dout_empty",
        "        need_align = any(p.dtype in (torch.float16, torch.bfloat16) for p in primals)",
        "        if torch.is_inference_mode_enabled():",
        "            with torch.inference_mode(False), torch.no_grad():",
        "                p_in = tuple(p.detach().clone() for p in primals)",
        "                t_in = tuple(t.detach().clone() for t in tangents)",
        "                c_in = tuple(c.detach().clone() for c in const_vals)",
        "                align_cm = _JVPAlignDualTangentMode() if need_align else _jvp_nullcontext()",
        "                with torch.autograd.forward_ad.dual_level(), align_cm:",
        "                    dual_primals = tuple(torch.autograd.forward_ad.make_dual(p, t) for p, t in zip(p_in, t_in))",
        "                    y = self._run_fn((*dual_primals, *c_in), loop_steps)",
        "                    out, dout = torch.autograd.forward_ad.unpack_dual(y)",
        "                    if dout is None:",
        "                        dout = torch.zeros_like(out)",
        "            return out, dout",
        "        if not torch.is_grad_enabled():",
        "            align_cm = _JVPAlignDualTangentMode() if need_align else _jvp_nullcontext()",
        "            with torch.autograd.forward_ad.dual_level(), align_cm:",
        "                dual_primals = tuple(torch.autograd.forward_ad.make_dual(p.detach(), t.detach()) for p, t in zip(primals, tangents))",
        "                c_in = tuple(c.detach() for c in const_vals)",
        "                y = self._run_fn((*dual_primals, *c_in), loop_steps)",
        "                out, dout = torch.autograd.forward_ad.unpack_dual(y)",
        "                if dout is None:",
        "                    dout = torch.zeros_like(out)",
        "            return out, dout",
        "        if self.stop_tangent_grad:",
        "            align_cm = _JVPAlignDualTangentMode() if need_align else _jvp_nullcontext()",
        "            with torch.autograd.forward_ad.dual_level(), align_cm:",
        "                dual_primals = tuple(torch.autograd.forward_ad.make_dual(p, t.detach()) for p, t in zip(primals, tangents))",
        "                y = self._run_fn((*dual_primals, *const_vals), loop_steps)",
        "                out, dout = torch.autograd.forward_ad.unpack_dual(y)",
        "                if dout is None:",
        "                    dout = torch.zeros_like(out)",
        "                else:",
        "                    dout = dout.detach()",
        "            return out, dout",
        "        def _call(*p_args):",
        "            cm = _JVPAlignDualTangentMode() if need_align else _jvp_nullcontext()",
        "            with cm:",
        "                return self._run_fn((*p_args, *const_vals), loop_steps)",
        "        return _jvp_func_jvp(_call, primals, tangents)",
        "",
    ])


def _emit_loop_forward(node, output_lines, path, bundle, ref_expr):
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
    output_lines.append(f"        _steps = loop_steps[{path!r}]")

    for port in state_ports:
        output_lines.append(f"        _s_{nid}_{port} = {ref_expr(node.inputs[port])}")
    for port in const_ports:
        output_lines.append(f"        _c_{nid}_{port} = {ref_expr(node.inputs[port])}")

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
    kv_scope_name = None
    if kv_mode == "reuse_first":
        from .inference import _kv_reuse_scope
        kv_scope_name = bundle.include(_kv_reuse_scope)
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
        call_parts.append("loop_steps=loop_steps")
    body_call = f"self.nodes['n_{nid}']({', '.join(call_parts)})"

    indent = "            "
    if kv_scope_name is not None:
        output_lines.append(f"{indent}with {kv_scope_name}(('record' if _step == 0 else 'reuse', _kv_store, {{}})):")
        indent += "    "
    if backprop_steps is not None:
        output_lines.append(f"{indent}with torch.set_grad_enabled(_grad_was_enabled and _step >= _ng_until):")
        indent += "    "
    output_lines.append(f"{indent}_body_out = {body_call}")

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
            output_lines.append(f"        {ref_expr(f'node:{nid}/{port}')} = _s_{nid}_{port}")
    else:
        output_lines.append("        _final = _accum if (not _use_early) else [" + ", ".join(f"_s_{nid}_{p}" for p in state_ports) + "]")
        for idx, port in enumerate(state_ports):
            output_lines.append(f"        {ref_expr(f'node:{nid}/{port}')} = _final[{idx}]")


def _model_source(plan, class_name, bundle, submodels, is_submodule, prefix=""):
    from .registry import Registry
    from .resolver import _propagate_dtypes
    from .torch import _symbol_values

    registry = plan.registry or Registry.builtins()
    specs = {node.id: None if node.op in STRUCTURED_OPS else registry.by_identity(node.op) for node in plan.nodes}
    plan_dtypes = _propagate_dtypes(plan, plan.nodes, specs) if any(n.op == ROUTE_BLOCK_OP for n in plan.nodes) else None
    plan_has_loop = _has_loop(plan.nodes)
    node_calls = {}
    for node in plan.nodes:
        if node.op == LOOP_OP:
            if "_LoopCell" not in submodels:
                submodels["_LoopCell"] = _loop_cell_source()
            sub_cls_name = _submodel(node.body, node.id, bundle, submodels, prefix + node.id + "/")
            node_calls[node.id] = f"_LoopCell({sub_cls_name}())"
            continue
        if node.op == MOE_BLOCK_OP:
            if "_MoEBlock" not in submodels:
                submodels["_MoEBlock"] = _moe_block_source(bundle)
            sub_cls_name = _submodel(node.body, node.id, bundle, submodels, prefix + node.id + "/")
            gran = str(node.args["granularity"])
            x_s = tuple(node.input_shapes["x"])
            rdim = moe_block_router_dim(x_s, gran)
            const_ports = tuple(node.args["const_ports"])
            const_per_token = tuple(
                (gran == "token" and len(x_s) == 3 and len(node.input_shapes[c]) == 3)
                for c in const_ports
            )
            nested_loop = _has_loop(node.body.nodes)
            node_calls[node.id] = (
                f"_MoEBlock({sub_cls_name}, {int(node.args['experts'])}, {int(node.args['top_k'])}, "
                f"{rdim}, {gran!r}, {str(node.args['scoring'])!r}, "
                f"{float(node.args['routed_scaling_factor'])!r}, {bool(node.args['router_bias'])!r}, "
                f"{const_per_token!r}, {tuple(node.body.output_shape[1:])!r}, {nested_loop!r})"
            )
            continue
        if node.op == ROUTE_BLOCK_OP:
            if "_RouteBlock" not in submodels:
                submodels["_RouteBlock"] = _route_block_source(bundle)
            gran = str(node.args["granularity"])
            x_s = tuple(node.input_shapes["x"])
            const_ports = tuple(node.args["const_ports"])
            const_per_token = tuple(
                (gran == "token" and len(x_s) == 3 and len(node.input_shapes[c]) == 3)
                for c in const_ports
            )
            branch_cls_names = [
                _submodel(branch, f"{node.id}_b{idx}", bundle, submodels, f"{prefix}{node.id}/branches.{idx}/")
                for idx, branch in enumerate(node.branches)
            ]
            branch_has_loop = tuple(_has_loop(branch.nodes) for branch in node.branches)
            b0_outs = node.branches[0].outputs
            branch_out_shapes = tuple(
                tuple(b0_outs[port if port in b0_outs else EXTERNAL_OUTPUT]["shape"][1:])
                for port in node.outputs
            )
            out_dtype_entries = []
            for port in node.outputs:
                dt_name = plan_dtypes[f"node:{node.id}/{port}"]
                out_dtype_entries.append(f"({dt_name == plan.dtype!r}, torch.{dt_name})")
            out_dtypes_expr = "(" + ", ".join(out_dtype_entries) + (",)" if len(out_dtype_entries) == 1 else ")")
            cls_tuple = "(" + ", ".join(branch_cls_names) + (",)" if len(branch_cls_names) == 1 else ")")
            node_calls[node.id] = (
                f"_RouteBlock({cls_tuple}, {gran!r}, {const_per_token!r}, "
                f"{branch_out_shapes!r}, {out_dtypes_expr}, torch.{plan.dtype}, "
                f"{len(node.outputs)}, {branch_has_loop!r}, {node.id!r})"
            )
            continue
        if node.op == TTT_BLOCK_OP:
            if "_TTTBlock" not in submodels:
                submodels["_TTTBlock"] = _ttt_block_source()
            mem_cls_name = _submodel(node.body, node.id, bundle, submodels, prefix + node.id + "/")
            bound_ports = tuple(p for p in ("q", "k", "v", "lr", "decay", "momentum") if p in node.inputs)
            out_features = int(node.output_shapes["out"][-1])
            node_calls[node.id] = (
                f"_TTTBlock({mem_cls_name}, {int(node.args['chunk_size'])}, {str(node.args['loss'])!r}, "
                f"{float(node.args['huber_delta'])!r}, {node.args['grad_clip']!r}, "
                f"{float(node.args['default_lr'])!r}, {float(node.args['default_decay'])!r}, "
                f"{float(node.args['default_momentum'])!r}, {bound_ports!r}, {out_features})"
            )
            continue
        if node.op == FLOW_BLOCK_OP:
            if "_FlowBlock" not in submodels:
                submodels["_FlowBlock"] = _flow_block_source(bundle)
            sub_cls_name = _submodel(node.body, node.id, bundle, submodels, prefix + node.id + "/")
            const_ports = tuple(node.args["const_ports"])
            single_cond_out = len(node.body.outputs) == 1
            nested_loop = _has_loop(node.body.nodes)
            node_calls[node.id] = (
                f"_FlowBlock({sub_cls_name}, {bool(node.args['reverse'])!r}, "
                f"{node.args['scale_clamp']!r}, {const_ports!r}, {single_cond_out!r}, {nested_loop!r})"
            )
            continue
        if node.op == GRAD_BLOCK_OP:
            if "_GradBlock" not in submodels:
                submodels["_GradBlock"] = _grad_block_source()
            sub_cls_name = _submodel(node.body, node.id, bundle, submodels, prefix + node.id + "/")
            nested_loop = _has_loop(node.body.nodes)
            out_tail_shape = tuple(node.output_shapes["out"][1:])
            node_calls[node.id] = (
                f"_GradBlock({sub_cls_name}, {str(node.args['create_graph'])!r}, {nested_loop!r}, {out_tail_shape!r})"
            )
            continue
        if node.op == JVP_BLOCK_OP:
            if "_JVPBlock" not in submodels:
                submodels["_JVPBlock"] = _jvp_block_source()
            sub_cls_name = _submodel(node.body, node.id, bundle, submodels, prefix + node.id + "/")
            nested_loop = _has_loop(node.body.nodes)
            out_tail_shape = tuple(node.output_shapes["out"][1:])
            node_calls[node.id] = (
                f"_JVPBlock({sub_cls_name}, {int(node.args['num_primals'])!r}, "
                f"{bool(node.args['stop_tangent_grad'])!r}, {nested_loop!r}, {out_tail_shape!r})"
            )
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

    if any(node.parameter_ties for node in plan.nodes):
        from .torch import _tied_slots
        ties = bundle.include(_tied_slots)
        output_lines.extend([
            "    def _apply(self, fn, recurse=True):",
            f"        aliases = {ties}(self) if recurse else ()",
            "        super()._apply(fn, recurse=recurse)",
            "        for store, name, source, key in aliases:",
            "            store[name] = source[key]",
            "        return self",
            "",
        ])

    # Forward method
    input_names = list(plan.inputs.keys())
    reserved = {"self", "torch", "bool", "range", "zip", "list", "tuple"}
    if plan_has_loop:
        reserved.add("loop_steps")
    refs = {f"input:{name}": f"_input_{name}" if name in reserved else name for name in input_names}
    sig_inputs = ", ".join(refs.values())
    for i, node in enumerate(plan.nodes):
        for j, port in enumerate(node.outputs):
            refs[f"node:{node.id}/{port}"] = f"_v{i}_{j}"
    ref_expr = refs.__getitem__
    if plan_has_loop:
        output_lines.append(f"    def forward(self, {sig_inputs}, *, loop_steps=None):")
        if not prefix:
            resolve = bundle.include(_resolve_loop_steps)
            output_lines.append(f"        loop_steps = {resolve}({_collect_loop_defaults(plan)!r}, loop_steps)")
    else:
        output_lines.append(f"    def forward(self, {sig_inputs}):")

    for node in plan.nodes:
        if node.op == LOOP_OP:
            _emit_loop_forward(node, output_lines, prefix + node.id, bundle, ref_expr)
            continue
        if node.op == MOE_BLOCK_OP:
            const_ports = tuple(node.args["const_ports"])
            call_parts = [ref_expr(node.inputs["x"]), *(ref_expr(node.inputs[c]) for c in const_ports)]
            if _has_loop(node.body.nodes):
                call_parts.append("loop_steps=loop_steps")
            out_shapes = [str(list(s)) for s in node.output_shapes.values()]
            output_lines.append(
                f"        # [{node.id}] moe_block({node.args['experts']}x, top_k={node.args['top_k']}) -> shape {', '.join(out_shapes)}"
            )
            output_lines.append(f"        {ref_expr(f'node:{node.id}/out')} = self.nodes['n_{node.id}']({', '.join(call_parts)})")
            continue
        if node.op == ROUTE_BLOCK_OP:
            const_ports = tuple(node.args["const_ports"])
            call_parts = [
                ref_expr(node.inputs["x"]),
                ref_expr(node.inputs["route_ids"]),
                *(ref_expr(node.inputs[c]) for c in const_ports),
            ]
            if any(_has_loop(branch.nodes) for branch in node.branches):
                call_parts.append("loop_steps=loop_steps")
            out_shapes = [str(list(s)) for s in node.output_shapes.values()]
            output_lines.append(
                f"        # [{node.id}] route_block({len(node.branches)}x, {node.args['granularity']}) -> shape {', '.join(out_shapes)}"
            )
            out_vars = ", ".join(ref_expr(f"node:{node.id}/{port}") for port in node.outputs)
            output_lines.append(f"        {out_vars} = self.nodes['n_{node.id}']({', '.join(call_parts)})")
            continue
        if node.op == TTT_BLOCK_OP:
            bound_ports = tuple(p for p in ("q", "k", "v", "lr", "decay", "momentum") if p in node.inputs)
            call_parts = [ref_expr(node.inputs[p]) for p in bound_ports]
            out_shapes = [str(list(s)) for s in node.output_shapes.values()]
            output_lines.append(
                f"        # [{node.id}] ttt_block(chunk={node.args['chunk_size']}, loss={node.args['loss']}) -> shape {', '.join(out_shapes)}"
            )
            output_lines.append(f"        {ref_expr(f'node:{node.id}/out')} = self.nodes['n_{node.id}']({', '.join(call_parts)})")
            continue
        if node.op == FLOW_BLOCK_OP:
            const_ports = tuple(node.args["const_ports"])
            call_parts = [ref_expr(node.inputs["x"]), *(ref_expr(node.inputs[c]) for c in const_ports)]
            if _has_loop(node.body.nodes):
                call_parts.append("loop_steps=loop_steps")
            out_shapes = [str(list(s)) for s in node.output_shapes.values()]
            output_lines.append(
                f"        # [{node.id}] flow_block(reverse={bool(node.args['reverse'])}) -> shape {', '.join(out_shapes)}"
            )
            out_vars = ", ".join(ref_expr(f"node:{node.id}/{port}") for port in node.outputs)
            output_lines.append(f"        {out_vars} = self.nodes['n_{node.id}']({', '.join(call_parts)})")
            continue
        if node.op == GRAD_BLOCK_OP:
            const_ports = tuple(node.args["const_ports"])
            call_parts = [ref_expr(node.inputs["x"]), *(ref_expr(node.inputs[c]) for c in const_ports)]
            if _has_loop(node.body.nodes):
                call_parts.append("loop_steps=loop_steps")
            out_shapes = [str(list(s)) for s in node.output_shapes.values()]
            output_lines.append(
                f"        # [{node.id}] grad_block(create_graph={node.args['create_graph']}) -> shape {', '.join(out_shapes)}"
            )
            out_vars = ", ".join(ref_expr(f"node:{node.id}/{port}") for port in node.outputs)
            output_lines.append(f"        {out_vars} = self.nodes['n_{node.id}']({', '.join(call_parts)})")
            continue
        if node.op == JVP_BLOCK_OP:
            num_p = int(node.args["num_primals"])
            p_ports = jvp_primal_ports(num_p)
            t_ports = jvp_tangent_ports(num_p)
            const_ports = tuple(node.args["const_ports"])
            call_parts = [
                *(ref_expr(node.inputs[p]) for p in p_ports),
                *(ref_expr(node.inputs[t]) for t in t_ports),
                *(ref_expr(node.inputs[c]) for c in const_ports),
            ]
            if _has_loop(node.body.nodes):
                call_parts.append("loop_steps=loop_steps")
            out_shapes = [str(list(s)) for s in node.output_shapes.values()]
            output_lines.append(
                f"        # [{node.id}] jvp_block(primals={num_p}, stop_tangent_grad={bool(node.args['stop_tangent_grad'])}) -> shape {', '.join(out_shapes)}"
            )
            out_vars = ", ".join(ref_expr(f"node:{node.id}/{port}") for port in node.outputs)
            output_lines.append(f"        {out_vars} = self.nodes['n_{node.id}']({', '.join(call_parts)})")
            continue
        spec = specs[node.id]
        port_order = spec.input_ports_for(node.args, node.inputs)
        call_args = ", ".join(ref_expr(node.inputs[port]) for port in port_order)
        call_expr = f"self.nodes['n_{node.id}']({call_args})"

        out_shapes = [str(list(s)) for s in node.output_shapes.values()]
        shape_comment = f"# [{node.id}] {spec.alias} -> shape {', '.join(out_shapes)}"
        output_lines.append(f"        {shape_comment}")

        out_vars = ", ".join(ref_expr(f"node:{node.id}/{port}") for port in node.outputs)
        if spec.module.__module__.startswith("hndl.operators.") or getattr(spec.module, "_subgraph_plan", None):
            if len(node.outputs) == 1 and spec.returns_tuple(node.args):
                out_vars += ","
            output_lines.append(f"        {out_vars} = {call_expr}")
        else:
            split = bundle.include(_custom_outputs)
            output_lines.append(f"        {out_vars}, = {split}({call_expr}, {tuple(node.outputs)!r})")

    outputs = {name: ref_expr(entry["ref"]) for name, entry in plan.outputs.items()}
    if len(outputs) == 1:
        result = next(iter(outputs.values()))
    elif is_submodule:
        result = "(" + ", ".join(outputs.values()) + ")"
    else:
        result = "{" + ", ".join(f"{name!r}: {expr}" for name, expr in outputs.items()) + "}"
    output_lines.append(f"        return {result}")

    output_lines.append("")

    if not is_submodule and any(n.op == FLOW_BLOCK_OP for n in plan.nodes):
        from .torch import _find_flow_inverse_plan
        try:
            _, inv_other_inputs, inv_cond_nodes, inv_steps = _find_flow_inverse_plan(plan)
        except HNDLError:
            inv_steps = None
        if inv_steps is not None:
            inv_reserved = {"self", "torch", "z", "_cur", "loop_steps"}
            inv_refs = {
                f"input:{name}": f"_input_{name}" if name in inv_reserved else name
                for name in inv_other_inputs
            }
            inv_sig_parts = ["z", *(inv_refs[f"input:{name}"] for name in inv_other_inputs)]
            if plan_has_loop:
                output_lines.append(f"    def inverse(self, {', '.join(inv_sig_parts)}, *, loop_steps=None):")
                if not prefix:
                    resolve = bundle.include(_resolve_loop_steps)
                    output_lines.append(f"        loop_steps = {resolve}({_collect_loop_defaults(plan)!r}, loop_steps)")
            else:
                output_lines.append(f"    def inverse(self, {', '.join(inv_sig_parts)}):")
            for ci, cnode in enumerate(inv_cond_nodes):
                for cj, cport in enumerate(cnode.outputs):
                    inv_refs[f"node:{cnode.id}/{cport}"] = f"_c{ci}_{cj}"
            inv_ref_expr = inv_refs.__getitem__
            for cnode in inv_cond_nodes:
                if cnode.op == LOOP_OP:
                    _emit_loop_forward(cnode, output_lines, prefix + cnode.id, bundle, inv_ref_expr)
                    continue
                if cnode.op == MOE_BLOCK_OP:
                    c_consts = tuple(cnode.args["const_ports"])
                    c_parts = [inv_ref_expr(cnode.inputs["x"]), *(inv_ref_expr(cnode.inputs[c]) for c in c_consts)]
                    if _has_loop(cnode.body.nodes):
                        c_parts.append("loop_steps=loop_steps")
                    output_lines.append(f"        {inv_ref_expr(f'node:{cnode.id}/out')} = self.nodes['n_{cnode.id}']({', '.join(c_parts)})")
                    continue
                if cnode.op == ROUTE_BLOCK_OP:
                    c_consts = tuple(cnode.args["const_ports"])
                    c_parts = [
                        inv_ref_expr(cnode.inputs["x"]),
                        inv_ref_expr(cnode.inputs["route_ids"]),
                        *(inv_ref_expr(cnode.inputs[c]) for c in c_consts),
                    ]
                    if any(_has_loop(branch.nodes) for branch in cnode.branches):
                        c_parts.append("loop_steps=loop_steps")
                    c_outs = ", ".join(inv_ref_expr(f"node:{cnode.id}/{port}") for port in cnode.outputs)
                    output_lines.append(f"        {c_outs} = self.nodes['n_{cnode.id}']({', '.join(c_parts)})")
                    continue
                if cnode.op == TTT_BLOCK_OP:
                    c_ports = tuple(p for p in ("q", "k", "v", "lr", "decay", "momentum") if p in cnode.inputs)
                    c_parts = [inv_ref_expr(cnode.inputs[p]) for p in c_ports]
                    output_lines.append(f"        {inv_ref_expr(f'node:{cnode.id}/out')} = self.nodes['n_{cnode.id}']({', '.join(c_parts)})")
                    continue
                if cnode.op == FLOW_BLOCK_OP:
                    c_consts = tuple(cnode.args["const_ports"])
                    c_parts = [inv_ref_expr(cnode.inputs["x"]), *(inv_ref_expr(cnode.inputs[c]) for c in c_consts)]
                    if _has_loop(cnode.body.nodes):
                        c_parts.append("loop_steps=loop_steps")
                    c_outs = ", ".join(inv_ref_expr(f"node:{cnode.id}/{port}") for port in cnode.outputs)
                    output_lines.append(f"        {c_outs} = self.nodes['n_{cnode.id}']({', '.join(c_parts)})")
                    continue
                if cnode.op == GRAD_BLOCK_OP:
                    c_consts = tuple(cnode.args["const_ports"])
                    c_parts = [inv_ref_expr(cnode.inputs["x"]), *(inv_ref_expr(cnode.inputs[c]) for c in c_consts)]
                    if _has_loop(cnode.body.nodes):
                        c_parts.append("loop_steps=loop_steps")
                    c_outs = ", ".join(inv_ref_expr(f"node:{cnode.id}/{port}") for port in cnode.outputs)
                    output_lines.append(f"        {c_outs} = self.nodes['n_{cnode.id}']({', '.join(c_parts)})")
                    continue
                if cnode.op == JVP_BLOCK_OP:
                    c_num_p = int(cnode.args["num_primals"])
                    c_p = jvp_primal_ports(c_num_p)
                    c_t = jvp_tangent_ports(c_num_p)
                    c_consts = tuple(cnode.args["const_ports"])
                    c_parts = [
                        *(inv_ref_expr(cnode.inputs[p]) for p in c_p),
                        *(inv_ref_expr(cnode.inputs[t]) for t in c_t),
                        *(inv_ref_expr(cnode.inputs[c]) for c in c_consts),
                    ]
                    if _has_loop(cnode.body.nodes):
                        c_parts.append("loop_steps=loop_steps")
                    c_outs = ", ".join(inv_ref_expr(f"node:{cnode.id}/{port}") for port in cnode.outputs)
                    output_lines.append(f"        {c_outs} = self.nodes['n_{cnode.id}']({', '.join(c_parts)})")
                    continue
                cspec = specs[cnode.id]
                c_order = cspec.input_ports_for(cnode.args, cnode.inputs)
                c_args = ", ".join(inv_ref_expr(cnode.inputs[p]) for p in c_order)
                c_call = f"self.nodes['n_{cnode.id}']({c_args})"
                c_outs = ", ".join(inv_ref_expr(f"node:{cnode.id}/{p}") for p in cnode.outputs)
                if cspec.module.__module__.startswith("hndl.operators.") or getattr(cspec.module, "_subgraph_plan", None):
                    if len(cnode.outputs) == 1 and cspec.returns_tuple(cnode.args):
                        c_outs += ","
                    output_lines.append(f"        {c_outs} = {c_call}")
                else:
                    split = bundle.include(_custom_outputs)
                    output_lines.append(f"        {c_outs}, = {split}({c_call}, {tuple(cnode.outputs)!r})")
            output_lines.append("        _cur = z")
            for kind, snode, extra in inv_steps:
                if kind == "flow":
                    f_consts = tuple(snode.args["const_ports"])
                    f_parts = ["_cur", *(inv_ref_expr(snode.inputs[c]) for c in f_consts)]
                    if _has_loop(snode.body.nodes):
                        f_parts.append("loop_steps=loop_steps")
                    output_lines.append(f"        _cur = self.nodes['n_{snode.id}'].inverse({', '.join(f_parts)})")
                elif kind == "flip":
                    output_lines.append(f"        _cur = _cur.flip(dims=({extra},))")
                elif kind == "scale":
                    output_lines.append(f"        _cur = _cur / {extra!r}")
                elif kind == "add_const":
                    output_lines.append(f"        _cur = _cur - {inv_ref_expr(extra)}")
                elif kind == "sub_const":
                    output_lines.append(f"        _cur = _cur + {inv_ref_expr(extra)}")
            output_lines.append("        return _cur")
            output_lines.append("")

    return "\n".join(output_lines)


def to_python_source(plan: ResolvedPlan, class_name: str = "Model", *, is_submodule: bool = False) -> str:
    """Emit a standalone, self-contained PyTorch module from a resolved plan."""
    if not class_name.isidentifier() or keyword.iskeyword(class_name):
        raise ValueError("class_name must be a Python identifier")
    bundle = SourceBundle()
    submodels = {class_name: ""}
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
