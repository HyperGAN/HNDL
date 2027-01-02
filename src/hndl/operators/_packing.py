"""Optional packed storage that preserves public parameters and checkpoint keys.

Packing rebinds the storage of existing Parameter objects, never replaces them.
Optimizer updates therefore reach the packed view immediately. The autograd
bridge distributes a packed gradient to the original public parameters.
"""

from collections import Counter
import sys
import weakref

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules import module as _torch_module

from torch.autograd import forward_ad as _forward_ad

_functorch_active = getattr(torch._C, "_are_functorch_transforms_active", lambda: False)
_AUTOCAST_FLOAT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _is_fwad_active():
    if torch.compiler.is_compiling():
        return False
    return getattr(_forward_ad, "_current_level", -1) >= 0


class _PackedParameters(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed, sizes, stacked, *parameters):
        ctx.sizes = sizes
        ctx.stacked = stacked
        ctx.save_for_backward(*parameters)
        return packed.view_as(packed)

    @staticmethod
    def backward(ctx, gradient):
        _ = ctx.saved_tensors
        pieces = gradient.unbind(0) if ctx.stacked else gradient.split(ctx.sizes, dim=0)
        return None, None, None, *pieces


class _PackedExpertGroup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed, sizes, num_experts, *parameters):
        ctx.sizes = sizes
        ctx.num_experts = num_experts
        ctx.save_for_backward(*parameters)
        return packed.view_as(packed)

    @staticmethod
    def backward(ctx, gradient):
        _ = ctx.saved_tensors
        unbound = [chunk.unbind(0) for chunk in gradient.split(ctx.sizes, dim=1)]
        pieces = [unbound[j][e] for e in range(ctx.num_experts) for j in range(len(unbound))]
        return None, None, None, *pieces


class _PackedLinear(torch.autograd.Function):
    """Fused packed linear forward+backward eliminating _PackedParameters + _VersionGuard.

    Saves the public Parameter tensors directly so PyTorch's C++ saved-tensor
    version counter checks detect in-place weight mutations even when all
    weights are frozen. Preserves AMP autocast, mixed dtypes, and higher-order
    autograd (``create_graph=True``).
    """

    @staticmethod
    def forward(ctx, x, packed_w, packed_b, sizes, *params):
        dev_type = x.device.type
        if (
            torch.amp.autocast_mode.is_autocast_available(dev_type)
            and torch.is_autocast_enabled(dev_type)
            and x.dtype in _AUTOCAST_FLOAT_DTYPES
            and packed_w.dtype in _AUTOCAST_FLOAT_DTYPES
            and (packed_b is None or packed_b.dtype in _AUTOCAST_FLOAT_DTYPES)
        ):
            compute_dtype = torch.get_autocast_dtype(dev_type)
            x_c = x.to(compute_dtype) if x.dtype != compute_dtype else x
            w_c = packed_w.to(compute_dtype) if packed_w.dtype != compute_dtype else packed_w
            b_c = (
                None
                if packed_b is None
                else (packed_b.to(compute_dtype) if packed_b.dtype != compute_dtype else packed_b)
            )
        else:
            x_c = x
            w_c = packed_w
            b_c = packed_b
        ctx.sizes = sizes
        ctx.has_bias = packed_b is not None
        ctx.num_w = len(sizes)
        ctx.x_dtype = x.dtype
        ctx.compute_dtype = x_c.dtype
        ctx.save_for_backward(x, packed_w, *params)
        return F.linear(x_c, w_c, b_c)

    @staticmethod
    def backward(ctx, grad_out):
        saved = ctx.saved_tensors
        x, packed_w = saved[0], saved[1]
        params = saved[2:]
        compute_dtype = ctx.compute_dtype
        grad_out_c = grad_out.to(compute_dtype) if grad_out.dtype != compute_dtype else grad_out

        grad_x = None
        if ctx.needs_input_grad[0]:
            if torch.is_grad_enabled():
                w_diff = torch.cat(params[: ctx.num_w], dim=0)
                if w_diff.dtype != compute_dtype:
                    w_diff = w_diff.to(compute_dtype)
                gx = torch.matmul(grad_out_c, w_diff)
            else:
                w_c = packed_w.to(compute_dtype) if packed_w.dtype != compute_dtype else packed_w
                gx = torch.matmul(grad_out_c, w_c)
            grad_x = gx.to(ctx.x_dtype) if gx.dtype != ctx.x_dtype else gx

        w_needs = ctx.needs_input_grad[4 : 4 + ctx.num_w]
        b_needs = ctx.needs_input_grad[4 + ctx.num_w :] if ctx.has_bias else ()
        need_w = any(w_needs)
        need_b = any(b_needs)
        if need_w or need_b:
            grad_out_2d = grad_out_c.reshape(-1, grad_out_c.shape[-1])
        if need_w:
            x_c = x.to(compute_dtype) if x.dtype != compute_dtype else x
            x_2d = x_c.reshape(-1, x_c.shape[-1])
            dw = torch.matmul(grad_out_2d.transpose(0, 1), x_2d).split(ctx.sizes, dim=0)
            w_grads = tuple(
                (g.to(p.dtype) if g.dtype != p.dtype else g) if need else None
                for g, p, need in zip(dw, params[: ctx.num_w], w_needs)
            )
        else:
            w_grads = (None,) * ctx.num_w

        if ctx.has_bias:
            if need_b:
                db = grad_out_2d.sum(dim=0).split(ctx.sizes, dim=0)
                b_grads = tuple(
                    (g.to(p.dtype) if g.dtype != p.dtype else g) if need else None
                    for g, p, need in zip(db, params[ctx.num_w :], b_needs)
                )
            else:
                b_grads = (None,) * ctx.num_w
            return grad_x, None, None, None, *w_grads, *b_grads
        return grad_x, None, None, None, *w_grads


class _VersionGuard(torch.autograd.Function):
    """Tie input-gradient execution to the original weights' version counters.

    Packed storage aliases Parameter data but has its own Tensor version
    counter. Saving the public weights restores ordinary in-place mutation
    checks, including when all those weights are frozen.
    """
    @staticmethod
    def forward(ctx, inputs, *parameters):
        ctx.save_for_backward(*parameters)
        return inputs.view_as(inputs)

    @staticmethod
    def backward(ctx, gradient):
        parameters = ctx.saved_tensors
        if torch.compiler.is_compiling():
            # Prevent AOTAutograd dead-code elimination from stripping saved
            # frozen parameters out of the compiled backward graph.
            zero = None
            for p in parameters:
                if p.numel() > 0:
                    term = (p.reshape(-1)[0] == 0).to(gradient.dtype) * 0.0
                    zero = term if zero is None else (zero + term)
            if zero is not None:
                gradient = gradient + zero
        return gradient, *(None for _ in parameters)


def _layout_storage_matches_raw(layout):
    return layout.storage_matches()


_layout_storage_matches_const = _layout_storage_matches_raw


def _ensure_compile_packing_guard():
    global _layout_storage_matches_const
    if _layout_storage_matches_const is _layout_storage_matches_raw:
        _layout_storage_matches_const = torch._dynamo.assume_constant_result(_layout_storage_matches_raw)


def _signature(parameters):
    return tuple((id(p), p.data_ptr(), p.shape, p.is_contiguous(), p.dtype, p.device) for p in parameters)


def _trust_token(owner):
    # Deepcopies retain weakrefs to the original root, so do not trust copied
    # metadata until preparation explicitly binds it to the copied module.
    if getattr(owner, "_hndl_packing_module_id", None) != id(owner):
        return None
    reference = getattr(owner, "_hndl_packing_owner", None)
    root = None if reference is None else reference()
    runtime = sys.modules.get("hndl.torch")
    if root is None or runtime is None:
        return None
    return (id(root), getattr(root, "_preparation_epoch", 0), runtime._watch_generation)


class _Layout:
    def __init__(self, parameters, stacked, bindings, *, group_sizes=None):
        self.parameters = tuple(parameters)
        self.bindings = bindings
        self.stacked = stacked
        self.group_sizes = tuple(group_sizes) if group_sizes is not None else None
        self.num_experts = (len(self.parameters) // len(self.group_sizes)
                            if self.group_sizes is not None else 0)
        self.sizes = tuple(p.shape[0] for p in self.parameters)
        # Normal tensors also work when preparation takes place inside
        # inference_mode and this same model is subsequently trained.
        with torch.inference_mode(False), torch.no_grad():
            if self.group_sizes is not None:
                per_expert = len(self.group_sizes)
                packed = torch.stack([
                    torch.cat(self.parameters[e * per_expert:(e + 1) * per_expert], dim=0)
                    for e in range(self.num_experts)
                ], dim=0).detach()
                for e in range(self.num_experts):
                    views = packed[e].split(self.group_sizes, dim=0)
                    for j, view in enumerate(views):
                        self.parameters[e * per_expert + j].data = view
            else:
                packed = (torch.stack(self.parameters) if stacked else torch.cat(self.parameters, dim=0)).detach()
                views = packed.unbind(0) if stacked else packed.split(self.sizes, dim=0)
                for parameter, view in zip(self.parameters, views):
                    parameter.data = view
        self.packed = packed
        self.signature = _signature(self.parameters)
        self._storage_checks = tuple(
            (p, p.data_ptr(), p.untyped_storage().data_ptr(), p.storage_offset(), p.shape, p.dtype)
            for p in self.parameters
        )
        self.token = None

    def matches(self, parameters):
        return self.signature == _signature(parameters)

    def identities_match(self):
        return all(store.get(name) is parameter for store, name, parameter in self.bindings)

    def storage_matches(self):
        for p, ptr, sptr, offset, shape, dtype in self._storage_checks:
            if (p.data_ptr() != ptr or p.untyped_storage().data_ptr() != sptr
                    or p.storage_offset() != offset or p.shape != shape
                    or p.dtype is not dtype or not p.is_contiguous()):
                return False
        return True

    def matches_compile(self):
        if not _layout_storage_matches_const(self):
            return False
        packed = self.packed
        p_dev = packed.device
        p_dt = packed.dtype
        for p, _, _, _, shape, dtype in self._storage_checks:
            if (p.shape != shape or p.dtype is not dtype or p.dtype is not p_dt
                    or p.device != p_dev or not p.is_contiguous()):
                return False
        return True

    def value(self):
        if not torch.is_grad_enabled() or not any(p.requires_grad for p in self.parameters):
            return self.packed
        if self.group_sizes is not None:
            return _PackedExpertGroup.apply(self.packed, self.group_sizes, self.num_experts, *self.parameters)
        return _PackedParameters.apply(self.packed, self.sizes, self.stacked, *self.parameters)


def _bindings(owner, key):
    if key[0] == "experts":
        _, name, attribute = key
        modules = (expert._modules[name] for expert in owner.experts)
        return tuple((module._parameters, attribute, module._parameters[attribute]) for module in modules)
    if key[0] == "experts_group":
        _, names, attribute = key
        return tuple(
            (expert._modules[name]._parameters, attribute, expert._modules[name]._parameters[attribute])
            for expert in owner.experts
            for name in names
        )
    names, attribute = key
    modules = (getattr(owner, name) for name in names)
    return tuple((module._parameters, attribute, module._parameters[attribute]) for module in modules)


def _fallback_pack(parameters, stacked, group_sizes):
    if group_sizes is not None:
        per_expert = len(group_sizes)
        num_experts = len(parameters) // per_expert
        return torch.stack([
            torch.cat(parameters[e * per_expert:(e + 1) * per_expert], dim=0)
            for e in range(num_experts)
        ], dim=0)
    return torch.stack(parameters) if stacked else torch.cat(parameters, dim=0)


def _resolve_layout(owner, key, parameters, *, stacked=False, group_sizes=None):
    """Return a valid packed ``_Layout`` for ``key``, or ``None`` if fallback packing is needed."""
    if _functorch_active() or _is_fwad_active():
        return None
    compiling = torch.compiler.is_compiling()
    layouts = owner.__dict__.get("_hndl_packed_layouts")
    token = _trust_token(owner)
    layout = None if layouts is None else layouts.get(key)
    if compiling:
        if (layout is not None and layout.identities_match() and layout.matches_compile()
                and (token is None or layout.token == token)):
            return layout
        return None
    if layouts is None:
        layouts = owner.__dict__.setdefault("_hndl_packed_layouts", {})
    # Stateless calls swap dictionary values without registration hooks. Keep
    # this cheap identity guard even under a trusted storage/shape contract,
    # and never rebind ephemeral functional parameters into cached storage.
    if layout is not None and not layout.identities_match():
        return None
    if token is not None and layout is not None and layout.token == token:
        return layout if layout.storage_matches() else None
    parameters = tuple(parameters)
    if layout is not None and layout.matches(parameters):
        layout.token = token
        return layout
    blocked = getattr(owner, "_hndl_packing_blocked", ())
    shared = getattr(owner, "_hndl_packing_shared", ())
    if (len({id(p) for p in parameters}) != len(parameters)
            or any(id(p) in blocked or id(p) in shared or type(p) is not nn.Parameter for p in parameters)):
        return None
    layout = layouts[key] = _Layout(parameters, stacked, _bindings(owner, key), group_sizes=group_sizes)
    layout.token = token
    return layout


def _packed(owner, key, parameters, *, stacked=False, group_sizes=None):
    params_tuple = None
    if _functorch_active() or _is_fwad_active():
        return _fallback_pack(tuple(parameters), stacked, group_sizes)
    if torch.compiler.is_compiling():
        layouts = owner.__dict__.get("_hndl_packed_layouts")
        layout = None if layouts is None else layouts.get(key)
        token = _trust_token(owner)
        if (layout is not None and layout.identities_match() and layout.matches_compile()
                and (token is None or layout.token == token)):
            return layout.value()
        return _fallback_pack(tuple(parameters), stacked, group_sizes)
    layouts = owner.__dict__.setdefault("_hndl_packed_layouts", {})
    token = _trust_token(owner)
    layout = layouts.get(key)
    if layout is not None and not layout.identities_match():
        return _fallback_pack(tuple(parameters), stacked, group_sizes)
    if token is not None and layout is not None and layout.token == token:
        if layout.storage_matches():
            return layout.value()
        return _fallback_pack(tuple(parameters), stacked, group_sizes)
    params_tuple = tuple(parameters)
    if layout is not None and layout.matches(params_tuple):
        layout.token = token
        return layout.value()
    blocked = getattr(owner, "_hndl_packing_blocked", ())
    shared = getattr(owner, "_hndl_packing_shared", ())
    if (len({id(p) for p in params_tuple}) != len(params_tuple)
            or any(id(p) in blocked or id(p) in shared or type(p) is not nn.Parameter for p in params_tuple)):
        return _fallback_pack(params_tuple, stacked, group_sizes)
    layout = layouts[key] = _Layout(params_tuple, stacked, _bindings(owner, key), group_sizes=group_sizes)
    layout.token = token
    return layout.value()


def _has_call_hooks(module):
    return (module._forward_hooks or module._forward_pre_hooks
            or module._backward_hooks or module._backward_pre_hooks)


def _global_call_hooks():
    return (_torch_module._global_forward_hooks or _torch_module._global_forward_pre_hooks
            or _torch_module._global_backward_hooks or _torch_module._global_backward_pre_hooks)


def _plain_linear(module):
    return (type(module) is nn.Linear and "forward" not in module.__dict__
            and not _has_call_hooks(module) and not _global_call_hooks())


def project(owner, x, names):
    """Evaluate projections of one input with one GEMM when packing is enabled."""
    if not getattr(owner, "_hndl_packing", False) or _global_call_hooks():
        return tuple(getattr(owner, name)(x) for name in names)
    key = tuple(names)
    compiling = torch.compiler.is_compiling()
    proj_cache = owner.__dict__.get("_hndl_project_cache")
    entry = None if proj_cache is None else proj_cache.get(key)
    if entry is not None:
        modules, sizes, w_key, b_key, has_bias = entry
        if any(getattr(owner, name) is not m for name, m in zip(names, modules)):
            entry = None
    if entry is None:
        modules = tuple(getattr(owner, name) for name in names)
        if not all(type(m) is nn.Linear and "forward" not in m.__dict__ for m in modules):
            return tuple(module(x) for module in modules)
        biases = tuple(module.bias for module in modules)
        has_bias = biases[0] is not None
        if any((b is not None) != has_bias for b in biases):
            return tuple(module(x) for module in modules)
        sizes = tuple(m.out_features for m in modules)
        w_key = (key, "weight")
        b_key = (key, "bias")
        if not compiling:
            owner.__dict__.setdefault("_hndl_project_cache", {})[key] = (
                modules, sizes, w_key, b_key, has_bias
            )
    else:
        biases = tuple(m.bias for m in modules)
        if any((b is not None) != has_bias for b in biases):
            return tuple(module(x) for module in modules)
    if any(_has_call_hooks(m) or "forward" in m.__dict__ for m in modules):
        return tuple(module(x) for module in modules)

    w_layout = _resolve_layout(owner, w_key, (m.weight for m in modules))
    if w_layout is not None:
        if has_bias:
            b_layout = _resolve_layout(owner, b_key, biases)
            if b_layout is None:
                weight = w_layout.value()
                bias = _fallback_pack(biases, False, None)
                x = _guard_packed_input(owner, w_key, x, weight)
                return F.linear(x, weight, bias).split(sizes, dim=-1)
            if compiling:
                weight = w_layout.value()
                bias = b_layout.value()
                x = _guard_packed_input(owner, w_key, x, weight)
                return F.linear(x, weight, bias).split(w_layout.sizes, dim=-1)
            b_packed = b_layout.packed
            all_params = (*w_layout.parameters, *b_layout.parameters)
        else:
            if compiling:
                weight = w_layout.value()
                x = _guard_packed_input(owner, w_key, x, weight)
                return F.linear(x, weight, None).split(w_layout.sizes, dim=-1)
            b_packed = None
            all_params = w_layout.parameters
        if torch.is_grad_enabled() and (x.requires_grad or any(p.requires_grad for p in all_params)):
            out = _PackedLinear.apply(x, w_layout.packed, b_packed, w_layout.sizes, *all_params)
        else:
            out = F.linear(x, w_layout.packed, b_packed)
        return out.split(w_layout.sizes, dim=-1)

    weight = _fallback_pack(tuple(m.weight for m in modules), False, None)
    bias = None if not has_bias else _fallback_pack(biases, False, None)
    return F.linear(x, weight, bias).split(sizes, dim=-1)


def expert_parameters(owner, name, attribute="weight"):
    """An expert-major parameter view, with a differentiable unprepared path."""
    parameters = (expert._modules[name]._parameters[attribute] for expert in owner.experts)
    if getattr(owner, "_hndl_packing", False):
        return _packed(owner, ("experts", name, attribute), parameters, stacked=True)
    return torch.stack(tuple(parameters))


def expert_pair_parameters(owner, names, attribute="weight"):
    """An expert-major concatenated view ``[E, sum(H_i), ...]`` across projection names.

    Every underlying public parameter retains contiguous ``[H_i, ...]`` storage
    sharing the packed ``[E, sum(H_i), ...]`` buffer.
    """
    names = tuple(names)
    parameters = tuple(
        expert._modules[name]._parameters[attribute]
        for expert in owner.experts
        for name in names
    )
    if not owner.experts:
        return torch.empty(0)
    sizes = tuple(owner.experts[0]._modules[name]._parameters[attribute].shape[0] for name in names)
    if getattr(owner, "_hndl_packing", False):
        return _packed(owner, ("experts_group", names, attribute), parameters, group_sizes=sizes)
    return _fallback_pack(parameters, False, sizes)


def _guard_packed_input(owner, key, inputs, weights):
    if (_functorch_active() or not torch.is_grad_enabled()
            or not inputs.requires_grad or not getattr(owner, "_hndl_packing", False)):
        return inputs
    layout = getattr(owner, "_hndl_packed_layouts", {}).get(key)
    if layout is None or not layout.identities_match():
        return inputs
    if torch.compiler.is_compiling():
        if layout.matches_compile() and not any(p.requires_grad for p in layout.parameters):
            return _VersionGuard.apply(inputs, *layout.parameters)
        return inputs
    if weights.data_ptr() == layout.packed.data_ptr():
        # When any public parameter requires grad, _PackedParameters / _PackedExpertGroup
        # already saves every public parameter for version checking, so no separate
        # _VersionGuard node is needed during training.
        if any(p.requires_grad for p in layout.parameters):
            return inputs
        return _VersionGuard.apply(inputs, *layout.parameters)
    return inputs


def guard_expert_input(owner, name, inputs, weights):
    """Preserve version checks where an expert matrix aliases public weights."""
    return _guard_packed_input(owner, ("experts", name, "weight"), inputs, weights)


def guard_expert_pair_input(owner, names, inputs, weights):
    """Preserve version checks where a grouped expert matrix aliases public weights."""
    return _guard_packed_input(owner, ("experts_group", tuple(names), "weight"), inputs, weights)


def _candidate_groups(child, expert_children):
    entries = []
    groups = []
    if all(hasattr(child, name) for name in ("q_proj", "k_proj", "v_proj")):
        if getattr(child, "_packed_context_kv", False):
            groups.append(("k_proj", "v_proj"))
        elif child.q_proj.in_features == child.k_proj.in_features:
            groups.append(("q_proj", "k_proj", "v_proj"))
        else:
            groups.append(("k_proj", "v_proj"))
    if all(hasattr(child, name) for name in ("x_q_proj", "x_k_proj", "x_v_proj")):
        groups.append(("x_q_proj", "x_k_proj", "x_v_proj"))
    if all(hasattr(child, name) for name in ("c_q_proj", "c_k_proj", "c_v_proj")):
        groups.append(("c_q_proj", "c_k_proj", "c_v_proj"))
    if (hasattr(child, "k_up") and hasattr(child, "v_up")
            and not getattr(child, "is_weight_absorbed", False)):
        groups.append(("k_up", "v_up"))
    if id(child) not in expert_children and all(hasattr(child, name) for name in ("gate", "up")):
        groups.append(("gate", "up"))
    for names in groups:
        layers = tuple(getattr(child, name) for name in names)
        if not all(_plain_linear(layer) for layer in layers):
            continue
        entries.append(((names, "weight"), tuple(layer.weight for layer in layers), False, None))
        if all(layer.bias is not None for layer in layers):
            entries.append(((names, "bias"), tuple(layer.bias for layer in layers), False, None))
    if hasattr(child, "experts") and isinstance(child.experts, nn.ModuleList) and child.experts:
        for name in ("gate", "up", "down"):
            if all(_plain_linear(getattr(expert, name, None)) for expert in child.experts):
                entries.append((
                    ("experts", name, "weight"),
                    tuple(expert._modules[name]._parameters["weight"] for expert in child.experts),
                    True,
                    None,
                ))
                if all(getattr(expert, name).bias is not None for expert in child.experts):
                    entries.append((
                        ("experts", name, "bias"),
                        tuple(expert._modules[name]._parameters["bias"] for expert in child.experts),
                        True,
                        None,
                    ))
    return entries


def prepare_packed(module, *, trusted=False):
    """Enable packed projections recursively; keep parameter IDs and state keys.

    Tied blocks whose projection tuples always appear together in the exact
    same order share one canonical packed layout. Conflicting ties and distinct
    parameters sharing storage keep their existing layout. Hooks on individual
    projections continue to run via the plain path.
    """
    _ensure_compile_packing_guard()
    named = tuple(module.named_parameters(remove_duplicate=False))
    counts = Counter(id(p) for _, p in named)
    storage_ids = {}
    owned_storage = {}
    expert_children = set()
    all_children = tuple(module.modules())
    for child in all_children:
        for layout in getattr(child, "_hndl_packed_layouts", {}).values():
            key = (layout.packed.device, layout.packed.untyped_storage().data_ptr())
            owned_storage.setdefault(key, set()).update(id(p) for p in layout.parameters)
        if hasattr(child, "experts") and isinstance(child.experts, nn.ModuleList):
            expert_children.update(id(expert) for expert in child.experts)
    for _, parameter in named:
        key = (parameter.device, parameter.untyped_storage().data_ptr())
        storage_ids.setdefault(key, set()).add(id(parameter))
    storage_blocked = {
        identity
        for key, identities in storage_ids.items()
        if len(identities) > 1 and not identities <= owned_storage.get(key, set())
        for identity in identities
    }

    child_candidates = {}
    sig_entries = {}
    param_to_sigs = {}
    for child in all_children:
        cands = _candidate_groups(child, expert_children)
        child_candidates[id(child)] = cands
        for key, params, stacked, group_sizes in cands:
            sig = (tuple(id(p) for p in params), stacked, group_sizes)
            sig_entries.setdefault(sig, []).append((child, key, params, stacked, group_sizes))
            for p in params:
                param_to_sigs.setdefault(id(p), set()).add(sig)

    shared_packable_sigs = set()
    for sig, entries in sig_entries.items():
        if len(entries) <= 1:
            continue
        pids, _, _ = sig
        params = entries[0][2]
        if (len(set(pids)) == len(pids)
                and all(type(p) is nn.Parameter for p in params)
                and all(pid not in storage_blocked for pid in pids)
                and all(param_to_sigs[pid] == {sig} for pid in pids)
                and all(counts[pid] == len(entries) for pid in pids)):
            shared_packable_sigs.add(sig)

    unblocked_tied = {pid for sig in shared_packable_sigs for pid in sig[0]}
    blocked = ({id(p) for _, p in named if counts[id(p)] > 1} - unblocked_tied) | storage_blocked

    for child in all_children:
        child._hndl_packing = True
        child._hndl_packing_blocked = frozenset(blocked)
        child._hndl_packing_shared = frozenset(unblocked_tied)
        child.__dict__.setdefault("_hndl_packed_layouts", {})
        layouts = child._hndl_packed_layouts
        for key, layout in tuple(layouts.items()):
            if not layout.identities_match() or not layout.storage_matches():
                del layouts[key]
        if trusted:
            child._hndl_packing_owner = weakref.ref(module)
            child._hndl_packing_module_id = id(child)
        else:
            child.__dict__.pop("_hndl_packing_owner", None)
            child.__dict__.pop("_hndl_packing_module_id", None)
        if hasattr(child, "experts") and isinstance(child.experts, nn.ModuleList):
            child._hndl_grouped_mm = hasattr(torch, "_grouped_mm")

    for sig in shared_packable_sigs:
        entries = sig_entries[sig]
        _, _, params, stacked, group_sizes = entries[0]
        combined_bindings = tuple(b for child, key, _, _, _ in entries for b in _bindings(child, key))
        reused = None
        for child, key, _, _, _ in entries:
            existing = child._hndl_packed_layouts.get(key)
            if (existing is not None and existing.matches(params)
                    and existing.storage_matches() and existing.bindings == combined_bindings):
                reused = existing
                break
        if reused is None:
            reused = _Layout(params, stacked, combined_bindings, group_sizes=group_sizes)
        reused.token = _trust_token(entries[0][0])
        for child, key, _, _, _ in entries:
            child._hndl_packed_layouts[key] = reused

    for child in all_children:
        for key, params, stacked, group_sizes in child_candidates[id(child)]:
            sig = (tuple(id(p) for p in params), stacked, group_sizes)
            if sig in shared_packable_sigs:
                continue
            _packed(child, key, params, stacked=stacked, group_sizes=group_sizes)
    return module


def clear_packed(module):
    """Disable packing and release metadata; public parameters retain their data."""
    for child in module.modules():
        child._hndl_packing = False
        child.__dict__.pop("_hndl_grouped_mm", None)
        child.__dict__.pop("_hndl_packed_layouts", None)
        child.__dict__.pop("_hndl_project_cache", None)
        child.__dict__.pop("_hndl_packing_blocked", None)
        child.__dict__.pop("_hndl_packing_shared", None)
        child.__dict__.pop("_hndl_packing_owner", None)
        child.__dict__.pop("_hndl_packing_module_id", None)
    return module


def clear_packed_cache(module):
    """Release old packed views after a cast/move, retaining preparation flags."""
    for child in module.modules():
        child.__dict__.pop("_hndl_packed_layouts", None)
        child.__dict__.pop("_hndl_project_cache", None)
        child.__dict__.pop("_hndl_grouped_mm", None)
