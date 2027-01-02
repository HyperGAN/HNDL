import torch
from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..kernels._dispatch import dispatch_kernel, has_kernel_dispatch
from ._activations import ACTIVATION_NAMES
from ..operator import Arg, Example, MAX_DIMENSION_LITERAL, operator
from ._relations import non_image
from ._packing import _global_call_hooks, _has_call_hooks, clear_packed_cache, expert_parameters, guard_expert_input
from .feed_forward import ACTIVATIONS



_ROUTED_BIAS_MAX_MASK_BYTES = 8 * 1024 * 1024
_ROUTED_BIAS_SYMBOLIC_E_CHUNK = 64
_CUDA_ASYNC_GROUPED_MM = {}


def _supports_async_grouped_mm(device):
    """Return True if ``torch._grouped_mm`` executes without host sync on ``device``.

    PyTorch's native async CUTLASS grouped GEMM requires SM90+ (Hopper/Blackwell);
    earlier CUDA architectures fall back to a host-synchronizing CPU loop over
    expert offsets.
    """
    if device.type != "cuda":
        return True
    idx = 0 if device.index is None else device.index
    supported = _CUDA_ASYNC_GROUPED_MM.get(idx)
    if supported is None:
        supported = torch.cuda.get_device_capability(device)[0] >= 9
        if not torch.compiler.is_compiling():
            _CUDA_ASYNC_GROUPED_MM[idx] = supported
    return supported


def _forward_ad_active():
    if getattr(torch._C, "_are_functorch_transforms_active", lambda: False)():
        return True
    if not torch.compiler.is_compiling():
        return getattr(torch.autograd.forward_ad, "_current_level", -1) >= 0
    return False


def _reduce_routed_grad(grad_output, expert_ids, num_experts):
    """Sum routed gradients per expert without contended atomicAdd scatter.

    Computes ``out[e] = sum_{i: expert_ids[i] == e} grad_output[i]`` via
    chunked one-hot matrix multiplication, capping temporary mask memory at
    ``_ROUTED_BIAS_MAX_MASK_BYTES`` and avoiding warp-serialized atomics when
    ``n_routes >> num_experts``.
    """
    n_routes, width = grad_output.shape
    is_symbolic = isinstance(n_routes, torch.SymInt) or isinstance(num_experts, torch.SymInt)
    if not is_symbolic:
        if n_routes == 0:
            return grad_output.new_zeros((num_experts, width))
        if num_experts == 0:
            return grad_output.new_empty((0, width))
        if num_experts == 1:
            return grad_output.sum(dim=0, keepdim=True)

    orig_dtype = grad_output.dtype
    work = grad_output
    if work.device.type == "cpu" and work.dtype == torch.float16:
        work = work.float()
    if work.stride(0) != 1 and work.stride(1) != 1:
        work = work.contiguous()
    work_dtype = work.dtype

    def _compute():
        if is_symbolic:
            if isinstance(num_experts, torch.SymInt) or num_experts <= _ROUTED_BIAS_SYMBOLIC_E_CHUNK:
                experts = torch.arange(num_experts, device=work.device, dtype=expert_ids.dtype)
                mask = (expert_ids.unsqueeze(0) == experts.unsqueeze(1)).to(work_dtype)
                return torch.mm(mask, work)
            parts = []
            for start in range(0, num_experts, _ROUTED_BIAS_SYMBOLIC_E_CHUNK):
                end = min(start + _ROUTED_BIAS_SYMBOLIC_E_CHUNK, num_experts)
                experts = torch.arange(start, end, device=work.device, dtype=expert_ids.dtype)
                mask = (expert_ids.unsqueeze(0) == experts.unsqueeze(1)).to(work_dtype)
                parts.append(torch.mm(mask, work))
            return torch.cat(parts, dim=0)

        chunk_n = max(1, _ROUTED_BIAS_MAX_MASK_BYTES // max(1, num_experts * work.element_size()))
        experts = torch.arange(num_experts, device=work.device, dtype=expert_ids.dtype)
        if chunk_n >= n_routes:
            mask = (expert_ids.unsqueeze(0) == experts.unsqueeze(1)).to(work_dtype)
            return torch.mm(mask, work)
        out = work.new_zeros((num_experts, width))
        for start in range(0, n_routes, chunk_n):
            end = min(start + chunk_n, n_routes)
            mask = (expert_ids[start:end].unsqueeze(0) == experts.unsqueeze(1)).to(work_dtype)
            out = torch.addmm(out, mask, work[start:end])
        return out

    if torch.is_autocast_enabled(work.device.type):
        with torch.amp.autocast(work.device.type, enabled=False):
            out = _compute()
    else:
        out = _compute()
    return out if out.dtype == orig_dtype else out.to(orig_dtype)


class _RoutedBiasAdd(torch.autograd.Function):
    """Add per-expert bias to routed activations with contention-free backward and fwAD JVP."""

    @staticmethod
    def forward(y, bias, expert_ids):
        if bias.dtype != y.dtype:
            bias = bias.to(y.dtype)
        return y + bias.index_select(0, expert_ids)

    @staticmethod
    def setup_context(ctx, inputs, output):
        y, bias, expert_ids = inputs
        ctx.save_for_backward(expert_ids)
        ctx.save_for_forward(expert_ids)
        ctx.num_experts = bias.shape[0]
        ctx.y_dtype = y.dtype
        ctx.bias_dtype = bias.dtype

    @staticmethod
    def backward(ctx, grad_output):
        (expert_ids,) = ctx.saved_tensors
        grad_y = None
        if ctx.needs_input_grad[0]:
            grad_y = grad_output if grad_output.dtype == ctx.y_dtype else grad_output.to(ctx.y_dtype)
        grad_bias = None
        if ctx.needs_input_grad[1]:
            grad_bias = _reduce_routed_grad(grad_output, expert_ids, ctx.num_experts)
            if grad_bias.dtype != ctx.bias_dtype:
                grad_bias = grad_bias.to(ctx.bias_dtype)
        return grad_y, grad_bias, None

    @staticmethod
    def jvp(ctx, grad_y, grad_bias, grad_ids):
        if grad_bias is None:
            if grad_y is None:
                return None
            return grad_y if grad_y.dtype == ctx.y_dtype else grad_y.to(ctx.y_dtype)
        (expert_ids,) = ctx.saved_tensors
        if grad_bias.dtype != ctx.y_dtype:
            grad_bias = grad_bias.to(ctx.y_dtype)
        if grad_y is None:
            if grad_bias.requires_grad:
                zeros = grad_bias.new_zeros((expert_ids.shape[0], grad_bias.shape[1]))
                return _RoutedBiasAdd.apply(zeros, grad_bias, expert_ids)
            return grad_bias.index_select(0, expert_ids)
        if grad_y.dtype != ctx.y_dtype:
            grad_y = grad_y.to(ctx.y_dtype)
        return _RoutedBiasAdd.apply(grad_y, grad_bias, expert_ids)


class _RoutedBiasAddCompiled(torch.autograd.Function):
    """Dynamo-traceable variant of ``_RoutedBiasAdd`` (no custom ``jvp``)."""

    @staticmethod
    def forward(ctx, y, bias, expert_ids):
        ctx.save_for_backward(expert_ids)
        ctx.num_experts = bias.shape[0]
        ctx.y_dtype = y.dtype
        ctx.bias_dtype = bias.dtype
        if bias.dtype != y.dtype:
            bias = bias.to(y.dtype)
        return y + bias.index_select(0, expert_ids)

    @staticmethod
    def backward(ctx, grad_output):
        (expert_ids,) = ctx.saved_tensors
        grad_y = None
        if ctx.needs_input_grad[0]:
            grad_y = grad_output if grad_output.dtype == ctx.y_dtype else grad_output.to(ctx.y_dtype)
        grad_bias = None
        if ctx.needs_input_grad[1]:
            grad_bias = _reduce_routed_grad(grad_output, expert_ids, ctx.num_experts)
            if grad_bias.dtype != ctx.bias_dtype:
                grad_bias = grad_bias.to(ctx.bias_dtype)
        return grad_y, grad_bias, None


def _add_routed_bias(y, bias, expert_ids):
    if torch.compiler.is_compiling():
        return _RoutedBiasAddCompiled.apply(y, bias, expert_ids)
    return _RoutedBiasAdd.apply(y, bias, expert_ids)


def _has_forward_ad(*tensors):
    if torch.compiler.is_compiling():
        return False
    functorch_active = getattr(torch._C, "_are_functorch_transforms_active", None)
    if (functorch_active is not None and functorch_active()) or getattr(
        torch.autograd.forward_ad, "_current_level", -1
    ) >= 0:
        return True
    for tensor in tensors:
        if tensor is not None and torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None:
            return True
    return False


class _RoutedLinear(torch.autograd.Function):
    """Selected-expert matmuls with a bounded temporary in both passes.

    Backward gathers weights again instead of saving one matrix per route.
    That keeps activation memory proportional to routes, not routes*weights.
    """

    @staticmethod
    def forward(ctx, inputs, weights, expert_ids, bias):
        x_orig_dtype = inputs.dtype
        w_orig_dtype = weights.dtype
        b_orig_dtype = None if bias is None else bias.dtype
        dev_type = inputs.device.type
        if (
            torch.amp.autocast_mode.is_autocast_available(dev_type)
            and torch.is_autocast_enabled(dev_type)
        ):
            compute_dtype = torch.get_autocast_dtype(dev_type)
        else:
            compute_dtype = inputs.dtype
        x_c = inputs if inputs.dtype == compute_dtype else inputs.to(compute_dtype)
        w_c = weights if weights.dtype == compute_dtype else weights.to(compute_dtype)
        b_c = None if bias is None else (bias if bias.dtype == compute_dtype else bias.to(compute_dtype))
        ctx.save_for_backward(inputs, weights, expert_ids)
        ctx.has_bias = bias is not None
        ctx.x_dtype = x_orig_dtype
        ctx.w_dtype = w_orig_dtype
        ctx.b_dtype = b_orig_dtype
        ctx.compute_dtype = compute_dtype
        weight_bytes = max(1, w_c.shape[1] * w_c.shape[2] * w_c.element_size())
        tile = max(1, min(64, (16 * 1024 * 1024) // weight_bytes))
        ctx.tile = tile
        out = x_c.new_empty((x_c.shape[0], w_c.shape[1]))
        for start in range(0, x_c.shape[0], tile):
            end = start + tile
            chosen = w_c[expert_ids[start:end]]
            result = torch.bmm(chosen, x_c[start:end].unsqueeze(-1)).squeeze(-1)
            if b_c is not None:
                result = result + b_c[expert_ids[start:end]]
            out[start:end] = result
        return out

    @staticmethod
    def backward(ctx, gradient):
        inputs, weights, expert_ids = ctx.saved_tensors
        compute_dtype = ctx.compute_dtype
        x_c = inputs if inputs.dtype == compute_dtype else inputs.to(compute_dtype)
        w_c = weights if weights.dtype == compute_dtype else weights.to(compute_dtype)
        if gradient.dtype != compute_dtype:
            gradient = gradient.to(compute_dtype)
        need_x = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        grad_enabled = torch.is_grad_enabled()
        in_chunks = [] if (need_x and grad_enabled) else None
        input_gradient = torch.empty_like(x_c) if (need_x and not grad_enabled) else None
        weight_gradient = torch.zeros_like(w_c) if need_w else None
        bias_gradient = (
            _reduce_routed_grad(gradient, expert_ids, w_c.shape[0])
            if ctx.has_bias and ctx.needs_input_grad[3]
            else None
        )
        if need_x or need_w:
            for start in range(0, x_c.shape[0], ctx.tile):
                end = start + ctx.tile
                ids = expert_ids[start:end]
                grad = gradient[start:end]
                if need_x:
                    gx_chunk = torch.bmm(w_c[ids].transpose(1, 2), grad.unsqueeze(-1)).squeeze(-1)
                    if grad_enabled:
                        in_chunks.append(gx_chunk)
                    else:
                        input_gradient[start:end] = gx_chunk
                if need_w:
                    products = grad.unsqueeze(-1) * x_c[start:end].unsqueeze(1)
                    if grad_enabled:
                        weight_gradient = weight_gradient.index_add(0, ids, products)
                    else:
                        weight_gradient.index_add_(0, ids, products)
        if need_x:
            if grad_enabled:
                input_gradient = (
                    torch.cat(in_chunks, dim=0)
                    if in_chunks
                    else x_c.new_empty((0, x_c.shape[1]))
                )
            if input_gradient.dtype != ctx.x_dtype:
                input_gradient = input_gradient.to(ctx.x_dtype)
        if weight_gradient is not None and weight_gradient.dtype != ctx.w_dtype:
            weight_gradient = weight_gradient.to(ctx.w_dtype)
        if bias_gradient is not None and bias_gradient.dtype != ctx.b_dtype:
            bias_gradient = bias_gradient.to(ctx.b_dtype)
        return input_gradient, weight_gradient, None, bias_gradient


def _routed_linear(inputs, weights, expert_ids, bias):
    if _has_forward_ad(inputs, weights, bias):
        if inputs.shape[0] == 0:
            return inputs.new_zeros((0, weights.shape[1]))
        weight_bytes = max(1, weights.shape[1] * weights.shape[2] * weights.element_size())
        tile = max(1, min(64, (16 * 1024 * 1024) // weight_bytes))
        chunks = []
        for start in range(0, inputs.shape[0], tile):
            end = start + tile
            ids = expert_ids[start:end]
            result = torch.bmm(weights[ids], inputs[start:end].unsqueeze(-1)).squeeze(-1)
            if bias is not None:
                result = result + bias[ids]
            chunks.append(result)
        return torch.cat(chunks, dim=0)
    return _RoutedLinear.apply(inputs, weights, expert_ids, bias)


def _align_dtype(tensor, dtype):
    return tensor if tensor is None or tensor.dtype == dtype else tensor.to(dtype)


def _validate(args):
    if args["top_k"] > args["experts"]:
        raise HNDLError("E_ARGUMENT", f"top_k={args['top_k']} must be <= experts={args['experts']}")


def _reference(module):
    """Dense reference oracle: evaluate router and all experts without sparse indexing."""
    activation = ACTIVATIONS[module.activation]

    def expert_forward(expert, h):
        if module.expert_kind == "swiglu":
            return F.linear(
                F.silu(F.linear(h, expert.gate.weight, expert.gate.bias)) * F.linear(h, expert.up.weight, expert.up.bias),
                expert.down.weight, expert.down.bias,
            )
        return F.linear(activation(F.linear(h, expert.up.weight, expert.up.bias)), expert.down.weight, expert.down.bias)

    def run(x):
        flat = x.reshape(-1, module.d_model)
        logits = F.linear(flat, module.router.weight)
        values, indices = torch.topk(logits, module.top_k, dim=-1)
        if module.scoring == "sigmoid":
            scores = torch.sigmoid(values)
            weights = scores / (scores.sum(dim=-1, keepdim=True).clamp(min=1e-4))
        else:
            weights = torch.softmax(values, dim=-1)
        gates = torch.zeros_like(logits).scatter(1, indices, weights)
        weight_position = getattr(module, "weight_position", "post")
        if weight_position == "pre":
            sel = torch.zeros_like(logits).scatter(1, indices, torch.ones_like(weights))
            expert_outputs = torch.stack(
                [expert_forward(e, flat * gates[:, idx : idx + 1].to(flat.dtype)) for idx, e in enumerate(module.experts)],
                dim=-1,
            )
            scaled = (expert_outputs * sel.to(expert_outputs.dtype).unsqueeze(1)).sum(dim=-1)
        else:
            expert_outputs = torch.stack([expert_forward(e, flat) for e in module.experts], dim=-1)
            scaled = (expert_outputs * gates.unsqueeze(1)).sum(dim=-1)
        factor = getattr(module, "routed_scaling_factor", 1.0)
        if factor != 1.0:
            scaled = scaled * factor
        return scaled.reshape(x.shape)

    return run


class Expert(nn.Module):
    """One feed-forward expert: ``down(activation(up(x)))``."""

    def __init__(self, d_model, hidden, activation, bias=True):
        super().__init__()
        self.up = nn.Linear(d_model, hidden, bias=bias)
        self.down = nn.Linear(hidden, d_model, bias=bias)
        self.activation = ACTIVATIONS[activation]

    def forward(self, x):
        return self.down(self.activation(self.up(x)))


class SwiGLUExpert(nn.Module):
    """One 3-projection SwiGLU expert: ``down(silu(gate(x)) * up(x))``."""

    def __init__(self, d_model, hidden, bias=True):
        super().__init__()
        self.gate = nn.Linear(d_model, hidden, bias=bias)
        self.up = nn.Linear(d_model, hidden, bias=bias)
        self.down = nn.Linear(hidden, d_model, bias=bias)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


@operator(
    "moe",
    summary="Sparse mixture of experts: route every token to its top-k feed-forward experts.",
    shape="x[B, ..., D] -> out[B, ..., D]",
    relation=non_image,
    args={
        "experts": Arg(int, min=1, max=MAX_DIMENSION_LITERAL, help="Number of feed-forward experts."),
        "hidden": Arg(int, min=1, max=MAX_DIMENSION_LITERAL, help="Inner width of every expert's feed-forward."),
        "top_k": Arg(int, 2, min=1, positional=True,
                     help="Experts each token is routed to; must not exceed experts."),
        "activation": Arg(str, "gelu", positional=False, choices=ACTIVATION_NAMES,
                          help='Nonlinearity inside each expert: "gelu", "gelu_tanh", "relu" or "silu".'),
        "expert_kind": Arg(str, "mlp", choices=("mlp", "swiglu"), positional=False, since="0.9.0",
                           help='Expert architecture: "mlp" (2-layer) or "swiglu" (3-projection gated).'),
        "bias": Arg(bool, True, positional=False, since="0.9.0",
                    help="Enable learned biases in expert projections."),
        "scoring": Arg(str, "softmax", choices=("softmax", "sigmoid"), positional=False, since="0.9.0",
                       help='Routing gate affinity normalization: "softmax" or "sigmoid".'),
        "routed_scaling_factor": Arg(
            float,
            1.0,
            min=0.0,
            exclusive_min=True,
            positional=False,
            since="0.10.0",
            help="Multiplier applied to routed expert outputs.",
        ),
        "weight_position": Arg(
            str,
            "post",
            choices=("post", "pre"),
            positional=False,
            since="0.21.0",
            help="Where router weights multiply activations: 'post' (standard w * expert(x)) or "
                 "'pre' (Llama 4 style expert(w * x)).",
        ),
    },
    validate=_validate,
    reference=_reference,
    examples=[
        Example("linear(16)\nmoe(4, 32)\nlinear()", ("B", 8), ("B", 4),
                "Four experts, two of which see each example; the mixture keeps the width at 16."),
        Example("moe(2, 16, top_k=1)\nlinear()", ("B", 4, 8), ("B", 4, 3),
                "On a [B, T, D] sequence every position is routed independently; top_k=1 is hard routing."),
        Example('moe(3, 24, activation="silu")', ("B", 6, 12), ("B", 6, 12),
                "The operator preserves its input shape, so it drops into a residual stack unchanged."),
        Example('moe(4, 32, expert_kind="swiglu", bias=False)', ("B", 8), ("B", 8),
                "Four bias-free SwiGLU experts routed with top-2 softmax gating."),
        Example('moe(4, 32, scoring="sigmoid")', ("B", 8), ("B", 8),
                "Top-2 routing with sigmoid affinity scoring normalized over selected experts."),
        Example('moe(4, 32, expert_kind="swiglu", bias=False, scoring="sigmoid", weight_position="pre")', ("B", 8), ("B", 8),
                "Llama 4 style pre-weighted MoE multiplying router weights into expert inputs before SwiGLU."),
    ],
    category="sequence",
)
class MixtureOfExperts(nn.Module):
    """A sparsely gated mixture of experts over the last axis of ``[B, D]`` or
    ``[B, T, D]`` inputs. Every row of the flattened tensor (one example, or
    one position of one example) is a *token* and is routed independently.

    ```text
    logits  = router(x)                        # [N, experts], bias-free linear
    v, idx  = topk(logits, top_k)              # the top_k experts per token
    w       = softmax(v) or sigmoid(v)/sum     # renormalized over the selection
    out     = sum_k w[:, k] * expert[idx[:, k]](x)
    ```

    Each expert is either ``down(activation(up(x)))`` (for ``expert_kind="mlp"``)
    or ``down(silu(gate(x)) * up(x))`` (for ``expert_kind="swiglu"``).
    With ``weight_position="post"`` (default), router weights scale each
    expert's output (``sum_k w[:, k] * expert[idx[:, k]](x)``). With
    ``weight_position="pre"`` (Llama 4 style), router weights scale each
    expert's input before the FFN (``sum_k expert[idx[:, k]](w[:, k] * x)``),
    masking unselected experts cleanly even when ``bias=True``.
    The experts live in an ``nn.ModuleList`` named ``experts``; the router is
    ``router.weight``.
    """

    def __init__(self, experts, hidden, top_k, activation, *, D,
                 expert_kind="mlp", bias=True, scoring="softmax", routed_scaling_factor=1.0,
                 weight_position="post"):
        super().__init__()
        if weight_position not in ("post", "pre"):
            raise HNDLError("E_ARGUMENT", f"moe weight_position must be 'post' or 'pre', got {weight_position!r}")
        self.d_model = D
        self.hidden = hidden
        self.top_k = top_k
        self.activation = activation
        self.expert_kind = expert_kind
        self.bias = bool(bias)
        self.scoring = scoring
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.weight_position = str(weight_position)
        self._dispatch = "auto"
        self._max_padding_bytes = 16 * 1024 * 1024
        self.router = nn.Linear(D, experts, bias=False)
        if expert_kind == "swiglu":
            self.experts = nn.ModuleList(SwiGLUExpert(D, hidden, bias=bias) for _ in range(experts))
        else:
            self.experts = nn.ModuleList(Expert(D, hidden, activation, bias=bias) for _ in range(experts))

    def configure_dispatch(self, mode="auto", *, max_padding_bytes=16 * 1024 * 1024):
        """Select automatic, strictly sparse, padded, or static dense expert dispatch.

        Automatic dispatch prefers supported grouped GEMM. Its portable
        fallback uses small padded batches below the estimated activation
        budget, and bounded selected-route execution above it. Dense dispatch
        evaluates all experts with static masking (zero dynamic indexing/sort)
        for static graph and ONNX export.
        """
        if mode not in ("auto", "sparse", "padded", "dense"):
            raise ValueError("expert dispatch must be 'auto', 'sparse', 'padded', or 'dense'")
        if type(max_padding_bytes) is not int or max_padding_bytes < 0:
            raise ValueError("max_padding_bytes must be a nonnegative integer")
        self._dispatch = mode
        self._max_padding_bytes = max_padding_bytes
        return self

    def _freeze_export_weights(self):
        """Pre-stack expert weights for zero-stack static dense export (used on export clones)."""
        if getattr(self, "_export_stacked", False) or not self._can_batch_experts() or not self.experts:
            return self
        num_experts = self.router.out_features
        with torch.no_grad():
            up_w = torch.stack([e.up.weight.detach() for e in self.experts], dim=0).reshape(
                num_experts * self.hidden, self.d_model
            ).contiguous()
            up_b = (
                torch.stack([e.up.bias.detach() for e in self.experts], dim=0).reshape(
                    num_experts * self.hidden
                ).contiguous()
                if self.bias
                else None
            )
            down_w_t = torch.stack([e.down.weight.detach() for e in self.experts], dim=0).transpose(
                1, 2
            ).contiguous()
            down_b = (
                torch.stack([e.down.bias.detach() for e in self.experts], dim=0).unsqueeze(1).contiguous()
                if self.bias
                else None
            )
            if self.expert_kind == "swiglu":
                gate_w = torch.stack([e.gate.weight.detach() for e in self.experts], dim=0).reshape(
                    num_experts * self.hidden, self.d_model
                ).contiguous()
                gate_b = (
                    torch.stack([e.gate.bias.detach() for e in self.experts], dim=0).reshape(
                        num_experts * self.hidden
                    ).contiguous()
                    if self.bias
                    else None
                )
            else:
                gate_w = gate_b = None
            expert_ids = torch.arange(num_experts, device=up_w.device, dtype=torch.int64).view(1, 1, num_experts)
        self.register_parameter("_export_up_w", nn.Parameter(up_w, requires_grad=False))
        self.register_parameter("_export_up_b", None if up_b is None else nn.Parameter(up_b, requires_grad=False))
        self.register_parameter("_export_down_w_t", nn.Parameter(down_w_t, requires_grad=False))
        self.register_parameter(
            "_export_down_b", None if down_b is None else nn.Parameter(down_b, requires_grad=False)
        )
        self.register_parameter(
            "_export_gate_w", None if gate_w is None else nn.Parameter(gate_w, requires_grad=False)
        )
        self.register_parameter(
            "_export_gate_b", None if gate_b is None else nn.Parameter(gate_b, requires_grad=False)
        )
        self.register_buffer("_export_expert_ids", expert_ids)
        self._activation_fn = ACTIVATIONS[self.activation]
        self._export_stacked = True
        self.experts = nn.ModuleList()
        return self

    def _forward_dense(self, flat, indices, weights, compute_dtype):
        num_experts = self.router.out_features
        expert_ids = self._buffers.get("_export_expert_ids")
        if expert_ids is None or expert_ids.device != indices.device:
            expert_ids = torch.arange(num_experts, device=indices.device, dtype=indices.dtype).view(
                1, 1, num_experts
            )
        gate_mask = (indices.unsqueeze(-1) == expert_ids).to(weights.dtype)
        gates = (gate_mask * weights.unsqueeze(-1)).sum(dim=1)
        x_c = flat.to(compute_dtype) if flat.dtype != compute_dtype else flat
        pre_weight = self.weight_position == "pre"
        if pre_weight:
            sel_mask = gate_mask.sum(dim=1)

        if getattr(self, "_export_stacked", False):
            up_w_c = _align_dtype(self._export_up_w, compute_dtype)
            up_b_c = _align_dtype(self._export_up_b, compute_dtype)
            if pre_weight:
                x_e = x_c.unsqueeze(0) * gates.to(compute_dtype).transpose(0, 1).unsqueeze(-1)
                up_w_3d = up_w_c.reshape(num_experts, self.hidden, self.d_model)
                up = torch.bmm(x_e, up_w_3d.transpose(1, 2))
                if up_b_c is not None:
                    up = up + up_b_c.reshape(num_experts, 1, self.hidden)
                if self.expert_kind == "swiglu":
                    gate_w_c = _align_dtype(self._export_gate_w, compute_dtype).reshape(
                        num_experts, self.hidden, self.d_model
                    )
                    gate_b_c = _align_dtype(self._export_gate_b, compute_dtype)
                    gate = torch.bmm(x_e, gate_w_c.transpose(1, 2))
                    if gate_b_c is not None:
                        gate = gate + gate_b_c.reshape(num_experts, 1, self.hidden)
                    hidden = F.silu(gate) * up
                else:
                    hidden = self._activation_fn(up)
                down_w_t_c = _align_dtype(self._export_down_w_t, compute_dtype)
                down_b_c = _align_dtype(self._export_down_b, compute_dtype)
                down_e = torch.bmm(hidden, down_w_t_c)
                if down_b_c is not None:
                    down_e = down_e + down_b_c
                expert_out = down_e.transpose(0, 1)
            else:
                up = F.linear(x_c, up_w_c, up_b_c).reshape(flat.shape[0], num_experts, self.hidden)
                if self.expert_kind == "swiglu":
                    gate_w_c = _align_dtype(self._export_gate_w, compute_dtype)
                    gate_b_c = _align_dtype(self._export_gate_b, compute_dtype)
                    gate = F.linear(x_c, gate_w_c, gate_b_c).reshape(flat.shape[0], num_experts, self.hidden)
                    hidden = F.silu(gate) * up
                else:
                    hidden = self._activation_fn(up)
                down_w_t_c = _align_dtype(self._export_down_w_t, compute_dtype)
                down_b_c = _align_dtype(self._export_down_b, compute_dtype)
                down_e = torch.bmm(hidden.transpose(0, 1), down_w_t_c)
                if down_b_c is not None:
                    down_e = down_e + down_b_c
                expert_out = down_e.transpose(0, 1)
        elif self._can_batch_experts():
            up_w = expert_parameters(self, "up")
            down_w = expert_parameters(self, "down")
            up_b = expert_parameters(self, "up", "bias") if self.bias else None
            down_b = expert_parameters(self, "down", "bias") if self.bias else None
            up_w_c, up_b_c = _align_dtype(up_w, compute_dtype), _align_dtype(up_b, compute_dtype)
            down_w_c, down_b_c = _align_dtype(down_w, compute_dtype), _align_dtype(down_b, compute_dtype)
            if pre_weight:
                x_e = x_c.unsqueeze(0) * gates.to(compute_dtype).transpose(0, 1).unsqueeze(-1)
                up_in = guard_expert_input(self, "up", x_e, up_w)
                up = torch.bmm(up_in, up_w_c.transpose(1, 2))
                if up_b_c is not None:
                    up = up + up_b_c.unsqueeze(1)
                if self.expert_kind == "swiglu":
                    gate_w = expert_parameters(self, "gate")
                    gate_b = expert_parameters(self, "gate", "bias") if self.bias else None
                    gate_w_c, gate_b_c = _align_dtype(gate_w, compute_dtype), _align_dtype(gate_b, compute_dtype)
                    gate_in = guard_expert_input(self, "gate", x_e, gate_w)
                    gate = torch.bmm(gate_in, gate_w_c.transpose(1, 2))
                    if gate_b_c is not None:
                        gate = gate + gate_b_c.unsqueeze(1)
                    hidden = F.silu(gate) * up
                else:
                    hidden = self.experts[0].activation(up)
                down_in = guard_expert_input(self, "down", hidden, down_w)
                down_e = torch.bmm(down_in, down_w_c.transpose(1, 2))
                if down_b_c is not None:
                    down_e = down_e + down_b_c.unsqueeze(1)
                expert_out = down_e.transpose(0, 1)
            else:
                up_in = guard_expert_input(self, "up", x_c, up_w)
                up = F.linear(
                    up_in,
                    up_w_c.reshape(num_experts * self.hidden, self.d_model),
                    None if up_b_c is None else up_b_c.reshape(num_experts * self.hidden),
                ).reshape(flat.shape[0], num_experts, self.hidden)
                if self.expert_kind == "swiglu":
                    gate_w = expert_parameters(self, "gate")
                    gate_b = expert_parameters(self, "gate", "bias") if self.bias else None
                    gate_w_c, gate_b_c = _align_dtype(gate_w, compute_dtype), _align_dtype(gate_b, compute_dtype)
                    gate_in = guard_expert_input(self, "gate", x_c, gate_w)
                    gate = F.linear(
                        gate_in,
                        gate_w_c.reshape(num_experts * self.hidden, self.d_model),
                        None if gate_b_c is None else gate_b_c.reshape(num_experts * self.hidden),
                    ).reshape(flat.shape[0], num_experts, self.hidden)
                    hidden = F.silu(gate) * up
                else:
                    hidden = self.experts[0].activation(up)
                down_in = guard_expert_input(self, "down", hidden.transpose(0, 1), down_w)
                down_e = torch.bmm(down_in, down_w_c.transpose(1, 2))
                if down_b_c is not None:
                    down_e = down_e + down_b_c.unsqueeze(1)
                expert_out = down_e.transpose(0, 1)
        else:
            if pre_weight:
                expert_out = torch.stack(
                    [expert(flat * gates[:, idx : idx + 1].to(flat.dtype)) for idx, expert in enumerate(self.experts)],
                    dim=1,
                )
            else:
                expert_out = torch.stack([expert(flat) for expert in self.experts], dim=1)

        combine_weights = sel_mask if pre_weight else gates
        out = (expert_out * combine_weights.to(expert_out.dtype).unsqueeze(-1)).sum(dim=1)
        if out.dtype != expert_out.dtype:
            out = out.to(expert_out.dtype)
        if self.routed_scaling_factor != 1.0:
            out = out * self.routed_scaling_factor
        return out

    def _can_batch_experts(self):
        if _global_call_hooks():
            return False
        expected = SwiGLUExpert if self.expert_kind == "swiglu" else Expert
        for expert in self.experts:
            if type(expert) is not expected or "forward" in expert.__dict__ or _has_call_hooks(expert):
                return False
            if expected is Expert and expert.activation is not ACTIVATIONS[self.activation]:
                return False
            for projection in expert._modules.values():
                if (type(projection) is not nn.Linear or "forward" in projection.__dict__
                        or _has_call_hooks(projection)):
                    return False
        return True

    def forward(self, x):
        flat = x.reshape(-1, self.d_model)
        logits = self.router(flat)
        values, indices = torch.topk(logits, self.top_k, dim=-1)
        if self.scoring == "sigmoid":
            scores = torch.sigmoid(values)
            weights = scores / scores.sum(dim=-1, keepdim=True).clamp(min=1e-4)
        else:
            weights = torch.softmax(values, dim=-1)
        autocast_enabled = torch.is_autocast_enabled(flat.device.type)
        compute_dtype = torch.get_autocast_dtype(flat.device.type) if autocast_enabled else flat.dtype
        is_symbolic = isinstance(flat.shape[0], torch.SymInt)
        if not is_symbolic and flat.shape[0] == 0:
            return (flat.to(compute_dtype) if flat.dtype != compute_dtype else flat).reshape(x.shape)

        num_experts = self.router.out_features
        element_size = compute_dtype.itemsize
        aligned = (self.d_model * element_size) % 16 == 0 and (self.hidden * element_size) % 16 == 0
        compiling = torch.compiler.is_compiling()
        if self._dispatch == "dense" or getattr(self, "_export_stacked", False):
            return self._forward_dense(flat, indices, weights, compute_dtype).reshape(x.shape)

        pre_weight = self.weight_position == "pre"

        if not self._can_batch_experts():
            expert_ids = indices.reshape(-1)
            route_weights = weights.reshape(-1, 1)
            has_global_hooks = bool(_global_call_hooks())
            out = None
            for expert_id, expert in enumerate(self.experts):
                routes = torch.where(expert_ids == expert_id)[0]
                if (routes.numel() == 0 and not has_global_hooks
                        and not any(_has_call_hooks(m) for m in expert.modules())):
                    continue
                tokens = torch.div(routes, self.top_k, rounding_mode="floor")
                if pre_weight:
                    x_in = flat[tokens] * route_weights[routes].to(flat.dtype)
                    contribution = expert(x_in)
                else:
                    contribution = expert(flat[tokens])
                    contribution = contribution * route_weights[routes].to(contribution.dtype)
                if out is None:
                    out = flat.new_zeros(flat.shape, dtype=contribution.dtype)
                elif contribution.dtype != out.dtype:
                    contribution = contribution.to(out.dtype)
                out = out.index_add(0, tokens, contribution)
            if out is None:
                out = flat.new_zeros(flat.shape, dtype=compute_dtype)
            if self.routed_scaling_factor != 1.0:
                out = out * self.routed_scaling_factor
            return out.reshape(x.shape)

        up_w = expert_parameters(self, "up")
        down_w = expert_parameters(self, "down")
        up_b = expert_parameters(self, "up", "bias") if self.bias else None
        down_b = expert_parameters(self, "down", "bias") if self.bias else None
        if self.expert_kind == "swiglu":
            gate_w = expert_parameters(self, "gate")
            gate_b = expert_parameters(self, "gate", "bias") if self.bias else None
        else:
            gate_w = gate_b = None

        if self._dispatch in ("auto", "sparse") and has_kernel_dispatch("moe", self):
            packing = getattr(self, "_hndl_packing", False)

            def _invoke_moe(kernel_fn):
                flat_in = flat
                if packing:
                    flat_in = guard_expert_input(self, "up", flat_in, up_w)
                    if self.expert_kind == "swiglu":
                        flat_in = guard_expert_input(self, "gate", flat_in, gate_w)
                return kernel_fn(
                    flat_in,
                    indices,
                    weights,
                    up_w,
                    up_b,
                    down_w,
                    down_b,
                    gate_w,
                    gate_b,
                    num_experts=num_experts,
                    top_k=self.top_k,
                    expert_kind=self.expert_kind,
                    activation=self.activation,
                    compute_dtype=compute_dtype,
                    pre_weight=pre_weight,
                    routed_scaling_factor=self.routed_scaling_factor,
                    guard_down=(lambda t: guard_expert_input(self, "down", t, down_w)) if packing else None,
                )

            dispatched, out_kernel = dispatch_kernel(
                "moe",
                self,
                tensors=(flat, indices, weights, up_w, up_b, down_w, down_b, gate_w, gate_b),
                kwargs={
                    "num_experts": num_experts,
                    "top_k": self.top_k,
                    "expert_kind": self.expert_kind,
                    "activation": self.activation,
                    "compute_dtype": compute_dtype,
                    "pre_weight": pre_weight,
                    "routed_scaling_factor": self.routed_scaling_factor,
                    "dispatch": self._dispatch,
                    "packing": packing,
                },
                invoke=_invoke_moe,
            )
            if dispatched:
                return out_kernel.reshape(x.shape)

        grouped = (
            not _forward_ad_active()
            and (self._dispatch == "auto" or (self._dispatch == "sparse" and flat.is_cuda))
            and getattr(self, "_hndl_grouped_mm", True)
            and hasattr(torch, "_grouped_mm")
            and _supports_async_grouped_mm(flat.device)
            and aligned
            and compute_dtype in (torch.bfloat16, torch.float16, torch.float32)
            and (not compiling or compute_dtype == torch.bfloat16)
        )
        if self._dispatch == "auto" and compiling and not grouped and is_symbolic:
            return self._forward_dense(flat, indices, weights, compute_dtype).reshape(x.shape)
        padded = False
        if not grouped:
            if self._dispatch == "padded":
                padded = True
            elif self._dispatch == "auto" and not is_symbolic:
                estimated_padding = num_experts * flat.shape[0] * (2 * self.d_model + 3 * self.hidden) * element_size
                if estimated_padding <= self._max_padding_bytes:
                    if flat.is_cuda:
                        # On CUDA without async grouped_mm, padded bmm already
                        # allocates max_rows=N_tokens to stay zero-sync; dense
                        # avoids sort/searchsorted/scatter/index_add with identical FLOPs.
                        return self._forward_dense(flat, indices, weights, compute_dtype).reshape(x.shape)
                    padded = True

        if grouped or padded or (not compiling and not flat.is_cuda):
            expert_ids, order = torch.sort(indices.reshape(-1))
            token_ids = torch.div(order, self.top_k, rounding_mode="floor")
            routed_inputs = flat[token_ids]
            if routed_inputs.dtype != compute_dtype:
                routed_inputs = routed_inputs.to(compute_dtype)
            routing_weights = weights.reshape(-1, 1)[order]
            if pre_weight:
                routed_inputs = routed_inputs * routing_weights.to(routed_inputs.dtype)
            up_w_c, up_b_c = _align_dtype(up_w, compute_dtype), _align_dtype(up_b, compute_dtype)
            down_w_c, down_b_c = _align_dtype(down_w, compute_dtype), _align_dtype(down_b, compute_dtype)
            gate_w_c, gate_b_c = _align_dtype(gate_w, compute_dtype), _align_dtype(gate_b, compute_dtype)

            if grouped:
                experts = torch.arange(num_experts, device=expert_ids.device)
                offsets = torch.searchsorted(expert_ids, experts, right=True, out_int32=True)
                if self.expert_kind == "swiglu":
                    if gate_w_c.numel() <= 1_048_576:
                        routed_gu = guard_expert_input(
                            self, "gate", guard_expert_input(self, "up", routed_inputs, up_w), gate_w
                        )
                        w_gu = torch.cat((gate_w_c, up_w_c), dim=1)
                        gu = torch._grouped_mm(routed_gu, w_gu.transpose(1, 2), offsets)
                        if self.bias:
                            gu = _add_routed_bias(gu, torch.cat((gate_b_c, up_b_c), dim=1), expert_ids)
                        gate, up = gu.chunk(2, dim=-1)
                    else:
                        up_in = guard_expert_input(self, "up", routed_inputs, up_w)
                        up = torch._grouped_mm(up_in, up_w_c.transpose(1, 2), offsets)
                        if up_b_c is not None:
                            up = _add_routed_bias(up, up_b_c, expert_ids)
                        gate_in = guard_expert_input(self, "gate", routed_inputs, gate_w)
                        gate = torch._grouped_mm(gate_in, gate_w_c.transpose(1, 2), offsets)
                        if gate_b_c is not None:
                            gate = _add_routed_bias(gate, gate_b_c, expert_ids)
                    hidden = F.silu(gate) * up
                else:
                    up_in = guard_expert_input(self, "up", routed_inputs, up_w)
                    up = torch._grouped_mm(up_in, up_w_c.transpose(1, 2), offsets)
                    if up_b_c is not None:
                        up = _add_routed_bias(up, up_b_c, expert_ids)
                    hidden = self.experts[0].activation(up)
                down_in = guard_expert_input(self, "down", hidden, down_w)
                expert_out = torch._grouped_mm(down_in, down_w_c.transpose(1, 2), offsets)
                if down_b_c is not None:
                    expert_out = _add_routed_bias(expert_out, down_b_c, expert_ids)
                if not pre_weight:
                    expert_out = expert_out * routing_weights.to(expert_out.dtype)
            elif padded:
                experts = torch.arange(num_experts, device=expert_ids.device)
                offsets = torch.searchsorted(expert_ids, experts)
                rows = torch.arange(expert_ids.shape[0], device=flat.device) - offsets[expert_ids]
                if flat.device.type == "cpu" and not compiling:
                    ends = torch.searchsorted(expert_ids, experts, right=True)
                    max_rows = int((ends - offsets).max().item())
                else:
                    max_rows = flat.shape[0]
                packed_x = routed_inputs.new_zeros((num_experts, max_rows, self.d_model))
                packed_x[expert_ids, rows] = routed_inputs
                up_in = guard_expert_input(self, "up", packed_x, up_w)
                up = torch.bmm(up_in, up_w_c.transpose(1, 2))
                if up_b_c is not None:
                    up = up + up_b_c.unsqueeze(1)
                if self.expert_kind == "swiglu":
                    gate_in = guard_expert_input(self, "gate", packed_x, gate_w)
                    gate = torch.bmm(gate_in, gate_w_c.transpose(1, 2))
                    if gate_b_c is not None:
                        gate = gate + gate_b_c.unsqueeze(1)
                    hidden = F.silu(gate) * up
                else:
                    hidden = self.experts[0].activation(up)
                down_in = guard_expert_input(self, "down", hidden, down_w)
                down = torch.bmm(down_in, down_w_c.transpose(1, 2))
                if down_b_c is not None:
                    down = down + down_b_c.unsqueeze(1)
                expert_out = down[expert_ids, rows]
                if not pre_weight:
                    expert_out = expert_out * routing_weights.to(down.dtype)
            else:
                # Sparse bounded-memory dispatch: one contiguous slice per active expert (no weight copies).
                counts = torch.bincount(expert_ids, minlength=num_experts).tolist()
                routed_up = guard_expert_input(self, "up", routed_inputs, up_w)
                up_chunks = routed_up.split(counts, dim=0)
                hidden_parts = []
                if self.expert_kind == "swiglu":
                    routed_gate = guard_expert_input(self, "gate", routed_inputs, gate_w)
                    gate_chunks = routed_gate.split(counts, dim=0)
                    for e, count in enumerate(counts):
                        if count == 0:
                            continue
                        u = F.linear(up_chunks[e], up_w_c[e], None if up_b_c is None else up_b_c[e])
                        g = F.linear(gate_chunks[e], gate_w_c[e], None if gate_b_c is None else gate_b_c[e])
                        hidden_parts.append(F.silu(g) * u)
                else:
                    act = self.experts[0].activation
                    for e, count in enumerate(counts):
                        if count == 0:
                            continue
                        u = F.linear(up_chunks[e], up_w_c[e], None if up_b_c is None else up_b_c[e])
                        hidden_parts.append(act(u))
                hidden = guard_expert_input(self, "down", torch.cat(hidden_parts, dim=0), down_w)
                down_chunks = hidden.split(counts, dim=0)
                out_parts = []
                for e, count in enumerate(counts):
                    if count == 0:
                        continue
                    out_parts.append(
                        F.linear(down_chunks[e], down_w_c[e], None if down_b_c is None else down_b_c[e])
                    )
                expert_out = torch.cat(out_parts, dim=0)
                if not pre_weight:
                    expert_out = expert_out * routing_weights.to(expert_out.dtype)
        else:
            expert_ids = indices.reshape(-1)
            token_ids = torch.arange(flat.shape[0], device=flat.device).repeat_interleave(self.top_k)
            routed_inputs = flat[token_ids]
            if routed_inputs.dtype != compute_dtype:
                routed_inputs = routed_inputs.to(compute_dtype)
            routing_weights = weights.reshape(-1, 1)
            if pre_weight:
                routed_inputs = routed_inputs * routing_weights.to(routed_inputs.dtype)
            up_w_c, up_b_c = _align_dtype(up_w, compute_dtype), _align_dtype(up_b, compute_dtype)
            down_w_c, down_b_c = _align_dtype(down_w, compute_dtype), _align_dtype(down_b, compute_dtype)
            gate_w_c, gate_b_c = _align_dtype(gate_w, compute_dtype), _align_dtype(gate_b, compute_dtype)
            up = _routed_linear(guard_expert_input(self, "up", routed_inputs, up_w), up_w_c, expert_ids, up_b_c)
            if self.expert_kind == "swiglu":
                gate = _routed_linear(
                    guard_expert_input(self, "gate", routed_inputs, gate_w), gate_w_c, expert_ids, gate_b_c
                )
                hidden = F.silu(gate) * up
            else:
                hidden = self.experts[0].activation(up)
            expert_out = _routed_linear(
                guard_expert_input(self, "down", hidden, down_w), down_w_c, expert_ids, down_b_c
            )
            if not pre_weight:
                expert_out = expert_out * routing_weights.to(expert_out.dtype)

        out = flat.new_zeros(flat.shape, dtype=expert_out.dtype).index_add(0, token_ids, expert_out)
        if self.routed_scaling_factor != 1.0:
            out = out * self.routed_scaling_factor
        return out.reshape(x.shape)

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        if getattr(self, "_hndl_packing", False):
            clear_packed_cache(self)
        return result

    def extra_repr(self):
        opts = f", expert_kind={self.expert_kind!r}" if self.expert_kind != "mlp" else ""
        if not self.bias:
            opts += ", bias=False"
        if self.scoring != "softmax":
            opts += f", scoring={self.scoring!r}"
        if getattr(self, "routed_scaling_factor", 1.0) != 1.0:
            opts += f", routed_scaling_factor={self.routed_scaling_factor}"
        if getattr(self, "weight_position", "post") != "post":
            opts += f", weight_position={self.weight_position!r}"
        return (f"experts={self.router.out_features}, hidden={self.hidden}, top_k={self.top_k}, "
                f"activation={self.activation!r}{opts}")
