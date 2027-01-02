from collections.abc import Callable, Mapping, Sequence
from typing import Any, overload

from .operator import Operator
from .registry import Registry
from .types import Graph, Node, ResolvedPlan

class Symbol:
    ref: str
    def __init__(self, owner: Capture, ref: str) -> None: ...
    def __repr__(self) -> str: ...

class Capture:
    registry: Registry
    input_shape: tuple[int | str, ...]
    output_shape: tuple[int | str, ...]
    dtype: str
    nodes: list[Node]
    inputs: dict[str, Symbol]
    input: Symbol
    current: Symbol | None
    def __init__(
        self,
        *,
        input_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
        output_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
        dtype: str = ...,
        registry: Registry | None = ...,
        frontend: str = ...,
        limits: Mapping[str, int] | None = ...,
        input_dtype: str | Mapping[str, str] | None = ...,
    ) -> None: ...
    def __enter__(self) -> Capture: ...
    def __exit__(self, *exc: Any) -> None: ...
    def emit(
        self,
        op: Operator,
        positional: Sequence[Any],
        keyword: Mapping[str, Any],
        *,
        source: Mapping[str, Any] | None = ...,
    ) -> Symbol | tuple[Symbol, ...]: ...
    def finish(self, selected: Any = ...) -> Graph: ...

class OperatorNamespace:
    def __init__(self, registry: Registry | None = ...) -> None: ...
    def __repr__(self) -> str: ...
    def __dir__(self) -> list[str]: ...
    @staticmethod
    def scope(prefix: str): ...
    def loop(
        self,
        body: Callable[..., Any],
        state: Symbol | Mapping[str, Symbol],
        *,
        const: Mapping[str, Symbol] | None = None,
        steps: int = 1,
        step_input: str | None = None,
        step_dtype: str = 'int64',
        backprop_steps: int | None = None,
        halt_port: str | None = None,
        halt_mode: str = 'ponder',
        halt_threshold: float = 0.99,
        kv_mode: str = 'per_iteration',
        name: str | None = None,
    ) -> Symbol | tuple[Symbol, ...]: ...
    def moe_block(
        self,
        body: Callable[..., Any],
        x: Symbol | None = None,
        *,
        experts: int = ...,
        top_k: int = 2,
        granularity: str = 'sample',
        scoring: str = 'softmax',
        routed_scaling_factor: float = 1.0,
        router_bias: bool = False,
        const: Mapping[str, Symbol] | None = None,
        name: str | None = None,
        init: Mapping[str, Any] | None = None,
        trainable: Mapping[str, bool] | bool | None = None,
        tie: Mapping[str, str] | str | None = None,
    ) -> Symbol: ...
    def route(
        self,
        branches: Sequence[Callable[..., Any]],
        x: Symbol | None = None,
        route_ids: Symbol | None = None,
        *,
        granularity: str = 'token',
        const: Mapping[str, Symbol] | None = None,
        name: str | None = None,
        init: Mapping[str, Any] | None = None,
        trainable: Mapping[str, bool] | bool | None = None,
        tie: Mapping[str, str] | str | None = None,
    ) -> Symbol | tuple[Symbol, ...]: ...
    def ttt_memory(
        self,
        body: Callable[..., Any],
        q: Symbol,
        k: Symbol,
        v: Symbol,
        *,
        lr: Symbol | None = None,
        decay: Symbol | None = None,
        momentum: Symbol | None = None,
        chunk_size: int = 16,
        loss: str = 'l2',
        huber_delta: float = 1.0,
        grad_clip: float | None = None,
        default_lr: float = 0.1,
        default_decay: float = 0.0,
        default_momentum: float = 0.0,
        name: str | None = None,
        init: Mapping[str, Any] | None = None,
        trainable: Mapping[str, bool] | bool | None = None,
        tie: Mapping[str, str] | str | None = None,
    ) -> Symbol: ...
    def affine_flow(
        self,
        cond_fn: Callable[..., Any],
        x: Symbol | None = None,
        *,
        reverse: bool = False,
        scale_clamp: float | None = 5.0,
        const: Mapping[str, Symbol] | None = None,
        name: str | None = None,
        init: Mapping[str, Any] | None = None,
        trainable: Mapping[str, bool] | bool | None = None,
        tie: Mapping[str, str] | str | None = None,
    ) -> tuple[Symbol, Symbol]: ...
    def input_grad(
        self,
        fn: Callable[..., Any],
        x: Symbol | None = None,
        const: Symbol | Mapping[str, Symbol] | None = None,
        *,
        create_graph: str = 'auto',
        name: str | None = None,
        init: Mapping[str, Any] | None = None,
        trainable: Mapping[str, bool] | bool | None = None,
        tie: Mapping[str, str] | str | None = None,
    ) -> tuple[Symbol, Symbol]: ...
    def jvp(
        self,
        fn: Callable[..., Any],
        primals: Symbol | Sequence[Symbol],
        tangents: Symbol | Sequence[Symbol],
        const: Symbol | Mapping[str, Symbol] | None = None,
        *,
        stop_tangent_grad: bool = False,
        name: str | None = None,
        init: Mapping[str, Any] | None = None,
        trainable: Mapping[str, bool] | bool | None = None,
        tie: Mapping[str, str] | str | None = None,
    ) -> tuple[Symbol, Symbol]: ...
    def adaln_zero(self, x: Symbol, cond: Symbol, *, eps: float = 1e-06, gate: bool = True, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> tuple[Symbol, ...]:
        """Rank-3 adaptive LayerNorm-Zero conditioning modulation for Diffusion Transformers.

        Rank-3 adaptive LayerNorm-Zero conditioning modulation for Diffusion Transformers.

Maps a global conditioning vector ``cond[B, D_cond]`` or per-token conditioning
sequence ``cond[B, T, D_cond]`` through a zero-initialized linear layer to
produce shift, scale, and optional dimension-wise gate parameters:
``shift, scale, gate = Linear(SiLU(cond)).chunk(3, dim=-1)`` (when ``gate=True``)
``shift, scale = Linear(SiLU(cond)).chunk(2, dim=-1)`` (when ``gate=False``)
``normed = LayerNorm(x, affine=False)``
``out = (1 + scale) * normed + shift``
``gate_out = gate`` (broadcast across ``T`` when ``cond`` is rank 2).
        """
        ...
    @overload
    def adaptive_avg_pool(self, x: Symbol, output_size: int | tuple[int, int] | None = None, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Average-pool [B, C, H, W] images to a fixed output height and width.

        Averages each ``[B, C, H_in, W_in]`` feature map over a grid of
``output_size = (H_out, W_out)`` windows, producing
``[B, C, H_out, W_out]``. Window ``i`` along an axis of extent ``n`` with
``k`` outputs covers

```text
[floor(i * n / k), ceil((i + 1) * n / k))
```

so the windows tile the axis, overlap when ``k`` does not divide ``n``,
and repeat a single element when ``k > n`` (an upsampling by replication,
which torch permits). The operation has no parameters and behaves
identically in train and eval mode.

### Determinism and higher-order gradients

Every path produces the values of `torch.nn.functional.adaptive_avg_pool2d`
within floating-point tolerance, but which path runs decides whether the
backward pass is deterministic on CUDA:

| Case | Implementation | Deterministic on CUDA |
| --- | --- | --- |
| `H_in % H_out == 0` and `W_in % W_out == 0` | reshape to `[B, C, H_out, H_in//H_out, W_out, W_in//W_out]`, then `mean` over the two window axes | yes |
| ragged extents, `H_out * W_out <= 64` | the windows written out with slicing and `stack` | yes |
| ragged extents, `H_out * W_out > 64` | `F.adaptive_avg_pool2d` | **no** |

The first two paths are built from `reshape`, `mean`, slicing and `stack`,
none of which accumulate with atomics, so they do not raise under
`torch.use_deterministic_algorithms(True)`, they repeat bit-identical
gradients run to run, and they differentiate to arbitrary order. That
makes the common critic pooling — a power-of-two map pooled to 4x4 —
usable with a gradient penalty, which takes a second derivative through
the pool.

The third path falls back to torch's own kernel, whose CUDA backward
accumulates with atomic adds: it raises ``adaptive_avg_pool2d_backward_cuda
does not have a deterministic implementation`` under
`torch.use_deterministic_algorithms(True)`, and its gradients are only
reproducible run to run on the CPU. It is reached only by a ragged pool to
more than 64 windows; pool to a divisor of the input extents, or to a
smaller grid, to stay on a deterministic path.

Shape inference runs forward only for the spatial axes: ``H_out`` and
``W_out`` come from ``output_size``, but ``H_in`` and ``W_in`` are *not*
inferable backward, because every input extent maps to the requested
output. Give the input extents from the network input or the preceding
operation. The channel count ``C`` is preserved and flows both ways, and
``output_size`` itself can be inferred backward from a known output shape.

The average is accumulated in the input dtype; in ``float16`` a very large
window loses precision, so pool in two stages if that matters.
        """
        ...
    @overload
    def adaptive_avg_pool(self, output_size: int | tuple[int, int] | None = None, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Average-pool [B, C, H, W] images to a fixed output height and width.

        Averages each ``[B, C, H_in, W_in]`` feature map over a grid of
``output_size = (H_out, W_out)`` windows, producing
``[B, C, H_out, W_out]``. Window ``i`` along an axis of extent ``n`` with
``k`` outputs covers

```text
[floor(i * n / k), ceil((i + 1) * n / k))
```

so the windows tile the axis, overlap when ``k`` does not divide ``n``,
and repeat a single element when ``k > n`` (an upsampling by replication,
which torch permits). The operation has no parameters and behaves
identically in train and eval mode.

### Determinism and higher-order gradients

Every path produces the values of `torch.nn.functional.adaptive_avg_pool2d`
within floating-point tolerance, but which path runs decides whether the
backward pass is deterministic on CUDA:

| Case | Implementation | Deterministic on CUDA |
| --- | --- | --- |
| `H_in % H_out == 0` and `W_in % W_out == 0` | reshape to `[B, C, H_out, H_in//H_out, W_out, W_in//W_out]`, then `mean` over the two window axes | yes |
| ragged extents, `H_out * W_out <= 64` | the windows written out with slicing and `stack` | yes |
| ragged extents, `H_out * W_out > 64` | `F.adaptive_avg_pool2d` | **no** |

The first two paths are built from `reshape`, `mean`, slicing and `stack`,
none of which accumulate with atomics, so they do not raise under
`torch.use_deterministic_algorithms(True)`, they repeat bit-identical
gradients run to run, and they differentiate to arbitrary order. That
makes the common critic pooling — a power-of-two map pooled to 4x4 —
usable with a gradient penalty, which takes a second derivative through
the pool.

The third path falls back to torch's own kernel, whose CUDA backward
accumulates with atomic adds: it raises ``adaptive_avg_pool2d_backward_cuda
does not have a deterministic implementation`` under
`torch.use_deterministic_algorithms(True)`, and its gradients are only
reproducible run to run on the CPU. It is reached only by a ragged pool to
more than 64 windows; pool to a divisor of the input extents, or to a
smaller grid, to stay on a deterministic path.

Shape inference runs forward only for the spatial axes: ``H_out`` and
``W_out`` come from ``output_size``, but ``H_in`` and ``W_in`` are *not*
inferable backward, because every input extent maps to the requested
output. Give the input extents from the network input or the preceding
operation. The channel count ``C`` is preserved and flows both ways, and
``output_size`` itself can be inferred backward from a known output shape.

The average is accumulated in the input dtype; in ``float16`` a very large
window loses precision, so pool in two stages if that matters.
        """
        ...
    def adaptive_norm(self, x: Symbol, params: Symbol, *, eps: float = 1e-05, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Instance-normalize features, then apply a per-example learned scale and bias.

        Population instance normalization followed by a learned affine that the
``params`` tensor supplies per example: ``params = [delta_gamma, beta]``
with one value of each per channel.

```text
normalized = (x - mean(x, HW)) / sqrt(var(x, HW) + eps)      # rank 4
normalized = (x - mean(x, C)) / sqrt(var(x, C) + eps)        # rank 3
out = (1 + delta_gamma) * normalized + beta
```

A zero ``params`` vector yields the normalized features. There are no
running statistics and no parameters; train and eval behave identically.
        """
        ...
    def add(self, a: Symbol, b: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Elementwise sum of two tensors with identical shapes.

        ``out = a + b`` with no broadcasting; shapes, dtype, and batch must
match exactly. Both tensor inputs must be supplied explicitly.
        """
        ...
    @overload
    def ark_attention(self, x: Symbol, heads: int, *, kv_heads: int = 0, head_dim: int = 0, v_head_dim: int = 0, lora_rank: int = 32, feature_map: str = "elu", qk_norm: bool = True, use_decay: bool = True, threshold: float = 0.5, target_kv_ratio: float = 0.1, chunk_size: int = 64, bias: bool = False, router_bias: bool = False, eps: float = 1e-06, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Attention Routing Kernel (Ark) hybrid softmax-and-linear attention with learned per-KV-head token routing.

        Attention Routing Kernel (Ark; arXiv:2612.06276) causal hybrid attention.

Routes each token independently per KV head ``g in {0, ..., kv_heads - 1}``
between an exact exponential (softmax / KV-cache) branch and a compressed
log-space linear (recurrent-state) branch sharing a single causal
denominator:

```text
r_tilde[t, g] = sigmoid(router_proj(stop_grad(x[t]))[g])
r[t, g]       = 1 if r_tilde[t, g] > threshold else 0

s_exp[t, j]   = (q_exp[t] . k_exp[j]) / sqrt(head_dim) + L_g(t) - L_g(j)
s_lin[t, j]   = logsumexp_d(log_phi(q_lin[t])_d + log_phi(k_lin[j])_d)
                + L_g(t) - L_g(j) - 0.5 * log(head_dim)
s[t, j]       = s_exp[t, j] if r[j, g] == 1 else s_lin[t, j]   (j <= t)
o[t]          = sum_{j <= t} softmax_{j <= t}(s[t, j]) * v[j]
out[t]        = o_proj(o_norm(o[t]) * silu(g_proj(x[t])))
```

**Axes and grouping.** Input and output tensors have shape ``[B, T, D]``.
``heads`` query heads are partitioned evenly into ``kv_heads`` groups
(``kv_heads=0`` defaults to ``heads``). Each KV group shares its keys,
values, router decision, and decay trajectory across ``heads // kv_heads``
query heads. ``head_dim=0`` defaults to ``D // heads`` and ``v_head_dim=0``
defaults to ``head_dim``.

**Routing and gradient isolation.** ``router_proj`` operates on
``x.detach()`` so language-modeling loss never pushes gradients into the
router and router supervision never perturbs the backbone. Hard routing
assigns exact threshold equality (``r_tilde == threshold``) to the linear
branch (``r = 0``). Use ``configure_routing(mode, ratio=..., period=...)``
for runtime interventions (``"learned"``, ``"all_kv"``,
``"all_recurrent"``, ``"periodic"``, ``"random"``), and
``hndl.ark.ark_router_supervision`` with ``ArkBudgetController`` to train
``router_proj``.

**Decay and feature maps.** When ``use_decay=True`` (disabled by
``policy="nope"``), ``f_proj`` produces per-KV-head log-decay steps
``log_f = logsigmoid(f_proj(x))`` accumulated on the full unmasked timeline
``L_g(t) = cumsum(log_f)``. Linear-branch queries and keys optionally add a
zero-initialized low-rank residual (``lora_rank > 0``), undergo independent
per-head RMSNorm when ``qk_norm=True``, and map to log-space via ``"elu"``
(exact ``log(1 + ELU(u))``), ``"relu"`` (``log(relu(u) + eps)``), or
``"exp"`` (``u``).

**Chunkwise evaluation and incremental cache.** In ``forward()``, retained
keys are packed per ``(b, g)`` in eager mode (or evaluated with static
shapes under ``torch.compile`` / CUDA graph capture), compressed keys are
evaluated with a log-space chunkwise recurrence of length ``chunk_size``,
and both branches are combined in log-space. With an ``InferenceCache``,
only retained tokens occupy KV slots (initially sized from
``target_kv_ratio * max_seq_len`` and grown transparently up to
``max_seq_len`` when needed), while compressed tokens update the constant-
size recurrent state ``(v_mean, log_z)``.

**Parameters.** Submodules are standard ``nn.Linear`` and ``RMSNorm``
layers: ``q_proj``, ``k_proj``, ``v_proj``, optional ``lin_q_down``,
``lin_q_up``, ``lin_k_down``, ``lin_k_up``, optional ``exp_q_norm``,
``exp_k_norm``, ``lin_q_norm``, ``lin_k_norm``, ``router_proj``, optional
``f_proj`` (bias initialized to ``+2.0``), ``o_norm``, ``g_proj``, and
``o_proj``.
        """
        ...
    @overload
    def ark_attention(self, heads: int, *, kv_heads: int = 0, head_dim: int = 0, v_head_dim: int = 0, lora_rank: int = 32, feature_map: str = "elu", qk_norm: bool = True, use_decay: bool = True, threshold: float = 0.5, target_kv_ratio: float = 0.1, chunk_size: int = 64, bias: bool = False, router_bias: bool = False, eps: float = 1e-06, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Attention Routing Kernel (Ark) hybrid softmax-and-linear attention with learned per-KV-head token routing.

        Attention Routing Kernel (Ark; arXiv:2612.06276) causal hybrid attention.

Routes each token independently per KV head ``g in {0, ..., kv_heads - 1}``
between an exact exponential (softmax / KV-cache) branch and a compressed
log-space linear (recurrent-state) branch sharing a single causal
denominator:

```text
r_tilde[t, g] = sigmoid(router_proj(stop_grad(x[t]))[g])
r[t, g]       = 1 if r_tilde[t, g] > threshold else 0

s_exp[t, j]   = (q_exp[t] . k_exp[j]) / sqrt(head_dim) + L_g(t) - L_g(j)
s_lin[t, j]   = logsumexp_d(log_phi(q_lin[t])_d + log_phi(k_lin[j])_d)
                + L_g(t) - L_g(j) - 0.5 * log(head_dim)
s[t, j]       = s_exp[t, j] if r[j, g] == 1 else s_lin[t, j]   (j <= t)
o[t]          = sum_{j <= t} softmax_{j <= t}(s[t, j]) * v[j]
out[t]        = o_proj(o_norm(o[t]) * silu(g_proj(x[t])))
```

**Axes and grouping.** Input and output tensors have shape ``[B, T, D]``.
``heads`` query heads are partitioned evenly into ``kv_heads`` groups
(``kv_heads=0`` defaults to ``heads``). Each KV group shares its keys,
values, router decision, and decay trajectory across ``heads // kv_heads``
query heads. ``head_dim=0`` defaults to ``D // heads`` and ``v_head_dim=0``
defaults to ``head_dim``.

**Routing and gradient isolation.** ``router_proj`` operates on
``x.detach()`` so language-modeling loss never pushes gradients into the
router and router supervision never perturbs the backbone. Hard routing
assigns exact threshold equality (``r_tilde == threshold``) to the linear
branch (``r = 0``). Use ``configure_routing(mode, ratio=..., period=...)``
for runtime interventions (``"learned"``, ``"all_kv"``,
``"all_recurrent"``, ``"periodic"``, ``"random"``), and
``hndl.ark.ark_router_supervision`` with ``ArkBudgetController`` to train
``router_proj``.

**Decay and feature maps.** When ``use_decay=True`` (disabled by
``policy="nope"``), ``f_proj`` produces per-KV-head log-decay steps
``log_f = logsigmoid(f_proj(x))`` accumulated on the full unmasked timeline
``L_g(t) = cumsum(log_f)``. Linear-branch queries and keys optionally add a
zero-initialized low-rank residual (``lora_rank > 0``), undergo independent
per-head RMSNorm when ``qk_norm=True``, and map to log-space via ``"elu"``
(exact ``log(1 + ELU(u))``), ``"relu"`` (``log(relu(u) + eps)``), or
``"exp"`` (``u``).

**Chunkwise evaluation and incremental cache.** In ``forward()``, retained
keys are packed per ``(b, g)`` in eager mode (or evaluated with static
shapes under ``torch.compile`` / CUDA graph capture), compressed keys are
evaluated with a log-space chunkwise recurrence of length ``chunk_size``,
and both branches are combined in log-space. With an ``InferenceCache``,
only retained tokens occupy KV slots (initially sized from
``target_kv_ratio * max_seq_len`` and grown transparently up to
``max_seq_len`` when needed), while compressed tokens update the constant-
size recurrent state ``(v_mean, log_z)``.

**Parameters.** Submodules are standard ``nn.Linear`` and ``RMSNorm``
layers: ``q_proj``, ``k_proj``, ``v_proj``, optional ``lin_q_down``,
``lin_q_up``, ``lin_k_down``, ``lin_k_up``, optional ``exp_q_norm``,
``exp_k_norm``, ``lin_q_norm``, ``lin_k_norm``, ``router_proj``, optional
``f_proj`` (bias initialized to ``+2.0``), ``o_norm``, ``g_proj``, and
``o_proj``.
        """
        ...
    @overload
    def attention(self, x: Symbol, heads: int, *, causal: bool = False, dropout: float = 0.0, bias: bool = True, equalized: bool = False, qkv_bias: bool = True, out_bias: bool = True, rope: bool = False, relative_position_bias: bool = False, spatial_shape: int | tuple[int, int] = (0, 0), kv_heads: int = 0, head_dim: int = 0, qk_norm: str = "none", rope_theta: float = 10000.0, rope_scaling: str = "none", rope_scale: float = 1.0, window_size: int = 0, window_mode: str = "1d", logit_softcap: float = 0.0, eps: float = 1e-06, output_gate: str = "none", attention_sinks: bool = False, chunk_size: int = 0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Multi-head self-attention over a [B, T, D] sequence.

        Multi-head self-attention on a ``[B, T, D]`` sequence: ``B`` examples of
``T`` positions with ``D`` features each. Queries, keys and values all come
from the same tensor.

```text
Q, K, V = x @ Wq.T + bq, x @ Wk.T + bk, x @ Wv.T + bv    # each [B, T, D]
Q, K, V -> [B, heads, T, head_dim]                       # head_dim = D / heads
A       = softmax(Q @ K.T / sqrt(head_dim) + bias + mask) # [B, heads, T, T]
out     = (A @ V) -> [B, T, D] -> out @ Wo.T + bo
```

``heads`` must divide ``D``; the resolver reports ``E_CONSTRAINT`` when it
does not. Submodules are ``q_proj``, ``k_proj``, ``v_proj`` and ``o_proj``,
each an ``nn.Linear(D, D)``, so their parameters are ``q_proj.weight``,
``q_proj.bias`` and so on. The attention itself is computed by
``torch.nn.functional.scaled_dot_product_attention``, which picks a fused
kernel when one is available.

With ``equalized=True`` all four projections initialize raw weights N(0,1)
and any biases at zero, applying ``weight / sqrt(D)`` at every forward.
Gain and learning-rate multiplier are one. Relative-position tables and
the attention-logit head scaling are unchanged. ``init=`` and checkpoints
target raw projection weights, not their runtime-scaled values.

**Biases.** ``bias`` is the one flag for all four projections. ``qkv_bias``
and ``out_bias`` narrow it per projection: ``q_proj``, ``k_proj`` and
``v_proj`` carry a bias when ``bias and qkv_bias``, and ``o_proj`` when
``bias and out_bias``. Both narrow flags default to ``True``, so ``bias=``
on its own behaves exactly as it always has, and
``attention(4, qkv_bias=False, out_bias=True)`` gives the unbiased
projections with a biased output that ViT-style blocks use. A projection
built without a bias has no ``bias`` parameter at all.

**Masking.** With ``causal=True`` position ``t`` attends only to positions
``<= t``: the strictly upper triangle of the score matrix is set to
``-inf`` before the softmax. With ``causal=False`` every position attends
to every other; there is no padding mask, so pad positions are attended to
like any other position.

**Sliding windows.** With ``window_size > 0`` attention is restricted to a
local neighborhood around each query. Under the default ``window_mode="1d"``
each token ``i`` attends to tokens ``j`` with ``|i - j| < window_size`` (or
``0 <= i - j < window_size`` when ``causal=True``). Under
``window_mode="2d"`` (requires ``window_size > 0``, positive
``spatial_shape=(H, W)`` with ``H * W == T``, and ``causal=False``), tokens
are indexed on the row-major ``H x W`` grid at ``(r, c) = (t // W, t % W)``
and each token attends to its symmetric ``(2*w - 1) x (2*w - 1)`` Chebyshev
neighborhood ``max(|r_i - r_j|, |c_i - c_j|) < window_size``, clipped at
grid borders without horizontal scanline wraparound.

**Dropout.** ``dropout`` is applied to the attention weights and only in
training mode (``module.train()``); in eval mode the layer is
deterministic. At ``dropout=0`` the forward pass draws no random numbers in
either mode.

**Relative position bias.** With ``relative_position_bias=True`` the
sequence is read as a row-major ``H x W`` grid given by
``spatial_shape=(H, W)``, so token ``t`` sits at ``row = t // W``,
``col = t % W`` and ``H*W`` must equal ``T`` — the resolver reports
``E_CONSTRAINT`` when it does not, and infers ``T`` from the grid when the
sequence length is still open. Each head then learns one bias per possible
query-minus-key offset:

```text
dy = row(q) - row(k) + (H - 1)            # 0 .. 2H-2
dx = col(q) - col(k) + (W - 1)            # 0 .. 2W-2
row_of_table = dy * (2W - 1) + dx         # 0 .. (2H-1)*(2W-1) - 1
bias[head, q, k] = table[row_of_table, head]
```

``relative_position_bias_table`` is the learned parameter, of shape
``[(2H-1)*(2W-1), heads]``, and ``relative_position_index`` is the
precomputed ``[T, T]`` gather, a non-persistent int64 buffer rebuilt from
``spatial_shape`` on every construction rather than stored in a checkpoint.
The table is constructed at ``0.0``, so the layer starts as ordinary
attention and learns the bias from there; construction overrides target it
by name, as ``attention(4, spatial_shape=(8, 8), relative_position_bias=True,
init={"relative_position_bias_table": 0.02})`` or
``trainable={"relative_position_bias_table": False}``.

The resulting ``[heads, T, T]`` bias is added to the scaled logits before
the softmax, as an additive ``attn_mask`` so the fused kernels still apply.
With ``causal=True`` as well, the causal ``-inf`` mask and the bias are
summed into one additive mask rather than handed to the kernel separately.
The operator carries no windowing or shifting of its own: partition a
feature map into windows with `chunk` and reassemble it with `concat`, and
give this node the ``(H, W)`` of one window.

**Rotary embeddings.** With ``rope=True`` each query and key head is
rotated by its absolute position before the scores are formed, which makes
the scores depend on relative distance. The rotate-half convention over the
full head dimension is used, with base 10000:

```text
theta_i   = 10000 ** (-2i / head_dim)     # i = 0 .. head_dim/2 - 1
angle     = t * theta_i                   # at position t
rotate_half([a, b]) = [-b, a]             # a, b the two halves of the head
q_rotated = q * cos(angle) + rotate_half(q) * sin(angle)
```

The tables are recomputed from ``T`` on every forward pass, so there are no
position buffers and no maximum sequence length. The angles are built in
float32 and cast to the compute dtype, because ``10000 ** (-2i/head_dim)``
underflows in float16. ``rope`` therefore needs an even ``head_dim``. At
``T == 1`` the only angle is zero, so the layer matches ``rope=False``.
``rope`` and ``relative_position_bias`` are independent and compose.

**Output gating.** With ``output_gate="head"`` or ``"elementwise"``
(Qwen Gated Attention, arXiv:2505.06708 G1), a learned linear projection
``gate_proj`` maps the pre-attention input ``x`` through ``sigmoid`` and
gates the SDPA output before ``o_proj``: ``o_proj(sdpa_out * sigmoid(gate_proj(x)))``.
``gate_proj`` has width ``heads`` (broadcast across ``head_dim``) under
``"head"`` and ``heads * head_dim`` under ``"elementwise"``, and follows the
same ``equalized`` and ``bias and qkv_bias`` settings as the Q/K/V
projections.

**Attention sinks & chunked local attention.** Setting
``attention_sinks=True`` (OpenAI ``gpt-oss``, arXiv:2508.10925) adds a
learnable per-head sink logit parameter ``sinks[heads]`` (parameter role
``operator_state``) to the softmax denominator with a zero value term.
Setting ``chunk_size > 0`` (Llama 4 iRoPE, mutually exclusive with
``window_size > 0``) restricts attention to non-overlapping blocks of length
``chunk_size`` (causal within each chunk when ``causal=True``) and uses an
``O(chunk_size)`` chunk-reset ``InferenceCache``.

Everything else stays in the plan compute dtype.
        """
        ...
    @overload
    def attention(self, heads: int, *, causal: bool = False, dropout: float = 0.0, bias: bool = True, equalized: bool = False, qkv_bias: bool = True, out_bias: bool = True, rope: bool = False, relative_position_bias: bool = False, spatial_shape: int | tuple[int, int] = (0, 0), kv_heads: int = 0, head_dim: int = 0, qk_norm: str = "none", rope_theta: float = 10000.0, rope_scaling: str = "none", rope_scale: float = 1.0, window_size: int = 0, window_mode: str = "1d", logit_softcap: float = 0.0, eps: float = 1e-06, output_gate: str = "none", attention_sinks: bool = False, chunk_size: int = 0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Multi-head self-attention over a [B, T, D] sequence.

        Multi-head self-attention on a ``[B, T, D]`` sequence: ``B`` examples of
``T`` positions with ``D`` features each. Queries, keys and values all come
from the same tensor.

```text
Q, K, V = x @ Wq.T + bq, x @ Wk.T + bk, x @ Wv.T + bv    # each [B, T, D]
Q, K, V -> [B, heads, T, head_dim]                       # head_dim = D / heads
A       = softmax(Q @ K.T / sqrt(head_dim) + bias + mask) # [B, heads, T, T]
out     = (A @ V) -> [B, T, D] -> out @ Wo.T + bo
```

``heads`` must divide ``D``; the resolver reports ``E_CONSTRAINT`` when it
does not. Submodules are ``q_proj``, ``k_proj``, ``v_proj`` and ``o_proj``,
each an ``nn.Linear(D, D)``, so their parameters are ``q_proj.weight``,
``q_proj.bias`` and so on. The attention itself is computed by
``torch.nn.functional.scaled_dot_product_attention``, which picks a fused
kernel when one is available.

With ``equalized=True`` all four projections initialize raw weights N(0,1)
and any biases at zero, applying ``weight / sqrt(D)`` at every forward.
Gain and learning-rate multiplier are one. Relative-position tables and
the attention-logit head scaling are unchanged. ``init=`` and checkpoints
target raw projection weights, not their runtime-scaled values.

**Biases.** ``bias`` is the one flag for all four projections. ``qkv_bias``
and ``out_bias`` narrow it per projection: ``q_proj``, ``k_proj`` and
``v_proj`` carry a bias when ``bias and qkv_bias``, and ``o_proj`` when
``bias and out_bias``. Both narrow flags default to ``True``, so ``bias=``
on its own behaves exactly as it always has, and
``attention(4, qkv_bias=False, out_bias=True)`` gives the unbiased
projections with a biased output that ViT-style blocks use. A projection
built without a bias has no ``bias`` parameter at all.

**Masking.** With ``causal=True`` position ``t`` attends only to positions
``<= t``: the strictly upper triangle of the score matrix is set to
``-inf`` before the softmax. With ``causal=False`` every position attends
to every other; there is no padding mask, so pad positions are attended to
like any other position.

**Sliding windows.** With ``window_size > 0`` attention is restricted to a
local neighborhood around each query. Under the default ``window_mode="1d"``
each token ``i`` attends to tokens ``j`` with ``|i - j| < window_size`` (or
``0 <= i - j < window_size`` when ``causal=True``). Under
``window_mode="2d"`` (requires ``window_size > 0``, positive
``spatial_shape=(H, W)`` with ``H * W == T``, and ``causal=False``), tokens
are indexed on the row-major ``H x W`` grid at ``(r, c) = (t // W, t % W)``
and each token attends to its symmetric ``(2*w - 1) x (2*w - 1)`` Chebyshev
neighborhood ``max(|r_i - r_j|, |c_i - c_j|) < window_size``, clipped at
grid borders without horizontal scanline wraparound.

**Dropout.** ``dropout`` is applied to the attention weights and only in
training mode (``module.train()``); in eval mode the layer is
deterministic. At ``dropout=0`` the forward pass draws no random numbers in
either mode.

**Relative position bias.** With ``relative_position_bias=True`` the
sequence is read as a row-major ``H x W`` grid given by
``spatial_shape=(H, W)``, so token ``t`` sits at ``row = t // W``,
``col = t % W`` and ``H*W`` must equal ``T`` — the resolver reports
``E_CONSTRAINT`` when it does not, and infers ``T`` from the grid when the
sequence length is still open. Each head then learns one bias per possible
query-minus-key offset:

```text
dy = row(q) - row(k) + (H - 1)            # 0 .. 2H-2
dx = col(q) - col(k) + (W - 1)            # 0 .. 2W-2
row_of_table = dy * (2W - 1) + dx         # 0 .. (2H-1)*(2W-1) - 1
bias[head, q, k] = table[row_of_table, head]
```

``relative_position_bias_table`` is the learned parameter, of shape
``[(2H-1)*(2W-1), heads]``, and ``relative_position_index`` is the
precomputed ``[T, T]`` gather, a non-persistent int64 buffer rebuilt from
``spatial_shape`` on every construction rather than stored in a checkpoint.
The table is constructed at ``0.0``, so the layer starts as ordinary
attention and learns the bias from there; construction overrides target it
by name, as ``attention(4, spatial_shape=(8, 8), relative_position_bias=True,
init={"relative_position_bias_table": 0.02})`` or
``trainable={"relative_position_bias_table": False}``.

The resulting ``[heads, T, T]`` bias is added to the scaled logits before
the softmax, as an additive ``attn_mask`` so the fused kernels still apply.
With ``causal=True`` as well, the causal ``-inf`` mask and the bias are
summed into one additive mask rather than handed to the kernel separately.
The operator carries no windowing or shifting of its own: partition a
feature map into windows with `chunk` and reassemble it with `concat`, and
give this node the ``(H, W)`` of one window.

**Rotary embeddings.** With ``rope=True`` each query and key head is
rotated by its absolute position before the scores are formed, which makes
the scores depend on relative distance. The rotate-half convention over the
full head dimension is used, with base 10000:

```text
theta_i   = 10000 ** (-2i / head_dim)     # i = 0 .. head_dim/2 - 1
angle     = t * theta_i                   # at position t
rotate_half([a, b]) = [-b, a]             # a, b the two halves of the head
q_rotated = q * cos(angle) + rotate_half(q) * sin(angle)
```

The tables are recomputed from ``T`` on every forward pass, so there are no
position buffers and no maximum sequence length. The angles are built in
float32 and cast to the compute dtype, because ``10000 ** (-2i/head_dim)``
underflows in float16. ``rope`` therefore needs an even ``head_dim``. At
``T == 1`` the only angle is zero, so the layer matches ``rope=False``.
``rope`` and ``relative_position_bias`` are independent and compose.

**Output gating.** With ``output_gate="head"`` or ``"elementwise"``
(Qwen Gated Attention, arXiv:2505.06708 G1), a learned linear projection
``gate_proj`` maps the pre-attention input ``x`` through ``sigmoid`` and
gates the SDPA output before ``o_proj``: ``o_proj(sdpa_out * sigmoid(gate_proj(x)))``.
``gate_proj`` has width ``heads`` (broadcast across ``head_dim``) under
``"head"`` and ``heads * head_dim`` under ``"elementwise"``, and follows the
same ``equalized`` and ``bias and qkv_bias`` settings as the Q/K/V
projections.

**Attention sinks & chunked local attention.** Setting
``attention_sinks=True`` (OpenAI ``gpt-oss``, arXiv:2508.10925) adds a
learnable per-head sink logit parameter ``sinks[heads]`` (parameter role
``operator_state``) to the softmax denominator with a zero value term.
Setting ``chunk_size > 0`` (Llama 4 iRoPE, mutually exclusive with
``window_size > 0``) restricts attention to non-overlapping blocks of length
``chunk_size`` (causal within each chunk when ``causal=True``) and uses an
``O(chunk_size)`` chunk-reset ``InferenceCache``.

Everything else stays in the plan compute dtype.
        """
        ...
    @overload
    def avg_pool(self, x: Symbol, kernel_size: int | tuple[int, int], *, stride: int | tuple[int, int] = (0, 0), padding: int | tuple[int, int] = (0, 0), count_include_pad: bool = True, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Two-dimensional average pooling over [B, C, H, W] images.

        Averages each ``kernel_size`` window of the spatial axes of a
``[B, C, H, W]`` image, stepping by ``stride``. Batch and channels pass
through unchanged and

``H_out = floor((H_in + 2*padding - kernel_size) / stride) + 1``

with the same rule on width; ``ceil_mode`` is false, so a trailing
partial window is dropped. ``stride=0`` is the default and means "the
same as ``kernel_size``", which is PyTorch's own default of
non-overlapping windows; any other value is used as written. ``padding``
adds zeros and may not exceed ``kernel_size//2`` on an axis: with
``count_include_pad`` true, the default, those zeros count in the
denominator, and with it false each window divides by the number of real
input elements it covers. There are no parameters and no train/eval
difference; the gradient is spread equally over every counted position.
The sum accumulates in the input dtype, so a large window in float16
loses precision.
        """
        ...
    @overload
    def avg_pool(self, kernel_size: int | tuple[int, int], *, stride: int | tuple[int, int] = (0, 0), padding: int | tuple[int, int] = (0, 0), count_include_pad: bool = True, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Two-dimensional average pooling over [B, C, H, W] images.

        Averages each ``kernel_size`` window of the spatial axes of a
``[B, C, H, W]`` image, stepping by ``stride``. Batch and channels pass
through unchanged and

``H_out = floor((H_in + 2*padding - kernel_size) / stride) + 1``

with the same rule on width; ``ceil_mode`` is false, so a trailing
partial window is dropped. ``stride=0`` is the default and means "the
same as ``kernel_size``", which is PyTorch's own default of
non-overlapping windows; any other value is used as written. ``padding``
adds zeros and may not exceed ``kernel_size//2`` on an axis: with
``count_include_pad`` true, the default, those zeros count in the
denominator, and with it false each window divides by the number of real
input elements it covers. There are no parameters and no train/eval
difference; the gradient is spread equally over every counted position.
The sum accumulates in the input dtype, so a large window in float16
loses precision.
        """
        ...
    @overload
    def batch_norm(self, x: Symbol, *, eps: float = 1e-05, momentum: float = 0.1, affine: bool = True, track_running_stats: bool = True, num_features: int | None = None, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Normalize each channel over the batch and spatial axes, tracking running statistics.

        Normalizes each channel of axis 1 across the batch and every remaining
axis:

```text
out = weight * (x - mean) / sqrt(var + eps) + bias
```

The resolved rank selects the PyTorch equivalent and its state layout.
Ranks 2 and 3 use `nn.BatchNorm1d`, rank 4 uses `nn.BatchNorm2d` and
rank 5 `[B, C, D, H, W]` uses `nn.BatchNorm3d`. Channels are on axis 1.

In train mode the statistics come from the current batch, and the
`running_mean` / `running_var` buffers are updated once per forward as
`running = (1 - momentum) * running + momentum * batch` (the variance uses
the unbiased batch estimate, the normalization the biased one);
`num_batches_tracked` counts the updates. In eval mode the buffers are
used instead, so the layer becomes a fixed affine map. With
`track_running_stats=False` there are no buffers and batch statistics are
used in both modes.

Parameters are `weight` and `bias` when `affine` is true, one value per
channel. Statistics are accumulated in the plan's compute dtype.
        """
        ...
    @overload
    def batch_norm(self, *, eps: float = 1e-05, momentum: float = 0.1, affine: bool = True, track_running_stats: bool = True, num_features: int | None = None, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Normalize each channel over the batch and spatial axes, tracking running statistics.

        Normalizes each channel of axis 1 across the batch and every remaining
axis:

```text
out = weight * (x - mean) / sqrt(var + eps) + bias
```

The resolved rank selects the PyTorch equivalent and its state layout.
Ranks 2 and 3 use `nn.BatchNorm1d`, rank 4 uses `nn.BatchNorm2d` and
rank 5 `[B, C, D, H, W]` uses `nn.BatchNorm3d`. Channels are on axis 1.

In train mode the statistics come from the current batch, and the
`running_mean` / `running_var` buffers are updated once per forward as
`running = (1 - momentum) * running + momentum * batch` (the variance uses
the unbiased batch estimate, the normalization the biased one);
`num_batches_tracked` counts the updates. In eval mode the buffers are
used instead, so the layer becomes a fixed affine map. With
`track_running_stats=False` there are no buffers and batch statistics are
used in both modes.

Parameters are `weight` and `bias` when `affine` is true, one value per
channel. Statistics are accumulated in the plan's compute dtype.
        """
        ...
    @overload
    def birkhoff_mix(self, x: Symbol, n: int = 4, *, temperature: float = 1.0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Map permutation logits to an exact doubly-stochastic matrix via Birkhoff-von Neumann mixing.

        Exact Birkhoff-von Neumann parameterization of the Birkhoff polytope
(as used in mHC-lite, Yang & Gao 2026).

By the Birkhoff-von Neumann theorem, every ``n x n`` doubly-stochastic
matrix is a convex combination of the ``n!`` permutation matrices
``{P_0, ..., P_{n!-1}}``. Given mixing logits ``x`` of shape
``[B, ..., n!]`` (rank 2, 3, or 4) for ``n in {2, 3, 4}`` (``n!`` in
``{2, 6, 24}``), computes:

```text
w   = softmax(x / temperature, dim=-1)
out = sum_k w[..., k] * P_k              # shape [B, ..., n, n]
```

Permutations follow lexicographic order (``itertools.permutations(range(n))``),
so index ``0`` is always the identity matrix ``I_n``. The permutation basis
is stored as a deterministic non-persistent buffer ``perm_basis`` of shape
``[n!, n * n]`` so the layer remains stateless in ``state_dict()`` while
following device moves automatically. Softmax and contraction accumulate in
``float32`` (or ``float64`` for ``float64`` inputs) before casting back to
the input dtype, yielding exact row and column sums of 1 with zero iterative
approximation error.

The operator has no learned parameters, behaves identically in train and
eval mode, supports ``torch.autograd.forward_ad`` and
``torch.compile(fullgraph=True)``, and acts independently per leading index
so rank-3/4 sequence inputs ``[B, T, ..., n!]`` are tokenwise streaming-safe.
        """
        ...
    @overload
    def birkhoff_mix(self, n: int = 4, *, temperature: float = 1.0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Map permutation logits to an exact doubly-stochastic matrix via Birkhoff-von Neumann mixing.

        Exact Birkhoff-von Neumann parameterization of the Birkhoff polytope
(as used in mHC-lite, Yang & Gao 2026).

By the Birkhoff-von Neumann theorem, every ``n x n`` doubly-stochastic
matrix is a convex combination of the ``n!`` permutation matrices
``{P_0, ..., P_{n!-1}}``. Given mixing logits ``x`` of shape
``[B, ..., n!]`` (rank 2, 3, or 4) for ``n in {2, 3, 4}`` (``n!`` in
``{2, 6, 24}``), computes:

```text
w   = softmax(x / temperature, dim=-1)
out = sum_k w[..., k] * P_k              # shape [B, ..., n, n]
```

Permutations follow lexicographic order (``itertools.permutations(range(n))``),
so index ``0`` is always the identity matrix ``I_n``. The permutation basis
is stored as a deterministic non-persistent buffer ``perm_basis`` of shape
``[n!, n * n]`` so the layer remains stateless in ``state_dict()`` while
following device moves automatically. Softmax and contraction accumulate in
``float32`` (or ``float64`` for ``float64`` inputs) before casting back to
the input dtype, yielding exact row and column sums of 1 with zero iterative
approximation error.

The operator has no learned parameters, behaves identically in train and
eval mode, supports ``torch.autograd.forward_ad`` and
``torch.compile(fullgraph=True)``, and acts independently per leading index
so rank-3/4 sequence inputs ``[B, T, ..., n!]`` are tokenwise streaming-safe.
        """
        ...
    def block_sparse_attention(self, q: Symbol, k: Symbol, v: Symbol, heads: int, *, block_scores: Symbol | None = None, kv_heads: int = 0, head_dim: int = 0, pattern: str = "topk", block_size: int = 16, top_k: int = 2, block_sizes: int | Sequence[int] = (), grid_shape: int | Sequence[int] = (), sink_frames: int = 1, causal: bool = True, qk_scale: float = 0.0, logit_softcap: float = 0.0, dropout: float = 0.0, window_size: int | Sequence[int] = (), stride: int | Sequence[int] = (), dilation: int | Sequence[int] = (), v_head_dim: int = 0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Unified composable block-sparse attention on pre-projected Q, K, V supporting MoBA/NSA/DSA top-k, VAR/Infinity block-causal, MIT Radial 3D, BD3-LM staircase, and GNA/NATTEN neighborhood patterns.

        Unified composable block-sparse attention on pre-projected sequences
``q[B, T, heads*head_dim]``, ``k[B, T, kv_heads*head_dim]``, and
``v[B, T, kv_heads*v_head_dim]`` (returning ``[B, T, heads*v_head_dim]``;
``v_head_dim`` may differ from ``head_dim`` for decoupled MLA projections).

Supports five general block-sparsity patterns covering SOTA sparse
attention families:

- **``pattern="topk"`` (Moonshot MoBA arXiv:2502.13189, DeepSeek NSA arXiv:2502.11089,
  & DeepSeek-V3.2 DSA arXiv:2512.02556)**:
  partitions ``K, V`` into ``N_blk = ceil(T / block_size)`` blocks. When
  ``block_scores`` is omitted, computes mean-pooled block key centroids
  ``mean(K_b)`` (normalized by valid token count on non-divisible trailing
  blocks) and GQA-group-averaged query-centroid scores. When ``block_scores``
  is supplied (``[B, 1, T, N_blk]``, ``[B, kv_heads, T, N_blk]``, or
  ``[B, heads, T, N_blk]``), broadcasts shared single-head indexer scores or
  groups per-head scores across GQA head groups. With ``causal=True``, each
  query token ``t`` in block ``b_t = t // block_size`` masks future blocks
  ``b > b_t``, selects top-``min(top_k, b_t)`` completed past blocks
  ``b < b_t``, always includes its current block ``b_t`` with intra-block
  causal masking ``j <= t``, and executes true block-gathered sparse GQA
  attention without materializing a dense ``[T, T]`` matrix. With
  ``causal=False``, selects top-``min(top_k, N_blk)`` global blocks.
- **``pattern="block_causal"`` (VAR arXiv:2404.02905 & Infinity arXiv:2412.04431)**:
  requires ``sum(block_sizes) == T`` and ``causal=True``. Applies the exact
  block-lower-triangular mask ``block(j) <= block(i)`` (bidirectional within
  each block/scale, causal across earlier blocks).
- **``pattern="radial"`` (MIT Radial Attention arXiv:2506.19852)**:
  requires 3D ``grid_shape=(F, H, W)`` with ``F * H * W == T``. For frame
  pair ``(f_i, f_j)``, assigns log-distance band
  ``b = floor(log2(max(|f_i - f_j|, 1)))`` and attends whenever
  ``f_j < sink_frames`` (static attention sinks), ``f_i == f_j`` (full
  intra-frame), or ``(r_i, c_i)`` and ``(r_j, c_j)`` share the band's
  ``2^-b``-shrunk 2D spatial tile. Setting ``causal=True`` additionally
  masks future positions ``j > i``.
- **``pattern="staircase"`` (BD3-LM Block Diffusion arXiv:2503.09573)**:
  requires even sequence length ``2 * T_half`` packed as
  ``[x_noisy, x_clean]`` and ``causal=True``. Applies the exact staircase
  mask ``M_BD | M_OBC | M_BC`` over blocks of size ``block_size``: noisy
  tokens attend bidirectionally within their own noisy block and strictly
  to earlier clean blocks (``b_k < b_q``), while clean tokens attend
  block-causally to clean blocks (``b_k <= b_q``) with zero leakage from
  noisy tokens.
- **``pattern="neighborhood"`` (GNA / NATTEN arXiv:2504.16922)**:
  requires 1D/2D/3D ``grid_shape`` with ``prod(grid_shape) == T`` and
  matching ``window_size`` (plus optional ``stride <= window_size`` and
  ``dilation`` with ``window_size * dilation <= grid_shape``). Each token
  attends to its strided, dilated Cartesian neighborhood window; setting
  ``causal=True`` additionally enforces ``j <= i``.

The operator is parameter-free and does not support incremental
``InferenceCache`` streaming.
        """
        ...
    def boundary_pack(self, x: Symbol, probs: Symbol, max_chunks: int, *, threshold: float = 0.5, force_first: bool = True, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> tuple[Symbol, ...]:
        """Pack tokens selected by a boolean boundary threshold into static capacity K with causal segment IDs and validity mask.

        Dynamic boolean boundary compression under HNDL's static shape contract,
generalizing ``token_select`` for hierarchical sequence architectures such
as H-Net (arXiv:2507.07955) and Byte Latent Transformer (arXiv:2412.09871).

Given a sequence ``x[B, T, D]`` and boundary probabilities ``probs[B, T, 1]``
(or ``[B, T]``), marks boundary positions ``b_t = (probs_t >= threshold)``
(forcing ``b_0 = True`` when ``force_first=True``) and returns four tensors:

```text
packed       [B, K, D]      causal-ordered boundary tokens (zero-padded)
packed_probs [B, K, 1]      boundary probabilities of packed tokens (zero-padded)
seg_ids      [B, T]:int64   clamp(cumsum(b)[t] - 1, 0, K - 1)
valid_mask   [B, K]:bool    True for real chunks, False for padding slots
```

Selected boundary tokens are gathered in strictly ascending temporal order
via a deterministic composite-key ``topk`` so downstream causal models
(e.g. ``masked_attention`` using ``valid_mask`` and ``ema_scan`` using
``packed_probs``) never leak future tokens. Padded slots beyond the number
of boundaries are explicitly zeroed so unused slots never leak values or
spurious gradients into non-boundary positions.

Gradients flow cleanly through ``packed`` into selected positions of ``x``
and through ``packed_probs`` into selected positions of ``probs``. Pair
with ``gather_axis(z_smooth, seg_ids, dim=1)`` for causal dechunking.
        """
        ...
    def broadcast_add(self, a: Symbol, b: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Elementwise sum of two tensors of equal rank, broadcasting size-1 axes.

        ``out = a + b`` with numpy-style broadcasting restricted to operands of
**equal rank**. Use this when one operand is a per-sample, per-channel
bias such as ``[B, C, H, W] + [B, C, 1, 1]``; use `add` when the shapes
match exactly, which is the stricter and cheaper contract.

Broadcasting is symmetric: for every non-batch axis the two extents must
either be equal or one of them must be 1, and the output takes the larger
extent. Either operand may hold the size-1 axis, so ``[B, 1, H, W] +
[B, C, 1, 1]`` is accepted and produces ``[B, C, H, W]``. The batch axis
is never broadcast — both operands carry the full batch — and rank is
never padded, so a ``[B, C, H, W]`` map and a ``[B, C]`` vector are a rank
mismatch (``E_CONSTRAINT``); `reshape` the vector to ``[B, C, 1, 1]``
first. Incompatible extents report ``E_CONSTRAINT`` naming the axis.

Shape inference runs in both directions wherever the answer is unique. A
known pair of inputs always fixes the output. Going backward, a known
output plus one known operand fixes the other operand on every axis where
the known operand has extent 1 (the other must supply the full extent) and
on every axis where the output extent is 1 (both operands must be 1). On
an axis where the known operand already matches a larger output extent the
other operand could be either that extent or 1, so nothing is inferred
there and the extent has to come from the operand's own producer.

### Determinism

The backward pass reduces each broadcast axis with a plain ``sum``
(torch's ``sum_to_size``), which is a deterministic tree reduction with no
atomic accumulation — unlike ``index_add``/``scatter_add``, which are the
usual source of run-to-run drift on CUDA. Both the forward and the
backward run cleanly under
``torch.use_deterministic_algorithms(True)``, and repeated backward passes
over identical inputs on CUDA give bit-identical gradients. The operator
has no parameters and behaves identically in train and eval mode; the sum
is computed in the plan compute dtype.
        """
        ...
    def broadcast_div(self, a: Symbol, b: Symbol, *, eps: float = 0.0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Elementwise quotient of two tensors of equal rank, broadcasting size-1 axes.

        ``out = a / (b + eps)`` (or ``a / b`` when ``eps == 0.0``) with
numpy-style broadcasting restricted to operands of **equal rank**.

Designed for normalized soft pooling (e.g. Transolver physics slices or Slot
Attention), adaptive temperature scaling (``logits / tau``), and per-channel
rescaling where one operand holds size-1 broadcast axes. Both operands must
share equal rank and batch extent; incompatible axes fail with
``E_CONSTRAINT``.

Shape inference is bidirectional wherever the result is uniquely determined:
known inputs always fix the output, and a known output paired with one
known operand fixes the other operand on any axis where the output is 1 or
the known operand is 1.

The operator has no parameters or buffers, behaves identically in train and
eval mode, and executes in the plan's compute dtype. Setting a small
positive ``eps`` (such as ``1e-5``) guards against zero denominators while
remaining smooth for both reverse-mode and forward-mode differentiation.
        """
        ...
    def broadcast_mul(self, a: Symbol, b: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Elementwise product of equal-rank tensors, broadcasting size-1 axes.

        Compute ``a * b`` with equal-rank, non-batch broadcasting.

For example, ``[B,T,D] * [B,1,D]`` applies one channel gate per image.
Both operands must have the same batch and rank; reshape style vectors
explicitly. Gradients sum over broadcast axes, including for higher
derivatives. No parameters or buffers; train and eval are identical.
Use ``mul`` when broadcasting should be forbidden.
        """
        ...
    def broadcast_sub(self, a: Symbol, b: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Elementwise difference of two tensors of equal rank, broadcasting size-1 axes.

        ``out = a - b`` with numpy-style broadcasting restricted to operands of
**equal rank**. Use this for pairwise differences (such as ``[B, N, 1, 3] -
[B, 1, N, 3] -> [B, N, N, 3]`` in geometric networks) or per-sample mean
centering (``[B, T, D] - [B, 1, D]``); use `sub` when shapes must match
without broadcasting.

For every non-batch axis, the two extents must either match or one of them
must be 1, and the output takes the larger extent. The batch axis is never
broadcast and rank is never padded: operands of differing rank fail with
``E_CONSTRAINT``.

Shape inference is bidirectional wherever the answer is unique. A known pair
of inputs fixes the output; going backward, a known output plus one known
operand fixes the other operand on any axis where the output is 1 or where
the known operand is 1.

The operator is stateless with no parameters or buffers, behaves identically
in train and eval mode, and computes in the plan's compute dtype. Backward
gradients reduce over broadcast axes deterministically via ``sum_to_size``.
        """
        ...
    @overload
    def cast(self, x: Symbol, dtype: str = "compute", *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Explicit dtype conversion across graph edges.

        Cast a tensor to a target data type across graph edges.

Converts an input tensor along the edge to the specified target data type.
When ``dtype`` is set to ``"compute"``, the tensor is cast to the active
plan compute dtype (e.g. ``float32``, ``float16``, or ``bfloat16``).
        """
        ...
    @overload
    def cast(self, dtype: str = "compute", *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Explicit dtype conversion across graph edges.

        Cast a tensor to a target data type across graph edges.

Converts an input tensor along the edge to the specified target data type.
When ``dtype`` is set to ``"compute"``, the tensor is cast to the active
plan compute dtype (e.g. ``float32``, ``float16``, or ``bfloat16``).
        """
        ...
    @overload
    def chunk(self, x: Symbol, chunks: int, *, dim: int = 1, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> tuple[Symbol, ...]:
        """Cut one axis into a fixed number of equal sections.

        Returns ``chunks`` equal sections of ``dim`` as views sharing autograd
with the input, in order, from ``torch.split`` with one exact size.

``chunk`` is the equal-split counterpart of ``split``, which cuts one
tensor into a first section and the remainder. The axis must divide
exactly: an extent of 9 into 2 sections fails with ``E_CONSTRAINT`` at
resolution, not at runtime, and no section may be empty.

``dim=0`` divides the batch. Batch is symbolic, so the division is done on
batch entries: a ``2*B`` input --- what ``concat(..., axis=0)`` of two
``B`` tensors produces --- chunks into two ``B`` outputs, and ``3*B`` into
three. A plain ``B`` input cannot be chunked, because nothing says the
runtime batch is even; that fails at resolution with ``E_CONSTRAINT``. The
module still checks divisibility in ``forward`` (``E_RUNTIME``) for a
submodule called directly, outside the graph that checked its contract::

    combined = concat(candidate, context, axis=0)   # [2*B, C, H, W]
    features = pretrained(combined, ...)            # one shared pass
    a, b = chunk(features, 2, dim=0)                # [B, ...] and [B, ...]

Like every multi-output call, ``chunk`` returns a tuple and clears the
current tensor, so the next operation must name its input. ``chunks=1`` is
allowed and returns a one-tuple containing the whole tensor, which also
clears current. Both first and second derivatives flow through every
section: the sections are views, not copies.
        """
        ...
    @overload
    def chunk(self, chunks: int, *, dim: int = 1, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> tuple[Symbol, ...]:
        """Cut one axis into a fixed number of equal sections.

        Returns ``chunks`` equal sections of ``dim`` as views sharing autograd
with the input, in order, from ``torch.split`` with one exact size.

``chunk`` is the equal-split counterpart of ``split``, which cuts one
tensor into a first section and the remainder. The axis must divide
exactly: an extent of 9 into 2 sections fails with ``E_CONSTRAINT`` at
resolution, not at runtime, and no section may be empty.

``dim=0`` divides the batch. Batch is symbolic, so the division is done on
batch entries: a ``2*B`` input --- what ``concat(..., axis=0)`` of two
``B`` tensors produces --- chunks into two ``B`` outputs, and ``3*B`` into
three. A plain ``B`` input cannot be chunked, because nothing says the
runtime batch is even; that fails at resolution with ``E_CONSTRAINT``. The
module still checks divisibility in ``forward`` (``E_RUNTIME``) for a
submodule called directly, outside the graph that checked its contract::

    combined = concat(candidate, context, axis=0)   # [2*B, C, H, W]
    features = pretrained(combined, ...)            # one shared pass
    a, b = chunk(features, 2, dim=0)                # [B, ...] and [B, ...]

Like every multi-output call, ``chunk`` returns a tuple and clears the
current tensor, so the next operation must name its input. ``chunks=1`` is
allowed and returns a one-tuple containing the whole tensor, which also
clears current. Both first and second derivatives flow through every
section: the sections are views, not copies.
        """
        ...
    @overload
    def clamp(self, x: Symbol, min: float, max: float, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Saturate every element into the closed interval [min, max].

        Elementwise ``out = min(max(x, min), max)``, computed as
``torch.clamp(x, min=min, max=max)`` out of place.

The operation is shape preserving: every supported rank (``[B, F]``,
``[B, T, D]``, ``[B, C, H, W]``) passes through unchanged, and no axis has
a special meaning. Both bounds are required floats and ``min <= max`` is
checked when arguments are normalized (``E_ARGUMENT`` otherwise).

The gradient is one strictly inside the interval and zero outside it, so a
saturated element stops contributing to its input's gradient; elements
exactly on a bound keep a gradient of one, matching ``torch.clamp``.
Behavior is identical in train and eval mode and there are no parameters.
Computation stays in the input dtype, so ``float16`` and ``bfloat16``
activations are clamped without an upcast.
        """
        ...
    @overload
    def clamp(self, min: float, max: float, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Saturate every element into the closed interval [min, max].

        Elementwise ``out = min(max(x, min), max)``, computed as
``torch.clamp(x, min=min, max=max)`` out of place.

The operation is shape preserving: every supported rank (``[B, F]``,
``[B, T, D]``, ``[B, C, H, W]``) passes through unchanged, and no axis has
a special meaning. Both bounds are required floats and ``min <= max`` is
checked when arguments are normalized (``E_ARGUMENT`` otherwise).

The gradient is one strictly inside the interval and zero outside it, so a
saturated element stops contributing to its input's gradient; elements
exactly on a bound keep a gradient of one, matching ``torch.clamp``.
Behavior is identical in train and eval mode and there are no parameters.
Computation stays in the input dtype, so ``float16`` and ``bfloat16``
activations are clamped without an upcast.
        """
        ...
    @overload
    def cls_token(self, x: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Prepend one learned classification token to a sequence.

        Prepends one learned vector to the position axis of a sequence:

```text
out = cat([token.expand(B, 1, D), x], dim=1)
out[:, 0, :] = token        # the class position
out[:, 1:, :] = x           # the original sequence
```

``x`` is a ``[B, T, D]`` sequence of ``T`` positions with ``D`` features
and the result has ``T + 1`` positions, so every downstream operator that
counts positions — a position table, a pooling step, an output contract —
sees the extra slot. The relation is bidirectional: a known input length
fixes the output length and a known output length fixes the input length.

The single parameter is ``token`` of shape ``[1, 1, D]``, initialized from
a normal distribution with standard deviation 0.02 and broadcast across
the batch, so every example starts from the same learned summary vector.
It is a plain concatenation with no projection and no normalization;
train and eval behave identically.
        """
        ...
    @overload
    def cls_token(self, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Prepend one learned classification token to a sequence.

        Prepends one learned vector to the position axis of a sequence:

```text
out = cat([token.expand(B, 1, D), x], dim=1)
out[:, 0, :] = token        # the class position
out[:, 1:, :] = x           # the original sequence
```

``x`` is a ``[B, T, D]`` sequence of ``T`` positions with ``D`` features
and the result has ``T + 1`` positions, so every downstream operator that
counts positions — a position table, a pooling step, an output contract —
sees the extra slot. The relation is bidirectional: a known input length
fixes the output length and a known output length fixes the input length.

The single parameter is ``token`` of shape ``[1, 1, D]``, initialized from
a normal distribution with standard deviation 0.02 and broadcast across
the batch, so every example starts from the same learned summary vector.
It is a plain concatenation with no projection and no normalization;
train and eval behave identically.
        """
        ...
    def concat(self, *x: Symbol, input_count: int = ..., axis: int = 1, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Join two or more tensors along one axis.

        ``torch.cat(inputs, dim=axis)``. Every input is explicit; one missing
extent along ``axis`` can be inferred from the output contract.

``axis=0`` joins along batch: the inputs must agree on every other axis and
the result carries their batches added together, written ``2*B`` for two
equal batches. That is how one shared --- often frozen --- network runs over
two branches in a single forward pass; ``chunk(..., dim=0)`` takes the
result apart again.
        """
        ...
    @overload
    def constant(self, x: Symbol, shape: int | Sequence[int] = (), *, value: float = 0.0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Emit a tensor of a fixed shape filled with one constant value.

        ``out = full([B, *shape], value)``: a source of fixed values with no
parameters and no buffers.

```text
out[b, ...] = value
```

Give the non-batch dimensions positionally, ``constant(3, 8, 8)``, or as
``shape=(3, 8, 8)``; omit them entirely and the plan reads them from the
output contract, the way ``reshape()`` does. ``value`` defaults to ``0.0``,
so ``constant(16)`` is a zero vector — a null conditioning input — and
``constant(16, value=1.0)`` is a vector of ones.

The incoming tensor ``x`` supplies only the runtime batch extent and the
device; its own shape, rank, and values are ignored, so the input port
accepts any dtype including an integer graph input such as token ids. The
result always carries the plan's compute dtype and it is created fresh on
every call, detached from the autograd graph: it requires no gradient and
no gradient reaches ``x``. The operation is deterministic and identical in
train and eval mode.

Because the constant tells the solver nothing about ``x``, it does not
propagate shapes backward: the operation before it must have its shape
fixed from the input side or by its own arguments.
        """
        ...
    @overload
    def constant(self, shape: int | Sequence[int] = (), *, value: float = 0.0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Emit a tensor of a fixed shape filled with one constant value.

        ``out = full([B, *shape], value)``: a source of fixed values with no
parameters and no buffers.

```text
out[b, ...] = value
```

Give the non-batch dimensions positionally, ``constant(3, 8, 8)``, or as
``shape=(3, 8, 8)``; omit them entirely and the plan reads them from the
output contract, the way ``reshape()`` does. ``value`` defaults to ``0.0``,
so ``constant(16)`` is a zero vector — a null conditioning input — and
``constant(16, value=1.0)`` is a vector of ones.

The incoming tensor ``x`` supplies only the runtime batch extent and the
device; its own shape, rank, and values are ignored, so the input port
accepts any dtype including an integer graph input such as token ids. The
result always carries the plan's compute dtype and it is created fresh on
every call, detached from the autograd graph: it requires no gradient and
no gradient reaches ``x``. The operation is deterministic and identical in
train and eval mode.

Because the constant tells the solver nothing about ``x``, it does not
propagate shapes backward: the operation before it must have its shape
fixed from the input side or by its own arguments.
        """
        ...
    @overload
    def conv(self, x: Symbol, out_channels: int | None = None, *, in_channels: int | None = None, kernel_size: int | tuple[int, int] = ..., stride: int | tuple[int, int] = (1, 1), padding: int | tuple[int, int] = (0, 0), dilation: int | tuple[int, int] = (1, 1), groups: int = 1, bias: bool = True, spectral_norm: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Two-dimensional convolution over [B, C, H, W] images.

        Cross-correlation of the input with ``out_channels`` learned kernels of
shape ``[in_channels / groups, kH, kW]``. The input is ``[B, C_in, H_in,
W_in]`` and the output ``[B, C_out, H_out, W_out]``, with

```text
H_out = floor((H_in + 2*padding - dilation*(kernel_size - 1) - 1) / stride + 1)
```

and the same formula on the width axis. Parameters are ``weight`` with
shape ``[out_channels, in_channels / groups, kH, kW]`` and, when
``bias=True``, ``bias`` with shape ``[out_channels]``. Behavior is
identical in training and evaluation unless ``spectral_norm`` is enabled.

Inverse inference from a known output extent may leave an interval of
valid input sizes; that ambiguity is reported rather than resolved
arbitrarily. Select ``policy="down2"`` for the standard downsampling
block — kernel 4, stride 2, padding 1, dilation 1, groups 1 — which also
*asserts* exact halving: input extents must be even, ``H_out = H_in / 2``
and ``W_out = W_in / 2``. That removes the usual off-by-one interval, so a
stack of ``down2`` convolutions resolves backward from the output contract
alone. An explicit argument contradicting the policy fails with
``E_POLICY_CONFLICT``; an odd input extent under the policy fails with
``E_CONSTRAINT``.

## Spectral normalization

With ``spectral_norm=True`` the weight is reparametrized as ``weight /
sigma(weight)``, where ``sigma`` is the largest singular value of the
weight viewed as an ``[out_channels, -1]`` matrix, estimated by one power
iteration per forward pass
(``torch.nn.utils.parametrizations.spectral_norm``). This is the
discriminator constraint from SN-GAN; pair it with ``policy="down2"`` for
the usual downsampling critic.

The parametrization renames the registered state: the learned tensor
becomes ``parametrizations.weight.original`` and ``weight`` turns into a
computed attribute, with persistent buffers
``parametrizations.weight.0._u`` and ``parametrizations.weight.0._v``
holding the power-iteration vectors. ``init`` and ``trainable``
overrides must therefore target ``parametrizations.weight.original``
instead of ``weight``; ``bias`` is unaffected. The power iteration
refreshes the buffers in training mode only, so evaluation is a pure
function of the stored state — the one case where this operator's
behavior differs between training and evaluation.
        """
        ...
    @overload
    def conv(self, out_channels: int | None = None, *, in_channels: int | None = None, kernel_size: int | tuple[int, int] = ..., stride: int | tuple[int, int] = (1, 1), padding: int | tuple[int, int] = (0, 0), dilation: int | tuple[int, int] = (1, 1), groups: int = 1, bias: bool = True, spectral_norm: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Two-dimensional convolution over [B, C, H, W] images.

        Cross-correlation of the input with ``out_channels`` learned kernels of
shape ``[in_channels / groups, kH, kW]``. The input is ``[B, C_in, H_in,
W_in]`` and the output ``[B, C_out, H_out, W_out]``, with

```text
H_out = floor((H_in + 2*padding - dilation*(kernel_size - 1) - 1) / stride + 1)
```

and the same formula on the width axis. Parameters are ``weight`` with
shape ``[out_channels, in_channels / groups, kH, kW]`` and, when
``bias=True``, ``bias`` with shape ``[out_channels]``. Behavior is
identical in training and evaluation unless ``spectral_norm`` is enabled.

Inverse inference from a known output extent may leave an interval of
valid input sizes; that ambiguity is reported rather than resolved
arbitrarily. Select ``policy="down2"`` for the standard downsampling
block — kernel 4, stride 2, padding 1, dilation 1, groups 1 — which also
*asserts* exact halving: input extents must be even, ``H_out = H_in / 2``
and ``W_out = W_in / 2``. That removes the usual off-by-one interval, so a
stack of ``down2`` convolutions resolves backward from the output contract
alone. An explicit argument contradicting the policy fails with
``E_POLICY_CONFLICT``; an odd input extent under the policy fails with
``E_CONSTRAINT``.

## Spectral normalization

With ``spectral_norm=True`` the weight is reparametrized as ``weight /
sigma(weight)``, where ``sigma`` is the largest singular value of the
weight viewed as an ``[out_channels, -1]`` matrix, estimated by one power
iteration per forward pass
(``torch.nn.utils.parametrizations.spectral_norm``). This is the
discriminator constraint from SN-GAN; pair it with ``policy="down2"`` for
the usual downsampling critic.

The parametrization renames the registered state: the learned tensor
becomes ``parametrizations.weight.original`` and ``weight`` turns into a
computed attribute, with persistent buffers
``parametrizations.weight.0._u`` and ``parametrizations.weight.0._v``
holding the power-iteration vectors. ``init`` and ``trainable``
overrides must therefore target ``parametrizations.weight.original``
instead of ``weight``; ``bias`` is unaffected. The power iteration
refreshes the buffers in training mode only, so evaluation is a pure
function of the stored state — the one case where this operator's
behavior differs between training and evaluation.
        """
        ...
    @overload
    def conv1d(self, x: Symbol, out_channels: int | None = None, kernel_size: int = ..., *, in_channels: int | None = None, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = True, spectral_norm: bool = False, causal: bool = False, channels_last: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """One-dimensional convolution over [B, C, L] or [B, T, C] signals.

        Cross-correlation of the input with `out_channels` learned kernels of
shape `[in_channels / groups, kernel_size]`:

```text
out[b, co, l] = bias[co] + sum_{ci, k} weight[co, ci, k] * x[b, ci, l*stride - padding + k*dilation]
```

## Axis convention

The default input is `[B, C, L]`: channels at axis 1, positions at axis 2.
With `channels_last=True`, the input layout is `[B, T, C]`.
With `causal=True`, left-padding of `dilation * (kernel_size - 1)` is applied
so each position attends only to past and present positions.
When `causal=True` and `stride=1`, `L_out == L_in` forms a bijective relation.
        """
        ...
    @overload
    def conv1d(self, out_channels: int | None = None, kernel_size: int = ..., *, in_channels: int | None = None, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = True, spectral_norm: bool = False, causal: bool = False, channels_last: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """One-dimensional convolution over [B, C, L] or [B, T, C] signals.

        Cross-correlation of the input with `out_channels` learned kernels of
shape `[in_channels / groups, kernel_size]`:

```text
out[b, co, l] = bias[co] + sum_{ci, k} weight[co, ci, k] * x[b, ci, l*stride - padding + k*dilation]
```

## Axis convention

The default input is `[B, C, L]`: channels at axis 1, positions at axis 2.
With `channels_last=True`, the input layout is `[B, T, C]`.
With `causal=True`, left-padding of `dilation * (kernel_size - 1)` is applied
so each position attends only to past and present positions.
When `causal=True` and `stride=1`, `L_out == L_in` forms a bijective relation.
        """
        ...
    @overload
    def conv3d(self, x: Symbol, out_channels: int | None = None, *, in_channels: int | None = None, kernel_size: int | Sequence[int] = ..., stride: int | Sequence[int] = (1, 1, 1), padding: int | Sequence[int] = (0, 0, 0), dilation: int | Sequence[int] = (1, 1, 1), groups: int = 1, bias: bool = True, padding_mode: str = "zeros", causal_temporal: bool = False, spectral_norm: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Three-dimensional volumetric convolution over [B, C, T, H, W] video tensors with optional causal temporal padding.

        Three-dimensional cross-correlation over ``[B, C, T, H, W]`` volumetric
tensors with learned kernels of shape ``[out_channels, in_channels / groups,
kT, kH, kW]`` and optional per-channel ``bias`` of shape ``[out_channels]``.

With ``causal_temporal=True``, the temporal axis ``T`` receives left-only
zero padding of ``dilation_T * (kernel_T - 1)`` frames and zero right
padding, matching Wan-VAE, Cosmos Tokenizer, HunyuanVideo, and MAGVIT-v2 so
output frame ``t`` depends only on input frames ``<= t * stride_T``.

## Incremental Video Streaming (``feat_cache``)

When ``causal_temporal=True`` and ``stride_T == 1``, ``Conv3d`` supports
bounded-memory chunked/frame-by-frame streaming via :class:`InferenceCache`,
retaining only the trailing ``dilation_T * (kernel_T - 1)`` input frames in
``state.tensors["feat_cache"]`` along axis 2 so chunked execution reproduces
full-clip execution exactly.
        """
        ...
    @overload
    def conv3d(self, out_channels: int | None = None, *, in_channels: int | None = None, kernel_size: int | Sequence[int] = ..., stride: int | Sequence[int] = (1, 1, 1), padding: int | Sequence[int] = (0, 0, 0), dilation: int | Sequence[int] = (1, 1, 1), groups: int = 1, bias: bool = True, padding_mode: str = "zeros", causal_temporal: bool = False, spectral_norm: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Three-dimensional volumetric convolution over [B, C, T, H, W] video tensors with optional causal temporal padding.

        Three-dimensional cross-correlation over ``[B, C, T, H, W]`` volumetric
tensors with learned kernels of shape ``[out_channels, in_channels / groups,
kT, kH, kW]`` and optional per-channel ``bias`` of shape ``[out_channels]``.

With ``causal_temporal=True``, the temporal axis ``T`` receives left-only
zero padding of ``dilation_T * (kernel_T - 1)`` frames and zero right
padding, matching Wan-VAE, Cosmos Tokenizer, HunyuanVideo, and MAGVIT-v2 so
output frame ``t`` depends only on input frames ``<= t * stride_T``.

## Incremental Video Streaming (``feat_cache``)

When ``causal_temporal=True`` and ``stride_T == 1``, ``Conv3d`` supports
bounded-memory chunked/frame-by-frame streaming via :class:`InferenceCache`,
retaining only the trailing ``dilation_T * (kernel_T - 1)`` input frames in
``state.tensors["feat_cache"]`` along axis 2 so chunked execution reproduces
full-clip execution exactly.
        """
        ...
    @overload
    def coordinate_grid(self, x: Symbol, height: int, width: int, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Emit a normalized 2D coordinate grid in (x, y) order.

        Emit ``[B,H,W,2]`` coordinates spanning [-1,1] including both endpoints.

The final axis is (x, y); x varies along columns, y along rows. Input
values are ignored: only batch size is used. The fixed ``grid`` buffer
follows model device/dtype and is saved in the state dict. No random
draws or trainable parameters. There is no gradient to the input.
This is the endpoint convention of ``linspace(-1,1,extent)``, regardless
of the ``align_corners`` choice in a downstream sampler.
        """
        ...
    @overload
    def coordinate_grid(self, height: int, width: int, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Emit a normalized 2D coordinate grid in (x, y) order.

        Emit ``[B,H,W,2]`` coordinates spanning [-1,1] including both endpoints.

The final axis is (x, y); x varies along columns, y along rows. Input
values are ignored: only batch size is used. The fixed ``grid`` buffer
follows model device/dtype and is saved in the state dict. No random
draws or trainable parameters. There is no gradient to the input.
This is the endpoint convention of ``linspace(-1,1,extent)``, regardless
of the ``align_corners`` choice in a downstream sampler.
        """
        ...
    def cross_attention(self, x: Symbol, context: Symbol, heads: int, *, bias: bool = True, dropout: float = 0.0, qkv_bias: bool = True, out_bias: bool = True, kv_heads: int = 0, head_dim: int = 0, qk_norm: str = "none", logit_softcap: float = 0.0, eps: float = 1e-06, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Multi-head attention with queries from one sequence and keys and values from another.

        Attends from a query sequence `x` of shape `[B, T, D]` to a context
sequence of shape `[B, S, D_ctx]`. Positions are axis 1 and features are
the last axis; the two sequences may differ in both length and width, but
share the batch.

```text
q = x @ Wq.T + bq                      # [B, T, D]
k = context @ Wk.T + bk                # [B, S, D]
v = context @ Wv.T + bv                # [B, S, D]
per head: a = softmax(q_h @ k_h.T / sqrt(D / heads)) @ v_h
out = concat(a_0 .. a_{heads-1}) @ Wo.T + bo
```

`heads` must divide `D`; each head works on `D / heads` features. There is
no mask: every query position attends to every context position, which is
the usual encoder-decoder cross-attention.

Submodules are `q_proj` (`D -> D`), `k_proj` and `v_proj` (`D_ctx -> D`),
and `o_proj` (`D -> D`), each an `nn.Linear` carrying `weight` and, when
`bias` is true, `bias`.

In train mode `dropout` is applied to the attention weights; in eval mode
the layer is deterministic. The default `dropout=0` behaves identically in
both modes. Activations stay in the plan compute dtype; PyTorch's attention
kernel may accumulate the softmax in float32 for stability in float16 and
bfloat16, so reduced-precision results can be slightly more accurate than
the same arithmetic done by hand.
        """
        ...
    @overload
    def cumsum(self, x: Symbol, dim: int = 1, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Cumulative sum along one non-batch axis, with streaming accumulator support along axis 1.

        Cumulative sum ``torch.cumsum(x, dim=dim)`` over a non-batch axis for
tensors of rank 2 through 5.

```text
out[..., i, ...] = sum_{k <= i} x[..., k, ...]
```

Positive and negative axis indices are accepted as long as the resolved axis
is not the batch axis ``0`` (rejected with ``E_ARGUMENT``). Shape, rank,
and dtype are preserved with zero learned parameters.

**Incremental streaming.** On rank-3 ``[B, T, D]`` sequences with resolved
``dim == 1`` (sequence axis), ``Cumsum`` supports ``InferenceCache`` by
retaining a running accumulator ``[B, 1, D]`` across chunks so prefill and
token-by-token decoding match full-sequence ``cumsum`` identically. When
operating on the feature axis (resolved ``dim == 2``), ``Cumsum`` is
stateless and tokenwise.
        """
        ...
    @overload
    def cumsum(self, dim: int = 1, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Cumulative sum along one non-batch axis, with streaming accumulator support along axis 1.

        Cumulative sum ``torch.cumsum(x, dim=dim)`` over a non-batch axis for
tensors of rank 2 through 5.

```text
out[..., i, ...] = sum_{k <= i} x[..., k, ...]
```

Positive and negative axis indices are accepted as long as the resolved axis
is not the batch axis ``0`` (rejected with ``E_ARGUMENT``). Shape, rank,
and dtype are preserved with zero learned parameters.

**Incremental streaming.** On rank-3 ``[B, T, D]`` sequences with resolved
``dim == 1`` (sequence axis), ``Cumsum`` supports ``InferenceCache`` by
retaining a running accumulator ``[B, 1, D]`` across chunks so prefill and
token-by-token decoding match full-sequence ``cumsum`` identically. When
operating on the feature axis (resolved ``dim == 2``), ``Cumsum`` is
stateless and tokenwise.
        """
        ...
    @overload
    def deconv(self, x: Symbol, out_channels: int | None = None, *, in_channels: int | None = None, kernel_size: int | tuple[int, int] = ..., stride: int | tuple[int, int] = (1, 1), padding: int | tuple[int, int] = (0, 0), dilation: int | tuple[int, int] = (1, 1), output_padding: int | tuple[int, int] = (0, 0), groups: int = 1, bias: bool = True, spectral_norm: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Transposed two-dimensional convolution, typically for upsampling.

        The gradient of ``conv`` with respect to its input, used as a learned
upsampling layer. Select ``policy="up2"`` to guarantee that height and
width double; explicit arguments that contradict the policy fail.
Parameters are ``weight`` with shape ``[in_channels, out_channels /
groups, kH, kW]`` and, when ``bias=True``, ``bias`` with shape
``[out_channels]``.

## Spectral normalization

With ``spectral_norm=True`` the weight is reparametrized as ``weight /
sigma(weight)``, where ``sigma`` is the largest singular value estimated
by one power iteration per forward pass
(``torch.nn.utils.parametrizations.spectral_norm``). A transposed
convolution stores its weight input-channel first, so the matrix view is
taken over axis 1: the output-channel axis moves to the front and the
rest flattens, exactly as PyTorch does for ``ConvTranspose2d``.

The parametrization renames the registered state: the learned tensor
becomes ``parametrizations.weight.original`` and ``weight`` turns into a
computed attribute, with persistent buffers
``parametrizations.weight.0._u`` and ``parametrizations.weight.0._v``
holding the power-iteration vectors. ``init`` and ``trainable``
overrides must therefore target ``parametrizations.weight.original``
instead of ``weight``; ``bias`` is unaffected. The power iteration
refreshes the buffers in training mode only, so evaluation is a pure
function of the stored state.
        """
        ...
    @overload
    def deconv(self, out_channels: int | None = None, *, in_channels: int | None = None, kernel_size: int | tuple[int, int] = ..., stride: int | tuple[int, int] = (1, 1), padding: int | tuple[int, int] = (0, 0), dilation: int | tuple[int, int] = (1, 1), output_padding: int | tuple[int, int] = (0, 0), groups: int = 1, bias: bool = True, spectral_norm: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Transposed two-dimensional convolution, typically for upsampling.

        The gradient of ``conv`` with respect to its input, used as a learned
upsampling layer. Select ``policy="up2"`` to guarantee that height and
width double; explicit arguments that contradict the policy fail.
Parameters are ``weight`` with shape ``[in_channels, out_channels /
groups, kH, kW]`` and, when ``bias=True``, ``bias`` with shape
``[out_channels]``.

## Spectral normalization

With ``spectral_norm=True`` the weight is reparametrized as ``weight /
sigma(weight)``, where ``sigma`` is the largest singular value estimated
by one power iteration per forward pass
(``torch.nn.utils.parametrizations.spectral_norm``). A transposed
convolution stores its weight input-channel first, so the matrix view is
taken over axis 1: the output-channel axis moves to the front and the
rest flattens, exactly as PyTorch does for ``ConvTranspose2d``.

The parametrization renames the registered state: the learned tensor
becomes ``parametrizations.weight.original`` and ``weight`` turns into a
computed attribute, with persistent buffers
``parametrizations.weight.0._u`` and ``parametrizations.weight.0._v``
holding the power-iteration vectors. ``init`` and ``trainable``
overrides must therefore target ``parametrizations.weight.original``
instead of ``weight``; ``bias`` is unaffected. The power iteration
refreshes the buffers in training mode only, so evaluation is a pure
function of the stored state.
        """
        ...
    @overload
    def deconv1d(self, x: Symbol, out_channels: int | None = None, kernel_size: int = ..., *, in_channels: int | None = None, stride: int = 1, padding: int = 0, dilation: int = 1, output_padding: int = 0, groups: int = 1, bias: bool = True, spectral_norm: bool = False, causal: bool = False, channels_last: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Transposed one-dimensional convolution for waveform synthesis and upsampling.

        The gradient of ``conv1d`` with respect to its input, used as a learned
upsampling layer along the length axis of ``[B, C, L]`` signals.

Select ``policy="up2"`` to guarantee that length doubles exactly.
Parameters are ``weight`` of shape ``[in_channels, out_channels / groups, kernel_size]``
and, when ``bias=True``, ``bias`` of shape ``[out_channels]``.
        """
        ...
    @overload
    def deconv1d(self, out_channels: int | None = None, kernel_size: int = ..., *, in_channels: int | None = None, stride: int = 1, padding: int = 0, dilation: int = 1, output_padding: int = 0, groups: int = 1, bias: bool = True, spectral_norm: bool = False, causal: bool = False, channels_last: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Transposed one-dimensional convolution for waveform synthesis and upsampling.

        The gradient of ``conv1d`` with respect to its input, used as a learned
upsampling layer along the length axis of ``[B, C, L]`` signals.

Select ``policy="up2"`` to guarantee that length doubles exactly.
Parameters are ``weight`` of shape ``[in_channels, out_channels / groups, kernel_size]``
and, when ``bias=True``, ``bias`` of shape ``[out_channels]``.
        """
        ...
    @overload
    def deconv3d(self, x: Symbol, out_channels: int | None = None, *, in_channels: int | None = None, kernel_size: int | Sequence[int] = ..., stride: int | Sequence[int] = (1, 1, 1), padding: int | Sequence[int] = (0, 0, 0), dilation: int | Sequence[int] = (1, 1, 1), output_padding: int | Sequence[int] = (0, 0, 0), groups: int = 1, bias: bool = True, causal_temporal: bool = False, spectral_norm: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Transposed three-dimensional convolution for volumetric upsampling with optional causal temporal cropping.

        Transposed three-dimensional convolution over ``[B, C, T, H, W]``
volumetric tensors with parameters ``weight`` of shape
``[in_channels, out_channels / groups, kT, kH, kW]`` and optional ``bias``
of shape ``[out_channels]``.

With ``causal_temporal=True``, ``padding_T`` must be ``0`` and
``dilation_T * (kernel_T - 1) + output_padding_T + 1 >= stride_T``. Because
every input frame ``t`` in a transposed convolution only scatters to output
indices ``>= t * stride_T``, cropping the trailing temporal excess to
``out[:, :, :T_in * stride_T, :, :]`` is strictly temporally causal and
establishes the exact bidirectional relation ``T_out == T_in * stride_T``.
        """
        ...
    @overload
    def deconv3d(self, out_channels: int | None = None, *, in_channels: int | None = None, kernel_size: int | Sequence[int] = ..., stride: int | Sequence[int] = (1, 1, 1), padding: int | Sequence[int] = (0, 0, 0), dilation: int | Sequence[int] = (1, 1, 1), output_padding: int | Sequence[int] = (0, 0, 0), groups: int = 1, bias: bool = True, causal_temporal: bool = False, spectral_norm: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Transposed three-dimensional convolution for volumetric upsampling with optional causal temporal cropping.

        Transposed three-dimensional convolution over ``[B, C, T, H, W]``
volumetric tensors with parameters ``weight`` of shape
``[in_channels, out_channels / groups, kT, kH, kW]`` and optional ``bias``
of shape ``[out_channels]``.

With ``causal_temporal=True``, ``padding_T`` must be ``0`` and
``dilation_T * (kernel_T - 1) + output_padding_T + 1 >= stride_T``. Because
every input frame ``t`` in a transposed convolution only scatters to output
indices ``>= t * stride_T``, cropping the trailing temporal excess to
``out[:, :, :T_in * stride_T, :, :]`` is strictly temporally causal and
establishes the exact bidirectional relation ``T_out == T_in * stride_T``.
        """
        ...
    def delta_scan(self, q: Symbol, k: Symbol, v: Symbol, beta: Symbol, heads: int, *, log_decay: Symbol | None = None, head_dim: int = 0, v_head_dim: int = 0, chunk_size: int = 64, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Composable pre-projected gated delta / Householder recurrence with chunkwise parallel WY evaluation and O(1) state.

        Composable pre-projected gated delta / generalized Householder recurrence:

```text
S_decay = diag(exp(log_decay_t)) @ S_{t-1}        (or S_{t-1} when log_decay omitted)
S_t     = (I - beta_t k_t k_t^T) @ S_decay + beta_t k_t v_t^T
        = S_decay + beta_t k_t (v_t - S_decay^T k_t)^T
o_t     = S_t^T q_t
```

Decouples the associative matrix-memory recurrence from surrounding input
projections, convolutions, normalizations, and gating so architectures such
as **DeltaProduct** (arXiv:2502.10297, interleaving ``n_h`` Householder
steps per token with ``beta in (0, 2)``) and negative-eigenvalue Gated
DeltaNet compose directly in ``.hndl`` graphs without monolith operators.

- Supports arbitrary real step sizes ``beta`` (including ``beta in (0, 2)``
  and exact orthogonal reflections at ``beta == 2`` with unit-norm keys).
- Supports decoupled key/query width ``head_dim`` and value/output width
  ``v_head_dim``.
- Optional ``log_decay`` supports both head-wise ``[B, T, heads]`` and
  channel-wise ``[B, T, heads * head_dim]`` decay schedules.
- Evaluates in ``float32`` (or ``float64`` for ``float64`` inputs) using
  chunkwise parallel WY representation via ``torch.linalg.solve_triangular``
  and supports constant-memory ``O(1)`` ``InferenceCache`` streaming with
  state ``[B, heads, head_dim, v_head_dim]``.
        """
        ...
    @overload
    def drop_path(self, x: Symbol, drop_prob: float = 0.0, *, scale_by_keep: bool = True, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Stochastic depth (DropPath) residual regularization.

        Stochastic depth layer (DropPath) per sample across batches.
        """
        ...
    @overload
    def drop_path(self, drop_prob: float = 0.0, *, scale_by_keep: bool = True, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Stochastic depth (DropPath) residual regularization.

        Stochastic depth layer (DropPath) per sample across batches.
        """
        ...
    @overload
    def dropout(self, x: Symbol, p: float = 0.1, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Randomly zero elements during training and rescale the rest.

        Elementwise dropout, computed out of place so shared branches are never
mutated.

In **training mode** each element of the input is independently zeroed with
probability ``p``, and the surviving elements are scaled by ``1 / (1 - p)``
so the expected value of the activation is unchanged:

```text
m ~ Bernoulli(1 - p)          (drawn per element)
out = x * m / (1 - p)
```

In **eval mode** (``model.eval()``) dropout is the identity: ``out = x``,
with no mask and no rescaling. ``p = 0.0`` is the identity in both modes.

The mask is elementwise and shape agnostic: the operator accepts ``[B, F]``,
``[B, T, D]`` and ``[B, C, H, W]`` and drops every element of the tensor
independently — it does not drop whole channels or whole positions (that
would be a separate ``dropout2d``-style operator). The output shape always
equals the input shape, and the operator holds no parameters or buffers.

### Randomness

Dropout is the one deliberate exception to HNDL's "no hidden forward
randomness" rule: in training mode ``forward`` draws from torch's **global**
RNG, so two calls on the same input return different results unless the RNG
is reseeded between them, and a plan containing ``dropout(p > 0)`` is only
reproducible if you control ``torch.manual_seed`` yourself. Everything the
resolver sees stays deterministic — the drawn mask never affects shapes,
arguments, or the plan digest.

Because of that, the declared examples all use ``p=0.0``: the generic
example harness builds in training mode and compares two forward passes
without reseeding, which any ``p > 0`` would fail by construction. The
operator's own tests cover the statistics and scaling for ``p > 0``.

The mask is drawn and applied in the plan's compute dtype (float32,
float16, or bfloat16); nothing is upcast.
        """
        ...
    @overload
    def dropout(self, p: float = 0.1, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Randomly zero elements during training and rescale the rest.

        Elementwise dropout, computed out of place so shared branches are never
mutated.

In **training mode** each element of the input is independently zeroed with
probability ``p``, and the surviving elements are scaled by ``1 / (1 - p)``
so the expected value of the activation is unchanged:

```text
m ~ Bernoulli(1 - p)          (drawn per element)
out = x * m / (1 - p)
```

In **eval mode** (``model.eval()``) dropout is the identity: ``out = x``,
with no mask and no rescaling. ``p = 0.0`` is the identity in both modes.

The mask is elementwise and shape agnostic: the operator accepts ``[B, F]``,
``[B, T, D]`` and ``[B, C, H, W]`` and drops every element of the tensor
independently — it does not drop whole channels or whole positions (that
would be a separate ``dropout2d``-style operator). The output shape always
equals the input shape, and the operator holds no parameters or buffers.

### Randomness

Dropout is the one deliberate exception to HNDL's "no hidden forward
randomness" rule: in training mode ``forward`` draws from torch's **global**
RNG, so two calls on the same input return different results unless the RNG
is reseeded between them, and a plan containing ``dropout(p > 0)`` is only
reproducible if you control ``torch.manual_seed`` yourself. Everything the
resolver sees stays deterministic — the drawn mask never affects shapes,
arguments, or the plan digest.

Because of that, the declared examples all use ``p=0.0``: the generic
example harness builds in training mode and compares two forward passes
without reseeding, which any ``p > 0`` would fail by construction. The
operator's own tests cover the statistics and scaling for ``p > 0``.

The mask is drawn and applied in the plan's compute dtype (float32,
float16, or bfloat16); nothing is upcast.
        """
        ...
    @overload
    def dy_tanh(self, x: Symbol, dim: int | None = None, *, init_alpha: float = 1.0, affine: bool = True, fn: str = "tanh", learn_shift: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Dynamic Tanh / Dynamic Erf (Derf) pointwise normalization with learned alpha, optional shift, and affine scaling.

        Dynamic Tanh / Dynamic Erf (Derf) activation layer:
``y = gamma * fn(alpha * x + s) + beta`` where ``fn`` is ``tanh`` (DyT) or
``erf`` (Derf, arXiv:2512.10938) and optional learned scalar shift ``s`` is
enabled via ``learn_shift=True``.
        """
        ...
    @overload
    def dy_tanh(self, dim: int | None = None, *, init_alpha: float = 1.0, affine: bool = True, fn: str = "tanh", learn_shift: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Dynamic Tanh / Dynamic Erf (Derf) pointwise normalization with learned alpha, optional shift, and affine scaling.

        Dynamic Tanh / Dynamic Erf (Derf) activation layer:
``y = gamma * fn(alpha * x + s) + beta`` where ``fn`` is ``tanh`` (DyT) or
``erf`` (Derf, arXiv:2512.10938) and optional learned scalar shift ``s`` is
enabled via ``learn_shift=True``.
        """
        ...
    def einsum(self, a: Symbol, b: Symbol, equation: str, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Static two-input Einstein summation contraction across ranks 2--5.

        Computes ``torch.einsum(equation, a, b)`` for a static, explicit
two-operand Einstein summation across HNDL ranks 2 through 5.

``equation`` must have the form ``"<a_sub>,<b_sub>-><out_sub>"`` where each
subscript uses lowercase ASCII letters (``a-z``), has length in ``2..5``,
shares the same leading batch symbol on axis 0 of ``a``, ``b``, and ``out``
(never reused on any non-batch axis), has no duplicate output symbols, and
only references input symbols in ``out_sub``.

Every subscript letter acts as a bidirectional dimension symbol during plan
resolution: a known extent on any operand or on the output propagates to
every other axis bearing the same letter, and disagreements fail at
resolution time with ``E_CONSTRAINT``.

Unifies pairwise and relational contractions such as AlphaFold 3 / Boltz-2
Triangle Multiplicative Updates (``"bikc,bjkc->bijc"``,
``"bkic,bkjc->bijc"``), Outer Product Mean (``"bsic,bsjd->bijcd"``), and
Transolver physics slice aggregation/deslicing (``"bhnm,bhnd->bhmd"``,
``"bhnm,bhmd->bhnd"``). Stateless with zero parameters; analytical FLOPs are
``2 * prod(unique_dims)``. Supports ``fwAD``, ``torch.compile(fullgraph=True)``,
and standalone PyTorch export.
        """
        ...
    @overload
    def elu(self, x: Symbol, alpha: float = 1.0, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Exponential linear unit: identity above zero, saturating below.

        Elementwise exponential linear unit:

```
out = x                          if x > 0
out = alpha * (exp(x) - 1)       if x <= 0
```

The function is continuous at the origin with value 0, and for negative
inputs it saturates smoothly at `-alpha` instead of clamping to zero, so
unlike ReLU it keeps a nonzero gradient there. `alpha = 1` gives the
standard form with a continuous derivative at 0.

The operation is computed out of place in the activation dtype
(float32, float16, or bfloat16), preserves any supported shape — rank 2
`[B, F]`, rank 3 `[B, T, D]`, or rank 4 `[B, C, H, W]` — has no
parameters, and behaves identically in train and eval mode.
        """
        ...
    @overload
    def elu(self, alpha: float = 1.0, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Exponential linear unit: identity above zero, saturating below.

        Elementwise exponential linear unit:

```
out = x                          if x > 0
out = alpha * (exp(x) - 1)       if x <= 0
```

The function is continuous at the origin with value 0, and for negative
inputs it saturates smoothly at `-alpha` instead of clamping to zero, so
unlike ReLU it keeps a nonzero gradient there. `alpha = 1` gives the
standard form with a continuous derivative at 0.

The operation is computed out of place in the activation dtype
(float32, float16, or bfloat16), preserves any supported shape — rank 2
`[B, F]`, rank 3 `[B, T, D]`, or rank 4 `[B, C, H, W]` — has no
parameters, and behaves identically in train and eval mode.
        """
        ...
    def ema_scan(self, x: Symbol, alpha: Symbol, *, init_from_first: bool = True, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Causal first-order data-dependent diagonal EMA scan with parallel prefix evaluation and O(1) streaming state.

        First-order causal data-dependent diagonal recurrence:

```text
h_0 = x_0                                 if init_from_first=True
h_0 = alpha_0 * x_0                       if init_from_first=False
h_t = (1 - alpha_t) * h_{t-1} + alpha_t * x_t     for t >= 1
```

Accepts ``x[B, T, D]`` and step-wise interpolation weights ``alpha`` of
shape ``[B, T, 1]`` (shared across features, as in H-Net chunk smoothing)
or ``[B, T, D]`` (per-channel gating, as in MinGRU / RG-LRU).

Evaluation runs in ``float32`` (or ``float64`` for ``float64`` inputs)
using an associative parallel prefix scan of depth ``ceil(log2(T))`` purely
in linear space — avoiding log-domain singularities whenever ``alpha_t == 1``
or ``alpha_t`` lies outside ``[0, 1]`` — and casts the output back to
``x.dtype``.

**Incremental streaming.** ``EmaScan`` supports ``InferenceCache`` with a
constant-size ``[B, D]`` recurrent state tensor, yielding exact parity
between full-sequence evaluation and arbitrary chunked or token-by-token
decoding for both ``init_from_first=True`` and ``init_from_first=False``.
        """
        ...
    def embedding(self, ids: Symbol, num_embeddings: int, dim: int | None = None, *, weight_norm: str = "none", name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Look up a learned vector for every integer token id.

        A learned lookup table: row ``i`` of ``weight`` is the vector for token
id ``i``.

```text
out[b, t, :] = weight[ids[b, t], :]
```

The input port ``ids`` carries **int64** values, not activations, so the
graph input must be declared with ``input_dtype="int64"`` when
``embedding`` is the first operation:

```python
network("embedding(1000, 32)\nlinear(8)", input_shape=("B", 16),
        output_shape=("B", 16, 8), input_dtype="int64", device="cpu")
```

Ids are positions on the ``T`` axis of a ``[B, T]`` tensor and the result
is the ``[B, T, D]`` sequence those tokens embed to. Every id must satisfy
``0 <= id < num_embeddings``; an out-of-range id is a CUDA-side or
CPU-side indexing fault, not a shape error, because ids are data.

The single parameter is ``weight`` of shape ``[num_embeddings, dim]``,
initialized from the standard normal distribution. With
``weight_norm="l2"``, every retrieved row is L2-normalized along ``dim=-1``
(``eps=1e-12``, accumulated in ``float32`` for ``float16``/``bfloat16``
stability) so all embeddings lie on the unit hypersphere without renaming
``weight`` or requiring a custom optimizer hook. Train and eval behave
identically.
        """
        ...
    @overload
    def erf(self, x: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Gauss error function, smoothly squashing values into (-1, 1).

        Elementwise Gauss error function ``out = erf(x)``.

Shape-, rank-, and dtype-preserving with no parameters and identical train
and eval behavior. Supports ranks 2 through 5, forward-mode AD (``fwAD``),
and tokenwise incremental streaming.
        """
        ...
    @overload
    def erf(self, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Gauss error function, smoothly squashing values into (-1, 1).

        Elementwise Gauss error function ``out = erf(x)``.

Shape-, rank-, and dtype-preserving with no parameters and identical train
and eval behavior. Supports ranks 2 through 5, forward-mode AD (``fwAD``),
and tokenwise incremental streaming.
        """
        ...
    @overload
    def feed_forward(self, x: Symbol, hidden: int, *, activation: str = "gelu", dropout: float = 0.0, bias: bool = True, equalized: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Transformer feed-forward block: widen, activate, project back.

        The position-wise feed-forward network of a transformer block: a widening
projection, a nonlinearity, optional dropout, and a projection back to the
input width.

```text
h   = activation(x @ up.weight.T + up.bias)      # [B, ..., hidden]
out = dropout(h) @ down.weight.T + down.bias     # [B, ..., D]
```

The last axis carries the features `D`; every leading axis is a batch or
position axis, so `[B, D]` and `[B, T, D]` are both accepted and the map is
applied independently at each position. Image tensors `[B, C, H, W]` are
rejected with `E_CONSTRAINT`; flatten or reshape them first.

Submodules are `up` (`Linear(D, hidden)`), `dropout` and `down`
(`Linear(hidden, D)`), so the parameters are `up.weight`, `up.bias`,
`down.weight` and `down.bias`. With biases the block holds
`2 * D * hidden + hidden + D` parameters, and `2 * D * hidden` without.

``equalized=True`` initializes both raw projection weights N(0,1), zeros
their biases, and scales each weight by the inverse square root of its own
fan-in (D for up, hidden for down) on every forward. Gain and learning-rate
multiplier are one. Activations and dropout are unchanged. ``init=`` and
checkpoints contain raw weights; parameter names and shapes stay the same.

`activation` selects one of:

| Name | Formula |
| --- | --- |
| `gelu` | `h * Phi(h)` with the exact Gaussian CDF |
| `gelu_tanh` | the `tanh` approximation of GELU |
| `relu` | `max(h, 0)` |
| `silu` | `h * sigmoid(h)` |
| `quick_gelu` | `h * sigmoid(1.702 * h)` |

Dropout is active in train mode only; in eval mode, and whenever `dropout`
is 0, the block is deterministic. Everything is computed in the incoming
dtype, with no upcasting.
        """
        ...
    @overload
    def feed_forward(self, hidden: int, *, activation: str = "gelu", dropout: float = 0.0, bias: bool = True, equalized: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Transformer feed-forward block: widen, activate, project back.

        The position-wise feed-forward network of a transformer block: a widening
projection, a nonlinearity, optional dropout, and a projection back to the
input width.

```text
h   = activation(x @ up.weight.T + up.bias)      # [B, ..., hidden]
out = dropout(h) @ down.weight.T + down.bias     # [B, ..., D]
```

The last axis carries the features `D`; every leading axis is a batch or
position axis, so `[B, D]` and `[B, T, D]` are both accepted and the map is
applied independently at each position. Image tensors `[B, C, H, W]` are
rejected with `E_CONSTRAINT`; flatten or reshape them first.

Submodules are `up` (`Linear(D, hidden)`), `dropout` and `down`
(`Linear(hidden, D)`), so the parameters are `up.weight`, `up.bias`,
`down.weight` and `down.bias`. With biases the block holds
`2 * D * hidden + hidden + D` parameters, and `2 * D * hidden` without.

``equalized=True`` initializes both raw projection weights N(0,1), zeros
their biases, and scales each weight by the inverse square root of its own
fan-in (D for up, hidden for down) on every forward. Gain and learning-rate
multiplier are one. Activations and dropout are unchanged. ``init=`` and
checkpoints contain raw weights; parameter names and shapes stay the same.

`activation` selects one of:

| Name | Formula |
| --- | --- |
| `gelu` | `h * Phi(h)` with the exact Gaussian CDF |
| `gelu_tanh` | the `tanh` approximation of GELU |
| `relu` | `max(h, 0)` |
| `silu` | `h * sigmoid(h)` |
| `quick_gelu` | `h * sigmoid(1.702 * h)` |

Dropout is active in train mode only; in eval mode, and whenever `dropout`
is 0, the block is deterministic. Everything is computed in the incoming
dtype, with no upcasting.
        """
        ...
    @overload
    def flatten(self, x: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Collapse every non-batch axis into one feature axis.

        Equivalent to ``x.reshape(batch, -1)``. The input rank can be inferred
backward only through the element count when the other axes are known.
        """
        ...
    @overload
    def flatten(self, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Collapse every non-batch axis into one feature axis.

        Equivalent to ``x.reshape(batch, -1)``. The input rank can be inferred
backward only through the element count when the other axes are known.
        """
        ...
    @overload
    def flip(self, x: Symbol, dim: int = 1, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Reverse the order of elements along one non-batch axis.

        ``torch.flip(x, dims=(dim,))`` along one non-batch axis ``dim``.

Supports ranks 2 through 5 and negative axis indexing, while rejecting the
batch axis (``dim=0`` or a negative index resolving to 0). Stateless with
zero parameters and zero FLOPs; exact self-inverse (``flip(flip(x, d), d) == x``).

Composes with ``permute``, ``reshape``, ``concat(axis=0)``, ``mamba2``, and
``chunk(dim=0)`` to express multi-directional 2D cross-scans (VMamba,
Vision-LSTM) and alternating scan reversals (TarFlow / STARFlow) without
monolithic scan operators.
        """
        ...
    @overload
    def flip(self, dim: int = 1, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Reverse the order of elements along one non-batch axis.

        ``torch.flip(x, dims=(dim,))`` along one non-batch axis ``dim``.

Supports ranks 2 through 5 and negative axis indexing, while rejecting the
batch axis (``dim=0`` or a negative index resolving to 0). Stateless with
zero parameters and zero FLOPs; exact self-inverse (``flip(flip(x, d), d) == x``).

Composes with ``permute``, ``reshape``, ``concat(axis=0)``, ``mamba2``, and
``chunk(dim=0)`` to express multi-directional 2D cross-scans (VMamba,
Vision-LSTM) and alternating scan reversals (TarFlow / STARFlow) without
monolithic scan operators.
        """
        ...
    @overload
    def floor(self, x: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Elementwise largest integer less than or equal to each element.

        Elementwise ``out = floor(x)``, computed via ``torch.floor(x)``.

Shape-, rank-, and dtype-preserving with no parameters and identical train
and eval behavior. The piecewise-constant floor function has zero gradient
almost everywhere, matching ``torch.floor``. Supports ranks 2 through 5,
``fwAD``, and tokenwise incremental streaming.
        """
        ...
    @overload
    def floor(self, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Elementwise largest integer less than or equal to each element.

        Elementwise ``out = floor(x)``, computed via ``torch.floor(x)``.

Shape-, rank-, and dtype-preserving with no parameters and identical train
and eval behavior. The piecewise-constant floor function has zero gradient
almost everywhere, matching ``torch.floor``. Supports ranks 2 through 5,
``fwAD``, and tokenwise incremental streaming.
        """
        ...
    @overload
    def fold_batch(self, x: Symbol, axis: int = 1, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Fold one static non-batch axis into the batch axis (axis 0).

        Folds a static non-batch axis ``axis`` of extent ``k`` into axis 0,
multiplying the symbolic batch dimension (e.g. ``[B, S, M, D]`` with
``axis=1`` becomes ``[S*B, M, D]``).

Moves ``axis`` adjacent to axis 0 via ``movedim(axis, 1)`` before merging
axes 0 and 1, so ``unfold_batch(k, axis)`` is its exact lossless inverse
while preserving the relative order of all remaining axes. Supports stacking
already-multiplied batches (``[m*B, S, ...] -> [(m*S)*B, ...]``) up to
HNDL's batch multiple limit and trivially squeezes unit axes (``S == 1``).

Pairing ``fold_batch`` with ``unfold_batch`` lets any existing 1D HNDL
sequence operator (``attention``, ``transformer_block``, ``mamba2``,
``gated_delta_attention``, ``sdpa``, ``linear_attention``) execute over any
axis of rank-4 or rank-5 multi-view, video, audio-codebook, or
time-frequency tensors.
        """
        ...
    @overload
    def fold_batch(self, axis: int = 1, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Fold one static non-batch axis into the batch axis (axis 0).

        Folds a static non-batch axis ``axis`` of extent ``k`` into axis 0,
multiplying the symbolic batch dimension (e.g. ``[B, S, M, D]`` with
``axis=1`` becomes ``[S*B, M, D]``).

Moves ``axis`` adjacent to axis 0 via ``movedim(axis, 1)`` before merging
axes 0 and 1, so ``unfold_batch(k, axis)`` is its exact lossless inverse
while preserving the relative order of all remaining axes. Supports stacking
already-multiplied batches (``[m*B, S, ...] -> [(m*S)*B, ...]``) up to
HNDL's batch multiple limit and trivially squeezes unit axes (``S == 1``).

Pairing ``fold_batch`` with ``unfold_batch`` lets any existing 1D HNDL
sequence operator (``attention``, ``transformer_block``, ``mamba2``,
``gated_delta_attention``, ``sdpa``, ``linear_attention``) execute over any
axis of rank-4 or rank-5 multi-view, video, audio-codebook, or
time-frequency tensors.
        """
        ...
    @overload
    def fourier_features(self, x: Symbol, num_frequencies: int, *, scale: float = 8.0, basis: str = "fourier", name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Encode coordinates with random Fourier features or separable N-D DCT cosine harmonics.

        Encode coordinates with either random Fourier features (``basis="fourier"``)
or separable N-D DCT-Basis cosine harmonics (``basis="dct"``).

With ``basis="fourier"`` (default): fixed ``frequencies ~ Normal(0, scale)`` of
shape ``[F, D]`` compute ``p = x @ frequencies.T`` and ``concat(sin(p), cos(p), dim=-1)``
with width ``2 * F`` (no extra ``2*pi`` factor).

With ``basis="dct"`` (PixNerd DCT-Basis PE): deterministic harmonics
``k * pi`` for ``k = 1..F`` compute separable N-D tensor-product cosines
``prod_{d=0}^{D-1} cos(k_d * pi * x_d)`` in lexicographic order with width
``F ** D`` (1D: ``F``, 2D: ``F^2``, N-D: ``F^D``).

Frequencies are a persistent buffer, not trainable parameters. Forward draws
no randomness and gradients flow smoothly to the coordinates.
        """
        ...
    @overload
    def fourier_features(self, num_frequencies: int, *, scale: float = 8.0, basis: str = "fourier", name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Encode coordinates with random Fourier features or separable N-D DCT cosine harmonics.

        Encode coordinates with either random Fourier features (``basis="fourier"``)
or separable N-D DCT-Basis cosine harmonics (``basis="dct"``).

With ``basis="fourier"`` (default): fixed ``frequencies ~ Normal(0, scale)`` of
shape ``[F, D]`` compute ``p = x @ frequencies.T`` and ``concat(sin(p), cos(p), dim=-1)``
with width ``2 * F`` (no extra ``2*pi`` factor).

With ``basis="dct"`` (PixNerd DCT-Basis PE): deterministic harmonics
``k * pi`` for ``k = 1..F`` compute separable N-D tensor-product cosines
``prod_{d=0}^{D-1} cos(k_d * pi * x_d)`` in lexicographic order with width
``F ** D`` (1D: ``F``, 2D: ``F^2``, N-D: ``F^D``).

Frequencies are a persistent buffer, not trainable parameters. Forward draws
no randomness and gradients flow smoothly to the coordinates.
        """
        ...
    @overload
    def gated_delta_attention(self, x: Symbol, heads: int, *, head_dim: int = 0, decay_kind: str = "channel", gate_rank: int = 0, conv_size: int = 4, chunk_size: int = 64, bias: bool = False, eps: float = 1e-06, rule: str = "delta", v_heads: int = 0, output_gate_act: str = "sigmoid", dt_bias: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Kimi Delta Attention (KDA) and Gated DeltaNet with chunkwise parallel WY evaluation.

        Kimi Delta Attention (KDA), Gated DeltaNet, and RWKV-7 DPLR associative memory.

Under ``rule="delta"`` (default), evaluates associative memory updates with
error-correction delta rule: residual error ``e_t = v_t - S_{t-1}^T k_t`` is
written into memory state ``S_t``. Under ``rule="dplr"`` (RWKV-7 "Goose",
arXiv:2503.14456), evaluates generalized diagonal-plus-low-rank state
evolution with separate L2-normalized removal key ``kappa_t``, replacement
key ``k_t``, bounded decay ``w_t = exp(-exp(A_log) * softplus(...))``, and
per-channel vector in-context learning rate ``a_t = sigmoid(...)``:

``S_t = S_{t-1} (diag(w_t) - kappa_t^T (a_t * kappa_t)) + v_t^T k_t``

In ``forward()``, native PyTorch Tensor Core chunkwise parallel WY
representation evaluates intra-chunk dependencies via
``torch.linalg.solve_triangular``, while inter-chunk states are propagated
across chunks.
        """
        ...
    @overload
    def gated_delta_attention(self, heads: int, *, head_dim: int = 0, decay_kind: str = "channel", gate_rank: int = 0, conv_size: int = 4, chunk_size: int = 64, bias: bool = False, eps: float = 1e-06, rule: str = "delta", v_heads: int = 0, output_gate_act: str = "sigmoid", dt_bias: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Kimi Delta Attention (KDA) and Gated DeltaNet with chunkwise parallel WY evaluation.

        Kimi Delta Attention (KDA), Gated DeltaNet, and RWKV-7 DPLR associative memory.

Under ``rule="delta"`` (default), evaluates associative memory updates with
error-correction delta rule: residual error ``e_t = v_t - S_{t-1}^T k_t`` is
written into memory state ``S_t``. Under ``rule="dplr"`` (RWKV-7 "Goose",
arXiv:2503.14456), evaluates generalized diagonal-plus-low-rank state
evolution with separate L2-normalized removal key ``kappa_t``, replacement
key ``k_t``, bounded decay ``w_t = exp(-exp(A_log) * softplus(...))``, and
per-channel vector in-context learning rate ``a_t = sigmoid(...)``:

``S_t = S_{t-1} (diag(w_t) - kappa_t^T (a_t * kappa_t)) + v_t^T k_t``

In ``forward()``, native PyTorch Tensor Core chunkwise parallel WY
representation evaluates intra-chunk dependencies via
``torch.linalg.solve_triangular``, while inter-chunk states are propagated
across chunks.
        """
        ...
    def gather_axis(self, x: Symbol, indices: Symbol, *, dim: int = 1, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Gather slices or elements from x along a non-batch axis using int64 indices.

        General batched index gather along a non-batch axis ``dim`` for tensors
of rank 2 through 5.

Supports two index layouts (both ``int64``):

- **Axis-slice indices** ``indices[B, L]`` (rank 2): replaces axis ``dim``
  of ``x`` with length ``L``, broadcasting across all other non-batch axes::

      out[b, ..., l, ...] = x[b, ..., indices[b, l], ...]

  For example, H-Net causal dechunking gathers ``packed[B, K, D]`` by
  ``seg_ids[B, T]`` along ``dim=1`` to produce ``out[B, T, D]``.
- **Full-rank indices** ``indices`` with ``indices.ndim == x.ndim`` matching
  ``x`` along every axis except ``dim``: performs elementwise
  ``torch.gather(x, dim=dim, index=indices)``.

Zero learned parameters and zero floating-point arithmetic. Gradients
scatter-add cleanly back into ``x`` (with duplicate index contributions
summed exactly), and forward-mode AD (``fwAD``), ``torch.compile``,
``prepare_for_export``, and standalone PyTorch export are all supported.
        """
        ...
    def gather_token(self, x: Symbol, ids: Symbol, *, mode: str = "argmax", name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Select the token of a sequence at the position holding the largest id.

        Picks one position out of a ``[B, T, D]`` sequence per example and
returns the ``[B, D]`` vector found there. Which position is chosen is
decided by a second input, ``ids``, an int64 tensor of shape ``[B, T]``:

```text
p[b]      = argmax_t ids[b, t]
out[b, :] = x[b, p[b], :]
```

This is CLIP's end-of-text pooling. A tokenizer writes the end-of-text
marker as the highest id in the vocabulary, so the argmax of the id row
lands on the final real token of that example and the padding after it is
ignored. Unlike ``pool_tokens("last")``, which always takes position
``T - 1``, the selected position varies per example, which is what a
padded batch needs.

``ids`` is data, not activations. It is typically the graph input itself,
declared with ``input_dtype="int64"`` and fanned out to both
``embedding`` and this operator:

```python
network('tokens = embedding(x, 32, 8)\n'
        'features = linear(tokens, 8)\n'
        'gather_token(features, x)',
        input_shape=("B", 6), output_shape=("B", 8),
        input_dtype="int64", device="cpu")
```

Both inputs are explicit: neither port is filled by the implicit current
tensor, so the configuration names the sequence and the ids. The two must
agree on the batch and on the token count ``T``; a mismatch is a shape
contradiction, reported as ``E_CONSTRAINT`` at resolution.

Ties follow ``torch.argmax``: when a row holds its maximum id more than
once, the first such position wins. An all-equal row therefore selects
position 0. Ids are never bounds-checked against the vocabulary here,
because only their ordering matters.

``mode`` exists so that other selection rules can be added later; today
``"argmax"`` is the only choice.

There are no parameters and no state, so train and eval behave
identically. The gather is exact in every compute dtype: values are moved,
never combined. Gradients flow to ``x`` only, as a scatter that leaves
every unselected position at zero; ``ids`` is integer and carries none.
        """
        ...
    @overload
    def gelu(self, x: Symbol, approximate: str = "none", *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Gaussian error linear unit, x * Phi(x).

        Elementwise ``out = x * Phi(x)``, where ``Phi`` is the standard normal
cumulative distribution function.

With ``approximate="none"`` (the default) the exact form is computed:

```text
out = 0.5 * x * (1 + erf(x / sqrt(2)))
```

With ``approximate="tanh"`` the cheaper tanh approximation is used, which
is what the original BERT and GPT-2 implementations shipped:

```text
out = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
```

The two forms agree to roughly 1e-3 in absolute value but are not
interchangeable when loading weights trained against a specific one, so
the choice is recorded in the plan.

The operator is elementwise and shape preserving on ``[B, F]``,
``[B, T, D]`` and ``[B, C, H, W]`` tensors, has no parameters, behaves
identically in train and eval mode, and is computed out of place in the
plan's compute dtype.
        """
        ...
    @overload
    def gelu(self, approximate: str = "none", *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Gaussian error linear unit, x * Phi(x).

        Elementwise ``out = x * Phi(x)``, where ``Phi`` is the standard normal
cumulative distribution function.

With ``approximate="none"`` (the default) the exact form is computed:

```text
out = 0.5 * x * (1 + erf(x / sqrt(2)))
```

With ``approximate="tanh"`` the cheaper tanh approximation is used, which
is what the original BERT and GPT-2 implementations shipped:

```text
out = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
```

The two forms agree to roughly 1e-3 in absolute value but are not
interchangeable when loading weights trained against a specific one, so
the choice is recorded in the plan.

The operator is elementwise and shape preserving on ``[B, F]``,
``[B, T, D]`` and ``[B, C, H, W]`` tensors, has no parameters, behaves
identically in train and eval mode, and is computed out of place in the
plan's compute dtype.
        """
        ...
    @overload
    def global_avg_pool(self, x: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Average each channel over height and width, producing one value per channel.

        Computes ``out[b, c] = mean(x[b, c, :, :])`` on a ``[B, C, H, W]``
input, returning ``[B, C]``: the spatial axes are reduced away rather
than kept as size-1 axes, so the result feeds `linear` directly.

This is `adaptive_avg_pool(1)` followed by `flatten`, written as one
operation because the pattern is the standard head of a convolutional
classifier. There are no parameters and train and eval behave
identically.

Only rank-4 inputs are accepted, which keeps the axis convention
unambiguous; reduce a ``[B, C, L]`` sequence with a `reshape` to
``[B, C, L, 1]`` first, or use `adaptive_avg_pool`.

Shape inference: ``C`` flows in both directions, while ``H`` and ``W``
are *not* inferable backward — every spatial extent produces the same
output — so they must come from the network input or the preceding
operation. The mean is accumulated in the input dtype.
        """
        ...
    @overload
    def global_avg_pool(self, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Average each channel over height and width, producing one value per channel.

        Computes ``out[b, c] = mean(x[b, c, :, :])`` on a ``[B, C, H, W]``
input, returning ``[B, C]``: the spatial axes are reduced away rather
than kept as size-1 axes, so the result feeds `linear` directly.

This is `adaptive_avg_pool(1)` followed by `flatten`, written as one
operation because the pattern is the standard head of a convolutional
classifier. There are no parameters and train and eval behave
identically.

Only rank-4 inputs are accepted, which keeps the axis convention
unambiguous; reduce a ``[B, C, L]`` sequence with a `reshape` to
``[B, C, L, 1]`` first, or use `adaptive_avg_pool`.

Shape inference: ``C`` flows in both directions, while ``H`` and ``W``
are *not* inferable backward — every spatial extent produces the same
output — so they must come from the network input or the preceding
operation. The mean is accumulated in the input dtype.
        """
        ...
    def grid_sample(self, x: Symbol, grid: Symbol, *, mode: str = "bilinear", padding_mode: str = "zeros", align_corners: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Sample an image using a per-example normalized coordinate grid.

        A direct ``torch.nn.functional.grid_sample`` with an explicit grid.

The grid's last axis is (x,y) in normalized [-1,1] coordinates. Image
and grid batches must match. Defaults are bilinear interpolation, zero
padding, and align_corners=False. No parameters or random draws;
train and eval are identical. Gradients flow to image and coordinates
as supported by PyTorch. CUDA backward can be nondeterministic, and
PyTorch's sampler does not support double backward.
        """
        ...
    @overload
    def grn(self, x: Symbol, *, eps: float = 1e-06, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Global Response Normalization (GRN) for ConvNeXt-V2.

        Global Response Normalization (GRN) for ConvNeXt-V2.

Computes spatial L2 norm per channel, normalizes across the channel axis,
and recalibrates features via zero-initialized learned scale and bias:
``Gx = sqrt(sum(x^2, dim=(2, 3)) + eps)``
``Nx = Gx / (mean(Gx, dim=1) + eps)``
``out = gamma * (x * Nx) + beta + x``.
        """
        ...
    @overload
    def grn(self, *, eps: float = 1e-06, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Global Response Normalization (GRN) for ConvNeXt-V2.

        Global Response Normalization (GRN) for ConvNeXt-V2.

Computes spatial L2 norm per channel, normalizes across the channel axis,
and recalibrates features via zero-initialized learned scale and bias:
``Gx = sqrt(sum(x^2, dim=(2, 3)) + eps)``
``Nx = Gx / (mean(Gx, dim=1) + eps)``
``out = gamma * (x * Nx) + beta + x``.
        """
        ...
    @overload
    def group_norm(self, x: Symbol, num_groups: int, *, num_channels: int | None = None, eps: float = 1e-05, affine: bool = True, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Normalize channel groups per example, with learned per-channel affine.

        Splits the channel axis into ``num_groups`` groups and normalizes each
group over its channels and spatial positions using population
statistics. Behavior is identical in train and eval mode. Parameters are
``weight`` and ``bias`` when ``affine`` is true.
        """
        ...
    @overload
    def group_norm(self, num_groups: int, *, num_channels: int | None = None, eps: float = 1e-05, affine: bool = True, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Normalize channel groups per example, with learned per-channel affine.

        Splits the channel axis into ``num_groups`` groups and normalizes each
group over its channels and spatial positions using population
statistics. Behavior is identical in train and eval mode. Parameters are
``weight`` and ``bias`` when ``affine`` is true.
        """
        ...
    @overload
    def haar_dwt(self, x: Symbol, dims: int = 3, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Orthonormal invertible 2D or 3D Haar discrete wavelet transform.

        Parameter-free orthonormal 2D (``dims=2``) or 3D (``dims=3``) Haar
Discrete Wavelet Transform (DWT).

Applies the orthonormal 1D Haar filter bank ``L = (x_even + x_odd) / sqrt(2)``,
``H = (x_even - x_odd) / sqrt(2)`` separably across ``(H, W)`` for
``dims=2`` or ``(T, H, W)`` for ``dims=3``. Subbands are packed along the
channel axis in lexicographic low/high order:

- ``dims=2``: ``[LL, LH, HL, HH]`` of shape ``[B, 4*C, H, W]``.
- ``dims=3``: ``[LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH]`` of shape
  ``[B, 8*C, T, H, W]``.

The transform is strictly orthogonal (Parseval energy preservation
``||haar_dwt(x)||_2^2 == ||x||_2^2``) and exactly inverted by
:class:`HaarIDWT` (``haar_idwt(haar_dwt(x)) == x``). It has no trainable
parameters, identical train and eval behavior, and supports ``fwAD`` and
``torch.compile(fullgraph=True)``.
        """
        ...
    @overload
    def haar_dwt(self, dims: int = 3, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Orthonormal invertible 2D or 3D Haar discrete wavelet transform.

        Parameter-free orthonormal 2D (``dims=2``) or 3D (``dims=3``) Haar
Discrete Wavelet Transform (DWT).

Applies the orthonormal 1D Haar filter bank ``L = (x_even + x_odd) / sqrt(2)``,
``H = (x_even - x_odd) / sqrt(2)`` separably across ``(H, W)`` for
``dims=2`` or ``(T, H, W)`` for ``dims=3``. Subbands are packed along the
channel axis in lexicographic low/high order:

- ``dims=2``: ``[LL, LH, HL, HH]`` of shape ``[B, 4*C, H, W]``.
- ``dims=3``: ``[LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH]`` of shape
  ``[B, 8*C, T, H, W]``.

The transform is strictly orthogonal (Parseval energy preservation
``||haar_dwt(x)||_2^2 == ||x||_2^2``) and exactly inverted by
:class:`HaarIDWT` (``haar_idwt(haar_dwt(x)) == x``). It has no trainable
parameters, identical train and eval behavior, and supports ``fwAD`` and
``torch.compile(fullgraph=True)``.
        """
        ...
    @overload
    def haar_idwt(self, x: Symbol, dims: int = 3, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Orthonormal inverse 2D or 3D Haar discrete wavelet transform.

        Parameter-free orthonormal 2D (``dims=2``) or 3D (``dims=3``) Inverse
Haar Discrete Wavelet Transform (IDWT).

Reconstructs ``[B, C, 2H, 2W]`` from ``[B, 4*C, H, W]`` (``dims=2``) or
``[B, C, 2T, 2H, 2W]`` from ``[B, 8*C, T, H, W]`` (``dims=3``) by applying
the separable 1D inverse Haar transform ``x_even = (L + H) / sqrt(2)``,
``x_odd = (L - H) / sqrt(2)`` in reverse axis order.

Exact inverse of :class:`HaarDWT` satisfying ``haar_idwt(haar_dwt(x)) == x``
and Parseval energy preservation ``||haar_idwt(y)||_2^2 == ||y||_2^2``.
Implemented purely out-of-place for full compatibility with autograd,
``fwAD``, ``torch.compile(fullgraph=True)``, and static export.
        """
        ...
    @overload
    def haar_idwt(self, dims: int = 3, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Orthonormal inverse 2D or 3D Haar discrete wavelet transform.

        Parameter-free orthonormal 2D (``dims=2``) or 3D (``dims=3``) Inverse
Haar Discrete Wavelet Transform (IDWT).

Reconstructs ``[B, C, 2H, 2W]`` from ``[B, 4*C, H, W]`` (``dims=2``) or
``[B, C, 2T, 2H, 2W]`` from ``[B, 8*C, T, H, W]`` (``dims=3``) by applying
the separable 1D inverse Haar transform ``x_even = (L + H) / sqrt(2)``,
``x_odd = (L - H) / sqrt(2)`` in reverse axis order.

Exact inverse of :class:`HaarDWT` satisfying ``haar_idwt(haar_dwt(x)) == x``
and Parseval energy preservation ``||haar_idwt(y)||_2^2 == ||y||_2^2``.
Implemented purely out-of-place for full compatibility with autograd,
``fwAD``, ``torch.compile(fullgraph=True)``, and static export.
        """
        ...
    @overload
    def hadamard(self, x: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Fast normalized orthogonal Walsh-Hadamard transform (H @ x / sqrt(D)) over the last axis.

        Normalized orthogonal Walsh-Hadamard transform ``(H_D / sqrt(D)) @ x``
applied along the last axis ``D`` of rank 2--5 tensors ``x[B, ..., D]``.

``D`` must be a positive power of two (``1, 2, 4, 8, ...``). Computed via
the ``O(D log D)`` Sylvester butterfly recurrence with zero parameters and
zero persistent buffers:

```text
H_1  = [1]
H_2m = [[H_m,  H_m],
        [H_m, -H_m]]
out  = (H_D @ x) / sqrt(D)
```

The transform is symmetric, orthogonal (``||hadamard(x)||_2 == ||x||_2``),
and involutory (``hadamard(hadamard(x)) == x``). Reduced-precision inputs
(``float16`` / ``bfloat16``) accumulate the butterfly stages in ``float32``
before casting back to the input dtype. Strictly tokenwise along every
non-feature axis and safe for ``InferenceCache`` streaming,
``torch.autograd.forward_ad``, ``torch.compile(fullgraph=True)``, and
standalone code generation.
        """
        ...
    @overload
    def hadamard(self, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Fast normalized orthogonal Walsh-Hadamard transform (H @ x / sqrt(D)) over the last axis.

        Normalized orthogonal Walsh-Hadamard transform ``(H_D / sqrt(D)) @ x``
applied along the last axis ``D`` of rank 2--5 tensors ``x[B, ..., D]``.

``D`` must be a positive power of two (``1, 2, 4, 8, ...``). Computed via
the ``O(D log D)`` Sylvester butterfly recurrence with zero parameters and
zero persistent buffers:

```text
H_1  = [1]
H_2m = [[H_m,  H_m],
        [H_m, -H_m]]
out  = (H_D @ x) / sqrt(D)
```

The transform is symmetric, orthogonal (``||hadamard(x)||_2 == ||x||_2``),
and involutory (``hadamard(hadamard(x)) == x``). Reduced-precision inputs
(``float16`` / ``bfloat16``) accumulate the butterfly stages in ``float32``
before casting back to the input dtype. Strictly tokenwise along every
non-feature axis and safe for ``InferenceCache`` streaming,
``torch.autograd.forward_ad``, ``torch.compile(fullgraph=True)``, and
standalone code generation.
        """
        ...
    @overload
    def hardswish(self, x: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Piecewise-linear approximation of swish, x * relu6(x + 3) / 6.

        Elementwise piecewise-linear approximation of `swish = x * sigmoid(x)`:

```
out = 0                    if x <= -3
out = x                    if x >= +3
out = x * (x + 3) / 6      otherwise
```

Equivalently `out = x * relu6(x + 3) / 6`. The hard sigmoid gate needs
only clamping and a multiply, which makes this noticeably cheaper than
`swish` on hardware without a fast `exp`, while tracking it closely. The
function is continuous, its derivative is discontinuous at `x = -3` and
`x = +3`, and negative inputs below -3 are zeroed exactly.

The operation is computed out of place in the activation dtype
(float32, float16, or bfloat16) and preserves any supported shape — rank 2
`[B, F]`, rank 3 `[B, T, D]`, or rank 4 `[B, C, H, W]`. It has no
parameters and behaves identically in train and eval mode.
        """
        ...
    @overload
    def hardswish(self, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Piecewise-linear approximation of swish, x * relu6(x + 3) / 6.

        Elementwise piecewise-linear approximation of `swish = x * sigmoid(x)`:

```
out = 0                    if x <= -3
out = x                    if x >= +3
out = x * (x + 3) / 6      otherwise
```

Equivalently `out = x * relu6(x + 3) / 6`. The hard sigmoid gate needs
only clamping and a multiply, which makes this noticeably cheaper than
`swish` on hardware without a fast `exp`, while tracking it closely. The
function is continuous, its derivative is discontinuous at `x = -3` and
`x = +3`, and negative inputs below -3 are zeroed exactly.

The operation is computed out of place in the activation dtype
(float32, float16, or bfloat16) and preserves any supported shape — rank 2
`[B, F]`, rank 3 `[B, T, D]`, or rank 4 `[B, C, H, W]`. It has no
parameters and behaves identically in train and eval mode.
        """
        ...
    @overload
    def hopfield(self, x: Symbol, patterns: int, *, beta: float = 1.0, steps: int = 1, normalize: bool = True, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Retrieve learned patterns by iterating the modern Hopfield update on the last axis.

        A modern (continuous) Hopfield layer, following Ramsauer et al.,
*Hopfield Networks is All You Need* (2020).

The layer owns a learned memory matrix ``stored`` of shape
``[patterns, D]`` whose rows are the stored patterns ``X``. For a query
``xi`` of width ``D`` it minimizes the energy

```text
E(xi) = -lse(beta, X xi) + 0.5 * xi.T @ xi + log(patterns)/beta + 0.5 * M**2
```

where ``lse`` is the log-sum-exp over the stored patterns and ``M`` is the
largest pattern norm. The concave-convex procedure gives the update that
this layer applies, repeated ``steps`` times:

```text
xi <- X.T @ softmax(beta * X @ xi)
```

Written as a batch of rows, ``xi <- softmax(beta * xi @ stored.T) @
stored``. A single update is exactly dot-product attention with the query
``xi``, the stored patterns as both keys and values, and ``beta`` in place
of the ``1/sqrt(d)`` scale: this layer is attention whose keys and values
are parameters rather than activations. Iterating the update is the
associative-memory reading of the same equation, and the fixed points are
the stored patterns (or, at small ``beta``, their metastable averages).

Retrieval behavior follows ``beta``. With ``beta`` large and the patterns
well separated, a query near a stored pattern makes one softmax weight
dominate, so the output is that pattern and further steps do not move it.
With ``beta`` small the softmax is flat and the output tends toward the
mean of the stored patterns; intermediate values retrieve averages of the
patterns a query is close to. Because the energy decreases monotonically
the iteration converges, in practice within a handful of updates, so
``steps > 1`` mainly sharpens retrieval rather than changing its nature.

Axis convention: the layer acts on the last axis of ``[B, D]`` or
``[B, T, D]`` inputs, so every position of a sequence queries the same
memory independently. Image tensors are rejected; flatten or reshape
first. The output has the shape of the input.

When ``normalize`` is true the query is layer-normalized over the last
axis, without a learned affine and with ``eps = 1e-5``, before the first
update only; later updates consume the previous retrieval unchanged. The
normalization keeps ``beta * X @ xi`` in a usable range when the incoming
activations have drifted in scale.

The only parameter is ``stored``, initialized from ``normal(0, 1/sqrt(D))``
so that initial scores have unit scale. Behavior is identical in train and
eval mode; there are no buffers and no running statistics. Everything is
computed in the input dtype, except that the layer normalization follows
``torch.nn.functional.layer_norm``, which accumulates its statistics in
float32 for float16 and bfloat16 inputs.
        """
        ...
    @overload
    def hopfield(self, patterns: int, *, beta: float = 1.0, steps: int = 1, normalize: bool = True, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Retrieve learned patterns by iterating the modern Hopfield update on the last axis.

        A modern (continuous) Hopfield layer, following Ramsauer et al.,
*Hopfield Networks is All You Need* (2020).

The layer owns a learned memory matrix ``stored`` of shape
``[patterns, D]`` whose rows are the stored patterns ``X``. For a query
``xi`` of width ``D`` it minimizes the energy

```text
E(xi) = -lse(beta, X xi) + 0.5 * xi.T @ xi + log(patterns)/beta + 0.5 * M**2
```

where ``lse`` is the log-sum-exp over the stored patterns and ``M`` is the
largest pattern norm. The concave-convex procedure gives the update that
this layer applies, repeated ``steps`` times:

```text
xi <- X.T @ softmax(beta * X @ xi)
```

Written as a batch of rows, ``xi <- softmax(beta * xi @ stored.T) @
stored``. A single update is exactly dot-product attention with the query
``xi``, the stored patterns as both keys and values, and ``beta`` in place
of the ``1/sqrt(d)`` scale: this layer is attention whose keys and values
are parameters rather than activations. Iterating the update is the
associative-memory reading of the same equation, and the fixed points are
the stored patterns (or, at small ``beta``, their metastable averages).

Retrieval behavior follows ``beta``. With ``beta`` large and the patterns
well separated, a query near a stored pattern makes one softmax weight
dominate, so the output is that pattern and further steps do not move it.
With ``beta`` small the softmax is flat and the output tends toward the
mean of the stored patterns; intermediate values retrieve averages of the
patterns a query is close to. Because the energy decreases monotonically
the iteration converges, in practice within a handful of updates, so
``steps > 1`` mainly sharpens retrieval rather than changing its nature.

Axis convention: the layer acts on the last axis of ``[B, D]`` or
``[B, T, D]`` inputs, so every position of a sequence queries the same
memory independently. Image tensors are rejected; flatten or reshape
first. The output has the shape of the input.

When ``normalize`` is true the query is layer-normalized over the last
axis, without a learned affine and with ``eps = 1e-5``, before the first
update only; later updates consume the previous retrieval unchanged. The
normalization keeps ``beta * X @ xi`` in a usable range when the incoming
activations have drifted in scale.

The only parameter is ``stored``, initialized from ``normal(0, 1/sqrt(D))``
so that initial scores have unit scale. Behavior is identical in train and
eval mode; there are no buffers and no running statistics. Everything is
computed in the input dtype, except that the layer normalization follows
``torch.nn.functional.layer_norm``, which accumulates its statistics in
float32 for float16 and bfloat16 inputs.
        """
        ...
    @overload
    def identity(self, x: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Pass the tensor through unchanged, as a named node.

        Returns `x` unchanged: `out = x`, the same tensor object, with no copy,
no parameters, and no effect on the autograd graph beyond passing the
gradient straight through.

It exists so a configuration can name a point in the graph — `h =
identity(name="hidden")` gives a branch or a later `add` something to refer
to — and so a slot in a chain can be filled without changing the
computation, for instance when a normalization or activation is being
ablated. Shape, dtype, and device are preserved exactly for any supported
rank: rank 2 `[B, F]`, rank 3 `[B, T, D]`, or rank 4 `[B, C, H, W]`.
Because the shape relation is the identity, it is fully transparent to
resolution in both directions. Behavior is identical in train and eval
mode.
        """
        ...
    @overload
    def identity(self, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Pass the tensor through unchanged, as a named node.

        Returns `x` unchanged: `out = x`, the same tensor object, with no copy,
no parameters, and no effect on the autograd graph beyond passing the
gradient straight through.

It exists so a configuration can name a point in the graph — `h =
identity(name="hidden")` gives a branch or a later `add` something to refer
to — and so a slot in a chain can be filled without changing the
computation, for instance when a normalization or activation is being
ablated. Shape, dtype, and device are preserved exactly for any supported
rank: rank 2 `[B, F]`, rank 3 `[B, T, D]`, or rank 4 `[B, C, H, W]`.
Because the shape relation is the identity, it is fully transparent to
resolution in both directions. Behavior is identical in train and eval
mode.
        """
        ...
    @overload
    def instance_norm(self, x: Symbol, *, eps: float = 1e-05, affine: bool = False, num_features: int | None = None, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Normalize every channel of every example over its own spatial positions.

        Normalizes each channel of each example independently over its spatial
positions, with no interaction between examples:

```text
out[b, c] = weight[c] * (x[b, c] - mean(x[b, c])) / sqrt(var(x[b, c]) + eps) + bias[c]
```

Supported shapes are `[B, C, L]`, `[B, C, H, W]` and `[B, C, D, H, W]`.
The resolved rank selects the equivalent of `nn.InstanceNorm1d`,
`nn.InstanceNorm2d` or `nn.InstanceNorm3d`. When there is only one
spatial position, the normalized value is zero before the affine step.

There are no running statistics (`track_running_stats` is always false),
so train and eval mode behave identically and the layer is deterministic
per example. Parameters are `weight` and `bias` when `affine` is true, one
value per channel; with the default `affine=False` the layer has no
parameters and no buffers at all.

Statistics are computed in the plan's compute dtype. A constant channel
normalizes to zero, up to `eps`.
        """
        ...
    @overload
    def instance_norm(self, *, eps: float = 1e-05, affine: bool = False, num_features: int | None = None, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Normalize every channel of every example over its own spatial positions.

        Normalizes each channel of each example independently over its spatial
positions, with no interaction between examples:

```text
out[b, c] = weight[c] * (x[b, c] - mean(x[b, c])) / sqrt(var(x[b, c]) + eps) + bias[c]
```

Supported shapes are `[B, C, L]`, `[B, C, H, W]` and `[B, C, D, H, W]`.
The resolved rank selects the equivalent of `nn.InstanceNorm1d`,
`nn.InstanceNorm2d` or `nn.InstanceNorm3d`. When there is only one
spatial position, the normalized value is zero before the affine step.

There are no running statistics (`track_running_stats` is always false),
so train and eval mode behave identically and the layer is deterministic
per example. Parameters are `weight` and `bias` when `affine` is true, one
value per channel; with the default `affine=False` the layer has no
parameters and no buffers at all.

Statistics are computed in the plan's compute dtype. A constant channel
normalizes to zero, up to `eps`.
        """
        ...
    def int_remap(self, ids: Symbol, vocab_size: int, target_size: int, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Remap integer token IDs through a deterministic non-trainable lookup table.

        Deterministic integer vocabulary remapping / canonicalization lookup
``out = table[ids]`` (for example tokenizer compression ``P: V -> V'`` in
DeepSeek Engram, arXiv:2601.07372).

Accepts ``int64`` tensors of rank 2, 3, or 4 with entries in
``[0, vocab_size)`` and returns an ``int64`` tensor of identical shape with
entries in ``[0, target_size)``.

The mapping is stored in a persistent, non-trainable ``int64`` buffer
``table`` of shape ``[vocab_size]``, deterministically initialized to
``arange(vocab_size) % target_size``. Callers can install any custom
tokenizer canonicalization table via ``module.set_table(mapping)`` or
standard ``load_state_dict()``. The operator has zero trainable
parameters, behaves identically in train and eval mode, and is tokenwise
streaming-safe under ``InferenceCache``.
        """
        ...
    def irfft(self, real: Symbol, imag: Symbol, sizes: int | Sequence[int], dims: int | Sequence[int] = (-1,), *, norm: str = "ortho", name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Inverse real-valued N-D Fast Fourier Transform from split (real, imag) tensors with automatic low-mode zero-padding.

        Inverse real-valued N-dimensional Fast Fourier Transform (`torch.fft.irfftn`)
operating on split real-valued ``(real, imag)`` tensors, exact spectral
inverse/adjoint of ``rfft``.

Supports ranks 2 through 5 and arbitrary non-batch axes ``dims``. Before
invoking ``torch.fft.irfftn(torch.complex(real, imag), s=sizes, dim=dims, norm=norm)``,
any axis whose input extent ``m`` is smaller than the full ``rfftn``
spectrum size (``sizes[j]`` for ``j < K - 1`` or ``sizes[-1] // 2 + 1`` for
``j == K - 1``) is zero-padded cleanly back to the full spectrum using the
exact inverse of ``rfft``'s truncation layout:

- Final axis ``dims[-1]``: appends ``(sizes[-1] // 2 + 1) - m`` zeros on the
  right.
- Preceding axes ``dims[j]`` (``j < K - 1``): splits ``m`` into
  ``pos = (m + 1) // 2`` positive modes ``[:pos]`` and ``neg = m // 2``
  negative modes ``[pos:]``, inserting ``sizes[j] - m`` zeros in between so
  negative frequencies land at ``[-neg:]``.

When paired with untruncated ``rfft(..., dims=dims, norm=norm)`` and
matching ``sizes``, ``irfft(rfft(x)) == x`` to floating-point precision.
Reduced-precision inputs (``float16`` / ``bfloat16``) are promoted internally
to ``float32`` before ``torch.fft.irfftn`` and cast back to ``real.dtype``.
Zero parameters, stateless, and compatible with reverse-mode autograd,
forward-mode AD (``fwAD``), ``torch.compile``, ``prepare_for_export``, and
standalone PyTorch export.
        """
        ...
    def joint_attention(self, x: Symbol, context: Symbol, heads: int, *, head_dim: int = 0, qk_norm: str = "none", bias: bool = True, dropout: float = 0.0, eps: float = 1e-06, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> tuple[Symbol, ...]:
        """Dual-stream MMDiT joint self-attention across image and context streams.

        Dual-stream Joint Attention (MMDiT / Flux) operator.
        """
        ...
    @overload
    def l2_norm(self, x: Symbol, dim: int = -1, *, eps: float = 1e-06, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Parameter-free L2 normalization along a specified axis.

        Normalize vectors along a specified dimension to unit L2 norm.

Applies parameter-free L2 normalization:
``out = x / max(norm(x, 2, dim), eps)``.
        """
        ...
    @overload
    def l2_norm(self, dim: int = -1, *, eps: float = 1e-06, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Parameter-free L2 normalization along a specified axis.

        Normalize vectors along a specified dimension to unit L2 norm.

Applies parameter-free L2 normalization:
``out = x / max(norm(x, 2, dim), eps)``.
        """
        ...
    @overload
    def latent_attention(self, x: Symbol, heads: int, kv_lora_rank: int, *, q_lora_rank: int = 0, qk_nope_head_dim: int = 0, qk_rope_head_dim: int = 0, v_head_dim: int = 0, causal: bool = True, rope_theta: float = 10000.0, rope_scaling: str = "none", rope_scale: float = 1.0, spatial_shape: int | tuple[int, int] = (0, 0), bias: bool = False, softmax_scale: float = 0.0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Multi-Head Latent Attention (MLA) with compressed KV cache and decoupled RoPE.

        Multi-Head Latent Attention (MLA) with low-rank KV compression and decoupled RoPE.

Introduced in DeepSeek-V2/V3 and Kimi Linear, MLA down-projects keys and
values into a shared latent vector ``c_kv = RMSNorm(W_DKV x)`` of rank
``kv_lora_rank``, which is up-projected into non-positional content keys
and values. A separate decoupled RoPE key vector ``k_rope`` is shared
across all query heads when ``qk_rope_head_dim > 0``, while setting
``qk_rope_head_dim = 0`` activates position-free NoPE mode.
        """
        ...
    @overload
    def latent_attention(self, heads: int, kv_lora_rank: int, *, q_lora_rank: int = 0, qk_nope_head_dim: int = 0, qk_rope_head_dim: int = 0, v_head_dim: int = 0, causal: bool = True, rope_theta: float = 10000.0, rope_scaling: str = "none", rope_scale: float = 1.0, spatial_shape: int | tuple[int, int] = (0, 0), bias: bool = False, softmax_scale: float = 0.0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Multi-Head Latent Attention (MLA) with compressed KV cache and decoupled RoPE.

        Multi-Head Latent Attention (MLA) with low-rank KV compression and decoupled RoPE.

Introduced in DeepSeek-V2/V3 and Kimi Linear, MLA down-projects keys and
values into a shared latent vector ``c_kv = RMSNorm(W_DKV x)`` of rank
``kv_lora_rank``, which is up-projected into non-positional content keys
and values. A separate decoupled RoPE key vector ``k_rope`` is shared
across all query heads when ``qk_rope_head_dim > 0``, while setting
``qk_rope_head_dim = 0`` activates position-free NoPE mode.
        """
        ...
    @overload
    def layer_norm(self, x: Symbol, *, eps: float = 1e-05, affine: bool = True, bias: bool = True, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Normalize the last axis of every position with a learned scale and bias.

        Normalizes each row of the last axis ``D`` to zero mean and unit
variance, then applies a learned per-feature affine:

```text
mean = mean(x, dim=-1)
var  = mean((x - mean)^2, dim=-1)            # biased: divided by D
out  = (x - mean) / sqrt(var + eps) * weight + bias
```

The statistics are taken over the last axis only, so a ``[B, D]`` input
normalizes each example and a ``[B, T, D]`` sequence normalizes each
position independently. Rank-4 ``[B, C, H, W]`` tensors satisfy the shape
relation but would be normalized over ``W`` alone, which is almost never
what is wanted; reach for `group_norm` on images. The examples below
therefore cover only ranks 2 and 3.

Parameters are ``weight`` (initialized to ones) and, when ``bias`` is
true, ``bias`` (initialized to zeros), both of shape ``[D]``, and exist
only when ``affine`` is true. There are no running statistics, so train
and eval behave identically. The computation runs in the plan's compute
dtype.
        """
        ...
    @overload
    def layer_norm(self, *, eps: float = 1e-05, affine: bool = True, bias: bool = True, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Normalize the last axis of every position with a learned scale and bias.

        Normalizes each row of the last axis ``D`` to zero mean and unit
variance, then applies a learned per-feature affine:

```text
mean = mean(x, dim=-1)
var  = mean((x - mean)^2, dim=-1)            # biased: divided by D
out  = (x - mean) / sqrt(var + eps) * weight + bias
```

The statistics are taken over the last axis only, so a ``[B, D]`` input
normalizes each example and a ``[B, T, D]`` sequence normalizes each
position independently. Rank-4 ``[B, C, H, W]`` tensors satisfy the shape
relation but would be normalized over ``W`` alone, which is almost never
what is wanted; reach for `group_norm` on images. The examples below
therefore cover only ranks 2 and 3.

Parameters are ``weight`` (initialized to ones) and, when ``bias`` is
true, ``bias`` (initialized to zeros), both of shape ``[D]``, and exist
only when ``affine`` is true. There are no running statistics, so train
and eval behave identically. The computation runs in the plan's compute
dtype.
        """
        ...
    @overload
    def leaky_relu(self, x: Symbol, negative_slope: float = 0.01, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """ReLU with a small slope for negative inputs.

        ``out = x if x >= 0 else negative_slope * x``, computed out of place.
        """
        ...
    @overload
    def leaky_relu(self, negative_slope: float = 0.01, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """ReLU with a small slope for negative inputs.

        ``out = x if x >= 0 else negative_slope * x``, computed out of place.
        """
        ...
    @overload
    def learned_scale(self, x: Symbol, *, per_channel: bool = False, init_value: float = 0.0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Multiply a tensor by a learned scalar or per-channel gain.

        ``out = gamma * x`` where ``gamma`` is a single learned scalar shared by
every element of the tensor:

```text
out[i, ...] = gamma * x[i, ...]
```

With ``per_channel=True``, the resolved input shape determines the gain:
``[1, C]`` or ``[1, 1, C]`` for feature-last vectors and sequences, and
``[1, C, 1, 1]`` or ``[1, C, 1, 1, 1]`` for channel-first spatial tensors.

The parameter is named ``gamma`` and defaults to shape ``[1]``. It is the
target of construction overrides by that exact name:
``learned_scale(init={"gamma": 1.0})`` sets it and
``learned_scale(trainable={"gamma": False})`` freezes it. ``init_value``
gives the value the constructor starts from when no initialization
override applies; it is a float and does not take part in shape inference.

The default ``init_value=0.0`` is the Self-Attention GAN convention (Zhang
et al. 2018): the layer starts as a zero map, so a residual
``add(learned_scale(branch), saved)`` begins exactly as the identity and
the network learns how much of the branch to admit. Note that a gamma of
zero also zeroes the gradient flowing back through ``x``; the branch
parameters start learning through ``gamma`` itself, whose gradient is the
inner product of the branch output with the incoming gradient.

Rank, shape, and dtype are preserved, there are no buffers, and train and
eval behave identically. Use ``scale`` instead for a fixed constant that is
not learned.
        """
        ...
    @overload
    def learned_scale(self, *, per_channel: bool = False, init_value: float = 0.0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Multiply a tensor by a learned scalar or per-channel gain.

        ``out = gamma * x`` where ``gamma`` is a single learned scalar shared by
every element of the tensor:

```text
out[i, ...] = gamma * x[i, ...]
```

With ``per_channel=True``, the resolved input shape determines the gain:
``[1, C]`` or ``[1, 1, C]`` for feature-last vectors and sequences, and
``[1, C, 1, 1]`` or ``[1, C, 1, 1, 1]`` for channel-first spatial tensors.

The parameter is named ``gamma`` and defaults to shape ``[1]``. It is the
target of construction overrides by that exact name:
``learned_scale(init={"gamma": 1.0})`` sets it and
``learned_scale(trainable={"gamma": False})`` freezes it. ``init_value``
gives the value the constructor starts from when no initialization
override applies; it is a float and does not take part in shape inference.

The default ``init_value=0.0`` is the Self-Attention GAN convention (Zhang
et al. 2018): the layer starts as a zero map, so a residual
``add(learned_scale(branch), saved)`` begins exactly as the identity and
the network learns how much of the branch to admit. Note that a gamma of
zero also zeroes the gradient flowing back through ``x``; the branch
parameters start learning through ``gamma`` itself, whose gradient is the
inner product of the branch output with the incoming gradient.

Rank, shape, and dtype are preserved, there are no buffers, and train and
eval behave identically. Use ``scale`` instead for a fixed constant that is
not learned.
        """
        ...
    @overload
    def linear(self, x: Symbol, out_features: int | None = None, *, in_features: int | None = None, bias: bool = True, spectral_norm: bool = False, equalized: bool = False, weight_norm: str = "none", weight_quant: str = "none", allow_nd: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Fully connected layer: a learned affine map on the last axis.

        Computes ``out = x @ weight.T + bias`` with ``weight`` of shape
``[out_features, in_features]``, applied to the last axis of ``[B, D]``
or ``[B, T, D]`` inputs (or ranks 2--5 when ``allow_nd=True``). No
activation is applied; add one explicitly. Parameters are ``weight`` and,
when enabled, ``bias``.

## Weight quantization (QAT STE)

``weight_quant`` enables quantization-aware training with Straight-Through
Estimator gradients on the stored full-precision master ``weight``:

- ``"ternary_absmean"`` (**BitNet b1.58 2B4T**, arXiv:2504.12285): scales by
  ``gamma = mean(|W|).clamp(min=1e-5)`` and quantizes to
  ``round(clamp(W / gamma, -1, 1)) * gamma`` in ``{-gamma, 0, +gamma}``.
- ``"int8_absmax"`` / ``"int4_absmax"``: per-output-channel symmetric
  absmax quantization with ``Q_max = 127`` (int8) or ``Q_max = 7`` (int4).

Cannot combine with ``spectral_norm=True``, ``equalized=True``, or
``weight_norm != "none"``. ``prepare_for_export(fold_weights=True)`` folds
the quantized ``effective_weight()`` into a plain ``nn.Linear``.

## Higher-rank inputs

``allow_nd=True`` relaxes the rank guard from ``{2, 3}`` to ranks ``2--5``
``[B, ..., in_features] -> [B, ..., out_features]`` (useful for trailing
projections on 4D/5D tensors such as ``[B, H, W, D]`` or ``[B, T, H, W, D]``).
When ``False`` (default), rank-4 NCHW feature maps are rejected so accidental
missing flattens fail early.

## Equalized learning rate

``equalized=True`` initializes raw weights from N(0,1) and biases at zero.
Every forward uses ``weight / sqrt(in_features)``; bias remains unscaled.
Gain and learning-rate multiplier are both one; activations remain separate.
Parameter names and shapes are unchanged, but checkpoints and ``init=``
contain raw weights. Loading ordinary linear weights directly therefore
changes their effective scale. This option cannot combine with spectral norm
or ``weight_norm``.

## Hyperspherical weight normalization

``weight_norm="l2_in"`` normalizes every row of ``weight[out, in]`` along
``dim=1`` (unit vectors in input space), and ``weight_norm="l2_out"``
normalizes every column along ``dim=0`` (unit vectors in output space), via
``F.normalize(weight, p=2, dim=..., eps=1e-12)`` at forward time (accumulated
in ``float32`` for ``float16``/``bfloat16`` stability). Parameter names and
shapes remain unchanged (``weight`` and optional ``bias``), preserving weight
tying, optimizer independence, ``torch.autograd.forward_ad``, and
``torch.compile(fullgraph=True)``. Cannot combine with ``spectral_norm=True``
or ``equalized=True``.

## Spectral normalization

With ``spectral_norm=True`` the weight is reparametrized as ``weight /
sigma(weight)``, where ``sigma`` is the largest singular value estimated
by one power iteration per forward pass
(``torch.nn.utils.parametrizations.spectral_norm``). Each layer is then
1-Lipschitz, which is the standard constraint for a GAN discriminator.

The parametrization renames the registered state: the learned tensor
becomes ``parametrizations.weight.original`` and ``weight`` turns into a
computed attribute, with persistent buffers
``parametrizations.weight.0._u`` and ``parametrizations.weight.0._v``
holding the power-iteration vectors. ``init`` and ``trainable``
overrides must therefore target ``parametrizations.weight.original``
instead of ``weight``; ``bias`` is unaffected. The power iteration
refreshes the buffers in training mode only, so evaluation is a pure
function of the stored state.
        """
        ...
    @overload
    def linear(self, out_features: int | None = None, *, in_features: int | None = None, bias: bool = True, spectral_norm: bool = False, equalized: bool = False, weight_norm: str = "none", weight_quant: str = "none", allow_nd: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Fully connected layer: a learned affine map on the last axis.

        Computes ``out = x @ weight.T + bias`` with ``weight`` of shape
``[out_features, in_features]``, applied to the last axis of ``[B, D]``
or ``[B, T, D]`` inputs (or ranks 2--5 when ``allow_nd=True``). No
activation is applied; add one explicitly. Parameters are ``weight`` and,
when enabled, ``bias``.

## Weight quantization (QAT STE)

``weight_quant`` enables quantization-aware training with Straight-Through
Estimator gradients on the stored full-precision master ``weight``:

- ``"ternary_absmean"`` (**BitNet b1.58 2B4T**, arXiv:2504.12285): scales by
  ``gamma = mean(|W|).clamp(min=1e-5)`` and quantizes to
  ``round(clamp(W / gamma, -1, 1)) * gamma`` in ``{-gamma, 0, +gamma}``.
- ``"int8_absmax"`` / ``"int4_absmax"``: per-output-channel symmetric
  absmax quantization with ``Q_max = 127`` (int8) or ``Q_max = 7`` (int4).

Cannot combine with ``spectral_norm=True``, ``equalized=True``, or
``weight_norm != "none"``. ``prepare_for_export(fold_weights=True)`` folds
the quantized ``effective_weight()`` into a plain ``nn.Linear``.

## Higher-rank inputs

``allow_nd=True`` relaxes the rank guard from ``{2, 3}`` to ranks ``2--5``
``[B, ..., in_features] -> [B, ..., out_features]`` (useful for trailing
projections on 4D/5D tensors such as ``[B, H, W, D]`` or ``[B, T, H, W, D]``).
When ``False`` (default), rank-4 NCHW feature maps are rejected so accidental
missing flattens fail early.

## Equalized learning rate

``equalized=True`` initializes raw weights from N(0,1) and biases at zero.
Every forward uses ``weight / sqrt(in_features)``; bias remains unscaled.
Gain and learning-rate multiplier are both one; activations remain separate.
Parameter names and shapes are unchanged, but checkpoints and ``init=``
contain raw weights. Loading ordinary linear weights directly therefore
changes their effective scale. This option cannot combine with spectral norm
or ``weight_norm``.

## Hyperspherical weight normalization

``weight_norm="l2_in"`` normalizes every row of ``weight[out, in]`` along
``dim=1`` (unit vectors in input space), and ``weight_norm="l2_out"``
normalizes every column along ``dim=0`` (unit vectors in output space), via
``F.normalize(weight, p=2, dim=..., eps=1e-12)`` at forward time (accumulated
in ``float32`` for ``float16``/``bfloat16`` stability). Parameter names and
shapes remain unchanged (``weight`` and optional ``bias``), preserving weight
tying, optimizer independence, ``torch.autograd.forward_ad``, and
``torch.compile(fullgraph=True)``. Cannot combine with ``spectral_norm=True``
or ``equalized=True``.

## Spectral normalization

With ``spectral_norm=True`` the weight is reparametrized as ``weight /
sigma(weight)``, where ``sigma`` is the largest singular value estimated
by one power iteration per forward pass
(``torch.nn.utils.parametrizations.spectral_norm``). Each layer is then
1-Lipschitz, which is the standard constraint for a GAN discriminator.

The parametrization renames the registered state: the learned tensor
becomes ``parametrizations.weight.original`` and ``weight`` turns into a
computed attribute, with persistent buffers
``parametrizations.weight.0._u`` and ``parametrizations.weight.0._v``
holding the power-iteration vectors. ``init`` and ``trainable``
overrides must therefore target ``parametrizations.weight.original``
instead of ``weight``; ``bias`` is unaffected. The power iteration
refreshes the buffers in training mode only, so evaluation is a pure
function of the stored state.
        """
        ...
    @overload
    def linear_attention(self, x: Symbol, heads: int, *, kv_heads: int = 0, head_dim: int = 0, feature_map: str = "relu", causal: bool = False, qkv_bias: bool = False, out_bias: bool = True, eps: float = 1e-06, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Associative O(N) kernelized linear self-attention over a [B, T, D] sequence.

        Associative O(N) kernelized linear self-attention on ``[B, T, D]`` sequences.

Applies a kernel feature map ``phi`` to queries and keys and evaluates the
associative contraction in float32 (or float64 for float64 inputs) for
fp16/bf16 numerical stability:

```text
# Non-causal (exact SANA when feature_map="relu"):
S     = phi(K)^T @ V                        # [B, kv_heads, head_dim, head_dim]
z     = sum_j phi(K_j)                      # [B, kv_heads, head_dim]
out_i = (phi(Q_i) @ S) / denom(phi(Q_i) . z, eps)

# Causal prefix sums (chunkwise parallel forward, O(1) recurrent step with InferenceCache):
S_t   = sum_{j <= t} phi(K_j)^T V_j
z_t   = sum_{j <= t} phi(K_j)
out_t = (phi(Q_t) @ S_t) / denom(phi(Q_t) . z_t, eps)
```

For non-negative maps (``"relu"`` and ``"elu_plus_one"``), ``denom(d, eps) = d + eps``.
For signed ``"silu"``, ``denom(d, eps) = max(|d|, 1) + eps`` prevents pole instabilities
and near-zero cancellation spikes when positive and negative kernel terms cancel.

Submodules are ``q_proj``, ``k_proj``, ``v_proj``, and ``o_proj`` (``nn.Linear``).
When ``causal=True``, ``_supports_inference_cache`` is enabled and ``InferenceCache``
stores constant-size running ``S[B, kv_heads, head_dim, head_dim]`` and
``z[B, kv_heads, head_dim]`` tensors in accumulation precision.
        """
        ...
    @overload
    def linear_attention(self, heads: int, *, kv_heads: int = 0, head_dim: int = 0, feature_map: str = "relu", causal: bool = False, qkv_bias: bool = False, out_bias: bool = True, eps: float = 1e-06, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Associative O(N) kernelized linear self-attention over a [B, T, D] sequence.

        Associative O(N) kernelized linear self-attention on ``[B, T, D]`` sequences.

Applies a kernel feature map ``phi`` to queries and keys and evaluates the
associative contraction in float32 (or float64 for float64 inputs) for
fp16/bf16 numerical stability:

```text
# Non-causal (exact SANA when feature_map="relu"):
S     = phi(K)^T @ V                        # [B, kv_heads, head_dim, head_dim]
z     = sum_j phi(K_j)                      # [B, kv_heads, head_dim]
out_i = (phi(Q_i) @ S) / denom(phi(Q_i) . z, eps)

# Causal prefix sums (chunkwise parallel forward, O(1) recurrent step with InferenceCache):
S_t   = sum_{j <= t} phi(K_j)^T V_j
z_t   = sum_{j <= t} phi(K_j)
out_t = (phi(Q_t) @ S_t) / denom(phi(Q_t) . z_t, eps)
```

For non-negative maps (``"relu"`` and ``"elu_plus_one"``), ``denom(d, eps) = d + eps``.
For signed ``"silu"``, ``denom(d, eps) = max(|d|, 1) + eps`` prevents pole instabilities
and near-zero cancellation spikes when positive and negative kernel terms cancel.

Submodules are ``q_proj``, ``k_proj``, ``v_proj``, and ``o_proj`` (``nn.Linear``).
When ``causal=True``, ``_supports_inference_cache`` is enabled and ``InferenceCache``
stores constant-size running ``S[B, kv_heads, head_dim, head_dim]`` and
``z[B, kv_heads, head_dim]`` tensors in accumulation precision.
        """
        ...
    @overload
    def log(self, x: Symbol, *, mode: str = "log", name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Elementwise natural logarithm: ln(x) or numerically stable ln(1 + x).

        Elementwise natural logarithm ``ln(x)`` (``mode="log"``) or ``ln(1 + x)``
(``mode="log1p"``).

On all normal in-domain values (``x >= finfo(dtype).tiny`` for ``"log"`` and
``x >= -1 + finfo(dtype).eps`` for ``"log1p"``), the output and derivatives
are bit-for-bit identical to ``torch.log(x)`` and ``torch.log1p(x)``. Inputs
below the domain boundary are clamped to the smallest normal representable
floor so out-of-domain elements stay finite with zero gradient.

Shape-, rank-, and dtype-preserving with no parameters and identical train
and eval behavior. Supports ranks 2 through 5, ``fwAD``, and tokenwise
incremental streaming.
        """
        ...
    @overload
    def log(self, *, mode: str = "log", name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Elementwise natural logarithm: ln(x) or numerically stable ln(1 + x).

        Elementwise natural logarithm ``ln(x)`` (``mode="log"``) or ``ln(1 + x)``
(``mode="log1p"``).

On all normal in-domain values (``x >= finfo(dtype).tiny`` for ``"log"`` and
``x >= -1 + finfo(dtype).eps`` for ``"log1p"``), the output and derivatives
are bit-for-bit identical to ``torch.log(x)`` and ``torch.log1p(x)``. Inputs
below the domain boundary are clamped to the smallest normal representable
floor so out-of-domain elements stay finite with zero gradient.

Shape-, rank-, and dtype-preserving with no parameters and identical train
and eval behavior. Supports ranks 2 through 5, ``fwAD``, and tokenwise
incremental streaming.
        """
        ...
    def log_linear_scan(self, q: Symbol, k: Symbol, v: Symbol, lam: Symbol, heads: int, *, log_decay: Symbol | None = None, head_dim: int = 0, v_head_dim: int = 0, max_levels: int = 0, normalize: bool = False, eps: float = 1e-06, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Log-Linear Attention (arXiv:2506.04761) causal Fenwick-tree multi-scale linear scan.

        Composable Log-Linear Attention scan (arXiv:2506.04761) on pre-projected
``q[B, T, H*D_k]``, ``k[B, T, H*D_k]``, ``v[B, T, H*D_v]``, per-level scale
weights ``lam[B, T, H*L]``, and optional causal log-decay
``log_decay[B, T, H]``.

Decomposes the causal prefix ``[0..t]`` into disjoint power-of-two Fenwick
tree dyadic buckets at hierarchical scales ``ell = 0 .. L-1``:

```text
ell(t, t) = 0
ell(t, s) = min(msb(t ^ s), L - 1)   for 0 <= s < t
o_{t, h}  = sum_{s <= t} lam_{t, h, ell(t, s)} * exp(sum_{tau = s+1}^{t} g_{tau, h}) * (q_{t, h}^T k_{s, h}) v_{s, h}
```

- **Training / parallel forward**: evaluates the hierarchical HODLR / Fenwick
  decomposition in exact ``O(B H T min(L, ceil(log2 T)) D_k D_v)`` batched
  matrix multiplications with zero ``O(T^2)`` attention materialization and
  subtraction-free cumulative log-decay (clamped to ``<= 0`` so causal
  decay weights stay in ``(0, 1]``; exact identity on non-positive log-decay
  gates) for overflow-free gradients even under extreme negative decay rates.
- **Incremental decoding (`InferenceCache`)**: maintains at most ``L`` active
  Fenwick summary buckets ``S[B, H, L, D_k, D_v]`` (plus ``Z[B, H, L, D_k]``
  when ``normalize=True``) in float32/float64, updating via binary-counter
  carry merges in ``O(L D_k D_v) = O(D_k D_v log T)`` time and memory per step
  while matching full-sequence execution bit-for-bit across arbitrary chunk
  splits and sequence lengths (including extrapolation past ``2^L``).
        """
        ...
    @overload
    def mamba2(self, x: Symbol, d_model: int | None = None, *, d_state: int = 64, d_conv: int = 4, expand: int = 2, heads: int = 8, head_dim: int = 64, chunk_size: int = 64, bias: bool = False, conv_bias: bool = True, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """State Space Duality (SSD) block from Mamba-2.

        Mamba-2 State Space Duality (SSD) layer.
        """
        ...
    @overload
    def mamba2(self, d_model: int | None = None, *, d_state: int = 64, d_conv: int = 4, expand: int = 2, heads: int = 8, head_dim: int = 64, chunk_size: int = 64, bias: bool = False, conv_bias: bool = True, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """State Space Duality (SSD) block from Mamba-2.

        Mamba-2 State Space Duality (SSD) layer.
        """
        ...
    @overload
    def mamba3(self, x: Symbol, d_model: int | None = None, *, d_state: int = 16, expand: int = 2, heads: int = 4, head_dim: int = 0, mimo_rank: int = 1, rotary_state: bool = True, chunk_size: int = 64, bias: bool = False, eps: float = 1e-05, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Mamba-3 SSM with exponential-trapezoidal discretization, 2x2 rotational state, and rank-R MIMO updates.

        Mamba-3 state-space layer (arXiv:2603.15569).

Combines three architectural advances over Mamba-2 in pure real arithmetic:

1. **Exponential-trapezoidal discretization** with data-dependent blending
   ``lambda_t = sigmoid(...)`` in ``(0, 1)``, replacing an external short
   depthwise convolution:

   ``h_t = alpha_t * R(phi_t) h_{t-1} + beta_t * R(phi_t) (X_{t-1} B_{t-1}^T) + gamma_t * (X_t B_t^T)``

   with ``alpha_t = exp(dt_t * A)``, ``beta_t = (1 - lambda_t) * dt_t * alpha_t``,
   and ``gamma_t = lambda_t * dt_t``.
2. **2x2 rotational complex state transitions ("RoPE trick")** when
   ``rotary_state=True``: data-dependent angle increments ``phi_t = dt_t * theta_t``
   are absorbed into ``B_t`` and ``C_t`` via cumulative phase ``Phi_t = sum_{tau<=t} phi_tau``
   so the chunked parallel SSD scan remains purely scalar real decay while
   matching the explicit step-by-step 2x2 rotational recurrence identically.
3. **Rank-R MIMO updates** (``mimo_rank >= 1``) projecting ``X_t[P, R]``,
   ``B_t[N, R]``, ``C_t[N, R]`` to update the same constant-size ``[P, N]``
   recurrent state and combine rank outputs back to ``P`` before RMSNorm +
   SiLU gating and ``out_proj``.

Supports O(1) incremental decoding via ``InferenceCache`` retaining
``recurrent [B, H, P, N]``, ``bx_prev [B, H, P, N]``, and (when
``rotary_state=True``) ``theta_acc [B, H, N // 2]`` in fp32/fp64.
        """
        ...
    @overload
    def mamba3(self, d_model: int | None = None, *, d_state: int = 16, expand: int = 2, heads: int = 4, head_dim: int = 0, mimo_rank: int = 1, rotary_state: bool = True, chunk_size: int = 64, bias: bool = False, eps: float = 1e-05, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Mamba-3 SSM with exponential-trapezoidal discretization, 2x2 rotational state, and rank-R MIMO updates.

        Mamba-3 state-space layer (arXiv:2603.15569).

Combines three architectural advances over Mamba-2 in pure real arithmetic:

1. **Exponential-trapezoidal discretization** with data-dependent blending
   ``lambda_t = sigmoid(...)`` in ``(0, 1)``, replacing an external short
   depthwise convolution:

   ``h_t = alpha_t * R(phi_t) h_{t-1} + beta_t * R(phi_t) (X_{t-1} B_{t-1}^T) + gamma_t * (X_t B_t^T)``

   with ``alpha_t = exp(dt_t * A)``, ``beta_t = (1 - lambda_t) * dt_t * alpha_t``,
   and ``gamma_t = lambda_t * dt_t``.
2. **2x2 rotational complex state transitions ("RoPE trick")** when
   ``rotary_state=True``: data-dependent angle increments ``phi_t = dt_t * theta_t``
   are absorbed into ``B_t`` and ``C_t`` via cumulative phase ``Phi_t = sum_{tau<=t} phi_tau``
   so the chunked parallel SSD scan remains purely scalar real decay while
   matching the explicit step-by-step 2x2 rotational recurrence identically.
3. **Rank-R MIMO updates** (``mimo_rank >= 1``) projecting ``X_t[P, R]``,
   ``B_t[N, R]``, ``C_t[N, R]`` to update the same constant-size ``[P, N]``
   recurrent state and combine rank outputs back to ``P`` before RMSNorm +
   SiLU gating and ``out_proj``.

Supports O(1) incremental decoding via ``InferenceCache`` retaining
``recurrent [B, H, P, N]``, ``bx_prev [B, H, P, N]``, and (when
``rotary_state=True``) ``theta_acc [B, H, N // 2]`` in fp32/fp64.
        """
        ...
    def masked_attention(self, x: Symbol, mask: Symbol, heads: int, *, kv_heads: int = 0, head_dim: int = 0, causal: bool = False, dropout: float = 0.0, bias: bool = True, qk_norm: str = "none", eps: float = 1e-06, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Multi-head self-attention with an explicit per-example [B, T] or pairwise [B, T, T] boolean mask.

        Multi-head self-attention on a ``[B, T, D]`` sequence controlled by an
explicit boolean attention mask ``mask`` where ``True`` marks allowed
positions and ``False`` masks them out.

Two boolean mask layouts are accepted:

- **Per-example key mask** ``mask[B, T]``: expanded to ``[B, 1, 1, T]`` so
  every query attends only to keys ``j`` where ``mask[b, j]`` is ``True``.
- **Pairwise mask** ``mask[B, T, T]``: expanded to ``[B, 1, T, T]`` so
  query ``i`` attends to key ``j`` when ``mask[b, i, j]`` is ``True``.

When ``causal=True``, the expanded mask is combined via logical AND with a
lower-triangular ``[T, T]`` causal mask.

**All-False row safety.** If every key for a given query row is masked out
(all ``False``), standard masked softmax produces ``NaN`` in both forward
and backward passes. ``MaskedAttention`` guards against this by feeding a
non-empty ``safe_mask = attn_mask | ~has_valid`` into
``F.scaled_dot_product_attention`` and multiplying the attended output by
``has_valid`` afterwards, ensuring finite outputs and finite zero gradients
for fully masked rows.

**Submodules.** ``q_proj``, ``k_proj``, ``v_proj``, and ``o_proj`` are
``nn.Linear`` layers (supporting packed QKV projection via HNDL's packing
runtime), with optional ``q_norm`` and ``k_norm`` submodules when
``qk_norm`` is ``"layer_norm"`` or ``"rms_norm"``. ``dropout`` is active in
training mode only; at ``dropout=0`` forward is deterministic in both train
and eval modes.
        """
        ...
    def matmul(self, a: Symbol, b: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Batched matrix product of tensors with arbitrary leading batch dimensions.

        ``out[i] = a[i] @ b[i]`` for every batch element ``i``: the operation
``torch.bmm`` performs (``torch.matmul`` agrees at rank 3).

```text
a[B, N, K] @ b[B, K, M] -> out[B, N, M]
out[i, n, m] = sum_k a[i, n, k] * b[i, k, m]
```

Both tensor inputs must be supplied explicitly, as with ``mul`` and
``add``; there is no implicit current-tensor operand for the second port.
The inner dimension ``K`` is a shared symbol, so a known width on either
side fixes the other and a mismatch is reported as ``E_CONSTRAINT`` while
the plan resolves. The batch is shared: there is no broadcasting of the
batch axis or of a missing axis.

Batched matrix multiplication supports rank 3 and rank 4 tensors with
matching leading batch dimensions ``[B, ..., N, K] @ [B, ..., K, M] -> [B, ..., N, M]``.
Both operands must share the same rank (at least 3) and leading dimensions;
rank 2 tensors are not supported (use ``linear`` for 2D feature maps).

There are no parameters and no buffers, train and eval behave identically,
and the product runs in the plan compute dtype. Reduced-precision matrix
multiplies accumulate in float32 on CUDA tensor cores, so float16 and
bfloat16 results are close to, but not bitwise equal to, the same product
done in full precision.
        """
        ...
    @overload
    def max_pool(self, x: Symbol, kernel_size: int | tuple[int, int], *, stride: int | tuple[int, int] = (0, 0), padding: int | tuple[int, int] = (0, 0), name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Two-dimensional max pooling over [B, C, H, W] images.

        Takes the maximum over each ``kernel_size`` window of the spatial axes
of a ``[B, C, H, W]`` image, stepping by ``stride`` and treating the
``padding`` border as negative infinity so padded positions never win.
Batch and channels pass through unchanged and

``H_out = floor((H_in + 2*padding - kernel_size) / stride) + 1``

with the same rule on width; dilation is 1 and ``ceil_mode`` is false, so
a trailing partial window is dropped. ``stride=0`` is the default and
means "the same as ``kernel_size``", which is PyTorch's own default of
non-overlapping windows; any other value is used as written. ``padding``
may not exceed ``kernel_size//2`` on an axis. There are no parameters and
no train/eval difference. The gradient routes to the argmax of each
window, so ties send it to a single position.
        """
        ...
    @overload
    def max_pool(self, kernel_size: int | tuple[int, int], *, stride: int | tuple[int, int] = (0, 0), padding: int | tuple[int, int] = (0, 0), name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Two-dimensional max pooling over [B, C, H, W] images.

        Takes the maximum over each ``kernel_size`` window of the spatial axes
of a ``[B, C, H, W]`` image, stepping by ``stride`` and treating the
``padding`` border as negative infinity so padded positions never win.
Batch and channels pass through unchanged and

``H_out = floor((H_in + 2*padding - kernel_size) / stride) + 1``

with the same rule on width; dilation is 1 and ``ceil_mode`` is false, so
a trailing partial window is dropped. ``stride=0`` is the default and
means "the same as ``kernel_size``", which is PyTorch's own default of
non-overlapping windows; any other value is used as written. ``padding``
may not exceed ``kernel_size//2`` on an axis. There are no parameters and
no train/eval difference. The gradient routes to the argmax of each
window, so ties send it to a single position.
        """
        ...
    @overload
    def mean(self, x: Symbol, dim: int, *, keepdim: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Average one non-batch axis away.

        Arithmetic mean over exactly one non-batch axis:
``out = x.mean(dim=dim, keepdim=keepdim)``.

With ``keepdim=False`` (the default) the output rank is one lower than the
input rank and the axes after ``dim`` shift down by one. With
``keepdim=True`` the rank is preserved and the reduced axis has extent 1.

Axis conventions follow the rest of HNDL: rank 2 is ``[B, F]``, rank 3 is
``[B, T, D]`` (``mean(1)`` pools over positions, ``mean(2)`` over
features), rank 4 is ``[B, C, H, W]`` (``mean(1)`` pools over channels,
``mean(2)`` over height, ``mean(3)`` over width), and a 1-D convolution
layout ``[B, C, L]`` reduces its length with ``mean(2)``.

Because HNDL tensors always keep a batch axis and at least one further
axis, reducing a rank-2 tensor without ``keepdim`` is rejected with
``E_CONSTRAINT``; use ``keepdim=True`` instead.

The layer has no parameters and behaves identically in train and eval
mode. The reduction runs in the incoming dtype — under ``float16`` a long
axis accumulates rounding error, which ``sum`` shares.

Shape inference is bidirectional: a known output fixes every non-reduced
input axis, but the extent of the reduced axis itself carries no
information backward and must come from the input side.
        """
        ...
    @overload
    def mean(self, dim: int, *, keepdim: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Average one non-batch axis away.

        Arithmetic mean over exactly one non-batch axis:
``out = x.mean(dim=dim, keepdim=keepdim)``.

With ``keepdim=False`` (the default) the output rank is one lower than the
input rank and the axes after ``dim`` shift down by one. With
``keepdim=True`` the rank is preserved and the reduced axis has extent 1.

Axis conventions follow the rest of HNDL: rank 2 is ``[B, F]``, rank 3 is
``[B, T, D]`` (``mean(1)`` pools over positions, ``mean(2)`` over
features), rank 4 is ``[B, C, H, W]`` (``mean(1)`` pools over channels,
``mean(2)`` over height, ``mean(3)`` over width), and a 1-D convolution
layout ``[B, C, L]`` reduces its length with ``mean(2)``.

Because HNDL tensors always keep a batch axis and at least one further
axis, reducing a rank-2 tensor without ``keepdim`` is rejected with
``E_CONSTRAINT``; use ``keepdim=True`` instead.

The layer has no parameters and behaves identically in train and eval
mode. The reduction runs in the incoming dtype — under ``float16`` a long
axis accumulates rounding error, which ``sum`` shares.

Shape inference is bidirectional: a known output fixes every non-reduced
input axis, but the extent of the reduced axis itself carries no
information backward and must come from the input side.
        """
        ...
    def mesa_scan(self, q: Symbol, k: Symbol, v: Symbol, forget: Symbol, beta: Symbol, heads: int, *, cg_steps: int = 4, init_lambda: float = 0.0, eps: float = 1e-06, head_dim: int = 0, v_head_dim: int = 0, chunk_size: int = 64, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """MesaNet (arXiv:2506.05233) causal exponentially-weighted ridge regression scan solved via Conjugate Gradient.

        Composable MesaNet scan (arXiv:2506.05233) solving causal
exponentially-weighted ridge regression at every position via ``K``
Conjugate Gradient (CG) iterations:

```text
H_t = gamma_t * H_{t-1} + beta_t * k_t k_t^T          in R^{D_k x D_k}
G_t = gamma_t * G_{t-1} + beta_t * v_t k_t^T          in R^{D_v x D_k}
x_t = CG_K(H_t + diag(softplus(lambda_raw)), q_t)
o_t = G_t x_t                                          in R^{D_v}
```

- **Chunked parallel training forward**: avoids materializing ``O(T D_k^2)``
  per-token Hessian states by keeping only chunk-boundary states
  ``H_prev[B, H, N_c, D_k, D_k]`` and evaluating ``(H_t + Lambda) p_t`` via
  gated causal linear attention inside each of the ``K`` CG iterations.
  Intra-chunk decay factors are computed branchlessly in ``O(log C)``
  parallel multiplications (exact even at ``forget = 0``). Gates ``forget``
  and ``beta`` are clamped to ``[0, 1]`` and ``[0, +inf)`` respectively
  (exact identity on ``sigmoid`` / ``softplus`` gates) so ``H_t + Lambda``
  is always strictly symmetric positive definite.
- **Runtime-tunable test-time compute**: call ``configure_cg_steps(K)`` (or
  pass ``cg_steps=K`` to ``forward``) to scale CG iterations smoothly at
  inference time; as ``K -> D_k``, ``x_t`` converges to the exact ridge
  solution ``torch.linalg.solve(H_t + diag(softplus(lambda_raw)), q_t)``.
- **Constant-memory ``InferenceCache`` streaming**: stores exact ``O(1)``
  recurrent state ``H[B, H, D_k, D_k]`` and ``G[B, H, D_v, D_k]`` in
  float32/float64, matching full-sequence evaluation across arbitrary chunk
  splits.
        """
        ...
    @overload
    def mish(self, x: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Self-gated smooth activation, x * tanh(softplus(x)).

        Elementwise self-gated activation:

```
out = x * tanh(softplus(x)) = x * tanh(log(1 + exp(x)))
```

The gate `tanh(softplus(x))` rises smoothly from 0 to 1, so `mish`
approaches the identity for large positive inputs and decays towards 0 for
large negative ones, with a small negative dip near `x = -1`. It is smooth
everywhere (unlike ReLU) and unbounded above, which keeps gradients alive
on the negative side.

`softplus` inside the gate uses PyTorch's stable formulation, so the
activation is safe in float16 and bfloat16 as well as float32; it is
computed in the activation dtype without upcasting. It is elementwise, so
it preserves any supported shape — rank 2 `[B, F]`, rank 3 `[B, T, D]`, or
rank 4 `[B, C, H, W]` — has no parameters, and behaves identically in
train and eval mode.
        """
        ...
    @overload
    def mish(self, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Self-gated smooth activation, x * tanh(softplus(x)).

        Elementwise self-gated activation:

```
out = x * tanh(softplus(x)) = x * tanh(log(1 + exp(x)))
```

The gate `tanh(softplus(x))` rises smoothly from 0 to 1, so `mish`
approaches the identity for large positive inputs and decays towards 0 for
large negative ones, with a small negative dip near `x = -1`. It is smooth
everywhere (unlike ReLU) and unbounded above, which keeps gradients alive
on the negative side.

`softplus` inside the gate uses PyTorch's stable formulation, so the
activation is safe in float16 and bfloat16 as well as float32; it is
computed in the activation dtype without upcasting. It is elementwise, so
it preserves any supported shape — rank 2 `[B, F]`, rank 3 `[B, T, D]`, or
rank 4 `[B, C, H, W]` — has no parameters, and behaves identically in
train and eval mode.
        """
        ...
    @overload
    def moe(self, body: Callable[..., Any], x: Symbol | None = None, *, experts: int = ..., top_k: int = 2, granularity: str = 'sample', scoring: str = 'softmax', routed_scaling_factor: float = 1.0, router_bias: bool = False, const: Mapping[str, Symbol] | None = None, name: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Block-level Mixture of Experts routing inputs across independent copies of an expert subgraph."""
        ...
    @overload
    def moe(self, x: Symbol, experts: int, hidden: int, top_k: int = 2, *, activation: str = "gelu", expert_kind: str = "mlp", bias: bool = True, scoring: str = "softmax", routed_scaling_factor: float = 1.0, weight_position: str = "post", name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Sparse mixture of experts: route every token to its top-k feed-forward experts.

        A sparsely gated mixture of experts over the last axis of ``[B, D]`` or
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
        ...
    @overload
    def moe(self, experts: int, hidden: int, top_k: int = 2, *, activation: str = "gelu", expert_kind: str = "mlp", bias: bool = True, scoring: str = "softmax", routed_scaling_factor: float = 1.0, weight_position: str = "post", name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Sparse mixture of experts: route every token to its top-k feed-forward experts.

        A sparsely gated mixture of experts over the last axis of ``[B, D]`` or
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
        ...
    def mul(self, a: Symbol, b: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Elementwise product of two tensors with identical shapes.

        ``out = a * b`` (the Hadamard product) with no broadcasting; the two
operands must agree on rank, every axis extent, and dtype, and the product
is computed in the plan compute dtype. Both tensor inputs must be supplied
explicitly. Use ``scale`` instead to multiply by a constant.
        """
        ...
    def ngram_hash(self, ids: Symbol, ngram: int = 2, buckets: int = ..., *, heads: int = 1, pad_id: int = 0, mode: str = "xor", name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> tuple[Symbol, ...]:
        """Causal deterministic multi-head suffix N-gram hashing over integer token IDs.

        Causal deterministic multi-head suffix N-gram hashing over ``int64``
token IDs ``ids[B, T]`` (as used in DeepSeek Engram conditional memory,
arXiv:2601.07372).

At every sequence position ``t``, forms the causal suffix window
``(x_t, x_{t-1}, ..., x_{t-n+1})`` left-padded with ``pad_id`` for
``t < n - 1``. For each head ``m in [0, heads)``, mixes the window with
distinct deterministic odd primes ``primes[m, k]`` and reduces modulo
``buckets`` via non-negative remainder:

```text
xor:  out_m[b, t] = (XOR_{k=0}^{n-1} (x_{t-k} * primes[m, k])) mod buckets
poly: out_m[b, t] = (SUM_{k=0}^{n-1} (x_{t-k} * primes[m, k])) mod buckets
```

Each of the ``heads`` outputs has shape ``[B, T]`` and dtype ``int64`` with
values guaranteed in ``[0, buckets)``, plugging directly into per-head
``embedding(buckets, d_head)`` layers. Like ``chunk``, ``ngram_hash``
always returns a tuple of ``heads`` tensors (a 1-tuple when ``heads=1``)
and clears the implicit current tensor.

The module has zero trainable parameters; ``primes`` is registered as a
non-persistent ``int64`` buffer so ``state_dict()`` stays empty while
device transfers follow the module automatically. Under an
``InferenceCache``, maintains a ``[B, ngram - 1]`` ``int64`` causal history
buffer initialized with ``pad_id`` so incremental token-by-token decoding
produces bit-identical indices to full-sequence prefill.
        """
        ...
    @overload
    def pad(self, x: Symbol, padding: int | Sequence[int] = (), *, value: float = 0.0, mode: str = "constant", name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Enlarge trailing axes with constant, reflected, or replicated borders.

        ``torch.nn.functional.pad(x, padding, mode=mode, value=value)``.

``padding`` lists ``(left, right)`` pairs **starting from the last axis**,
exactly as ``F.pad`` orders them:

- rank 2 ``[B, F]``: ``pad(left, right)`` widens the feature axis ``F``.
- rank 3 ``[B, C, L]`` (equivalently ``[B, T, D]``): ``pad(left, right)``
  widens the last axis ``L``.
- rank 4 ``[B, C, H, W]``: ``pad(left, right, top, bottom)`` widens ``W``
  first and then ``H``.

The batch axis is never padded, so ``padding`` holds at most
``rank - 1`` pairs; anything longer, or an odd number of values, is
``E_ARGUMENT``. Each padded axis grows by ``left + right`` and every other
axis is unchanged, and the relation runs in both directions: a known input
extent fixes the output, and a known output extent fixes the input.

``mode='constant'`` fills the new positions with ``value`` and works for
every supported rank. ``mode='reflect'`` and ``mode='replicate'`` follow
the PyTorch restriction to spatial padding: a rank-3 tensor padded on its
last axis, or a rank-4 tensor padded on ``H`` and ``W``; other
rank/padding combinations are rejected with ``E_ARGUMENT``. ``reflect``
additionally requires each pad width to be smaller than the extent it
mirrors (``E_CONSTRAINT``), because the border itself is not repeated.
``value`` must stay at its default for the non-constant modes, which
PyTorch does not accept.

There are no parameters, behavior is identical in train and eval mode, the
output keeps the input dtype, and the gradient of the padded positions is
discarded (``constant``) or accumulated back onto the mirrored or repeated
source positions (``reflect``, ``replicate``).
        """
        ...
    @overload
    def pad(self, padding: int | Sequence[int] = (), *, value: float = 0.0, mode: str = "constant", name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Enlarge trailing axes with constant, reflected, or replicated borders.

        ``torch.nn.functional.pad(x, padding, mode=mode, value=value)``.

``padding`` lists ``(left, right)`` pairs **starting from the last axis**,
exactly as ``F.pad`` orders them:

- rank 2 ``[B, F]``: ``pad(left, right)`` widens the feature axis ``F``.
- rank 3 ``[B, C, L]`` (equivalently ``[B, T, D]``): ``pad(left, right)``
  widens the last axis ``L``.
- rank 4 ``[B, C, H, W]``: ``pad(left, right, top, bottom)`` widens ``W``
  first and then ``H``.

The batch axis is never padded, so ``padding`` holds at most
``rank - 1`` pairs; anything longer, or an odd number of values, is
``E_ARGUMENT``. Each padded axis grows by ``left + right`` and every other
axis is unchanged, and the relation runs in both directions: a known input
extent fixes the output, and a known output extent fixes the input.

``mode='constant'`` fills the new positions with ``value`` and works for
every supported rank. ``mode='reflect'`` and ``mode='replicate'`` follow
the PyTorch restriction to spatial padding: a rank-3 tensor padded on its
last axis, or a rank-4 tensor padded on ``H`` and ``W``; other
rank/padding combinations are rejected with ``E_ARGUMENT``. ``reflect``
additionally requires each pad width to be smaller than the extent it
mirrors (``E_CONSTRAINT``), because the border itself is not repeated.
``value`` must stay at its default for the non-constant modes, which
PyTorch does not accept.

There are no parameters, behavior is identical in train and eval mode, the
output keeps the input dtype, and the gradient of the padded positions is
discarded (``constant``) or accumulated back onto the mirrored or repeated
source positions (``reflect``, ``replicate``).
        """
        ...
    @overload
    def parameter(self, x: Symbol, shape: int | Sequence[int] = (), *, init_std: float = 0.02, init_kind: str = "normal", init_value: float = 0.0, role: str = "embedding", name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Emit a learnable tensor of fixed non-batch shape broadcast across the batch.

        Learnable parameter tensor of shape ``[1, *shape]`` broadcast over batch ``B``.

```text
out = weight.expand(B, *shape)
```

Give the non-batch dimensions positionally (``parameter(5, 64)``) or as
``shape=(5, 64)``, or omit them to infer from downstream contracts. The
incoming tensor ``x`` supplies only the runtime batch size and device (any
rank and dtype are accepted, including integer token ids). Gradients flow
into ``weight`` while ``x`` receives no gradient from this node.

Useful for learnable ``[CLS]`` + register tokens (DINOv3, ViT-5), in-context
conditioning tokens (JiT, iMF), attentive pooler / Perceiver / DETR queries
(V-JEPA 2), and general learned basis or bias tensors.
        """
        ...
    @overload
    def parameter(self, shape: int | Sequence[int] = (), *, init_std: float = 0.02, init_kind: str = "normal", init_value: float = 0.0, role: str = "embedding", name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Emit a learnable tensor of fixed non-batch shape broadcast across the batch.

        Learnable parameter tensor of shape ``[1, *shape]`` broadcast over batch ``B``.

```text
out = weight.expand(B, *shape)
```

Give the non-batch dimensions positionally (``parameter(5, 64)``) or as
``shape=(5, 64)``, or omit them to infer from downstream contracts. The
incoming tensor ``x`` supplies only the runtime batch size and device (any
rank and dtype are accepted, including integer token ids). Gradients flow
into ``weight`` while ``x`` receives no gradient from this node.

Useful for learnable ``[CLS]`` + register tokens (DINOv3, ViT-5), in-context
conditioning tokens (JiT, iMF), attentive pooler / Perceiver / DETR queries
(V-JEPA 2), and general learned basis or bias tensors.
        """
        ...
    @overload
    def patch_embed(self, x: Symbol, dim: int | None = None, patch_size: int = ..., *, in_channels: int | None = None, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Cut an image into non-overlapping patches and embed each one as a token.

        The patch-embedding stem of a vision transformer.

The input image ``[B, C, H, W]`` is cut into non-overlapping ``patch_size``
x ``patch_size`` tiles and each tile is projected to ``dim`` features:

```
out = proj(x).flatten(2).transpose(1, 2)
```

where ``proj`` is an ``nn.Conv2d(in_channels, dim, kernel_size=patch_size,
stride=patch_size)``. Because the kernel and the stride are equal, the
convolution reads every pixel exactly once, so the layer is a per-patch
affine map on the flattened ``[C, patch_size, patch_size]`` window.

Axis conventions: the input is an image ``[B, C, H, W]`` and the output is
a sequence ``[B, N, D]`` with ``N = (H / patch_size) * (W / patch_size)``
tokens in row-major order (all patches of the first patch row first) and
``D = dim`` features on the last axis, which is what the sequence
operations such as ``linear`` act on. ``patch_size`` must divide both ``H``
and ``W``; a remainder is reported as ``E_CONSTRAINT`` rather than being
cropped away. Inference runs in both directions: ``dim`` and
``in_channels`` follow the neighbouring contracts, and a known token count
fixes the missing spatial extent when the other one is known. A token
count alone does not determine ``H`` and ``W`` and is reported as
ambiguous instead of guessed.

No positional embedding, class token, or normalization is added; compose
those explicitly. Behavior is identical in train and eval mode. The single
submodule is ``proj``, whose parameters are ``proj.weight`` of shape
``[dim, in_channels, patch_size, patch_size]`` and ``proj.bias``. The
projection runs entirely in the plan compute dtype.
        """
        ...
    @overload
    def patch_embed(self, dim: int | None = None, patch_size: int = ..., *, in_channels: int | None = None, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Cut an image into non-overlapping patches and embed each one as a token.

        The patch-embedding stem of a vision transformer.

The input image ``[B, C, H, W]`` is cut into non-overlapping ``patch_size``
x ``patch_size`` tiles and each tile is projected to ``dim`` features:

```
out = proj(x).flatten(2).transpose(1, 2)
```

where ``proj`` is an ``nn.Conv2d(in_channels, dim, kernel_size=patch_size,
stride=patch_size)``. Because the kernel and the stride are equal, the
convolution reads every pixel exactly once, so the layer is a per-patch
affine map on the flattened ``[C, patch_size, patch_size]`` window.

Axis conventions: the input is an image ``[B, C, H, W]`` and the output is
a sequence ``[B, N, D]`` with ``N = (H / patch_size) * (W / patch_size)``
tokens in row-major order (all patches of the first patch row first) and
``D = dim`` features on the last axis, which is what the sequence
operations such as ``linear`` act on. ``patch_size`` must divide both ``H``
and ``W``; a remainder is reported as ``E_CONSTRAINT`` rather than being
cropped away. Inference runs in both directions: ``dim`` and
``in_channels`` follow the neighbouring contracts, and a known token count
fixes the missing spatial extent when the other one is known. A token
count alone does not determine ``H`` and ``W`` and is reported as
ambiguous instead of guessed.

No positional embedding, class token, or normalization is added; compose
those explicitly. Behavior is identical in train and eval mode. The single
submodule is ``proj``, whose parameters are ``proj.weight`` of shape
``[dim, in_channels, patch_size, patch_size]`` and ``proj.bias``. The
projection runs entirely in the plan compute dtype.
        """
        ...
    @overload
    def patch_fold(self, x: Symbol, patch_size: int | tuple[int, int], *, spatial_shape: int | tuple[int, int] = (0, 0), name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Fold [B, T, C*p_h*p_w] patch tokens back into a [B, C, H, W] image.

        Parameter-free lossless rearrangement from ``[B, T, C * p_h * p_w]`` patch
token sequences back to ``[B, C, H, W]`` images, exact spatial inverse of
``patch_unfold``.

Token ``r * (W // p_w) + q`` populates spatial tile
``[r*p_h:(r+1)*p_h, q*p_w:(q+1)*p_w]`` with channels ordered ``(C, p_h, p_w)``,
matching ``F.fold(x.transpose(1, 2), output_size=(H, W), kernel_size=(p_h, p_w), stride=(p_h, p_w))``:

```text
out[b, c, r * p_h + i, q * p_w + j] == x[b, r * (W // p_w) + q, c * (p_h * p_w) + i * p_w + j]
```

When ``spatial_shape=(0, 0)`` (the default), ``(H, W)`` is inferred from the
output contract or any downstream spatial constraint; if neither spatial axis
is constrained and ``T > 1``, the resolver reports ``E_AMBIGUOUS`` instead of
guessing. Zero parameters, zero arithmetic, identical in train and eval mode,
and fully compatible with forward-mode AD and ``torch.compile``.
        """
        ...
    @overload
    def patch_fold(self, patch_size: int | tuple[int, int], *, spatial_shape: int | tuple[int, int] = (0, 0), name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Fold [B, T, C*p_h*p_w] patch tokens back into a [B, C, H, W] image.

        Parameter-free lossless rearrangement from ``[B, T, C * p_h * p_w]`` patch
token sequences back to ``[B, C, H, W]`` images, exact spatial inverse of
``patch_unfold``.

Token ``r * (W // p_w) + q`` populates spatial tile
``[r*p_h:(r+1)*p_h, q*p_w:(q+1)*p_w]`` with channels ordered ``(C, p_h, p_w)``,
matching ``F.fold(x.transpose(1, 2), output_size=(H, W), kernel_size=(p_h, p_w), stride=(p_h, p_w))``:

```text
out[b, c, r * p_h + i, q * p_w + j] == x[b, r * (W // p_w) + q, c * (p_h * p_w) + i * p_w + j]
```

When ``spatial_shape=(0, 0)`` (the default), ``(H, W)`` is inferred from the
output contract or any downstream spatial constraint; if neither spatial axis
is constrained and ``T > 1``, the resolver reports ``E_AMBIGUOUS`` instead of
guessing. Zero parameters, zero arithmetic, identical in train and eval mode,
and fully compatible with forward-mode AD and ``torch.compile``.
        """
        ...
    @overload
    def patch_unfold(self, x: Symbol, patch_size: int | tuple[int, int], *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Unfold a [B, C, H, W] image into non-overlapping [B, T, C*p_h*p_w] patch tokens.

        Parameter-free lossless rearrangement from ``[B, C, H, W]`` images to
``[B, T, C * p_h * p_w]`` patch token sequences, exact spatial inverse of
``patch_fold``.

Patches are ordered row-major over the ``(H // p_h) x (W // p_w)`` patch
grid and elements within each patch follow ``(C, p_h, p_w)`` order, matching
``F.unfold(x, kernel_size=(p_h, p_w), stride=(p_h, p_w)).transpose(1, 2)``:

```text
out[b, r * (W // p_w) + q, c * (p_h * p_w) + i * p_w + j] == x[b, c, r * p_h + i, q * p_w + j]
```

Zero parameters, zero arithmetic, identical in train and eval mode, and
fully compatible with forward-mode AD and ``torch.compile``.
        """
        ...
    @overload
    def patch_unfold(self, patch_size: int | tuple[int, int], *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Unfold a [B, C, H, W] image into non-overlapping [B, T, C*p_h*p_w] patch tokens.

        Parameter-free lossless rearrangement from ``[B, C, H, W]`` images to
``[B, T, C * p_h * p_w]`` patch token sequences, exact spatial inverse of
``patch_fold``.

Patches are ordered row-major over the ``(H // p_h) x (W // p_w)`` patch
grid and elements within each patch follow ``(C, p_h, p_w)`` order, matching
``F.unfold(x, kernel_size=(p_h, p_w), stride=(p_h, p_w)).transpose(1, 2)``:

```text
out[b, r * (W // p_w) + q, c * (p_h * p_w) + i * p_w + j] == x[b, c, r * p_h + i, q * p_w + j]
```

Zero parameters, zero arithmetic, identical in train and eval mode, and
fully compatible with forward-mode AD and ``torch.compile``.
        """
        ...
    @overload
    def permute(self, x: Symbol, dims: int | Sequence[int] = (), *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Reorder the non-batch axes, keeping the batch axis first.

        Returns ``x.permute(0, *dims)``. ``dims`` lists the non-batch axes of
the input in the order they take in the output, so ``out`` axis ``i``
carries ``x`` axis ``dims[i - 1]``: ``permute(3, 1, 2)`` turns
``[B, C, H, W]`` into ``[B, W, C, H]``. The batch axis is never listed and
always stays first.

``dims`` must be a permutation of ``1..rank-1``, which means its length
alone fixes the rank of both ports: ``permute(2, 1)`` is rank 3 and
``permute(2, 3, 1)`` is rank 4. A list that is not a permutation of that
range, one that includes the batch axis 0, or one whose length disagrees
with a rank the neighbouring operations already fixed, is reported as
``E_ARGUMENT``. Rank 4 is ``[B, C, H, W]``; rank 3 is ``[B, T, D]`` for
the sequence operations and ``[B, C, L]`` for 1-D convolution, and
``permute(2, 1)`` bridges those two readings.

The result is a view sharing storage and autograd history with the input,
generally non-contiguous; ``reshape`` and ``flatten`` copy when they must.
There are no parameters and no train/eval difference, and the stride
permutation is exact in every compute dtype.
        """
        ...
    @overload
    def permute(self, dims: int | Sequence[int] = (), *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Reorder the non-batch axes, keeping the batch axis first.

        Returns ``x.permute(0, *dims)``. ``dims`` lists the non-batch axes of
the input in the order they take in the output, so ``out`` axis ``i``
carries ``x`` axis ``dims[i - 1]``: ``permute(3, 1, 2)`` turns
``[B, C, H, W]`` into ``[B, W, C, H]``. The batch axis is never listed and
always stays first.

``dims`` must be a permutation of ``1..rank-1``, which means its length
alone fixes the rank of both ports: ``permute(2, 1)`` is rank 3 and
``permute(2, 3, 1)`` is rank 4. A list that is not a permutation of that
range, one that includes the batch axis 0, or one whose length disagrees
with a rank the neighbouring operations already fixed, is reported as
``E_ARGUMENT``. Rank 4 is ``[B, C, H, W]``; rank 3 is ``[B, T, D]`` for
the sequence operations and ``[B, C, L]`` for 1-D convolution, and
``permute(2, 1)`` bridges those two readings.

The result is a view sharing storage and autograd history with the input,
generally non-contiguous; ``reshape`` and ``flatten`` copy when they must.
There are no parameters and no train/eval difference, and the stride
permutation is exact in every compute dtype.
        """
        ...
    @overload
    def pixel_shuffle(self, x: Symbol, upscale_factor: int, *, blur: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Trade channels for resolution: rearrange C*r^2 channels into an r-times larger image.

        Rearranges a ``[B, C*r^2, H, W]`` tensor into ``[B, C, H*r, W*r]``,
where ``r`` is ``upscale_factor``. Channel ``c*r^2 + i*r + j`` of the
input supplies output channel ``c`` at the sub-pixel offset ``(i, j)``
inside each ``r`` x ``r`` output block:

```text
out[b, c, h*r + i, w*r + j] == x[b, c*r^2 + i*r + j, h, w]
```

This is the standard sub-pixel convolution upsampler: a preceding
``conv`` produces ``r^2`` values per output pixel and the shuffle lays
them out spatially. With ``blur=False`` (the default), it is a pure
permutation and reshape with no parameters and no arithmetic.

With ``blur=True``, a parameter-free Sugawara et al. (2018) anti-checkerboard
filter is applied immediately after shuffling:

```text
avg_pool2d(pad(shuffled, (1, 0, 1, 0), mode="replicate"), kernel_size=2, stride=1)
```

This preserves the exact ``[B, C, H*r, W*r]`` shape, smooths ``2x2``
sub-pixel tile boundaries in both forward and backward passes, pairs with
``init={"weight": icnr(scale=r)}`` on the preceding projection, and is
fully compatible with forward-mode AD (``torch.autograd.forward_ad``).
Train and eval behavior are identical and the output dtype is the input dtype.

Input channels must be divisible by ``upscale_factor**2`` and a known
output extent must be divisible by ``upscale_factor``; otherwise
``E_CONSTRAINT`` is reported. Resolution runs in both directions, so the
channel width of the producing layer can be left to the solver.
        """
        ...
    @overload
    def pixel_shuffle(self, upscale_factor: int, *, blur: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Trade channels for resolution: rearrange C*r^2 channels into an r-times larger image.

        Rearranges a ``[B, C*r^2, H, W]`` tensor into ``[B, C, H*r, W*r]``,
where ``r`` is ``upscale_factor``. Channel ``c*r^2 + i*r + j`` of the
input supplies output channel ``c`` at the sub-pixel offset ``(i, j)``
inside each ``r`` x ``r`` output block:

```text
out[b, c, h*r + i, w*r + j] == x[b, c*r^2 + i*r + j, h, w]
```

This is the standard sub-pixel convolution upsampler: a preceding
``conv`` produces ``r^2`` values per output pixel and the shuffle lays
them out spatially. With ``blur=False`` (the default), it is a pure
permutation and reshape with no parameters and no arithmetic.

With ``blur=True``, a parameter-free Sugawara et al. (2018) anti-checkerboard
filter is applied immediately after shuffling:

```text
avg_pool2d(pad(shuffled, (1, 0, 1, 0), mode="replicate"), kernel_size=2, stride=1)
```

This preserves the exact ``[B, C, H*r, W*r]`` shape, smooths ``2x2``
sub-pixel tile boundaries in both forward and backward passes, pairs with
``init={"weight": icnr(scale=r)}`` on the preceding projection, and is
fully compatible with forward-mode AD (``torch.autograd.forward_ad``).
Train and eval behavior are identical and the output dtype is the input dtype.

Input channels must be divisible by ``upscale_factor**2`` and a known
output extent must be divisible by ``upscale_factor``; otherwise
``E_CONSTRAINT`` is reported. Resolution runs in both directions, so the
channel width of the producing layer can be left to the solver.
        """
        ...
    @overload
    def pixel_unshuffle(self, x: Symbol, downscale_factor: int, *, temporal_factor: int = 1, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Trade spatial (or spatiotemporal) resolution for channels: exact inverse of pixel_shuffle.

        Exact inverse of ``pixel_shuffle`` (and its 5D spatiotemporal extension).

- **4D image tensor** (``temporal_factor=1``): rearranges
  ``[B, C, H*r, W*r]`` into ``[B, C*r^2, H, W]`` using
  ``F.pixel_unshuffle(x, r)`` so that
  ``out[b, c*r^2 + i*r + j, h, w] == x[b, c, h*r + i, w*r + j]``.
- **5D video tensor**: rearranges ``[B, C, T*tf, H*r, W*r]`` into
  ``[B, C*tf*r^2, T, H, W]`` so that
  ``out[b, c*tf*r^2 + k*r^2 + i*r + j, t, h, w] == x[b, c, t*tf + k, h*r + i, w*r + j]``.

Pure view/permutation with zero parameters and zero FLOPs; preserves dtype,
supports bidirectional shape inference, forward-mode AD (``fwAD``),
``torch.compile(fullgraph=True)``, and static ``torch.export``.
        """
        ...
    @overload
    def pixel_unshuffle(self, downscale_factor: int, *, temporal_factor: int = 1, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Trade spatial (or spatiotemporal) resolution for channels: exact inverse of pixel_shuffle.

        Exact inverse of ``pixel_shuffle`` (and its 5D spatiotemporal extension).

- **4D image tensor** (``temporal_factor=1``): rearranges
  ``[B, C, H*r, W*r]`` into ``[B, C*r^2, H, W]`` using
  ``F.pixel_unshuffle(x, r)`` so that
  ``out[b, c*r^2 + i*r + j, h, w] == x[b, c, h*r + i, w*r + j]``.
- **5D video tensor**: rearranges ``[B, C, T*tf, H*r, W*r]`` into
  ``[B, C*tf*r^2, T, H, W]`` so that
  ``out[b, c*tf*r^2 + k*r^2 + i*r + j, t, h, w] == x[b, c, t*tf + k, h*r + i, w*r + j]``.

Pure view/permutation with zero parameters and zero FLOPs; preserves dtype,
supports bidirectional shape inference, forward-mode AD (``fwAD``),
``torch.compile(fullgraph=True)``, and static ``torch.export``.
        """
        ...
    @overload
    def pool_tokens(self, x: Symbol, mode: str = "mean", *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Reduce a [B, T, D] sequence to one [B, D] vector per example.

        Collapses the token axis of a rank-3 sequence ``[B, T, D]`` into a
single vector per example, giving ``[B, D]``. ``T`` is the position axis
and ``D`` the feature axis; the feature axis is carried through unchanged,
so the pooled width always equals the incoming width.

```text
mean   out[b, d] = (1 / T) * sum_t x[b, t, d]
first  out[b, d] = x[b, 0, d]
last   out[b, d] = x[b, T - 1, d]
max    out[b, d] = max_t x[b, t, d]
```

``mean`` averages every position, which is the default and the usual
choice for bidirectional encoders. ``first`` picks the leading token, the
``[CLS]`` convention. ``last`` picks the final token, the convention for
causal models whose sequences all end at the same position; it is the
wrong choice when the useful position varies per example. ``max`` takes
the elementwise maximum, resolving ties to the same value rather than to
a position.

There are no parameters and no state, so train and eval behave
identically. The reduction runs in the incoming dtype: with ``mean`` in
float16 a long sequence accumulates rounding error in the sum, which is
inherent to computing in the plan's compute dtype.
        """
        ...
    @overload
    def pool_tokens(self, mode: str = "mean", *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Reduce a [B, T, D] sequence to one [B, D] vector per example.

        Collapses the token axis of a rank-3 sequence ``[B, T, D]`` into a
single vector per example, giving ``[B, D]``. ``T`` is the position axis
and ``D`` the feature axis; the feature axis is carried through unchanged,
so the pooled width always equals the incoming width.

```text
mean   out[b, d] = (1 / T) * sum_t x[b, t, d]
first  out[b, d] = x[b, 0, d]
last   out[b, d] = x[b, T - 1, d]
max    out[b, d] = max_t x[b, t, d]
```

``mean`` averages every position, which is the default and the usual
choice for bidirectional encoders. ``first`` picks the leading token, the
``[CLS]`` convention. ``last`` picks the final token, the convention for
causal models whose sequences all end at the same position; it is the
wrong choice when the useful position varies per example. ``max`` takes
the elementwise maximum, resolving ties to the same value rather than to
a position.

There are no parameters and no state, so train and eval behave
identically. The reduction runs in the incoming dtype: with ``mean`` in
float16 a long sequence accumulates rounding error in the sum, which is
inherent to computing in the plan's compute dtype.
        """
        ...
    @overload
    def pos_embed(self, x: Symbol, max_len: int, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Add a learned position vector to every position of a sequence.

        A learned absolute position encoding, added to the sequence:

```text
out[b, t, :] = x[b, t, :] + weight[t, :]
```

``x`` is a ``[B, T, D]`` sequence of ``T`` positions with ``D`` features;
the same position vector is added to every example in the batch. The
parameter ``weight`` has shape ``[max_len, D]`` and is initialized from a
normal distribution with standard deviation 0.02, the convention for
transformer position tables. Only the first ``T`` rows take part in the
forward pass, so only those rows receive a gradient; the remaining rows
are kept so that the same module can encode longer sequences after a
re-resolve.

``max_len`` is a capacity, not a shape: the resolver only requires
``T <= max_len`` and reports ``E_CONSTRAINT`` when a resolved sequence is
longer than the table. Train and eval behave identically, and the addition
is performed in the input dtype.
        """
        ...
    @overload
    def pos_embed(self, max_len: int, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Add a learned position vector to every position of a sequence.

        A learned absolute position encoding, added to the sequence:

```text
out[b, t, :] = x[b, t, :] + weight[t, :]
```

``x`` is a ``[B, T, D]`` sequence of ``T`` positions with ``D`` features;
the same position vector is added to every example in the batch. The
parameter ``weight`` has shape ``[max_len, D]`` and is initialized from a
normal distribution with standard deviation 0.02, the convention for
transformer position tables. Only the first ``T`` rows take part in the
forward pass, so only those rows receive a gradient; the remaining rows
are kept so that the same module can encode longer sequences after a
re-resolve.

``max_len`` is a capacity, not a shape: the resolver only requires
``T <= max_len`` and reports ``E_CONSTRAINT`` when a resolved sequence is
longer than the table. Train and eval behave identically, and the addition
is performed in the input dtype.
        """
        ...
    @overload
    def pretrained(self, x: Symbol, source: str, *, output: str = "features", component: str = "", config: str = "", provider: str = "", sha256: str = "", layer: str = "", layers: str | Sequence[str] = (), readout: str = "", revision: str | None = None, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> tuple[Symbol, ...]:
        """Load a pretrained network from disk or the Hugging Face Hub as one frozen node.

        Wraps a checkpoint whose architecture is defined by its own configuration.

The source's ``config.json`` selects the implementation: a ``model_type``
is built by ``transformers`` (``AutoModel``, the ``*ForCausalLM`` /
``*ForImageClassification`` heads for ``output="logits"``, or the
``<Model>VisionModel`` / ``<Model>TextModel`` tower named by
``component``), and a timm ``architecture`` is built by ``timm``. HNDL
does not describe these layouts; it traces the model on PyTorch's meta
device to learn the output shape, then loads the weights at build time.

Text models consume token ids: declare the graph input as ``[B, T]`` with
``input_dtype="int64"``. Vision models consume ``[B, C, H, W]`` at the
checkpoint's native resolution, which the relation fixes. The wrapped
model is frozen and kept in eval mode by default; pass ``trainable=True``
to fine-tune it, which also lets ``model.train()`` reach it. Weights are
loaded in float32 and cast to the plan dtype. Requires the optional
``hndl[pretrained]`` extra.

The plan records the resolved ``revision`` so a restored plan fails
(``E_CONSTRAINT``) if the source now points at a different checkpoint.

A local ``.pth`` state dict describes no architecture, so it names one the
host registered as trusted Python:
``registry.pretrained_provider("vgg16", build)`` binds a zero-argument
callable returning the ``nn.Module``, and configuration may only name an
already registered provider. Such a source is written
``pretrained("/path/weights.pth", provider="vgg16", sha256="<64 hex>",
layer="features.16")``. The ``sha256`` is required, is verified against the
file at resolution and again before loading, and the weights are read with
``torch.load(..., weights_only=True)``, which unpickles no objects; keys
must match exactly (``strict=True``). ``layer`` names a submodule by its
dotted ``named_modules()`` path and returns that submodule's output through
a forward hook, stopping the pass there; omitted, the node returns the
model's own output. A registered provider defaults to consuming floating-point
tensors, but may declare ``contract="ids"`` (rank 2 ``[B, T]`` ``int64`` token IDs)
to consume integer sequences, and may register an optional ``shape_fn`` callback
to resolve output shapes directly without meta-device tracing.

``layers=("layer1", "layer2", "layer3")`` returns several intermediates
from *one* forward pass. The node gains one output port per entry ---
``out0``, ``out1``, ``out2`` in the order written --- each carrying that
submodule's own output at its native shape, with no pooling and no
concatenation::

    f1, f2, f3 = pretrained("/path/weights.pth", provider="resnet18",
                            sha256="<64 hex>",
                            layers=("layer1", "layer2", "layer3"))

A hook on every requested submodule captures its output and the pass
unwinds once the last of them has run, so the unused tail of the network
never executes. Each captured tensor is cloned: an ``nn.ReLU(inplace=True)``
or a residual ``+=`` further along the pass would otherwise overwrite the
values the hook saw --- silently, or, where something saved that tensor for
backward, as a version-counter failure. The clone is differentiable, so
every output carries gradients to the graph input and supports second
derivatives. A submodule that runs more than once before the pass stops
fails with ``E_PRETRAINED`` naming it, rather than returning one of its
calls at random; name the block that contains it instead. A one-entry
``layers=("layer1",)`` is allowed and returns a one-tuple, which --- like
any multi-output call --- clears the current tensor, so the next operation
must name its input. Duplicate entries, an empty entry, and an unknown
submodule each fail with ``E_PRETRAINED``; ``layers=``, ``layer=`` and
``readout=`` are mutually exclusive, and like them ``layers=`` applies to
provider checkpoints only, never to transformers or timm sources.

``readout=`` names host code instead of a submodule, for checkpoints whose
useful tensor comes from a method rather than ``forward``. The host binds
named ``callable(model, x)`` readouts to the provider, and configuration may
only name one of them::

    registry.pretrained_provider("dinov2_vits14", build_dinov2, readouts={
        "patch_tokens": lambda m, x: m.forward_features(x)["x_norm_patchtokens"],
        "layers_2_5_8_11": lambda m, x: torch.cat(
            m.get_intermediate_layers(x, n=(2, 5, 8, 11), reshape=True, norm=True), dim=1),
    })

which a network then selects with
``pretrained("/path/dinov2_vits14.pth", provider="dinov2_vits14",
sha256="<64 hex>", readout="patch_tokens")``. Readouts can also be added to
an existing provider with
``registry.pretrained_readout("dinov2_vits14", "cls_token", fn)``. A readout
must return exactly one tensor --- concatenate or stack several inside the
readout, or register one readout per tensor --- and it runs during
resolution on PyTorch's meta device, so it must be a pure function of
``(model, x)`` that touches no real data. ``readout=`` and ``layer=`` are
mutually exclusive, an unknown readout name fails with ``E_PRETRAINED``
listing the ones registered for that provider, and neither applies to
transformers or timm checkpoints, which select ``output=``.
        """
        ...
    @overload
    def pretrained(self, source: str, *, output: str = "features", component: str = "", config: str = "", provider: str = "", sha256: str = "", layer: str = "", layers: str | Sequence[str] = (), readout: str = "", revision: str | None = None, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> tuple[Symbol, ...]:
        """Load a pretrained network from disk or the Hugging Face Hub as one frozen node.

        Wraps a checkpoint whose architecture is defined by its own configuration.

The source's ``config.json`` selects the implementation: a ``model_type``
is built by ``transformers`` (``AutoModel``, the ``*ForCausalLM`` /
``*ForImageClassification`` heads for ``output="logits"``, or the
``<Model>VisionModel`` / ``<Model>TextModel`` tower named by
``component``), and a timm ``architecture`` is built by ``timm``. HNDL
does not describe these layouts; it traces the model on PyTorch's meta
device to learn the output shape, then loads the weights at build time.

Text models consume token ids: declare the graph input as ``[B, T]`` with
``input_dtype="int64"``. Vision models consume ``[B, C, H, W]`` at the
checkpoint's native resolution, which the relation fixes. The wrapped
model is frozen and kept in eval mode by default; pass ``trainable=True``
to fine-tune it, which also lets ``model.train()`` reach it. Weights are
loaded in float32 and cast to the plan dtype. Requires the optional
``hndl[pretrained]`` extra.

The plan records the resolved ``revision`` so a restored plan fails
(``E_CONSTRAINT``) if the source now points at a different checkpoint.

A local ``.pth`` state dict describes no architecture, so it names one the
host registered as trusted Python:
``registry.pretrained_provider("vgg16", build)`` binds a zero-argument
callable returning the ``nn.Module``, and configuration may only name an
already registered provider. Such a source is written
``pretrained("/path/weights.pth", provider="vgg16", sha256="<64 hex>",
layer="features.16")``. The ``sha256`` is required, is verified against the
file at resolution and again before loading, and the weights are read with
``torch.load(..., weights_only=True)``, which unpickles no objects; keys
must match exactly (``strict=True``). ``layer`` names a submodule by its
dotted ``named_modules()`` path and returns that submodule's output through
a forward hook, stopping the pass there; omitted, the node returns the
model's own output. A registered provider defaults to consuming floating-point
tensors, but may declare ``contract="ids"`` (rank 2 ``[B, T]`` ``int64`` token IDs)
to consume integer sequences, and may register an optional ``shape_fn`` callback
to resolve output shapes directly without meta-device tracing.

``layers=("layer1", "layer2", "layer3")`` returns several intermediates
from *one* forward pass. The node gains one output port per entry ---
``out0``, ``out1``, ``out2`` in the order written --- each carrying that
submodule's own output at its native shape, with no pooling and no
concatenation::

    f1, f2, f3 = pretrained("/path/weights.pth", provider="resnet18",
                            sha256="<64 hex>",
                            layers=("layer1", "layer2", "layer3"))

A hook on every requested submodule captures its output and the pass
unwinds once the last of them has run, so the unused tail of the network
never executes. Each captured tensor is cloned: an ``nn.ReLU(inplace=True)``
or a residual ``+=`` further along the pass would otherwise overwrite the
values the hook saw --- silently, or, where something saved that tensor for
backward, as a version-counter failure. The clone is differentiable, so
every output carries gradients to the graph input and supports second
derivatives. A submodule that runs more than once before the pass stops
fails with ``E_PRETRAINED`` naming it, rather than returning one of its
calls at random; name the block that contains it instead. A one-entry
``layers=("layer1",)`` is allowed and returns a one-tuple, which --- like
any multi-output call --- clears the current tensor, so the next operation
must name its input. Duplicate entries, an empty entry, and an unknown
submodule each fail with ``E_PRETRAINED``; ``layers=``, ``layer=`` and
``readout=`` are mutually exclusive, and like them ``layers=`` applies to
provider checkpoints only, never to transformers or timm sources.

``readout=`` names host code instead of a submodule, for checkpoints whose
useful tensor comes from a method rather than ``forward``. The host binds
named ``callable(model, x)`` readouts to the provider, and configuration may
only name one of them::

    registry.pretrained_provider("dinov2_vits14", build_dinov2, readouts={
        "patch_tokens": lambda m, x: m.forward_features(x)["x_norm_patchtokens"],
        "layers_2_5_8_11": lambda m, x: torch.cat(
            m.get_intermediate_layers(x, n=(2, 5, 8, 11), reshape=True, norm=True), dim=1),
    })

which a network then selects with
``pretrained("/path/dinov2_vits14.pth", provider="dinov2_vits14",
sha256="<64 hex>", readout="patch_tokens")``. Readouts can also be added to
an existing provider with
``registry.pretrained_readout("dinov2_vits14", "cls_token", fn)``. A readout
must return exactly one tensor --- concatenate or stack several inside the
readout, or register one readout per tensor --- and it runs during
resolution on PyTorch's meta device, so it must be a pure function of
``(model, x)`` that touches no real data. ``readout=`` and ``layer=`` are
mutually exclusive, an unknown readout name fails with ``E_PRETRAINED``
listing the ones registered for that provider, and neither applies to
transformers or timm checkpoints, which select ``output=``.
        """
        ...
    @overload
    def product_key_experts(self, x: Symbol, subkeys: int, *, heads: int = 4, top_k: int = 8, key_dim: int = 32, activation: str = "gelu", query_norm: str = "layer_norm", eps: float = 1e-06, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """O(sqrt(N)) 2D product-key routing over N = subkeys**2 sparse singleton rank-1 experts (PEER).

        Parameter Efficient Expert Retrieval (PEER, arXiv:2407.04153) layer
performing exact $O(\sqrt{N})$ 2D product-key top-k routing over
$N = \text{subkeys}^2$ singleton rank-1 experts.

For each input token $x \in \mathbb{R}^D$:

```text
q = query_norm(query_proj(x).view(..., heads, key_dim))
q1, q2 = split(q, key_dim // 2, dim=-1)
s1 = q1 @ keys_a.T                                # [..., heads, subkeys]
s2 = q2 @ keys_b.T                                # [..., heads, subkeys]
top_scores, idx = product_key_topk(s1, s2, top_k) # exact global top-k of N = subkeys**2 sums
PEER(x) = sum_{h=1..heads} sum_{m=1..top_k} softmax_m(top_scores[h, m])
          * act(u_weights[idx[h, m]] . x) * v_weights[idx[h, m]]
```

Taking the top $k_{\text{sub}} = \min(\text{top\_k}, \text{subkeys})$
entries from each sub-key bank, forming their $k_{\text{sub}}^2$ Cartesian
sums, and selecting the top ``top_k`` pairs is mathematically guaranteed to
return the exact global top-``top_k`` composite keys among all
$N = \text{subkeys}^2$ product keys while reducing router cost from $O(N)$
to $O(\sqrt{N})$.

Only the ``heads * top_k`` retrieved rows of ``u_weights[N, D]`` and
``v_weights[N, D]`` are fetched via ``F.embedding`` per token, allowing
scaling to millions of singleton experts (e.g., ``subkeys=1024`` for
$N = 1,048,576$) with sparse compute and active parameters.

Operates independently per token on ``[B, D]`` and ``[B, T, D]`` inputs
(tokenwise streaming-safe with zero ``InferenceCache`` overhead).
        """
        ...
    @overload
    def product_key_experts(self, subkeys: int, *, heads: int = 4, top_k: int = 8, key_dim: int = 32, activation: str = "gelu", query_norm: str = "layer_norm", eps: float = 1e-06, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """O(sqrt(N)) 2D product-key routing over N = subkeys**2 sparse singleton rank-1 experts (PEER).

        Parameter Efficient Expert Retrieval (PEER, arXiv:2407.04153) layer
performing exact $O(\sqrt{N})$ 2D product-key top-k routing over
$N = \text{subkeys}^2$ singleton rank-1 experts.

For each input token $x \in \mathbb{R}^D$:

```text
q = query_norm(query_proj(x).view(..., heads, key_dim))
q1, q2 = split(q, key_dim // 2, dim=-1)
s1 = q1 @ keys_a.T                                # [..., heads, subkeys]
s2 = q2 @ keys_b.T                                # [..., heads, subkeys]
top_scores, idx = product_key_topk(s1, s2, top_k) # exact global top-k of N = subkeys**2 sums
PEER(x) = sum_{h=1..heads} sum_{m=1..top_k} softmax_m(top_scores[h, m])
          * act(u_weights[idx[h, m]] . x) * v_weights[idx[h, m]]
```

Taking the top $k_{\text{sub}} = \min(\text{top\_k}, \text{subkeys})$
entries from each sub-key bank, forming their $k_{\text{sub}}^2$ Cartesian
sums, and selecting the top ``top_k`` pairs is mathematically guaranteed to
return the exact global top-``top_k`` composite keys among all
$N = \text{subkeys}^2$ product keys while reducing router cost from $O(N)$
to $O(\sqrt{N})$.

Only the ``heads * top_k`` retrieved rows of ``u_weights[N, D]`` and
``v_weights[N, D]`` are fetched via ``F.embedding`` per token, allowing
scaling to millions of singleton experts (e.g., ``subkeys=1024`` for
$N = 1,048,576$) with sparse compute and active parameters.

Operates independently per token on ``[B, D]`` and ``[B, T, D]`` inputs
(tokenwise streaming-safe with zero ``InferenceCache`` overhead).
        """
        ...
    @overload
    def quantize(self, x: Symbol, mode: str = "bsq", *, levels: int | Sequence[int] = (), num_codes: int = 256, stages: int = 1, eps: float = 1e-06, return_indices: bool = False, bits: int = 8, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> tuple[Symbol, ...]:
        """Differentiable Straight-Through Estimator (STE) quantization supporting BSQ, LFQ, FSQ, Residual VQ, and per-token AbsMax.

        Differentiable Straight-Through Estimator (STE) quantization on the last
axis of rank 2--5 tensors ``x[B, ..., D]``.

Five unified modes cover parameter-free bitwise/scalar/activation
quantizers and learned multi-stage residual codebooks:

- **``mode="bsq"`` (Binary Spherical Quantization, Infinity arXiv:2412.04431)**:
  L2-normalizes ``u = x / (||x||_2 + eps)``, quantizes each coordinate to
  ``q = sign_{>=0}(u) / sqrt(D)`` (where ``>= 0 -> +1`` and ``< 0 -> -1``),
  and applies the STE ``out = u + (q - u).detach()``. Zero parameters.
- **``mode="lfq"`` (Lookup-Free Quantization)**:
  quantizes ``q = sign_{>=0}(x)`` in ``{-1, +1}`` with STE
  ``out = x + (q - x).detach()``. Zero parameters.
- **``mode="fsq"`` (Finite Scalar Quantization)**:
  requires ``levels`` of length ``D`` with each ``L_i >= 2``. Sets
  ``half = (L - 1) / 2``, bounds via ``z_norm = tanh(x)``, rounds shifted
  bins ``bin = round(half * z_norm + half)`` in ``[0, L - 1]``, rescales
  ``q = (bin - half) / half`` in ``[-1, 1]``, and applies STE
  ``out = z_norm + (q - z_norm).detach()``. Zero parameters.
- **``mode="vq"`` (Vector Quantization / Residual VQ, VAR & Mimi Split-RVQ)**:
  learns ``codebooks`` of shape ``[stages, num_codes, D]`` (parameter role
  ``embedding``). Sequentially matches the nearest L2 entry ``e_{s, k*}``
  to residual ``r_s``, accumulates ``q += e_{s, k*}``, updates
  ``r_{s+1} = r_s - e_{s, k*}``, and returns STE ``out = x + (q - x).detach()``.
- **``mode="absmax"`` (Per-Token Symmetric Activation Quantization, BitNet b1.58 arXiv:2504.12285)**:
  computes per-token symmetric scale ``scale = max(|x|, dim=-1, keepdim=True).clamp(min=eps) / Q_max``
  with ``Q_max = 2^(bits - 1) - 1`` (default ``bits=8``, ``Q_max=127``),
  rounds ``q_int = round(clamp(x / scale, -Q_max, Q_max))``, rescales
  ``q = q_int * scale``, and returns STE ``out = x + (q - x).detach()``.
  Zero parameters.

**Discrete indices.** Setting ``return_indices=True`` emits ``(out, indices)``
where ``indices`` is ``int64``:

- ``bsq`` / ``lfq``: ``[B, ..., D]`` binary bits in ``{0, 1}``.
- ``fsq``: ``[B, ..., D]`` integer bins in ``[0, L_i - 1]``.
- ``absmax``: ``[B, ..., D]`` signed integer codes in ``[-Q_max, Q_max]``.
- ``vq`` (``stages == 1``): ``[B, ...]`` codebook ids in ``[0, num_codes - 1]``
  (requires input rank ``>= 3`` so ``indices`` has rank ``>= 2``).
- ``vq`` (``stages > 1``): ``[B, ..., stages]`` per-stage codebook ids.

The operator is strictly tokenwise along every non-feature axis and is safe
for incremental ``InferenceCache`` streaming.
        """
        ...
    @overload
    def quantize(self, mode: str = "bsq", *, levels: int | Sequence[int] = (), num_codes: int = 256, stages: int = 1, eps: float = 1e-06, return_indices: bool = False, bits: int = 8, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> tuple[Symbol, ...]:
        """Differentiable Straight-Through Estimator (STE) quantization supporting BSQ, LFQ, FSQ, Residual VQ, and per-token AbsMax.

        Differentiable Straight-Through Estimator (STE) quantization on the last
axis of rank 2--5 tensors ``x[B, ..., D]``.

Five unified modes cover parameter-free bitwise/scalar/activation
quantizers and learned multi-stage residual codebooks:

- **``mode="bsq"`` (Binary Spherical Quantization, Infinity arXiv:2412.04431)**:
  L2-normalizes ``u = x / (||x||_2 + eps)``, quantizes each coordinate to
  ``q = sign_{>=0}(u) / sqrt(D)`` (where ``>= 0 -> +1`` and ``< 0 -> -1``),
  and applies the STE ``out = u + (q - u).detach()``. Zero parameters.
- **``mode="lfq"`` (Lookup-Free Quantization)**:
  quantizes ``q = sign_{>=0}(x)`` in ``{-1, +1}`` with STE
  ``out = x + (q - x).detach()``. Zero parameters.
- **``mode="fsq"`` (Finite Scalar Quantization)**:
  requires ``levels`` of length ``D`` with each ``L_i >= 2``. Sets
  ``half = (L - 1) / 2``, bounds via ``z_norm = tanh(x)``, rounds shifted
  bins ``bin = round(half * z_norm + half)`` in ``[0, L - 1]``, rescales
  ``q = (bin - half) / half`` in ``[-1, 1]``, and applies STE
  ``out = z_norm + (q - z_norm).detach()``. Zero parameters.
- **``mode="vq"`` (Vector Quantization / Residual VQ, VAR & Mimi Split-RVQ)**:
  learns ``codebooks`` of shape ``[stages, num_codes, D]`` (parameter role
  ``embedding``). Sequentially matches the nearest L2 entry ``e_{s, k*}``
  to residual ``r_s``, accumulates ``q += e_{s, k*}``, updates
  ``r_{s+1} = r_s - e_{s, k*}``, and returns STE ``out = x + (q - x).detach()``.
- **``mode="absmax"`` (Per-Token Symmetric Activation Quantization, BitNet b1.58 arXiv:2504.12285)**:
  computes per-token symmetric scale ``scale = max(|x|, dim=-1, keepdim=True).clamp(min=eps) / Q_max``
  with ``Q_max = 2^(bits - 1) - 1`` (default ``bits=8``, ``Q_max=127``),
  rounds ``q_int = round(clamp(x / scale, -Q_max, Q_max))``, rescales
  ``q = q_int * scale``, and returns STE ``out = x + (q - x).detach()``.
  Zero parameters.

**Discrete indices.** Setting ``return_indices=True`` emits ``(out, indices)``
where ``indices`` is ``int64``:

- ``bsq`` / ``lfq``: ``[B, ..., D]`` binary bits in ``{0, 1}``.
- ``fsq``: ``[B, ..., D]`` integer bins in ``[0, L_i - 1]``.
- ``absmax``: ``[B, ..., D]`` signed integer codes in ``[-Q_max, Q_max]``.
- ``vq`` (``stages == 1``): ``[B, ...]`` codebook ids in ``[0, num_codes - 1]``
  (requires input rank ``>= 3`` so ``indices`` has rank ``>= 2``).
- ``vq`` (``stages > 1``): ``[B, ..., stages]`` per-stage codebook ids.

The operator is strictly tokenwise along every non-feature axis and is safe
for incremental ``InferenceCache`` streaming.
        """
        ...
    def query_merge(self, *x: Symbol, input_count: int = ..., norm: str = "rms_norm", eps: float = 1e-06, temperature: float = 1.0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Content-dependent softmax attention pooling across equal-shape branch or depth tensors.

        Content-dependent softmax attention pooling across ``input_count``
equal-shape branch tensors ``x_0, ..., x_{K-1}`` of shape ``[B, ..., D]``,
implementing the depth-wise Attention Residuals (AttnRes, Kimi Team 2026)
primitive.

```text
V = stack([x_0, ..., x_{K-1}], dim=-2)       # [B, ..., K, D]
K = RMSNorm(V, eps) if norm == "rms_norm" else V
alpha = softmax((K @ query) / temperature, dim=-1)   # [B, ..., K]
out = sum_i alpha[..., i] * x_i              # [B, ..., D]
```

The sole learned parameter is the pseudo-query vector ``query`` of shape
``[D]`` (role ``residual_gate``), initialized to zeros so that training
starts with uniform ``1/K`` weights across all branches, preventing early
depth collapse. Key normalization (``norm="rms_norm"`` by default) stops
branches with larger activation norms from dominating the softmax logits.

Normalization, scoring, softmax, and weighted summation accumulate in
``float32`` (or ``float64`` for ``float64`` inputs) before casting back to
the input dtype, supporting ``float16``/``bfloat16`` stability,
``torch.autograd.forward_ad``, and ``torch.compile(fullgraph=True)``.
There are no buffers, train and eval behave identically, and pooling acts
independently per token so sequence graphs remain streaming-safe.
        """
        ...
    @overload
    def quick_gelu(self, x: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """CLIP's fast GELU approximation, x * sigmoid(1.702 * x).

        Elementwise ``out = x * sigmoid(1.702 * x)``.

This is the "quick GELU" used by OpenAI's CLIP and by the models derived
from it. The logistic curve approximates the Gaussian cumulative
distribution function, so the result tracks `gelu` within about 1e-2 in
absolute value while costing one sigmoid instead of an erf. A model
trained with this activation must keep it: it is close to, but not
numerically interchangeable with, `gelu`.

The operator is elementwise and shape preserving on ``[B, F]``,
``[B, T, D]`` and ``[B, C, H, W]`` tensors, has no parameters and behaves
identically in train and eval mode. It is computed out of place in the
input dtype; the 1.702 coefficient is applied as a plain multiply, so
float16 and bfloat16 activations are never silently upcast.
        """
        ...
    @overload
    def quick_gelu(self, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """CLIP's fast GELU approximation, x * sigmoid(1.702 * x).

        Elementwise ``out = x * sigmoid(1.702 * x)``.

This is the "quick GELU" used by OpenAI's CLIP and by the models derived
from it. The logistic curve approximates the Gaussian cumulative
distribution function, so the result tracks `gelu` within about 1e-2 in
absolute value while costing one sigmoid instead of an erf. A model
trained with this activation must keep it: it is close to, but not
numerically interchangeable with, `gelu`.

The operator is elementwise and shape preserving on ``[B, F]``,
``[B, T, D]`` and ``[B, C, H, W]`` tensors, has no parameters and behaves
identically in train and eval mode. It is computed out of place in the
input dtype; the 1.702 coefficient is applied as a plain multiply, so
float16 and bfloat16 activations are never silently upcast.
        """
        ...
    @overload
    def relu(self, x: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Rectified linear unit, max(x, 0).

        Out-of-place ReLU; shared branches are never mutated.
        """
        ...
    @overload
    def relu(self, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Rectified linear unit, max(x, 0).

        Out-of-place ReLU; shared branches are never mutated.
        """
        ...
    @overload
    def repeat(self, x: Symbol, repeats: int, dim: int = 1, *, interleave: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Repeat or tile a tensor along one axis, including the symbolic batch axis.

        Repeats a tensor ``repeats`` times along axis ``dim`` across ranks 2--5.

When ``interleave=False`` (default), tiles the full axis blockwise via
``x.repeat(...)`` (e.g. ``[a, b] -> [a, b, a, b]``). When
``interleave=True``, repeats each slice consecutively via
``x.repeat_interleave(repeats, dim=dim)`` (e.g. ``[a, b] -> [a, a, b, b]``).

When ``dim`` resolves to axis 0 (the batch axis), the output carries the
multiplied symbolic batch dimension ``(repeats * m)*B`` (matching
`fold_batch`). In particular, ``repeat(bias, N, dim=0, interleave=True)``
maps ``[B, H, N, N] -> [N*B, H, N, N]`` so sample ``b``'s bias aligns with
every ``(b, i)`` slice produced by ``fold_batch(z, 1)``.

Shape inference is fully bidirectional on every axis (including symbolic
batch multiples): an output extent not divisible by ``repeats`` fails with
``E_CONSTRAINT`` at resolution time. Stateless with zero parameters and
zero FLOPs; supports ``torch.compile(fullgraph=True)``, ``torch.export``,
and forward-mode AD.
        """
        ...
    @overload
    def repeat(self, repeats: int, dim: int = 1, *, interleave: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Repeat or tile a tensor along one axis, including the symbolic batch axis.

        Repeats a tensor ``repeats`` times along axis ``dim`` across ranks 2--5.

When ``interleave=False`` (default), tiles the full axis blockwise via
``x.repeat(...)`` (e.g. ``[a, b] -> [a, b, a, b]``). When
``interleave=True``, repeats each slice consecutively via
``x.repeat_interleave(repeats, dim=dim)`` (e.g. ``[a, b] -> [a, a, b, b]``).

When ``dim`` resolves to axis 0 (the batch axis), the output carries the
multiplied symbolic batch dimension ``(repeats * m)*B`` (matching
`fold_batch`). In particular, ``repeat(bias, N, dim=0, interleave=True)``
maps ``[B, H, N, N] -> [N*B, H, N, N]`` so sample ``b``'s bias aligns with
every ``(b, i)`` slice produced by ``fold_batch(z, 1)``.

Shape inference is fully bidirectional on every axis (including symbolic
batch multiples): an output extent not divisible by ``repeats`` fails with
``E_CONSTRAINT`` at resolution time. Stateless with zero parameters and
zero FLOPs; supports ``torch.compile(fullgraph=True)``, ``torch.export``,
and forward-mode AD.
        """
        ...
    @overload
    def resblock(self, x: Symbol, out_channels: int | None = None, *, in_channels: int | None = None, stride: int = 1, norm: str = "batch_norm", groups: int = 8, kind: str = "basic", bottleneck_ratio: int = 4, activation: str = "relu", name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Residual basic block: two 3x3 convolutions with a normalized shortcut.

        The ResNet *basic block* on ``[B, C, H, W]`` images:

```text
y = norm2(conv2(relu(norm1(conv1(x)))))
out = relu(y + shortcut(x))
```

Both convolutions use a 3x3 kernel with padding 1; only ``conv1`` carries
the stride, so height and width map as
``H_out = floor((H_in + 2 - 3) / stride) + 1``, which equals
``ceil(H_in / stride)`` — stride 1 preserves the spatial extent and
stride 2 halves it (rounding up).

The shortcut is an ``nn.Identity`` when ``stride == 1`` and the channel
count is unchanged. Otherwise it is an ``nn.Sequential`` of a 1x1
convolution with the same stride followed by its own normalization, so
the residual sum is well defined. Submodules are named ``conv1``,
``norm1``, ``conv2``, ``norm2`` and ``shortcut``; parameter targets for
``init`` and ``trainable`` use those paths, for example
``init={"norm2.weight": 0}`` for a zero-initialized residual branch.

``norm="batch_norm"`` keeps running mean and variance buffers, so train
and eval mode differ: training normalizes with the statistics of the
current batch and updates the buffers, while evaluation uses the stored
running statistics. ``norm="group_norm"`` normalizes ``groups`` channel
groups per example and behaves identically in both modes; ``groups`` must
divide the channel count. ``norm="none"`` gives a plain residual
convolution block — no normalization at all — and in that case the
convolutions carry a learned bias, which the normalized variants omit
because the following normalization would cancel it.

Convolutions and normalizations run in the plan's compute dtype; batch
normalization accumulates its batch statistics in that dtype as PyTorch
does, so ``float16`` plans inherit the usual reduced-precision behavior.
        """
        ...
    @overload
    def resblock(self, out_channels: int | None = None, *, in_channels: int | None = None, stride: int = 1, norm: str = "batch_norm", groups: int = 8, kind: str = "basic", bottleneck_ratio: int = 4, activation: str = "relu", name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Residual basic block: two 3x3 convolutions with a normalized shortcut.

        The ResNet *basic block* on ``[B, C, H, W]`` images:

```text
y = norm2(conv2(relu(norm1(conv1(x)))))
out = relu(y + shortcut(x))
```

Both convolutions use a 3x3 kernel with padding 1; only ``conv1`` carries
the stride, so height and width map as
``H_out = floor((H_in + 2 - 3) / stride) + 1``, which equals
``ceil(H_in / stride)`` — stride 1 preserves the spatial extent and
stride 2 halves it (rounding up).

The shortcut is an ``nn.Identity`` when ``stride == 1`` and the channel
count is unchanged. Otherwise it is an ``nn.Sequential`` of a 1x1
convolution with the same stride followed by its own normalization, so
the residual sum is well defined. Submodules are named ``conv1``,
``norm1``, ``conv2``, ``norm2`` and ``shortcut``; parameter targets for
``init`` and ``trainable`` use those paths, for example
``init={"norm2.weight": 0}`` for a zero-initialized residual branch.

``norm="batch_norm"`` keeps running mean and variance buffers, so train
and eval mode differ: training normalizes with the statistics of the
current batch and updates the buffers, while evaluation uses the stored
running statistics. ``norm="group_norm"`` normalizes ``groups`` channel
groups per example and behaves identically in both modes; ``groups`` must
divide the channel count. ``norm="none"`` gives a plain residual
convolution block — no normalization at all — and in that case the
convolutions carry a learned bias, which the normalized variants omit
because the following normalization would cancel it.

Convolutions and normalizations run in the plan's compute dtype; batch
normalization accumulates its batch statistics in that dtype as PyTorch
does, so ``float16`` plans inherit the usual reduced-precision behavior.
        """
        ...
    @overload
    def reshape(self, x: Symbol, shape: int | Sequence[int] = (), *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """View the tensor with new non-batch dimensions, preserving the element count.

        Returns ``x.reshape(batch, *shape)``. The batch axis is never reshaped.
Give the leading dimensions positionally, ``reshape(512, 4, 4)``, or as
``shape=(512, 4, 4)``; exactly one omitted factor can be solved from the
element count. Three leading dimensions fix an image ``[B, C, H, W]``;
shorter prefixes take their rank from the neighbouring operations. The
plan records the full resolved shape.
        """
        ...
    @overload
    def reshape(self, shape: int | Sequence[int] = (), *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """View the tensor with new non-batch dimensions, preserving the element count.

        Returns ``x.reshape(batch, *shape)``. The batch axis is never reshaped.
Give the leading dimensions positionally, ``reshape(512, 4, 4)``, or as
``shape=(512, 4, 4)``; exactly one omitted factor can be solved from the
element count. Three leading dimensions fix an image ``[B, C, H, W]``;
shorter prefixes take their rank from the neighbouring operations. The
plan records the full resolved shape.
        """
        ...
    @overload
    def rfft(self, x: Symbol, dims: int | Sequence[int] = (-1,), *, modes: int | Sequence[int] = (), norm: str = "ortho", name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> tuple[Symbol, ...]:
        """Real-valued N-D Fast Fourier Transform returning split (real, imag) tensors with optional low-frequency mode truncation.

        Real-valued N-dimensional Fast Fourier Transform (`torch.fft.rfftn`) returning
a pair of real tensors ``(real, imag)`` so HNDL graphs never introduce complex
IR dtypes.

Supports ranks 2 through 5 and arbitrary non-batch subsets ``dims`` (1D, 2D,
3D, or 4D transforms). Along ``dims = (d_0, ..., d_{K-1})``:

- **Untruncated (``modes=()``)**: keeps the full ``rfftn`` spectrum with
  extent ``x.shape[d_j]`` on preceding axes ``j < K - 1`` and
  ``x.shape[d_{K-1}] // 2 + 1`` on the final real-FFT axis ``d_{K-1}``.
- **Truncated (``modes=(m_0, ..., m_{K-1})``)**: keeps the lowest ``m_j``
  frequency modes on each axis using the exact FNO two-sided convention:
  - Final axis ``d_{K-1}`` (non-negative half-spectrum): keeps ``[:m]``
    (frequencies ``0, +1, ..., m - 1``), requiring ``1 <= m <= N // 2 + 1``.
  - Preceding full-FFT axes ``d_j`` (``j < K - 1``): keeps
    ``pos = (m + 1) // 2`` non-negative modes ``[:pos]`` concatenated with
    ``neg = m // 2`` negative modes ``[-neg:]`` (frequencies
    ``0..+(pos-1)`` followed by ``-neg..-1``), requiring ``1 <= m <= N``.
    When ``m == N`` this is the exact identity; when ``m == 2 * modes1`` in
    2D FNO, ``[:modes1]`` and ``[-modes1:]`` are packed contiguously into
    one axis of length ``2 * modes1``.

``irfft`` inverts this layout exactly by zero-padding between ``[:pos]`` and
``[pos:]`` on preceding axes and on the right of the final axis.

Reduced-precision inputs (``float16`` / ``bfloat16``) are promoted internally
to ``float32`` before ``torch.fft.rfftn`` and cast back to ``x.dtype`` on
exit, avoiding CUDA cuFFT's power-of-2 half-precision restriction while
preserving exact dtype contracts. Stateless, zero parameters, compatible with
reverse-mode autograd, forward-mode AD (``fwAD``), ``torch.compile``,
``prepare_for_export``, and standalone PyTorch export.
        """
        ...
    @overload
    def rfft(self, dims: int | Sequence[int] = (-1,), *, modes: int | Sequence[int] = (), norm: str = "ortho", name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> tuple[Symbol, ...]:
        """Real-valued N-D Fast Fourier Transform returning split (real, imag) tensors with optional low-frequency mode truncation.

        Real-valued N-dimensional Fast Fourier Transform (`torch.fft.rfftn`) returning
a pair of real tensors ``(real, imag)`` so HNDL graphs never introduce complex
IR dtypes.

Supports ranks 2 through 5 and arbitrary non-batch subsets ``dims`` (1D, 2D,
3D, or 4D transforms). Along ``dims = (d_0, ..., d_{K-1})``:

- **Untruncated (``modes=()``)**: keeps the full ``rfftn`` spectrum with
  extent ``x.shape[d_j]`` on preceding axes ``j < K - 1`` and
  ``x.shape[d_{K-1}] // 2 + 1`` on the final real-FFT axis ``d_{K-1}``.
- **Truncated (``modes=(m_0, ..., m_{K-1})``)**: keeps the lowest ``m_j``
  frequency modes on each axis using the exact FNO two-sided convention:
  - Final axis ``d_{K-1}`` (non-negative half-spectrum): keeps ``[:m]``
    (frequencies ``0, +1, ..., m - 1``), requiring ``1 <= m <= N // 2 + 1``.
  - Preceding full-FFT axes ``d_j`` (``j < K - 1``): keeps
    ``pos = (m + 1) // 2`` non-negative modes ``[:pos]`` concatenated with
    ``neg = m // 2`` negative modes ``[-neg:]`` (frequencies
    ``0..+(pos-1)`` followed by ``-neg..-1``), requiring ``1 <= m <= N``.
    When ``m == N`` this is the exact identity; when ``m == 2 * modes1`` in
    2D FNO, ``[:modes1]`` and ``[-modes1:]`` are packed contiguously into
    one axis of length ``2 * modes1``.

``irfft`` inverts this layout exactly by zero-padding between ``[:pos]`` and
``[pos:]`` on preceding axes and on the right of the final axis.

Reduced-precision inputs (``float16`` / ``bfloat16``) are promoted internally
to ``float32`` before ``torch.fft.rfftn`` and cast back to ``x.dtype`` on
exit, avoiding CUDA cuFFT's power-of-2 half-precision restriction while
preserving exact dtype contracts. Stateless, zero parameters, compatible with
reverse-mode autograd, forward-mode AD (``fwAD``), ``torch.compile``,
``prepare_for_export``, and standalone PyTorch export.
        """
        ...
    @overload
    def rms_norm(self, x: Symbol, *, eps: float = 1e-06, affine: bool = True, zero_centered: bool = False, channel_first: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Scale the last axis (or channel axis 1 when channel_first=True) by its root-mean-square, with a learned per-feature gain.

        Root-mean-square normalization of the last axis ``D`` (default) or the
channel axis ``C`` (axis 1) when ``channel_first=True``: the cheaper half
of `layer_norm` that rescales without re-centering.

```text
out = x / sqrt(mean(x^2, dim=-1) + eps) * weight      # channel_first=False
out = x / sqrt(mean(x^2, dim=1)  + eps) * weight      # channel_first=True (4D/5D)
```

With ``channel_first=False`` (default), statistics are taken over the last
axis only, so a ``[B, D]`` input normalizes each example and a
``[B, T, D]`` sequence normalizes each position independently.

With ``channel_first=True``, statistics are taken over channel axis 1 for
rank-4 ``[B, C, H, W]`` images and rank-5 ``[B, C, T, H, W]`` videos so
each spatial or spatiotemporal voxel is normalized independently with zero
temporal smearing — matching Wan-VAE's replacement for GroupNorm.

The mean square and its reciprocal square root are accumulated in
``float32`` even when the plan's compute dtype is ``float16`` or
``bfloat16``, because squaring a half-precision activation overflows
around 256; the normalized tensor is cast back to the input dtype before
the gain is applied, so the layer's inputs, outputs and parameters stay
in the plan dtype.

The single parameter is ``weight`` of shape ``[D]`` (or ``[C]`` when
``channel_first=True``), initialized to ones (or zeros when
``zero_centered=True``) and present only when ``affine`` is true. There
are no running statistics, so train and eval behave identically.
        """
        ...
    @overload
    def rms_norm(self, *, eps: float = 1e-06, affine: bool = True, zero_centered: bool = False, channel_first: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Scale the last axis (or channel axis 1 when channel_first=True) by its root-mean-square, with a learned per-feature gain.

        Root-mean-square normalization of the last axis ``D`` (default) or the
channel axis ``C`` (axis 1) when ``channel_first=True``: the cheaper half
of `layer_norm` that rescales without re-centering.

```text
out = x / sqrt(mean(x^2, dim=-1) + eps) * weight      # channel_first=False
out = x / sqrt(mean(x^2, dim=1)  + eps) * weight      # channel_first=True (4D/5D)
```

With ``channel_first=False`` (default), statistics are taken over the last
axis only, so a ``[B, D]`` input normalizes each example and a
``[B, T, D]`` sequence normalizes each position independently.

With ``channel_first=True``, statistics are taken over channel axis 1 for
rank-4 ``[B, C, H, W]`` images and rank-5 ``[B, C, T, H, W]`` videos so
each spatial or spatiotemporal voxel is normalized independently with zero
temporal smearing — matching Wan-VAE's replacement for GroupNorm.

The mean square and its reciprocal square root are accumulated in
``float32`` even when the plan's compute dtype is ``float16`` or
``bfloat16``, because squaring a half-precision activation overflows
around 256; the normalized tensor is cast back to the input dtype before
the gain is applied, so the layer's inputs, outputs and parameters stay
in the plan dtype.

The single parameter is ``weight`` of shape ``[D]`` (or ``[C]`` when
``channel_first=True``), initialized to ones (or zeros when
``zero_centered=True``) and present only when ``affine`` is true. There
are no running statistics, so train and eval behave identically.
        """
        ...
    @overload
    def rope(self, x: Symbol, heads: int = 1, *, theta: float = 10000.0, rope_scaling: str = "none", rope_scale: float = 1.0, spatial_shape: int | tuple[int, int] = (0, 0), grid_shape: int | Sequence[int] = (), mode: str = "axial", block_size: int = 2, axes_dims: int | Sequence[int] = (), partial_rotary_factor: float = 1.0, skip_prefix: int = 0, coords: Symbol | None = None, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Standalone rotary position embedding supporting 1D, N-D axial, RoPE-ViT Mixed, and ComRoPE Lie-group modes.

        Standalone rotary position embedding (RoPE) for ``[B, T, D]`` or
``[B, H, T, D_h]`` sequences, supporting 1D, N-D static ``grid_shape``,
dynamic N-D ``coords[B, T, N]``, and four rotary parameterizations:

- ``mode="axial"`` (default): fixed 1D/2D/N-D axial rotary embeddings
  splitting feature pairs evenly across the ``N`` coordinate axes (exact
  generalization to 3D M-RoPE / Wan2.1 / arbitrary N-D).
- ``mode="mixed"`` (RoPE-ViT Mixed, arXiv:2403.13298): learnable per-head
  N-D frequency vectors ``freqs[H, D_h // 2, N]`` computing angle
  ``sum_i x_i * theta_{h, k, i}`` for each 2D rotation plane.
- ``mode="commuting_ap"`` (ComRoPE-AP, arXiv:2506.03737): trainable
  commuting block-diagonal skew-symmetric Lie-algebra generators
  ``R(x) = exp(sum_i x_i A_i)`` with ``B_{ij} = P_j - P_j^T`` for
  ``j == i (mod N)`` and ``0`` otherwise, using ``b x b`` blocks
  (``block_size`` even, dividing ``head_dim``).
- ``mode="commuting_ld"`` (ComRoPE-LD, arXiv:2506.03737): trainable
  linearly-dependent commuting generators ``B_{ij} = theta_{ij} (P_j - P_j^T)``
  with shared skew base per block so ``[A_i, A_k] = 0`` and exact relative
  invariance ``R(x)^T R(y) = R(y - x)`` hold identically.

Matrix exponentials for commuting modes execute in float32 (float64 for
float64 inputs) and cast back to the compute dtype.
        """
        ...
    @overload
    def rope(self, heads: int = 1, *, theta: float = 10000.0, rope_scaling: str = "none", rope_scale: float = 1.0, spatial_shape: int | tuple[int, int] = (0, 0), grid_shape: int | Sequence[int] = (), mode: str = "axial", block_size: int = 2, axes_dims: int | Sequence[int] = (), partial_rotary_factor: float = 1.0, skip_prefix: int = 0, coords: Symbol | None = None, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Standalone rotary position embedding supporting 1D, N-D axial, RoPE-ViT Mixed, and ComRoPE Lie-group modes.

        Standalone rotary position embedding (RoPE) for ``[B, T, D]`` or
``[B, H, T, D_h]`` sequences, supporting 1D, N-D static ``grid_shape``,
dynamic N-D ``coords[B, T, N]``, and four rotary parameterizations:

- ``mode="axial"`` (default): fixed 1D/2D/N-D axial rotary embeddings
  splitting feature pairs evenly across the ``N`` coordinate axes (exact
  generalization to 3D M-RoPE / Wan2.1 / arbitrary N-D).
- ``mode="mixed"`` (RoPE-ViT Mixed, arXiv:2403.13298): learnable per-head
  N-D frequency vectors ``freqs[H, D_h // 2, N]`` computing angle
  ``sum_i x_i * theta_{h, k, i}`` for each 2D rotation plane.
- ``mode="commuting_ap"`` (ComRoPE-AP, arXiv:2506.03737): trainable
  commuting block-diagonal skew-symmetric Lie-algebra generators
  ``R(x) = exp(sum_i x_i A_i)`` with ``B_{ij} = P_j - P_j^T`` for
  ``j == i (mod N)`` and ``0`` otherwise, using ``b x b`` blocks
  (``block_size`` even, dividing ``head_dim``).
- ``mode="commuting_ld"`` (ComRoPE-LD, arXiv:2506.03737): trainable
  linearly-dependent commuting generators ``B_{ij} = theta_{ij} (P_j - P_j^T)``
  with shared skew base per block so ``[A_i, A_k] = 0`` and exact relative
  invariance ``R(x)^T R(y) = R(y - x)`` hold identically.

Matrix exponentials for commuting modes execute in float32 (float64 for
float64 inputs) and cast back to the compute dtype.
        """
        ...
    @overload
    def scale(self, x: Symbol, factor: float, *, bias: float = 0.0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Multiply a tensor by a fixed scalar with an optional fixed scalar bias.

        ``out = factor * x + bias``: a shape-, rank-, and dtype-preserving
constant affine scalar transform with no parameters and no buffers. Both
``factor`` and ``bias`` are plan constants, not learned values, so the
gradient is ``factor * grad_out`` and behavior is identical in train and
eval mode. With the default ``bias=0.0``, this reduces to ``factor * x``;
with ``factor=1.0, bias=c`` it implements ``add_scalar``; and
``scale(relu(scale(x, -1.0, bias=c)), -1.0, bias=c)`` gives exact
one-sided upper clipping ``min(x, c)``.
        """
        ...
    @overload
    def scale(self, factor: float, *, bias: float = 0.0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Multiply a tensor by a fixed scalar with an optional fixed scalar bias.

        ``out = factor * x + bias``: a shape-, rank-, and dtype-preserving
constant affine scalar transform with no parameters and no buffers. Both
``factor`` and ``bias`` are plan constants, not learned values, so the
gradient is ``factor * grad_out`` and behavior is identical in train and
eval mode. With the default ``bias=0.0``, this reduces to ``factor * x``;
with ``factor=1.0, bias=c`` it implements ``add_scalar``; and
``scale(relu(scale(x, -1.0, bias=c)), -1.0, bias=c)`` gives exact
one-sided upper clipping ``min(x, c)``.
        """
        ...
    def sdpa(self, q: Symbol, k: Symbol, v: Symbol, heads: int, *, attn_bias: Symbol | None = None, log_decay: Symbol | None = None, path_w: Symbol | None = None, path_beta: Symbol | None = None, kv_heads: int = 0, head_dim: int = 0, v_head_dim: int = 0, causal: bool = False, window_size: int = 0, qk_scale: float = 0.0, logit_softcap: float = 0.0, dropout: float = 0.0, attention_sinks: bool = False, chunk_size: int = 0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Standalone scaled dot-product attention on pre-projected Q, K, V sequences with optional bias, causal log-decay, and PaTH Householder transitions.

        Standalone Scaled Dot-Product Attention on pre-projected sequences
``q[B, T, heads*head_dim]``, ``k[B, T_kv, kv_heads*head_dim]``, and
``v[B, T_kv, kv_heads*v_head_dim]``.

```text
Q -> [B, heads, T, head_dim]
K -> [B, kv_heads, T_kv, head_dim]
V -> [B, kv_heads, T_kv, v_head_dim]
H_tau = I - beta_tau w_tau w_tau^T                       # when path_w, path_beta supplied
P_{i<-j} = H_i H_{i-1} ... H_{j+1}  (P_{i<-i} = I)       # causal Householder path product
S_{i,j} = scale * (q_i^T P_{i<-j} k_j)                   # or scale * (Q @ K^T) without PaTH
S = C * tanh(S / C)                                      # when logit_softcap > 0
S = S + attn_bias + D(log_decay) + mask
out = (softmax(S, dim=-1) @ V) -> [B, T, heads*v_head_dim]
```

Decoupling SDPA from its surrounding projections unlocks composable
attention architectures without specialized monoliths:

- **PaTH Attention & PaTH-FoX (arXiv:2505.16381)**: connect per-KV-head
  Householder vectors ``path_w[B, T, kv_heads*head_dim]`` and reflection
  strengths ``path_beta[B, T, kv_heads]`` (both supplied together, with
  ``causal=True`` and ``T_kv == T``) to transform each causal inner product
  by the non-commutative path product ``P_{i<-j} = H_i ... H_{j+1}`` where
  ``H_tau = I - beta_tau w_tau w_tau^T``. Evaluated via a differentiable
  chunkwise WY/UT triangular-solve representation in ``float32`` (or
  ``float64`` for ``float64`` inputs), composing seamlessly with
  ``log_decay`` (PaTH-FoX), ``attention_sinks``, ``window_size``,
  ``chunk_size``, ``logit_softcap``, GQA, and decoupled ``v_head_dim``.
- **Gated Attention (arXiv:2505.06708)**: apply a learned sigmoid gate
  between ``sdpa`` and the output projection.
- **Forgetting Transformer / FoX (arXiv:2503.02130)**: connect per-head
  ``log_decay[B, T, heads]`` (with ``causal=True``) to inject the
  factorized causal log-forget bias ``D[i, j] = c[i] - c[j]`` where
  ``c[t] = sum_{tau <= t} log_decay[tau]``, accumulated in float32 (or
  float64 for float64 inputs) to avoid reduced-precision drift.
- **Differential Transformer (arXiv:2410.05258)**: run two ``sdpa`` heads
  with half-width ``Q_1, K_1`` and ``Q_2, K_2`` sharing full-width ``V``
  (``v_head_dim = 2 * head_dim``) and subtract with a learned scale.
- **Value Residual / ResFormer (arXiv:2410.17897)**: blend current-layer
  and layer-0 values before ``sdpa``.
- **nGPT cosine attention (arXiv:2410.01131)**: L2-normalize and scale
  queries/keys and set ``qk_scale=1.0``.

**Optional ports.** ``attn_bias`` adds an explicit additive logit bias of
shape ``[B, T, T_kv]``, ``[B, 1, T, T_kv]``, or ``[B, heads, T, T_kv]``.
``log_decay`` requires ``causal=True`` and ``T_kv == T`` and accepts shape
``[B, T, heads]``. ``path_w[B, T, kv_heads*head_dim]`` and
``path_beta[B, T, kv_heads]`` must be supplied together and require
``causal=True`` and ``T_kv == T``.

**Attention sinks & chunked local attention.** Setting
``attention_sinks=True`` (OpenAI ``gpt-oss``, arXiv:2508.10925) registers a
learnable per-head sink logit parameter ``sinks[heads]`` (parameter role
``operator_state``) appended to the softmax denominator with a zero value
vector so heads can shed excess probability mass without perturbing values.
Setting ``chunk_size > 0`` (Llama 4 iRoPE, mutually exclusive with
``window_size > 0``) partitions queries and keys into non-overlapping chunks
of length ``chunk_size`` (causal within each chunk when ``causal=True``).

**Incremental decoding.** With ``causal=True`` and without ``attn_bias``,
``SDPA`` supports ``InferenceCache``, caching head-major ``(K, V)``
(window-bounded when ``window_size > 0``, chunk-reset to ``O(chunk_size)``
when ``chunk_size > 0``) plus the running scalar ``c_t[B, heads, 1]`` and
per-key cumulative log-decay values when ``log_decay`` is connected. When
``path_w`` and ``path_beta`` are connected, each decode step applies the
rank-1 Householder reflection ``k_s <- H_t k_s`` to all cached past keys
before appending raw ``k_t`` (and chunked multi-token prefill uses the
exact chunkwise WY update), requiring zero additional cache state tensors.
        """
        ...
    @overload
    def shift(self, x: Symbol, steps: int = 1, *, dim: int = 1, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Causal right-shift (lag) along a non-batch axis by steps positions, zero-padding the leading entries.

        Causal right-shift (lag) along a non-batch axis ``dim`` by ``steps``
positions, zero-padding the first ``steps`` positions and dropping the last
``steps`` positions so the tensor shape is preserved:

```text
out[..., t, ...] = 0                 for t < steps
out[..., t, ...] = x[..., t - steps, ...]   for t >= steps
```

Supports ranks 2 through 5 with zero learned parameters. When
``steps >= x.shape[dim]``, returns zeros of the same shape and dtype while
preserving autograd connectivity (zero input gradients).

**Incremental streaming.** On rank-3 ``[B, T, D]`` sequences with resolved
``dim == 1`` (sequence axis), ``Shift`` supports ``InferenceCache`` by
maintaining a ``steps``-token history buffer ``[B, steps, D]`` so arbitrary
chunked prefill and token-by-token decoding match full-sequence ``shift``
identically. When operating on the feature axis (resolved ``dim == 2``),
``Shift`` is stateless and tokenwise.
        """
        ...
    @overload
    def shift(self, steps: int = 1, *, dim: int = 1, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Causal right-shift (lag) along a non-batch axis by steps positions, zero-padding the leading entries.

        Causal right-shift (lag) along a non-batch axis ``dim`` by ``steps``
positions, zero-padding the first ``steps`` positions and dropping the last
``steps`` positions so the tensor shape is preserved:

```text
out[..., t, ...] = 0                 for t < steps
out[..., t, ...] = x[..., t - steps, ...]   for t >= steps
```

Supports ranks 2 through 5 with zero learned parameters. When
``steps >= x.shape[dim]``, returns zeros of the same shape and dtype while
preserving autograd connectivity (zero input gradients).

**Incremental streaming.** On rank-3 ``[B, T, D]`` sequences with resolved
``dim == 1`` (sequence axis), ``Shift`` supports ``InferenceCache`` by
maintaining a ``steps``-token history buffer ``[B, steps, D]`` so arbitrary
chunked prefill and token-by-token decoding match full-sequence ``shift``
identically. When operating on the feature axis (resolved ``dim == 2``),
``Shift`` is stateless and tokenwise.
        """
        ...
    @overload
    def sigmoid(self, x: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Logistic sigmoid, squashing values into (0, 1).

        Elementwise ``out = 1 / (1 + exp(-x))``.

The output lies strictly in ``(0, 1)``, which makes the operator a natural
final activation for probabilities and for images normalized to the unit
interval. Gradients vanish for inputs far from zero, so it is a poor
choice for hidden layers; prefer `silu` or `gelu` there. When the loss is
a binary cross entropy, keep the logits and use a fused loss rather than
stacking `sigmoid` in front of it.

The operator is elementwise and shape preserving on ``[B, F]``,
``[B, T, D]`` and ``[B, C, H, W]`` tensors, has no parameters, behaves
identically in train and eval mode, and is computed out of place in the
plan's compute dtype.
        """
        ...
    @overload
    def sigmoid(self, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Logistic sigmoid, squashing values into (0, 1).

        Elementwise ``out = 1 / (1 + exp(-x))``.

The output lies strictly in ``(0, 1)``, which makes the operator a natural
final activation for probabilities and for images normalized to the unit
interval. Gradients vanish for inputs far from zero, so it is a poor
choice for hidden layers; prefer `silu` or `gelu` there. When the loss is
a binary cross entropy, keep the logits and use a fused loss rather than
stacking `sigmoid` in front of it.

The operator is elementwise and shape preserving on ``[B, F]``,
``[B, T, D]`` and ``[B, C, H, W]`` tensors, has no parameters, behaves
identically in train and eval mode, and is computed out of place in the
plan's compute dtype.
        """
        ...
    @overload
    def silu(self, x: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Sigmoid linear unit (swish), x * sigmoid(x).

        Elementwise ``out = x * sigmoid(x)``, also known as swish.

Unlike `relu` the function is smooth everywhere and keeps a small negative
response, with a minimum of about ``-0.278`` near ``x = -1.278``; unlike
`sigmoid` it is unbounded above, so it does not saturate for large
positive inputs.

The operator is elementwise and shape preserving on ``[B, F]``,
``[B, T, D]`` and ``[B, C, H, W]`` tensors, has no parameters, behaves
identically in train and eval mode, and is computed out of place in the
plan's compute dtype.
        """
        ...
    @overload
    def silu(self, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Sigmoid linear unit (swish), x * sigmoid(x).

        Elementwise ``out = x * sigmoid(x)``, also known as swish.

Unlike `relu` the function is smooth everywhere and keeps a small negative
response, with a minimum of about ``-0.278`` near ``x = -1.278``; unlike
`sigmoid` it is unbounded above, so it does not saturate for large
positive inputs.

The operator is elementwise and shape preserving on ``[B, F]``,
``[B, T, D]`` and ``[B, C, H, W]`` tensors, has no parameters, behaves
identically in train and eval mode, and is computed out of place in the
plan's compute dtype.
        """
        ...
    @overload
    def sinkhorn(self, x: Symbol, iters: int = 20, *, temperature: float = 1.0, eps: float = 1e-06, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Project square logit matrices onto the Birkhoff polytope of doubly-stochastic matrices.

        Log-domain Sinkhorn-Knopp projection onto the Birkhoff polytope of
doubly-stochastic matrices (non-negative entries with every row and column
summing to 1).

Given square logit matrices ``x`` of shape ``[B, ..., N, N]`` (rank 3, 4,
or 5), initializes ``log_p = x / temperature`` in ``float32`` (or
``float64`` for ``float64`` inputs) and runs ``iters`` alternating row
(``dim=-1``) and column (``dim=-2``) shifted log-sum-exp normalizations:

```text
log_p <- log_p - logsumexp(log_p, dim=-1, keepdim=True)
log_p <- log_p - logsumexp(log_p, dim=-2, keepdim=True)
out    = exp(log_p)
```

Intermediate reductions accumulate in ``float32`` for ``float16`` and
``bfloat16`` numerical stability before casting back to the input dtype.
Max shifts are detached so forward-mode AD (``torch.autograd.forward_ad``),
double backward, and ``torch.compile(fullgraph=True)`` all remain exact
even under tied maxima.

The operator has no parameters and no buffers, behaves identically in train
and eval mode, and acts independently per leading index so rank-4/5
sequences ``[B, T, ..., N, N]`` are tokenwise streaming-safe.
        """
        ...
    @overload
    def sinkhorn(self, iters: int = 20, *, temperature: float = 1.0, eps: float = 1e-06, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Project square logit matrices onto the Birkhoff polytope of doubly-stochastic matrices.

        Log-domain Sinkhorn-Knopp projection onto the Birkhoff polytope of
doubly-stochastic matrices (non-negative entries with every row and column
summing to 1).

Given square logit matrices ``x`` of shape ``[B, ..., N, N]`` (rank 3, 4,
or 5), initializes ``log_p = x / temperature`` in ``float32`` (or
``float64`` for ``float64`` inputs) and runs ``iters`` alternating row
(``dim=-1``) and column (``dim=-2``) shifted log-sum-exp normalizations:

```text
log_p <- log_p - logsumexp(log_p, dim=-1, keepdim=True)
log_p <- log_p - logsumexp(log_p, dim=-2, keepdim=True)
out    = exp(log_p)
```

Intermediate reductions accumulate in ``float32`` for ``float16`` and
``bfloat16`` numerical stability before casting back to the input dtype.
Max shifts are detached so forward-mode AD (``torch.autograd.forward_ad``),
double backward, and ``torch.compile(fullgraph=True)`` all remain exact
even under tied maxima.

The operator has no parameters and no buffers, behaves identically in train
and eval mode, and acts independently per leading index so rank-4/5
sequences ``[B, T, ..., N, N]`` are tokenwise streaming-safe.
        """
        ...
    @overload
    def sinusoidal_embed(self, x: Symbol, features: int | None = None, *, dim: int = 0, max_period: float = 10000.0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Deterministic log-spaced sinusoidal timestep embeddings.

        Deterministic log-spaced sinusoidal timestep and coordinate embedding.

Computes frequency bands geometrically spaced from 1 down to 1 / max_period,
mapping inputs into interleaved or concatenated sine and cosine components:
``angles = x * freqs``
``out = [sin(angles), cos(angles)]``.
        """
        ...
    @overload
    def sinusoidal_embed(self, features: int | None = None, *, dim: int = 0, max_period: float = 10000.0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Deterministic log-spaced sinusoidal timestep embeddings.

        Deterministic log-spaced sinusoidal timestep and coordinate embedding.

Computes frequency bands geometrically spaced from 1 down to 1 / max_period,
mapping inputs into interleaved or concatenated sine and cosine components:
``angles = x * freqs``
``out = [sin(angles), cos(angles)]``.
        """
        ...
    @overload
    def slice(self, x: Symbol, dim: int, start: int = 0, end: int = 0, step: int = 1, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Slice a contiguous or strided range along one non-batch axis.

        Slices a non-batch axis ``dim`` over ``[start:end:step]`` with ``end=0``
denoting the end of the axis (equivalent to Python's ``None`` stop).

```text
out = x[..., start : (extent if end == 0 else end) : step, ...]
```

Supports ranks 2 through 5 and negative indexing for ``dim``, ``start``, and
``end``, while rejecting the batch axis (``dim=0`` or a negative ``dim``
resolving to axis 0). Stateless with zero parameters and zero FLOPs; returns
a view sharing autograd with the input and preserves compute/index dtypes.

Shape inference propagates bidirectionally on all non-sliced axes and along
``dim`` whenever the input extent is uniquely determined (e.g. ``start >= 0``
with ``end <= 0`` and ``step == 1``). Tokenwise streaming-safe whenever
``dim`` does not select the sequence axis 1.
        """
        ...
    @overload
    def slice(self, dim: int, start: int = 0, end: int = 0, step: int = 1, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Slice a contiguous or strided range along one non-batch axis.

        Slices a non-batch axis ``dim`` over ``[start:end:step]`` with ``end=0``
denoting the end of the axis (equivalent to Python's ``None`` stop).

```text
out = x[..., start : (extent if end == 0 else end) : step, ...]
```

Supports ranks 2 through 5 and negative indexing for ``dim``, ``start``, and
``end``, while rejecting the batch axis (``dim=0`` or a negative ``dim``
resolving to axis 0). Stateless with zero parameters and zero FLOPs; returns
a view sharing autograd with the input and preserves compute/index dtypes.

Shape inference propagates bidirectionally on all non-sliced axes and along
``dim`` whenever the input extent is uniquely determined (e.g. ``start >= 0``
with ``end <= 0`` and ``step == 1``). Tokenwise streaming-safe whenever
``dim`` does not select the sequence axis 1.
        """
        ...
    @overload
    def snake(self, x: Symbol, channels: int = 0, *, dim: int = 0, alpha: float = 1.0, eps: float = 1e-09, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Periodic activation: x + (1 / (alpha + eps)) * sin^2(alpha * x).

        Periodic activation function for neural audio and inductive bias.
        """
        ...
    @overload
    def snake(self, channels: int = 0, *, dim: int = 0, alpha: float = 1.0, eps: float = 1e-09, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Periodic activation: x + (1 / (alpha + eps)) * sin^2(alpha * x).

        Periodic activation function for neural audio and inductive bias.
        """
        ...
    @overload
    def softmax(self, x: Symbol, dim: int = -1, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Normalize one non-batch axis into a probability distribution.

        Softmax along one axis:

```
out[..., i, ...] = exp(x[..., i, ...] - m) / sum_j exp(x[..., j, ...] - m)
```

where `m` is the maximum over the axis selected by `dim` and the sum runs
over that same axis (subtracting the maximum is what `torch.softmax` does
internally for numerical stability). Every slice along the axis sums to 1
and every element lies in (0, 1). The shape is preserved.

`dim` indexes the full tensor, batch axis included, following the usual
PyTorch convention: `-1` is the last axis, `1` is the channel axis `C` of a
`[B, C, H, W]` image or the position axis `T` of a `[B, T, D]` sequence,
and `2` is `H`. Normalizing across the batch axis would make examples in a
batch depend on each other, so a `dim` that resolves to axis 0, or that
lies outside the rank of the incoming tensor, is rejected with
`E_ARGUMENT` while the plan resolves.

The computation runs in the activation dtype, including float16 and
bfloat16. Behavior is identical in train and eval mode, and the operator
has no parameters.
        """
        ...
    @overload
    def softmax(self, dim: int = -1, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Normalize one non-batch axis into a probability distribution.

        Softmax along one axis:

```
out[..., i, ...] = exp(x[..., i, ...] - m) / sum_j exp(x[..., j, ...] - m)
```

where `m` is the maximum over the axis selected by `dim` and the sum runs
over that same axis (subtracting the maximum is what `torch.softmax` does
internally for numerical stability). Every slice along the axis sums to 1
and every element lies in (0, 1). The shape is preserved.

`dim` indexes the full tensor, batch axis included, following the usual
PyTorch convention: `-1` is the last axis, `1` is the channel axis `C` of a
`[B, C, H, W]` image or the position axis `T` of a `[B, T, D]` sequence,
and `2` is `H`. Normalizing across the batch axis would make examples in a
batch depend on each other, so a `dim` that resolves to axis 0, or that
lies outside the rank of the incoming tensor, is rejected with
`E_ARGUMENT` while the plan resolves.

The computation runs in the activation dtype, including float16 and
bfloat16. Behavior is identical in train and eval mode, and the operator
has no parameters.
        """
        ...
    @overload
    def softplus(self, x: Symbol, beta: float = 1.0, *, threshold: float = 20.0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Smooth positive activation, log(1 + exp(beta*x)) / beta.

        Elementwise smooth approximation of ReLU:

```
out = log(1 + exp(beta * x)) / beta
```

The output is strictly positive and the function is differentiable
everywhere; its derivative is the logistic sigmoid `sigmoid(beta * x)`.
Larger `beta` sharpens the bend at the origin and the limit is ReLU.

For numerical stability the linear branch `out = x` is used wherever
`beta * x > threshold`, which is exact in floating point well before the
default threshold of 20. The rule applies unchanged in float16 and
bfloat16, where the identity branch avoids overflowing `exp`.

The operator is elementwise, so it preserves any supported shape — rank 2
`[B, F]`, rank 3 `[B, T, D]`, or rank 4 `[B, C, H, W]` — and it has no
parameters and no train/eval difference.
        """
        ...
    @overload
    def softplus(self, beta: float = 1.0, *, threshold: float = 20.0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Smooth positive activation, log(1 + exp(beta*x)) / beta.

        Elementwise smooth approximation of ReLU:

```
out = log(1 + exp(beta * x)) / beta
```

The output is strictly positive and the function is differentiable
everywhere; its derivative is the logistic sigmoid `sigmoid(beta * x)`.
Larger `beta` sharpens the bend at the origin and the limit is ReLU.

For numerical stability the linear branch `out = x` is used wherever
`beta * x > threshold`, which is exact in floating point well before the
default threshold of 20. The rule applies unchanged in float16 and
bfloat16, where the identity branch avoids overflowing `exp`.

The operator is elementwise, so it preserves any supported shape — rank 2
`[B, F]`, rank 3 `[B, T, D]`, or rank 4 `[B, C, H, W]` — and it has no
parameters and no train/eval difference.
        """
        ...
    @overload
    def spatial_attention(self, x: Symbol, reduction: int = 8, *, scaled: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """SAGAN self-attention over every position of a [B, C, H, W] feature map.

        The Self-Attention GAN block on a ``[B, C, H, W]`` feature map: every one
of the ``N = H*W`` positions attends to every other, so the layer sees the
whole map where a 3x3 convolution sees a neighbourhood.

```text
f, g    = f_proj(x), g_proj(x)              # 1x1 convs, C -> C/reduction
h       = h_proj(x)                         # 1x1 conv,  C -> C
f, g, h -> [B, C', N], [B, C', N], [B, C, N]     # N = H*W
energy[b, i, j] = sum_c f[b, c, i] * g[b, c, j]  # [B, N, N]
beta    = softmax(energy, dim=-1)           # over the key positions j
o[b, c, i] = sum_j h[b, c, j] * beta[b, i, j]    # [B, C, N] -> [B, C, H, W]
out     = gamma * o + x
```

``reduction`` must divide ``C``; the resolver reports ``E_CONSTRAINT`` when
it does not. Submodules are ``f_proj`` (query), ``g_proj`` (key) and
``h_proj`` (value), each an ``nn.Conv2d(C, ·, kernel_size=1)`` with a bias,
so their parameters are ``f_proj.weight``, ``f_proj.bias`` and so on.
``f_proj`` and ``g_proj`` project to ``C // reduction`` channels while
``h_proj`` keeps all ``C``. Nothing else is learned: the softmax, the two
contractions and the reshapes carry no state and there are no buffers.

The remaining parameter is ``gamma``, a single learned scalar of shape
``[1]`` that gates the attention branch, exactly as `learned_scale` does.
It starts at ``0.0``, so the block begins as the identity — ``out == x`` on
the first step — and the network learns how much attention to admit. A
gamma of zero also zeroes the gradient reaching the three projections;
they start learning through ``gamma`` itself, whose gradient is the inner
product of the attention branch with the incoming gradient. Construction
overrides target it by name: ``spatial_attention(init={"gamma": 1.0})``
opens the gate and ``spatial_attention(trainable={"gamma": False})``
freezes it.

Shape, rank and dtype are preserved and train and eval behave identically.
Cost grows with ``N**2 = (H*W)**2``: the attention map is ``[B, N, N]``,
which is 256x256 per example on a 16x16 map and 4096x4096 on a 64x64 one,
so the block is normally placed at a middle resolution. ``H`` and ``W`` are
not inferable backward — every spatial extent is accepted — so they come
from the network input or the preceding operation, while ``C`` flows in
both directions.

Zhang, Goodfellow, Metaxas & Odena, "Self-Attention Generative Adversarial
Networks" (ICML 2019, arXiv 2018), section 3: f and g project to
``C/8`` channels, h keeps ``C``, the attention map is
``softmax(f(x)^T g(x))`` over the key positions, and the output is
``y = gamma * o + x`` with gamma initialized to 0.
        """
        ...
    @overload
    def spatial_attention(self, reduction: int = 8, *, scaled: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """SAGAN self-attention over every position of a [B, C, H, W] feature map.

        The Self-Attention GAN block on a ``[B, C, H, W]`` feature map: every one
of the ``N = H*W`` positions attends to every other, so the layer sees the
whole map where a 3x3 convolution sees a neighbourhood.

```text
f, g    = f_proj(x), g_proj(x)              # 1x1 convs, C -> C/reduction
h       = h_proj(x)                         # 1x1 conv,  C -> C
f, g, h -> [B, C', N], [B, C', N], [B, C, N]     # N = H*W
energy[b, i, j] = sum_c f[b, c, i] * g[b, c, j]  # [B, N, N]
beta    = softmax(energy, dim=-1)           # over the key positions j
o[b, c, i] = sum_j h[b, c, j] * beta[b, i, j]    # [B, C, N] -> [B, C, H, W]
out     = gamma * o + x
```

``reduction`` must divide ``C``; the resolver reports ``E_CONSTRAINT`` when
it does not. Submodules are ``f_proj`` (query), ``g_proj`` (key) and
``h_proj`` (value), each an ``nn.Conv2d(C, ·, kernel_size=1)`` with a bias,
so their parameters are ``f_proj.weight``, ``f_proj.bias`` and so on.
``f_proj`` and ``g_proj`` project to ``C // reduction`` channels while
``h_proj`` keeps all ``C``. Nothing else is learned: the softmax, the two
contractions and the reshapes carry no state and there are no buffers.

The remaining parameter is ``gamma``, a single learned scalar of shape
``[1]`` that gates the attention branch, exactly as `learned_scale` does.
It starts at ``0.0``, so the block begins as the identity — ``out == x`` on
the first step — and the network learns how much attention to admit. A
gamma of zero also zeroes the gradient reaching the three projections;
they start learning through ``gamma`` itself, whose gradient is the inner
product of the attention branch with the incoming gradient. Construction
overrides target it by name: ``spatial_attention(init={"gamma": 1.0})``
opens the gate and ``spatial_attention(trainable={"gamma": False})``
freezes it.

Shape, rank and dtype are preserved and train and eval behave identically.
Cost grows with ``N**2 = (H*W)**2``: the attention map is ``[B, N, N]``,
which is 256x256 per example on a 16x16 map and 4096x4096 on a 64x64 one,
so the block is normally placed at a middle resolution. ``H`` and ``W`` are
not inferable backward — every spatial extent is accepted — so they come
from the network input or the preceding operation, while ``C`` flows in
both directions.

Zhang, Goodfellow, Metaxas & Odena, "Self-Attention Generative Adversarial
Networks" (ICML 2019, arXiv 2018), section 3: f and g project to
``C/8`` channels, h keeps ``C``, the attention map is
``softmax(f(x)^T g(x))`` over the key positions, and the output is
``y = gamma * o + x`` with gamma initialized to 0.
        """
        ...
    @overload
    def split(self, x: Symbol, size: int | None = None, *, dim: int = 1, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> tuple[Symbol, ...]:
        """Cut one axis into a first section and the remainder.

        Returns ``(x[:size], x[size:])`` along ``dim`` as views sharing autograd
with the input. Exactly two non-empty sections are produced; this is not
a repeated chunking. After ``split`` there is no single current tensor, so
the next operation must name its input.
        """
        ...
    @overload
    def split(self, size: int | None = None, *, dim: int = 1, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> tuple[Symbol, ...]:
        """Cut one axis into a first section and the remainder.

        Returns ``(x[:size], x[size:])`` along ``dim`` as views sharing autograd
with the input. Exactly two non-empty sections are produced; this is not
a repeated chunking. After ``split`` there is no single current tensor, so
the next operation must name its input.
        """
        ...
    @overload
    def sqrt(self, x: Symbol, *, eps: float = 0.0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Elementwise square root with optional non-negative stability epsilon.

        Elementwise square root ``out = sqrt(max(x + eps, 0))``.

On non-negative inputs (``x >= 0``), this is exact ``torch.sqrt(x + eps)``
with exact forward and backward derivatives (including finite gradient
``0.5 / sqrt(eps)`` at ``x = 0`` when ``eps > 0``). Clamping ``x + eps`` at
``0.0`` guards against tiny negative cancellation errors in variance or
distance computations while keeping gradients zero outside the domain.

Shape-, rank-, and dtype-preserving with no parameters and identical train
and eval behavior. Supports ranks 2 through 5, ``fwAD``, and tokenwise
incremental streaming.
        """
        ...
    @overload
    def sqrt(self, *, eps: float = 0.0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Elementwise square root with optional non-negative stability epsilon.

        Elementwise square root ``out = sqrt(max(x + eps, 0))``.

On non-negative inputs (``x >= 0``), this is exact ``torch.sqrt(x + eps)``
with exact forward and backward derivatives (including finite gradient
``0.5 / sqrt(eps)`` at ``x = 0`` when ``eps > 0``). Clamping ``x + eps`` at
``0.0`` guards against tiny negative cancellation errors in variance or
distance computations while keeping gradients zero outside the domain.

Shape-, rank-, and dtype-preserving with no parameters and identical train
and eval behavior. Supports ranks 2 through 5, ``fwAD``, and tokenwise
incremental streaming.
        """
        ...
    def stack(self, *x: Symbol, input_count: int = ..., axis: int = -2, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Stack two or more equal-shape tensors along a new non-batch axis.

        ``torch.stack(inputs, dim=axis)``: joins ``input_count`` tensors of
identical shape along a newly inserted non-batch axis, raising the rank by
one.

Peer of ``concat``: whereas ``concat`` joins tensors along an existing
axis without changing rank, ``stack`` creates a new branch or stream axis
of extent ``input_count`` (between 2 and 32). Negative ``axis`` indices
count backward from the output rank, so the default ``axis=-2`` stacks
``[B, T, D]`` sequences into ``[B, T, K, D]`` and ``[B, D]`` vectors into
``[B, K, D]``.

Inserting at the batch axis ``0`` (whether via ``axis=0`` or a negative
index that resolves to ``0``) is rejected with ``E_ARGUMENT`` so the batch
axis always remains axis 0. Stacking rank-5 tensors would exceed HNDL's
maximum supported rank of 5 and is rejected with ``E_CONSTRAINT``.

Shape inference is bidirectional across all inputs and the output. The
operator has no parameters and no buffers, behaves identically in train
and eval mode, and is tokenwise streaming-safe whenever the inserted axis
is at least 2 (preserving the sequence axis 1).
        """
        ...
    @overload
    def stop_grad(self, x: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Pass values through unchanged while stopping gradient flow (explicit detach for truncated BPTT).

        Returns ``x.detach()``: identical values, shape, dtype, and device as
``x``, severed from the autograd graph so no gradient flows backward
through this node.

```text
forward:  out = x
backward: dL/dx = 0
```

Use ``stop_grad`` to express truncated backpropagation through time (BPTT)
across recurrent or looped transformer iterations, target-network stops,
or straight-through estimators. Shape, dtype, and device are preserved for
every supported rank (2, 3, 4, or 5), and shape inference is bidirectional.
The operator holds no parameters and no buffers, and behaves identically in
train and eval mode.
        """
        ...
    @overload
    def stop_grad(self, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Pass values through unchanged while stopping gradient flow (explicit detach for truncated BPTT).

        Returns ``x.detach()``: identical values, shape, dtype, and device as
``x``, severed from the autograd graph so no gradient flows backward
through this node.

```text
forward:  out = x
backward: dL/dx = 0
```

Use ``stop_grad`` to express truncated backpropagation through time (BPTT)
across recurrent or looped transformer iterations, target-network stops,
or straight-through estimators. Shape, dtype, and device are preserved for
every supported rank (2, 3, 4, or 5), and shape inference is bidirectional.
The operator holds no parameters and no buffers, and behaves identically in
train and eval mode.
        """
        ...
    def sub(self, a: Symbol, b: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Elementwise difference of two tensors with identical shapes.

        ``out = a - b`` with no broadcasting; the two operands must agree on
rank, every axis extent, and dtype, and the difference is computed in the
plan compute dtype. Order matters, so both tensor inputs must be supplied
explicitly: ``sub(h, saved)`` is ``h - saved``.
        """
        ...
    @overload
    def sum(self, x: Symbol, dim: int, *, keepdim: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Add up one non-batch axis.

        Sum over exactly one non-batch axis:
``out = x.sum(dim=dim, keepdim=keepdim)``.

With ``keepdim=False`` (the default) the output rank is one lower than the
input rank and the axes after ``dim`` shift down by one. With
``keepdim=True`` the rank is preserved and the reduced axis has extent 1.

Axis conventions follow the rest of HNDL: rank 2 is ``[B, F]``, rank 3 is
``[B, T, D]`` (``sum(1)`` adds up positions, ``sum(2)`` adds up features),
rank 4 is ``[B, C, H, W]`` (``sum(1)`` over channels, ``sum(2)`` over
height, ``sum(3)`` over width), and a 1-D convolution layout ``[B, C, L]``
reduces its length with ``sum(2)``.

Because HNDL tensors always keep a batch axis and at least one further
axis, reducing a rank-2 tensor without ``keepdim`` is rejected with
``E_CONSTRAINT``; use ``keepdim=True`` instead.

The layer has no parameters and behaves identically in train and eval
mode. The reduction accumulates in the incoming dtype and is not upcast,
so a long axis in ``float16`` can lose precision or overflow; scale the
inputs, use ``mean``, or run the plan in ``bfloat16``/``float32`` when
that matters.

Shape inference is bidirectional: a known output fixes every non-reduced
input axis, but the extent of the reduced axis itself carries no
information backward and must come from the input side.
        """
        ...
    @overload
    def sum(self, dim: int, *, keepdim: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Add up one non-batch axis.

        Sum over exactly one non-batch axis:
``out = x.sum(dim=dim, keepdim=keepdim)``.

With ``keepdim=False`` (the default) the output rank is one lower than the
input rank and the axes after ``dim`` shift down by one. With
``keepdim=True`` the rank is preserved and the reduced axis has extent 1.

Axis conventions follow the rest of HNDL: rank 2 is ``[B, F]``, rank 3 is
``[B, T, D]`` (``sum(1)`` adds up positions, ``sum(2)`` adds up features),
rank 4 is ``[B, C, H, W]`` (``sum(1)`` over channels, ``sum(2)`` over
height, ``sum(3)`` over width), and a 1-D convolution layout ``[B, C, L]``
reduces its length with ``sum(2)``.

Because HNDL tensors always keep a batch axis and at least one further
axis, reducing a rank-2 tensor without ``keepdim`` is rejected with
``E_CONSTRAINT``; use ``keepdim=True`` instead.

The layer has no parameters and behaves identically in train and eval
mode. The reduction accumulates in the incoming dtype and is not upcast,
so a long axis in ``float16`` can lose precision or overflow; scale the
inputs, use ``mean``, or run the plan in ``bfloat16``/``float32`` when
that matters.

Shape inference is bidirectional: a known output fixes every non-reduced
input axis, but the extent of the reduced axis itself carries no
information backward and must come from the input side.
        """
        ...
    @overload
    def swiglu(self, x: Symbol, hidden: int, *, bias: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """SwiGLU feed-forward block: a SiLU-gated projection folded back to the input width.

        The gated feed-forward block used by PaLM- and LLaMA-style transformers.
Two projections read the same input: one is passed through SiLU and gates
the other elementwise, and a third projection folds the product back to the
input width.

```text
out = down(silu(gate(x)) * up(x))
silu(v) = v * sigmoid(v)
```

The last axis carries the features `D`; every leading axis is a batch or
position axis, so `[B, D]` and `[B, T, D]` are both accepted and the map is
applied independently at each position. Image tensors `[B, C, H, W]` are
rejected with `E_CONSTRAINT`; flatten or reshape them first.

Submodules are `gate` and `up` (both `Linear(D, hidden)`) and `down`
(`Linear(hidden, D)`). Without biases the block holds `3 * D * hidden`
parameters; with `bias=True` it holds `3 * D * hidden + 2 * hidden + D`.
Because a gated block spends three matrices where a plain `feed_forward`
spends two, `hidden` is commonly set to about two thirds of the width a
plain block would use, for equal parameter count.

There is no dropout and no normalization here, and no running state, so
train and eval mode behave identically. Everything is computed in the
incoming dtype, with no upcasting.
        """
        ...
    @overload
    def swiglu(self, hidden: int, *, bias: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """SwiGLU feed-forward block: a SiLU-gated projection folded back to the input width.

        The gated feed-forward block used by PaLM- and LLaMA-style transformers.
Two projections read the same input: one is passed through SiLU and gates
the other elementwise, and a third projection folds the product back to the
input width.

```text
out = down(silu(gate(x)) * up(x))
silu(v) = v * sigmoid(v)
```

The last axis carries the features `D`; every leading axis is a batch or
position axis, so `[B, D]` and `[B, T, D]` are both accepted and the map is
applied independently at each position. Image tensors `[B, C, H, W]` are
rejected with `E_CONSTRAINT`; flatten or reshape them first.

Submodules are `gate` and `up` (both `Linear(D, hidden)`) and `down`
(`Linear(hidden, D)`). Without biases the block holds `3 * D * hidden`
parameters; with `bias=True` it holds `3 * D * hidden + 2 * hidden + D`.
Because a gated block spends three matrices where a plain `feed_forward`
spends two, `hidden` is commonly set to about two thirds of the width a
plain block would use, for equal parameter count.

There is no dropout and no normalization here, and no running state, so
train and eval mode behave identically. Everything is computed in the
incoming dtype, with no upcasting.
        """
        ...
    @overload
    def tanh(self, x: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Hyperbolic tangent, squashing values into (-1, 1).

        Elementwise ``tanh(x)``.
        """
        ...
    @overload
    def tanh(self, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Hyperbolic tangent, squashing values into (-1, 1).

        Elementwise ``tanh(x)``.
        """
        ...
    def token_scatter(self, base: Symbol, update: Symbol, indices: Symbol, *, weights: Symbol | None = None, mode: str = "add", name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Scatter processed active tokens back into a full sequence via residual add or out-of-place replace.

        Inverse of ``token_select``: merges a packed active token tensor
``update[B, K, D]`` back into the untouched residual stream
``base[B, T, D]`` at positions ``indices[B, K]:int64``.

```text
weighted = update * weights if weights is bound else update
out = base.scatter_add(1, indices, weighted)    # mode="add" (default)
out = base.scatter(1, indices, weighted)        # mode="replace"
```

When the optional ``weights`` port (shape ``[B, K, 1]`` or ``[B, K]``) is
connected, ``update`` is scaled elementwise by ``weights`` before
scattering, placing the router weight cleanly on the residual output path
so gradients propagate into ``base``, ``update``, ``weights``, and upstream
router logits.

- ``mode="add"`` adds ``weighted`` into ``base`` at ``indices``, leaving
  unselected positions equal to ``base`` (Mixture-of-Depths and
  Mixture-of-Recursions residual routing).
- ``mode="replace"`` overwrites the selected slots of ``base`` out of place
  with ``weighted`` while preserving all unselected positions of ``base``.
  Positions in ``indices`` should be unique per batch element in replace
  mode.

The operator is stateless with zero learnable parameters and supports
reverse-mode autograd, forward-mode AD (``fwAD``), ``torch.compile``,
``prepare_for_export``, and standalone PyTorch export.
        """
        ...
    def token_select(self, x: Symbol, scores: Symbol, k: int, *, preserve_order: bool = True, gate: str = "sigmoid", name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> tuple[Symbol, ...]:
        """Select top-k tokens per sequence from router logits, returning packed tokens, positions, and router weights.

        Expert-choice static-capacity token selector for dynamic token compute
architectures such as Mixture-of-Depths (MoD, arXiv:2404.02258) and
Mixture-of-Recursions (MoR, arXiv:2507.10524).

Given a sequence ``x[B, T, D]`` and per-token scalar router logits
``scores[B, T, 1]`` (or ``[B, T]``), selects the ``k`` highest-scoring
positions per batch element and returns three tensors:

```text
top_idx = topk(scores, k, dim=1).indices             # [B, k]
indices = sort(top_idx, dim=1) if preserve_order else top_idx
packed  = gather(x, dim=1, index=indices)            # [B, k, D]
weights = gate(scores)[indices]                      # [B, k, 1]
```

When ``preserve_order=True`` (the default), ``indices`` is sorted in
strictly ascending temporal order along axis 1 so downstream causal
attention or recurrent blocks operating on ``packed[B, k, D]`` never leak
future token information into earlier positions.

``gate`` controls how router weights are computed from ``scores``:

- ``"sigmoid"``: ``sigmoid(scores[b, indices[b, j]])`` independently per
  selected token.
- ``"softmax"``: ``softmax(scores, dim=1)[b, indices[b, j]]`` normalized
  over all ``T`` positions before gathering the selected ``k`` weights.
- ``"none"``: unit weights ``ones([B, k, 1])`` in ``x.dtype`` (hard
  selection with no gradient path into ``scores``).

The operator is stateless with zero learnable parameters. Gradients flow
through ``packed`` into the selected positions of ``x`` and through
``weights`` into ``scores`` (when ``gate != "none"``). Pair with
``token_scatter`` to merge processed active tokens back into the full
``[B, T, D]`` residual stream.
        """
        ...
    @overload
    def transformer_block(self, x: Symbol, heads: int, *, mlp_ratio: int = 4, activation: str = "gelu", norm: str = "layer_norm", causal: bool = False, dropout: float = 0.0, layer_scale: bool = False, layer_scale_init: float = 1e-05, eps: float = 1e-05, ffn_kind: str = "mlp", hidden: int = 0, rope: bool = False, rope_theta: float = 10000.0, kv_heads: int = 0, qk_norm: str = "none", bias: bool = True, head_dim: int = 0, window_size: int = 0, logit_softcap: float = 0.0, qkv_bias: bool = True, out_bias: bool = True, zero_centered: bool = False, post_norm: bool = False, sandwich_norm: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Pre-norm transformer block: residual self-attention followed by a residual feed-forward.

        One pre-norm transformer block on a ``[B, T, D]`` sequence: ``B``
examples of ``T`` positions with ``D`` features each. Both branches are
residual and both normalize their input rather than their output:

```text
x   = x + ls1 * attn(norm1(x))      # multi-head self-attention
out = x + ls2 * ffn(norm2(x))       # position-wise feed-forward
```

``ls1`` and ``ls2`` are the layer-scale gains, and are absent (a plain sum)
unless ``layer_scale`` is set. The block preserves its shape exactly, so
blocks stack by repetition and ``D`` flows through untouched in both
directions of the resolver.

**Submodules and parameter names.** The four children are ``norm1``,
``attn``, ``norm2`` and ``ffn``, so the state dict holds

| Path | Shape |
| --- | --- |
| `norm1.weight`, `norm1.bias` | `[D]` (no `bias` with `rms_norm`) |
| `attn.{q,k,v,o}_proj.weight` | `[D, D]` |
| `attn.{q,k,v,o}_proj.bias` | `[D]` |
| `norm2.weight`, `norm2.bias` | `[D]` (no `bias` with `rms_norm`) |
| `norm1_post.*`, `norm2_post.*` | `[D]`, only when `sandwich_norm=True` |
| `ffn.up.weight`, `ffn.up.bias` | `[hidden, D]`, `[hidden]` |
| `ffn.down.weight`, `ffn.down.bias` | `[D, hidden]`, `[D]` |
| `gamma1`, `gamma2` | `[D]`, only when `layer_scale` |

with ``hidden = mlp_ratio * D``. Those paths are what ``init`` and
``trainable`` target, for example ``init={"gamma1": 0.1}``.

**Attention.** `attention` with all four projections biased and no rotary
embeddings. ``heads`` must divide ``D``; the resolver reports
``E_CONSTRAINT`` when it does not. With ``causal=True`` position ``t``
attends only to positions ``<= t``, which makes a stack of blocks
autoregressive; with ``causal=False`` every position sees every other and
the block is a bidirectional encoder. There is no padding mask.

**Feed-forward.** `feed_forward` of inner width ``mlp_ratio * D``, so the
default ``mlp_ratio=4`` gives the classic ``4 * D`` transformer MLP.
``activation`` selects ``gelu``, ``gelu_tanh``, ``relu``, ``silu`` or
``quick_gelu``.

**Normalization.** ``norm="layer_norm"`` re-centers and rescales each
position; ``norm="rms_norm"`` only rescales and has no bias. Both use
``eps`` and both are affine. ``rms_norm`` accumulates its mean square in
float32 before casting back, as that operator documents. With
``sandwich_norm=True`` (mutually exclusive with ``post_norm=True``), an
additional normalization submodule (``norm1_post`` and ``norm2_post``) of
the same kind is applied after the attention and feed-forward sublayers
before layer scaling and residual addition (Huginn / Gemma-2 style).

**Layer scale.** With ``layer_scale=True`` each branch is multiplied by a
learned vector of width ``D`` — ``gamma1`` for attention and ``gamma2``
for the feed-forward — both filled with ``layer_scale_init``. A small
initial value (the default ``1e-5``) starts the block at almost exactly
the identity, which is what makes very deep stacks trainable.

**Correspondences.**

| Recipe | Arguments |
| --- | --- |
| GPT-2 | `transformer_block(heads, activation="gelu_tanh", causal=True)` |
| ViT / BERT-style encoder | `transformer_block(heads)` |
| LLaMA-style decoder | `transformer_block(heads, norm="rms_norm", causal=True)` |
| CaiT / DINOv2 | `transformer_block(heads, layer_scale=True)` |

(LLaMA-style architectures can use `ffn_kind="swiglu"` and `rope=True`
directly within `transformer_block`, or compose `attention(rope=True)` and
`swiglu` by hand.)

**Train and eval.** ``dropout`` is passed to both branches — the attention
weights and the feed-forward hidden activations — and is active in
training mode only. With ``dropout=0`` the block is deterministic in both
modes; there are no running statistics either way. Everything is computed
in the plan's compute dtype, apart from the float32 accumulation inside
``rms_norm``.
        """
        ...
    @overload
    def transformer_block(self, heads: int, *, mlp_ratio: int = 4, activation: str = "gelu", norm: str = "layer_norm", causal: bool = False, dropout: float = 0.0, layer_scale: bool = False, layer_scale_init: float = 1e-05, eps: float = 1e-05, ffn_kind: str = "mlp", hidden: int = 0, rope: bool = False, rope_theta: float = 10000.0, kv_heads: int = 0, qk_norm: str = "none", bias: bool = True, head_dim: int = 0, window_size: int = 0, logit_softcap: float = 0.0, qkv_bias: bool = True, out_bias: bool = True, zero_centered: bool = False, post_norm: bool = False, sandwich_norm: bool = False, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Pre-norm transformer block: residual self-attention followed by a residual feed-forward.

        One pre-norm transformer block on a ``[B, T, D]`` sequence: ``B``
examples of ``T`` positions with ``D`` features each. Both branches are
residual and both normalize their input rather than their output:

```text
x   = x + ls1 * attn(norm1(x))      # multi-head self-attention
out = x + ls2 * ffn(norm2(x))       # position-wise feed-forward
```

``ls1`` and ``ls2`` are the layer-scale gains, and are absent (a plain sum)
unless ``layer_scale`` is set. The block preserves its shape exactly, so
blocks stack by repetition and ``D`` flows through untouched in both
directions of the resolver.

**Submodules and parameter names.** The four children are ``norm1``,
``attn``, ``norm2`` and ``ffn``, so the state dict holds

| Path | Shape |
| --- | --- |
| `norm1.weight`, `norm1.bias` | `[D]` (no `bias` with `rms_norm`) |
| `attn.{q,k,v,o}_proj.weight` | `[D, D]` |
| `attn.{q,k,v,o}_proj.bias` | `[D]` |
| `norm2.weight`, `norm2.bias` | `[D]` (no `bias` with `rms_norm`) |
| `norm1_post.*`, `norm2_post.*` | `[D]`, only when `sandwich_norm=True` |
| `ffn.up.weight`, `ffn.up.bias` | `[hidden, D]`, `[hidden]` |
| `ffn.down.weight`, `ffn.down.bias` | `[D, hidden]`, `[D]` |
| `gamma1`, `gamma2` | `[D]`, only when `layer_scale` |

with ``hidden = mlp_ratio * D``. Those paths are what ``init`` and
``trainable`` target, for example ``init={"gamma1": 0.1}``.

**Attention.** `attention` with all four projections biased and no rotary
embeddings. ``heads`` must divide ``D``; the resolver reports
``E_CONSTRAINT`` when it does not. With ``causal=True`` position ``t``
attends only to positions ``<= t``, which makes a stack of blocks
autoregressive; with ``causal=False`` every position sees every other and
the block is a bidirectional encoder. There is no padding mask.

**Feed-forward.** `feed_forward` of inner width ``mlp_ratio * D``, so the
default ``mlp_ratio=4`` gives the classic ``4 * D`` transformer MLP.
``activation`` selects ``gelu``, ``gelu_tanh``, ``relu``, ``silu`` or
``quick_gelu``.

**Normalization.** ``norm="layer_norm"`` re-centers and rescales each
position; ``norm="rms_norm"`` only rescales and has no bias. Both use
``eps`` and both are affine. ``rms_norm`` accumulates its mean square in
float32 before casting back, as that operator documents. With
``sandwich_norm=True`` (mutually exclusive with ``post_norm=True``), an
additional normalization submodule (``norm1_post`` and ``norm2_post``) of
the same kind is applied after the attention and feed-forward sublayers
before layer scaling and residual addition (Huginn / Gemma-2 style).

**Layer scale.** With ``layer_scale=True`` each branch is multiplied by a
learned vector of width ``D`` — ``gamma1`` for attention and ``gamma2``
for the feed-forward — both filled with ``layer_scale_init``. A small
initial value (the default ``1e-5``) starts the block at almost exactly
the identity, which is what makes very deep stacks trainable.

**Correspondences.**

| Recipe | Arguments |
| --- | --- |
| GPT-2 | `transformer_block(heads, activation="gelu_tanh", causal=True)` |
| ViT / BERT-style encoder | `transformer_block(heads)` |
| LLaMA-style decoder | `transformer_block(heads, norm="rms_norm", causal=True)` |
| CaiT / DINOv2 | `transformer_block(heads, layer_scale=True)` |

(LLaMA-style architectures can use `ffn_kind="swiglu"` and `rope=True`
directly within `transformer_block`, or compose `attention(rope=True)` and
`swiglu` by hand.)

**Train and eval.** ``dropout`` is passed to both branches — the attention
weights and the feed-forward hidden activations — and is active in
training mode only. With ``dropout=0`` the block is deterministic in both
modes; there are no running statistics either way. Everything is computed
in the plan's compute dtype, apart from the float32 accumulation inside
``rms_norm``.
        """
        ...
    @overload
    def transpose(self, x: Symbol, dim0: int, dim1: int, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Swap two non-batch axes of the tensor.

        Returns ``x.transpose(dim0, dim1)``: the extents at ``dim0`` and
``dim1`` trade places and every other axis keeps its extent. The batch
axis 0 is never part of a swap, so both arguments are at least 1 and at
most 3 (the last axis of the deepest supported rank). Passing the same
axis twice is the identity.

Axis conventions. A rank-3 tensor is ``[B, T, D]`` for the sequence
operations — ``linear`` and the activations act on the last axis, ``D``,
across ``T`` positions — while 1-D convolution and pooling read rank 3 as
``[B, C, L]``, channels before length. ``transpose(1, 2)`` is the bridge
between the two readings, and a second ``transpose(1, 2)`` afterwards
returns to the sequence layout. At rank 4 the layout is ``[B, C, H, W]``,
so ``transpose(2, 3)`` swaps height and width and ``transpose(1, 3)``
exchanges channels with width.

The result is a view: it shares storage and autograd history with the
input and is generally not contiguous. Downstream operations handle
non-contiguous inputs; ``reshape`` and ``flatten`` copy when they must.
There are no parameters, no buffers, and no difference between train and
eval mode. The computation is a stride permutation, so it is exact in
every compute dtype.
        """
        ...
    @overload
    def transpose(self, dim0: int, dim1: int, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Swap two non-batch axes of the tensor.

        Returns ``x.transpose(dim0, dim1)``: the extents at ``dim0`` and
``dim1`` trade places and every other axis keeps its extent. The batch
axis 0 is never part of a swap, so both arguments are at least 1 and at
most 3 (the last axis of the deepest supported rank). Passing the same
axis twice is the identity.

Axis conventions. A rank-3 tensor is ``[B, T, D]`` for the sequence
operations — ``linear`` and the activations act on the last axis, ``D``,
across ``T`` positions — while 1-D convolution and pooling read rank 3 as
``[B, C, L]``, channels before length. ``transpose(1, 2)`` is the bridge
between the two readings, and a second ``transpose(1, 2)`` afterwards
returns to the sequence layout. At rank 4 the layout is ``[B, C, H, W]``,
so ``transpose(2, 3)`` swaps height and width and ``transpose(1, 3)``
exchanges channels with width.

The result is a view: it shares storage and autograd history with the
input and is generally not contiguous. Downstream operations handle
non-contiguous inputs; ``reshape`` and ``flatten`` copy when they must.
There are no parameters, no buffers, and no difference between train and
eval mode. The computation is a stride permutation, so it is exact in
every compute dtype.
        """
        ...
    @overload
    def unfold_batch(self, x: Symbol, size: int, axis: int = 1, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Unfold a static factor out of the batch axis (axis 0) into a new non-batch axis.

        Exact inverse of ``fold_batch``: splits a static factor ``size`` out of
symbolic axis 0 (``(size*m)*B -> m*B`` or ``size*B -> B``) into a new
non-batch axis at ``axis``.

Implemented as ``x.reshape(x.shape[0] // size, size, *x.shape[1:])``
followed by ``movedim(1, axis)`` when ``axis != 1``. Shape inference is
fully bidirectional: a known output shape ``[B, S, M, D]`` propagates
``[S*B, M, D]`` backward to upstream layers.
        """
        ...
    @overload
    def unfold_batch(self, size: int, axis: int = 1, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Unfold a static factor out of the batch axis (axis 0) into a new non-batch axis.

        Exact inverse of ``fold_batch``: splits a static factor ``size`` out of
symbolic axis 0 (``(size*m)*B -> m*B`` or ``size*B -> B``) into a new
non-batch axis at ``axis``.

Implemented as ``x.reshape(x.shape[0] // size, size, *x.shape[1:])``
followed by ``movedim(1, axis)`` when ``axis != 1``. Shape inference is
fully bidirectional: a known output shape ``[B, S, M, D]`` propagates
``[S*B, M, D]`` backward to upstream layers.
        """
        ...
    @overload
    def upsample(self, x: Symbol, scale_factor: int = 2, *, mode: str = "nearest", align_corners: bool = False, scale_factors: int | Sequence[int] = (), name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Enlarge spatial or volumetric axes by integer factors with a fixed interpolation kernel.

        Resamples the spatial axes of a ``[B, C, H, W]`` image or the volumetric
axes of a ``[B, C, T, H, W]`` video by exact integer factors. The channel
axis is untouched and there are no parameters, so train and eval behave
identically and the layer is a pure function of its input.

Supply uniform ``scale_factor`` or per-axis ``scale_factors`` (``(sH, sW)``
for rank-4, ``(sT, sH, sW)`` for rank-5). Modes:

- ``nearest`` repeats each input pixel or voxel along each scaled axis.
- ``bilinear`` and ``bicubic`` interpolate rank-4 ``[B, C, H, W]`` images.
- ``trilinear`` interpolates rank-5 ``[B, C, T, H, W]`` volumes.

``align_corners`` is meaningful only for ``bilinear``, ``bicubic``, and
``trilinear``; with ``nearest`` it must stay ``False``, and the underlying
PyTorch call receives ``None`` so no warning is emitted.

Resolution is bidirectional: a known input extent fixes the output, and a
known output extent fixes the input when it divides by the scale factor,
otherwise ``E_CONSTRAINT`` is reported.
        """
        ...
    @overload
    def upsample(self, scale_factor: int = 2, *, mode: str = "nearest", align_corners: bool = False, scale_factors: int | Sequence[int] = (), name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Enlarge spatial or volumetric axes by integer factors with a fixed interpolation kernel.

        Resamples the spatial axes of a ``[B, C, H, W]`` image or the volumetric
axes of a ``[B, C, T, H, W]`` video by exact integer factors. The channel
axis is untouched and there are no parameters, so train and eval behave
identically and the layer is a pure function of its input.

Supply uniform ``scale_factor`` or per-axis ``scale_factors`` (``(sH, sW)``
for rank-4, ``(sT, sH, sW)`` for rank-5). Modes:

- ``nearest`` repeats each input pixel or voxel along each scaled axis.
- ``bilinear`` and ``bicubic`` interpolate rank-4 ``[B, C, H, W]`` images.
- ``trilinear`` interpolates rank-5 ``[B, C, T, H, W]`` volumes.

``align_corners`` is meaningful only for ``bilinear``, ``bicubic``, and
``trilinear``; with ``nearest`` it must stay ``False``, and the underlying
PyTorch call receives ``None`` so no warning is emitted.

Resolution is bidirectional: a known input extent fixes the output, and a
known output extent fixes the input when it divides by the scale factor,
otherwise ``E_CONSTRAINT`` is reported.
        """
        ...
    def where(self, cond: Symbol, a: Symbol, b: Symbol, *, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Ternary conditional selection: out = where(cond, a, b).

        Ternary element-wise selection: out = torch.where(cond, a, b).
        """
        ...
    @overload
    def zeros_like(self, x: Symbol, *, value: float = 0.0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Emit a tensor of the same shape as the input filled with zeros (or a constant value).

        ``out = full_like(x, value, dtype=compute_dtype)``: emit a constant tensor
matching the runtime shape and device of ``x``, with no parameters and no
buffers.

```text
out.shape == x.shape
out[...]  =  value
```

``value`` defaults to ``0.0``, making ``zeros_like(x)`` a zero-initialized
recurrent state or scratchpad that adapts to any rank (2, 3, 4, or 5) and
any dynamic sequence length ``T`` at runtime.

The input port accepts any dtype, including integer token ids or boolean
masks, while the output always carries the plan's compute dtype
(``float32``, ``float16``, or ``bfloat16``). The emitted tensor is created
fresh on every call and detached from the autograd graph: it requires no
gradient and passes no gradient back to ``x``. Behavior is deterministic
and identical in train and eval mode.

Because the shape relation preserves all axes identically, shapes propagate
bidirectionally through ``zeros_like`` during resolution.
        """
        ...
    @overload
    def zeros_like(self, *, value: float = 0.0, name: str | None = None, policy: str | None = None, init: Mapping[str, Any] | None = None, trainable: Mapping[str, bool] | bool | None = None, tie: Mapping[str, str] | str | None = None) -> Symbol:
        """Emit a tensor of the same shape as the input filled with zeros (or a constant value).

        ``out = full_like(x, value, dtype=compute_dtype)``: emit a constant tensor
matching the runtime shape and device of ``x``, with no parameters and no
buffers.

```text
out.shape == x.shape
out[...]  =  value
```

``value`` defaults to ``0.0``, making ``zeros_like(x)`` a zero-initialized
recurrent state or scratchpad that adapts to any rank (2, 3, 4, or 5) and
any dynamic sequence length ``T`` at runtime.

The input port accepts any dtype, including integer token ids or boolean
masks, while the output always carries the plan's compute dtype
(``float32``, ``float16``, or ``bfloat16``). The emitted tensor is created
fresh on every call and detached from the autograd graph: it requires no
gradient and passes no gradient back to ``x``. Behavior is deterministic
and identical in train and eval mode.

Because the shape relation preserves all axes identically, shapes propagate
bidirectionally through ``zeros_like`` during resolution.
        """
        ...

ops: OperatorNamespace

def scope(prefix: str): ...

def capture_callable(
    fn: Callable[..., Any],
    *,
    input_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
    output_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
    dtype: str = 'float32',
    registry: Registry | None = None,
    limits: Mapping[str, int] | None = None,
    input_dtype: str | Mapping[str, str] | None = None,
) -> Graph: ...

def resolve_callable(
    fn: Callable[..., Any],
    *,
    input_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
    output_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
    dtype: str = 'float32',
    registry: Registry | None = None,
    limits: Mapping[str, int] | None = None,
    input_dtype: str | Mapping[str, str] | None = None,
) -> ResolvedPlan: ...
