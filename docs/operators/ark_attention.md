# `ark_attention`

Attention Routing Kernel (Ark) hybrid softmax-and-linear attention with learned per-KV-head token routing.

**Category:** sequence · **Identity:** `ark_attention@1`

## Shape

```text
x[B, T, D] -> out[B, T, D]
```

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, T, D]` | compute |
| `out` | output | `out[B, T, D]` | compute |

**Policies:** `policy="nope"` (sequence.ark_nope@1: use_decay=False)

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `heads` (positional) | int | required | >= 1 | Number of query attention heads; must divide D when head_dim=0. |
| `kv_heads` | int | `0` | >= 0 | Number of key/value and routing heads for GQA/MQA; 0 defaults to heads. Must divide heads. |
| `head_dim` | int | `0` | >= 0 | Query and key dimension per head; 0 defaults to D // heads. |
| `v_head_dim` | int | `0` | >= 0 | Value dimension per head; 0 defaults to head_dim. |
| `lora_rank` | int | `32` | >= 0 | Low-rank adapter rank for linear-branch query/key specialization; 0 disables QK LoRA. |
| `feature_map` | str | `"elu"` | one of `elu`, `relu`, `exp` | Positive linear-branch kernel feature map in log-space: "elu" (1+ELU), "relu", or "exp". |
| `qk_norm` | bool | `True` | — | Apply independent per-head RMSNorm to exponential and linear queries and keys. |
| `use_decay` | bool | `True` | — | Apply a learned per-KV-head unmasked exponential decay gate across both branches. |
| `threshold` | float | `0.5` | > 0.0; < 1.0 | Hard routing threshold tau in (0, 1); tokens with router score > tau use the exponential KV branch. |
| `target_kv_ratio` | float | `0.1` | >= 0.0; <= 1.0 | Target fraction of tokens retained in the KV cache; guides initial cache capacity and budget control. |
| `chunk_size` | int | `64` | >= 1; <= 512 | Chunk length for log-space chunkwise linear-branch evaluation. |
| `bias` | bool | `False` | — | Add learned bias to Q, K, V, output gate, and output projections. |
| `router_bias` | bool | `False` | — | Add learned bias to the per-KV-head router projection. |
| `eps` | float | `1e-06` | > 0.0 | Epsilon for RMSNorm layers and the relu feature map. |

## Description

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

## Examples

### Example 1

GQA Ark attention with learned per-KV-head routing, QK LoRA, and exponential decay.

```python
ark_attention(4, kv_heads=2, lora_rank=8, chunk_size=16)
```

Input `['B', 16, 32]` → output `['B', 16, 32]`.

```text
Network: [B, 16, 32] -> [B, 16, 32]  dtype=float32
index  name  operation      input shape  output shape
0      n0    ark_attention  [B, 16, 32]  [B, 16, 32]
```

Parameters: 5,162

### Example 2

NoPE Ark attention selecting the built-in nope policy with decay disabled.

```python
ark_attention(4, kv_heads=2, lora_rank=8, chunk_size=16, policy="nope")
```

Input `['B', 16, 32]` → output `['B', 16, 32]`.

```text
Network: [B, 16, 32] -> [B, 16, 32]  dtype=float32
index  name  operation      input shape  output shape
0      n0    ark_attention  [B, 16, 32]  [B, 16, 32]
```

Parameters: 5,096
