# `ark_attention`

Attention Routing Kernels (Ark): a learned router sends each token, per KV group, to a KV cache (exponential kernel) or a fixed-size recurrent state (linear kernel).

**Category:** sequence · **Identity:** `ark_attention@1`

## Shape

```text
x[B, T, D] -> out[B, T, D]
```

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, T, D]` | compute |
| `out` | output | `out[B, T, D]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `heads` (positional) | int | required | >= 1 | Number of query heads; must divide width D when head_dim=0. |
| `kv_heads` | int | `0` | >= 0 | Number of KV groups for grouped-query routing; 0 means kv_heads == heads. Must divide heads. |
| `head_dim` | int | `0` | >= 0 | Dimension per head; 0 defaults to D // heads. |
| `router_threshold` | float | `0.5` | > 0; < 1 | Routing threshold tau: a token is retained in the KV cache when its router score exceeds tau; equality routes to the recurrent state. |
| `target_kv_fraction` | float | `0.1` | >= 0; <= 1 | Target fraction of entries kept in the KV cache (c*_KV) for the router budget loss. |
| `feature_map` | str | `"elu_plus_one"` | one of `elu_plus_one`, `relu`, `exp` | Linear-kernel feature map phi: "elu_plus_one" (1 + ELU, the paper default), "relu" (ReLU + eps), or "exp". |
| `lora_rank` | int | `8` | >= 0 | Rank of the linear-branch-only Q/K LoRA adapters (applied before QK norm); 0 disables them. |
| `routing` | str | `"learned"` | one of `learned`, `all_kv`, `all_recurrent` | Routing policy: "learned" uses the router; "all_kv" and "all_recurrent" force every entry into one memory (the paper's Section 7 interventions). |
| `decay` | bool | `True` | — | Use the shared scalar data-dependent forget gate for both branches; False fixes every gate to 1 (the NoPE-layer ablation variant). |
| `bias` | bool | `False` | — | Add learned bias to the Q/K/V, gate and output projections. |
| `eps` | float | `1e-06` | > 0 | Epsilon for the per-branch QK RMSNorm and the output RMSNorm. |

## Parameter roles

| Parameter | Role |
| --- | --- |
| `exp_q_norm` | `norm_scale` |
| `exp_k_norm` | `norm_scale` |
| `lin_q_norm` | `norm_scale` |
| `lin_k_norm` | `norm_scale` |
| `out_norm_weight` | `norm_scale` |

## Description

Attention Routing Kernels (Ark), from Bick et al., "Not Every Token
Deserves Softmax" (arXiv:2612.06276).

For each token, in each KV group, a learned router (Eq. 7)

```text
r_tilde = sigmoid(W_R x_t)          # one row of W_R per KV group, no bias
r       = 1[r_tilde > tau]          # equality routes to the recurrent state
```

sends the entry to exactly one of two memories: retained entries stay in a
KV cache and are read through the exponential kernel; the rest are folded
into a fixed-size recurrent state ``S`` (``head_dim x head_dim``) with
normalizer state ``z``, read through the linear kernel
``phi(q)^T phi(k)`` with ``phi = 1 + ELU`` by default. Both branches share
one scalar data-dependent forget gate ``f_t in (0, 1)`` per KV group and
one output denominator (Eq. 5):

```text
S_t = f_t S_{t-1} + (1 - r_t) phi(k_t) v_t^T
z_t = f_t z_{t-1} + (1 - r_t) phi(k_t)
o_t = [S_t^T phi(q_t) + sum_{j in R(t)} exp(q_t^T k_j) f_{j:t} v_j]
      / [phi(q_t)^T z_t + sum_{j in R(t)} exp(q_t^T k_j) f_{j:t}]
```

The exponential branch uses the base Q/K projections; the linear branch
adds low-rank Q/K adapters (``lora_rank``, up-projections zero-initialized)
before its own QK-RMSNorm; each branch RMS-normalizes its queries and keys
separately. There are no short convolutions and no RoPE: decay is the
positional mechanism, applied at every position including retained ones.
The merged output is RMS-normalized, multiplied by a swish (SiLU) output
gate and projected back to ``D``.

The forward pass uses hard routing decisions, so the language-modeling
loss gives the router no gradient (paper Section 3.2); the router is
trained by :meth:`router_losses`, whose approximation and budget losses
update only ``router_proj``. :meth:`initial_state` and :meth:`step`
implement the Section 4.4 decode: a fixed-size recurrent state plus only
the retained KV entries. :meth:`memory_accounting` reports the Section
4.5 carried-memory elements for a routing mask.

The paper leaves two details open; this implementation chooses: the decay
gate is a per-KV-group sigmoid projection whose bias starts at 3.0
(``f`` near 0.95), and the QK LoRA rank defaults to 8. The Triton
chunkwise/packed kernels of paper Section 4 are not reproduced; this is
the portable PyTorch form, mathematically identical to Eq. 4-6.

## Examples

### Example 1

Ark mixer with 4 heads and 4 KV groups; the router retains about 10% of entries by target.

```python
ark_attention(4)
```

Input `['B', 16, 64]` → output `['B', 16, 64]`.

```text
Network: [B, 16, 64] -> [B, 16, 64]  dtype=float32
index  name  operation      input shape  output shape
0      n0    ark_attention  [B, 16, 64]  [B, 16, 64]
```

Parameters: 23,172

### Example 2

Grouped-query Ark with every entry forced to the KV cache (decayed softmax attention).

```python
ark_attention(4, kv_heads=2, routing="all_kv")
```

Input `['B', 12, 32]` → output `['B', 12, 32]`.

```text
Network: [B, 12, 32] -> [B, 12, 32]  dtype=float32
index  name  operation      input shape  output shape
0      n0    ark_attention  [B, 12, 32]  [B, 12, 32]
```

Parameters: 5,058

### Example 3

Ark with an explicit head_dim, rank-4 linear-branch QK adapters and the ReLU feature map.

```python
ark_attention(2, head_dim=16, lora_rank=4, feature_map="relu")
```

Input `['B', 12, 32]` → output `['B', 12, 32]`.

```text
Network: [B, 12, 32] -> [B, 12, 32]  dtype=float32
index  name  operation      input shape  output shape
0      n0    ark_attention  [B, 12, 32]  [B, 12, 32]
```

Parameters: 5,858
