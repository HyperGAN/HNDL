# `linear_attention`

Associative O(N) kernelized linear self-attention over a [B, T, D] sequence.

**Category:** sequence · **Identity:** `linear_attention@1`

## Shape

```text
x[B, T, D] -> out[B, T, D]
```

Relation: `out matches x[B, T, D]; heads divides D when head_dim=0, and kv_heads divides heads when kv_heads>0`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, T, D]` | compute |
| `out` | output | `out[B, T, D]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `heads` (positional) | int | required | >= 1 | Number of query attention heads; must divide model width D when head_dim=0. |
| `kv_heads` | int | `0` | >= 0 | Number of key/value heads for GQA/MQA; 0 defaults to heads. Must divide heads. |
| `head_dim` | int | `0` | >= 0 | Per-head dimension override; 0 defaults to D // heads. |
| `feature_map` | str | `"relu"` | one of `relu`, `elu_plus_one`, `silu` | Kernel feature map applied to Q and K: "relu" (SANA), "elu_plus_one" (elu(x)+1), or "silu". |
| `causal` | bool | `False` | — | Use causal associative prefix sums; enables incremental InferenceCache streaming. |
| `qkv_bias` | bool | `False` | — | Add a learned bias to the query, key, and value projections. |
| `out_bias` | bool | `True` | — | Add a learned bias to the output projection. |
| `eps` | float | `1e-06` | > 0 | Epsilon stabilizing the kernel attention denominator. |

## Description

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

## Examples

### Example 1

SANA-style bidirectional ReLU linear attention with 4 heads of width 8.

```python
linear_attention(4)
```

Input `['B', 16, 32]` → output `['B', 16, 32]`.

```text
Network: [B, 16, 32] -> [B, 16, 32]  dtype=float32
index  name  operation         input shape  output shape
0      n0    linear_attention  [B, 16, 32]  [B, 16, 32]
```

Parameters: 4,128

### Example 2

Causal grouped-query linear attention with ELU+1 feature map.

```python
linear_attention(4, kv_heads=2, feature_map="elu_plus_one", causal=True)
```

Input `['B', 12, 32]` → output `['B', 12, 32]`.

```text
Network: [B, 12, 32] -> [B, 12, 32]  dtype=float32
index  name  operation         input shape  output shape
0      n0    linear_attention  [B, 12, 32]  [B, 12, 32]
```

Parameters: 3,104

### Example 3

Linear attention with explicit head_dim=12 and SiLU kernel.

```python
linear_attention(2, head_dim=12, feature_map="silu", qkv_bias=True, out_bias=False)
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
index  name  operation         input shape  output shape
0      n0    linear_attention  [B, 8, 16]   [B, 8, 16]
```

Parameters: 1,608
