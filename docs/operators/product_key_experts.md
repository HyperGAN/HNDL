# `product_key_experts`

O(sqrt(N)) 2D product-key routing over N = subkeys**2 sparse singleton rank-1 experts (PEER).

**Category:** memory · **Identity:** `product_key_experts@1`

## Shape

```text
x[B, ..., D] -> out[B, ..., D]
```

Relation: `x[B, D] or x[B, T, D] -> out matching x`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, ..., D]` | compute |
| `out` | output | `out[B, ..., D]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `subkeys` (positional) | int | required | >= 2; <= 46340 | Number of sub-keys per 2D factor bank (K_sub >= 2); total singleton experts N = subkeys ** 2. |
| `heads` | int | `4` | >= 1; <= 2147483647 | Number of independent product-key retrieval heads. |
| `top_k` | int | `8` | >= 1; <= 2147483647 | Number of top singleton experts retrieved per head (1 <= top_k <= subkeys ** 2). |
| `key_dim` | int | `32` | >= 2; <= 2147483647 | Per-head query/key dimension (must be even; split equally across both sub-key banks). |
| `activation` | str | `"gelu"` | one of `gelu`, `silu`, `relu` | Nonlinearity applied to each singleton expert projection u^T x. |
| `query_norm` | str | `"layer_norm"` | one of `layer_norm`, `rms_norm`, `none` | Per-head normalization applied to projected queries before sub-key scoring. |
| `eps` | float | `1e-06` | > 0.0 | Numerical stability epsilon for query_norm. |

## Parameter roles

| Parameter | Role |
| --- | --- |
| `keys_a` | `embedding` |
| `keys_b` | `embedding` |
| `u_weights` | `embedding` |
| `v_weights` | `embedding` |

## Description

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

## Examples

### Example 1

PEER sequence layer over 64 singleton experts (8x8 product keys) with 4 heads and top-6 retrieval.

```python
product_key_experts(8, heads=4, top_k=6, key_dim=16)
```

Input `['B', 6, 16]` → output `['B', 6, 16]`.

```text
Network: [B, 6, 16] -> [B, 6, 16]  dtype=float32
index  name  operation            input shape  output shape
0      n0    product_key_experts  [B, 6, 16]   [B, 6, 16]
```

Parameters: 3,616

### Example 2

Rank-2 [B, D] PEER layer with RMSNorm queries, SiLU experts, and top_k > subkeys.

```python
product_key_experts(4, heads=2, top_k=6, key_dim=8, activation="silu", query_norm="rms_norm")
```

Input `['B', 16]` → output `['B', 16]`.

```text
Network: [B, 16] -> [B, 16]  dtype=float32
index  name  operation            input shape  output shape
0      n0    product_key_experts  [B, 16]      [B, 16]
```

Parameters: 840

### Example 3

256 singleton experts (16x16 product keys) sandwiched between linear projections.

```python
linear(24)
product_key_experts(16, heads=2, top_k=4, key_dim=12, activation="relu", query_norm="none")
linear()
```

Input `['B', 6, 12]` → output `['B', 6, 8]`.

```text
Network: [B, 6, 12] -> [B, 6, 8]  dtype=float32
index  name  operation            input shape  output shape
0      n0    linear               [B, 6, 12]   [B, 6, 24]
1      n1    product_key_experts  [B, 6, 24]   [B, 6, 24]
2      n2    linear               [B, 6, 24]   [B, 6, 8]
```

Parameters: 13,760
