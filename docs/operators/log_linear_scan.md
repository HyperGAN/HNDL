# `log_linear_scan`

Log-Linear Attention (arXiv:2506.04761) causal Fenwick-tree multi-scale linear scan.

**Category:** sequence · **Identity:** `log_linear_scan@1`

## Shape

```text
q[B, T, D_k], k[B, T, D_k], v[B, T, D_v], lam[B, T, D_l], log_decay? -> out[B, T, D_v]
```

Relation: `q, k[B, T, heads*head_dim], v[B, T, heads*v_head_dim], lam[B, T, heads*L], optional log_decay[B, T, heads] -> out[B, T, heads*v_head_dim]`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `q` | input | `q[B, T, D_k]` | compute |
| `k` | input | `k[B, T, D_k]` | compute |
| `v` | input | `v[B, T, D_v]` | compute |
| `lam` | input | `lam[B, T, D_l]` | compute |
| `log_decay` | input (optional) | `log_decay?` | compute |
| `out` | output | `out[B, T, D_v]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `heads` (positional) | int | required | >= 1 | Number of attention heads H. |
| `head_dim` | int | `0` | >= 0 | Per-head Q/K dimension D_k override; 0 infers from q/k width // heads. |
| `v_head_dim` | int | `0` | >= 0 | Per-head value/output dimension D_v override; 0 infers from v/out width // heads. |
| `max_levels` | int | `0` | >= 0 | Number of Fenwick dyadic scale levels L; 0 infers from lam width // heads. |
| `normalize` | bool | `False` | — | Divide numerator by smooth stabilized query-key sum denominator (sqrt(den^2 + 1) + eps). |
| `eps` | float | `1e-06` | > 0 | Epsilon stabilizing denominator when normalize=True. |

## Description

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

## Examples

### Example 1

Composable 4-head, 3-level Fenwick-tree Log-Linear Attention scan.

```python
q = linear(x, 16, bias=False)
k = linear(x, 16, bias=False)
v = linear(x, 16, bias=False)
lam = sigmoid(linear(x, 12))
log_linear_scan(q, k, v, lam, 4)
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
name  operation        input shapes                                                                                              output shapes
n0    linear           x=input:x:[B, 8, 16]                                                                                      out=[B, 8, 16]
n1    linear           x=input:x:[B, 8, 16]                                                                                      out=[B, 8, 16]
n2    linear           x=input:x:[B, 8, 16]                                                                                      out=[B, 8, 16]
n3    linear           x=input:x:[B, 8, 16]                                                                                      out=[B, 8, 12]
n4    sigmoid          x=node:n3/out:[B, 8, 12]                                                                                  out=[B, 8, 12]
n5    log_linear_scan  q=node:n0/out:[B, 8, 16], k=node:n1/out:[B, 8, 16], v=node:n2/out:[B, 8, 16], lam=node:n4/out:[B, 8, 12]  out=[B, 8, 16]
```

Parameters: 972

### Example 2

Decoupled D_k/D_v Log-Linear scan with causal log-decay and denominator normalization.

```python
q = linear(x, 8, bias=False)
k = linear(x, 8, bias=False)
v = linear(x, 16, bias=False)
lam = sigmoid(linear(x, 6))
g = scale(softplus(linear(x, 2)), -1.0)
log_linear_scan(q, k, v, lam, 2, log_decay=g, max_levels=3, normalize=True)
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
name  operation        input shapes                                                                                                                            output shapes
n0    linear           x=input:x:[B, 8, 16]                                                                                                                    out=[B, 8, 8]
n1    linear           x=input:x:[B, 8, 16]                                                                                                                    out=[B, 8, 8]
n2    linear           x=input:x:[B, 8, 16]                                                                                                                    out=[B, 8, 16]
n3    linear           x=input:x:[B, 8, 16]                                                                                                                    out=[B, 8, 6]
n4    sigmoid          x=node:n3/out:[B, 8, 6]                                                                                                                 out=[B, 8, 6]
n5    linear           x=input:x:[B, 8, 16]                                                                                                                    out=[B, 8, 2]
n6    softplus         x=node:n5/out:[B, 8, 2]                                                                                                                 out=[B, 8, 2]
n7    scale            x=node:n6/out:[B, 8, 2]                                                                                                                 out=[B, 8, 2]
n8    log_linear_scan  q=node:n0/out:[B, 8, 8], k=node:n1/out:[B, 8, 8], v=node:n2/out:[B, 8, 16], lam=node:n4/out:[B, 8, 6], log_decay=node:n7/out:[B, 8, 2]  out=[B, 8, 16]
```

Parameters: 648
