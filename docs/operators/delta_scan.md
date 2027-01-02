# `delta_scan`

Composable pre-projected gated delta / Householder recurrence with chunkwise parallel WY evaluation and O(1) state.

**Category:** sequence · **Identity:** `delta_scan@1`

## Shape

```text
q[B, T, D_q], k[B, T, D_k], v[B, T, D_v], beta[B, T, H], log_decay? -> out[B, T, D_o]
```

Relation: `q[B, T, heads*head_dim], k[B, T, heads*head_dim], v[B, T, heads*v_head_dim], beta[B, T, heads], optional log_decay[B, T, heads] or [B, T, heads*head_dim] -> out[B, T, heads*v_head_dim]`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `q` | input | `q[B, T, D_q]` | compute |
| `k` | input | `k[B, T, D_k]` | compute |
| `v` | input | `v[B, T, D_v]` | compute |
| `beta` | input | `beta[B, T, H]` | compute |
| `log_decay` | input (optional) | `log_decay?` | compute |
| `out` | output | `out[B, T, D_o]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `heads` (positional) | int | required | >= 1 | Number of recurrence heads. |
| `head_dim` | int | `0` | >= 0 | Per-head Q/K dimension override; 0 infers from q/k widths. |
| `v_head_dim` | int | `0` | >= 0 | Per-head value/output dimension override; 0 infers from v/out widths and may differ from head_dim. |
| `chunk_size` | int | `64` | >= 1; <= 512 | Chunk size for parallel WY triangular-solve evaluation. |

## Description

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

## Examples

### Example 1

Un-decayed DeltaNet / Householder recurrence with beta in (0, 2) enabling negative eigenvalues.

```python
q = l2_norm(linear(x, 32, bias=False))
k = l2_norm(linear(x, 32, bias=False))
v = linear(x, 32, bias=False)
beta = scale(sigmoid(linear(x, 2)), 2.0)
delta_scan(q, k, v, beta, 2, chunk_size=16)
```

Input `['B', 16, 32]` → output `['B', 16, 32]`.

```text
Network: [B, 16, 32] -> [B, 16, 32]  dtype=float32
name  operation   input shapes                                                                                                  output shapes
n0    linear      x=input:x:[B, 16, 32]                                                                                         out=[B, 16, 32]
n1    l2_norm     x=node:n0/out:[B, 16, 32]                                                                                     out=[B, 16, 32]
n2    linear      x=input:x:[B, 16, 32]                                                                                         out=[B, 16, 32]
n3    l2_norm     x=node:n2/out:[B, 16, 32]                                                                                     out=[B, 16, 32]
n4    linear      x=input:x:[B, 16, 32]                                                                                         out=[B, 16, 32]
n5    linear      x=input:x:[B, 16, 32]                                                                                         out=[B, 16, 2]
n6    sigmoid     x=node:n5/out:[B, 16, 2]                                                                                      out=[B, 16, 2]
n7    scale       x=node:n6/out:[B, 16, 2]                                                                                      out=[B, 16, 2]
n8    delta_scan  q=node:n1/out:[B, 16, 32], k=node:n3/out:[B, 16, 32], v=node:n4/out:[B, 16, 32], beta=node:n7/out:[B, 16, 2]  out=[B, 16, 32]
```

Parameters: 3,138

### Example 2

Gated delta scan with decoupled head_dim=8 and v_head_dim=16 plus head-wise log-decay.

```python
q = l2_norm(linear(x, 16, bias=False))
k = l2_norm(linear(x, 16, bias=False))
v = linear(x, 32, bias=False)
beta = scale(sigmoid(linear(x, 2)), 2.0)
log_g = scale(softplus(linear(x, 2)), -1.0)
delta_scan(q, k, v, beta, 2, log_decay=log_g, chunk_size=8)
```

Input `['B', 12, 32]` → output `['B', 12, 32]`.

```text
Network: [B, 12, 32] -> [B, 12, 32]  dtype=float32
name  operation   input shapes                                                                                                                                     output shapes
n0    linear      x=input:x:[B, 12, 32]                                                                                                                            out=[B, 12, 16]
n1    l2_norm     x=node:n0/out:[B, 12, 16]                                                                                                                        out=[B, 12, 16]
n2    linear      x=input:x:[B, 12, 32]                                                                                                                            out=[B, 12, 16]
n3    l2_norm     x=node:n2/out:[B, 12, 16]                                                                                                                        out=[B, 12, 16]
n4    linear      x=input:x:[B, 12, 32]                                                                                                                            out=[B, 12, 32]
n5    linear      x=input:x:[B, 12, 32]                                                                                                                            out=[B, 12, 2]
n6    sigmoid     x=node:n5/out:[B, 12, 2]                                                                                                                         out=[B, 12, 2]
n7    scale       x=node:n6/out:[B, 12, 2]                                                                                                                         out=[B, 12, 2]
n8    linear      x=input:x:[B, 12, 32]                                                                                                                            out=[B, 12, 2]
n9    softplus    x=node:n8/out:[B, 12, 2]                                                                                                                         out=[B, 12, 2]
n10   scale       x=node:n9/out:[B, 12, 2]                                                                                                                         out=[B, 12, 2]
n11   delta_scan  q=node:n1/out:[B, 12, 16], k=node:n3/out:[B, 12, 16], v=node:n4/out:[B, 12, 32], beta=node:n7/out:[B, 12, 2], log_decay=node:n10/out:[B, 12, 2]  out=[B, 12, 32]
```

Parameters: 2,180
