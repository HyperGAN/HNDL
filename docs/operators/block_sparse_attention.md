# `block_sparse_attention`

Unified composable block-sparse attention on pre-projected Q, K, V supporting MoBA/NSA/DSA top-k, VAR/Infinity block-causal, MIT Radial 3D, BD3-LM staircase, and GNA/NATTEN neighborhood patterns.

**Category:** sequence · **Identity:** `block_sparse_attention@1`

## Shape

```text
q[B, T, D_q], k[B, T, D_k], v[B, T, D_v], block_scores? -> out[B, T, D_o]
```

Relation: `q[B, T, heads*head_dim], k[B, T, kv_heads*head_dim], v[B, T, kv_heads*v_head_dim], optional block_scores[B, 1|kv_heads|heads, T, ceil(T/block_size)] (pattern='topk' only) -> out[B, T, heads*v_head_dim]`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `q` | input | `q[B, T, D_q]` | compute |
| `k` | input | `k[B, T, D_k]` | compute |
| `v` | input | `v[B, T, D_v]` | compute |
| `block_scores` | input (optional) | `block_scores?` | compute |
| `out` | output | `out[B, T, D_o]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `heads` (positional) | int | required | >= 1 | Number of query attention heads. |
| `kv_heads` | int | `0` | >= 0 | Number of key/value heads for GQA/MQA; 0 means kv_heads == heads. Must divide heads. |
| `head_dim` | int | `0` | >= 0 | Per-head Q/K dimension override; 0 infers from q/k widths. |
| `pattern` | str | `"topk"` | one of `topk`, `block_causal`, `radial`, `staircase`, `neighborhood` | Block sparsity mode: 'topk' (MoBA/NSA/DSA), 'block_causal' (VAR/Infinity), 'radial' (3D video), 'staircase' (BD3-LM block diffusion), or 'neighborhood' (GNA/NATTEN 1D/2D/3D). |
| `block_size` | int | `16` | >= 1 | Key/value block size for pattern='topk' or diffusion block length for pattern='staircase'. |
| `top_k` | int | `2` | >= 1 | Number of selected blocks per query for pattern='topk' (past blocks when causal=True). |
| `block_sizes` | ints | `()` | >= 1 | Ordered token counts per block/scale summing to T for pattern='block_causal'. |
| `grid_shape` | ints | `()` | >= 1 | Grid shape covering T tokens: 3D (F, H, W) for pattern='radial', or 1D/2D/3D for pattern='neighborhood'. |
| `sink_frames` | int | `1` | >= 0 | Number of leading attention-sink frames always attended to for pattern='radial'. |
| `causal` | bool | `True` | — | Enforce causal masking (past blocks + causal current block for 'topk'; required True for 'block_causal' and 'staircase'; causal vs bidirectional for 'radial' and 'neighborhood'). |
| `qk_scale` | float | `0.0` | >= 0.0 | Explicit dot-product scale overriding 1 / sqrt(head_dim); 0.0 uses 1 / sqrt(head_dim). |
| `logit_softcap` | float | `0.0` | >= 0.0 | Logit soft-capping value C applied before masking; 0.0 disables soft-capping. |
| `dropout` | float | `0.0` | >= 0.0; < 1.0 | Dropout probability on attention weights, applied in training mode only. |
| `window_size` | ints | `()` | >= 1 | Per-axis window sizes matching grid_shape for pattern='neighborhood' (GNA/NATTEN). |
| `stride` | ints | `()` | >= 1 | Per-axis stride sizes (default: all 1s) for pattern='neighborhood'; each stride <= window_size. |
| `dilation` | ints | `()` | >= 1 | Per-axis dilation factors (default: all 1s) for pattern='neighborhood'; requires window_size * dilation <= grid_shape. |
| `v_head_dim` | int | `0` | >= 0 | Per-head value/output dimension override; 0 infers from v/out widths (supports decoupled MLA QK/V dims). |

## Description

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

## Examples

### Example 1

Moonshot MoBA causal top-k block-sparse GQA using mean-pooled key block centroids.

```python
q = linear(x, 32, bias=False)
k = linear(x, 16, bias=False)
v = linear(x, 16, bias=False)
block_sparse_attention(q, k, v, 4, kv_heads=2, pattern="topk", block_size=4, top_k=2, causal=True)
```

Input `['B', 16, 32]` → output `['B', 16, 32]`.

```text
Network: [B, 16, 32] -> [B, 16, 32]  dtype=float32
name  operation               input shapes                                                                     output shapes
n0    linear                  x=input:x:[B, 16, 32]                                                            out=[B, 16, 32]
n1    linear                  x=input:x:[B, 16, 32]                                                            out=[B, 16, 16]
n2    linear                  x=input:x:[B, 16, 32]                                                            out=[B, 16, 16]
n3    block_sparse_attention  q=node:n0/out:[B, 16, 32], k=node:n1/out:[B, 16, 16], v=node:n2/out:[B, 16, 16]  out=[B, 16, 32]
```

Parameters: 2,048

### Example 2

DeepSeek NSA fine selection branch driven by external per-KV-group block scores [B, H_kv, T, N_blk].

```python
q = linear(x, 32, bias=False)
k = linear(x, 16, bias=False)
v = linear(x, 16, bias=False)
s = transpose(reshape(linear(x, 8, bias=False), 16, 2, 4), 1, 2)
block_sparse_attention(q, k, v, 4, kv_heads=2, pattern="topk", block_size=4, top_k=2, causal=True, block_scores=s)
```

Input `['B', 16, 32]` → output `['B', 16, 32]`.

```text
Network: [B, 16, 32] -> [B, 16, 32]  dtype=float32
name  operation               input shapes                                                                                                             output shapes
n0    linear                  x=input:x:[B, 16, 32]                                                                                                    out=[B, 16, 32]
n1    linear                  x=input:x:[B, 16, 32]                                                                                                    out=[B, 16, 16]
n2    linear                  x=input:x:[B, 16, 32]                                                                                                    out=[B, 16, 16]
n3    linear                  x=input:x:[B, 16, 32]                                                                                                    out=[B, 16, 8]
n4    reshape                 x=node:n3/out:[B, 16, 8]                                                                                                 out=[B, 16, 2, 4]
n5    transpose               x=node:n4/out:[B, 16, 2, 4]                                                                                              out=[B, 2, 16, 4]
n6    block_sparse_attention  q=node:n0/out:[B, 16, 32], k=node:n1/out:[B, 16, 16], v=node:n2/out:[B, 16, 16], block_scores=node:n5/out:[B, 2, 16, 4]  out=[B, 16, 32]
```

Parameters: 2,304

### Example 3

VAR / Infinity multi-scale block-causal attention over scales 1x1, 2x2, 3x3, 4x4 (T=30).

```python
q = linear(x, 32, bias=False)
k = linear(x, 32, bias=False)
v = linear(x, 32, bias=False)
block_sparse_attention(q, k, v, 4, pattern="block_causal", block_sizes=(1, 4, 9, 16))
```

Input `['B', 30, 32]` → output `['B', 30, 32]`.

```text
Network: [B, 30, 32] -> [B, 30, 32]  dtype=float32
name  operation               input shapes                                                                     output shapes
n0    linear                  x=input:x:[B, 30, 32]                                                            out=[B, 30, 32]
n1    linear                  x=input:x:[B, 30, 32]                                                            out=[B, 30, 32]
n2    linear                  x=input:x:[B, 30, 32]                                                            out=[B, 30, 32]
n3    block_sparse_attention  q=node:n0/out:[B, 30, 32], k=node:n1/out:[B, 30, 32], v=node:n2/out:[B, 30, 32]  out=[B, 30, 32]
```

Parameters: 3,072

### Example 4

MIT Radial Attention O(n log n) spatiotemporal 3D video DiT attention over (F=4, H=2, W=2).

```python
q = linear(x, 32, bias=False)
k = linear(x, 32, bias=False)
v = linear(x, 32, bias=False)
block_sparse_attention(q, k, v, 4, pattern="radial", grid_shape=(4, 2, 2), sink_frames=1, causal=False)
```

Input `['B', 16, 32]` → output `['B', 16, 32]`.

```text
Network: [B, 16, 32] -> [B, 16, 32]  dtype=float32
name  operation               input shapes                                                                     output shapes
n0    linear                  x=input:x:[B, 16, 32]                                                            out=[B, 16, 32]
n1    linear                  x=input:x:[B, 16, 32]                                                            out=[B, 16, 32]
n2    linear                  x=input:x:[B, 16, 32]                                                            out=[B, 16, 32]
n3    block_sparse_attention  q=node:n0/out:[B, 16, 32], k=node:n1/out:[B, 16, 32], v=node:n2/out:[B, 16, 32]  out=[B, 16, 32]
```

Parameters: 3,072

### Example 5

BD3-LM 2T=[x_noisy, x_clean] staircase block-diffusion attention with block_size=4.

```python
q = linear(x, 32, bias=False)
k = linear(x, 32, bias=False)
v = linear(x, 32, bias=False)
block_sparse_attention(q, k, v, 4, pattern="staircase", block_size=4)
```

Input `['B', 16, 32]` → output `['B', 16, 32]`.

```text
Network: [B, 16, 32] -> [B, 16, 32]  dtype=float32
name  operation               input shapes                                                                     output shapes
n0    linear                  x=input:x:[B, 16, 32]                                                            out=[B, 16, 32]
n1    linear                  x=input:x:[B, 16, 32]                                                            out=[B, 16, 32]
n2    linear                  x=input:x:[B, 16, 32]                                                            out=[B, 16, 32]
n3    block_sparse_attention  q=node:n0/out:[B, 16, 32], k=node:n1/out:[B, 16, 32], v=node:n2/out:[B, 16, 32]  out=[B, 16, 32]
```

Parameters: 3,072

### Example 6

GNA / NATTEN 2D strided neighborhood attention on a 4x4 grid.

```python
q = linear(x, 32, bias=False)
k = linear(x, 32, bias=False)
v = linear(x, 32, bias=False)
block_sparse_attention(q, k, v, 4, pattern="neighborhood", grid_shape=(4, 4), window_size=(3, 3), stride=(2, 2), causal=False)
```

Input `['B', 16, 32]` → output `['B', 16, 32]`.

```text
Network: [B, 16, 32] -> [B, 16, 32]  dtype=float32
name  operation               input shapes                                                                     output shapes
n0    linear                  x=input:x:[B, 16, 32]                                                            out=[B, 16, 32]
n1    linear                  x=input:x:[B, 16, 32]                                                            out=[B, 16, 32]
n2    linear                  x=input:x:[B, 16, 32]                                                            out=[B, 16, 32]
n3    block_sparse_attention  q=node:n0/out:[B, 16, 32], k=node:n1/out:[B, 16, 32], v=node:n2/out:[B, 16, 32]  out=[B, 16, 32]
```

Parameters: 3,072
