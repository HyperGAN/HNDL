# `boundary_pack`

Pack tokens selected by a boolean boundary threshold into static capacity K with causal segment IDs and validity mask.

**Category:** sequence · **Identity:** `boundary_pack@1`

## Shape

```text
x[B, T, D], probs -> packed[B, K, D], packed_probs[B, K, 1], seg_ids[B, T]:int64, valid_mask[B, K]:bool
```

Relation: `x[B, T, D], probs[B, T, 1] or [B, T] -> packed[B, max_chunks, D], packed_probs[B, max_chunks, 1], seg_ids[B, T]:int64, valid_mask[B, max_chunks]:bool with 1 <= max_chunks <= T`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, T, D]` | compute |
| `probs` | input | `probs` | compute |
| `packed` | output | `packed[B, K, D]` | compute |
| `packed_probs` | output | `packed_probs[B, K, 1]` | compute |
| `seg_ids` | output | `seg_ids[B, T]:int64` | int64 |
| `valid_mask` | output | `valid_mask[B, K]:bool` | bool |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `max_chunks` (positional) | int | required | >= 1; <= 2147483647; binds `K` | Static compressed sequence capacity K per batch element (1 <= max_chunks <= T). |
| `threshold` | float | `0.5` | — | Boundary threshold: positions with probs >= threshold start a new chunk. |
| `force_first` | bool | `True` | — | Force position 0 to be a boundary (b_0 = 1), matching H-Net causal chunking. |

## Description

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

## Examples

### Example 1

Compress a 16-token sequence into up to 8 dynamic chunks with force_first=True.

```python
probs = sigmoid(linear(x, 1, bias=False))
packed, p_probs, seg_ids, valid = boundary_pack(x, probs, 8)
broadcast_mul(packed, p_probs)
```

Input `['B', 16, 32]` → output `['B', 8, 32]`.

```text
Network: [B, 16, 32] -> [B, 8, 32]  dtype=float32
name  operation      input shapes                                                   output shapes
n0    linear         x=input:x:[B, 16, 32]                                          out=[B, 16, 1]
n1    sigmoid        x=node:n0/out:[B, 16, 1]                                       out=[B, 16, 1]
n2    boundary_pack  x=input:x:[B, 16, 32], probs=node:n1/out:[B, 16, 1]            packed=[B, 8, 32], packed_probs=[B, 8, 1], seg_ids=[B, 16], valid_mask=[B, 8]
n3    broadcast_mul  a=node:n2/packed:[B, 8, 32], b=node:n2/packed_probs:[B, 8, 1]  out=[B, 8, 32]
```

Parameters: 32

### Example 2

Rank-2 [B, T] boundary probabilities with custom threshold and force_first=False.

```python
probs = sigmoid(mean(x, dim=2))
packed, p_probs, seg_ids, valid = boundary_pack(x, probs, 6, threshold=0.4, force_first=False)
broadcast_mul(packed, p_probs)
```

Input `['B', 12, 16]` → output `['B', 6, 16]`.

```text
Network: [B, 12, 16] -> [B, 6, 16]  dtype=float32
name  operation      input shapes                                                   output shapes
n0    mean           x=input:x:[B, 12, 16]                                          out=[B, 12]
n1    sigmoid        x=node:n0/out:[B, 12]                                          out=[B, 12]
n2    boundary_pack  x=input:x:[B, 12, 16], probs=node:n1/out:[B, 12]               packed=[B, 6, 16], packed_probs=[B, 6, 1], seg_ids=[B, 12], valid_mask=[B, 6]
n3    broadcast_mul  a=node:n2/packed:[B, 6, 16], b=node:n2/packed_probs:[B, 6, 1]  out=[B, 6, 16]
```

Parameters: 0
