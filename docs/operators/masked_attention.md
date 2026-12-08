# `masked_attention`

Multi-head self-attention with an explicit per-example [B, T] or pairwise [B, T, T] boolean mask.

**Category:** sequence · **Identity:** `masked_attention@1`

## Shape

```text
x[B, T, D], mask:bool -> out[B, T, D]
```

Relation: `x[B, T, D], mask[B, T]:bool or mask[B, T, T]:bool -> out[B, T, D]`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, T, D]` | compute |
| `mask` | input | `mask` | bool |
| `out` | output | `out[B, T, D]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `heads` (positional) | int | required | >= 1 | Number of query attention heads; must divide D when head_dim=0. |
| `kv_heads` | int | `0` | >= 0 | Number of key/value heads for GQA/MQA; 0 means kv_heads == heads. Must divide heads. |
| `head_dim` | int | `0` | >= 0 | Per-head dimension override; 0 means D // heads. |
| `causal` | bool | `False` | — | Combine the boolean mask with a lower-triangular causal mask via logical AND. |
| `dropout` | float | `0.0` | >= 0.0; < 1.0 | Dropout probability on the attention weights, applied in training mode only. |
| `bias` | bool | `True` | — | Add a learned bias to each of the four projections. |
| `qk_norm` | str | `"none"` | one of `none`, `layer_norm`, `rms_norm` | Per-head query/key normalization: "none", "layer_norm", or "rms_norm". |
| `eps` | float | `1e-06` | > 0.0 | Epsilon for QK normalization. |

## Description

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

## Examples

### Example 1

Per-example [B, T] boolean key mask with 4 attention heads.

```python
s = mean(x, 2)
m = cast(s, "bool")
masked_attention(x, m, 4)
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
name  operation         input shapes                                   output shapes
n0    mean              x=input:x:[B, 8, 16]                           out=[B, 8]
n1    cast              x=node:n0/out:[B, 8]                           out=[B, 8]
n2    masked_attention  x=input:x:[B, 8, 16], mask=node:n1/out:[B, 8]  out=[B, 8, 16]
```

Parameters: 1,088

### Example 2

Pairwise [B, T, T] boolean attention mask combined with causal masking.

```python
k = transpose(x, 1, 2)
pairs = matmul(x, k)
m = cast(pairs, "bool")
masked_attention(x, m, 2, causal=True)
```

Input `['B', 6, 16]` → output `['B', 6, 16]`.

```text
Network: [B, 6, 16] -> [B, 6, 16]  dtype=float32
name  operation         input shapes                                      output shapes
n0    transpose         x=input:x:[B, 6, 16]                              out=[B, 16, 6]
n1    matmul            a=input:x:[B, 6, 16], b=node:n0/out:[B, 16, 6]    out=[B, 6, 6]
n2    cast              x=node:n1/out:[B, 6, 6]                           out=[B, 6, 6]
n3    masked_attention  x=input:x:[B, 6, 16], mask=node:n2/out:[B, 6, 6]  out=[B, 6, 16]
```

Parameters: 1,088
