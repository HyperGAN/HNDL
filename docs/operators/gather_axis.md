# `gather_axis`

Gather slices or elements from x along a non-batch axis using int64 indices.

**Category:** shape · **Identity:** `gather_axis@1`

## Shape

```text
x, indices:int64 -> out
```

Relation: `out has the rank and non-dim extents of x, with out[dim] == indices[1] for rank-2 indices [B, L], or out.shape == indices.shape for full-rank indices matching x on non-dim axes`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x` | compute |
| `indices` | input | `indices` | int64 |
| `out` | output | `out` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `dim` | int | `1` | >= -4; <= 4 | Non-batch axis along which to gather; supports negative indexing (default: 1). |

## Description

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

## Examples

### Example 1

H-Net causal dechunking: map packed chunks [B, 8, 32] back to token positions [B, 16, 32] via seg_ids.

```python
probs = sigmoid(linear(x, 1, bias=False))
packed, p_probs, seg_ids, valid = boundary_pack(x, probs, 8)
gather_axis(packed, seg_ids, dim=1)
```

Input `['B', 16, 32]` → output `['B', 16, 32]`.

```text
Network: [B, 16, 32] -> [B, 16, 32]  dtype=float32
name  operation      input shapes                                                  output shapes
n0    linear         x=input:x:[B, 16, 32]                                         out=[B, 16, 1]
n1    sigmoid        x=node:n0/out:[B, 16, 1]                                      out=[B, 16, 1]
n2    boundary_pack  x=input:x:[B, 16, 32], probs=node:n1/out:[B, 16, 1]           packed=[B, 8, 32], packed_probs=[B, 8, 1], seg_ids=[B, 16], valid_mask=[B, 8]
n3    gather_axis    x=node:n2/packed:[B, 8, 32], indices=node:n2/seg_ids:[B, 16]  out=[B, 16, 32]
```

Parameters: 32

### Example 2

Gather slices along axis 1 of a [B, 10, 12] sequence using [B, 10] int64 indices.

```python
h = embedding(x, 16, 12)
gather_axis(h, x, dim=1)
```

Input `['B', 10]` (`input_dtype="int64"`) → output `['B', 10, 12]`.

```text
Network: [B, 10] -> [B, 10, 12]  dtype=float32  input_dtype=int64
name  operation    input shapes                                        output shapes
n0    embedding    ids=input:x:[B, 10]                                 out=[B, 10, 12]
n1    gather_axis  x=node:n0/out:[B, 10, 12], indices=input:x:[B, 10]  out=[B, 10, 12]
```

Parameters: 192

### Example 3

Gather along the feature axis (dim=-1) using negative axis indexing.

```python
h = embedding(x, 16, 12)
gather_axis(h, x, dim=-1)
```

Input `['B', 10]` (`input_dtype="int64"`) → output `['B', 10, 10]`.

```text
Network: [B, 10] -> [B, 10, 10]  dtype=float32  input_dtype=int64
name  operation    input shapes                                        output shapes
n0    embedding    ids=input:x:[B, 10]                                 out=[B, 10, 12]
n1    gather_axis  x=node:n0/out:[B, 10, 12], indices=input:x:[B, 10]  out=[B, 10, 10]
```

Parameters: 192
