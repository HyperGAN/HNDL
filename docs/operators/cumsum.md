# `cumsum`

Cumulative sum along one non-batch axis, with streaming accumulator support along axis 1.

**Category:** arithmetic · **Identity:** `cumsum@1`

## Shape

```text
x[B, ...] -> out[B, ...]
```

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, ...]` | compute |
| `out` | output | `out[B, ...]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `dim` (positional) | int | `1` | >= -4; <= 4 | Non-batch axis along which to accumulate; supports negative indexing (default: 1). |

## Description

Cumulative sum ``torch.cumsum(x, dim=dim)`` over a non-batch axis for
tensors of rank 2 through 5.

```text
out[..., i, ...] = sum_{k <= i} x[..., k, ...]
```

Positive and negative axis indices are accepted as long as the resolved axis
is not the batch axis ``0`` (rejected with ``E_ARGUMENT``). Shape, rank,
and dtype are preserved with zero learned parameters.

**Incremental streaming.** On rank-3 ``[B, T, D]`` sequences with resolved
``dim == 1`` (sequence axis), ``Cumsum`` supports ``InferenceCache`` by
retaining a running accumulator ``[B, 1, D]`` across chunks so prefill and
token-by-token decoding match full-sequence ``cumsum`` identically. When
operating on the feature axis (resolved ``dim == 2``), ``Cumsum`` is
stateless and tokenwise.

## Examples

### Example 1

Prefix sum along the sequence axis (dim=1) of a [B, T, D] sequence.

```python
cumsum()
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
index  name  operation  input shape  output shape
0      n0    cumsum     [B, 8, 16]   [B, 8, 16]
```

Parameters: 0

### Example 2

Cumulative sum across the trailing feature axis using negative indexing.

```python
cumsum(dim=-1)
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
index  name  operation  input shape  output shape
0      n0    cumsum     [B, 8, 16]   [B, 8, 16]
```

Parameters: 0

### Example 3

Cumulative sum along the height axis of a rank-4 tensor.

```python
cumsum(dim=2)
```

Input `['B', 4, 6, 8]` → output `['B', 4, 6, 8]`.

```text
Network: [B, 4, 6, 8] -> [B, 4, 6, 8]  dtype=float32
index  name  operation  input shape   output shape
0      n0    cumsum     [B, 4, 6, 8]  [B, 4, 6, 8]
```

Parameters: 0
