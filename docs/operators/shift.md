# `shift`

Causal right-shift (lag) along a non-batch axis by steps positions, zero-padding the leading entries.

**Category:** sequence · **Identity:** `shift@1`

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
| `steps` (positional) | int | `1` | >= 1 | Positive number of positions to shift right along dim, zero-padding leading entries. |
| `dim` | int | `1` | >= -4; <= 4 | Non-batch axis along which to lag; defaults to 1 (sequence axis) and supports negative indexing. |

## Description

Causal right-shift (lag) along a non-batch axis ``dim`` by ``steps``
positions, zero-padding the first ``steps`` positions and dropping the last
``steps`` positions so the tensor shape is preserved:

```text
out[..., t, ...] = 0                 for t < steps
out[..., t, ...] = x[..., t - steps, ...]   for t >= steps
```

Supports ranks 2 through 5 with zero learned parameters. When
``steps >= x.shape[dim]``, returns zeros of the same shape and dtype while
preserving autograd connectivity (zero input gradients).

**Incremental streaming.** On rank-3 ``[B, T, D]`` sequences with resolved
``dim == 1`` (sequence axis), ``Shift`` supports ``InferenceCache`` by
maintaining a ``steps``-token history buffer ``[B, steps, D]`` so arbitrary
chunked prefill and token-by-token decoding match full-sequence ``shift``
identically. When operating on the feature axis (resolved ``dim == 2``),
``Shift`` is stateless and tokenwise.

## Examples

### Example 1

1-step causal token shift along axis 1 (RWKV-7 token shift / temporal difference).

```python
shift()
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
index  name  operation  input shape  output shape
0      n0    shift      [B, 8, 16]   [B, 8, 16]
```

Parameters: 0

### Example 2

3-step causal lag zero-padding positions 0..2 and shifting positions 0..4 to 3..7.

```python
shift(3)
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
index  name  operation  input shape  output shape
0      n0    shift      [B, 8, 16]   [B, 8, 16]
```

Parameters: 0

### Example 3

Right-shift along the last axis of a rank-4 tensor.

```python
shift(2, dim=-1)
```

Input `['B', 4, 8, 6]` → output `['B', 4, 8, 6]`.

```text
Network: [B, 4, 8, 6] -> [B, 4, 8, 6]  dtype=float32
index  name  operation  input shape   output shape
0      n0    shift      [B, 4, 8, 6]  [B, 4, 8, 6]
```

Parameters: 0
