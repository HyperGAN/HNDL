# `flip`

Reverse the order of elements along one non-batch axis.

**Category:** shape · **Identity:** `flip@1`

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
| `dim` (positional) | int | `1` | >= -4; <= 4 | Non-batch axis to reverse; defaults to 1 and supports negative indexing. |

## Description

``torch.flip(x, dims=(dim,))`` along one non-batch axis ``dim``.

Supports ranks 2 through 5 and negative axis indexing, while rejecting the
batch axis (``dim=0`` or a negative index resolving to 0). Stateless with
zero parameters and zero FLOPs; exact self-inverse (``flip(flip(x, d), d) == x``).

Composes with ``permute``, ``reshape``, ``concat(axis=0)``, ``mamba2``, and
``chunk(dim=0)`` to express multi-directional 2D cross-scans (VMamba,
Vision-LSTM) and alternating scan reversals (TarFlow / STARFlow) without
monolithic scan operators.

## Examples

### Example 1

Reverses token order along axis 1 of a sequence.

```python
flip(1)
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
index  name  operation  input shape  output shape
0      n0    flip       [B, 8, 16]   [B, 8, 16]
```

Parameters: 0

### Example 2

Negative indexing reverses the last axis of a rank-4 tensor.

```python
flip(-1)
```

Input `['B', 4, 6, 8]` → output `['B', 4, 6, 8]`.

```text
Network: [B, 4, 6, 8] -> [B, 4, 6, 8]  dtype=float32
index  name  operation  input shape   output shape
0      n0    flip       [B, 4, 6, 8]  [B, 4, 6, 8]
```

Parameters: 0

### Example 3

Bidirectional inference propagates width 12 backward through flip.

```python
linear()
flip(1)
```

Input `['B', 6, 8]` → output `['B', 6, 12]`.

```text
Network: [B, 6, 8] -> [B, 6, 12]  dtype=float32
index  name  operation  input shape  output shape
0      n0    linear     [B, 6, 8]    [B, 6, 12]
1      n1    flip       [B, 6, 12]   [B, 6, 12]
```

Parameters: 108
