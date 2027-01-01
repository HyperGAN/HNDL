# `slice`

Slice a contiguous or strided range along one non-batch axis.

**Category:** shape · **Identity:** `slice@1`

## Shape

```text
x -> out
```

Relation: `out[dim] == ceil((end - start) / step) with end=0 meaning axis end; other axes equal`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x` | compute |
| `out` | output | `out` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `dim` (positional) | int | required | >= -4; <= 4 | Non-batch axis to slice; supports negative indexing and forbids batch axis 0. |
| `start` (positional) | int | `0` | — | Inclusive start index along dim (supports negative indices). |
| `end` (positional) | int | `0` | — | Exclusive end index along dim (0 means end of axis; supports negative indices). |
| `step` (positional) | int | `1` | >= 1 | Positive stride between selected elements along dim. |

## Description

Slices a non-batch axis ``dim`` over ``[start:end:step]`` with ``end=0``
denoting the end of the axis (equivalent to Python's ``None`` stop).

```text
out = x[..., start : (extent if end == 0 else end) : step, ...]
```

Supports ranks 2 through 5 and negative indexing for ``dim``, ``start``, and
``end``, while rejecting the batch axis (``dim=0`` or a negative ``dim``
resolving to axis 0). Stateless with zero parameters and zero FLOPs; returns
a view sharing autograd with the input and preserves compute/index dtypes.

Shape inference propagates bidirectionally on all non-sliced axes and along
``dim`` whenever the input extent is uniquely determined (e.g. ``start >= 0``
with ``end <= 0`` and ``step == 1``). Tokenwise streaming-safe whenever
``dim`` does not select the sequence axis 1.

## Examples

### Example 1

Drop 5 prefix tokens ([CLS] + 4 registers) to keep the 16 patch tokens.

```python
slice(1, 5, 0)
```

Input `['B', 21, 16]` → output `['B', 16, 16]`.

```text
Network: [B, 21, 16] -> [B, 16, 16]  dtype=float32
index  name  operation  input shape  output shape
0      n0    slice      [B, 21, 16]  [B, 16, 16]
```

Parameters: 0

### Example 2

Take every second feature from the first 8 channels along the last axis.

```python
slice(-1, 0, 8, 2)
```

Input `['B', 4, 16]` → output `['B', 4, 4]`.

```text
Network: [B, 4, 16] -> [B, 4, 4]  dtype=float32
index  name  operation  input shape  output shape
0      n0    slice      [B, 4, 16]   [B, 4, 4]
```

Parameters: 0

### Example 3

Backward inference solves the linear output width 16 = 4 + 12.

```python
linear()
slice(2, 4, 0)
```

Input `['B', 6, 8]` → output `['B', 6, 12]`.

```text
Network: [B, 6, 8] -> [B, 6, 12]  dtype=float32
index  name  operation  input shape  output shape
0      n0    linear     [B, 6, 8]    [B, 6, 16]
1      n1    slice      [B, 6, 16]   [B, 6, 12]
```

Parameters: 144
