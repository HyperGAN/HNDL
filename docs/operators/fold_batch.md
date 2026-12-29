# `fold_batch`

Fold one static non-batch axis into the batch axis (axis 0).

**Category:** shape · **Identity:** `fold_batch@1`

## Shape

```text
x -> out
```

Relation: `out[0] == x[axis]*x[0] (symbolic multiple k*B), dropping axis while preserving all other axes`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x` | compute |
| `out` | output | `out` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `axis` (positional) | int | `1` | >= -4; <= 4 | Non-batch axis to fold into axis 0; defaults to 1 and supports negative indexing. |

## Description

Folds a static non-batch axis ``axis`` of extent ``k`` into axis 0,
multiplying the symbolic batch dimension (e.g. ``[B, S, M, D]`` with
``axis=1`` becomes ``[S*B, M, D]``).

Moves ``axis`` adjacent to axis 0 via ``movedim(axis, 1)`` before merging
axes 0 and 1, so ``unfold_batch(k, axis)`` is its exact lossless inverse
while preserving the relative order of all remaining axes. Supports stacking
already-multiplied batches (``[m*B, S, ...] -> [(m*S)*B, ...]``) up to
HNDL's batch multiple limit and trivially squeezes unit axes (``S == 1``).

Pairing ``fold_batch`` with ``unfold_batch`` lets any existing 1D HNDL
sequence operator (``attention``, ``transformer_block``, ``mamba2``,
``gated_delta_attention``, ``sdpa``, ``linear_attention``) execute over any
axis of rank-4 or rank-5 multi-view, video, audio-codebook, or
time-frequency tensors.

## Examples

### Example 1

Folds axis 1 (size 4) into batch [4*B, 8, 12] for a shared sequence op, then unfolds back.

```python
fold_batch(1)
linear(16)
unfold_batch(4, 1)
```

Input `['B', 4, 8, 12]` → output `['B', 4, 8, 16]`.

```text
Network: [B, 4, 8, 12] -> [B, 4, 8, 16]  dtype=float32
index  name  operation     input shape    output shape
0      n0    fold_batch    [B, 4, 8, 12]  [4*B, 8, 12]
1      n1    linear        [4*B, 8, 12]   [4*B, 8, 16]
2      n2    unfold_batch  [4*B, 8, 16]   [B, 4, 8, 16]
```

Parameters: 208

### Example 2

Folds axis 2 into batch and infers projection width 10 backward through unfold_batch.

```python
fold_batch(2)
linear()
unfold_batch(3, 2)
```

Input `['B', 5, 3, 8]` → output `['B', 5, 3, 10]`.

```text
Network: [B, 5, 3, 8] -> [B, 5, 3, 10]  dtype=float32
index  name  operation     input shape   output shape
0      n0    fold_batch    [B, 5, 3, 8]  [3*B, 5, 8]
1      n1    linear        [3*B, 5, 8]   [3*B, 5, 10]
2      n2    unfold_batch  [3*B, 5, 10]  [B, 5, 3, 10]
```

Parameters: 90

### Example 3

Negative axis indexing folds the second-to-last axis into batch.

```python
fold_batch(-2)
linear(6)
unfold_batch(3, -2)
```

Input `['B', 2, 3, 4]` → output `['B', 2, 3, 6]`.

```text
Network: [B, 2, 3, 4] -> [B, 2, 3, 6]  dtype=float32
index  name  operation     input shape   output shape
0      n0    fold_batch    [B, 2, 3, 4]  [3*B, 2, 4]
1      n1    linear        [3*B, 2, 4]   [3*B, 2, 6]
2      n2    unfold_batch  [3*B, 2, 6]   [B, 2, 3, 6]
```

Parameters: 30
