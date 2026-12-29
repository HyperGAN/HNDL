# `unfold_batch`

Unfold a static factor out of the batch axis (axis 0) into a new non-batch axis.

**Category:** shape · **Identity:** `unfold_batch@1`

## Shape

```text
x -> out
```

Relation: `x[0] == size*out[0] (symbolic multiple); out inserts an axis of length size at axis (rank <= 5)`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x` | compute |
| `out` | output | `out` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `size` (positional) | int | required | >= 1; <= 2147483647 | Positive factor to split out of axis 0 into the newly inserted output axis. |
| `axis` (positional) | int | `1` | >= -4; <= 4 | Target non-batch axis in the output for the unfolded dimension; defaults to 1 and supports negative indexing. |

## Description

Exact inverse of ``fold_batch``: splits a static factor ``size`` out of
symbolic axis 0 (``(size*m)*B -> m*B`` or ``size*B -> B``) into a new
non-batch axis at ``axis``.

Implemented as ``x.reshape(x.shape[0] // size, size, *x.shape[1:])``
followed by ``movedim(1, axis)`` when ``axis != 1``. Shape inference is
fully bidirectional: a known output shape ``[B, S, M, D]`` propagates
``[S*B, M, D]`` backward to upstream layers.

## Examples

### Example 1

Runs 1D attention independently over each of 3 frames and restores [B, 3, 6, 8].

```python
fold_batch(1)
attention(2)
unfold_batch(3, 1)
```

Input `['B', 3, 6, 8]` → output `['B', 3, 6, 8]`.

```text
Network: [B, 3, 6, 8] -> [B, 3, 6, 8]  dtype=float32
index  name  operation     input shape   output shape
0      n0    fold_batch    [B, 3, 6, 8]  [3*B, 6, 8]
1      n1    attention     [3*B, 6, 8]   [3*B, 6, 8]
2      n2    unfold_batch  [3*B, 6, 8]   [B, 3, 6, 8]
```

Parameters: 288

### Example 2

Restores the folded axis at position 2 while propagating width 12 backward.

```python
fold_batch(2)
linear()
unfold_batch(4, 2)
```

Input `['B', 2, 4, 6]` → output `['B', 2, 4, 12]`.

```text
Network: [B, 2, 4, 6] -> [B, 2, 4, 12]  dtype=float32
index  name  operation     input shape   output shape
0      n0    fold_batch    [B, 2, 4, 6]  [4*B, 2, 6]
1      n1    linear        [4*B, 2, 6]   [4*B, 2, 12]
2      n2    unfold_batch  [4*B, 2, 12]  [B, 2, 4, 12]
```

Parameters: 84

### Example 3

Negative axis indexing unfolds the factor back to the last axis.

```python
fold_batch(-1)
linear(5)
unfold_batch(2, -1)
```

Input `['B', 3, 4, 2]` → output `['B', 3, 5, 2]`.

```text
Network: [B, 3, 4, 2] -> [B, 3, 5, 2]  dtype=float32
index  name  operation     input shape   output shape
0      n0    fold_batch    [B, 3, 4, 2]  [2*B, 3, 4]
1      n1    linear        [2*B, 3, 4]   [2*B, 3, 5]
2      n2    unfold_batch  [2*B, 3, 5]   [B, 3, 5, 2]
```

Parameters: 25
