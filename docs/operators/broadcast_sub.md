# `broadcast_sub`

Elementwise difference of two tensors of equal rank, broadcasting size-1 axes.

**Category:** arithmetic · **Identity:** `broadcast_sub@1`

## Shape

```text
a, b -> out
```

Relation: `equal rank and batch; per non-batch axis the extents are equal or one of them is 1; out takes the larger extent`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `a` | input | `a` | compute |
| `b` | input | `b` | compute |
| `out` | output | `out` | compute |

## Arguments

This operator takes no scalar arguments.

## Description

``out = a - b`` with numpy-style broadcasting restricted to operands of
**equal rank**. Use this for pairwise differences (such as ``[B, N, 1, 3] -
[B, 1, N, 3] -> [B, N, N, 3]`` in geometric networks) or per-sample mean
centering (``[B, T, D] - [B, 1, D]``); use `sub` when shapes must match
without broadcasting.

For every non-batch axis, the two extents must either match or one of them
must be 1, and the output takes the larger extent. The batch axis is never
broadcast and rank is never padded: operands of differing rank fail with
``E_CONSTRAINT``.

Shape inference is bidirectional wherever the answer is unique. A known pair
of inputs fixes the output; going backward, a known output plus one known
operand fixes the other operand on any axis where the output is 1 or where
the known operand is 1.

The operator is stateless with no parameters or buffers, behaves identically
in train and eval mode, and computes in the plan's compute dtype. Backward
gradients reduce over broadcast axes deterministically via ``sum_to_size``.

## Examples

### Example 1

Centers every sequence position by subtracting its per-sample [B, 1, D] mean.

```python
h = linear(8)
center = mean(h, 1, keepdim=True)
broadcast_sub(h, center)
```

Input `['B', 6, 4]` → output `['B', 6, 8]`.

```text
Network: [B, 6, 4] -> [B, 6, 8]  dtype=float32
name  operation      input shapes                                      output shapes
n0    linear         x=input:x:[B, 6, 4]                               out=[B, 6, 8]
n1    mean           x=node:n0/out:[B, 6, 8]                           out=[B, 1, 8]
n2    broadcast_sub  a=node:n0/out:[B, 6, 8], b=node:n1/out:[B, 1, 8]  out=[B, 6, 8]
```

Parameters: 40

### Example 2

Computes all pairwise coordinate differences dx[b, i, j] = x[b, i] - x[b, j].

```python
x_i = reshape(x, 6, 1, 3)
x_j = reshape(x, 1, 6, 3)
broadcast_sub(x_i, x_j)
```

Input `['B', 6, 3]` → output `['B', 6, 6, 3]`.

```text
Network: [B, 6, 3] -> [B, 6, 6, 3]  dtype=float32
name  operation      input shapes                                            output shapes
n0    reshape        x=input:x:[B, 6, 3]                                     out=[B, 6, 1, 3]
n1    reshape        x=input:x:[B, 6, 3]                                     out=[B, 1, 6, 3]
n2    broadcast_sub  a=node:n0/out:[B, 6, 1, 3], b=node:n1/out:[B, 1, 6, 3]  out=[B, 6, 6, 3]
```

Parameters: 0

### Example 3

Subtracts a [B, C, 1, 1] spatial bias from every position of a [B, C, H, W] map.

```python
mean_map = adaptive_avg_pool(1)
h = conv(x, 8, kernel_size=3, padding=1)
m = conv(mean_map, 8, kernel_size=1)
broadcast_sub(h, m)
```

Input `['B', 3, 8, 8]` → output `['B', 8, 8, 8]`.

```text
Network: [B, 3, 8, 8] -> [B, 8, 8, 8]  dtype=float32
name  operation          input shapes                                            output shapes
n0    adaptive_avg_pool  x=input:x:[B, 3, 8, 8]                                  out=[B, 3, 1, 1]
n1    conv               x=input:x:[B, 3, 8, 8]                                  out=[B, 8, 8, 8]
n2    conv               x=node:n0/out:[B, 3, 1, 1]                              out=[B, 8, 1, 1]
n3    broadcast_sub      a=node:n1/out:[B, 8, 8, 8], b=node:n2/out:[B, 8, 1, 1]  out=[B, 8, 8, 8]
```

Parameters: 256
