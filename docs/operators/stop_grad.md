# `stop_grad`

Pass values through unchanged while stopping gradient flow (explicit detach for truncated BPTT).

**Category:** core · **Identity:** `stop_grad@1`

## Shape

```text
x[B, ...] -> out[B, ...]
```

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, ...]` | compute |
| `out` | output | `out[B, ...]` | compute |

## Arguments

This operator takes no scalar arguments.

## Description

Returns ``x.detach()``: identical values, shape, dtype, and device as
``x``, severed from the autograd graph so no gradient flows backward
through this node.

```text
forward:  out = x
backward: dL/dx = 0
```

Use ``stop_grad`` to express truncated backpropagation through time (BPTT)
across recurrent or looped transformer iterations, target-network stops,
or straight-through estimators. Shape, dtype, and device are preserved for
every supported rank (2, 3, 4, or 5), and shape inference is bidirectional.
The operator holds no parameters and no buffers, and behaves identically in
train and eval mode.

## Examples

### Example 1

Combine a live branch with a detached copy so gradients flow only through the live path.

```python
h = linear(16)
add(h, stop_grad(h))
```

Input `['B', 8]` → output `['B', 16]`.

```text
Network: [B, 8] -> [B, 16]  dtype=float32
name  operation  input shapes                                  output shapes
n0    linear     x=input:x:[B, 8]                              out=[B, 16]
n1    stop_grad  x=node:n0/out:[B, 16]                         out=[B, 16]
n2    add        a=node:n0/out:[B, 16], b=node:n1/out:[B, 16]  out=[B, 16]
```

Parameters: 144

### Example 2

Truncated BPTT boundary on a rank-3 sequence: detach the recurrent state before the next projection.

```python
h = linear(16)
s = stop_grad(h)
add(h, linear(s, 16))
```

Input `['B', 6, 8]` → output `['B', 6, 16]`.

```text
Network: [B, 6, 8] -> [B, 6, 16]  dtype=float32
name  operation  input shapes                                        output shapes
n0    linear     x=input:x:[B, 6, 8]                                 out=[B, 6, 16]
n1    stop_grad  x=node:n0/out:[B, 6, 16]                            out=[B, 6, 16]
n2    linear     x=node:n1/out:[B, 6, 16]                            out=[B, 6, 16]
n3    add        a=node:n0/out:[B, 6, 16], b=node:n2/out:[B, 6, 16]  out=[B, 6, 16]
```

Parameters: 416
