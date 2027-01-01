# `scale`

Multiply a tensor by a fixed scalar with an optional fixed scalar bias.

**Category:** arithmetic · **Identity:** `scale@1`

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
| `factor` (positional) | float | required | — | Constant every element is multiplied by; it is not learned. |
| `bias` | float | `0.0` | — | Constant scalar added after multiplication: out = factor * x + bias. |

## Description

``out = factor * x + bias``: a shape-, rank-, and dtype-preserving
constant affine scalar transform with no parameters and no buffers. Both
``factor`` and ``bias`` are plan constants, not learned values, so the
gradient is ``factor * grad_out`` and behavior is identical in train and
eval mode. With the default ``bias=0.0``, this reduces to ``factor * x``;
with ``factor=1.0, bias=c`` it implements ``add_scalar``; and
``scale(relu(scale(x, -1.0, bias=c)), -1.0, bias=c)`` gives exact
one-sided upper clipping ``min(x, c)``.

## Examples

### Example 1

A residual whose branch is damped by 0.5 before the sum.

```python
saved = x
linear(8, name="branch")
relu()
h = linear(4)
s = scale(h, 0.5)
add(s, saved)
```

Input `['B', 4]` → output `['B', 4]`.

```text
Network: [B, 4] -> [B, 4]  dtype=float32
name    operation  input shapes                            output shapes
branch  linear     x=input:x:[B, 4]                        out=[B, 8]
n1      relu       x=node:branch/out:[B, 8]                out=[B, 8]
n2      linear     x=node:n1/out:[B, 8]                    out=[B, 4]
n3      scale      x=node:n2/out:[B, 4]                    out=[B, 4]
n4      add        a=node:n3/out:[B, 4], b=input:x:[B, 4]  out=[B, 4]
```

Parameters: 76

### Example 2

Sequences: the factor applies to every position and feature.

```python
linear(8)
scale(2.0)
tanh()
```

Input `['B', 5, 4]` → output `['B', 5, 8]`.

```text
Network: [B, 5, 4] -> [B, 5, 8]  dtype=float32
index  name  operation  input shape  output shape
0      n0    linear     [B, 5, 4]    [B, 5, 8]
1      n1    scale      [B, 5, 8]    [B, 5, 8]
2      n2    tanh       [B, 5, 8]    [B, 5, 8]
```

Parameters: 40

### Example 3

Images: a constant gain on the convolution output.

```python
conv(4, kernel_size=3, padding=1)
scale(0.1)
relu()
```

Input `['B', 3, 8, 8]` → output `['B', 4, 8, 8]`.

```text
Network: [B, 3, 8, 8] -> [B, 4, 8, 8]  dtype=float32
index  name  operation  input shape   output shape
0      n0    conv       [B, 3, 8, 8]  [B, 4, 8, 8]
1      n1    scale      [B, 4, 8, 8]  [B, 4, 8, 8]
2      n2    relu       [B, 4, 8, 8]  [B, 4, 8, 8]
```

Parameters: 112

### Example 4

Add a fixed scalar offset of +1.0 (e.g. modulation scale 1 + gamma or AltUp correction + 1).

```python
scale(1.0, bias=1.0)
```

Input `['B', 4, 8]` → output `['B', 4, 8]`.

```text
Network: [B, 4, 8] -> [B, 4, 8]  dtype=float32
index  name  operation  input shape  output shape
0      n0    scale      [B, 4, 8]    [B, 4, 8]
```

Parameters: 0
