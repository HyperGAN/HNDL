# `broadcast_div`

Elementwise quotient of two tensors of equal rank, broadcasting size-1 axes.

**Category:** arithmetic · **Identity:** `broadcast_div@1`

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

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `eps` | float | `0.0` | >= 0.0 | Non-negative constant added to the denominator before division to avoid division by zero. |

## Description

``out = a / (b + eps)`` (or ``a / b`` when ``eps == 0.0``) with
numpy-style broadcasting restricted to operands of **equal rank**.

Designed for normalized soft pooling (e.g. Transolver physics slices or Slot
Attention), adaptive temperature scaling (``logits / tau``), and per-channel
rescaling where one operand holds size-1 broadcast axes. Both operands must
share equal rank and batch extent; incompatible axes fail with
``E_CONSTRAINT``.

Shape inference is bidirectional wherever the result is uniquely determined:
known inputs always fix the output, and a known output paired with one
known operand fixes the other operand on any axis where the output is 1 or
the known operand is 1.

The operator has no parameters or buffers, behaves identically in train and
eval mode, and executes in the plan's compute dtype. Setting a small
positive ``eps`` (such as ``1e-5``) guards against zero denominators while
remaining smooth for both reverse-mode and forward-mode differentiation.

## Examples

### Example 1

Normalizes every sequence token by a positive per-sample [B, 1, D] denominator.

```python
h = linear(8)
scale_d = softplus(mean(h, 1, keepdim=True))
broadcast_div(h, scale_d, eps=1e-5)
```

Input `['B', 6, 4]` → output `['B', 6, 8]`.

```text
Network: [B, 6, 4] -> [B, 6, 8]  dtype=float32
name  operation      input shapes                                      output shapes
n0    linear         x=input:x:[B, 6, 4]                               out=[B, 6, 8]
n1    mean           x=node:n0/out:[B, 6, 8]                           out=[B, 1, 8]
n2    softplus       x=node:n1/out:[B, 1, 8]                           out=[B, 1, 8]
n3    broadcast_div  a=node:n0/out:[B, 6, 8], b=node:n2/out:[B, 1, 8]  out=[B, 6, 8]
```

Parameters: 40

### Example 2

Soft slice normalization: divides aggregated slice sums [B, M, D] by slice masses [B, M, 1].

```python
w = softmax(linear(x, 4), dim=-1)
num = einsum(w, x, "bnm,bnd->bmd")
den = transpose(sum(w, 1, keepdim=True), 1, 2)
broadcast_div(num, den, eps=1e-5)
```

Input `['B', 8, 6]` → output `['B', 4, 6]`.

```text
Network: [B, 8, 6] -> [B, 4, 6]  dtype=float32
name  operation      input shapes                                      output shapes
n0    linear         x=input:x:[B, 8, 6]                               out=[B, 8, 4]
n1    softmax        x=node:n0/out:[B, 8, 4]                           out=[B, 8, 4]
n2    einsum         a=node:n1/out:[B, 8, 4], b=input:x:[B, 8, 6]      out=[B, 4, 6]
n3    sum            x=node:n1/out:[B, 8, 4]                           out=[B, 1, 4]
n4    transpose      x=node:n3/out:[B, 1, 4]                           out=[B, 4, 1]
n5    broadcast_div  a=node:n2/out:[B, 4, 6], b=node:n4/out:[B, 4, 1]  out=[B, 4, 6]
```

Parameters: 28
