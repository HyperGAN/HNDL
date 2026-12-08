# `zeros_like`

Emit a tensor of the same shape as the input filled with zeros (or a constant value).

**Category:** arithmetic · **Identity:** `zeros_like@1`

## Shape

```text
x[B, ...]:any -> out[B, ...]
```

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, ...]:any` | any |
| `out` | output | `out[B, ...]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `value` | float | `0.0` | — | Scalar fill value (defaults to 0.0). |

## Description

``out = full_like(x, value, dtype=compute_dtype)``: emit a constant tensor
matching the runtime shape and device of ``x``, with no parameters and no
buffers.

```text
out.shape == x.shape
out[...]  =  value
```

``value`` defaults to ``0.0``, making ``zeros_like(x)`` a zero-initialized
recurrent state or scratchpad that adapts to any rank (2, 3, 4, or 5) and
any dynamic sequence length ``T`` at runtime.

The input port accepts any dtype, including integer token ids or boolean
masks, while the output always carries the plan's compute dtype
(``float32``, ``float16``, or ``bfloat16``). The emitted tensor is created
fresh on every call and detached from the autograd graph: it requires no
gradient and passes no gradient back to ``x``. Behavior is deterministic
and identical in train and eval mode.

Because the shape relation preserves all axes identically, shapes propagate
bidirectionally through ``zeros_like`` during resolution.

## Examples

### Example 1

Emit a zero-filled tensor matching the rank-2 input shape.

```python
z = zeros_like(x)
add(x, z)
```

Input `['B', 8]` → output `['B', 8]`.

```text
Network: [B, 8] -> [B, 8]  dtype=float32
name  operation   input shapes                            output shapes
n0    zeros_like  x=input:x:[B, 8]                        out=[B, 8]
n1    add         a=input:x:[B, 8], b=node:n0/out:[B, 8]  out=[B, 8]
```

Parameters: 0

### Example 2

Emit a constant tensor filled with 1.0 matching a rank-3 sequence shape.

```python
h = linear(16)
z = zeros_like(h, value=1.0)
add(h, z)
```

Input `['B', 6, 8]` → output `['B', 6, 16]`.

```text
Network: [B, 6, 8] -> [B, 6, 16]  dtype=float32
name  operation   input shapes                                        output shapes
n0    linear      x=input:x:[B, 6, 8]                                 out=[B, 6, 16]
n1    zeros_like  x=node:n0/out:[B, 6, 16]                            out=[B, 6, 16]
n2    add         a=node:n0/out:[B, 6, 16], b=node:n1/out:[B, 6, 16]  out=[B, 6, 16]
```

Parameters: 144
