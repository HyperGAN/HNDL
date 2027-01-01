# `sqrt`

Elementwise square root with optional non-negative stability epsilon.

**Category:** arithmetic · **Identity:** `sqrt@1`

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
| `eps` | float | `0.0` | >= 0.0 | Non-negative constant added inside the square root: sqrt(max(x + eps, 0)). |

## Description

Elementwise square root ``out = sqrt(max(x + eps, 0))``.

On non-negative inputs (``x >= 0``), this is exact ``torch.sqrt(x + eps)``
with exact forward and backward derivatives (including finite gradient
``0.5 / sqrt(eps)`` at ``x = 0`` when ``eps > 0``). Clamping ``x + eps`` at
``0.0`` guards against tiny negative cancellation errors in variance or
distance computations while keeping gradients zero outside the domain.

Shape-, rank-, and dtype-preserving with no parameters and identical train
and eval behavior. Supports ranks 2 through 5, ``fwAD``, and tokenwise
incremental streaming.

## Examples

### Example 1

Elementwise square root of strictly positive activations.

```python
softplus()
sqrt()
```

Input `['B', 8]` → output `['B', 8]`.

```text
Network: [B, 8] -> [B, 8]  dtype=float32
index  name  operation  input shape  output shape
0      n0    softplus   [B, 8]       [B, 8]
1      n1    sqrt       [B, 8]       [B, 8]
```

Parameters: 0

### Example 2

Stabilized square root of squared features (e.g. standard deviation from variance).

```python
sq = mul(x, x)
sqrt(sq, eps=1e-6)
```

Input `['B', 4, 8]` → output `['B', 4, 8]`.

```text
Network: [B, 4, 8] -> [B, 4, 8]  dtype=float32
name  operation  input shapes                              output shapes
n0    mul        a=input:x:[B, 4, 8], b=input:x:[B, 4, 8]  out=[B, 4, 8]
n1    sqrt       x=node:n0/out:[B, 4, 8]                   out=[B, 4, 8]
```

Parameters: 0
