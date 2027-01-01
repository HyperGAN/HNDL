# `floor`

Elementwise largest integer less than or equal to each element.

**Category:** arithmetic · **Identity:** `floor@1`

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

Elementwise ``out = floor(x)``, computed via ``torch.floor(x)``.

Shape-, rank-, and dtype-preserving with no parameters and identical train
and eval behavior. The piecewise-constant floor function has zero gradient
almost everywhere, matching ``torch.floor``. Supports ranks 2 through 5,
``fwAD``, and tokenwise incremental streaming.

## Examples

### Example 1

Rounds every element down toward negative infinity.

```python
floor()
```

Input `['B', 8]` → output `['B', 8]`.

```text
Network: [B, 8] -> [B, 8]  dtype=float32
index  name  operation  input shape  output shape
0      n0    floor      [B, 8]       [B, 8]
```

Parameters: 0

### Example 2

Quantized bucket index computation on a [B, T, D] sequence.

```python
scale(0.25)
floor()
scale(1.0, bias=1.0)
```

Input `['B', 4, 8]` → output `['B', 4, 8]`.

```text
Network: [B, 4, 8] -> [B, 4, 8]  dtype=float32
index  name  operation  input shape  output shape
0      n0    scale      [B, 4, 8]    [B, 4, 8]
1      n1    floor      [B, 4, 8]    [B, 4, 8]
2      n2    scale      [B, 4, 8]    [B, 4, 8]
```

Parameters: 0
