# `erf`

Gauss error function, smoothly squashing values into (-1, 1).

**Category:** activation · **Identity:** `erf@1`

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

Elementwise Gauss error function ``out = erf(x)``.

Shape-, rank-, and dtype-preserving with no parameters and identical train
and eval behavior. Supports ranks 2 through 5, forward-mode AD (``fwAD``),
and tokenwise incremental streaming.

## Examples

### Example 1

Smooth elementwise erf activation on a vector.

```python
linear(16)
erf()
linear()
```

Input `['B', 8]` → output `['B', 4]`.

```text
Network: [B, 8] -> [B, 4]  dtype=float32
index  name  operation  input shape  output shape
0      n0    linear     [B, 8]       [B, 16]
1      n1    erf        [B, 16]      [B, 16]
2      n2    linear     [B, 16]      [B, 4]
```

Parameters: 212

### Example 2

Elementwise erf activation on a [B, T, D] sequence.

```python
linear(16)
erf()
```

Input `['B', 4, 8]` → output `['B', 4, 16]`.

```text
Network: [B, 4, 8] -> [B, 4, 16]  dtype=float32
index  name  operation  input shape  output shape
0      n0    linear     [B, 4, 8]    [B, 4, 16]
1      n1    erf        [B, 4, 16]   [B, 4, 16]
```

Parameters: 144
