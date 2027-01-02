# `log`

Elementwise natural logarithm: ln(x) or numerically stable ln(1 + x).

**Category:** arithmetic · **Identity:** `log@1`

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
| `mode` | str | `"log"` | one of `log`, `log1p` | Logarithm variant: 'log' computes ln(x) and 'log1p' computes ln(1 + x). |

## Description

Elementwise natural logarithm ``ln(x)`` (``mode="log"``) or ``ln(1 + x)``
(``mode="log1p"``).

On all normal in-domain values (``x >= finfo(dtype).tiny`` for ``"log"`` and
``x >= -1 + finfo(dtype).eps`` for ``"log1p"``), the output and derivatives
are bit-for-bit identical to ``torch.log(x)`` and ``torch.log1p(x)``. Inputs
below the domain boundary are clamped to the smallest normal representable
floor so out-of-domain elements stay finite with zero gradient.

Shape-, rank-, and dtype-preserving with no parameters and identical train
and eval behavior. Supports ranks 2 through 5, ``fwAD``, and tokenwise
incremental streaming.

## Examples

### Example 1

Natural logarithm of strictly positive features.

```python
softplus()
log()
```

Input `['B', 8]` → output `['B', 8]`.

```text
Network: [B, 8] -> [B, 8]  dtype=float32
index  name  operation  input shape  output shape
0      n0    softplus   [B, 8]       [B, 8]
1      n1    log        [B, 8]       [B, 8]
```

Parameters: 0

### Example 2

Numerically stable log(1 + x) on non-negative sequence features.

```python
softplus()
log(mode="log1p")
```

Input `['B', 4, 8]` → output `['B', 4, 8]`.

```text
Network: [B, 4, 8] -> [B, 4, 8]  dtype=float32
index  name  operation  input shape  output shape
0      n0    softplus   [B, 4, 8]    [B, 4, 8]
1      n1    log        [B, 4, 8]    [B, 4, 8]
```

Parameters: 0
