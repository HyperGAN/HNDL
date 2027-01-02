# `dy_tanh`

Dynamic Tanh / Dynamic Erf (Derf) pointwise normalization with learned alpha, optional shift, and affine scaling.

**Category:** activation · **Identity:** `dynamic_tanh@1`

## Shape

```text
x[B, ..., D] -> out[B, ..., D]
```

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, ..., D]` | compute |
| `out` | output | `out[B, ..., D]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `dim` (positional) | int | inferred | >= 1; binds `D` | Feature dimension D. |
| `init_alpha` | float | `1.0` | — | Initial value for learned scalar alpha. |
| `affine` | bool | `True` | — | Learn affine per-channel gamma and beta. |
| `fn` | str | `"tanh"` | one of `tanh`, `erf` | Pointwise squashing function: 'tanh' (DyT) or 'erf' (Derf, arXiv:2512.10938). |
| `learn_shift` | bool | `False` | — | Learn scalar shift s in fn(alpha * x + s) (Derf). |

## Parameter roles

| Parameter | Role |
| --- | --- |
| `alpha` | `norm_scale` |
| `shift` | `norm_bias` |
| `gamma` | `norm_scale` |
| `beta` | `norm_bias` |

## Description

Dynamic Tanh / Dynamic Erf (Derf) activation layer:
``y = gamma * fn(alpha * x + s) + beta`` where ``fn`` is ``tanh`` (DyT) or
``erf`` (Derf, arXiv:2512.10938) and optional learned scalar shift ``s`` is
enabled via ``learn_shift=True``.

## Examples

### Example 1

Dynamic Tanh normalization with learned alpha and affine gamma/beta.

```python
dy_tanh(dim=32)
```

Input `['B', 8, 32]` → output `['B', 8, 32]`.

```text
Network: [B, 8, 32] -> [B, 8, 32]  dtype=float32
index  name  operation  input shape  output shape
0      n0    dy_tanh    [B, 8, 32]   [B, 8, 32]
```

Parameters: 65

### Example 2

Dynamic Erf (Derf) normalization: gamma * erf(alpha * x + s) + beta.

```python
dy_tanh(dim=32, init_alpha=0.5, fn="erf", learn_shift=True)
```

Input `['B', 8, 32]` → output `['B', 8, 32]`.

```text
Network: [B, 8, 32] -> [B, 8, 32]  dtype=float32
index  name  operation  input shape  output shape
0      n0    dy_tanh    [B, 8, 32]   [B, 8, 32]
```

Parameters: 66
