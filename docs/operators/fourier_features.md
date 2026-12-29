# `fourier_features`

Encode coordinates with random Fourier features or separable N-D DCT cosine harmonics.

**Category:** sequence · **Identity:** `fourier_features@1`

## Shape

```text
x[B, ..., D] -> out[B, ..., O]
```

Relation: `O == 2 * num_frequencies when basis='fourier', or num_frequencies ** D when basis='dct'`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, ..., D]` | compute |
| `out` | output | `out[B, ..., O]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `num_frequencies` (positional) | int | required | >= 1; <= 1073741823 | Number of frequencies; output width is 2*num_frequencies for basis='fourier' or num_frequencies**D for basis='dct'. |
| `scale` | float | `8.0` | > 0 | Standard deviation of the fixed normal frequency table (used when basis='fourier'). |
| `basis` | str | `"fourier"` | one of `fourier`, `dct` | Coordinate encoding basis: "fourier" (random Gaussian sin/cos) or "dct" (separable N-D tensor-product DCT-Basis cosines cos(k*pi*x) for k=1..num_frequencies). |

## Description

Encode coordinates with either random Fourier features (``basis="fourier"``)
or separable N-D DCT-Basis cosine harmonics (``basis="dct"``).

With ``basis="fourier"`` (default): fixed ``frequencies ~ Normal(0, scale)`` of
shape ``[F, D]`` compute ``p = x @ frequencies.T`` and ``concat(sin(p), cos(p), dim=-1)``
with width ``2 * F`` (no extra ``2*pi`` factor).

With ``basis="dct"`` (PixNerd DCT-Basis PE): deterministic harmonics
``k * pi`` for ``k = 1..F`` compute separable N-D tensor-product cosines
``prod_{d=0}^{D-1} cos(k_d * pi * x_d)`` in lexicographic order with width
``F ** D`` (1D: ``F``, 2D: ``F^2``, N-D: ``F^D``).

Frequencies are a persistent buffer, not trainable parameters. Forward draws
no randomness and gradients flow smoothly to the coordinates.

## Examples

### Example 1

Encode 2D coordinates with eight sine and eight cosine random Fourier features.

```python
fourier_features(8, scale=8.0)
```

Input `['B', 16, 2]` → output `['B', 16, 16]`.

```text
Network: [B, 16, 2] -> [B, 16, 16]  dtype=float32
index  name  operation         input shape  output shape
0      n0    fourier_features  [B, 16, 2]   [B, 16, 16]
```

Parameters: 0

### Example 2

Encode 2D coordinates with separable 4x4 = 16 DCT-Basis cosine harmonics (PixNerd).

```python
fourier_features(4, basis="dct")
```

Input `['B', 16, 2]` → output `['B', 16, 16]`.

```text
Network: [B, 16, 2] -> [B, 16, 16]  dtype=float32
index  name  operation         input shape  output shape
0      n0    fourier_features  [B, 16, 2]   [B, 16, 16]
```

Parameters: 0
