# `linear`

Fully connected layer: a learned affine map on the last axis.

**Category:** core · **Identity:** `linear@1`

## Shape

```text
x[B, ..., D_in] -> out[B, ..., D_out]
```

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, ..., D_in]` | compute |
| `out` | output | `out[B, ..., D_out]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `out_features` (positional) | int | inferred | >= 1; <= 2147483647; binds `D_out` | Output width. Omit it to infer the width from what follows. |
| `in_features` | int | inferred | >= 1; <= 2147483647; binds `D_in` | Input width. Normally inferred from the incoming tensor. |
| `bias` | bool | `True` | — | Add a learned bias vector. |
| `spectral_norm` | bool | `False` | — | Divide the weight by its largest singular value, estimated by power iteration. |
| `equalized` | bool | `False` | — | Initialize raw weights N(0,1), zero bias, and scale weights by 1/sqrt(fan_in) at runtime. |
| `weight_norm` | str | `"none"` | one of `none`, `l2_in`, `l2_out` | Forward-time L2 weight normalization: 'none', 'l2_in' (unit rows along input dim=1), or 'l2_out' (unit columns along output dim=0). |
| `weight_quant` | str | `"none"` | one of `none`, `ternary_absmean`, `int8_absmax`, `int4_absmax` | Forward-time Straight-Through Estimator (STE) weight quantization: 'none', 'ternary_absmean' (BitNet b1.58 {-1, 0, +1} scaled by mean(|W|)), 'int8_absmax' (per-channel symmetric INT8), or 'int4_absmax' (per-channel symmetric INT4). |
| `allow_nd` | bool | `False` | — | Allow rank-4 (and rank-5) tensors on the last axis instead of enforcing the NCHW guard. |

## Description

Computes ``out = x @ weight.T + bias`` with ``weight`` of shape
``[out_features, in_features]``, applied to the last axis of ``[B, D]``
or ``[B, T, D]`` inputs (or ranks 2--5 when ``allow_nd=True``). No
activation is applied; add one explicitly. Parameters are ``weight`` and,
when enabled, ``bias``.

## Weight quantization (QAT STE)

``weight_quant`` enables quantization-aware training with Straight-Through
Estimator gradients on the stored full-precision master ``weight``:

- ``"ternary_absmean"`` (**BitNet b1.58 2B4T**, arXiv:2504.12285): scales by
  ``gamma = mean(|W|).clamp(min=1e-5)`` and quantizes to
  ``round(clamp(W / gamma, -1, 1)) * gamma`` in ``{-gamma, 0, +gamma}``.
- ``"int8_absmax"`` / ``"int4_absmax"``: per-output-channel symmetric
  absmax quantization with ``Q_max = 127`` (int8) or ``Q_max = 7`` (int4).

Cannot combine with ``spectral_norm=True``, ``equalized=True``, or
``weight_norm != "none"``. ``prepare_for_export(fold_weights=True)`` folds
the quantized ``effective_weight()`` into a plain ``nn.Linear``.

## Higher-rank inputs

``allow_nd=True`` relaxes the rank guard from ``{2, 3}`` to ranks ``2--5``
``[B, ..., in_features] -> [B, ..., out_features]`` (useful for trailing
projections on 4D/5D tensors such as ``[B, H, W, D]`` or ``[B, T, H, W, D]``).
When ``False`` (default), rank-4 NCHW feature maps are rejected so accidental
missing flattens fail early.

## Equalized learning rate

``equalized=True`` initializes raw weights from N(0,1) and biases at zero.
Every forward uses ``weight / sqrt(in_features)``; bias remains unscaled.
Gain and learning-rate multiplier are both one; activations remain separate.
Parameter names and shapes are unchanged, but checkpoints and ``init=``
contain raw weights. Loading ordinary linear weights directly therefore
changes their effective scale. This option cannot combine with spectral norm
or ``weight_norm``.

## Hyperspherical weight normalization

``weight_norm="l2_in"`` normalizes every row of ``weight[out, in]`` along
``dim=1`` (unit vectors in input space), and ``weight_norm="l2_out"``
normalizes every column along ``dim=0`` (unit vectors in output space), via
``F.normalize(weight, p=2, dim=..., eps=1e-12)`` at forward time (accumulated
in ``float32`` for ``float16``/``bfloat16`` stability). Parameter names and
shapes remain unchanged (``weight`` and optional ``bias``), preserving weight
tying, optimizer independence, ``torch.autograd.forward_ad``, and
``torch.compile(fullgraph=True)``. Cannot combine with ``spectral_norm=True``
or ``equalized=True``.

## Spectral normalization

With ``spectral_norm=True`` the weight is reparametrized as ``weight /
sigma(weight)``, where ``sigma`` is the largest singular value estimated
by one power iteration per forward pass
(``torch.nn.utils.parametrizations.spectral_norm``). Each layer is then
1-Lipschitz, which is the standard constraint for a GAN discriminator.

The parametrization renames the registered state: the learned tensor
becomes ``parametrizations.weight.original`` and ``weight`` turns into a
computed attribute, with persistent buffers
``parametrizations.weight.0._u`` and ``parametrizations.weight.0._v``
holding the power-iteration vectors. ``init`` and ``trainable``
overrides must therefore target ``parametrizations.weight.original``
instead of ``weight``; ``bias`` is unaffected. The power iteration
refreshes the buffers in training mode only, so evaluation is a pure
function of the stored state.

## Examples

### Example 1

The final width is inferred from the output contract.

```python
linear(64)
relu()
linear()
```

Input `['B', 128]` → output `['B', 10]`.

```text
Network: [B, 128] -> [B, 10]  dtype=float32
index  name  operation  input shape  output shape
0      n0    linear     [B, 128]     [B, 64]
1      n1    relu       [B, 64]      [B, 64]
2      n2    linear     [B, 64]      [B, 10]
```

Parameters: 8,906

### Example 2

```python
linear(32, bias=False)
```

Input `['B', 16]` → output `['B', 32]`.

```text
Network: [B, 16] -> [B, 32]  dtype=float32
index  name  operation  input shape  output shape
0      n0    linear     [B, 16]      [B, 32]
```

Parameters: 512

### Example 3

Equalized learning rate with unit gain and unchanged parameter shapes.

```python
linear(32, equalized=True)
```

Input `['B', 16]` → output `['B', 32]`.

```text
Network: [B, 16] -> [B, 32]  dtype=float32
index  name  operation  input shape  output shape
0      n0    linear     [B, 16]      [B, 32]
```

Parameters: 544

### Example 4

Hyperspherical unit-norm projections (nGPT / cosine classifiers) with unit rows or columns.

```python
linear(32, bias=False, weight_norm='l2_in')
linear(16, bias=False, weight_norm='l2_out')
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
index  name  operation  input shape  output shape
0      n0    linear     [B, 8, 16]   [B, 8, 32]
1      n1    linear     [B, 8, 32]   [B, 8, 16]
```

Parameters: 1,024

### Example 5

BitNet b1.58 BitLinear: per-token INT8 activation STE followed by absmean ternary weight STE.

```python
quantize("absmax", bits=8)
linear(32, bias=False, weight_quant="ternary_absmean")
```

Input `['B', 8, 16]` → output `['B', 8, 32]`.

```text
Network: [B, 8, 16] -> [B, 8, 32]  dtype=float32
name  operation  input shapes              output shapes
n0    quantize   x=input:x:[B, 8, 16]      out=[B, 8, 16]
n1    linear     x=node:n0/out:[B, 8, 16]  out=[B, 8, 32]
```

Parameters: 512

### Example 6

Trailing-axis projection over a rank-4 pairwise or spatial grid with allow_nd=True.

```python
linear(32, allow_nd=True)
```

Input `['B', 4, 4, 16]` → output `['B', 4, 4, 32]`.

```text
Network: [B, 4, 4, 16] -> [B, 4, 4, 32]  dtype=float32
index  name  operation  input shape    output shape
0      n0    linear     [B, 4, 4, 16]  [B, 4, 4, 32]
```

Parameters: 544

### Example 7

On a [B, T, D] sequence the map applies to every position.

```python
linear(64)
relu()
linear()
```

Input `['B', 16, 32]` → output `['B', 16, 8]`.

```text
Network: [B, 16, 32] -> [B, 16, 8]  dtype=float32
index  name  operation  input shape  output shape
0      n0    linear     [B, 16, 32]  [B, 16, 64]
1      n1    relu       [B, 16, 64]  [B, 16, 64]
2      n2    linear     [B, 16, 64]  [B, 16, 8]
```

Parameters: 2,632

### Example 8

A spectrally normalized GAN critic head: every layer is 1-Lipschitz by construction.

```python
linear(128, spectral_norm=True)
leaky_relu(0.2)
linear(spectral_norm=True)
```

Input `['B', 256]` → output `['B', 1]`.

```text
Network: [B, 256] -> [B, 1]  dtype=float32
index  name  operation   input shape  output shape
0      n0    linear      [B, 256]     [B, 128]
1      n1    leaky_relu  [B, 128]     [B, 128]
2      n2    linear      [B, 128]     [B, 1]
```

Parameters: 33,025
