# `rfft`

Real-valued N-D Fast Fourier Transform returning split (real, imag) tensors with optional low-frequency mode truncation.

**Category:** spatial · **Identity:** `rfft@1`

## Shape

```text
x -> real, imag
```

Relation: `real and imag share x's rank (2..5) and untransformed axes; along dims=(d_0, ..., d_{K-1}), extent is modes[j] when modes is set, else x[d_j]//2+1 for j==K-1 and x[d_j] for j<K-1`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x` | compute |
| `real` | output | `real` | compute |
| `imag` | output | `imag` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `dims` (positional) | ints | `(-1,)` | >= -4; <= 4 | Non-batch axes to transform (supports negative indexing, no duplicates, none resolving to axis 0). The last axis in dims uses the half-spectrum real FFT layout. |
| `modes` | ints | `()` | >= 1; <= 2147483647 | Optional per-axis low-frequency mode counts matching len(dims). Empty keeps the full rfftn spectrum. |
| `norm` | str | `"ortho"` | one of `ortho`, `forward`, `backward` | FFT normalization mode: 'ortho' (default, unitary), 'forward', or 'backward'. |

## Description

Real-valued N-dimensional Fast Fourier Transform (`torch.fft.rfftn`) returning
a pair of real tensors ``(real, imag)`` so HNDL graphs never introduce complex
IR dtypes.

Supports ranks 2 through 5 and arbitrary non-batch subsets ``dims`` (1D, 2D,
3D, or 4D transforms). Along ``dims = (d_0, ..., d_{K-1})``:

- **Untruncated (``modes=()``)**: keeps the full ``rfftn`` spectrum with
  extent ``x.shape[d_j]`` on preceding axes ``j < K - 1`` and
  ``x.shape[d_{K-1}] // 2 + 1`` on the final real-FFT axis ``d_{K-1}``.
- **Truncated (``modes=(m_0, ..., m_{K-1})``)**: keeps the lowest ``m_j``
  frequency modes on each axis using the exact FNO two-sided convention:
  - Final axis ``d_{K-1}`` (non-negative half-spectrum): keeps ``[:m]``
    (frequencies ``0, +1, ..., m - 1``), requiring ``1 <= m <= N // 2 + 1``.
  - Preceding full-FFT axes ``d_j`` (``j < K - 1``): keeps
    ``pos = (m + 1) // 2`` non-negative modes ``[:pos]`` concatenated with
    ``neg = m // 2`` negative modes ``[-neg:]`` (frequencies
    ``0..+(pos-1)`` followed by ``-neg..-1``), requiring ``1 <= m <= N``.
    When ``m == N`` this is the exact identity; when ``m == 2 * modes1`` in
    2D FNO, ``[:modes1]`` and ``[-modes1:]`` are packed contiguously into
    one axis of length ``2 * modes1``.

``irfft`` inverts this layout exactly by zero-padding between ``[:pos]`` and
``[pos:]`` on preceding axes and on the right of the final axis.

Reduced-precision inputs (``float16`` / ``bfloat16``) are promoted internally
to ``float32`` before ``torch.fft.rfftn`` and cast back to ``x.dtype`` on
exit, avoiding CUDA cuFFT's power-of-2 half-precision restriction while
preserving exact dtype contracts. Stateless, zero parameters, compatible with
reverse-mode autograd, forward-mode AD (``fwAD``), ``torch.compile``,
``prepare_for_export``, and standalone PyTorch export.

## Examples

### Example 1

1D real FFT along the trailing length axis producing half-spectrum real and imaginary parts.

```python
re, im = rfft(x)
add(re, im)
```

Input `['B', 4, 16]` → output `['B', 4, 9]`.

```text
Network: [B, 4, 16] -> [B, 4, 9]  dtype=float32
name  operation  input shapes                                        output shapes
n0    rfft       x=input:x:[B, 4, 16]                                real=[B, 4, 9], imag=[B, 4, 9]
n1    add        a=node:n0/real:[B, 4, 9], b=node:n0/imag:[B, 4, 9]  out=[B, 4, 9]
```

Parameters: 0

### Example 2

Exact 2D untruncated round-trip with irfft on a [B, C, H, W] spatial field.

```python
re, im = rfft(x, dims=(-2, -1))
irfft(re, im, sizes=(8, 8), dims=(-2, -1))
```

Input `['B', 4, 8, 8]` → output `['B', 4, 8, 8]`.

```text
Network: [B, 4, 8, 8] -> [B, 4, 8, 8]  dtype=float32
name  operation  input shapes                                                    output shapes
n0    rfft       x=input:x:[B, 4, 8, 8]                                          real=[B, 4, 8, 5], imag=[B, 4, 8, 5]
n1    irfft      real=node:n0/real:[B, 4, 8, 5], imag=node:n0/imag:[B, 4, 8, 5]  out=[B, 4, 8, 8]
```

Parameters: 0

### Example 3

2D FNO low-frequency truncation keeping 4 positive + 4 negative vertical modes and 4 horizontal modes.

```python
re, im = rfft(x, dims=(-2, -1), modes=(8, 4))
add(re, im)
```

Input `['B', 4, 16, 16]` → output `['B', 4, 8, 4]`.

```text
Network: [B, 4, 16, 16] -> [B, 4, 8, 4]  dtype=float32
name  operation  input shapes                                              output shapes
n0    rfft       x=input:x:[B, 4, 16, 16]                                  real=[B, 4, 8, 4], imag=[B, 4, 8, 4]
n1    add        a=node:n0/real:[B, 4, 8, 4], b=node:n0/imag:[B, 4, 8, 4]  out=[B, 4, 8, 4]
```

Parameters: 0

### Example 4

Bidirectional shape inference propagates channel count 8 backward through rfft into conv.

```python
conv(kernel_size=1)
re, im = rfft(dims=(-2, -1))
add(re, im)
```

Input `['B', 3, 8, 8]` → output `['B', 8, 8, 5]`.

```text
Network: [B, 3, 8, 8] -> [B, 8, 8, 5]  dtype=float32
name  operation  input shapes                                              output shapes
n0    conv       x=input:x:[B, 3, 8, 8]                                    out=[B, 8, 8, 8]
n1    rfft       x=node:n0/out:[B, 8, 8, 8]                                real=[B, 8, 8, 5], imag=[B, 8, 8, 5]
n2    add        a=node:n1/real:[B, 8, 8, 5], b=node:n1/imag:[B, 8, 8, 5]  out=[B, 8, 8, 5]
```

Parameters: 32
