# `irfft`

Inverse real-valued N-D Fast Fourier Transform from split (real, imag) tensors with automatic low-mode zero-padding.

**Category:** spatial · **Identity:** `irfft@1`

## Shape

```text
real, imag -> out
```

Relation: `real, imag, and out share rank (2..5) and untransformed axes; along dims=(d_0, ..., d_{K-1}), out[d_j] == sizes[j], and real/imag extents must satisfy <= sizes[j] (j < K-1) and <= sizes[K-1]//2+1 (j == K-1)`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `real` | input | `real` | compute |
| `imag` | input | `imag` | compute |
| `out` | output | `out` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `sizes` (positional) | ints | required | >= 1; <= 2147483647 | Target output spatial extents along dims; must have the same length as dims. |
| `dims` (positional) | ints | `(-1,)` | >= -4; <= 4 | Non-batch axes to invert (supports negative indexing, no duplicates, none resolving to axis 0). Matches the dims convention of rfft. |
| `norm` | str | `"ortho"` | one of `ortho`, `forward`, `backward` | FFT normalization mode: 'ortho' (default, unitary), 'forward', or 'backward'. |

## Description

Inverse real-valued N-dimensional Fast Fourier Transform (`torch.fft.irfftn`)
operating on split real-valued ``(real, imag)`` tensors, exact spectral
inverse/adjoint of ``rfft``.

Supports ranks 2 through 5 and arbitrary non-batch axes ``dims``. Before
invoking ``torch.fft.irfftn(torch.complex(real, imag), s=sizes, dim=dims, norm=norm)``,
any axis whose input extent ``m`` is smaller than the full ``rfftn``
spectrum size (``sizes[j]`` for ``j < K - 1`` or ``sizes[-1] // 2 + 1`` for
``j == K - 1``) is zero-padded cleanly back to the full spectrum using the
exact inverse of ``rfft``'s truncation layout:

- Final axis ``dims[-1]``: appends ``(sizes[-1] // 2 + 1) - m`` zeros on the
  right.
- Preceding axes ``dims[j]`` (``j < K - 1``): splits ``m`` into
  ``pos = (m + 1) // 2`` positive modes ``[:pos]`` and ``neg = m // 2``
  negative modes ``[pos:]``, inserting ``sizes[j] - m`` zeros in between so
  negative frequencies land at ``[-neg:]``.

When paired with untruncated ``rfft(..., dims=dims, norm=norm)`` and
matching ``sizes``, ``irfft(rfft(x)) == x`` to floating-point precision.
Reduced-precision inputs (``float16`` / ``bfloat16``) are promoted internally
to ``float32`` before ``torch.fft.irfftn`` and cast back to ``real.dtype``.
Zero parameters, stateless, and compatible with reverse-mode autograd,
forward-mode AD (``fwAD``), ``torch.compile``, ``prepare_for_export``, and
standalone PyTorch export.

## Examples

### Example 1

Exact 1D untruncated round-trip with rfft along the trailing axis.

```python
re, im = rfft(x)
irfft(re, im, sizes=(16,))
```

Input `['B', 4, 16]` → output `['B', 4, 16]`.

```text
Network: [B, 4, 16] -> [B, 4, 16]  dtype=float32
name  operation  input shapes                                              output shapes
n0    rfft       x=input:x:[B, 4, 16]                                      real=[B, 4, 9], imag=[B, 4, 9]
n1    irfft      real=node:n0/real:[B, 4, 9], imag=node:n0/imag:[B, 4, 9]  out=[B, 4, 16]
```

Parameters: 0

### Example 2

2D FNO low-frequency round-trip: irfft zero-pads the 8x4 truncated modes back to 16x9 before irfftn.

```python
re, im = rfft(x, dims=(-2, -1), modes=(8, 4))
irfft(re, im, sizes=(16, 16), dims=(-2, -1))
```

Input `['B', 4, 16, 16]` → output `['B', 4, 16, 16]`.

```text
Network: [B, 4, 16, 16] -> [B, 4, 16, 16]  dtype=float32
name  operation  input shapes                                                    output shapes
n0    rfft       x=input:x:[B, 4, 16, 16]                                        real=[B, 4, 8, 4], imag=[B, 4, 8, 4]
n1    irfft      real=node:n0/real:[B, 4, 8, 4], imag=node:n0/imag:[B, 4, 8, 4]  out=[B, 4, 16, 16]
```

Parameters: 0

### Example 3

Fourier zero-padded upsampling from an 8x8 spatial field to a 16x16 grid.

```python
re, im = rfft(x, dims=(-2, -1))
irfft(re, im, sizes=(16, 16), dims=(-2, -1))
```

Input `['B', 4, 8, 8]` → output `['B', 4, 16, 16]`.

```text
Network: [B, 4, 8, 8] -> [B, 4, 16, 16]  dtype=float32
name  operation  input shapes                                                    output shapes
n0    rfft       x=input:x:[B, 4, 8, 8]                                          real=[B, 4, 8, 5], imag=[B, 4, 8, 5]
n1    irfft      real=node:n0/real:[B, 4, 8, 5], imag=node:n0/imag:[B, 4, 8, 5]  out=[B, 4, 16, 16]
```

Parameters: 0

### Example 4

3D volumetric spectral transform and zero-padded inverse on a rank-5 [B, C, D, H, W] tensor.

```python
re, im = rfft(x, dims=(-3, -2, -1), modes=(4, 4, 3))
irfft(re, im, sizes=(6, 8, 8), dims=(-3, -2, -1))
```

Input `['B', 2, 6, 8, 8]` → output `['B', 2, 6, 8, 8]`.

```text
Network: [B, 2, 6, 8, 8] -> [B, 2, 6, 8, 8]  dtype=float32
name  operation  input shapes                                                          output shapes
n0    rfft       x=input:x:[B, 2, 6, 8, 8]                                             real=[B, 2, 4, 4, 3], imag=[B, 2, 4, 4, 3]
n1    irfft      real=node:n0/real:[B, 2, 4, 4, 3], imag=node:n0/imag:[B, 2, 4, 4, 3]  out=[B, 2, 6, 8, 8]
```

Parameters: 0
