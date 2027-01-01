# `hadamard`

Fast normalized orthogonal Walsh-Hadamard transform (H @ x / sqrt(D)) over the last axis.

**Category:** arithmetic · **Identity:** `hadamard@1`

## Shape

```text
x[B, ..., D] -> out[B, ..., D]
```

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, ..., D]` | compute |
| `out` | output | `out[B, ..., D]` | compute |

## Arguments

This operator takes no scalar arguments.

## Description

Normalized orthogonal Walsh-Hadamard transform ``(H_D / sqrt(D)) @ x``
applied along the last axis ``D`` of rank 2--5 tensors ``x[B, ..., D]``.

``D`` must be a positive power of two (``1, 2, 4, 8, ...``). Computed via
the ``O(D log D)`` Sylvester butterfly recurrence with zero parameters and
zero persistent buffers:

```text
H_1  = [1]
H_2m = [[H_m,  H_m],
        [H_m, -H_m]]
out  = (H_D @ x) / sqrt(D)
```

The transform is symmetric, orthogonal (``||hadamard(x)||_2 == ||x||_2``),
and involutory (``hadamard(hadamard(x)) == x``). Reduced-precision inputs
(``float16`` / ``bfloat16``) accumulate the butterfly stages in ``float32``
before casting back to the input dtype. Strictly tokenwise along every
non-feature axis and safe for ``InferenceCache`` streaming,
``torch.autograd.forward_ad``, ``torch.compile(fullgraph=True)``, and
standalone code generation.

## Examples

### Example 1

Normalized 16-point Walsh-Hadamard mixing over a rank-2 feature batch.

```python
hadamard()
```

Input `['B', 16]` → output `['B', 16]`.

```text
Network: [B, 16] -> [B, 16]  dtype=float32
index  name  operation  input shape  output shape
0      n0    hadamard   [B, 16]      [B, 16]
```

Parameters: 0

### Example 2

Exact involutory property: applying hadamard twice recovers the input.

```python
hadamard()
hadamard()
```

Input `['B', 8, 32]` → output `['B', 8, 32]`.

```text
Network: [B, 8, 32] -> [B, 8, 32]  dtype=float32
index  name  operation  input shape  output shape
0      n0    hadamard   [B, 8, 32]   [B, 8, 32]
1      n1    hadamard   [B, 8, 32]   [B, 8, 32]
```

Parameters: 0

### Example 3

Head-wise Walsh-Hadamard rotation on [B, H, T, D] tensors (DeepSeek-V3.2 DSA / QuaRot).

```python
hadamard()
```

Input `['B', 4, 8, 16]` → output `['B', 4, 8, 16]`.

```text
Network: [B, 4, 8, 16] -> [B, 4, 8, 16]  dtype=float32
index  name  operation  input shape    output shape
0      n0    hadamard   [B, 4, 8, 16]  [B, 4, 8, 16]
```

Parameters: 0
