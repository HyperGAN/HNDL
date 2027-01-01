# `einsum`

Static two-input Einstein summation contraction across ranks 2--5.

**Category:** arithmetic · **Identity:** `einsum@1`

## Shape

```text
a, b -> out
```

Relation: `ranks and non-batch axes match the subscript symbols of equation; batch axis 0 is shared across a, b, and out`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `a` | input | `a` | compute |
| `b` | input | `b` | compute |
| `out` | output | `out` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `equation` (positional) | str | required | — | Explicit two-operand Einstein summation string with lowercase ASCII letters and shared leading batch symbol (e.g. 'bikc,bjkc->bijc'). |

## Description

Computes ``torch.einsum(equation, a, b)`` for a static, explicit
two-operand Einstein summation across HNDL ranks 2 through 5.

``equation`` must have the form ``"<a_sub>,<b_sub>-><out_sub>"`` where each
subscript uses lowercase ASCII letters (``a-z``), has length in ``2..5``,
shares the same leading batch symbol on axis 0 of ``a``, ``b``, and ``out``
(never reused on any non-batch axis), has no duplicate output symbols, and
only references input symbols in ``out_sub``.

Every subscript letter acts as a bidirectional dimension symbol during plan
resolution: a known extent on any operand or on the output propagates to
every other axis bearing the same letter, and disagreements fail at
resolution time with ``E_CONSTRAINT``.

Unifies pairwise and relational contractions such as AlphaFold 3 / Boltz-2
Triangle Multiplicative Updates (``"bikc,bjkc->bijc"``,
``"bkic,bkjc->bijc"``), Outer Product Mean (``"bsic,bsjd->bijcd"``), and
Transolver physics slice aggregation/deslicing (``"bhnm,bhnd->bhmd"``,
``"bhnm,bhmd->bhnd"``). Stateless with zero parameters; analytical FLOPs are
``2 * prod(unique_dims)``. Supports ``fwAD``, ``torch.compile(fullgraph=True)``,
and standalone PyTorch export.

## Examples

### Example 1

AlphaFold 3 / Boltz-2 Triangle Multiplicative Update (Outgoing): contracts shared edge k.

```python
einsum(x, x, "bikc,bjkc->bijc")
```

Input `['B', 4, 4, 8]` → output `['B', 4, 4, 8]`.

```text
Network: [B, 4, 4, 8] -> [B, 4, 4, 8]  dtype=float32
name  operation  input shapes                                    output shapes
n0    einsum     a=input:x:[B, 4, 4, 8], b=input:x:[B, 4, 4, 8]  out=[B, 4, 4, 8]
```

Parameters: 0

### Example 2

Triangle Multiplicative Update (Incoming): contracts incoming edge k.

```python
einsum(x, x, "bkic,bkjc->bijc")
```

Input `['B', 4, 4, 8]` → output `['B', 4, 4, 8]`.

```text
Network: [B, 4, 4, 8] -> [B, 4, 4, 8]  dtype=float32
name  operation  input shapes                                    output shapes
n0    einsum     a=input:x:[B, 4, 4, 8], b=input:x:[B, 4, 4, 8]  out=[B, 4, 4, 8]
```

Parameters: 0

### Example 3

Outer Product Mean contraction producing a rank-5 [B, N, N, C, D] pairwise tensor.

```python
op = einsum(x, x, "bsic,bsjd->bijcd")
reshape(op, 4, 4, 16)
```

Input `['B', 3, 4, 4]` → output `['B', 4, 4, 16]`.

```text
Network: [B, 3, 4, 4] -> [B, 4, 4, 16]  dtype=float32
name  operation  input shapes                                    output shapes
n0    einsum     a=input:x:[B, 3, 4, 4], b=input:x:[B, 3, 4, 4]  out=[B, 4, 4, 4, 4]
n1    reshape    x=node:n0/out:[B, 4, 4, 4, 4]                   out=[B, 4, 4, 16]
```

Parameters: 0

### Example 4

Bidirectional symbol solving infers the linear width k=6 from operand b.

```python
a = linear(x)
einsum(a, x, "bik,bjk->bij")
```

Input `['B', 4, 6]` → output `['B', 4, 4]`.

```text
Network: [B, 4, 6] -> [B, 4, 4]  dtype=float32
name  operation  input shapes                                  output shapes
n0    linear     x=input:x:[B, 4, 6]                           out=[B, 4, 6]
n1    einsum     a=node:n0/out:[B, 4, 6], b=input:x:[B, 4, 6]  out=[B, 4, 4]
```

Parameters: 42
