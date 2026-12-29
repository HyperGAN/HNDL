# `int_remap`

Remap integer token IDs through a deterministic non-trainable lookup table.

**Category:** core · **Identity:** `int_remap@1`

## Shape

```text
ids[B, ...]:int64 -> out[B, ...]:int64
```

Relation: `out has the same shape and int64 dtype as ids (ranks 2-4); maps [0, vocab_size) -> [0, target_size)`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `ids` | input | `ids[B, ...]:int64` | int64 |
| `out` | output | `out[B, ...]:int64` | int64 |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `vocab_size` (positional) | int | required | >= 1; <= 2147483647 | Input vocabulary size; input IDs must lie in [0, vocab_size). |
| `target_size` (positional) | int | required | >= 1; <= 2147483647 | Canonical output vocabulary size; remapped IDs lie in [0, target_size). |

## Description

Deterministic integer vocabulary remapping / canonicalization lookup
``out = table[ids]`` (for example tokenizer compression ``P: V -> V'`` in
DeepSeek Engram, arXiv:2601.07372).

Accepts ``int64`` tensors of rank 2, 3, or 4 with entries in
``[0, vocab_size)`` and returns an ``int64`` tensor of identical shape with
entries in ``[0, target_size)``.

The mapping is stored in a persistent, non-trainable ``int64`` buffer
``table`` of shape ``[vocab_size]``, deterministically initialized to
``arange(vocab_size) % target_size``. Callers can install any custom
tokenizer canonicalization table via ``module.set_table(mapping)`` or
standard ``load_state_dict()``. The operator has zero trainable
parameters, behaves identically in train and eval mode, and is tokenwise
streaming-safe under ``InferenceCache``.

## Examples

### Example 1

Compresses a 64-token vocabulary into 32 canonical IDs before embedding lookup.

```python
int_remap(64, 32)
embedding(32, 8)
```

Input `['B', 6]` (`input_dtype="int64"`) → output `['B', 6, 8]`.

```text
Network: [B, 6] -> [B, 6, 8]  dtype=float32  input_dtype=int64
index  name  operation  input shape  output shape
0      n0    int_remap  [B, 6]       [B, 6]
1      n1    embedding  [B, 6]       [B, 6, 8]
```

Parameters: 256

### Example 2

Preserves rank-3 integer grids while remapping every entry through the table.

```python
int_remap(32, 16)
```

Input `['B', 4, 3]` (`input_dtype="int64"`) → output `['B', 4, 3]`.

```text
Network: [B, 4, 3] -> [B, 4, 3]  dtype=float32  input_dtype=int64
index  name  operation  input shape  output shape
0      n0    int_remap  [B, 4, 3]    [B, 4, 3]
```

Parameters: 0
