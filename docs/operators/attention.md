# `attention`

Multi-head self-attention over a [B, T, D] sequence.

**Category:** sequence · **Identity:** `attention@1`

## Shape

```text
x[B, T, D] -> out[B, T, D]
```

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, T, D]` | compute |
| `out` | output | `out[B, T, D]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `heads` (positional) | int | required | >= 1 | Number of attention heads; must divide the model width D. |
| `causal` | bool | `False` | — | Mask out future positions so each token attends only to itself and its past. |
| `dropout` | float | `0.0` | >= 0; < 1 | Dropout probability on the attention weights, applied in training mode only. |
| `bias` | bool | `True` | — | Add a learned bias to each of the four projections. |
| `equalized` | bool | `False` | — | Use runtime fan-in scaling and N(0,1) raw weights for all four linear projections. |
| `qkv_bias` | bool | `True` | — | Narrow bias for the query, key and value projections; they carry a bias only when both bias and qkv_bias are true. |
| `out_bias` | bool | `True` | — | Narrow bias for the output projection; it carries a bias only when both bias and out_bias are true. |
| `rope` | bool | `False` | — | Apply rotary position embeddings to the queries and keys before attending. |
| `relative_position_bias` | bool | `False` | — | Learn a per-head 2D relative-position bias added to the attention logits; requires spatial_shape. |
| `spatial_shape` | pair | `(0, 0)` | >= 0 | Token grid (H, W) behind the sequence, row-major, with H*W == T. Used by relative_position_bias=True, 2D axial rope=True, and window_mode='2d'; an int applies to both axes. |
| `kv_heads` | int | `0` | >= 0 | Number of key/value heads for GQA/MQA; 0 means kv_heads == heads. Must divide heads. |
| `head_dim` | int | `0` | >= 0 | Per-head dimension override; 0 means D // heads. |
| `qk_norm` | str | `"none"` | one of `none`, `rms_norm`, `l2_norm` | Per-head query/key normalization before RoPE. |
| `rope_theta` | float | `10000.0` | > 1.0 | Base frequency for rotary position embeddings. |
| `rope_scaling` | str | `"none"` | one of `none`, `linear`, `ntk`, `yarn`, `llama3` | Frequency scaling algorithm for RoPE context extension. |
| `rope_scale` | float | `1.0` | > 0.0 | Frequency scale factor for context extension. |
| `window_size` | int | `0` | >= 0 | Sliding-window attention window size; 0 means full context. |
| `window_mode` | str | `"1d"` | one of `1d`, `2d` | Sliding-window geometry when window_size > 0: '1d' raster distance abs(i - j) < window_size, or '2d' Chebyshev spatial neighborhood max(abs(dr), abs(dc)) < window_size over spatial_shape=(H, W). |
| `logit_softcap` | float | `0.0` | >= 0.0 | Logit soft-capping value C; 0.0 means disabled. |
| `eps` | float | `1e-06` | > 0 | Epsilon for QK normalization. |
| `output_gate` | str | `"none"` | one of `none`, `head`, `elementwise` | Post-SDPA, pre-o_proj input-dependent sigmoid gate (arXiv:2505.06708 G1): 'none' disables gating, 'head' learns one gate per head, 'elementwise' learns one gate per output channel. |
| `attention_sinks` | bool | `False` | — | Learn a per-head sink logit sinks[heads] concatenated onto the softmax denominator with zero value (OpenAI gpt-oss). |
| `chunk_size` | int | `0` | >= 0 | Non-overlapping local attention chunk length (Llama 4 iRoPE); 0 disables chunking. Cannot combine with window_size. |

## Parameter roles

| Parameter | Role |
| --- | --- |
| `relative_position_bias_table` | `embedding` |
| `sinks` | `operator_state` |

## Description

Multi-head self-attention on a ``[B, T, D]`` sequence: ``B`` examples of
``T`` positions with ``D`` features each. Queries, keys and values all come
from the same tensor.

```text
Q, K, V = x @ Wq.T + bq, x @ Wk.T + bk, x @ Wv.T + bv    # each [B, T, D]
Q, K, V -> [B, heads, T, head_dim]                       # head_dim = D / heads
A       = softmax(Q @ K.T / sqrt(head_dim) + bias + mask) # [B, heads, T, T]
out     = (A @ V) -> [B, T, D] -> out @ Wo.T + bo
```

``heads`` must divide ``D``; the resolver reports ``E_CONSTRAINT`` when it
does not. Submodules are ``q_proj``, ``k_proj``, ``v_proj`` and ``o_proj``,
each an ``nn.Linear(D, D)``, so their parameters are ``q_proj.weight``,
``q_proj.bias`` and so on. The attention itself is computed by
``torch.nn.functional.scaled_dot_product_attention``, which picks a fused
kernel when one is available.

With ``equalized=True`` all four projections initialize raw weights N(0,1)
and any biases at zero, applying ``weight / sqrt(D)`` at every forward.
Gain and learning-rate multiplier are one. Relative-position tables and
the attention-logit head scaling are unchanged. ``init=`` and checkpoints
target raw projection weights, not their runtime-scaled values.

**Biases.** ``bias`` is the one flag for all four projections. ``qkv_bias``
and ``out_bias`` narrow it per projection: ``q_proj``, ``k_proj`` and
``v_proj`` carry a bias when ``bias and qkv_bias``, and ``o_proj`` when
``bias and out_bias``. Both narrow flags default to ``True``, so ``bias=``
on its own behaves exactly as it always has, and
``attention(4, qkv_bias=False, out_bias=True)`` gives the unbiased
projections with a biased output that ViT-style blocks use. A projection
built without a bias has no ``bias`` parameter at all.

**Masking.** With ``causal=True`` position ``t`` attends only to positions
``<= t``: the strictly upper triangle of the score matrix is set to
``-inf`` before the softmax. With ``causal=False`` every position attends
to every other; there is no padding mask, so pad positions are attended to
like any other position.

**Sliding windows.** With ``window_size > 0`` attention is restricted to a
local neighborhood around each query. Under the default ``window_mode="1d"``
each token ``i`` attends to tokens ``j`` with ``|i - j| < window_size`` (or
``0 <= i - j < window_size`` when ``causal=True``). Under
``window_mode="2d"`` (requires ``window_size > 0``, positive
``spatial_shape=(H, W)`` with ``H * W == T``, and ``causal=False``), tokens
are indexed on the row-major ``H x W`` grid at ``(r, c) = (t // W, t % W)``
and each token attends to its symmetric ``(2*w - 1) x (2*w - 1)`` Chebyshev
neighborhood ``max(|r_i - r_j|, |c_i - c_j|) < window_size``, clipped at
grid borders without horizontal scanline wraparound.

**Dropout.** ``dropout`` is applied to the attention weights and only in
training mode (``module.train()``); in eval mode the layer is
deterministic. At ``dropout=0`` the forward pass draws no random numbers in
either mode.

**Relative position bias.** With ``relative_position_bias=True`` the
sequence is read as a row-major ``H x W`` grid given by
``spatial_shape=(H, W)``, so token ``t`` sits at ``row = t // W``,
``col = t % W`` and ``H*W`` must equal ``T`` — the resolver reports
``E_CONSTRAINT`` when it does not, and infers ``T`` from the grid when the
sequence length is still open. Each head then learns one bias per possible
query-minus-key offset:

```text
dy = row(q) - row(k) + (H - 1)            # 0 .. 2H-2
dx = col(q) - col(k) + (W - 1)            # 0 .. 2W-2
row_of_table = dy * (2W - 1) + dx         # 0 .. (2H-1)*(2W-1) - 1
bias[head, q, k] = table[row_of_table, head]
```

``relative_position_bias_table`` is the learned parameter, of shape
``[(2H-1)*(2W-1), heads]``, and ``relative_position_index`` is the
precomputed ``[T, T]`` gather, a non-persistent int64 buffer rebuilt from
``spatial_shape`` on every construction rather than stored in a checkpoint.
The table is constructed at ``0.0``, so the layer starts as ordinary
attention and learns the bias from there; construction overrides target it
by name, as ``attention(4, spatial_shape=(8, 8), relative_position_bias=True,
init={"relative_position_bias_table": 0.02})`` or
``trainable={"relative_position_bias_table": False}``.

The resulting ``[heads, T, T]`` bias is added to the scaled logits before
the softmax, as an additive ``attn_mask`` so the fused kernels still apply.
With ``causal=True`` as well, the causal ``-inf`` mask and the bias are
summed into one additive mask rather than handed to the kernel separately.
The operator carries no windowing or shifting of its own: partition a
feature map into windows with `chunk` and reassemble it with `concat`, and
give this node the ``(H, W)`` of one window.

**Rotary embeddings.** With ``rope=True`` each query and key head is
rotated by its absolute position before the scores are formed, which makes
the scores depend on relative distance. The rotate-half convention over the
full head dimension is used, with base 10000:

```text
theta_i   = 10000 ** (-2i / head_dim)     # i = 0 .. head_dim/2 - 1
angle     = t * theta_i                   # at position t
rotate_half([a, b]) = [-b, a]             # a, b the two halves of the head
q_rotated = q * cos(angle) + rotate_half(q) * sin(angle)
```

The tables are recomputed from ``T`` on every forward pass, so there are no
position buffers and no maximum sequence length. The angles are built in
float32 and cast to the compute dtype, because ``10000 ** (-2i/head_dim)``
underflows in float16. ``rope`` therefore needs an even ``head_dim``. At
``T == 1`` the only angle is zero, so the layer matches ``rope=False``.
``rope`` and ``relative_position_bias`` are independent and compose.

**Output gating.** With ``output_gate="head"`` or ``"elementwise"``
(Qwen Gated Attention, arXiv:2505.06708 G1), a learned linear projection
``gate_proj`` maps the pre-attention input ``x`` through ``sigmoid`` and
gates the SDPA output before ``o_proj``: ``o_proj(sdpa_out * sigmoid(gate_proj(x)))``.
``gate_proj`` has width ``heads`` (broadcast across ``head_dim``) under
``"head"`` and ``heads * head_dim`` under ``"elementwise"``, and follows the
same ``equalized`` and ``bias and qkv_bias`` settings as the Q/K/V
projections.

**Attention sinks & chunked local attention.** Setting
``attention_sinks=True`` (OpenAI ``gpt-oss``, arXiv:2508.10925) adds a
learnable per-head sink logit parameter ``sinks[heads]`` (parameter role
``operator_state``) to the softmax denominator with a zero value term.
Setting ``chunk_size > 0`` (Llama 4 iRoPE, mutually exclusive with
``window_size > 0``) restricts attention to non-overlapping blocks of length
``chunk_size`` (causal within each chunk when ``causal=True``) and uses an
``O(chunk_size)`` chunk-reset ``InferenceCache``.

Everything else stays in the plan compute dtype.

## Examples

### Example 1

Bidirectional self-attention with 4 heads of width 8.

```python
attention(4)
```

Input `['B', 8, 32]` → output `['B', 8, 32]`.

```text
Network: [B, 8, 32] -> [B, 8, 32]  dtype=float32
index  name  operation  input shape  output shape
0      n0    attention  [B, 8, 32]   [B, 8, 32]
```

Parameters: 4,224

### Example 2

Equalized Q/K/V/output projections; softmax and head scaling stay unchanged.

```python
attention(4, equalized=True)
```

Input `['B', 8, 32]` → output `['B', 8, 32]`.

```text
Network: [B, 8, 32] -> [B, 8, 32]  dtype=float32
index  name  operation  input shape  output shape
0      n0    attention  [B, 8, 32]   [B, 8, 32]
```

Parameters: 4,224

### Example 3

Causal masking makes the layer autoregressive.

```python
attention(2, causal=True)
```

Input `['B', 6, 16]` → output `['B', 6, 16]`.

```text
Network: [B, 6, 16] -> [B, 6, 16]  dtype=float32
index  name  operation  input shape  output shape
0      n0    attention  [B, 6, 16]   [B, 6, 16]
```

Parameters: 1,088

### Example 4

Gated Attention (arXiv:2505.06708): per-head sigmoid gate applied before o_proj.

```python
attention(4, causal=True, output_gate="head")
```

Input `['B', 8, 32]` → output `['B', 8, 32]`.

```text
Network: [B, 8, 32] -> [B, 8, 32]  dtype=float32
index  name  operation  input shape  output shape
0      n0    attention  [B, 8, 32]   [B, 8, 32]
```

Parameters: 4,356

### Example 5

OpenAI gpt-oss learnable softmax attention sinks on causal self-attention.

```python
attention(4, causal=True, attention_sinks=True)
```

Input `['B', 8, 32]` → output `['B', 8, 32]`.

```text
Network: [B, 8, 32] -> [B, 8, 32]  dtype=float32
index  name  operation  input shape  output shape
0      n0    attention  [B, 8, 32]   [B, 8, 32]
```

Parameters: 4,228

### Example 6

Llama 4 non-overlapping chunked local causal RoPE attention.

```python
attention(4, causal=True, rope=True, chunk_size=4)
```

Input `['B', 8, 32]` → output `['B', 8, 32]`.

```text
Network: [B, 8, 32] -> [B, 8, 32]  dtype=float32
index  name  operation  input shape  output shape
0      n0    attention  [B, 8, 32]   [B, 8, 32]
```

Parameters: 4,224

### Example 7

The model width 16 is set by the projection; rotary embeddings need an even head dimension.

```python
linear(16)
attention(4, rope=True)
linear()
```

Input `['B', 10, 8]` → output `['B', 10, 8]`.

```text
Network: [B, 10, 8] -> [B, 10, 8]  dtype=float32
index  name  operation  input shape  output shape
0      n0    linear     [B, 10, 8]   [B, 10, 16]
1      n1    attention  [B, 10, 16]  [B, 10, 16]
2      n2    linear     [B, 10, 16]  [B, 10, 8]
```

Parameters: 1,368

### Example 8

The 16 tokens are read as a 4x4 grid and each head learns a bias per (dy, dx) offset.

```python
attention(2, spatial_shape=(4, 4), relative_position_bias=True)
```

Input `['B', 16, 16]` → output `['B', 16, 16]`.

```text
Network: [B, 16, 16] -> [B, 16, 16]  dtype=float32
index  name  operation  input shape  output shape
0      n0    attention  [B, 16, 16]  [B, 16, 16]
```

Parameters: 1,186

### Example 9

TransGAN's generator block: no bias on q/k/v, a bias on the output projection, and a relative-position bias over the 8x8 token grid.

```python
attention(4, spatial_shape=(8, 8), relative_position_bias=True, qkv_bias=False, out_bias=True)
```

Input `['B', 64, 32]` → output `['B', 64, 32]`.

```text
Network: [B, 64, 32] -> [B, 64, 32]  dtype=float32
index  name  operation  input shape  output shape
0      n0    attention  [B, 64, 32]  [B, 64, 32]
```

Parameters: 5,028

### Example 10

2D local spatial attention: each token on the 4x4 grid attends to its 3x3 Chebyshev neighborhood.

```python
attention(4, spatial_shape=(4, 4), window_size=2, window_mode="2d")
```

Input `['B', 16, 16]` → output `['B', 16, 16]`.

```text
Network: [B, 16, 16] -> [B, 16, 16]  dtype=float32
index  name  operation  input shape  output shape
0      n0    attention  [B, 16, 16]  [B, 16, 16]
```

Parameters: 1,088
