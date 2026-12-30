# `mamba3`

Mamba-3 SSM with exponential-trapezoidal discretization, 2x2 rotational state, and rank-R MIMO updates.

**Category:** sequence · **Identity:** `mamba3@1`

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
| `d_model` (positional) | int | inferred | >= 1; binds `D` | Model feature dimension D. |
| `d_state` | int | `16` | >= 1 | State space dimension N per head (must be even when rotary_state=True). |
| `expand` | int | `2` | >= 1 | Inner dimension expansion factor when head_dim=0. |
| `heads` | int | `4` | >= 1 | Number of SSM heads H. |
| `head_dim` | int | `0` | >= 0 | Head dimension P; 0 defaults to (expand * d_model) // heads. |
| `mimo_rank` | int | `1` | >= 1 | Rank-R MIMO expansion factor (R=1 is SISO; R>1 updates the same P x N state with rank-R products). |
| `rotary_state` | bool | `True` | — | Use block-diagonal 2x2 rotational (complex) state transitions via absorbed cumulative phase. |
| `chunk_size` | int | `64` | >= 1 | Chunk size for parallel semi-separable evaluation. |
| `bias` | bool | `False` | — | Whether linear projections have bias. |
| `eps` | float | `1e-05` | > 0 | Epsilon for output RMSNorm. |

## Parameter roles

| Parameter | Role |
| --- | --- |
| `A_log` | `operator_state` |
| `dt_bias` | `operator_state` |
| `lambda_bias` | `operator_state` |
| `theta_bias` | `operator_state` |
| `D` | `residual_gate` |
| `mimo_out` | `projection_weight` |

## Description

Mamba-3 state-space layer (arXiv:2603.15569).

Combines three architectural advances over Mamba-2 in pure real arithmetic:

1. **Exponential-trapezoidal discretization** with data-dependent blending
   ``lambda_t = sigmoid(...)`` in ``(0, 1)``, replacing an external short
   depthwise convolution:

   ``h_t = alpha_t * R(phi_t) h_{t-1} + beta_t * R(phi_t) (X_{t-1} B_{t-1}^T) + gamma_t * (X_t B_t^T)``

   with ``alpha_t = exp(dt_t * A)``, ``beta_t = (1 - lambda_t) * dt_t * alpha_t``,
   and ``gamma_t = lambda_t * dt_t``.
2. **2x2 rotational complex state transitions ("RoPE trick")** when
   ``rotary_state=True``: data-dependent angle increments ``phi_t = dt_t * theta_t``
   are absorbed into ``B_t`` and ``C_t`` via cumulative phase ``Phi_t = sum_{tau<=t} phi_tau``
   so the chunked parallel SSD scan remains purely scalar real decay while
   matching the explicit step-by-step 2x2 rotational recurrence identically.
3. **Rank-R MIMO updates** (``mimo_rank >= 1``) projecting ``X_t[P, R]``,
   ``B_t[N, R]``, ``C_t[N, R]`` to update the same constant-size ``[P, N]``
   recurrent state and combine rank outputs back to ``P`` before RMSNorm +
   SiLU gating and ``out_proj``.

Supports O(1) incremental decoding via ``InferenceCache`` retaining
``recurrent [B, H, P, N]``, ``bx_prev [B, H, P, N]``, and (when
``rotary_state=True``) ``theta_acc [B, H, N // 2]`` in fp32/fp64.

## Examples

### Example 1

Mamba-3 SISO rotational exponential-trapezoidal SSM block.

```python
mamba3(d_model=32, d_state=16, heads=4, mimo_rank=1, rotary_state=True, chunk_size=16)
```

Input `['B', 16, 32]` → output `['B', 16, 32]`.

```text
Network: [B, 16, 32] -> [B, 16, 32]  dtype=float32
index  name  operation  input shape  output shape
0      n0    mamba3     [B, 16, 32]  [B, 16, 32]
```

Parameters: 11,632

### Example 2

Mamba-3 rank-2 MIMO rotational SSM with inferred d_model and head_dim.

```python
mamba3(d_state=16, heads=4, mimo_rank=2, rotary_state=True, chunk_size=8)
```

Input `['B', 16, 32]` → output `['B', 16, 32]`.

```text
Network: [B, 16, 32] -> [B, 16, 32]  dtype=float32
index  name  operation  input shape  output shape
0      n0    mamba3     [B, 16, 32]  [B, 16, 32]
```

Parameters: 17,904

### Example 3

Mamba-3 real-valued (non-rotational) MIMO SSM with explicit head_dim.

```python
mamba3(d_state=8, heads=4, head_dim=8, mimo_rank=2, rotary_state=False, chunk_size=8)
```

Input `['B', 12, 32]` → output `['B', 12, 32]`.

```text
Network: [B, 12, 32] -> [B, 12, 32]  dtype=float32
index  name  operation  input shape  output shape
0      n0    mamba3     [B, 12, 32]  [B, 12, 32]
```

Parameters: 8,560
