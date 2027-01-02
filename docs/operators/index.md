# Operators

Every operator below is declared with `@operator` on its module class; these pages
are generated from those declarations by `python -m hndl.docs`.

## activation

| Operator | Summary |
| --- | --- |
| [`dy_tanh`](dy_tanh.md) | Dynamic Tanh / Dynamic Erf (Derf) pointwise normalization with learned alpha, optional shift, and affine scaling. |
| [`elu`](elu.md) | Exponential linear unit: identity above zero, saturating below. |
| [`erf`](erf.md) | Gauss error function, smoothly squashing values into (-1, 1). |
| [`gelu`](gelu.md) | Gaussian error linear unit, x * Phi(x). |
| [`hardswish`](hardswish.md) | Piecewise-linear approximation of swish, x * relu6(x + 3) / 6. |
| [`identity`](identity.md) | Pass the tensor through unchanged, as a named node. |
| [`leaky_relu`](leaky_relu.md) | ReLU with a small slope for negative inputs. |
| [`mish`](mish.md) | Self-gated smooth activation, x * tanh(softplus(x)). |
| [`quick_gelu`](quick_gelu.md) | CLIP's fast GELU approximation, x * sigmoid(1.702 * x). |
| [`relu`](relu.md) | Rectified linear unit, max(x, 0). |
| [`sigmoid`](sigmoid.md) | Logistic sigmoid, squashing values into (0, 1). |
| [`silu`](silu.md) | Sigmoid linear unit (swish), x * sigmoid(x). |
| [`snake`](snake.md) | Periodic activation: x + (1 / (alpha + eps)) * sin^2(alpha * x). |
| [`softmax`](softmax.md) | Normalize one non-batch axis into a probability distribution. |
| [`softplus`](softplus.md) | Smooth positive activation, log(1 + exp(beta*x)) / beta. |
| [`tanh`](tanh.md) | Hyperbolic tangent, squashing values into (-1, 1). |

## arithmetic

| Operator | Summary |
| --- | --- |
| [`add`](add.md) | Elementwise sum of two tensors with identical shapes. |
| [`birkhoff_mix`](birkhoff_mix.md) | Map permutation logits to an exact doubly-stochastic matrix via Birkhoff-von Neumann mixing. |
| [`broadcast_add`](broadcast_add.md) | Elementwise sum of two tensors of equal rank, broadcasting size-1 axes. |
| [`broadcast_div`](broadcast_div.md) | Elementwise quotient of two tensors of equal rank, broadcasting size-1 axes. |
| [`broadcast_mul`](broadcast_mul.md) | Elementwise product of equal-rank tensors, broadcasting size-1 axes. |
| [`broadcast_sub`](broadcast_sub.md) | Elementwise difference of two tensors of equal rank, broadcasting size-1 axes. |
| [`clamp`](clamp.md) | Saturate every element into the closed interval [min, max]. |
| [`constant`](constant.md) | Emit a tensor of a fixed shape filled with one constant value. |
| [`cumsum`](cumsum.md) | Cumulative sum along one non-batch axis, with streaming accumulator support along axis 1. |
| [`einsum`](einsum.md) | Static two-input Einstein summation contraction across ranks 2--5. |
| [`floor`](floor.md) | Elementwise largest integer less than or equal to each element. |
| [`hadamard`](hadamard.md) | Fast normalized orthogonal Walsh-Hadamard transform (H @ x / sqrt(D)) over the last axis. |
| [`learned_scale`](learned_scale.md) | Multiply a tensor by a learned scalar or per-channel gain. |
| [`log`](log.md) | Elementwise natural logarithm: ln(x) or numerically stable ln(1 + x). |
| [`matmul`](matmul.md) | Batched matrix product of tensors with arbitrary leading batch dimensions. |
| [`mul`](mul.md) | Elementwise product of two tensors with identical shapes. |
| [`scale`](scale.md) | Multiply a tensor by a fixed scalar with an optional fixed scalar bias. |
| [`sqrt`](sqrt.md) | Elementwise square root with optional non-negative stability epsilon. |
| [`sub`](sub.md) | Elementwise difference of two tensors with identical shapes. |
| [`zeros_like`](zeros_like.md) | Emit a tensor of the same shape as the input filled with zeros (or a constant value). |

## convolution

| Operator | Summary |
| --- | --- |
| [`conv`](conv.md) | Two-dimensional convolution over [B, C, H, W] images. |
| [`conv1d`](conv1d.md) | One-dimensional convolution over [B, C, L] or [B, T, C] signals. |
| [`conv3d`](conv3d.md) | Three-dimensional volumetric convolution over [B, C, T, H, W] video tensors with optional causal temporal padding. |
| [`deconv`](deconv.md) | Transposed two-dimensional convolution, typically for upsampling. |
| [`deconv1d`](deconv1d.md) | Transposed one-dimensional convolution for waveform synthesis and upsampling. |
| [`deconv3d`](deconv3d.md) | Transposed three-dimensional convolution for volumetric upsampling with optional causal temporal cropping. |

## core

| Operator | Summary |
| --- | --- |
| [`cast`](cast.md) | Explicit dtype conversion across graph edges. |
| [`int_remap`](int_remap.md) | Remap integer token IDs through a deterministic non-trainable lookup table. |
| [`linear`](linear.md) | Fully connected layer: a learned affine map on the last axis. |
| [`parameter`](parameter.md) | Emit a learnable tensor of fixed non-batch shape broadcast across the batch. |
| [`quantize`](quantize.md) | Differentiable Straight-Through Estimator (STE) quantization supporting BSQ, LFQ, FSQ, Residual VQ, and per-token AbsMax. |
| [`stop_grad`](stop_grad.md) | Pass values through unchanged while stopping gradient flow (explicit detach for truncated BPTT). |
| [`where`](where.md) | Ternary conditional selection: out = where(cond, a, b). |

## memory

| Operator | Summary |
| --- | --- |
| [`hopfield`](hopfield.md) | Retrieve learned patterns by iterating the modern Hopfield update on the last axis. |
| [`product_key_experts`](product_key_experts.md) | O(sqrt(N)) 2D product-key routing over N = subkeys**2 sparse singleton rank-1 experts (PEER). |

## normalization

| Operator | Summary |
| --- | --- |
| [`adaln_zero`](adaln_zero.md) | Rank-3 adaptive LayerNorm-Zero conditioning modulation for Diffusion Transformers. |
| [`adaptive_norm`](adaptive_norm.md) | Instance-normalize features, then apply a per-example learned scale and bias. |
| [`batch_norm`](batch_norm.md) | Normalize each channel over the batch and spatial axes, tracking running statistics. |
| [`grn`](grn.md) | Global Response Normalization (GRN) for ConvNeXt-V2. |
| [`group_norm`](group_norm.md) | Normalize channel groups per example, with learned per-channel affine. |
| [`instance_norm`](instance_norm.md) | Normalize every channel of every example over its own spatial positions. |
| [`l2_norm`](l2_norm.md) | Parameter-free L2 normalization along a specified axis. |
| [`layer_norm`](layer_norm.md) | Normalize the last axis of every position with a learned scale and bias. |
| [`rms_norm`](rms_norm.md) | Scale the last axis (or channel axis 1 when channel_first=True) by its root-mean-square, with a learned per-feature gain. |
| [`sinkhorn`](sinkhorn.md) | Project square logit matrices onto the Birkhoff polytope of doubly-stochastic matrices. |

## pretrained

| Operator | Summary |
| --- | --- |
| [`pretrained`](pretrained.md) | Load a pretrained network from disk or the Hugging Face Hub as one frozen node. |

## regularization

| Operator | Summary |
| --- | --- |
| [`drop_path`](drop_path.md) | Stochastic depth (DropPath) residual regularization. |
| [`dropout`](dropout.md) | Randomly zero elements during training and rescale the rest. |

## sequence

| Operator | Summary |
| --- | --- |
| [`ark_attention`](ark_attention.md) | Attention Routing Kernel (Ark) hybrid softmax-and-linear attention with learned per-KV-head token routing. |
| [`attention`](attention.md) | Multi-head self-attention over a [B, T, D] sequence. |
| [`block_sparse_attention`](block_sparse_attention.md) | Unified composable block-sparse attention on pre-projected Q, K, V supporting MoBA/NSA/DSA top-k, VAR/Infinity block-causal, MIT Radial 3D, BD3-LM staircase, and GNA/NATTEN neighborhood patterns. |
| [`boundary_pack`](boundary_pack.md) | Pack tokens selected by a boolean boundary threshold into static capacity K with causal segment IDs and validity mask. |
| [`cls_token`](cls_token.md) | Prepend one learned classification token to a sequence. |
| [`cross_attention`](cross_attention.md) | Multi-head attention with queries from one sequence and keys and values from another. |
| [`delta_scan`](delta_scan.md) | Composable pre-projected gated delta / Householder recurrence with chunkwise parallel WY evaluation and O(1) state. |
| [`ema_scan`](ema_scan.md) | Causal first-order data-dependent diagonal EMA scan with parallel prefix evaluation and O(1) streaming state. |
| [`embedding`](embedding.md) | Look up a learned vector for every integer token id. |
| [`feed_forward`](feed_forward.md) | Transformer feed-forward block: widen, activate, project back. |
| [`fourier_features`](fourier_features.md) | Encode coordinates with random Fourier features or separable N-D DCT cosine harmonics. |
| [`gated_delta_attention`](gated_delta_attention.md) | Kimi Delta Attention (KDA) and Gated DeltaNet with chunkwise parallel WY evaluation. |
| [`gather_token`](gather_token.md) | Select the token of a sequence at the position holding the largest id. |
| [`joint_attention`](joint_attention.md) | Dual-stream MMDiT joint self-attention across image and context streams. |
| [`latent_attention`](latent_attention.md) | Multi-Head Latent Attention (MLA) with compressed KV cache and decoupled RoPE. |
| [`linear_attention`](linear_attention.md) | Associative O(N) kernelized linear self-attention over a [B, T, D] sequence. |
| [`log_linear_scan`](log_linear_scan.md) | Log-Linear Attention (arXiv:2506.04761) causal Fenwick-tree multi-scale linear scan. |
| [`mamba2`](mamba2.md) | State Space Duality (SSD) block from Mamba-2. |
| [`mamba3`](mamba3.md) | Mamba-3 SSM with exponential-trapezoidal discretization, 2x2 rotational state, and rank-R MIMO updates. |
| [`masked_attention`](masked_attention.md) | Multi-head self-attention with an explicit per-example [B, T] or pairwise [B, T, T] boolean mask. |
| [`mesa_scan`](mesa_scan.md) | MesaNet (arXiv:2506.05233) causal exponentially-weighted ridge regression scan solved via Conjugate Gradient. |
| [`moe`](moe.md) | Sparse mixture of experts: route every token to its top-k feed-forward experts. |
| [`ngram_hash`](ngram_hash.md) | Causal deterministic multi-head suffix N-gram hashing over integer token IDs. |
| [`pool_tokens`](pool_tokens.md) | Reduce a [B, T, D] sequence to one [B, D] vector per example. |
| [`pos_embed`](pos_embed.md) | Add a learned position vector to every position of a sequence. |
| [`query_merge`](query_merge.md) | Content-dependent softmax attention pooling across equal-shape branch or depth tensors. |
| [`rope`](rope.md) | Standalone rotary position embedding supporting 1D, N-D axial, RoPE-ViT Mixed, and ComRoPE Lie-group modes. |
| [`sdpa`](sdpa.md) | Standalone scaled dot-product attention on pre-projected Q, K, V sequences with optional bias, causal log-decay, and PaTH Householder transitions. |
| [`shift`](shift.md) | Causal right-shift (lag) along a non-batch axis by steps positions, zero-padding the leading entries. |
| [`sinusoidal_embed`](sinusoidal_embed.md) | Deterministic log-spaced sinusoidal timestep embeddings. |
| [`swiglu`](swiglu.md) | SwiGLU feed-forward block: a SiLU-gated projection folded back to the input width. |
| [`token_scatter`](token_scatter.md) | Scatter processed active tokens back into a full sequence via residual add or out-of-place replace. |
| [`token_select`](token_select.md) | Select top-k tokens per sequence from router logits, returning packed tokens, positions, and router weights. |
| [`transformer_block`](transformer_block.md) | Pre-norm transformer block: residual self-attention followed by a residual feed-forward. |

## shape

| Operator | Summary |
| --- | --- |
| [`chunk`](chunk.md) | Cut one axis into a fixed number of equal sections. |
| [`concat`](concat.md) | Join two or more tensors along one axis. |
| [`flatten`](flatten.md) | Collapse every non-batch axis into one feature axis. |
| [`flip`](flip.md) | Reverse the order of elements along one non-batch axis. |
| [`fold_batch`](fold_batch.md) | Fold one static non-batch axis into the batch axis (axis 0). |
| [`gather_axis`](gather_axis.md) | Gather slices or elements from x along a non-batch axis using int64 indices. |
| [`mean`](mean.md) | Average one non-batch axis away. |
| [`pad`](pad.md) | Enlarge trailing axes with constant, reflected, or replicated borders. |
| [`permute`](permute.md) | Reorder the non-batch axes, keeping the batch axis first. |
| [`repeat`](repeat.md) | Repeat or tile a tensor along one axis, including the symbolic batch axis. |
| [`reshape`](reshape.md) | View the tensor with new non-batch dimensions, preserving the element count. |
| [`slice`](slice.md) | Slice a contiguous or strided range along one non-batch axis. |
| [`split`](split.md) | Cut one axis into a first section and the remainder. |
| [`stack`](stack.md) | Stack two or more equal-shape tensors along a new non-batch axis. |
| [`sum`](sum.md) | Add up one non-batch axis. |
| [`transpose`](transpose.md) | Swap two non-batch axes of the tensor. |
| [`unfold_batch`](unfold_batch.md) | Unfold a static factor out of the batch axis (axis 0) into a new non-batch axis. |

## spatial

| Operator | Summary |
| --- | --- |
| [`adaptive_avg_pool`](adaptive_avg_pool.md) | Average-pool [B, C, H, W] images to a fixed output height and width. |
| [`avg_pool`](avg_pool.md) | Two-dimensional average pooling over [B, C, H, W] images. |
| [`coordinate_grid`](coordinate_grid.md) | Emit a normalized 2D coordinate grid in (x, y) order. |
| [`global_avg_pool`](global_avg_pool.md) | Average each channel over height and width, producing one value per channel. |
| [`grid_sample`](grid_sample.md) | Sample an image using a per-example normalized coordinate grid. |
| [`haar_dwt`](haar_dwt.md) | Orthonormal invertible 2D or 3D Haar discrete wavelet transform. |
| [`haar_idwt`](haar_idwt.md) | Orthonormal inverse 2D or 3D Haar discrete wavelet transform. |
| [`irfft`](irfft.md) | Inverse real-valued N-D Fast Fourier Transform from split (real, imag) tensors with automatic low-mode zero-padding. |
| [`max_pool`](max_pool.md) | Two-dimensional max pooling over [B, C, H, W] images. |
| [`patch_fold`](patch_fold.md) | Fold [B, T, C*p_h*p_w] patch tokens back into a [B, C, H, W] image. |
| [`patch_unfold`](patch_unfold.md) | Unfold a [B, C, H, W] image into non-overlapping [B, T, C*p_h*p_w] patch tokens. |
| [`pixel_shuffle`](pixel_shuffle.md) | Trade channels for resolution: rearrange C*r^2 channels into an r-times larger image. |
| [`pixel_unshuffle`](pixel_unshuffle.md) | Trade spatial (or spatiotemporal) resolution for channels: exact inverse of pixel_shuffle. |
| [`rfft`](rfft.md) | Real-valued N-D Fast Fourier Transform returning split (real, imag) tensors with optional low-frequency mode truncation. |
| [`spatial_attention`](spatial_attention.md) | SAGAN self-attention over every position of a [B, C, H, W] feature map. |
| [`upsample`](upsample.md) | Enlarge spatial or volumetric axes by integer factors with a fixed interpolation kernel. |

## vision

| Operator | Summary |
| --- | --- |
| [`patch_embed`](patch_embed.md) | Cut an image into non-overlapping patches and embed each one as a token. |
| [`resblock`](resblock.md) | Residual basic block: two 3x3 convolutions with a normalized shortcut. |
