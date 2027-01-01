# HNDL

**Human-readable Network Definition Language**, pronounced “handle.”

Write your network in Python syntax, as a declarative config or a Python function. Give HNDL its input and output shapes, and it works out the connecting dimensions. Inspect what it built, access individual layers, and use the model in your PyTorch training code.

**Status: 0.20.0.** Config strings with bounded `for` loops, named inputs and outputs, native Python functions, bidirectional shape inference, branches, a catalog of 133 documented operators from `linear` to `transformer_block`, a generic `pretrained(...)` loader for Hugging Face and timm checkpoints, and a PyTorch backend with float32/float16/bfloat16 plans. See the [operator catalog](https://hypergan.github.io/HNDL/operators/), the [authored networks](https://hypergan.github.io/HNDL/networks/), and the [implementation notes](https://hypergan.github.io/HNDL/IMPLEMENTATION/). Diagnostics below are illustrative.

Install on Linux with Python 3.11–3.14:

```sh
python -m pip install hndl
```

Use `pip install 'hndl[pretrained]'` to add the checkpoint loader dependencies. From a checkout, `python -m pip install -e .` installs the working tree.

PyTorch is a dependency. CPU and CUDA devices are supported; select the device explicitly. Wheel and source distributions are built by CI.

## A network in a string

Write the operations in order. Each takes the current tensor by default and makes its result current; the final result is the network output. Leave out a dimension to let HNDL infer it. Input and output constraints belong in the API call:

```python
from hndl.torch import network

model = network(
    """
    linear(64)
    relu()
    linear()
    """,
    input_shape=("B", 128),
    output_shape=("B", 10),
    device="cpu",
)
```

Here, `B` is a variable batch size. The final `linear()` has no width argument, so the output constraint determines its 10 output features. HNDL resolves the dimensions before constructing any modules. The implicit current tensor starts at the network input, so a simple chain needs no assignments or tensor arguments.

Activations are explicit operations. Here, `relu()` follows the first linear layer; the final linear layer has no activation. Place an activation wherever you want it in the sequence. `linear`, `conv`, and `deconv` do not add one automatically.

This string is a declarative subset of Python: registered operation calls, optional assignments, literal arguments, and comments. HNDL parses it into a graph without executing it as Python.

Full documentation, including the operator catalog and complete example networks, is at **https://hypergan.github.io/HNDL/**.

Use `print(model)` to inspect it. HNDL supplies the shape table as its module representation:

```pycon
>>> print(model)
Network: [B, 128] -> [B, 10]  dtype=float32
index  name  operation  input shape  output shape
0      n0    linear     [B, 128]     [B, 64]
1      n1    relu       [B, 64]      [B, 64]
2      n2    linear     [B, 64]      [B, 10]

>>> model[0]
Linear(in_features=128, out_features=64, bias=True)
>>> model[-1]
Linear(in_features=64, out_features=10, bias=True)
```

The result is an ordinary `torch.nn.Module` with sequential indexing. Calling it returns a tensor:

```python
import torch

x = torch.randn(8, 128)
scores = model(x)                        # Tensor with shape [8, 10]
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

first_layer = model[0]                   # The actual registered module
last_layer = model[-1]
features = model[:2]                     # nn.Sequential sharing these layers
```

Unnamed operations receive IDs such as `n0`; `model["n0"]` and `model[0]` return the same module. Optional names appear in the branching example below. Slices reuse their parameters, so training a slice also updates the original model. The complete model retains its resolved shape contract; a slice is a regular PyTorch sequence. Standard `state_dict()`, `train()`, and `eval()` remain available. Moving the model with `.cpu()` or `.cuda()` and casting it with `.double()`, `.half()`, `.bfloat16()`, `.float()`, or `.to(dtype=...)` retarget the runtime checks too, so a cast model takes tensors of its new compute dtype; ports declared as integers, such as token ids, keep the dtype the plan declared. Those checks run once: the first call with a given input shape, dtype and device checks every layer's inputs and outputs against the plan, and later calls with the same inputs run the layers directly, at close to hand-written speed. A mismatch is an `E_RUNTIME` error naming the layer, its operation and its source line, with the expected and actual shapes; an error raised inside a layer keeps its own type and gains a note with the same details. And `copy.deepcopy(model)` returns an independent model --- its own parameters and buffers, the same trainability flags and training mode, and no draw on the random state --- which is what a moving-average copy of a model needs. The resolved plan is immutable, so the copy shares it. To store a model, save `model.plan.to_json()` next to `torch.save(model.state_dict())` and rebuild it; pickling the module itself is not supported.

Initial weights use PyTorch’s normal random state. For repeatable initialization in the same environment, call [`torch.manual_seed(7)`](https://docs.pytorch.org/docs/stable/notes/randomness.html#pytorch-random-number-generator) before constructing the network.

## Faster repeated execution

Prepare an existing model to run a generated tensor program while sharing its
parameters, optimizer references and checkpoint names:

```python
fast = model.prepare()
scores = fast(x)
```

The [prepared execution guide](https://hypergan.github.io/HNDL/prepared-execution/) covers bounded CUDA
graph replay, measured backend selection and output ownership. Causal models
can use [incremental inference caches](https://hypergan.github.io/HNDL/incremental-decoding/) to process
only new tokens. Optional [packed operators and fused attention](https://hypergan.github.io/HNDL/optimized-operators/)
and [native deployment packages](https://hypergan.github.io/HNDL/deployment/) provide more execution
choices. See the [performance measurements](https://hypergan.github.io/HNDL/performance/) for setup,
inference, training and memory results on CPU and CUDA.

## The same network in native Python

Use the same implicit current tensor inside an ordinary Python function:

```python
from hndl import ops
from hndl.torch import network_from_callable


def classifier(x):
    ops.linear(64)
    ops.relu()
    ops.linear()


model = network_from_callable(
    classifier,
    input_shape=("B", 128),
    output_shape=("B", 10),
    device="cpu",
)
```

This builds the same network and shape table as the string example. HNDL calls `classifier` once with a symbolic input, which also becomes current. Falling through without a return selects the final current tensor. Use `x` when you need an explicit reference to the original input; simple chains can leave it unused.

Python helpers and loops run during construction. The resulting model runs the captured operations on real tensors during `model(x)`; it does not rerun your authoring function. Tensor-dependent Python branching is unsupported. Native authoring runs as ordinary trusted Python with your process's permissions; config strings use the restricted loader described below. Both frontends share operations, shape rules, and the PyTorch backend.

## Change the target, keep the definition

A generator starts with 128 features and produces a 32 × 32 RGB image. Choose the channels and three upsampling stages; let the target determine the projection width and starting height and width.

```python
generator_config = """
linear()
relu()
reshape(512)
deconv(256, kernel_size=4, stride=2, padding=1)
relu()
deconv(128, kernel_size=4, stride=2, padding=1)
relu()
deconv(64, kernel_size=4, stride=2, padding=1)
relu()
conv(3, kernel_size=3, stride=1, padding=1)
tanh()
"""

generator = network(
    generator_config,
    input_shape=("B", 128),
    output_shape=("B", 3, 32, 32),
    device="cpu",
)
```

A 4 × 4 transposed convolution with stride 2 and padding 1 exactly doubles height and width. `reshape(512)` fixes the channels; the following convolution requires an image-shaped tensor, so HNDL infers the remaining height and width. Shapes include batch, channels, height, and width:

```pycon
>>> print(generator)
Network: [B, 128] -> [B, 3, 32, 32]  dtype=float32
index  name  operation  input shape       output shape
0      n0    linear     [B, 128]          [B, 8192]
1      n1    relu       [B, 8192]         [B, 8192]
2      n2    reshape    [B, 8192]         [B, 512, 4, 4]
3      n3    deconv     [B, 512, 4, 4]    [B, 256, 8, 8]
4      n4    relu       [B, 256, 8, 8]    [B, 256, 8, 8]
5      n5    deconv     [B, 256, 8, 8]    [B, 128, 16, 16]
6      n6    relu       [B, 128, 16, 16]  [B, 128, 16, 16]
7      n7    deconv     [B, 128, 16, 16]  [B, 64, 32, 32]
8      n8    relu       [B, 64, 32, 32]   [B, 64, 32, 32]
9      n9    conv       [B, 64, 32, 32]   [B, 3, 32, 32]
10     n10   tanh       [B, 3, 32, 32]    [B, 3, 32, 32]
```

Three doublings require a 4 × 4 seed, so the projection produces `512 × 4 × 4 = 8192` values. Change only `output_shape` and construct a new model:

| Output constraint | Resolved seed | Projection width |
| --- | --- | --- |
| `("B", 3, 32, 32)` | `[B, 512, 4, 4]` | 8192 |
| `("B", 3, 64, 64)` | `[B, 512, 8, 8]` | 32768 |
| `("B", 3, 32, 64)` | `[B, 512, 4, 8]` | 16384 |

With a 30 × 30 target, resolution fails before allocating model parameters:

```text
E_CONSTRAINT: output height 30 conflicts with the three deconv stages (n3, n5, n7).
Three doubling stages require an integer seed height; 30 / 8 = 3.75.
Choose a target divisible by 8 or explicitly change the architecture.
```

Literal values remain constraints. Writing `linear(128)` would also fail for the 32 × 32 target because the seed needs 8192 values. Omitted dimensions are inferred when the constraints determine them; a named policy supplies declared construction choices. Multiple valid choices are reported as ambiguous when no selected policy chooses among them. HNDL does not silently crop, broadcast, or replace layers to make them fit.

## Sequences and transformers

Tensors have rank 2 `[B, F]`, rank 3 `[B, T, D]` (a sequence of `T` positions with `D` features), or rank 4 `[B, C, H, W]`. `linear`, the normalizations, and the activations act on the last axis, so a small GPT is a short config. Token ids are integers: declare the input dtype.

```python
gpt = network(
    """
    embedding(256, 128)
    pos_embed(64)
    for _ in range(4):
        transformer_block(4, activation="gelu_tanh", causal=True, name="block")
    layer_norm()
    linear(256, bias=False)
    """,
    input_shape=("B", 64),
    input_dtype="int64",
    output_shape=("B", 64, 256),
    dtype="bfloat16",
    device="cuda:0",
)
```

`for _ in range(4):` builds four copies. An explicit operator name such as `name="block"` produces `block0` through `block3`. A macro can also take a `name` prefix. Each enclosing loop contributes an index to an explicit macro prefix.

```python
def block(h, c, expansion=4):
    b = linear(h, c * expansion, name="up")
    return add(h, linear(gelu(b), c, name="down"))

h = x
for c, repeats in ((64, 2), (96, 3)):
    h = linear(h, c)
    for _ in range(repeats):
        h = block(h, c, name="blk")
```

This produces names such as `blk_0_0_up` and `blk_1_2_down`. Macro defaults accept literals and previously defined constants. Local assignments can name intermediate scalar results such as `hidden = c * expansion`. Scalar arguments support `+`, `-`, `*`, `//` and `/`. A positive integer literal, uppercase constant, tuple-loop variable or macro parameter can supply a repeat count.

`transformer_block` is a pre-norm block with multi-head attention and a feed-forward branch; `attention`, `cross_attention`, `feed_forward`, `swiglu`, `rms_norm`, `moe`, and `hopfield` are available separately for other layouts. `dtype` selects the parameter and activation dtype for the whole plan; reduced precision is qualified on CUDA. The [catalog](https://hypergan.github.io/HNDL/operators/) lists every operator with its arguments, shape relation, and runnable examples, and [docs/networks.md](https://hypergan.github.io/HNDL/networks/) shows complete networks (LeNet, DCGAN, U-Net, ResNet-18, ViT, GPT, and more) written this way.

## Use a pretrained network

`pretrained(source)` loads any checkpoint that `transformers` or `timm` can build from its configuration, as one frozen node. Point it at a Hugging Face repository or a directory on disk, then keep building:

```python
classifier = network(
    """
    pretrained("hf://openai-community/gpt2", output="features", name="gpt2")
    pool_tokens("last")
    linear(2)
    """,
    input_shape=("B", 128),
    input_dtype="int64",
    output_shape=("B", 2),
    dtype="bfloat16",
    device="cuda:0",
)
```

The checkpoint's configuration fixes the input contract and the output shape; the plan records the resolved revision so a restore fails if the source changes. The wrapped model stays frozen and in eval mode unless you pass `trainable=True`. Vision checkpoints take images at their native resolution: `pretrained("hf://timm/resnet18.a1_in1k", output="logits")` maps `("B", 3, 224, 224)` to `("B", 1000)`, and CLIP towers are selected with `component="vision"` or `"text"`. Install the loader dependencies with `pip install 'hndl[pretrained]'`; see [docs/pretrained.md](https://hypergan.github.io/HNDL/pretrained/).

## Split and reuse tensors

Tuple assignment names the two results of a split. Pass either result into later operations, and use `#` for comments:

```python
branches = network(
    """
    # Take 64 features, then keep the remainder. dim defaults to 1.
    z1, z2 = split(64, name="partition")  # Both are [B, 64] here.

    linear(z1, 128, name="content")
    features = relu(name="features")
    style = linear(z2, 128, name="style")
    add(features, style, name="combined")
    """,
    input_shape=("B", 128),
    output_shape=("B", 128),
    device="cpu",
)
```

`split(64)` takes the current tensor and produces exactly two outputs: the first 64 entries along `dim`, and everything after them. With 160 input features, the outputs would have 64 and 96 features. Use `dim=2`, for example, to split an image's height. Both pieces must be nonempty, and splitting the batch dimension is excluded.

After a split there are two results, so there is no single current tensor. `linear(z1, 128)` explicitly starts the content branch; `relu()` then follows it implicitly. Passing `z2` starts the style branch. Joins such as `add(features, style)` take both inputs explicitly.

The graph display includes every input and output port:

```pycon
>>> print(branches)
Network: [B, 128] -> [B, 128]  dtype=float32
name       operation  input shapes                                    output shapes
partition  split      x=input:[B, 128]                                first=[B, 64], rest=[B, 64]
content    linear     x=partition.first:[B, 64]                        out=[B, 128]
features   relu       x=content.out:[B, 128]                           out=[B, 128]
style      linear     x=partition.rest:[B, 64]                         out=[B, 128]
combined   add        a=features.out:[B, 128], b=style.out:[B, 128]     out=[B, 128]
```

`z1` and `z2` are tensor references inside the definition. `name="partition"` names the split layer, accessible as `branches["partition"]`. Each operation runs once per forward call; both branches share the split results and retain normal gradient flow.

This branched model still accepts and returns a tensor. Layer lookup uses names; positional indexing and slicing apply to simple chains. The final current tensor is the output by default; ending on a split requires an explicit selection. An optional `out` binding overrides that choice: a split-only config can finish with `out = z2` to return the remainder. Assignments store references; they do not change the current tensor themselves.

### Feed a branch into adaptive normalization

The built-in `adaptive_norm` operation takes two inputs: image features and per-channel style parameters. A config can route a split directly into it, as the runnable [adaptive-normalization example](https://github.com/HyperGAN/HNDL/blob/master/examples/adaptive_normalization.py) does:

```python
z1, z2 = split(64)
linear(z1)                             # Projection resolves to 512.
features = reshape(32, 4, 4)
adaptive_norm(features, z2)             # 32 channels need 64 style parameters.
```

Use input shape `("B", 128)` and output shape `("B", 32, 4, 4)`. This operation expects one scale adjustment and one bias per channel, so `z2` already has the required width. To learn a style mapping first, replace the final line with:

```python
linear(z2, 128)
relu()
style = linear()                       # Final width resolves to 64.
adaptive_norm(features, style)
```

Explicit inputs and nested calls also work, for example `linear(relu(linear(z2, 128)))`. A reusable subnetwork can also be registered as an operation with declared ports and shape rules, then called as `style = style_mlp(z2)`. Each call creates its own module instance when the model is built.

### Reuse a Python helper

Native helpers share the current tensor of their enclosing definition. Pass an explicit input when starting a branch, then let consecutive calls use the current tensor:

```python
def mlp(first, width):
    ops.linear(first, width)
    ops.relu()
    return ops.linear(width)


def architecture(x):
    z1, z2 = ops.split(64)
    content = mlp(z1, 128)
    style = mlp(z2, 128)
    ops.add(content, style)


branches = network_from_callable(
    architecture,
    input_shape=("B", 128),
    output_shape=("B", 128),
    device="cpu",
)
```

The helper explicitly starts each branch from its argument and returns a reference for the join. Native functions can also return a tensor explicitly to select the network output. Variable names do not name layers; optional `name="..."` arguments give layers stable identities for lookup and saved state.

## Take several inputs and return several outputs

`input_shape` and `output_shape` each accept one shape, as above, or a mapping of named shapes. A conditional GAN discriminator reads an image `x` and a one-hot label `y`, and returns both a score and the features behind it:

```python
discriminator = network(
    """
    # Project the label onto its own 28x28 plane and stack it on the image.
    plane = linear(y, 784, name="label_projection")
    label = reshape(plane, 1, 28, 28, name="label_plane")
    concat(x, label, name="conditioned")

    conv(64, policy="down2", name="stage1")
    leaky_relu(0.2)

    features = flatten(name="features")
    logits = linear(1, name="logits")
    """,
    input_shape={"x": ("B", 1, 28, 28), "y": ("B", 10)},
    output_shape={"logits": ("B", 1), "features": ("B", 12544)},
    device="cpu",
)

result = discriminator(image, label)   # or discriminator(x=image, y=label)
score, features = result["logits"], result["features"]
```

Every named input is prebound as a tensor variable, so `y` is available to `linear(y, 784)` just as `x` always was, and the first declared input is the initial current tensor. Every named output is selected by binding its name: `features = flatten(...)` and `logits = linear(1)` publish those two tensors. All the contracts share one batch symbol, and an input the network never reads is an error rather than a silent extra argument.

The same network in native Python takes its inputs as keyword arguments and returns a mapping:

```python
def discriminator(*, x, y):
    label = ops.reshape(ops.linear(y, 784), 1, 28, 28)
    ops.concat(x, label)
    ops.conv(64, policy="down2")
    ops.leaky_relu(0.2)
    features = ops.flatten()
    return {"logits": ops.linear(1), "features": features}


model = network_from_callable(
    discriminator,
    input_shape={"x": ("B", 1, 28, 28), "y": ("B", 10)},
    output_shape={"logits": ("B", 1), "features": ("B", 12544)},
    device="cpu",
)
```

A network with one input and one output is unchanged: it takes a tensor and returns a tensor. With several inputs, pass them positionally in declaration order or by keyword; with several outputs, the call returns a dictionary keyed by the declared names. The [conditional discriminator](https://github.com/HyperGAN/HNDL/blob/master/examples/networks/conditional_discriminator.hndl) is a complete worked example. `input_dtype` accepts a mapping too, so a graph can take `{"tokens": "int64"}` alongside floating inputs.

## Set initial values and freeze layers

Keep initialization choices with the network definition:

```python
model = network(
    """
    linear(64, trainable=False)
    relu()
    linear(init={"weight": 0, "bias": 0})
    """,
    input_shape=("B", 128),
    output_shape=("B", 10),
    device="cpu",
)
```

The first layer keeps its normal initial values and has frozen parameters. The final layer starts with zero weights and bias and remains trainable. This illustrates the controls; choose initial values to suit your architecture. The [adaptive-normalization example](https://github.com/HyperGAN/HNDL/blob/master/examples/adaptive_normalization.py) uses a zero-initialized style projection to start with unit scale and zero bias on normalized features.

`init` maps parameter names to constant values. `trainable=False` freezes every parameter in that operation; use `trainable={"weight": False}` to freeze only its weight. Unspecified parameters retain their module defaults. Custom operations can use exact nested parameter names such as `"projection.weight"`. These options work in native Python too, for example `ops.linear(64, trainable=False)`.

An `init` entry can also name a random initializer scheme instead of a constant:

```python
model = network(
    """
    linear(64, init={"weight": kaiming_normal(mode="fan_out", nonlinearity="relu"), "bias": 0})
    relu()
    linear(init={"weight": truncated_normal(std=0.02), "bias": 0})
    """,
    input_shape=("B", 128),
    output_shape=("B", 10),
    device="cpu",
    initialization_seed=7,
)
```

The schemes are `xavier_uniform`, `xavier_normal`, `kaiming_uniform`, `kaiming_normal`, `truncated_normal`, `normal`, `uniform`, `orthogonal`, and `icnr`. The first eight call the `torch.nn.init` function of the same name with the same keyword names and defaults, so `truncated_normal(std=0.02)` is `torch.nn.init.trunc_normal_(parameter, mean=0.0, std=0.02, a=-2.0, b=2.0)`, while `icnr(scale=2)` initializes a sub-kernel of size `shape[0] // scale**2` and repeats each slice `scale**2` times along dim 0 for checkerboard-free `pixel_shuffle` upsampling. Draws happen inside the construction RNG scope, so the same plan and the same `initialization_seed` give the same values every time. Xavier, Kaiming, orthogonal, and ICNR need a parameter with at least two dimensions (and ICNR requires `shape[0] % scale**2 == 0`).

A built network exposes the initialization role of every named parameter. Apply a weight and bias policy to projections across all stages with one call:

```python
import hndl

roles = {name: role for name, param, role in model.named_parameter_roles()}
model.initialize_weights(weight=hndl.orthogonal(gain=1.0), bias=0.0, seed=42)
```

`hndl.parameter_roles(layer)` returns roles by relative parameter path, including nested layers. The policy initializes `projection_weight` and `bias` and preserves `norm_scale`, `norm_bias`, `residual_gate`, `embedding` and specialized `operator_state` such as a learned recurrence rate. Omit `weight` or `bias` to leave that role alone. Explicit per-node overrides and pretrained parameters are protected across ties by default. Set `respect_overrides=False` or `preserve_pretrained=False` to include those projection weights and biases. A supplied seed isolates the draw from the caller's RNG.

The same names are plain functions in native Python: `from hndl import xavier_uniform` and then `ops.linear(64, init={"weight": xavier_uniform(gain=1.0), "bias": 0})` produces an identical plan.

Both settings are saved in the resolved plan and applied whenever you build it. They do not change the inferred shapes. Gradients still flow through frozen layers to their inputs, and `model.train()` and `model.eval()` work normally. A state dictionary saves parameter values, so keep the plan alongside it to reconstruct the architecture and trainability settings.

## Structured loops and block-level MoE

Define reusable blocks with `def`, run them recurrently with `loop(...)`, or route any block macro across independent experts with `moe(expert_macro, ...)`:

```python
from hndl.torch import network

model = network(
    """
    def attn_expert(h):
        return attention(h, 6, rope=True, spatial_shape=(8, 8), name="attn")

    def step_block(h):
        b = moe(attn_expert, h, experts=8, top_k=2, granularity="sample", scoring="sigmoid", name="moe_attn")
        return add(h, b)

    out = loop(step_block, x, steps=5, name="g_s8")
    """,
    input_shape=("B", 64, 384),
    output_shape=("B", 64, 384),
    device="cpu",
)
```

Passing a declared `def` macro as the first argument to `moe(...)` (or a callable to `ops.moe(...)` / `ops.moe_block(...)`) instantiates `experts` independent copies of that subgraph with a learned linear router. Existing `moe(x, experts=..., hidden=...)` feed-forward MoE calls remain unchanged. `granularity="sample"` routes whole examples (`[B, D]`, `[B, T, D]`, or `[B, C, H, W]`), while `granularity="token"` routes individual `[B, T, D]` positions. Sparse routing (`top_k < experts`) skips unselected experts; dense routing (`top_k == experts`) uses smooth weights compatible with `torch.autograd.forward_ad`.

### Heterogeneous deterministic routing (`route(...)`)

For multimodal and conditional-compute backbones such as Mixture-of-Transformers (MoT) and BAGEL, `route((branch_0, branch_1, ...), x, route_ids, ...)` (or `ops.route(...)` in Python) dispatches tokens (`granularity="token"`, `route_ids[B, T]:int64|int32`) or whole examples (`granularity="sample"`, `route_ids[B, 1]:int64|int32`) to **heterogeneous** single- or multi-output branch subgraphs with independent layers, widths, and parameter counts:

```python
mot = network(
    """
    def text_qkv(h):
        h = rms_norm(h)
        return linear(h, 64, bias=False), linear(h, 32, bias=False), linear(h, 32, bias=False)

    def image_qkv(h):
        h = rms_norm(h)
        return linear(h, 64, bias=False), linear(h, 32, bias=False), linear(h, 32, bias=False)

    q, k, v = route((text_qkv, image_qkv), x, modality_ids, name="qkv")
    out = sdpa(q, k, v, 4, kv_heads=2, causal=True)
    """,
    input_shape={"x": ("B", 32, 64), "modality_ids": ("B", 32)},
    input_dtype={"modality_ids": "int64"},
    output_shape=("B", 32, 64),
    device="cpu",
)
```

Empty branches are skipped with zero wasted FLOPs in eager mode; `prepare_for_export` and `torch.compile(fullgraph=True)` lower `RouteBlockModule` automatically to static dense-masked dispatch. See [examples/networks/mot_tiny.hndl](https://github.com/HyperGAN/HNDL/blob/master/examples/networks/mot_tiny.hndl) for a full 3-modality MoT recipe.

### Fast-weight test-time training memory (`ttt_memory(...)`)

For neural long-term memory architectures such as Google Titans, MIRAS/Yaad, ATLAS, LaCT, and TTT-Linear/MLP, `ttt_memory(mem_macro, q, k, v, ...)` (or `ops.ttt_memory(...)` in Python) turns **any** user-defined pure-functional rank-2 HNDL subgraph (linear, 2-layer MLP, residual MLP, SwiGLU) into per-example fast weights trained online across chunks via surprise-driven gradient descent, fully differentiable through outer BPTT:

```python
titans = network(
    """
    def neural_mem(z):
        m = linear(z, 64)
        m = silu(m)
        return add(z, linear(m, 32))

    q = l2_norm(linear(x, 32, bias=False))
    k = l2_norm(linear(x, 32, bias=False))
    v = linear(x, 32, bias=False)
    lr = sigmoid(linear(x, 1))
    decay = sigmoid(linear(x, 1))
    mom = sigmoid(linear(x, 1))
    out = ttt_memory(neural_mem, q, k, v, lr=lr, decay=decay, momentum=mom, chunk_size=4, loss="l2")
    """,
    input_shape=("B", 16, 32),
    output_shape=("B", 16, 32),
    device="cpu",
)
```

`loss="huber"` (with `huber_delta`) and optional `grad_clip` enable MIRAS/Yaad robust attentional bias; `InferenceCache` streams both chunk-aligned and token-by-token identically to full-sequence execution, `plan.profile()` reports exact per-example fast-weight + momentum state bytes, and `plan.to_python_source()` emits standalone zero-dependency PyTorch code. See [examples/networks/titans_mag_tiny.hndl](https://github.com/HyperGAN/HNDL/blob/master/examples/networks/titans_mag_tiny.hndl) for a full Google Titans-MAG recipe.

### Invertible autoregressive normalizing flows (`affine_flow(...)`)

For exact-likelihood normalizing flows such as Apple TarFlow (`arXiv:2412.06329`), STARFlow (`arXiv:2506.06276`), and MAF, `affine_flow(cond_macro, x, reverse=False, scale_clamp=5.0, const=...)` (or `ops.affine_flow(...)` in Python) wraps any causal HNDL conditioner subgraph into a dual forward/inverse autoregressive affine block returning `(z[B, T, D], log_det[B, 1])`:

```python
from hndl import invert_flow
from hndl.torch import network

flow = network(
    """
    def cond_block(h, c):
        h = linear(h, 64, name="in_proj")
        h, g = adaln_zero(h, c, name="adaln")
        h = add(h, mul(h, g))
        h = transformer_block(h, 4, causal=True, norm="rms_norm", rope=True, name="tf")
        return linear(h, 32, name="out_proj")

    z1, ld1 = affine_flow(cond_block, x, const={"c": cond}, reverse=False, name="f0")
    z, ld2 = affine_flow(cond_block, z1, const={"c": cond}, reverse=True, name="f1")
    log_det = add(ld1, ld2)
    """,
    input_shape={"x": ("B", 16, 16), "cond": ("B", 32)},
    output_shape={"z": ("B", 16, 16), "log_det": ("B", 1)},
    device="cpu",
).eval()

out = flow(x=x, cond=cond)              # parallel O(1) forward -> {"z": ..., "log_det": ...}
x_rec = invert_flow(flow, out["z"], cond=cond)  # exact KV-cached sequential inverse!
```

`FlowBlockModule.inverse(...)` and `invert_flow(model, z, ...)` automatically accelerate causal streamable conditioners (`transformer_block`, `attention`, `sdpa`, `pos_embed`, `mamba2`, `mamba3`, `gated_delta_attention`) with `InferenceCache` KV/state caching and fall back cleanly to exact prefix evaluation for non-streamable or differentiable paths. Standalone codegen (`plan.to_python_source()`) emits both `forward` and `.inverse()` with zero HNDL dependency. See [examples/networks/tarflow_tiny.hndl](https://github.com/HyperGAN/HNDL/blob/master/examples/networks/tarflow_tiny.hndl) for a 4-block alternating deep-shallow TarFlow/STARFlow recipe.

### Explicit input-gradient / energy-based blocks (`input_grad(...)`)

For Energy-Based Transformers (EBT, `arXiv:2507.02092`), Equilibrium Matching (EqM-E, `arXiv:2510.02300`), and conservative $E(3)$-equivariant force fields ($F = -\nabla_x E_\theta(x)$), `input_grad(fn_macro, x, const=..., create_graph="auto")` (or `ops.input_grad(...)` in Python) wraps an arbitrary HNDL subgraph into a Schema-2 higher-order block returning `(out, grad_x)` where `grad_x = d(out.sum()) / dx`:

```python
from hndl.torch import network

ebt = network(
    """
    def energy_fn(cand, ctx):
        h = concat(ctx, cand, dim=1)
        h = transformer_block(h, 4, causal=False, norm="rms_norm", rope=True, name="tf")
        return linear(mean(h, 1), 1, bias=False, name="e_head")

    def refine_step(cand, ctx):
        _, g = input_grad(energy_fn, cand, const={"ctx": ctx}, name="ebm")
        return sub(cand, scale(g, 0.1))

    out = loop(refine_step, z, const={"ctx": x}, steps=3, name="gd")
    """,
    input_shape={"x": ("B", 8, 32), "z": ("B", 4, 32)},
    output_shape=("B", 4, 32),
    device="cpu",
)
```

When `create_graph` resolves to `True`, inner attention runs safely under `SDPBackend.MATH` (including under `build(plan, checkpoint=True)`) so bi-level 2nd-order outer BPTT gradients work identically on CPU and CUDA, and `plan.to_python_source()` emits a self-contained zero-HNDL `_GradBlock`. See [examples/networks/ebt_tiny.hndl](https://github.com/HyperGAN/HNDL/blob/master/examples/networks/ebt_tiny.hndl), [examples/networks/eqm_energy_tiny.hndl](https://github.com/HyperGAN/HNDL/blob/master/examples/networks/eqm_energy_tiny.hndl), and [examples/networks/egnn_force_tiny.hndl](https://github.com/HyperGAN/HNDL/blob/master/examples/networks/egnn_force_tiny.hndl).

### Forward-mode Jacobian-vector product blocks (`jvp(...)`)

For MeanFlow (`arXiv:2505.13447`), Improved MeanFlow (`arXiv:2512.02012`), and continuous-time consistency models (sCM / TrigFlow, `arXiv:2410.11081`), `jvp(fn_macro, primals, tangents, const=..., stop_tangent_grad=False)` (or `ops.jvp(...)` in Python) is the forward-mode dual of `input_grad(...)`: it evaluates an arbitrary rank-2–5 HNDL subgraph on 1–8 paired `(primals, tangents)` plus optional `const` conditioning ports and returns `(out, dout)` where `dout = J_fn(primals) @ tangents`:

```python
from hndl.torch import network

mf = network(
    """
    def meanflow_dit(z, t, r, c):
        dt = sub(t, r)
        emb = add(sinusoidal_embed(t, 32), sinusoidal_embed(dt, 32))
        cond = add(linear(emb, 32, name="t_proj"), c)
        h, g = adaln_zero(z, cond, name="adaln")
        h = transformer_block(h, 4, causal=False, norm="rms_norm", rope=True, name="tf")
        return add(z, mul(h, g))

    u, du_dt = jvp(meanflow_dit, (z, t), (v_z, v_t), const={"r": r, "c": c}, stop_tangent_grad=True, name="mf")
    u_tgt = sub(v_z, broadcast_mul(sub(t, r), du_dt))
    """,
    input_shape={"z": ("B", 16, 32), "t": ("B", 1), "v_z": ("B", 16, 32), "v_t": ("B", 1), "r": ("B", 1), "c": ("B", 32)},
    output_shape={"u": ("B", 16, 32), "u_tgt": ("B", 16, 32)},
    device="cpu",
)
```

With `stop_tangent_grad=True`, `JVPBlockModule` runs a single fast `torch.autograd.forward_ad.dual_level()` pass (preserving reverse-mode gradients through `out` while stopping gradients on `dout`, exact for MeanFlow/sCM `sg(u_tgt)` objectives); with `stop_tangent_grad=False`, active-grad paths dispatch through `torch.func.jvp` so outer gradients flow cleanly through `dout` as well. Standalone codegen (`plan.to_python_source()`) emits a self-contained zero-HNDL `_JVPBlock`. See [examples/networks/meanflow_tiny.hndl](https://github.com/HyperGAN/HNDL/blob/master/examples/networks/meanflow_tiny.hndl) and [examples/networks/scm_trigflow_tiny.hndl](https://github.com/HyperGAN/HNDL/blob/master/examples/networks/scm_trigflow_tiny.hndl).

## Load a config file

Save declarative operation calls and optional assignments in a file such as `generator.hndl`, using the same syntax as `generator_config` above. Load it with constraints from your application:

```python
from hndl.torch import network_file

generator = network_file(
    "generator.hndl",
    input_shape=("B", 128),
    output_shape=("B", 3, 32, 32),
    device="cpu",
)
```

File loading reads bounded UTF-8 text and uses the same declarative parser as `network(...)`. There are no imports, attribute lookups, conditionals, unbounded loops, or arbitrary function calls in configs. Calls identify operations already registered by your application. A config cannot register or import an implementation.

The loader translates an explicitly allowed subset of Python's AST into graph data. It never executes config code with `eval` or `exec`, and invalid input never falls back to native Python. The loader parses in process, bounds source size and nesting before parsing so pathological input fails with an `HNDLError` instead of a crash, and bounds graph and model size. See the [loading and trust contract](https://hypergan.github.io/HNDL/SPEC/#loading-limits-and-trust-boundaries). Registered implementations remain trusted application code.

## Register your own operation

Every operation, built-in or yours, is an `nn.Module` with an `@operator` declaration above it. The declaration names the operation, describes its shape relation, and documents its arguments; the class is the implementation:

```python
from torch import nn
from hndl import Example, Registry
from hndl.torch import network

registry = Registry.builtins()

@registry.operator(
    "my_silu",
    identity="example.silu",
    summary="Sigmoid-weighted linear unit.",
    shape="x[B, ...] -> out[B, ...]",
    examples=[Example("linear(8)\nmy_silu()", ("B", 4), ("B", 8))],
)
class SiLU(nn.SiLU):
    """Computes ``x * sigmoid(x)`` elementwise."""

model = network(
    """
    linear(64)
    my_silu()
    linear()
    """,
    input_shape=("B", 128),
    output_shape=("B", 10),
    registry=registry,
    device="cpu",
)
```

Configs now understand `my_silu()`. Native functions pass that same registry to `network_from_callable` and call `ops.my_silu()` like any built-in: inside a capture, `ops` looks aliases up in the capture's registry. `registry.ops.my_silu()` also works. The shape string `x[B, ...] -> out[B, ...]` says the output has exactly the input's shape, so constraints propagate in both directions through the layer. Each node gets its own instance of the class, constructed with the resolved arguments.

Operations with several inputs, different output dimensions, or scalar arguments declare them in the same place. The built-in adaptive normalization is declared as:

```python
from hndl import Arg, Example, operator

@operator(
    "adaptive_norm",
    summary="Instance-normalize features, then apply a per-example learned scale and bias.",
    shape="x[B, C, H, W], params[B, 2*C] -> out[B, C, H, W]",
    args={"eps": Arg(float, 1e-5, min=0, exclusive_min=True, help="Added to the variance for stability.")},
    examples=[Example("z1, z2 = split(64)\nlinear(z1)\nf = reshape(32, 4, 4)\nadaptive_norm(f, z2)",
                      ("B", 128), ("B", 32, 4, 4))],
)
class AdaptiveNorm(nn.Module):
    def __init__(self, eps): ...
    def forward(self, x, params): ...
```

The shared `C` means both shapes use the same channel count; `2*C` means two style values per channel. This works in either direction: 32 feature channels require 64 style values, and 64 style values determine 32 channels. HNDL can therefore fill in an omitted style projection width before building the model. Arguments carry help text, and examples are runnable configs; `python -m hndl.docs` renders both into [docs/operators](https://hypergan.github.io/HNDL/operators/). See [docs/ADDING_OPERATORS.md](https://hypergan.github.io/HNDL/ADDING_OPERATORS/) for the complete format, including the `relation=` hook for rules the shape string cannot express and the convolution and broadcasting helpers in `hndl.relations` that the built-ins use there.

Shape declarations are claims made by trusted application code. Configs only call registered names. Custom implementations still need numerical and gradient checks; a shape declaration does not prove their code correct. `hndl.testing.check_operator(registry, "my_silu")` runs the harness every built-in passes on the operator's declared `examples=` (it needs at least one): each example resolves identically in both frontends, round-trips through JSON, builds, runs forward and backward on every available device, and matches the operator's `reference=` when it declares one.

## Experiment with less boilerplate

For particle GANs and low-rank adaptation, see
the [ParticleGAN and particle-slider guide](https://hypergan.github.io/HNDL/particle-sliders/). Its CPU
example installs ParticleGAN separately and uses its public trainer and default recipe with a frozen-base
HNDL graph; the guide also describes the existing routed particle adapters.

Change `linear(64)` to `linear(128)`, resolve the same input/output constraints, and send the resulting model through your existing training and evaluation loop. Compare accuracy, loss, or inference time while keeping architecture definitions small and readable. HNDL handles the connecting dimensions; your application owns metrics, optimizers, and the search over candidates.

For inspection without building a model, use the pure resolver:

```python
from hndl import resolve

plan = resolve(
    generator_config,
    input_shape=("B", 128),
    output_shape=("B", 3, 32, 32),
)
print(plan)
```

Resolution allocates no tensors and constructs no modules. `resolve_file(...)` reads a config file; `resolve_callable(...)` captures a trusted Python function before using the same pure resolver. Save the resolved plan with your experiment to record exactly which architecture was constructed. Sequences and named branches use the same resolve-then-build workflow.

[SPEC.md](https://hypergan.github.io/HNDL/SPEC/) defines the language, the operator declaration contract, shape rules, and the PyTorch interface. [IMPLEMENTATION.md](https://hypergan.github.io/HNDL/IMPLEMENTATION/) describes what this release implements and its limits. [CHANGELOG.md](https://hypergan.github.io/HNDL/CHANGELOG/) lists releases. HNDL is [MIT licensed](https://github.com/HyperGAN/HNDL/blob/master/LICENSE).
