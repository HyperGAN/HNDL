"""Regression cases from the HNDL 0.18.0 audit."""

import copy

import pytest
import torch

from hndl import HNDLError, ResolvedPlan
from hndl.inference import InferenceCache
from hndl.torch import load_matched_state_dict, network


def net(source, shape=("B", 4), **kwargs):
    return network(source, input_shape=shape, output_shape=shape, device="cpu", **kwargs)


def standalone(model):
    namespace = {}
    exec(model.plan.to_python_source(), namespace)
    exported = namespace["Model"]()
    exported.load_state_dict(model.state_dict(), strict=True)
    return exported.train(model.training)


@torch.no_grad()
def test_sparse_dispatch_does_not_reuse_another_rows_attention():
    model = net("""
def expert(h):
    return attention(h, 1, bias=False)
def cell(h):
    return moe(expert, h, experts=2, top_k=1, name="mix")
loop(cell, x, steps=2, name="core", kv_mode="reuse_first")
""", ("B", 2, 2)).eval()
    mix = model["core"].body["mix"]
    mix.router.weight.copy_(torch.tensor([[1., 0.], [-1., 0.]]))
    for expert in mix.experts:
        attn = expert[0]
        for proj in (attn.q_proj, attn.k_proj, attn.v_proj):
            proj.weight.copy_(torch.eye(2))
        attn.o_proj.weight.copy_(-torch.eye(2))
    for run in (model, model.prepare(), standalone(model)):
        for values in ([1., -3.], [1., -5.], [1.], [1., 2., -3.]):
            x = torch.zeros(len(values), 2, 2)
            x[:, :, 0] = torch.tensor(values)[:, None]
            torch.testing.assert_close(run(x), x)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graphs")
@torch.no_grad()
def test_ark_graph_replay_tracks_the_routing_policy():
    shape = ("B", 20, 32)
    model = network("ark_attention(4, kv_heads=2, lora_rank=8, chunk_size=16)",
                    input_shape=shape, output_shape=shape, device="cuda", initialization_seed=11).eval()
    x = torch.randn(2, 20, 32, device="cuda")
    fast = model.prepare(backend="cuda_graph")
    for mode, options in [("all_kv", {}), ("all_recurrent", {}), ("periodic", {"period": 2}),
                          ("periodic", {"period": 3}), ("periodic", {"ratio": 0.25}),
                          ("periodic", {"ratio": 0.5})]:
        model[0].configure_routing(mode, **options)
        torch.testing.assert_close(fast(x), model(x))


@pytest.mark.parametrize("checkpoint,mode,steps", [
    (["core"], "per_iteration", 4), (True, "reuse_first", None), (["core"], "reuse_first", 3)
])
@pytest.mark.parametrize("prepared", [False, True])
def test_checkpoint_gradients_match_uncheckpointed_loop(checkpoint, mode, steps, prepared):
    source = f"""
def cell(h):
    return attention(h, 2, causal=True)
loop(cell, x, steps=2, name="core", kv_mode="{mode}")
"""
    shape = ("B", 4, 8)
    reference = net(source, shape)
    model = net(source, shape, checkpoint=checkpoint)
    model.load_state_dict(reference.state_dict())
    run = model.prepare() if prepared else model
    for _ in range(2):
        x = torch.randn(2, 4, 8, requires_grad=True)
        y = reference(x, loop_steps=steps)
        actual = run(x, loop_steps=steps)
        torch.testing.assert_close(actual, y)
        grads = torch.autograd.grad(actual.square().sum(), (x, *model.parameters()))
        expected = torch.autograd.grad(y.square().sum(), (x, *reference.parameters()))
        torch.testing.assert_close(grads, expected)


def test_nested_loop_paths_preserve_steps_and_traces():
    model = net("""
def double_it(h):
    return add(h, h)
def outer(h):
    return loop(double_it, h, steps=2)
loop(outer, x, steps=3)
""")
    x = torch.ones(1, 4)
    for run in (model, model.prepare(), standalone(model)):
        torch.testing.assert_close(run(x), 64 * x)
        torch.testing.assert_close(run(x, loop_steps={}), 64 * x)
        torch.testing.assert_close(run(x, loop_steps={"n0": 2, "n0/n0": 1}), 4 * x)
    for run in (model, model.prepare()):
        trace = {}
        torch.testing.assert_close(run(x, loop_trace=trace), 64 * x)
        assert {key: len(states) for key, states in trace.items()} == {"n0": 3, "n0/n0": 2}
    assert model.plan.profile().forward_flops == 24
    assert model.plan.profile(loop_steps={"n0/n0": 1}).forward_flops == 12


@torch.no_grad()
def test_nested_loop_cache_binds_every_step_count():
    model = net("""
def inner(h):
    return attention(h, 2, causal=True)
def outer(h):
    return loop(inner, h, steps=2)
loop(outer, x, steps=3)
""", ("B", 4, 8)).eval()
    cache = InferenceCache(max_seq_len=8)
    x = torch.randn(1, 1, 8)
    model(x, cache=cache)
    model(x, cache=cache, loop_steps={"n0": 3, "n0/n0": 2})
    assert cache.allocated_bytes == model.plan.profile(cache_capacity=8).kv_cache_bytes
    for path in ("n0", "n0/n0"):
        with pytest.raises(HNDLError, match="loop_steps changed"):
            model(x, cache=cache, loop_steps={path: 1})


def test_ambiguous_short_overrides_require_paths():
    model = net("""
def double_it(h):
    return add(h, h)
def outer(h):
    return loop(double_it, h, steps=2, name="inner")
a = loop(outer, x, steps=1, name="left")
loop(outer, a, steps=1, name="right")
""")
    overrides = {"left/inner": 2, "right/inner": 1}
    x = torch.ones(1, 4)
    for run, error in [(model, HNDLError), (standalone(model), ValueError)]:
        torch.testing.assert_close(run(x, loop_steps=overrides), x * 8)
        with pytest.raises(error, match="ambiguous"):
            run(x, loop_steps={"inner": 1})
    assert model.plan.profile(loop_steps=overrides).forward_flops == 12


def test_standalone_keeps_inputs_distinct_from_node_outputs():
    shape = ("B", 4)
    model = network("h = relu(a)\nadd(h, t_n0_out)",
                    input_shape={"a": shape, "t_n0_out": shape}, output_shape=shape, device="cpu")
    a = torch.ones(1, 4)
    torch.testing.assert_close(standalone(model)(a, 3 * a), model(a, 3 * a))


@pytest.mark.parametrize("batch", ["B", 2])
@pytest.mark.parametrize("use_step", [False, True])
def test_loop_rebinds_batch_after_concat(batch, use_step):
    signature = "h, step" if use_step else "h"
    body = "broadcast_add(h, step)" if use_step else "add(h, h)"
    options = ', step_input="step", step_dtype="compute"' if use_step else ""
    model = net(f"""
def cell({signature}):
    return {body}
pair = concat(x, x, axis=0)
pair = loop(cell, pair, steps=2{options})
a, b = chunk(pair, 2, dim=0)
add(a, b)
""", (batch, 4))
    plan = ResolvedPlan.from_json(model.plan.to_json())
    assert plan.to_json() == model.plan.to_json()
    x = torch.ones(2, 4)
    torch.testing.assert_close(model(x), (4 if use_step else 8) * x)
    assert plan.profile(batch_size=2)["n1"].forward_flops == 2 * 4 * 4


@pytest.mark.parametrize("ops", [
    ["attention(2, causal=True)"],
    ["latent_attention(2, kv_lora_rank=4, causal=True)"],
    ["mamba2(8, d_state=4, heads=2, head_dim=8)"],
    ["attention(2, causal=True)", "latent_attention(2, kv_lora_rank=4, causal=True)",
     "mamba2(8, d_state=4, heads=2, head_dim=8)"],
])
@pytest.mark.parametrize("mode", ["reuse_first", "per_iteration"])
@torch.no_grad()
def test_loop_profile_matches_live_decoder_state(ops, mode):
    lines = ["def cell(h):"]
    for i, op in enumerate(ops):
        arg = "h" if i == 0 else f"y{i-1}"
        lines.append(f"    y{i} = {op.replace('(', '(' + arg + ', ', 1)}")
    lines.extend([f"    return add(h, y{i})", f'loop(cell, x, steps=3, kv_mode="{mode}")'])
    model = net("\n".join(lines), ("B", 4, 8)).eval()
    for steps in (1, 3):
        cache = InferenceCache(max_seq_len=8)
        model(torch.randn(1, 1, 8), cache=cache, loop_steps=steps)
        profile = model.plan.profile(batch_size=1, cache_capacity=8, loop_steps=steps)
        assert profile.kv_cache_bytes == cache.allocated_bytes


@pytest.mark.parametrize("target_grid", [(1, 6), (3, 2), (2, 3)])
def test_position_index_is_derived_from_target_grid(target_grid):
    def grid(shape):
        return net(f"attention(2, relative_position_bias=True, spatial_shape={shape}, name='attn')",
                   ("B", 6, 8)).eval()

    source = grid((2, 3))
    target = grid(target_grid)
    expected = target[0].relative_position_index.clone()
    original_table = target[0].relative_position_bias_table.detach().clone()
    with torch.no_grad():
        source[0].relative_position_bias_table.fill_(2)
        source[0].relative_position_index.zero_()
    receipt = load_matched_state_dict(target, source.state_dict(), source_plan=source.plan,
                                      source_buffers=dict(source.named_buffers()))
    assert "nodes.n_attn.relative_position_index" not in receipt.buffers_loaded
    torch.testing.assert_close(target[0].relative_position_index, expected)
    if target_grid == (2, 3):
        torch.testing.assert_close(target[0].relative_position_bias_table, source[0].relative_position_bias_table)
    else:
        assert not receipt.matched
        torch.testing.assert_close(target[0].relative_position_bias_table, original_table)
    assert target(torch.ones(1, 6, 8)).isfinite().all()


def test_tied_batch_norm_survives_dtype_round_trip():
    model = net('batch_norm(name="a")\nbatch_norm(name="b", tie="a")')
    exported = standalone(model)
    prepared = model.prepare()
    for dtype in (torch.float64, torch.float32):
        x = torch.randn(3, 4, dtype=dtype)
        for run in (model, exported):
            run.to(dtype=dtype)
            a, b = run.nodes.values()
            for name in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
                assert getattr(a, name) is getattr(b, name)
        torch.testing.assert_close(prepared(x), exported(x))
        torch.testing.assert_close(model[0].running_mean, exported.nodes["n_a"].running_mean)
        torch.testing.assert_close(model[0].running_var, exported.nodes["n_a"].running_var)


@torch.no_grad()
def test_deepcopy_after_cached_inference_uses_independent_state():
    model = net("attention(2, causal=True)", ("B", 4, 8)).eval()
    cache = InferenceCache(max_seq_len=8)
    x = torch.randn(2, 1, 8)
    expected = model(x, cache=cache)
    cache.reset()
    rng = torch.get_rng_state()
    clone = copy.deepcopy(model)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(a.data_ptr() != b.data_ptr() for a, b in zip(model.parameters(), clone.parameters()))
    new_cache = InferenceCache(max_seq_len=8)
    torch.testing.assert_close(clone(x, cache=new_cache), expected)
    torch.testing.assert_close(model(x, cache=cache), expected)
    torch.testing.assert_close(clone(x, cache=new_cache), model(x, cache=cache))
    assert clone._stream_executor is not model._stream_executor


@pytest.mark.parametrize("source", [
    "constant()", "constant(2, 3, 4, 5)", "batch_norm()", "instance_norm()",
    "def expert(h):\n    return relu(h)\nmoe(expert, x, experts=2, top_k=2)",
])
def test_rank_five_plan_round_trip_and_execution(source):
    shape = ("B", 2, 3, 4, 5)
    x = torch.randn(2, *shape[1:])
    model = net(source, shape).eval()
    restored = ResolvedPlan.from_json(model.plan.to_json())
    assert restored.to_json() == model.plan.to_json()
    assert restored.profile().total_parameters == sum(p.numel() for p in model.parameters())
    if "norm" in source:
        assert "Norm3d" in repr(model[0])
    expected = model(x)
    assert expected.shape == x.shape
    if "moe" in source:
        torch.testing.assert_close(expected, x.relu())
    torch.testing.assert_close(standalone(model)(x), expected)


@pytest.mark.parametrize("spatial", [(1,), (1, 1), (1, 1, 1)])
@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("affine", [True, False])
def test_single_position_instance_norm(spatial, training, affine):
    model = net(f"instance_norm(affine={affine})", ("B", 2, *spatial)).train(training)
    if affine:
        with torch.no_grad():
            model[0].bias.fill_(3)
    for run in (model, standalone(model)):
        x = torch.randn(2, 2, *spatial, requires_grad=True)
        y = run(x)
        torch.testing.assert_close(y, torch.full_like(x, 3 if affine else 0))
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.zeros_like(x))
        if affine:
            norm = next(iter(run.nodes.values()))
            torch.testing.assert_close(norm.weight.grad, torch.zeros(2))
            torch.testing.assert_close(norm.bias.grad, torch.full((2,), 2.))


@pytest.mark.parametrize("training", [True, False])
def test_single_position_adaptive_norm(training):
    shape = ("B", 2, 1, 1)
    model = network("adaptive_norm(x, p)", input_shape={"x": shape, "p": ("B", 4)},
                    output_shape=shape, device="cpu").train(training)
    for run in (model, standalone(model)):
        x = torch.randn(2, 2, 1, 1, requires_grad=True)
        p = torch.randn(2, 4, requires_grad=True)
        y = run(x, p)
        torch.testing.assert_close(y, p[:, 2:, None, None])
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.zeros_like(x))
        torch.testing.assert_close(p.grad, torch.tensor([[0., 0., 1., 1.]]).expand(2, 4))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[
    pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
])])
def test_blur_reference_does_not_overflow(device):
    from hndl.operators.pixel_shuffle import _reference

    model = network("pixel_shuffle(2, blur=True)", input_shape=("B", 4, 2, 2),
                    output_shape=("B", 1, 4, 4), device=device, dtype="float16")
    for tile in ([20000.] * 4, [65504., 65504., -65504., -65504.]):
        x = torch.tensor(tile, device=device, dtype=torch.float16).reshape(1, 4, 1, 1).expand(1, 4, 2, 2)
        expected = _reference(model[0])(x.float()).half()
        torch.testing.assert_close(_reference(model[0])(x), expected)
        torch.testing.assert_close(model(x), expected)
