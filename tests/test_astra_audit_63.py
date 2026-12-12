"""Regression cases from the HNDL 0.18.0 audit."""

import pytest
import torch

from hndl import ResolvedPlan
from hndl.inference import InferenceCache
from hndl.torch import network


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
