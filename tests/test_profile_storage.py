"""Cross-check static storage estimates against the corresponding runtime objects."""

import pytest
import torch

from hndl import HNDLError, resolve
from hndl.inference import InferenceCache
from hndl.torch import build, parameter_counts


def test_profile_respects_affine_and_mixed_dtype_liveness():
    shape = {"input_shape": ("B", 16), "output_shape": ("B", 16)}
    plan = resolve('layer_norm(affine=False); cast("float64")', **shape)
    profile = plan.profile(batch_size=2)
    model = build(plan, device="cpu")
    tensor = torch.ones(2, 16)
    result = model(tensor)
    assert profile.total_parameters == sum(p.numel() for p in model.parameters()) == 0
    assert profile.nodes[-1].activation_bytes == result.nbytes == 256
    assert profile.peak_activation_bytes == result.nbytes + tensor.nbytes
    cast_ids = resolve('cast("bool")', input_dtype="int64", **shape).profile(2)
    assert cast_ids.nodes[0].activation_bytes == 32
    assert cast_ids.peak_activation_bytes == 32 * (8 + 1)


def test_profile_counts_unique_nested_and_transitive_parameters():
    shape = {"input_shape": ("B", 3, 8), "output_shape": ("B", 3, 8)}
    source = ('attention(2, name="a")\n'
              'attention(2, name="b"{first})\n'
              'attention(2, name="c"{second})')
    tied = resolve(source.format(first=', tie={"q_proj.weight": "a.k_proj.weight"}',
                                 second=', tie={"o_proj.weight": "b.q_proj.weight"}'), **shape)
    plain = resolve(source.format(first="", second=""), **shape)
    profile = tied.profile()
    actual = sum(p.numel() for p in build(tied, device="cpu").parameters())
    assert actual == profile.total_parameters == profile.active_parameters
    assert sum(node.total_parameters for node in profile.nodes) == plain.profile().total_parameters
    logical = parameter_counts(tied)
    unique = parameter_counts(tied, unique=True)
    assert sum(unique.values()) == actual
    assert logical == {node.id: node.total_parameters for node in profile.nodes}
    assert unique == {"a": logical["a"], "b": logical["b"] - 64, "c": logical["c"] - 64}
    assert plain.diff(tied).param_delta == -128


@pytest.mark.parametrize("source,ish,osh,idt", [
    ('a = linear(x, 8, name="a"); linear(a, 8, tie={"weight": "a.weight"})', ("B", 8), ("B", 8), None),
    ('a = rms_norm(x, name="a"); b = rms_norm(a, tie="a"); rms_norm(b, tie="a")', ("B", 4, 16), ("B", 4, 16), None),
    ('a = embedding(x, 32, 8, name="a"); linear(a, 32, bias=False, tie={"weight": "a.weight"})', ("B", 4), ("B", 4, 32), "int64"),
    ('a = batch_norm(x, name="a"); batch_norm(a, tie="a")', ("B", 8, 4, 4), ("B", 8, 4, 4), None),
    ('a = attention(x, 2, name="a"); attention(a, 2, name="b", tie={"q_proj.weight": "a.k_proj.weight", "v_proj.weight": "a.k_proj.weight"})', ("B", 3, 8), ("B", 3, 8), None),
    ('a = transformer_block(x, 2, ffn_kind="swiglu", norm="rms_norm", sandwich_norm=True, layer_scale=True, name="a"); transformer_block(a, 2, ffn_kind="swiglu", norm="rms_norm", sandwich_norm=True, layer_scale=True, tie={"attn.*": "a.attn.*"})', ("B", 3, 8), ("B", 3, 8), None),
    ('a = moe(x, 4, 8, top_k=2, name="a"); moe(a, 4, 8, top_k=2, tie="a")', ("B", 3, 8), ("B", 3, 8), None),
    ('a = linear(x, 8, spectral_norm=True, name="a"); linear(a, 8, spectral_norm=True, tie="a")', ("B", 8), ("B", 8), None),
])
def test_static_tie_profile_matches_meta_torch_probe(monkeypatch, source, ish, osh, idt):
    import hndl.profile as prof_mod

    kw = {"input_dtype": idt} if idt is not None else {}
    plan = resolve(source, input_shape=ish, output_shape=osh, **kw)
    static_prof = plan.profile()
    with monkeypatch.context() as patch:
        patch.setattr(prof_mod, "_try_static_tied_parameter_counts", lambda *a, **k: None)
        meta_prof = plan.profile()
    assert static_prof == meta_prof
    actual = sum(p.numel() for p in build(plan, device="cpu").parameters())
    assert static_prof.total_parameters == actual


def test_invalid_tie_falls_back_and_raises_schema_error():
    plan = resolve(
        'a = linear(x, 8, bias=False, name="a"); linear(a, 8, bias=True, name="b", tie={"bias": "a.bias"})',
        input_shape=("B", 8), output_shape=("B", 8),
    )
    with pytest.raises(HNDLError, match="E_SCHEMA"):
        plan.profile()


@pytest.mark.parametrize("meta_source_available", [True, False])
def test_build_budget_counts_shared_storage_once(monkeypatch, meta_source_available):
    import hndl.torch as backend

    construct = backend.construct
    if not meta_source_available:
        def require_real_source(spec, node, device, *args, **kwargs):
            if device == "meta" and node.id == "a":
                raise RuntimeError("source requires real storage")
            return construct(spec, node, device, *args, **kwargs)

        monkeypatch.setattr(backend, "construct", require_real_source)
    plan = resolve('linear(8, name="a"); linear(8, name="b", tie={"weight": "a.weight"}); '
                   'linear(8, tie={"weight": "b.weight"})',
                   input_shape=("B", 8), output_shape=("B", 8))
    expected = (64 + 3 * 8) * 4
    model = build(plan, device="cpu", limits={"max_state_bytes": expected})
    assert model.build_receipt["state_bytes"] == sum(p.nbytes for p in model.parameters()) == expected
    with pytest.raises(HNDLError, match="max_state_bytes"):
        build(plan, device="cpu", limits={"max_state_bytes": expected - 1})


@pytest.mark.parametrize(("source", "dtype", "absorbed"), [
    ("attention(4, causal=True, kv_heads=2, window_size=3)", "float32", False),
    ("transformer_block(4, causal=True, window_size=3)", "float32", False),
    ("attention(4, causal=True, window_size=32)", "float32", False),
    ("latent_attention(4, kv_lora_rank=8, qk_nope_head_dim=4, qk_rope_head_dim=4)",
     "float32", False),
    ("latent_attention(4, kv_lora_rank=8, qk_nope_head_dim=4, qk_rope_head_dim=4)",
     "float32", True),
    ("mamba2(d_model=16, d_state=4, heads=4, head_dim=8)", "bfloat16", False),
    ("mamba3(d_model=16, d_state=4, heads=4, head_dim=8, mimo_rank=2, rotary_state=True)", "bfloat16", False),
    ("mamba3(d_model=16, d_state=4, heads=4, head_dim=8, mimo_rank=1, rotary_state=False)", "float32", False),
    ("gated_delta_attention(4, head_dim=4)", "bfloat16", False),
    ('gated_delta_attention(4, head_dim=4, rule="dplr", conv_size=0)', "bfloat16", False),
    ('gated_delta_attention(4, head_dim=4, rule="dplr", conv_size=4)', "float32", False),
])
def test_profile_cache_estimate_matches_session(source, dtype, absorbed):
    plan = resolve(source, input_shape=("B", 8, 16), output_shape=("B", 8, 16), dtype=dtype)
    model = build(plan, device="cpu").eval()
    profile = plan.profile(2, cache_capacity=12, absorbed_mla={"n0"} if absorbed else False)
    cache = InferenceCache(max_seq_len=12)
    with torch.no_grad():
        if absorbed:
            with model.allow_state_mutation():
                model[0].absorb_weights()
            assert plan.profile(2, cache_capacity=12, absorbed_mla=True) == profile
        model(torch.ones(2, 1, 16, dtype=getattr(torch, dtype)), cache=cache)
    assert profile.kv_cache_bytes == cache.allocated_bytes
    assert profile.cache_capacity == 12
    assert profile.absorbed_mla_nodes == (("n0",) if absorbed else ())


def test_profile_rejects_invalid_cache_assumptions():
    plan = resolve("latent_attention(2, kv_lora_rank=4, bias=True)",
                   input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    with pytest.raises(ValueError, match="bias=False"):
        plan.profile(absorbed_mla=True)
    with pytest.raises(ValueError, match="latent_attention nodes"):
        plan.profile(absorbed_mla=["unknown"])
    for capacity in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="cache_capacity"):
            plan.profile(cache_capacity=capacity)
