"""Tests for ``ngram_hash`` (causal deterministic multi-head suffix N-gram hashing)."""

import pytest
import torch

from hndl import HNDLError, Registry, ResolvedPlan, resolve, resolve_callable
from hndl.operators.ngram_hash import NgramHash
from hndl.testing import available_devices
from hndl.torch import InferenceCache, build, network

DEVICES = available_devices()


def _py_reference(ids: torch.Tensor, primes: torch.Tensor, buckets: int, pad_id: int, mode: str):
    b, t = ids.shape
    heads, n = primes.shape
    outs = []
    for h in range(heads):
        out = torch.empty((b, t), dtype=torch.int64, device=ids.device)
        for bi in range(b):
            for ti in range(t):
                if mode == "poly":
                    acc = 0
                    for k in range(n):
                        tok = int(ids[bi, ti - k].item()) if ti - k >= 0 else pad_id
                        acc += tok * int(primes[h, k].item())
                else:
                    tok0 = int(ids[bi, ti].item())
                    acc = tok0 * int(primes[h, 0].item())
                    for k in range(1, n):
                        tok = int(ids[bi, ti - k].item()) if ti - k >= 0 else pad_id
                        acc ^= tok * int(primes[h, k].item())
                out[bi, ti] = acc % buckets
        outs.append(out)
    return tuple(outs)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["xor", "poly"])
@pytest.mark.parametrize("ngram", [2, 3, 4])
@pytest.mark.parametrize("heads", [1, 2, 4])
def test_ngram_hash_exact_parity_and_invariants(device, mode, ngram, heads):
    buckets = 97
    pad_id = 5
    layer = NgramHash(ngram=ngram, buckets=buckets, heads=heads, pad_id=pad_id, mode=mode).to(device)
    assert sum(p.numel() for p in layer.parameters()) == 0
    assert layer.state_dict() == {}
    assert tuple(layer.primes.shape) == (heads, ngram)
    assert layer.primes.dtype == torch.int64
    # All primes across (head, offset) must be strictly distinct odd integers > 2.
    flat = layer.primes.cpu().tolist()
    all_primes = [p for row in flat for p in row]
    assert len(set(all_primes)) == heads * ngram
    assert all(p > 2 and p % 2 == 1 for p in all_primes)

    ids = torch.randint(0, 500, (2, 7), device=device, dtype=torch.int64)
    outs = layer(ids)
    assert isinstance(outs, tuple) and len(outs) == heads
    expected = _py_reference(ids, layer.primes, buckets, pad_id, mode)
    for actual, exp in zip(outs, expected):
        assert actual.dtype == torch.int64
        assert actual.is_contiguous()
        assert actual.shape == (2, 7)
        assert (actual >= 0).all() and (actual < buckets).all()
        assert torch.equal(actual, exp)


def test_ngram_hash_order_sensitivity_and_negative_ids(device):
    layer_xor = NgramHash(ngram=2, buckets=1009, heads=2, pad_id=-1, mode="xor").to(device)
    layer_poly = NgramHash(ngram=2, buckets=1009, heads=2, pad_id=-1, mode="poly").to(device)
    ab = torch.tensor([[11, 23]], dtype=torch.int64, device=device)
    ba = torch.tensor([[23, 11]], dtype=torch.int64, device=device)
    for layer in (layer_xor, layer_poly):
        out_ab = layer(ab)
        out_ba = layer(ba)
        # Position 1 compares bigram (23, 11) vs (11, 23): order must change the hash.
        assert out_ab[0][0, 1].item() != out_ba[0][0, 1].item()
        # Different heads must produce different hashes for non-zero bigrams.
        assert out_ab[0][0, 1].item() != out_ab[1][0, 1].item()
        # Negative pad_id and negative token IDs still stay in [0, buckets).
        neg = torch.tensor([[-7, -3, 4]], dtype=torch.int64, device=device)
        for out in layer(neg):
            assert (out >= 0).all() and (out < 1009).all()


def test_single_head_returns_one_tuple_and_clears_current():
    plan = resolve("h, = ngram_hash(2, 32)\nembedding(h, 32, 8)", input_shape=("B", 6),
                   output_shape=("B", 6, 8), input_dtype="int64")
    assert plan.nodes[0].outputs == ("out0",)
    assert plan.nodes[0].output_shapes == {"out0": ("B", 6)}
    with pytest.raises(HNDLError, match="E_CURRENT"):
        resolve("ngram_hash(2, 32)\nembedding(32, 8)", input_shape=("B", 6),
                output_shape=("B", 6, 8), input_dtype="int64")


def test_bidirectional_length_inference_and_round_trip():
    registry = Registry.builtins()
    source = (
        "h0, h1 = ngram_hash(3, 64, heads=2, pad_id=7, mode='poly')\n"
        "e0 = embedding(h0, 64, 4)\n"
        "e1 = embedding(h1, 64, 4)\n"
        "concat(e0, e1, axis=2)"
    )
    plan = resolve(source, input_shape=("B", 9), output_shape=("B", 9, 8),
                   input_dtype="int64", registry=registry)
    assert plan.nodes[0].output_shapes == {"out0": ("B", 9), "out1": ("B", 9)}
    restored = ResolvedPlan.from_json(plan.to_json(), registry=registry)
    assert restored.semantic_digest == plan.semantic_digest

    def author(x):
        h0, h1 = registry.ops.ngram_hash(x, 3, 64, heads=2, pad_id=7, mode="poly", name="n0")
        e0 = registry.ops.embedding(h0, 64, 4, name="n1")
        e1 = registry.ops.embedding(h1, 64, 4, name="n2")
        return registry.ops.concat(e0, e1, axis=2, name="n3")

    native = resolve_callable(author, input_shape=("B", 9), output_shape=("B", 9, 8),
                              input_dtype="int64", registry=registry)
    assert native.semantic_digest == plan.semantic_digest


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ngram", [2, 3, 4])
@pytest.mark.parametrize("mode", ["xor", "poly"])
@pytest.mark.parametrize("parts", [(1,) * 10, (4, 1, 2, 3), (2, 8)])
def test_ngram_hash_inference_cache_bit_identical(device, ngram, mode, parts):
    source = (
        f"h0, h1 = ngram_hash({ngram}, 131, heads=2, pad_id=3, mode='{mode}', name='nh')\n"
        "e0 = embedding(h0, 131, 8)\n"
        "e1 = embedding(h1, 131, 8)\n"
        "concat(e0, e1, axis=2)"
    )
    model = network(source, input_shape=("B", 10), output_shape=("B", 10, 16),
                    input_dtype="int64", device=device, initialization_seed=9).eval()
    ids = torch.randint(0, 200, (2, 10), device=device, dtype=torch.int64)
    with torch.no_grad():
        full_hashes = model["nh"](ids)
        full_out = model(ids)

        # Direct module cache bit-identity
        mod_cache = InferenceCache(max_seq_len=10)
        chunk_hashes = []
        offset = 0
        for count in parts:
            chunk_hashes.append(model["nh"](ids[:, offset : offset + count], cache=mod_cache, node_id="nh"))
            offset += count
        for head_idx in range(2):
            cat_h = torch.cat([ch[head_idx] for ch in chunk_hashes], dim=1)
            assert torch.equal(cat_h, full_hashes[head_idx])
        assert mod_cache.position("nh") == 10
        assert mod_cache.allocated_bytes == 2 * (ngram - 1) * 8

        # Whole-graph streaming cache parity + profile.kv_cache_bytes match
        graph_cache = InferenceCache(max_seq_len=10)
        chunks_out = []
        offset = 0
        for count in parts:
            chunks_out.append(model(ids[:, offset : offset + count], cache=graph_cache))
            offset += count
        streamed = torch.cat(chunks_out, dim=1)
        assert torch.equal(streamed, full_out)
        prof = model.plan.profile(batch_size=2, cache_capacity=10)
        assert prof.kv_cache_bytes == graph_cache.allocated_bytes == 2 * (ngram - 1) * 8
        assert prof["nh"].total_parameters == 0
        assert prof["nh"].forward_flops == 2 * 2 * 2 * 10 * ngram


@pytest.mark.parametrize("device", DEVICES)
def test_ngram_hash_prepare_export_compile_and_standalone(device):
    source = (
        "h0, h1 = ngram_hash(3, 64, heads=2, pad_id=1, mode='xor')\n"
        "e0 = embedding(h0, 64, 8)\n"
        "e1 = embedding(h1, 64, 8)\n"
        "concat(e0, e1, axis=2)"
    )
    plan = resolve(source, input_shape=("B", 8), output_shape=("B", 8, 16), input_dtype="int64")
    model = build(plan, device=device, initialization_seed=5).eval()
    ids = torch.randint(0, 100, (2, 8), device=device, dtype=torch.int64)

    with torch.no_grad():
        expected = model(ids)
        fast = model.prepare()
        torch.testing.assert_close(fast(ids), expected)

        exported = model.prepare_for_export(ids)
        torch.testing.assert_close(exported(ids), expected)

        ns = {}
        exec(plan.to_python_source(), ns)
        standalone = ns["Model"]().to(device).eval()
        standalone.load_state_dict(model.state_dict())
        torch.testing.assert_close(standalone(ids), expected)

        compiled = torch.compile(model["n0"], fullgraph=True)
        c0, c1 = compiled(ids)
        r0, r1 = model["n0"](ids)
        assert torch.equal(c0, r0) and torch.equal(c1, r1)


@pytest.mark.parametrize("source,code", [
    ("h, = ngram_hash(1, 32)\nembedding(h, 32, 4)", "E_ARGUMENT"),
    ("h, = ngram_hash(17, 32)\nembedding(h, 32, 4)", "E_ARGUMENT"),
    ("h, = ngram_hash(2, 1)\nembedding(h, 2, 4)", "E_ARGUMENT"),
    ("h, = ngram_hash(2, 32, heads=0)\nembedding(h, 32, 4)", "E_ARGUMENT"),
    ("h, = ngram_hash(2, 32, heads=33)\nembedding(h, 32, 4)", "E_ARGUMENT"),
    ("h, = ngram_hash(2, 32, mode='crc')\nembedding(h, 32, 4)", "E_ARGUMENT"),
    ("h0, h1, h2 = ngram_hash(2, 32, heads=2)\nembedding(h0, 32, 4)", "E_OUTPUT_ARITY"),
])
def test_ngram_hash_invalid_arguments(source, code):
    with pytest.raises(HNDLError, match=code):
        resolve(source, input_shape=("B", 6), output_shape=("B", 6, 4), input_dtype="int64")


def test_ngram_hash_dtype_and_rank_rejection():
    with pytest.raises(HNDLError, match="E_DTYPE"):
        resolve("h, = ngram_hash(2, 32)\nembedding(h, 32, 4)",
                input_shape=("B", 6), output_shape=("B", 6, 4))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("h, = ngram_hash(2, 32)\nint_remap(h, 32, 32)",
                input_shape=("B", 4, 3), output_shape=("B", 4, 3), input_dtype="int64")
    mod = NgramHash(ngram=2, buckets=16, heads=1)
    with pytest.raises(HNDLError, match="E_RUNTIME"):
        mod(torch.zeros(2, 4, dtype=torch.int32))
    with pytest.raises(HNDLError, match="E_RUNTIME"):
        mod(torch.zeros(2, 4, 1, dtype=torch.int64))
