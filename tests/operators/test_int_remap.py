"""Tests for ``int_remap`` (deterministic integer vocabulary remapping)."""

import pytest
import torch

from hndl import HNDLError, resolve
from hndl.operators.int_remap import IntRemap
from hndl.testing import available_devices
from hndl.torch import InferenceCache, build, load_matched_state_dict

DEVICES = available_devices()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [("B", 8), ("B", 4, 5), ("B", 2, 3, 4)])
def test_int_remap_default_table_across_ranks(device, shape):
    plan = resolve("int_remap(50, 17)", input_shape=shape, output_shape=shape, input_dtype="int64")
    model = build(plan, device=device)
    layer = model["n0"]
    assert isinstance(layer, IntRemap)
    assert sum(p.numel() for p in layer.parameters()) == 0
    assert "table" in layer.state_dict()
    assert layer.table.dtype == torch.int64 and tuple(layer.table.shape) == (50,)

    ids = torch.randint(0, 50, (2, *shape[1:]), device=device, dtype=torch.int64)
    out = model(ids)
    assert out.dtype == torch.int64
    assert out.shape == ids.shape
    assert torch.equal(out, ids % 17)
    assert (out >= 0).all() and (out < 17).all()


@pytest.mark.parametrize("device", DEVICES)
def test_int_remap_set_table_and_state_dict_round_trip(device):
    plan = resolve("int_remap(12, 5, name='remap')\nembedding(5, 4)",
                   input_shape=("B", 6), output_shape=("B", 6, 4), input_dtype="int64")
    model = build(plan, device=device, initialization_seed=3)
    custom = [4, 4, 0, 1, 2, 3, 0, 0, 2, 1, 4, 3]
    buf_ptr = model["remap"].table.data_ptr()
    with model.allow_state_mutation():
        model["remap"].set_table(custom)
    assert model["remap"].table.data_ptr() == buf_ptr

    ids = torch.tensor([[0, 1, 2, 5, 10, 11]], dtype=torch.int64, device=device)
    remapped = model["remap"](ids)
    expected = torch.tensor([[4, 4, 0, 3, 4, 3]], dtype=torch.int64, device=device)
    assert torch.equal(remapped, expected)

    # Also test tensor input to set_table and state_dict transfer
    rebuilt = build(plan, device=device, initialization_seed=7)
    rebuilt.load_state_dict(model.state_dict())
    assert torch.equal(rebuilt["remap"].table, model["remap"].table)
    with torch.no_grad():
        torch.testing.assert_close(rebuilt(ids), model(ids))


def test_int_remap_set_table_validation():
    layer = IntRemap(8, 4)
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        layer.set_table([0, 1, 2])  # wrong length
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        layer.set_table(torch.zeros((2, 4), dtype=torch.int64))  # not 1D
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        layer.set_table(torch.zeros(8, dtype=torch.float32))  # float
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        layer.set_table(torch.zeros(8, dtype=torch.bool))  # bool
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        layer.set_table([0, 1, 2, 3, 4, 0, 0, 0])  # >= target_size
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        layer.set_table([-1, 0, 0, 0, 0, 0, 0, 0])  # < 0
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        layer.set_table([True, 0, 0, 0, 0, 0, 0, 0])  # bool in list


@pytest.mark.parametrize("device", DEVICES)
def test_int_remap_out_of_range_rejected_cleanly(device):
    layer = IntRemap(10, 4).to(device)
    if str(device).startswith("cuda"):
        # Default CUDA forward avoids host-stalling bounds syncs; opt-in check
        # rejects out-of-range IDs cleanly without CUDA assert poison.
        layer.configure_bounds_check(True)
    for bad in (
        torch.tensor([[0, 10]], dtype=torch.int64, device=device),
        torch.tensor([[-1, 2]], dtype=torch.int64, device=device),
    ):
        with pytest.raises(HNDLError, match="E_RUNTIME.*outside"):
            layer(bad)
    # Device remains healthy after rejected out-of-range call (no CUDA assert poison).
    ok = layer(torch.tensor([[0, 9]], dtype=torch.int64, device=device))
    assert torch.equal(ok, torch.tensor([[0, 1]], dtype=torch.int64, device=device))


def test_int_remap_matching_and_profile():
    src_plan = resolve("int_remap(20, 8, name='r')\nembedding(8, 6)",
                       input_shape=("B", 4), output_shape=("B", 4, 6), input_dtype="int64")
    dst_same = resolve("int_remap(20, 8, name='r')\nembedding(8, 6)\nlinear(6)",
                       input_shape=("B", 4), output_shape=("B", 4, 6), input_dtype="int64")
    dst_diff = resolve("int_remap(20, 10, name='r')\nembedding(10, 6)",
                       input_shape=("B", 4), output_shape=("B", 4, 6), input_dtype="int64")

    src = build(src_plan, device="cpu", initialization_seed=1)
    custom = torch.arange(20, dtype=torch.int64).flip(0) % 8
    with src.allow_state_mutation():
        src["r"].set_table(custom)

    target_same = build(dst_same, device="cpu", initialization_seed=2)
    load_matched_state_dict(target_same, src.state_dict(), source_plan=src_plan)
    assert torch.equal(target_same["r"].table, custom)

    target_diff = build(dst_diff, device="cpu", initialization_seed=2)
    orig = target_diff["r"].table.clone()
    load_matched_state_dict(target_diff, src.state_dict(), source_plan=src_plan)
    assert torch.equal(target_diff["r"].table, orig)

    prof = src_plan.profile(batch_size=3)
    assert prof["r"].total_parameters == 0
    assert prof["r"].forward_flops == 3 * 4
    assert prof["r"].kv_cache_bytes == 0


@pytest.mark.parametrize("device", DEVICES)
def test_int_remap_streaming_prepare_export_compile_standalone(device):
    source = (
        "c = int_remap(x, 32, 16, name='remap')\n"
        "h0, h1 = ngram_hash(c, 2, 29, heads=2)\n"
        "e0 = embedding(h0, 29, 8)\n"
        "e1 = embedding(h1, 29, 8)\n"
        "concat(e0, e1, axis=2)"
    )
    plan = resolve(source, input_shape=("B", 8), output_shape=("B", 8, 16), input_dtype="int64")
    model = build(plan, device=device, initialization_seed=4).eval()
    custom = [(i * 7 + 3) % 16 for i in range(32)]
    with model.allow_state_mutation():
        model["remap"].set_table(custom)
    ids = torch.randint(0, 32, (2, 8), device=device, dtype=torch.int64)

    with torch.no_grad():
        expected = model(ids)
        cache = InferenceCache(max_seq_len=8)
        streamed = torch.cat([model(part, cache=cache) for part in ids.split((3, 1, 2, 2), dim=1)], dim=1)
        assert torch.equal(streamed, expected)

        fast = model.prepare()
        torch.testing.assert_close(fast(ids), expected)

        exported = model.prepare_for_export(ids)
        torch.testing.assert_close(exported(ids), expected)

        ns = {}
        exec(plan.to_python_source(), ns)
        standalone = ns["Model"]().to(device).eval()
        standalone.load_state_dict(model.state_dict())
        torch.testing.assert_close(standalone(ids), expected)

        compiled = torch.compile(model["remap"], fullgraph=True)
        assert torch.equal(compiled(ids), model["remap"](ids))


@pytest.mark.parametrize("source,input_shape,output_shape,input_dtype,code", [
    ("int_remap(0, 4)", ("B", 4), ("B", 4), "int64", "E_ARGUMENT"),
    ("int_remap(4, 0)", ("B", 4), ("B", 4), "int64", "E_ARGUMENT"),
    ("int_remap(8, 4)", ("B", 4), ("B", 4), "float32", "E_DTYPE"),
    ("int_remap(8, 4)", ("B", 2, 2, 2, 2), ("B", 2, 2, 2, 2), "int64", "E_CONSTRAINT"),
])
def test_int_remap_error_codes(source, input_shape, output_shape, input_dtype, code):
    with pytest.raises(HNDLError, match=code):
        resolve(source, input_shape=input_shape, output_shape=output_shape, input_dtype=input_dtype)
