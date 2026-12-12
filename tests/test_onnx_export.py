"""Tests for `hndl.deployment.export_program` and `hndl.deployment.export_onnx` (Opset 20)."""

from __future__ import annotations

import builtins
import hashlib
import subprocess
import sys

import pytest
import torch

from hndl import HNDLError, prepare_for_export
from hndl.deployment import OnnxArtifact, export_onnx, export_program
from hndl.torch import network

try:
    import onnx  # noqa: F401
    import onnxruntime as ort
    import onnxscript  # noqa: F401

    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False
    ort = None


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_import_hndl_and_deployment_stay_torch_free():
    script = (
        "import sys\n"
        "import hndl\n"
        "import hndl.deployment\n"
        "assert 'prepare_for_export' in hndl.__all__\n"
        "assert 'export_onnx' in hndl.deployment.__all__\n"
        "assert 'export_program' in hndl.deployment.__all__\n"
        "assert 'OnnxArtifact' in hndl.deployment.__all__\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'onnx' not in sys.modules\n"
    )
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_export_program_static_and_dynamic_b1_auto_expand():
    model = network(
        "h = linear(z, 16, equalized=True)\nh = gelu(h)\nout = linear(h, 6)",
        input_shape={"z": ("B", 8)},
        output_shape=("B", 6),
        device="cpu",
        initialization_seed=4,
    ).eval()
    # Passing B=1 with dynamic_batch=True must auto-expand to B=2 during tracing,
    # avoiding 0/1 specialization and succeeding on B=1, B=2, B=4!
    z1 = torch.randn(1, 8)
    ep_dyn = export_program(model, (z1,), dynamic_batch=True)
    for bs in (1, 2, 4):
        zt = torch.randn(bs, 8)
        with torch.no_grad():
            torch.testing.assert_close(ep_dyn.module()(zt), model(z=zt), atol=1e-5, rtol=1e-5)

    # Static export works too.
    ep_static = export_program(model, {"z": z1}, dynamic_batch=False)
    with torch.no_grad():
        torch.testing.assert_close(ep_static.module()(z1), model(z=z1), atol=1e-5, rtol=1e-5)

    # Already-prepared ExportModule accepted directly.
    em = prepare_for_export(model, (z1,))
    ep_from_em = export_program(em, (z1,), dynamic_batch=True)
    with torch.no_grad():
        torch.testing.assert_close(ep_from_em.module()(torch.randn(3, 8)).shape, torch.Size([3, 6]))

    # B=1 with min_batch > 2 auto-expands to min_batch instead of B=2 (no ConstraintViolationError).
    ep_min3 = export_program(model, (z1,), dynamic_batch=True, min_batch=3, max_batch=8)
    for bs in (3, 5, 8):
        zt = torch.randn(bs, 8)
        with torch.no_grad():
            torch.testing.assert_close(ep_min3.module()(zt), model(z=zt), atol=1e-5, rtol=1e-5)

    # Explicit B >= 2 outside [min_batch, max_batch] raises E_ARGUMENT cleanly.
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        export_program(model, (torch.randn(2, 8),), dynamic_batch=True, min_batch=3)
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        export_program(model, (torch.randn(5, 8),), dynamic_batch=True, min_batch=1, max_batch=4)
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        export_program(model, (z1,), dynamic_batch=True, min_batch=1, max_batch=1)


@pytest.mark.skipif(not HAS_ONNX, reason="optional hndl[onnx] dependencies not installed")
def test_export_onnx_custom_io_names_and_min_batch_gt_2_with_verify(tmp_path):
    model = network(
        "h = linear(x, 12)\na = linear(h, 4)\nb = linear(h, 6)",
        input_shape={"x": ("B", 8)},
        output_shape={"a": ("B", 4), "b": ("B", 6)},
        device="cpu",
        initialization_seed=11,
    ).eval()
    x1 = torch.randn(1, 8)
    art = export_onnx(
        model,
        (x1,),
        tmp_path / "custom_io.onnx",
        opset_version=20,
        dynamic_batch=True,
        min_batch=3,
        max_batch=8,
        verify=True,
        input_names=["my_in"],
        output_names=["my_a", "my_b"],
    )
    assert art.inputs == ("my_in",)
    assert art.outputs == ("my_a", "my_b")
    sess = ort.InferenceSession(str(art.path), providers=["CPUExecutionProvider"])
    assert [i.name for i in sess.get_inputs()] == ["my_in"]
    assert [o.name for o in sess.get_outputs()] == ["my_a", "my_b"]
    x4 = torch.randn(4, 8)
    with torch.no_grad():
        ref = model(x=x4)
    got = sess.run(None, {"my_in": x4.numpy()})
    torch.testing.assert_close(torch.from_numpy(got[0]), ref["a"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.from_numpy(got[1]), ref["b"], atol=1e-5, rtol=1e-5)

    # Mismatched custom name counts raise E_ARGUMENT.
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        export_onnx(model, (x1,), tmp_path / "bad.onnx", input_names=["a", "b"])
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        export_onnx(model, (x1,), tmp_path / "bad.onnx", output_names=["only_one"])


def test_export_onnx_missing_optional_deps_raises_actionable_error(tmp_path, monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name in ("onnx", "onnxscript"):
            raise ImportError(f"simulated missing {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    model = network("linear(4)", input_shape=("B", 4), output_shape=("B", 4), device="cpu").eval()
    with pytest.raises(HNDLError, match=r"E_UNSUPPORTED.*hndl\[onnx\]"):
        export_onnx(model, (torch.randn(2, 4),), tmp_path / "model.onnx")
    assert not (tmp_path / "model.onnx").exists()


@pytest.mark.skipif(not HAS_ONNX, reason="optional hndl[onnx] dependencies not installed")
def test_export_onnx_multi_io_dynamic_batch_external_data_and_sha256(tmp_path):
    src = """
    h = concat(z, text)
    h = linear(h, 24, equalized=True)
    h = silu(h)
    a = linear(h, 8)
    b = linear(h, 4)
    """
    model = network(
        src,
        input_shape={"z": ("B", 8), "text": ("B", 16)},
        output_shape={"a": ("B", 8), "b": ("B", 4)},
        device="cpu",
        initialization_seed=7,
    ).eval()
    z1, t1 = torch.randn(1, 8), torch.randn(1, 16)

    # Inline weights (external_data=False) + verify=True + B=1 auto-expansion.
    out_path = tmp_path / "multi.onnx"
    art = export_onnx(
        model,
        {"z": z1, "text": t1},
        out_path,
        opset_version=20,
        dynamic_batch=True,
        external_data=False,
        verify=True,
    )
    assert isinstance(art, OnnxArtifact)
    assert art.path == out_path.resolve()
    assert art.data_path is None and art.data_sha256 is None
    assert art.sha256 == _sha256(out_path)
    assert art.opset_version == 20
    assert art.inputs == ("z", "text")
    assert art.outputs == ("a", "b")
    assert not list(tmp_path.glob(".hndl-onnx-*"))

    sess = ort.InferenceSession(str(art.path), providers=["CPUExecutionProvider"])
    for bs in (1, 3):
        zb, tb = torch.randn(bs, 8), torch.randn(bs, 16)
        with torch.no_grad():
            ref = model(z=zb, text=tb)
        got = sess.run(None, {"z": zb.numpy(), "text": tb.numpy()})
        torch.testing.assert_close(torch.from_numpy(got[0]), ref["a"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(torch.from_numpy(got[1]), ref["b"], atol=1e-5, rtol=1e-5)

    # External data mode (external_data=True) emits sibling .data file with SHA-256 and loads cleanly.
    ext_path = tmp_path / "ext_model.onnx"
    ext_art = export_onnx(
        model,
        (z1, t1),
        ext_path,
        opset_version=20,
        dynamic_batch=True,
        external_data=True,
        verify=True,
    )
    assert ext_art.data_path is not None and ext_art.data_path.is_file()
    assert ext_art.data_sha256 == _sha256(ext_art.data_path)
    assert ext_art.sha256 == _sha256(ext_art.path)


@pytest.mark.skipif(not HAS_ONNX, reason="optional hndl[onnx] dependencies not installed")
def test_export_onnx_atomic_staging_leaves_no_partial_files_on_failure(tmp_path, monkeypatch):
    model = network("linear(4)", input_shape=("B", 4), output_shape=("B", 4), device="cpu").eval()
    target = tmp_path / "broken.onnx"

    def fail_export(*args, **kwargs):
        raise RuntimeError("simulated onnx export crash")

    monkeypatch.setattr(torch.onnx, "export", fail_export)
    with pytest.raises(RuntimeError, match="simulated onnx export crash"):
        export_onnx(model, (torch.randn(2, 4),), target)
    assert not target.exists()
    assert not list(tmp_path.glob(".hndl-onnx-*"))


@pytest.mark.skipif(not HAS_ONNX, reason="optional hndl[onnx] dependencies not installed")
@pytest.mark.parametrize(
    "case_name,src,in_shape,out_shape",
    [
        (
            "token_moe_mlp_sigmoid",
            'moe(4, 24, top_k=2, expert_kind="mlp", scoring="sigmoid", routed_scaling_factor=1.5)',
            ("B", 8, 16),
            ("B", 8, 16),
        ),
        (
            "token_moe_swiglu_softmax",
            'moe(4, 24, top_k=2, expert_kind="swiglu", scoring="softmax", bias=False)',
            ("B", 8, 16),
            ("B", 8, 16),
        ),
        (
            "block_moe_sample",
            """
            def exp(h):
                return linear(silu(linear(h, 24)), 16)
            out = moe(exp, x, experts=4, top_k=2, granularity="sample", scoring="sigmoid", router_bias=True)
            """,
            ("B", 6, 16),
            ("B", 6, 16),
        ),
        (
            "window2d_and_pixel_shuffle_blur",
            """
            h = linear(x, 64 * 16, equalized=True)
            h = reshape(h, 64, 16)
            h = add(h, attention(h, 2, rope=True, spatial_shape=(8, 8), window_size=3, window_mode="2d"))
            h = linear(h, 4 * 8, init={"weight": icnr(scale=2), "bias": 0})
            h = permute(h, 2, 1)
            h = reshape(h, 32, 8, 8)
            h = pixel_shuffle(h, 2, blur=True)
            h = reshape(h, 8, 256)
            h = permute(h, 2, 1)
            h = add(h, attention(h, 2, rope=True, spatial_shape=(16, 16), window_size=3, window_mode="2d"))
            h = linear(h, 3)
            h = permute(h, 2, 1)
            out = reshape(h, 3, 16, 16)
            """,
            ("B", 16),
            ("B", 3, 16, 16),
        ),
        (
            "loop_reuse_first_and_early_exit",
            """
            def step(s):
                nxt = add(s, attention(s, 2, rope=True))
                h = sigmoid(linear(mean(nxt, dim=1), 1))
                return nxt, h
            out = loop(step, x, steps=3, kv_mode="reuse_first", halt_port="h", halt_mode="early_exit", halt_threshold=0.7)
            """,
            ("B", 8, 16),
            ("B", 8, 16),
        ),
        (
            "spectral_norm_resblock_bn_and_chunk_dim0",
            """
            pair = concat(x, x, axis=0)
            h = conv(pair, 8, kernel_size=3, padding=1, spectral_norm=True)
            h = batch_norm(h)
            h = resblock(h, 8, norm="batch_norm")
            h = deconv(h, 8, kernel_size=4, stride=2, padding=1, groups=2, spectral_norm=True)
            h = batch_norm(h)
            a, b = chunk(h, 2, dim=0)
            out = add(a, b)
            """,
            ("B", 4, 4, 4),
            ("B", 8, 8, 8),
        ),
    ],
)
def test_export_onnx_opset20_ort_parity_across_hndl_patterns(tmp_path, case_name, src, in_shape, out_shape):
    model = network(src, input_shape=in_shape, output_shape=out_shape, device="cpu", initialization_seed=17)
    model.train()
    with torch.no_grad():
        model(torch.randn(2, *in_shape[1:]))
    model.eval()

    x2 = torch.randn(2, *in_shape[1:])
    onnx_path = tmp_path / f"{case_name}.onnx"
    art = export_onnx(
        model,
        (x2,),
        onnx_path,
        opset_version=20,
        dynamic_batch=True,
        verify=True,
        verify_atol=1e-4,
        verify_rtol=1e-4,
    )
    sess = ort.InferenceSession(str(art.path), providers=["CPUExecutionProvider"])
    in_name = art.inputs[0]
    for bs in (1, 3):
        xt = torch.randn(bs, *in_shape[1:])
        with torch.no_grad():
            ref = model(xt)
        got = torch.from_numpy(sess.run(None, {in_name: xt.numpy()})[0])
        torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not HAS_ONNX, reason="optional hndl[onnx] dependencies not installed")
def test_export_onnx_opset20_128x128_window2d_ort_parity(tmp_path):
    """Real ONNX Opset-20 + ORT parity on a 128x128 2D-window attention layer (win=3, D=16)."""
    src = 'attention(2, rope=True, spatial_shape=(128, 128), window_size=3, window_mode="2d")'
    model = network(
        src,
        input_shape=("B", 16384, 16),
        output_shape=("B", 16384, 16),
        device="cpu",
        initialization_seed=5,
    ).eval()
    x1 = torch.randn(1, 16384, 16)
    art = export_onnx(
        model,
        (x1,),
        tmp_path / "win2d_128.onnx",
        opset_version=20,
        dynamic_batch=False,
        verify=True,
        verify_atol=1e-4,
        verify_rtol=1e-4,
    )
    assert art.path.is_file()
