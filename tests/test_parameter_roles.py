import pytest
import torch
from torch import nn

import hndl
from hndl.operator import PARAMETER_ROLES
from hndl.torch import construct, network


REGISTRY = hndl.Registry.builtins()


@pytest.mark.parametrize("spec", [op for op in REGISTRY.operators if op.alias != "pretrained"], ids=lambda op: op.alias)
def test_roles_cover_every_builtin_operator_example(spec):
    # Pretrained uses an actual provider checkpoint in test_pretrained_provider.
    exercised = False
    for ex in spec.examples:
        plan = hndl.resolve(ex.source, input_shape=ex.input_shape, output_shape=ex.output_shape,
                            input_dtype=ex.input_dtype, registry=REGISTRY)
        for node in plan.nodes:
            if node.op == spec.key:
                module = construct(spec, node, "meta", torch.float32)
                roles = hndl.parameter_roles(module)
                assert set(roles) == set(dict(module.named_parameters(remove_duplicate=False)))
                assert set(roles.values()) <= PARAMETER_ROLES
                exercised = True
    assert exercised


def test_role_policy_is_seeded_preserves_overrides_norms_gates_and_rng():
    shape = ("B", 8, 2, 3)
    model = network("""
        conv(8, kernel_size=1, init={"weight": normal(), "bias": 0.25})
        group_norm(2)
        grn()
        learned_scale(init_value=0.1, per_channel=True)
        spatial_attention(2)
    """, input_shape=shape, output_shape=shape, device="cpu")
    before = {n: p.clone() for n, p in model.named_parameters()}
    nodes = list(model.named_parameter_roles())
    assert [(n, id(p)) for n, p, _ in nodes] == [(n, id(p)) for n, p in model.named_parameters()]
    assert hndl.parameter_roles(model["n1"]) == {"weight": "norm_scale", "bias": "norm_bias"}
    assert hndl.parameter_roles(model["n2"]) == {"gamma": "norm_scale", "beta": "norm_bias"}
    assert hndl.parameter_roles(model["n3"]) == {"gamma": "residual_gate"}
    rng = torch.get_rng_state()
    policy = dict(weight=hndl.initializers.orthogonal(gain=0.5), bias=0.0, seed=42)
    model.initialize_weights(**policy)
    assert torch.equal(torch.get_rng_state(), rng)
    first = {n: p.clone() for n, p, _ in nodes}
    for name, param, role in nodes:
        if name.startswith("nodes.n_n0.") or role not in ("projection_weight", "bias"):
            assert torch.equal(param, before[name])
        elif role == "bias":
            assert torch.count_nonzero(param) == 0
        else:
            w = param.flatten(1)
            torch.testing.assert_close(w @ w.T, torch.eye(w.shape[0]) * 0.25)
    model.initialize_weights(**policy)
    assert all(torch.equal(first[n], p) for n, p, _ in nodes)
    model.initialize_weights(weight=1, bias=0, respect_overrides=False)
    assert torch.all(model["n0"].weight == 1) and torch.all(model["n0"].bias == 0)


def test_roles_protect_tied_embeddings_and_overrides_on_either_alias():
    shape = ("B", 4)
    model = network("""embedding(4, 4, name="table")
linear(4, name="head", tie={"weight": "table.weight"})
linear(4, name="a")
linear(4, name="b", tie={"weight": "a.weight"}, init={"weight": 2})
""", input_shape=shape, input_dtype="int64", output_shape=("B", 4, 4), device="cpu")
    original = model["table"].weight.clone()
    model.initialize_weights(weight=1, bias=0)
    assert torch.equal(model["head"].weight, original)
    assert torch.all(model["a"].weight == 2)
    assert [r for _, p, r in model.named_parameter_roles() if p is model["head"].weight] == ["embedding"]


def test_zero_modulation_and_spectral_norm_original():
    shapes = {"x": ("B", 3, 8), "cond": ("B", 4)}
    mod = network("adaln_zero(x, cond, gate=False)", input_shape=shapes, output_shape=shapes["x"], device="cpu")
    assert set(hndl.parameter_roles(mod["n0"].modulation).values()) == {"residual_gate"}
    mod.initialize_weights(weight=1, bias=2)
    assert all(torch.count_nonzero(p) == 0 for p in mod.parameters())
    proj = network("linear(8, spectral_norm=True)", input_shape=("B", 8), output_shape=("B", 8), device="cpu")
    assert hndl.parameter_roles(proj["n0"])["parametrizations.weight.original"] == "projection_weight"


def test_invalid_policy_is_atomic_and_custom_roles_are_checked():
    shape = ("B", 4)
    model = network("linear(4)", input_shape=shape, output_shape=shape, device="cpu")
    original = model["n0"].weight.clone()
    with pytest.raises(hndl.HNDLError, match="orthogonal"):
        model.initialize_weights(weight=5, bias=hndl.orthogonal())
    assert torch.equal(original, model["n0"].weight)

    def declare(role):
        @hndl.operator("custom", shape="x[B, ...] -> out[B, ...]", summary="Custom gain.",
                       param_roles={"gain": role})
        class Custom(nn.Module):
            def __init__(self):
                super().__init__()
                self.gain = nn.Parameter(torch.ones(4))

            def forward(self, x):
                return x * self.gain
        return Custom()

    with pytest.raises(hndl.HNDLError, match="Unknown parameter role"):
        declare("unknown")
    assert hndl.parameter_roles(declare("residual_gate")) == {"gain": "residual_gate"}


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_orthogonal_on_reduced_precision_weights_matches_float32_qr(dtype):
    shapes = dict(input_shape=("B", 8), output_shape=("B", 4), device="cpu")
    reference = network("linear(4)", **shapes)
    model = network('linear(4, init={"weight": orthogonal(gain=2.0)})', dtype=dtype, **shapes)
    w = model["n0"].weight.detach().float()
    torch.testing.assert_close(w @ w.T, torch.eye(4) * 4, rtol=0.01, atol=0.01)
    for net in (reference, model):
        net.initialize_weights(weight=hndl.orthogonal(gain=0.5), seed=123, respect_overrides=False)
    assert torch.equal(reference["n0"].weight.to(getattr(torch, dtype)), model["n0"].weight)


def test_subgraph_overrides_survive_outer_initialization():
    shape = ("B", 4)
    reg = hndl.Registry.builtins()
    sub = hndl.resolve('linear(4, init={"weight": 0.25})', input_shape=shape, output_shape=shape)
    reg.subgraph("trunk", sub)
    model = network("trunk()\nlinear(4)", input_shape=shape, output_shape=shape, device="cpu", registry=reg)
    model.initialize_weights(weight=7)
    assert torch.all(model["n0"].submodel["n0"].weight == 0.25)
    assert torch.all(model["n1"].weight == 7)
