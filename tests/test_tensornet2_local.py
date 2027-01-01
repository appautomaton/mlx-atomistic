"""Eager TensorNet2 edges, complete electrostatics and differentiated forces."""

import json
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _metal_precision
from mlx_atomistic import tensornet2 as tn
from mlx_atomistic.mlip_weights import load_mlip_safetensors_package
from tests.helpers.metal import metal_device, require_strict_fp32
from tests.helpers.tensornet2_numpy_oracle import (
    make_synthetic_resp_fixture,
    make_synthetic_tensornet2_fixture,
    tensornet2_resp_numpy_forces,
    tensornet2_resp_numpy_forward,
)

_ROOT = Path(__file__).resolve().parents[1]
_Z = np.array([6, 8, 1, 7, 1], np.int32)
_X = np.array([[0, 0, 0], [1.3, 0.1, 0], [-0.2, 1, 0.1], [8, 0, 1], [9, 0.2, 1]], np.float32)


def _model(config, state):
    cfg = tn.TensorNet2Config.from_mapping(config)
    weights = {key: mx.array(value, mx.float32) for key, value in state.items()}
    return tn.TensorNet2Weights.from_state_dict(weights, cfg), cfg


def _prediction(model, z, x, mode, **options):
    out, forces = tn.tensornet2_energy_forces(*model, z, x, neural_pairs=mode, **options)
    mx.eval(out.energy_interaction, out.charges, forces)
    return out.total_energy_f64(), np.asarray(out.charges), np.asarray(forces)


def _assert_close(actual, expected):
    for value, reference, atol in zip(actual, expected, (1e-4, 1e-5, 5e-4), strict=True):
        assert np.isfinite(value).all()
        np.testing.assert_allclose(value, reference, rtol=0, atol=atol)


@pytest.mark.parametrize("lower", [0.0, 1.0])
def test_exact_cutoffs_self_coincident_and_molecule_offsets(lower):
    x = np.zeros((2, 6, 3), np.float32)
    x[0, :, 0] = [0, 0, 1, np.nextafter(np.float32(5), np.float32(0)), 5, 6]
    x[1, :, 0] = [0, 7, 8, 1, 2, 4]
    mask = np.ones((2, 6), bool)
    mask[1, 3:] = False
    d = np.abs(x[:, :, None, 0] - x[:, None, :, 0])
    expected = (
        mask[:, :, None] & mask[:, None, :] & (d < 5) & ((d >= lower) | np.eye(6, dtype=bool))
    )
    geometry = tn._pairwise_geometry(mx.array(x), mx.array(mask), lower, 5.0)
    edges = tn.compact_edges(geometry[3])
    batch, receiver, sender = np.nonzero(expected)
    np.testing.assert_array_equal(edges.pairs, np.flatnonzero(expected))
    np.testing.assert_array_equal(edges.receivers, batch * 6 + receiver)
    np.testing.assert_array_equal(edges.senders, batch * 6 + sender)
    np.testing.assert_array_equal(edges.select(geometry[0]), d[expected])
    model = _model(*make_synthetic_tensornet2_fixture(cutoff_lower=lower))
    numbers = np.tile([1, 6, 8, 7, 6, 1], (2, 1))
    _assert_close(
        _prediction(model, numbers, x, "local", atom_mask=mask),
        _prediction(model, numbers, x, "dense", atom_mask=mask),
    )


@pytest.mark.parametrize("architecture", ["O(3)", "SO(3)", "resp"])
def test_masked_batch_and_permutation_match_individual_dense_calls(architecture):
    fixture = (
        make_synthetic_resp_fixture()
        if architecture == "resp"
        else make_synthetic_tensornet2_fixture(equivariance_invariance_group=architecture)
    )
    model = _model(*fixture)
    permutation = [3, 0, 4, 2, 1]
    z = np.stack((_Z, _Z[permutation], _Z, _Z))
    x = np.stack((_X, _X[permutation], _X, _X))
    mask = np.ones(z.shape, bool)
    mask[2, [1, 4]] = False
    mask[3] = False
    z[~mask] = 999
    x[~mask] = np.nan
    options = dict(total_charge=[1, 1, -1, 0], atom_mask=mask)
    actual = _prediction(model, z, x, "local", **options)
    _assert_close(actual, _prediction(model, z, x, "dense", **options))
    e, q, f = actual
    for index, value in enumerate((1, 1, -1)):
        keep = mask[index]
        _assert_close(
            (e[index], q[index, keep], f[index, keep]),
            _prediction(model, z[index, keep], x[index, keep], "dense", total_charge=value),
        )
    _assert_close((e[1], q[1], f[1]), (e[0], q[0, permutation], f[0, permutation]))
    np.testing.assert_array_equal(f[~mask], 0)
    np.testing.assert_array_equal(q[~mask], 0)
    empty = _prediction(model, z[3], x[3], "local", atom_mask=mask[3])
    _assert_close(empty, (e[3], q[3], f[3]))


def test_local_messages_keep_charge_response_and_repulsion_against_fp64():
    config, arrays = make_synthetic_resp_fixture(seed=9)
    # Several pairs contribute to ZBL but not the neural model.
    config["cutoff_upper"] = 1.5
    model = _model(config, arrays)
    phi = np.array([0.7, -0.4, 0.3, -0.6, 0.25], np.float32)
    e, q = tensornet2_resp_numpy_forward(config, arrays, _Z, _X, q=[1])
    f = tensornet2_resp_numpy_forces(config, arrays, _Z, _X, q=[1], charge_cotangent=phi)
    actual = _prediction(model, _Z, _X, "local", total_charge=1, charge_cotangent=phi)
    _assert_close(actual, (e[0], q, f))
    plain = _prediction(model, _Z, _X, "local", total_charge=1)
    assert np.max(np.abs(plain[2] - actual[2])) > 1e-3


def test_separated_sites_still_have_long_range_forces():
    model = _model(*make_synthetic_tensornet2_fixture())
    x = _X * 10
    gas = _prediction(model, _Z, x, "local", total_charge=1)
    _assert_close(gas, _prediction(model, _Z, x, "dense", total_charge=1))
    assert np.max(np.abs(gas[2])) > 1e-5
    for cutoff in (5.0, 15.0):
        options = dict(total_charge=1, coulomb_cutoff=cutoff)
        rf = _prediction(model, _Z, x, "local", **options)
        _assert_close(rf, _prediction(model, _Z, x, "dense", **options))
        np.testing.assert_array_equal(rf[1], gas[1])
        assert abs(rf[0] - gas[0]) > 1e-4
        if cutoff == 5.0:
            np.testing.assert_array_equal(rf[2], 0)


def _coulomb_by_channel(qweights, config, charges, distance, inverse, positive, cutoff):
    """Form every pair product per charge channel, as the code did before the contraction."""
    kernel = inverse
    if cutoff is not None:
        eps = config.coulomb_epsilon_solvent
        kernel = inverse + distance**2 * (eps - 1) / (2 * eps + 1) / cutoff**3
        kernel = kernel - 3 * eps / (2 * eps + 1) / cutoff
        positive = positive & (distance < cutoff)
    scale = tn.coulomb_damping(distance, config.coulomb_damping_cutoff) * kernel
    scale = scale * positive.astype(charges.dtype) * tn._COULOMB_HALF_HARTREE_BOHR_EV_A
    products = charges[:, :, None, :] * charges[:, None, :, :]
    channels = mx.sum(scale[..., None] * products * qweights, axis=-1) / mx.sum(qweights)
    return mx.sum(channels, axis=2)


def _coulomb_case(channels, dtype):
    rng = np.random.default_rng(channels)
    weights = mx.array(([0.0] * (channels // 3) + [0.5, 1.0, 2.0] * channels)[:channels], dtype)
    mask = mx.array(np.arange(7) < np.array([[7], [5]]))
    charges = mx.array(rng.normal(size=(2, 7, channels)), dtype) * mask[..., None]
    return weights, mask, charges, mx.array(rng.normal(size=(2, 7, 3)) * 3, dtype)


def _coulomb_sum(energy, weights, mask, cutoff):
    config = tn.TensorNet2Config()

    def total(charges, positions):
        geometry = tn._pairwise_geometry(positions, mask, 0.0, 5.0)
        atoms = energy(weights, config, charges, geometry[0], geometry[1], geometry[4], cutoff)
        return mx.sum(atoms * mx.arange(1, 8)), atoms

    return total


@pytest.mark.parametrize("block_product", [False, True], ids=["plain", "block"])
@pytest.mark.parametrize("cutoff", [None, 6.0], ids=["gas", "reaction-field"])
@pytest.mark.parametrize("channels", [1, 48])
def test_contracted_charges_give_the_same_coulomb_sum(monkeypatch, channels, cutoff, block_product):
    # MLX has the block product only in FP32. Metal uses it when plain products round to TF32.
    dtype, rtol = (mx.float32, 3e-5) if block_product else (mx.float64, 1e-12)
    monkeypatch.setattr(_metal_precision, "_uses_block_matmul", lambda: block_product)
    weights, mask, charges, positions = _coulomb_case(channels, dtype)

    def derivatives(energy):
        total = _coulomb_sum(energy, weights, mask, cutoff)
        gradient = mx.grad(lambda q, x: total(q, x)[0], argnums=(0, 1))

        def squared_gradient(q, x):
            dq, dx = gradient(q, x)
            return mx.sum(dq * dq) + mx.sum(dx * dx)

        second = mx.grad(squared_gradient, argnums=(0, 1))
        return total(charges, positions)[1], *gradient(charges, positions), *second(
            charges, positions
        )

    for got, want in zip(
        derivatives(tn._coulomb_per_atom), derivatives(_coulomb_by_channel), strict=True
    ):
        want = np.asarray(want)
        assert np.max(np.abs(want)) > 0.01
        np.testing.assert_allclose(got, want, rtol=0, atol=rtol * np.max(np.abs(want)))


@pytest.mark.gpu
def test_contracted_charges_on_metal_agree_with_double_precision(monkeypatch):
    """Use the block product that Metal runs without ``MLX_ENABLE_TF32=0``."""

    def results(dtype):
        weights, mask, charges, positions = _coulomb_case(48, dtype)
        total = _coulomb_sum(tn._coulomb_per_atom, weights, mask, None)
        gradient = mx.grad(lambda q, x: total(q, x)[0], argnums=(0, 1))
        return [
            np.array(value)
            for value in (total(charges, positions)[1], *gradient(charges, positions))
        ]

    expected = results(mx.float64)
    products = []
    block_product = _metal_precision._block_matmul

    def counted(a, b):
        products.append(mx.default_device())
        return block_product(a, b)

    with metal_device(monkeypatch):
        monkeypatch.setattr(_metal_precision, "_uses_block_matmul", lambda: True)
        monkeypatch.setattr(_metal_precision, "_block_matmul", counted)
        found = results(mx.float32)
    assert products and {device.type for device in products} == {mx.DeviceType.gpu}
    for got, want in zip(found, expected, strict=True):
        np.testing.assert_allclose(got, want, rtol=0, atol=5e-6 * np.max(np.abs(want)))


def test_coulomb_graph_has_no_pair_array_per_charge_channel():
    weights, mask, charges, positions = _coulomb_case(48, mx.float32)

    def shapes(energy):
        total = _coulomb_sum(energy, weights, mask, None)
        found = set()

        def record(step):
            if step["type"] == "primitive":
                found.update(shape for _, shape, _ in step["outputs"])

        gradient = mx.grad(lambda q, x: total(q, x)[0], argnums=(0, 1))
        mx.export_function(record, gradient, charges, positions)
        return found

    assert (2, 7, 7, 48) in shapes(_coulomb_by_channel)
    contracted = shapes(tn._coulomb_per_atom)
    assert (2, 7, 7) in contracted
    assert (2, 7, 7, 48) not in contracted


def _pair_rows(monkeypatch, weights):
    embedding = weights.embedding
    projections = [
        embedding.emb2,
        embedding.distance_proj1,
        embedding.distance_proj2,
        embedding.distance_proj3,
    ]
    projections.extend(p for layer in weights.layers for p in layer.linears_scalar)
    ids = {id(p.weight) for p in projections}
    rows = []
    linear = tn._linear

    def counted(x, weight, bias=None):
        if id(weight) in ids:
            rows.append(int(np.prod(x.shape[:-1])))
        return linear(x, weight, bias)

    monkeypatch.setattr(tn, "_linear", counted)
    return rows


def test_public_force_term_rebuilds_exact_rows_and_falls_back_when_full(monkeypatch):
    model = _model(*make_synthetic_tensornet2_fixture(num_layers=1))
    term = tn.AceFFForceTerm(*model, _Z, neural_pairs="local")
    dense = tn.AceFFForceTerm(*model, _Z)
    assert dense.supports_compile and not term.supports_compile
    assert tn.compact_edges(mx.ones((1, 5, 5), dtype=mx.bool_)) is None
    rows = _pair_rows(monkeypatch, model[0])
    for x, count in ((_X * 0.25, 25), (_X * 10, 5), (_X, 13), (_X * 0.25, 25)):
        expected = _prediction(model, _Z, x, "dense")
        rows.clear()
        e, f = term.energy_forces(mx.array(x))
        q = term.charges(x)
        total = term.total_energy_f64(x)
        out = tn.tensornet2_energy(*model, _Z, x, neural_pairs="local")
        assert rows == [count] * (7 * 4)
        _assert_close((total, np.asarray(q), np.asarray(f)), expected)
        _assert_close((out.total_energy_f64(), np.asarray(out.charges), np.asarray(f)), expected)
        np.testing.assert_allclose(e, out.energy_interaction, atol=1e-5)


def test_local_coordinate_and_projection_gradients():
    weights, config = _model(*make_synthetic_tensornet2_fixture())
    emb = weights.embedding

    def loss(mode):
        def interaction(pos, w):
            embedding = replace(emb, emb2=replace(emb.emb2, weight=w))
            return tn.tensornet2_energy(
                replace(weights, embedding=embedding), config, _Z, pos, neural_pairs=mode
            ).energy_interaction

        return mx.grad(interaction, argnums=(0, 1))(mx.array(_X), emb.emb2.weight)

    for got, want in zip(loss("local"), loss("dense"), strict=True):
        assert np.max(np.abs(np.asarray(want))) > 1e-6
        np.testing.assert_allclose(got, want, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("deny_at", [1, 2])
def test_refuse_before_pair_setup_or_network(monkeypatch, deny_at):
    model = _model(*make_synthetic_tensornet2_fixture())
    requests = []

    def check(n):
        requests.append(n)
        if len(requests) == deny_at:
            raise MemoryError("denied")

    def forbidden(*args, **kwargs):
        pytest.fail("work before admission")

    monkeypatch.setattr(tn._TENSORNET_ADMISSION, "check", check)
    operation = "_pairwise_geometry" if deny_at == 1 else "exp_normal_smearing"
    monkeypatch.setattr(tn, operation, forbidden)
    with pytest.raises(MemoryError, match="denied"):
        _prediction(model, _Z, _X, "local")
    assert len(requests) == deny_at
    if deny_at == 2:
        assert requests[1] > requests[0] > 0


def test_local_validation_and_workspace(monkeypatch):
    model = _model(*make_synthetic_tensornet2_fixture())
    with pytest.raises(ValueError, match="neural_pairs"):
        tn.AceFFForceTerm(*model, _Z, neural_pairs="unknown")
    with pytest.raises(ValueError, match="neural_pairs"):
        tn.tensornet2_energy(*model, _Z, _X, neural_pairs=None)
    with pytest.raises(ValueError, match="int32"):
        tn._prepare_forward(model[1], (1, 46341), "local", forces=True)
    sizes = []
    monkeypatch.setattr(tn._TENSORNET_ADMISSION, "check", sizes.append)
    for n in (128, 256):
        tn._admit_inference(model[1], (1, n), forces=True, local_count=n)
    tn._admit_inference(model[1], (1, 256), forces=True)
    # Even at fixed degree, the physical pairs remain dense.
    assert 2 * sizes[0] < sizes[1] < sizes[2]


def test_queued_messages_and_both_product_gradients_are_budgeted(monkeypatch):
    # Count just the message MLPs, their products and the reverse pass.
    # A largest-layer or input-plus-output estimate misses live panels.
    config = tn.TensorNet2Config()
    sizes = []
    monkeypatch.setattr(tn._TENSORNET_ADMISSION, "check", sizes.append)
    for count in (None, 1040):
        tn._admit_inference(config, (1, 64), local_count=count)
        tn._admit_inference(config, (1, 64), local_count=count, forces=True)
        rows = 64 * 64 if count is None else count
        width = config.embedding_dimension * config.num_layers
        # Matmul, bias, sigmoid and activation for the three SiLU layers.
        linear = 4 * (1 + 2 + 3)
        products = 1 + 3 + 9
        gather = 0 if count is None else products
        assert sizes[-2] >= 4 * rows * width * (linear + products + gather)
        assert sizes[-1] >= 2 * sizes[-2] + 4 * rows * width * products


@pytest.mark.parametrize(
    "lower,upper",
    [
        (0.0, np.nan),
        (0.0, np.inf),
        (np.nan, 5.0),
        (0.0, 1e-50),
        (1e-50, 5.0),
        (1.0, 1.0 + 1e-10),
        (0.0, 1e40),
    ],
)
def test_cutoffs_must_survive_fp32(lower, upper):
    with pytest.raises(ValueError, match="cutoffs"):
        tn.TensorNet2Config(cutoff_lower=lower, cutoff_upper=upper)


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_active_atomic_numbers_are_validated_before_narrowing(dtype):
    model = _model(*make_synthetic_tensornet2_fixture())
    z = _Z.astype(dtype)
    z[0] = 2**32 + 6
    with pytest.raises(ValueError, match="out of valid range"):
        tn.AceFFForceTerm(*model, z)
    with pytest.raises(ValueError, match="out of valid range"):
        tn.tensornet2_energy(*model, z, _X)
    with pytest.raises(ValueError, match="out of valid range"):
        _prediction(model, z[None], _X[None], "local")
    mask = np.arange(len(z)) != 0
    _assert_close(
        _prediction(model, z, _X, "local", atom_mask=mask),
        _prediction(model, _Z, _X, "dense", atom_mask=mask),
    )


def _real_case(folder):
    directory = _ROOT / "results" / "models" / folder / "mlx-fp32"
    if not directory.is_dir():
        pytest.skip(f"Converted checkpoint missing at {directory}")
    package = load_mlip_safetensors_package(directory)
    config = tn.TensorNet2Config.from_mapping(package.config)
    model = tn.TensorNet2Weights.from_state_dict(package.weights, config), config
    data = json.loads((_ROOT / "tests/fixtures/mlip/ejm_31.json").read_text())
    return model, np.array(data["atomic_numbers"]), np.array(data["positions_angstrom"], np.float32)


@pytest.mark.gpu
def test_metal_local_resp_ragged_batch_and_cotangent(monkeypatch):
    require_strict_fp32()
    model = _model(*make_synthetic_resp_fixture())
    z = np.stack((_Z, _Z[::-1]))
    x = np.stack((_X, _X[::-1] * 10))
    mask = np.ones(z.shape, bool)
    mask[0, -1] = False
    phi = np.arange(z.size, dtype=np.float32).reshape(z.shape) / 10
    settings = dict(total_charge=[-1, 1], atom_mask=mask, charge_cotangent=phi)
    expected = _prediction(model, z, x, "dense", **settings)
    rows = _pair_rows(monkeypatch, model[0])
    with metal_device(monkeypatch):
        previous = mx.set_cache_limit(256 << 20)
        try:
            actual = _prediction(model, z, x, "local", **settings)
            assert rows == [9 + 1 + 5] * 10
            _assert_close(actual, expected)
        finally:
            mx.set_cache_limit(previous)


@pytest.mark.data
@pytest.mark.parametrize("folder", ["aceff_2_0", "aceff_2_resp_1"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("metal", marks=pytest.mark.gpu)])
def test_converted_models_on_local_neural_edges(monkeypatch, folder, device):
    model, z, x = _real_case(folder)
    control = _prediction(model, z, x, "dense")
    rows = _pair_rows(monkeypatch, model[0])

    def check():
        rows.clear()
        local = _prediction(model, z, x, "local")
        expected = int((np.linalg.norm(x[:, None] - x[None], axis=-1) < 5).sum())
        assert rows == [expected] * 10
        assert len(z) < expected < len(z) ** 2
        _assert_close(local, control)
        _assert_close(local, _prediction(model, z, x, "dense"))

    if device == "cpu":
        check()
    else:
        require_strict_fp32()
        with metal_device(monkeypatch):
            previous = mx.set_cache_limit(256 << 20)
            try:
                check()
            finally:
                mx.set_cache_limit(previous)
