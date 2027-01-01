"""Second derivatives of MACE, which the gradient of a loss on forces needs.

The limits are in ``tests/helpers/mace_training_gate_limits.py`` and were frozen before the first
run. The tests on Metal need ``--run-gpu``.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic._metal_precision import linear_fp32, matmul_fp32
from mlx_atomistic._sparse_contraction import ChannelProduct, PairContraction, contraction_route
from mlx_atomistic.core import _stricter_limit
from mlx_atomistic.mace import _Layer, _neighbor_sum, _normalized_network
from mlx_atomistic.mlip_graph import build_candidate_graph, pair_table, stack_pairs
from tests.helpers import mace_training_gate_limits as limits
from tests.helpers.mace_cases import (
    GENERAL,
    NONLINEAR,
    NONLINEAR_TENSORS,
    PUBLISHED_VARIANT,
    TENSORS,
    VECTORS,
    count_kernels,
    crystal,
    exact_and_single,
    metal_configs,
    on_cpu,
    pair_inputs,
    settled_model,
    small_config,
    supercell,
)
from tests.helpers.mace_gate_limits import check
from tests.helpers.metal import metal_device

CONFIGS = metal_configs()
ROUTES = ["kernel", "plain"]


@pytest.fixture
def metal(monkeypatch):
    """Make Metal the default device and limit the memory that MLX keeps for reuse."""
    with metal_device(monkeypatch), _stricter_limit(mx.set_cache_limit, 1_000_000_000):
        yield


def largest_error(found, expected):
    """Return the largest error relative to the largest reference value."""
    return np.max(np.abs(np.asarray(found) - expected)) / np.max(np.abs(expected))


def difference_from_norm(found, expected):
    return np.linalg.norm(found - expected) / np.linalg.norm(expected)


def mixed_derivative_error(energy, parameter, x, direction, step=1e-3):
    """Compare ``d/dp (v . dE/dx)`` with a difference of ``dE/dp`` along ``v``."""

    def force_loss(p):
        _, (slope,) = mx.vjp(lambda y: energy(p, y), [x], [mx.ones((), dtype=x.dtype)])
        return mx.sum(slope * direction)

    def difference(h):
        plus, minus = (mx.grad(energy)(parameter, x + s * h * direction) for s in (1, -1))
        return (np.array(plus) - np.array(minus)) / (2 * h)

    expected = (4 * difference(step / 2) - difference(step)) / 3
    return largest_error(mx.grad(force_loss)(parameter), expected)


def planned_operations(dtype):
    """Return scalar functions of ``(p, x)``, each built around one operation of the model."""
    rng = np.random.default_rng(6)

    def constant(*shape):
        return mx.array(rng.normal(size=shape), dtype=dtype)

    left, stacked, wide = constant(6, 4), constant(3, 4, 4), constant(3, 6, 4)
    rows = mx.array([[0, 2, 5], [1, 1, 3]])
    product = ChannelProduct([(0, 1, 0, 0.5), (1, 1, 0, -1.2), (2, 0, 1, 1.0)], (3, 3, 2))
    contraction = PairContraction(
        [(0, 0, 0, 0, 1.0), (1, 0, 1, 1, 0.7), (1, 0, 2, 1, -0.4)], (2, 1, 3, 2), (0, 1, 1)
    )
    # Two paths for each degree of the density couple scalars and vectors with harmonics.
    coupled = _neighbor_sum(1, 1)
    directed = _neighbor_sum(1, 1, directed=True)
    points = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 1.1, 0], [0.9, 1.0, 0]])
    table = pair_table(build_candidate_graph(points, cutoff=1.6, skin=0.0))
    pairs = stack_pairs([table], atoms=4, pairs=6, width=3, dtype=dtype)

    def total(value):
        return mx.sum(mx.sin(value))

    return {
        "arithmetic": lambda p, x: total(p * x - x / (2.0 + p * p) + p * x * x),
        "square root": lambda p, x: total(mx.sqrt(1.0 + mx.square(p * x))),
        "power": lambda p, x: total(p * (0.4 + mx.abs(x)) ** 4.5791),
        "sine": lambda p, x: mx.sum(mx.sin(p * x)),
        "sigmoid": lambda p, x: total(x * p * mx.sigmoid(p * x)),
        "masked polynomial": lambda p, x: total(mx.where(x < 0.3, (0.3 - x) ** 3 * p, 0.0)),
        "sum over an axis": lambda p, x: total(mx.sum(p * x, axis=1)),
        "linear": lambda p, x: total(linear_fp32(mx.sin(x), p)),
        "batched product": lambda p, x: total(matmul_fp32((p * x)[None] * wide, stacked)),
        "constant times product": lambda p, x: total(matmul_fp32(left[None], (p * x)[None, :4])),
        "gather": lambda p, x: total((p * x)[rows] * (p + x)[rows]),
        "concatenate and slice": lambda p, x: total(mx.concatenate([p * x, x[:, 1:3]], axis=1)),
        "stack and transpose": lambda p, x: total(
            mx.stack([p, x], axis=2).swapaxes(0, 1) * x[0, :2]
        ),
        "channel product": lambda p, x: total(
            product((p * x).reshape(2, 3, 4), mx.sin(x + p).reshape(2, 3, 4))
        ),
        "pair contraction": lambda p, x: total(
            contraction(
                mx.stack([p * x, x + p], axis=1), (p * x)[:4, None], mx.sin(x * p)[:, :3], pairs
            )
        ),
        "pair contraction with vectors": lambda p, x: total(
            coupled(
                mx.stack([p * x, x + p, p, mx.sin(x)], axis=1),
                mx.stack([p * x, x, p - x, x * x], axis=1)[:4],
                mx.sin(x * p),
                pairs,
            )
        ),
        "pair contraction with directions": lambda p, x: total(
            directed(
                mx.stack([mx.concatenate([a, b]) for a, b in ((p, x), (x, p * x)) * 2], axis=1),
                mx.stack([p * x, x, p - x, x * x], axis=1)[:4],
                mx.sin(x * p),
                pairs,
            )
        ),
        "normalized network": lambda p, x: total(
            _normalized_network(
                _Layer(
                    {
                        "net.0.weight": p,
                        "net.0.bias": p[:, 0],
                        "net.0.norm.weight": 1.0 + p[:, 1],
                        "net.0.norm.bias": p[:, 2],
                        "net.1.weight": p.T,
                        "net.1.bias": p[0],
                    },
                    "",
                ),
                "net",
                1,
                mx.sin(x),
            )
        ),
        "density of neighbors": lambda p, x: total(x / (2.0 + p * p * mx.tanh((p * x) ** 2))),
        "gate": lambda p, x: total(mx.sigmoid(p * x) * x),
        "split": lambda p, x: total(mx.split(p * x, 2, axis=1)[1] * x[:, :2]),
        "screened repulsion": lambda p, x: total(mx.exp(-p * p * (1 + x * x)) / (1 + x * x)),
    }


@pytest.mark.parametrize("name", planned_operations(mx.float32))
def test_stage_0_second_derivative_of_each_operation(name):
    rng = np.random.default_rng(7)
    parameter, x, direction = (
        mx.array(rng.normal(0, 0.6, (6, 4)), dtype=mx.float64) for _ in range(3)
    )
    error = mixed_derivative_error(planned_operations(mx.float64)[name], parameter, x, direction)
    check(name, error, limits.G3_SECOND_DERIVATIVE_RELATIVE)


@pytest.mark.parametrize(
    "changes",
    [{}, PUBLISHED_VARIANT, {**VECTORS, "layers": 3}, TENSORS]
    + [GENERAL, NONLINEAR, NONLINEAR_TENSORS],
    ids=["defaults", "published variant", "vectors", "tensors"]
    + ["general", "nonlinear", "nonlinear tensors"],
)
def test_gate_3_second_derivatives_of_the_model(changes):
    model = settled_model(small_config(**changes), seed=5)
    species, pairs, vectors = pair_inputs(model, *crystal())
    direction = mx.array(np.random.default_rng(1).normal(size=vectors.shape), dtype=mx.float64)
    # Padded vectors are constants.
    direction = direction * (pairs.first[:, None] >= 0)

    def energy(parameters, x):
        return mx.sum(model.atomic_energies(parameters, species, pairs, x))

    def force_loss(parameters):
        _, (slope,) = mx.vjp(
            lambda x: energy(parameters, x), [vectors], [mx.ones((), dtype=mx.float64)]
        )
        return mx.sum(slope * direction)

    def difference(h):
        plus, minus = (
            mx.grad(energy)(model.parameters, vectors + s * h * direction) for s in (1, -1)
        )
        return {name: (np.array(plus[name]) - np.array(minus[name])) / (2 * h) for name in plus}

    wide, narrow = difference(1e-3), difference(5e-4)
    found = mx.grad(force_loss)(model.parameters)
    for name, value in found.items():
        expected = (4 * narrow[name] - wide[name]) / 3
        if model.config.readout == "deep" and name == f"readouts.{model.config.layers - 1}.2.bias":
            # This bias moves all energies alike, so the forces do not depend on it.
            assert not np.any(expected) and not np.any(np.array(value))
            continue
        check(name, largest_error(value, expected), limits.G3_SECOND_DERIVATIVE_RELATIVE)


@pytest.mark.gpu
@pytest.mark.parametrize("route", ROUTES)
def test_stage_0_second_derivatives_on_metal(metal, route):
    rng = np.random.default_rng(7)
    inputs = [rng.normal(0, 0.6, (6, 4)) for _ in range(3)]

    def mixed(dtype, name):
        parameter, x, direction = (mx.array(value, dtype=dtype) for value in inputs)
        energy = planned_operations(dtype)[name]

        def force_loss(p):
            _, (slope,) = mx.vjp(lambda y: energy(p, y), [x], [mx.ones((), dtype=dtype)])
            return mx.sum(slope * direction)

        return np.array(mx.grad(force_loss)(parameter), dtype=np.float64)

    for name in planned_operations(mx.float32):
        # The FP64 value itself is compared with differences in the test above.
        expected = on_cpu(mixed, mx.float64, name)
        with contraction_route(route):
            found = mixed(mx.float32, name)
        error = difference_from_norm(found, expected)
        check(f"{route}, {name}", error, limits.G4_PARAMETER_GRADIENT_RELATIVE)


CONTRACTIONS = ["channel product", "pair contraction", "pair contraction with vectors"]
CONTRACTIONS += ["pair contraction with directions"]


def higher_derivative(dtype, name, order, shift=0.0):
    """Return a gradient after ``order - 1`` derivatives along one direction."""
    rng = np.random.default_rng(8)
    parameter, x, direction = (rng.normal(0, 0.6, (6, 4)) for _ in range(3))
    parameter, x, direction = (
        mx.array(value, dtype=dtype) for value in (parameter, x + shift * direction, direction)
    )
    energy = planned_operations(dtype)[name]

    def along(function):
        return lambda y: mx.sum(mx.grad(function)(y) * direction)

    def value(y):
        return energy(parameter, y)

    for _ in range(order - 1):
        value = along(value)
    return np.array(mx.grad(value)(x), dtype=np.float64)


@pytest.mark.parametrize("name", CONTRACTIONS)
def test_third_derivatives_of_the_contractions(name):
    """The derivative of a contraction is a contraction again, so no order is the last one."""

    def difference(h):
        plus, minus = (higher_derivative(mx.float64, name, 2, sign * h) for sign in (1, -1))
        return (plus - minus) / (2 * h)

    expected = (4 * difference(5e-4) - difference(1e-3)) / 3
    error = largest_error(higher_derivative(mx.float64, name, 3), expected)
    check(name, error, limits.G3_SECOND_DERIVATIVE_RELATIVE)


@pytest.mark.gpu
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("name", CONTRACTIONS)
def test_third_derivatives_of_the_contractions_on_metal(metal, monkeypatch, name, route):
    expected = on_cpu(higher_derivative, mx.float64, name, 3)
    calls = count_kernels(monkeypatch)
    with contraction_route(route):
        found = higher_derivative(mx.float32, name, 3)
    assert bool(calls) == (route == "kernel")
    error = difference_from_norm(found, expected)
    check(f"{route}, {name}", error, limits.G4_PARAMETER_GRADIENT_RELATIVE)


def loss_gradient(model, structure):
    """Return the parameter gradient of a loss on energy and forces."""
    numbers, positions, cell = structure
    species, pairs, vectors = pair_inputs(model, numbers, positions, cell)
    rng = np.random.default_rng(5)
    target = mx.array(rng.normal(size=(len(numbers), 3)), dtype=model.dtype)

    def loss(parameters):
        (energies,), (gradient,) = mx.vjp(
            lambda v: model.atomic_energies(parameters, species, pairs, v),
            [vectors],
            [mx.ones(species.shape, dtype=model.dtype)],
        )
        return mx.mean(energies) ** 2 + mx.mean((pairs.forces(gradient) - target) ** 2)

    gradient = mx.grad(loss)(model.parameters)
    mx.eval(gradient)
    return {name: np.array(value, dtype=np.float64) for name, value in gradient.items()}


@pytest.mark.gpu
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("case", ["crystal", "supercell"])
@pytest.mark.parametrize("name", CONFIGS)
def test_gate_4_parameter_gradients(metal, name, case, route):
    structure = {"crystal": crystal, "supercell": supercell}[case]()
    exact, single = exact_and_single(CONFIGS[name], structure)
    expected = on_cpu(loss_gradient, exact, structure)
    with contraction_route(route):
        found = loss_gradient(single, structure)
    errors = {name: difference_from_norm(found[name], value) for name, value in expected.items()}
    worst = max(errors, key=errors.get)
    check(f"{route}, {worst}", errors[worst], limits.G4_PARAMETER_GRADIENT_RELATIVE)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "changes",
    [{}, VECTORS, TENSORS, NONLINEAR],
    ids=["scalars", "vectors", "tensors", "nonlinear"],
)
def test_gate_4_route_of_the_gradient(metal, monkeypatch, changes):
    """The gradient of a loss on forces uses only the kernels and repeats to the last bit."""
    calls = count_kernels(monkeypatch)
    structure = supercell()

    def run():
        model = settled_model(small_config(**changes), seed=1, dtype=mx.float32)
        return loss_gradient(model, structure)

    with contraction_route("plain"):
        plain = run()
    assert calls == []
    first, second = run(), run()
    contraction = {f"pair_contraction_{n}" for n in ("radial", "features", "harmonics", "density")}
    assert contraction | {f"channel_product_{slot}" for slot in range(3)} == set(calls)
    for name, value in first.items():
        np.testing.assert_array_equal(second[name], value, err_msg=name)
        assert difference_from_norm(plain[name], value) <= limits.G4_PARAMETER_GRADIENT_RELATIVE
