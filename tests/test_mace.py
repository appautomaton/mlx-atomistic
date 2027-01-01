"""MACE on the CPU: exact properties, separate NumPy versions, published form, interfaces.

The limits are in ``tests/helpers/mace_gate_limits.py`` and were frozen before the first run.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import mace
from mlx_atomistic._artifact_identity import ArtifactIntegrityError
from mlx_atomistic._sparse_contraction import contraction_route
from mlx_atomistic.ase import KJ_PER_MOL_TO_EV, MLXCalculator
from mlx_atomistic.core import Cell
from mlx_atomistic.mace import MACEConfig, MACEForceTerm, MACEModel
from mlx_atomistic.md import SimulationConfig, simulate_nve
from mlx_atomistic.mlip_graph import (
    PairList,
    build_candidate_graph,
    pad_count,
    pair_table,
    stack_pairs,
)
from tests.helpers import mace_gate_limits as limits
from tests.helpers.mace_cases import (
    EV,
    GENERAL,
    NONLINEAR,
    NONLINEAR_SCALARS,
    NONLINEAR_TENSORS,
    PUBLISHED_VARIANT,
    TENSORS,
    VECTORS,
    crystal,
    evaluate,
    molecule,
    pair_inputs,
    random_rotation,
    settled_model,
    small_config,
)
from tests.helpers.mace_published_form import PublishedMACE, ordered_products
from tests.helpers.mace_reference import ReferenceMACE, harmonics, silu

CASES = {"crystal": crystal, "molecule": molecule}
VARIANTS = {
    "defaults": {},
    "published variant": PUBLISHED_VARIANT,
    "vectors": VECTORS,
    "tensors": TENSORS,
    "general": GENERAL,
    "nonlinear": NONLINEAR,
    "nonlinear tensors": NONLINEAR_TENSORS,
}


def relative(found, expected):
    """Return the largest error relative to the largest reference value."""
    found, expected = np.asarray(found), np.asarray(expected)
    assert found.shape == expected.shape
    return np.max(np.abs(found - expected)) / np.max(np.abs(expected))


@pytest.fixture(scope="module")
def model():
    return MACEModel(small_config(), seed=3, dtype=mx.float64)


@pytest.fixture(scope="module", params=VARIANTS)
def each_model(request):
    return settled_model(small_config(**VARIANTS[request.param]))


# Gate 1, exact properties.


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize(
    "change", ["rotation", "inversion", "reflection", "translation", "permutation"]
)
def test_gate_1_symmetry(each_model, case, change):
    model = each_model
    numbers, positions, cell = CASES[case]()
    energies, forces, virial = evaluate(model, numbers, positions, cell)
    turn, move, order = np.eye(3), np.zeros(3), np.arange(len(numbers))
    if change == "rotation":
        turn = random_rotation(5)
    elif change == "inversion":
        turn = -np.eye(3)
    elif change == "reflection":
        turn = -random_rotation(6)
    elif change == "translation":
        move = np.array([1.3, -7.7, 2.9])
    else:
        order = np.random.default_rng(2).permutation(len(numbers))
    new_cell = None if cell is None else cell @ turn
    found, turned, strain = evaluate(
        model, numbers[order], positions[order] @ turn + move, new_cell
    )
    limits.check("energy", relative(found, energies[order]), limits.G1_SYMMETRY_RELATIVE)
    limits.check("force", relative(turned, forces[order] @ turn), limits.G1_SYMMETRY_RELATIVE)
    expected = turn.T @ virial @ turn
    limits.check("virial", relative(strain, expected), limits.G1_SYMMETRY_RELATIVE)
    assert np.abs(forces.sum(axis=0)).max() <= limits.G1_SYMMETRY_RELATIVE * np.abs(forces).max()


@pytest.mark.parametrize("case", CASES)
def test_gate_1_forces_and_virial_match_central_differences(each_model, case):
    model = each_model
    numbers, positions, cell = CASES[case]()
    _, forces, virial = evaluate(model, numbers, positions, cell)

    def slope(change, step=1e-3):
        def difference(h):
            values = [np.sum(evaluate(model, numbers, *change(s * h))[0]) for s in (1, -1)]
            return (values[0] - values[1]) / (2 * h)

        return (4 * difference(step / 2) - difference(step)) / 3

    def moved(atom, axis):
        def change(h):
            shifted = positions.copy()
            shifted[atom, axis] += h
            return shifted, cell

        return change

    found = [[-slope(moved(atom, axis)) for axis in range(3)] for atom in range(len(numbers))]
    error = np.abs(np.array(found) - forces).max()
    limits.check("force against differences", error, limits.G1_FORCE_DIFFERENCE)

    def strained(a, b):
        def change(h):
            map_ = np.eye(3)
            map_[a, b] += h
            return positions @ map_, None if cell is None else cell @ map_

        return change

    found = [[-slope(strained(a, b)) for b in range(3)] for a in range(3)]
    limits.check("virial, relative", relative(found, virial), limits.G1_FORCE_DIFFERENCE)


def pair_curve(model):
    """Return the energy of two atoms as a function of their distance, its slope, and the next."""
    species = mx.array([0, 2])
    table = pair_table(build_candidate_graph(np.eye(3)[:2], cutoff=2.0, skin=0.0))
    pairs = stack_pairs([table], atoms=2, pairs=1, width=1, dtype=mx.float64)
    direction = mx.array([[0.48, 0.6, 0.64]], dtype=mx.float64)

    def energy(distance):
        return mx.sum(model.atomic_energies(model.parameters, species, pairs, distance * direction))

    curves = energy, mx.grad(energy), mx.grad(mx.grad(energy))
    return [lambda r, curve=curve: curve(mx.array(r, dtype=mx.float64)).item() for curve in curves]


@pytest.mark.parametrize("name", ["defaults", "vectors", "tensors"])
def test_gate_1_energy_force_and_slope_are_continuous_at_the_cutoff(name):
    model = MACEModel(small_config(**VARIANTS[name]), seed=3, dtype=mx.float64)
    curves = pair_curve(model)
    for name, curve in zip(("energy", "force", "slope"), curves, strict=True):
        inside, outside = (curve(model.cutoff + sign * limits.G1_CUTOFF_OFFSET) for sign in (-1, 1))
        assert name == "energy" or (outside == 0.0 and inside != 0.0)
        limits.check(f"{name} jump", abs(inside - outside), limits.G1_CUTOFF_JUMP)
    # The two atoms interact strongly at a shorter distance.
    assert abs(curves[1](2.0)) > 1e-3


@pytest.mark.parametrize("name", ["published variant", "nonlinear", "nonlinear tensors"])
def test_other_variants_are_continuous_at_the_cutoff(name):
    """Their force slope goes to zero in proportion to the gap.

    The Bessel functions of the plain distance vanish at the cutoff. Those of the transformed
    distance do not, and the biases of a nonlinear radial network do not either. The slope
    therefore misses the limit of gate 1 at the offset of that gate.
    """
    model = settled_model(small_config(**VARIANTS[name]))
    energy, force, slope = pair_curve(model)
    offset = limits.G1_CUTOFF_OFFSET
    for name, curve in (("energy", energy), ("force", force)):
        jump = abs(curve(model.cutoff - offset) - curve(model.cutoff + offset))
        limits.check(f"{name} jump", jump, limits.G1_CUTOFF_JUMP)
    near, nearer = (slope(model.cutoff - gap) for gap in (10 * offset, offset))
    print(f"\n  force slope {nearer:.1e} at the offset of gate 1", end="")
    assert slope(model.cutoff + offset) == 0.0
    assert nearer / near == pytest.approx(0.1, rel=1e-3)


def test_gate_1_a_crystal_equals_its_repeat(each_model):
    model = each_model
    numbers, positions, cell = crystal()
    energies, forces, _ = evaluate(model, numbers, positions, cell)
    shifts = np.array(list(itertools.product(range(2), repeat=3))) @ cell
    repeated = (positions[None] + shifts[:, None]).reshape(-1, 3)
    found, turned, _ = evaluate(model, np.tile(numbers, 8), repeated, 2 * cell)
    error = np.abs(found - np.tile(energies, 8)).max()
    limits.check("supercell energy per atom", error, limits.G1_ADDITIVITY_PER_ATOM)
    assert np.abs(turned - np.tile(forces, (8, 1))).max() <= limits.G1_FORCE_DIFFERENCE


def test_gate_1_distant_molecules_are_additive(each_model):
    model = each_model
    first, second = molecule(1), molecule(2, atoms=5)
    separate = [np.sum(evaluate(model, *part)[0]) for part in (first, second)]
    numbers = np.concatenate([first[0], second[0]])
    positions = np.concatenate([first[1], second[1] + [30.0, 0.0, 0.0]])
    together = np.sum(evaluate(model, numbers, positions)[0])
    error = abs(together - sum(separate)) / len(numbers)
    limits.check("additivity per atom", error, limits.G1_ADDITIVITY_PER_ATOM)


def product_count(l_max, order, output=0, symmetric=True):
    """Count products with an output degree of natural parity with characters of O(3).

    The characters of symmetric powers follow from the power sums. Inversion has the character
    ``(-1)^l`` for each degree. Without ``symmetric``, the order of the densities matters, as in
    the published form.
    """
    angles = (np.arange(4000) + 0.5) * np.pi / 4000
    measure = (1 - np.cos(angles)) / 4000

    def power_sum(k, sign):
        return sum(
            (sign**degree) ** k * np.sin((degree + 0.5) * k * angles) / np.sin(0.5 * k * angles)
            for degree in range(l_max + 1)
        )

    total = 0.0
    for sign in (1, -1):
        p = [power_sum(k, sign) for k in range(1, 4)]
        character = {
            1: p[0],
            2: (p[0] ** 2 + p[1]) / 2,
            3: (p[0] ** 3 + 3 * p[0] * p[1] + 2 * p[2]) / 6,
        }[order]
        if not symmetric:
            character = p[0] ** order
        own = sign**output * np.sin((output + 0.5) * angles) / np.sin(0.5 * angles)
        total += np.sum(measure * character * own) / 2
    assert abs(total - round(total)) < 1e-6
    return round(total)


def product_values(l_max, output, density):
    """Return our products of one output degree for each order, ``(K, samples, orders)``."""
    products = mace._Products(l_max, 3, output)
    values = np.array(products(mx.array(density[..., None], dtype=mx.float64)))[:, :, 0]
    rows = np.repeat(np.arange(products.count), 2 * products.degrees + 1)
    return {
        order: np.array(
            [
                values[:, rows == k]
                for k in range(products.count)
                if (products.degrees[k], products.orders[k]) == (output, order)
            ]
        )
        for order in (1, 2, 3)
    }


DEGREES = [(l_max, output) for l_max in (1, 2, 3) for output in range(min(l_max, 2) + 1)]
# From characters, for harmonics up to degree 3 and one, two and three densities.
COUNTS = {1: (1, 3, 12), 2: (1, 5, 14)}


@pytest.mark.parametrize(("l_max", "output"), DEGREES)
def test_gate_1_product_count_equals_the_character_count(l_max, output):
    density = np.random.default_rng(0).normal(size=(60, (l_max + 1) ** 2))
    for order, values in product_values(l_max, output, density).items():
        expected = product_count(l_max, order, output)
        if l_max == 3:
            known = COUNTS[output][order - 1] if output else limits.G1_PRODUCT_COUNTS[order]
            assert expected == known
        # All functions of one order are independent, and none is missing.
        assert len(values) == expected
        assert np.linalg.matrix_rank(values.reshape(expected, -1)) == expected


@pytest.mark.parametrize(("l_max", "output"), DEGREES)
def test_products_span_the_published_ones(l_max, output):
    """Each path of the published form is a combination of our products of the same order.

    Those paths include partial results of the other parity and of degrees above ``l_max``.
    """
    density = np.random.default_rng(1).normal(size=(40, (l_max + 1) ** 2))
    for order, ours in product_values(l_max, output, density).items():
        tensors = ordered_products(l_max, order, output)
        assert len(tensors) == product_count(l_max, order, output, symmetric=False)
        if not output:
            tensors = tensors[:, None]
        letters = "abc"[:order]
        densities = [density] * order
        factors = ",".join(f"s{letter}" for letter in letters)
        theirs = np.einsum(f"pm{letters},{factors}->psm", tensors, *densities, optimize=True)
        design, expected = (values.reshape(len(values), -1).T for values in (ours, theirs))
        fit = np.linalg.lstsq(design, expected)[0]
        error = np.abs(design @ fit - expected).max() / np.abs(expected).max()
        limits.check(f"order {order}, {len(tensors)} paths", error, limits.G2_OPERATOR_RELATIVE)
        # The published paths reach all of our products as well.
        assert np.linalg.matrix_rank(fit) == len(ours)


# Gate 2, separate NumPy version.


def test_gate_2_edge_basis(each_model):
    model = each_model
    rng = np.random.default_rng(4)
    vectors = rng.normal(size=(30, 3))
    vectors *= rng.uniform(0.7, 1.1 * model.cutoff, (30, 1)) / np.linalg.norm(
        vectors, axis=1, keepdims=True
    )
    species, first, second = rng.integers(0, 3, 9), *rng.integers(0, 9, (2, 30))
    pairs = PairList(mx.array(first), mx.array(second), *[None] * 4)
    given = mx.array(vectors, dtype=mx.float64)
    kinds = mx.array(np.eye(3)[species], dtype=mx.float64)
    basis, envelope, angular, _ = model._edges(mx.array(species), kinds, pairs, given)
    config = model.config
    if config.nonlinear:
        # The first rows have the first atom of each pair as the receiver.
        half, count = len(vectors), config.bessel_functions
        one_hot = np.eye(3)[species]
        given_kinds = np.array(basis)[:, count:]
        first_kinds, second_kinds = one_hot[first], one_hot[second]
        np.testing.assert_array_equal(given_kinds[:half], np.hstack([second_kinds, first_kinds]))
        np.testing.assert_array_equal(given_kinds[half:], np.hstack([first_kinds, second_kinds]))
        basis = (basis[:, :count] * envelope).reshape(2, half, count)
        np.testing.assert_array_equal(np.array(basis[0]), np.array(basis[1]))
        basis = basis[0]
    reference = ReferenceMACE(config, model.parameters)
    expected = [
        reference.basis(species[i], species[j], np.linalg.norm(v))
        for i, j, v in zip(first, second, vectors, strict=True)
    ]
    assert np.count_nonzero(np.all(np.array(basis) == 0, axis=1)) > 0
    # The expanded polynomial of the reference cancels, so its own rounding sets the scale.
    limits.check("radial basis", relative(basis, expected), limits.G2_OPERATOR_RELATIVE)
    expected = [np.concatenate(harmonics(v, config.l_max)) for v in vectors]
    limits.check("harmonics", relative(angular, expected), limits.G2_OPERATOR_RELATIVE)


@pytest.mark.parametrize("case", CASES)
def test_gate_2_layers(each_model, case):
    model = each_model
    reference = ReferenceMACE(model.config, model.parameters)
    numbers, positions, cell = CASES[case]()
    species, pairs, vectors = pair_inputs(model, numbers, positions, cell)
    kinds = np.array(species).tolist()
    edges = [
        (i, j, sign * v)
        for a, b, v in zip(*map(np.array, (pairs.first, pairs.second, vectors)), strict=True)
        for i, j, sign in ((a, b, 1), (b, a, -1))
        if a >= 0
    ]
    one_hot = mx.array(np.eye(3)[kinds], dtype=mx.float64)
    shared = model._edges(species, one_hot, pairs, vectors)
    limit = limits.G2_OPERATOR_RELATIVE

    rng = np.random.default_rng(8)
    highest = model.config.message_degree
    shapes = [(len(numbers), 2 * d + 1, model.config.channels) for d in range(highest + 1)]
    blocks = [rng.normal(size=shape) for shape in shapes]
    for layer, degrees in ((0, 1), (1, highest + 1)):
        weights = mace._Layer(model.parameters, f"layers.{layer}.")
        arrays = [mx.array(block, dtype=mx.float64) for block in blocks[:degrees]]
        density = model._density(weights, arrays, one_hot, shared)
        if model.config.nonlinear:
            expected = reference.gated_density(layer, kinds, blocks[:degrees], edges)
        else:
            expected = reference.density(layer, kinds, blocks[:degrees], edges)
            expected = [block / model.config.mean_neighbors for block in expected]
        limits.check("density", relative(density, np.concatenate(expected, axis=1)), limit)

    chosen = rng.normal(size=(len(kinds), model._products[highest].count, 4))
    messages = model._products[highest].messages(density, mx.array(chosen, dtype=mx.float64))
    assert len(messages) == highest + 1
    used = 0
    for output, message in enumerate(messages):
        products = np.array(
            [reference.products([b[atom] for b in expected], output) for atom in range(len(kinds))]
        )
        table = chosen[:, used : used + products.shape[1], None]
        used += products.shape[1]
        limits.check("products", relative(message, np.sum(table * products, axis=1)), limit)

    features = blocks[0][:, 0]
    given = mx.array(features, dtype=mx.float64)
    if not model.config.nonlinear:
        skip = np.array(model.parameters["layers.1.skip.weight"])
        expected = [skip[z] @ h / math.sqrt(3 * 4) for z, h in zip(kinds, features, strict=True)]
        residual = mace._mix_by_element(given, weights["skip"], one_hot)
        limits.check("residual", relative(residual, expected), limit)
    for layer in (0, 1):
        found = model._readout(model.parameters, layer, given)
        expected = [reference.readout(layer, h) for h in features]
        limits.check(f"readout {layer}", relative(found, expected), limit)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"l_max": 1, "correlation": 3, "layers": 3},
        {"l_max": 2, "correlation": 2, "layers": 1, "cutoff_power": 7},
        {"correlation": 1, "channels": 5, "bessel_functions": 4, "radial_widths": (7,)},
        PUBLISHED_VARIANT,
        {**PUBLISHED_VARIANT, "message_degree": 1},
        {**VECTORS, "l_max": 1, "layers": 3},
        {**TENSORS, "l_max": 2, "layers": 3},
        {**TENSORS, "correlation": 1, "channels": 5},
        GENERAL,
        {
            **GENERAL,
            "first_residual": False,
            "readout": "linear",
            "layers": 1,
            "edge_channels": (7,),
        },
        NONLINEAR,
        NONLINEAR_SCALARS,
        NONLINEAR_TENSORS,
        {**NONLINEAR, "layers": 1, "edge_channels": (), "l_max": 1, "radial_widths": (7,)},
        {**NONLINEAR, "shared_product": False, "readout": "mlp", "correlation": 2, "l_max": 2},
    ],
    ids=["l3 v3 t2", "l1 v3 t3", "l2 v2 t1", "l3 v1 t2", "published variant"]
    + ["vectors, published variant", "vectors, l1 t3", "tensors, l2 t3", "tensors, v1"]
    + ["general", "general, one layer", "nonlinear", "nonlinear scalars", "nonlinear tensors"]
    + ["nonlinear, one layer", "nonlinear, v2"],
)
def test_gate_2_energies(case, changes):
    model = settled_model(small_config(**changes), seed=1)
    numbers, positions, cell = CASES[case]()
    expected = ReferenceMACE(model.config, model.parameters).structure_energies(
        numbers, positions, cell
    )
    found = evaluate(model, numbers, positions, cell)[0]
    limits.check("atomic energies", relative(found, expected), limits.G2_OPERATOR_RELATIVE)


def test_activation_has_unit_second_moment():
    nodes, weights = np.polynomial.hermite_e.hermegauss(120)
    mean_square = np.sum(weights * silu(nodes) ** 2) / math.sqrt(2 * math.pi)
    assert abs(mean_square - 1.0) < 1e-9


# A published standard MACE with scalar messages, converted by a linear map.


@pytest.mark.parametrize("l_max", [1, 2, 3])
def test_ordered_products_have_the_published_count(l_max):
    counts = [len(ordered_products(l_max, order)) for order in (1, 2, 3)]
    triples = [
        t
        for t in itertools.product(range(l_max + 1), repeat=3)
        if sum(t) % 2 == 0 and 2 * max(t) <= sum(t)
    ]
    assert counts == [1, l_max + 1, len(triples)]
    assert l_max < 3 or counts == [1, 4, 23]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize(
    "changes",
    [
        {},
        PUBLISHED_VARIANT,
        {"l_max": 2, "correlation": 2, "layers": 1, "cutoff_power": 6},
    ],
    ids=["residual", "no first residual, Agnesi", "one layer"],
)
def test_published_form_converts_without_loss(case, changes):
    """The published form has random weights. Its forces come from a complex step."""
    published = PublishedMACE(small_config(**changes), seed=4)
    model = MACEModel(published.config, parameters=published.convert(), dtype=mx.float64)
    numbers, positions, cell = CASES[case]()
    energies, forces = published.energies_and_forces(numbers, positions, cell)
    found, turned, _ = evaluate(model, numbers, positions, cell)
    limits.check("energy", relative(found, energies), limits.CONVERSION_RELATIVE)
    limits.check("force", relative(turned, forces), limits.CONVERSION_RELATIVE)


# Graph, settings and files.


def test_pair_table_lists_every_edge_once():
    _, positions, cell = crystal()
    graph = build_candidate_graph(positions, cell, cutoff=4.0, skin=0.0)
    table = pair_table(graph)
    vectors = np.array(graph.edge_vectors(positions, cell, dtype=mx.float64))
    pair_vectors = vectors.reshape(-1, 3)[table.source]
    assert 2 * len(table.first) == table.degree.sum() == int(np.sum(np.array(graph.mask)))
    for atom, slot in np.ndindex(table.slots.shape):
        used = slot < table.degree[atom]
        assert (table.signs[atom, slot] != 0) == used
        if used:
            pair, sign = table.slots[atom, slot], table.signs[atom, slot]
            ends = (table.first[pair], table.second[pair])[:: int(sign)]
            assert ends == (atom, table.neighbors[atom, slot])
            np.testing.assert_array_equal(sign * pair_vectors[pair], vectors[atom, slot])
    joined = stack_pairs([table, table], atoms=9, pairs=2 * len(table.first) + 3, width=40)
    second = slice(len(table.first), 2 * len(table.first))
    np.testing.assert_array_equal(np.array(joined.first)[second], table.first + 4)
    assert np.array(joined.first)[-3:].tolist() == [-1, -1, -1]
    with pytest.raises(ValueError, match="do not fit"):
        stack_pairs([table], atoms=3, pairs=500, width=40)
    sizes = [pad_count(n) for n in range(1, 3000)]
    assert all(n <= size <= max(n + 1, 1.0625 * n + 1) for n, size in enumerate(sizes, start=1))
    assert len(set(sizes)) < 150


@pytest.mark.parametrize(
    "changes",
    [
        {"elements": (8, 1)},
        {"elements": (0,)},
        {"l_max": 4},
        {"l_max": 0},
        {"correlation": 4},
        {"layers": 0},
        {"layers": True},
        {"channels": 0},
        {"radial_widths": ()},
        {"cutoff": -1.0},
        {"mean_neighbors": 0.0},
        {"scale": float("nan")},
        {"reference_energies": (1.0,)},
        {"first_residual": 1},
        {"agnesi_radii": (0.3, 0.7)},
        {"agnesi_radii": (0.3, 0.7, 0.0)},
        {"message_degree": 3},
        {"message_degree": -1},
        {"message_degree": True},
        {"message_degree": 2, "l_max": 1},
        {"nonlinear": 1},
        {"nonlinear": True, "first_residual": False},
        {"edge_channels": (4,)},
        {"edge_channels": (4, 0)},
        {"edge_channels": (4, 2.0)},
        {"shared_product": None},
        {"readout": "network"},
        {"repulsion_radii": (0.3, 0.7)},
        {"repulsion_radii": (0.3, -0.7, 1.0)},
        {"repulsion_scale": 0.0},
        {"repulsion_scale": float("inf")},
    ],
)
def test_config_rejects_invalid_settings(changes):
    with pytest.raises(ValueError, match="must|have"):
        small_config(**changes)


@pytest.mark.parametrize("name", VARIANTS)
def test_config_survives_json(name):
    config = small_config(**VARIANTS[name])
    assert MACEConfig.from_dict(json.loads(json.dumps(config.to_dict()))) == config
    with pytest.raises(ValueError, match="exactly"):
        MACEConfig.from_dict({**config.to_dict(), "extra": 1})


def test_parameters_have_the_documented_layout():
    config = MACEConfig(elements=(1, 6, 7, 8), cutoff=5.0)
    shapes = mace.parameter_shapes(config)
    assert shapes["layers.1.product.weight"] == (4, 13, 128)
    assert shapes["layers.0.radial.3.weight"] == (512, 64)
    by_layer = 4 * 128**2 + 128**2 + (8 + 64 + 64 + 512) * 64 + 4 * 128**2 + 4 * 13 * 128 + 128**2
    readouts = 128 + 16 * 128 + 16
    assert sum(math.prod(s) for s in shapes.values()) == 4 * 128 + 2 * by_layer + readouts
    variant = mace.parameter_shapes(MACEConfig((1, 6, 7, 8), 5.0, first_residual=False))
    assert variant.keys() == shapes.keys() - {"layers.0.skip.weight"}
    assert variant["layers.0.mix.weight"] == (4, 4, 128, 128)
    assert variant["layers.1.mix.weight"] == (4, 128, 128)
    model = MACEModel(small_config())
    wrong = {name: value for name, value in model.parameters.items() if name != "embedding.weight"}
    with pytest.raises(ValueError, match="embedding.weight"):
        MACEModel(model.config, parameters=wrong)
    same = MACEModel(small_config(), seed=0)
    assert all(mx.array_equal(same.parameters[k], v) for k, v in model.parameters.items())


@pytest.mark.parametrize(
    "changes",
    [
        {},
        PUBLISHED_VARIANT,
        {"l_max": 1, "correlation": 2, "layers": 3, "channels": 6},
        VECTORS,
        {**TENSORS, "layers": 3},
        GENERAL,
        NONLINEAR,
        NONLINEAR_TENSORS,
    ],
    ids=["defaults", "published variant", "small", "vectors", "tensors"]
    + ["general", "nonlinear", "nonlinear tensors"],
)
def test_saved_model_is_restored_exactly(tmp_path, changes):
    """One call loads every configuration, with the same energies and forces to the last bit."""
    model = settled_model(small_config(**changes), seed=2, dtype=mx.float32)
    manifest = model.save(tmp_path / "model")
    assert {item["path"] for item in manifest["files"]} == {"config.json", "model.safetensors"}
    loaded = MACEModel.load(tmp_path / "model")
    assert loaded.config == model.config
    assert all(mx.array_equal(loaded.parameters[k], v) for k, v in model.parameters.items())
    for case in CASES.values():
        for found, expected in zip(
            evaluate(loaded, *case()), evaluate(model, *case()), strict=True
        ):
            np.testing.assert_array_equal(found, expected)


def test_damaged_and_existing_packages_are_refused(tmp_path):
    model = MACEModel(small_config(), seed=2)
    model.save(tmp_path / "model")
    with pytest.raises(FileExistsError):
        model.save(tmp_path / "model")
    weights = tmp_path / "model" / "model.safetensors"
    content = bytearray(weights.read_bytes())
    content[-1] ^= 1
    weights.write_bytes(bytes(content))
    with pytest.raises(ArtifactIntegrityError):
        MACEModel.load(tmp_path / "model")


@pytest.mark.parametrize("convention", ["mlx-atomistic.mace.v4", None])
def test_unknown_convention_is_refused(tmp_path, monkeypatch, convention):
    """The checksums of these packages are valid, so only the version can stop them."""
    description = MACEModel(small_config()).describe()
    assert description["convention"] == mace.MACE_CONVENTION == "mlx-atomistic.mace.v1"
    del description["convention"]
    if convention is not None:
        description["convention"] = convention
    monkeypatch.setattr(MACEModel, "describe", lambda self: description)
    MACEModel(small_config()).save(tmp_path / "model")
    with pytest.raises(ValueError, match=f"convention {convention!r}, but .* reads only"):
        MACEModel.load(tmp_path / "model")


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, -0.8599378717516348),
        (PUBLISHED_VARIANT, -1.201485224113718),
        ({**VECTORS, "layers": 3}, -1.1436838754937824),
        ({**TENSORS, "layers": 3}, -0.7372009377769251),
        (GENERAL, -5.279073519849211),
        (NONLINEAR, 1.6941924356160285),
        (NONLINEAR_TENSORS, -3.261109978682095),
    ],
    ids=["defaults", "published variant", "vectors", "tensors"]
    + ["general", "nonlinear", "nonlinear tensors"],
)
def test_conventions_are_frozen(changes, expected):
    """A saved model must keep its energy. If this fails, raise the convention version."""
    config = small_config(**changes)
    shapes = mace.parameter_shapes(config)
    parameters = {
        name: np.cos(1.7 * np.arange(math.prod(shape)) + index).reshape(shape)
        for index, (name, shape) in enumerate(shapes.items())
    }
    model = MACEModel(config, parameters=parameters, dtype=mx.float64)
    energy = np.sum(evaluate(model, *crystal())[0])
    assert energy == pytest.approx(expected, rel=1e-10)


FRESH_PROCESS = """
import json, sys
from mlx_atomistic.mace import MACEForceTerm, MACEModel
structure = json.loads(sys.argv[2])
term = MACEForceTerm(MACEModel.load(sys.argv[1]), structure["numbers"])
energy, forces = term.energy_forces(structure["positions"], structure["cell"])
print(json.dumps([energy.item(), forces.tolist(), sorted(sys.modules)]))
"""


@pytest.mark.parametrize(
    "changes", [{}, VECTORS, NONLINEAR], ids=["scalars", "vectors", "nonlinear"]
)
def test_inference_loads_no_training_code(tmp_path, changes):
    """A new process loads and evaluates a saved model without the trainer and the frames."""
    model = MACEModel(small_config(**changes), seed=2)
    model.save(tmp_path / "model")
    numbers, positions, cell = crystal()
    structure = {"numbers": numbers, "positions": positions, "cell": cell}
    text = json.dumps({name: value.tolist() for name, value in structure.items()})
    process = subprocess.run(
        [sys.executable, "-c", FRESH_PROCESS, str(tmp_path / "model"), text],
        env={**os.environ, "MLX_ATOMISTIC_DEVICE": "cpu"},
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    energy, forces, modules = json.loads(process.stdout)
    training = {"mlip_train", "mlip_graph_train", "mlip_frames"}
    assert not {f"mlx_atomistic.{name}" for name in training} & set(modules)
    expected = MACEForceTerm(model, numbers).energy_forces(positions, cell)
    assert energy == expected[0].item()
    np.testing.assert_array_equal(np.array(forces, dtype=np.float32), np.array(expected[1]))


# Force term.


def test_force_term_units_and_references(model):
    numbers, positions, cell = crystal()
    term = MACEForceTerm(model, numbers)
    energy, forces, virial = term.energy_forces_virial(positions, cell)
    energies, expected, tensor = evaluate(model, numbers, positions, cell)
    assert abs(energy.item() - EV * energies.sum()) < 1e-9
    assert relative(forces, EV * expected) < 1e-14
    assert relative(virial, EV * tensor) < 1e-14
    references = np.array([-7880.0, -2041.0, -13.6, -7880.0])
    np.testing.assert_allclose(
        term.per_atom_energies(positions, cell), EV * (energies + references), rtol=1e-14
    )
    with pytest.raises(ValueError, match="does not support"):
        MACEForceTerm(model, [6, 8])
    with pytest.raises(ValueError, match="shape"):
        term.energy_forces(positions[:2], cell)
    with pytest.raises(RuntimeError, match="cannot be differentiated"):
        mx.grad(lambda x: term.energy_forces(x)[0])(mx.array(positions, dtype=mx.float64))


def test_force_term_follows_moving_atoms(model):
    """A reused list, a rebuilt list and wrapped atoms give the values of a new term."""
    numbers, positions, cell = crystal()
    term = MACEForceTerm(model, numbers, skin=0.4)
    rng = np.random.default_rng(3)
    for step in range(6):
        positions = positions + rng.normal(0, 0.05, positions.shape)
        if step == 3:
            positions[0] += cell[1] - cell[2]
        found = term._derivatives(positions, cell)
        expected = evaluate(model, numbers, positions, cell, skin=0.0)
        assert relative(found[0], expected[0]) < 1e-12
        assert relative(found[1], expected[1]) < 1e-11
    assert 1 < term._graphs.rebuild_count < 6


def test_slab_equals_a_cell_with_a_large_gap(model):
    numbers, positions, cell = crystal()
    wide = cell.copy()
    wide[2] = 12.0 * np.cross(cell[0], cell[1]) / np.linalg.norm(np.cross(cell[0], cell[1]))
    slab = evaluate(model, numbers, positions, wide, pbc=(True, True, False))
    periodic = evaluate(model, numbers, positions, wide)
    bulk = evaluate(model, numbers, positions, cell)
    for found, expected, other in zip(slab, periodic, bulk, strict=True):
        assert relative(found, expected) < 1e-12
        assert relative(other, expected) > 1e-3


def test_ase_calculator(model):
    ase = pytest.importorskip("ase")
    numbers, positions, cell = crystal()
    # ASE coordinates pass through FP32. Values on a coarse grid survive that exactly.
    positions, cell = (np.round(256 * value) / 256 for value in (positions, cell))
    atoms = ase.Atoms(numbers=numbers, positions=positions, cell=cell, pbc=True)
    atoms.calc = MLXCalculator.from_force_terms(MACEForceTerm(model, numbers))
    energies, forces, virial = evaluate(model, numbers, positions, cell)
    factor = EV * KJ_PER_MOL_TO_EV
    assert atoms.get_potential_energy() == pytest.approx(factor * energies.sum(), rel=1e-12)
    np.testing.assert_allclose(atoms.get_forces(), factor * forces, atol=1e-10)
    stress = -0.5 * factor * (virial + virial.T) / np.linalg.det(cell)
    expected = [stress[i] for i in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))]
    np.testing.assert_allclose(atoms.get_stress(), expected, atol=1e-10)


@pytest.mark.parametrize(
    "changes",
    [{}, VECTORS, TENSORS, NONLINEAR],
    ids=["scalars", "vectors", "tensors", "nonlinear"],
)
def test_molecular_dynamics_runs_at_constant_energy(changes):
    numbers, positions, cell = crystal()
    term = MACEForceTerm(MACEModel(small_config(**changes), seed=3), numbers)
    result = simulate_nve(
        mx.array(positions, dtype=mx.float32),
        mx.zeros((4, 3)),
        masses=np.array([28.0, 16.0, 1.0, 28.0]),
        cell=Cell(cell),
        force_terms=term,
        config=SimulationConfig(
            steps=60,
            dt=1e-3,
            kinetic_energy_scale=0.01,
            force_to_acceleration_scale=100.0,
            boltzmann_constant=0.00831446,
        ),
    )
    potential, kinetic = np.array(result.potential_energy), np.array(result.kinetic_energy)
    # The atoms gain kinetic energy, and the sum changes far less.
    assert np.ptp(kinetic) > 0.05
    assert np.ptp(potential + kinetic) < 0.05 * np.ptp(kinetic)


def test_kernel_route_needs_metal(model):
    with contraction_route("kernel"), pytest.raises(RuntimeError, match="FP32"):
        evaluate(model, *molecule())
