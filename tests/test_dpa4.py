"""CPU checks of the DPA-4.5 network with small random weights. They need no download.

The official implementation evaluated the same random network in FP64. Its widths and degrees
differ from those of the trained checkpoint, so these tests also cover the size rules.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.core import Cell
from mlx_atomistic.dpa4 import DPA4Config, DPA4ForceTerm, DPA4Model, harmonic_tables
from mlx_atomistic.mlip_graph import build_candidate_graph
from tests.helpers.dpa4_reference import (
    EV,
    FINITE_DIFFERENCE_FORCE_LIMIT,
    FINITE_DIFFERENCE_STEP,
    check_limits,
    differences,
    random_rotation,
    read_reference,
    results,
)
from tests.helpers.dpa4_synthetic import (
    CONFIG,
    UNCOVERED_ELEMENT,
    content_digest,
    harmonics,
    synthetic_weights,
)

REFERENCE = read_reference("synthetic")
MOLECULE, CRYSTAL = REFERENCE["cases"]["acetamide"], REFERENCE["cases"]["mgo"]


@pytest.fixture(scope="module")
def weights():
    return synthetic_weights()


@pytest.fixture(scope="module")
def exact():
    """Weights without the FP32 rounding of the grid tables."""
    return synthetic_weights(exact_grids=True)


def term_for(weights, case, dtype=mx.float64, **options):
    return DPA4ForceTerm(weights, case["numbers"], task=case["task"], dtype=dtype, **options)


def energy(weights, case, positions, cell):
    term = term_for(weights, case)
    cell = None if cell is None else np.asarray(cell)
    return term.per_atom_energies(np.asarray(positions), cell).sum() / EV


# --- Comparison with the official implementation --------------------------------------------


def test_reference_belongs_to_these_weights(weights):
    assert content_digest(weights) == REFERENCE["content_sha256"]


@pytest.mark.parametrize("name", sorted(REFERENCE["cases"]))
def test_network_matches_the_official_implementation(weights, name):
    check_limits(differences(weights, REFERENCE["cases"][name], mx.float64), mx.float64)


@pytest.mark.parametrize("name", sorted(REFERENCE["cases"]))
def test_fp32_stays_close_to_fp64(weights, name):
    case = REFERENCE["cases"][name]
    options = {"charge": case["charge"], "spin_multiplicity": case["spin_multiplicity"]}
    exact, found = (
        results(term_for(weights, case, dtype, **options), case["positions"], case["cell"])
        for dtype in (mx.float64, mx.float32)
    )
    # A few hundred rounding steps of the largest value in each tensor.
    for key, value in exact.items():
        assert np.abs(found[key] - value).max() <= 3e-5 * np.abs(value).max()


# --- Harmonics ------------------------------------------------------------------------------


def test_harmonics_follow_the_addition_theorem():
    rng = np.random.default_rng(3)
    first, second = (v / np.linalg.norm(v, axis=1)[:, None] for v in rng.normal(size=(2, 20, 3)))
    left, right = harmonics(first, 4), harmonics(second, 4)
    cosine = np.sum(first * second, axis=1)
    for degree in range(5):
        block = slice(degree**2, (degree + 1) ** 2)
        expected = np.polynomial.legendre.legval(cosine, np.eye(5)[degree])
        np.testing.assert_allclose(
            np.sum(left[:, block] * right[:, block], axis=1), expected, atol=1e-13
        )
    # The upstream order and signs of degree 1.
    np.testing.assert_allclose(left[:, 1:4], first[:, [1, 2, 0]] * [1, 1, -1], atol=1e-15)


def test_harmonic_gradients_match_finite_differences():
    exponents, values, gradients = harmonic_tables(4)
    points = np.random.default_rng(4).uniform(-1, 1, (6, 3))

    def evaluate(at, table):
        return np.tensordot(np.prod(at[:, None] ** exponents, axis=-1), table, axes=1)

    for axis in range(3):
        step = 1e-5 * np.eye(3)[axis]
        numeric = (evaluate(points + step, values) - evaluate(points - step, values)) / 2e-5
        np.testing.assert_allclose(evaluate(points, gradients)[:, axis], numeric, atol=1e-8)


# --- Symmetry, derivatives and limits -------------------------------------------------------


@pytest.mark.parametrize("case", [MOLECULE, CRYSTAL], ids=["molecule", "crystal"])
def test_rotation_inversion_and_order_of_atoms(exact, case):
    rng = np.random.default_rng(5)
    positions = np.array(case["positions"])
    cell = None if case["cell"] is None else np.array(case["cell"])
    base = results(term_for(exact, case), positions, cell)
    for sign in (1, -1):
        matrix = sign * random_rotation(rng)
        order = rng.permutation(len(positions))
        moved = {**case, "numbers": np.array(case["numbers"])[order]}
        found = results(
            term_for(exact, moved),
            positions[order] @ matrix.T + 0.7,
            None if cell is None else cell @ matrix.T,
        )
        scale = np.abs(base["virial"]).max()
        np.testing.assert_allclose(found["atoms"], base["atoms"][order], atol=1e-10)
        np.testing.assert_allclose(found["force"], base["force"][order] @ matrix.T, atol=1e-10)
        np.testing.assert_allclose(
            found["virial"], matrix @ base["virial"] @ matrix.T, atol=1e-11 * scale
        )


def test_bond_along_every_axis_gives_one_energy(exact):
    # The frame of a bond switches formula at z = 0 and would be singular at one pole.
    case = {"numbers": [8, 1], "task": "molecules"}
    axes = np.concatenate([np.eye(3), -np.eye(3), [[0.6, 0.8, 1e-9], [0.6, 0.8, -1e-9]]])
    found = [results(term_for(exact, case), [[0, 0, 0], 1.1 * axis]) for axis in axes]
    for axis, value in zip(axes, found, strict=True):
        np.testing.assert_allclose(value["atoms"], found[0]["atoms"], atol=1e-11)
        np.testing.assert_allclose(
            value["force"], np.outer(found[0]["force"][:, 0], axis), atol=1e-10
        )


def test_forces_and_virial_are_derivatives_of_the_energy(weights):
    positions, cell = np.array(CRYSTAL["positions"]), np.array(CRYSTAL["cell"])
    found = results(term_for(weights, CRYSTAL), positions, cell)
    step = FINITE_DIFFERENCE_STEP
    for atom, axis in ((0, 0), (3, 2), (7, 1)):
        shift = np.zeros_like(positions)
        shift[atom, axis] = step
        change = energy(weights, CRYSTAL, positions + shift, cell)
        change -= energy(weights, CRYSTAL, positions - shift, cell)
        assert found["force"][atom, axis] == pytest.approx(
            -change / (2 * step), abs=FINITE_DIFFERENCE_FORCE_LIMIT
        )
    for row, column in ((0, 0), (0, 1), (2, 1)):
        strain = np.zeros((3, 3))
        strain[row, column] = step
        plus, minus = np.eye(3) + strain, np.eye(3) - strain
        change = energy(weights, CRYSTAL, positions @ plus, cell @ plus)
        change -= energy(weights, CRYSTAL, positions @ minus, cell @ minus)
        # The strain moves every edge, so the limit follows the size of the virial.
        scale = np.abs(found["virial"]).max()
        assert found["virial"][row, column] == pytest.approx(-change / (2 * step), abs=1e-6 * scale)


def test_supercell_has_the_energy_of_its_cells(weights):
    case = REFERENCE["cases"]["si_primitive"]
    positions, cell = np.array(case["positions"]), np.array(case["cell"])
    once = results(term_for(weights, case), positions, cell)
    double = {**case, "numbers": case["numbers"] * 2}
    stretched = np.diag([1, 2, 1]) @ cell
    twice = results(
        term_for(weights, double), np.concatenate([positions, positions + cell[1]]), stretched
    )
    np.testing.assert_allclose(twice["atoms"], np.tile(once["atoms"], 2), atol=1e-11)
    np.testing.assert_allclose(twice["force"], np.tile(once["force"], (2, 1)), atol=1e-11)


def test_interaction_vanishes_smoothly_at_the_cutoff(weights):
    case = {"numbers": [8, 6], "task": "molecules"}
    alone = np.array([weights.element_energies[0, z - 1] for z in case["numbers"]])
    size = []
    for gap in (0.4, 0.2, 0.1, 0.0, -0.1):
        found = results(term_for(weights, case), [[0, 0, 0], [CONFIG.cutoff - gap, 0, 0]])
        size.append((np.abs(found["atoms"] - alone).max(), np.abs(found["force"]).max()))
    # The envelope starts with the fourth power of the gap, and the force with the third.
    for near, far in ((1, 0), (2, 1)):
        assert size[near][0] < size[far][0] / 10
        assert size[near][1] < size[far][1] / 5
    np.testing.assert_allclose(size[3:], 0.0, atol=1e-12)


def test_isolated_atom_has_its_table_energy(weights):
    numbers = [8, 14]
    for row, task in enumerate(CONFIG.tasks):
        found = results(term_for(weights, {"numbers": numbers, "task": task}), [[0] * 3, [50] * 3])
        table = weights.element_energies[row, np.array(numbers) - 1]
        output = np.abs(found["atoms"] - table)
        # The second task keeps the network output of the isolated atom.
        assert (output < 1e-12).all() if row == 0 else (output > 1e-3).all()
        np.testing.assert_array_equal(found["force"], 0.0)


@pytest.mark.parametrize("dtype", [mx.float32, mx.float64])
def test_unusual_geometry_gives_finite_results(weights, dtype):
    case = {"numbers": [6, 8, 1], "task": "molecules"}
    cutoff = CONFIG.cutoff
    for positions in (
        [[0, 0, 0], [0, 0, 0], [1.1, 0, 0]],
        [[0, 0, 0], [1e-25, 0, 0], [1.1, 0, 0]],
        [[0, 0, 0], [cutoff, 0, 0], [0, cutoff - 1e-7, 0]],
        [[0, 0, 0], [cutoff + 0.2, 0, 0], [0, 50, 0]],
    ):
        for value in results(term_for(weights, case, dtype), positions).values():
            assert np.isfinite(value).all()


def test_reused_graph_gives_the_result_of_a_new_one(weights):
    rng = np.random.default_rng(6)
    positions, cell = np.array(CRYSTAL["positions"]), np.array(CRYSTAL["cell"])
    term = term_for(weights, CRYSTAL)
    for scale in (0.0, 0.05, 0.6):
        moved = positions + rng.normal(0, scale, positions.shape) if scale else positions
        fresh = results(term_for(weights, CRYSTAL), moved, cell)
        for key, value in results(term, moved, cell).items():
            np.testing.assert_allclose(value, fresh[key], atol=1e-10)


def test_charge_and_multiplicity_change_the_energy(weights):
    states = [(0, 1), (1, 1), (0, 3), (-1, 2)]
    found = {
        round(
            float(
                results(
                    term_for(weights, MOLECULE, charge=charge, spin_multiplicity=multiplicity),
                    MOLECULE["positions"],
                )["atoms"].sum()
            ),
            6,
        )
        for charge, multiplicity in states
    }
    assert len(found) == len(states)


# --- Units and refusals ---------------------------------------------------------------------


def test_energy_is_the_total_without_the_element_energies(weights):
    term = term_for(weights, CRYSTAL)
    positions, cell = np.array(CRYSTAL["positions"]), np.array(CRYSTAL["cell"])
    value, forces = term.energy_forces(positions, cell)
    elements = weights.element_energies[1, np.array(CRYSTAL["numbers"]) - 1].sum()
    assert float(value) == pytest.approx((CRYSTAL["energy"] - elements) * EV, rel=1e-10)
    np.testing.assert_allclose(np.array(forces) / EV, CRYSTAL["forces"], atol=1e-9)
    # A Cell holds its matrix in FP32, so compare it with that matrix.
    box = Cell(cell)
    rounded, _ = term.energy_forces(positions, np.array(box.matrix, dtype=np.float64))
    assert float(term.energy_forces(positions, box)[0]) == pytest.approx(float(rounded), rel=1e-14)


def test_short_neighbor_list_is_refused(weights):
    model = DPA4Model(weights, dtype=mx.float64)
    positions, cell = np.array(CRYSTAL["positions"]), np.array(CRYSTAL["cell"])
    species = mx.array(np.array(CRYSTAL["numbers"]) - 1)

    def evaluate(cutoff):
        graph = build_candidate_graph(positions, cell, cutoff=cutoff)
        vectors = graph.edge_vectors(positions, cell, dtype=mx.float64)
        return model.atom_energies(species, graph, vectors, 128, task="crystals")

    with pytest.raises(ValueError, match="neighbor list covers 4.4"):
        evaluate(CONFIG.cutoff - 0.1)
    outputs = np.array(evaluate(CONFIG.cutoff))
    elements = weights.element_energies[1, np.array(CRYSTAL["numbers"]) - 1]
    np.testing.assert_allclose(outputs + elements, CRYSTAL["atom_energies"], atol=1e-9)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"task": "OMol25"}, "task must be one of"),
        ({"atomic_numbers": [8, UNCOVERED_ELEMENT]}, r"no reference energy for .*\[118\]"),
        ({"atomic_numbers": [0]}, "between 1 and 118"),
        ({"atomic_numbers": []}, "atomic_numbers"),
        ({"atomic_numbers": [6.0]}, "atomic_numbers"),
        ({"charge": 100}, "charge"),
        ({"charge": 1.0}, "charge"),
        ({"spin_multiplicity": 0}, "spin_multiplicity"),
        ({"spin_multiplicity": 100}, "spin_multiplicity"),
        ({"dtype": mx.float16}, "dtype"),
        ({"pbc": [True]}, "pbc"),
        ({"skin": -0.1}, "skin"),
    ],
)
def test_invalid_options_are_rejected(weights, changes, message):
    options = {"atomic_numbers": [8, 1], "task": "molecules", **changes}
    with pytest.raises(ValueError, match=message):
        DPA4ForceTerm(weights, options.pop("atomic_numbers"), **options)


def test_invalid_positions_are_rejected(weights):
    term = DPA4ForceTerm(weights, [8, 1], task="molecules")
    with pytest.raises(ValueError, match="shape"):
        term.energy_forces(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="finite"):
        term.energy_forces(np.full((2, 3), np.nan))


@pytest.mark.parametrize(
    "changes",
    [
        {"degrees": (3, 1)},
        {"degrees": ()},
        {"mixing_layers": (1,)},
        {"channels": 0},
        {"tasks": ()},
        {"cutoff": float("nan")},
        {"density_floor": 0.0},
    ],
)
def test_unsupported_sizes_are_rejected(changes):
    with pytest.raises(ValueError, match="must"):
        DPA4Config(**{**CONFIG.__dict__, **changes})


def test_mlx_cannot_differentiate_through_the_term(weights):
    # Without the explicit refusal, the gradient would silently be zero.
    term = DPA4ForceTerm(weights, [8, 1], task="molecules")
    positions = mx.array([[0.0, 0, 0], [1.1, 0, 0]])
    with pytest.raises(RuntimeError, match="energy_forces_virial"):
        mx.eval(mx.grad(lambda x: term.energy_forces(x)[0])(positions))


def test_every_evaluation_reserves_its_memory(weights, monkeypatch):
    term = term_for(weights, CRYSTAL, mx.float32)
    reserved = []
    monkeypatch.setattr(term.model._inference_admission, "check", reserved.append)
    results(term, CRYSTAL["positions"], CRYSTAL["cell"])
    slots = len(CRYSTAL["numbers"]) * term._capacity
    # One reservation for the derivative and one for the energies.
    assert len(reserved) == 2
    assert min(reserved) >= 4 * slots * term.model._floats_per_edge

    def refuse(size):
        raise MemoryError(f"no room for {size} bytes")

    monkeypatch.setattr(term.model._inference_admission, "check", refuse)
    with pytest.raises(MemoryError, match="no room"):
        term.energy_forces(np.array(CRYSTAL["positions"]), np.array(CRYSTAL["cell"]))
