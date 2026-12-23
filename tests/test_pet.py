"""Checks of the MLX PET model with random weights. They need no download.

The synthetic model has different widths, three message layers, and two attention layers in
each of them. The trained XS model has none of these, so `test_pet_gates.py` cannot replace
the comparison with the oracle here. The two implementations were written separately.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.core import Cell
from mlx_atomistic.md import (
    SimulationConfig,
    finite_difference_configurational_virial_oracle,
    simulate_nve,
    virial_support_state,
)
from mlx_atomistic.pet import PETForceTerm, PETModel
from mlx_atomistic.tensornet2 import EV_TO_KJ_MOL_CODATA
from tests.helpers import pet_gate_limits as limits
from tests.helpers.pet_numpy_oracle import PETOracle
from tests.helpers.pet_synthetic import synthetic_weights

CELL = np.array([[4.6, 0.0, 0.0], [1.1, 4.3, 0.0], [-0.7, 0.8, 5.1]])
NUMBERS = np.array([8, 1, 14, 6])
POSITIONS = np.array([[0.1, 0.1, 0.0], [0.6, 0.4, 0.2], [0.3, 0.8, 0.6], [0.9, 0.7, 0.8]]) @ CELL
EV = EV_TO_KJ_MOL_CODATA


@pytest.fixture(scope="module")
def weights():
    return synthetic_weights()


def results(term, positions=POSITIONS, cell=CELL):
    """Return energies, forces, and strain derivative in eV and Angstrom."""
    energy, forces, virial = term.energy_forces_virial(positions, cell)
    atoms = term.per_atom_energies(positions, cell)
    composition = np.zeros(len(atoms))
    composition[term._graphs.graph.active_indices] = term._composition
    assert float(energy) == pytest.approx((atoms - composition * EV).sum(), rel=1e-6)
    return atoms / EV, np.array(forces) / EV, -np.array(virial) / EV


def largest(found, expected):
    return np.abs(np.asarray(found) - np.asarray(expected)).max()


@pytest.mark.parametrize("solver", ["polished", "upstream"])
@pytest.mark.parametrize("pbc", [(True, True, True), (False, False, False), (True, False, True)])
def test_synthetic_model_matches_the_oracle(weights, solver, pbc):
    """This is the part of Gate P3 that runs without trained weights."""
    config = weights.config
    widths = {config.d_pet, config.d_node, config.d_head, config.d_feedforward}
    assert len(widths | {2 * config.d_pet, 4 * config.d_pet}) == 6
    assert (config.num_gnn_layers, config.num_attention_layers) == (3, 2)
    assert config.num_neighbors_adaptive != 16
    assert config.attention_temperature != 1.0
    assert config.cutoff_width != config.cutoff_width_adaptive

    oracle = PETOracle(weights, solver)
    edges = oracle.edges(POSITIONS, CELL, pbc)
    term = PETForceTerm(weights, NUMBERS, solver=solver, dtype=mx.float64, pbc=pbc)
    atoms, forces, strain = results(term)
    expected = oracle.atom_energies(NUMBERS, edges, edges.vector).real
    assert largest(atoms, expected) <= limits.P3_ENERGY_PER_ATOM
    assert largest(forces, oracle.forces(NUMBERS, edges)) <= limits.P3_FORCE
    volume = abs(np.linalg.det(CELL))
    expected = oracle.strain_derivative(NUMBERS, edges)
    assert largest(strain, expected) / volume <= limits.P3_STRESS


@pytest.mark.parametrize("solver", ["polished", "upstream"])
def test_atom_cutoffs_match_the_oracle(weights, solver):
    # Rows: no neighbor, one near the largest cutoff, a normal shell, a dense shell, and so
    # many close neighbors that the lower limit of the cutoff holds.
    counts = [0, 1, 14, 40, 100]
    rng = np.random.default_rng(11)
    ranges = [(0, 0), (5.8, 5.8), (1.0, 6.0), (0.9, 3.0), (0.0, 0.02)]
    shape = (len(counts), max(counts))
    distance, mask = np.full(shape, 6.5), np.zeros(shape, dtype=bool)
    for row, (count, (low, high)) in enumerate(zip(counts, ranges, strict=True)):
        distance[row, :count] = rng.uniform(low, high, count)
        mask[row, :count] = True
    model = PETModel(weights, solver=solver, dtype=mx.float64)
    found = np.array(model.atom_cutoffs(mx.array(distance, dtype=mx.float64), mx.array(mask)))
    source = np.nonzero(mask)[0]
    expected = PETOracle(weights, solver).atom_cutoffs(distance[mask], source, len(counts))
    assert largest(found, expected.real) <= 1e-13
    # The limits are fixed fractions of the cutoff and do not follow the neighbor target.
    assert found[0] == pytest.approx(6.0, abs=1e-13)
    assert found[-1] == 6.0 / 16


def test_solver_modes_give_different_forces(weights):
    forces = [
        results(PETForceTerm(weights, NUMBERS, solver=solver, dtype=mx.float64))[1]
        for solver in ("polished", "upstream")
    ]
    assert 1e-7 < largest(*forces) < 1e-2


def test_fp32_stays_close_to_fp64(weights):
    reference = results(PETForceTerm(weights, NUMBERS, dtype=mx.float64))
    found = results(PETForceTerm(weights, NUMBERS))
    # A few hundred rounding steps of the largest value in each tensor.
    for value, exact in zip(found, reference, strict=True):
        assert largest(value, exact) <= 3e-5 * np.abs(exact).max()


@pytest.mark.parametrize("dtype", [mx.float32, mx.float64])
@pytest.mark.parametrize(
    "positions",
    [
        [[0, 0, 0], [0, 0, 0], [1.1, 0, 0]],
        [[0, 0, 0], [1e-25, 0, 0], [1.1, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [50, 0, 0]],
        [[0, 0, 0], [50, 0, 0], [0, 50, 0]],
        [[0, 0, 0], [6.0, 0, 0], [0, 6.0 - 1e-7, 0]],
        [[0, 0, 0], [6.4, 0, 0], [0, 6.2, 0]],
    ],
    ids=["same point", "almost same point", "far pair", "isolated", "at the cutoff", "in the skin"],
)
def test_unusual_geometry_gives_finite_results(weights, dtype, positions):
    term = PETForceTerm(weights, [6, 8, 1], dtype=dtype)
    for value in term.energy_forces_virial(np.array(positions, dtype=float)):
        assert np.isfinite(np.array(value)).all()


def test_every_distance_gives_finite_derivatives(weights):
    term = PETForceTerm(weights, [6, 8, 1])
    for distance in np.concatenate([np.linspace(0.01, 6.6, 200), 6 - 10.0 ** -np.arange(1, 9)]):
        positions = np.array([[0, 0, 0], [1.2, 0, 0], [0, distance, 0]])
        for value in term.energy_forces_virial(positions):
            assert np.isfinite(np.array(value)).all(), distance


def test_isolated_atom_has_energy_and_no_force(weights):
    oracle = PETOracle(weights, "polished")
    edges = oracle.edges(np.zeros((1, 3)), np.eye(3), (False,) * 3)
    term = PETForceTerm(weights, [14], dtype=mx.float64)
    atoms, forces, strain = results(term, np.zeros((1, 3)), None)
    expected = oracle.atom_energies(np.array([14]), edges, edges.vector).real
    assert largest(atoms, expected) <= limits.P3_ENERGY_PER_ATOM
    assert not forces.any()
    assert not strain.any()


def cluster():
    """Return 27 atoms in a dense block."""
    grid = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing="ij"), -1).reshape(-1, 3)
    return 1.3 * grid + np.random.default_rng(3).normal(0, 0.05, (27, 3))


def test_rejected_edges_carry_force(weights):
    # The last atom has few neighbors and a wide cutoff. It counts atoms of the block that
    # are too far away to be kept, because their own cutoffs are short.
    positions = np.vstack([cluster(), [1.3, 1.3, 7.0]])
    numbers = np.resize(NUMBERS, 28)
    term = PETForceTerm(weights, numbers, dtype=mx.float64)
    graph, vectors, _, gradient = term._evaluate(positions, None, derivative=True)
    distance = mx.linalg.norm(vectors, axis=-1)
    radius = term.model.atom_cutoffs(distance, graph.mask)
    rejected = graph.mask & (distance > 0.5 * (radius[:, None] + radius[graph.neighbors]))
    sizes = mx.abs(gradient).max(axis=-1)
    assert mx.where(rejected, sizes, 0).max().item() > 1e-2
    assert mx.where(graph.mask, 0, sizes).max().item() == 0
    oracle = PETOracle(weights, "polished")
    expected = oracle.forces(numbers, oracle.edges(positions, np.eye(3), (False,) * 3))
    assert largest(results(term, positions, None)[1], expected) <= limits.P3_FORCE


def test_kept_edges_never_overflow_the_array(weights):
    positions, numbers = cluster(), np.resize(NUMBERS, 27)
    term = PETForceTerm(weights, numbers, dtype=mx.float64)
    assert term._capacity == 16
    atoms, forces, _ = results(term, positions, None)
    assert term._capacity == 32
    oracle = PETOracle(weights, "polished")
    edges = oracle.edges(positions, np.eye(3), (False,) * 3)
    expected = oracle.atom_energies(numbers, edges, edges.vector).real
    assert largest(atoms, expected) <= limits.P3_ENERGY_PER_ATOM
    # Extra empty slots do not change the result, and the width does not shrink again.
    wide = PETForceTerm(weights, numbers, dtype=mx.float64)
    wide._capacity = 96
    wide_atoms, wide_forces, _ = results(wide, positions, None)
    assert wide._capacity == 96
    assert largest(wide_atoms, atoms) <= limits.P6_ENERGY_PER_ATOM
    assert largest(wide_forces, forces) <= limits.P6_FORCE


def test_reused_graph_gives_the_result_of_a_new_one(weights):
    rng = np.random.default_rng(5)
    term = PETForceTerm(weights, NUMBERS, dtype=mx.float64)
    positions, cell = POSITIONS.copy(), CELL.copy()
    for _ in range(12):
        positions = positions + rng.normal(0, 0.04, positions.shape)
        positions[rng.integers(4)] += rng.integers(-1, 2, 3) @ cell
        strain = np.eye(3) + rng.normal(0, 0.003, (3, 3))
        positions, cell = positions @ strain, cell @ strain
        found = results(term, positions, cell)
        fresh = results(PETForceTerm(weights, NUMBERS, dtype=mx.float64), positions, cell)
        for value, expected in zip(found, fresh, strict=True):
            assert largest(value, expected) <= 1e-10
    assert 1 < term._graphs.rebuild_count < 12


def test_only_active_atoms_enter_the_model(weights):
    # Element 79 is not supported, which is allowed for an inactive atom.
    numbers = np.array([79, 6, 8, 1, 14])
    positions = np.vstack([POSITIONS.mean(axis=0), POSITIONS[[3, 0, 1, 2]]])
    active = np.array([2, 3, 4, 1])
    term = PETForceTerm(weights, numbers, active_indices=active, dtype=mx.float64)
    atoms, forces, strain = results(term, positions)
    alone = results(PETForceTerm(weights, NUMBERS, dtype=mx.float64))
    assert largest(atoms[active], alone[0]) <= limits.P6_ENERGY_PER_ATOM
    assert largest(forces[active], alone[1]) <= limits.P6_FORCE
    assert largest(strain, alone[2]) <= 1e-9
    assert atoms[0] == 0
    assert not forces[0].any()


def test_later_changes_of_caller_arrays_have_no_effect(weights):
    active, pbc, numbers = np.array([0, 1, 2]), np.array([True, True, True]), NUMBERS.copy()
    term = PETForceTerm(weights, numbers, active_indices=active, pbc=pbc, dtype=mx.float64)
    active[:], pbc[:], numbers[:] = [0, 1, 3], False, 1
    np.testing.assert_array_equal(term.atomic_numbers, NUMBERS)
    fresh = PETForceTerm(weights, NUMBERS, active_indices=[0, 1, 2], dtype=mx.float64)
    for value, expected in zip(results(term), results(fresh), strict=True):
        assert largest(value, expected) == 0


def test_energies_are_in_kj_per_mol_and_include_the_composition(weights):
    term = PETForceTerm(weights, NUMBERS, dtype=mx.float64)
    energy, forces = term.energy_forces(POSITIONS, CELL)
    total = term.per_atom_energies(POSITIONS, CELL).sum()
    # Composition energies of the synthetic model for O, H, Si, and C.
    composition = -3.0 - 1.5 + 0.125 + 2.25
    assert total - energy.item() == pytest.approx(composition * 96.48533212331002, abs=1e-9)
    single = PETForceTerm(weights, NUMBERS)
    energy, forces = single.energy_forces(mx.array(POSITIONS, dtype=mx.float32), Cell(CELL))
    assert (energy.dtype, energy.shape) == (mx.float32, ())
    assert (forces.dtype, forces.shape) == (mx.float32, (4, 3))
    assert single.per_atom_energies(POSITIONS, CELL).dtype == np.float64


def test_energy_is_summed_in_fp64(weights):
    numbers = np.resize(NUMBERS, 27)
    term = PETForceTerm(weights, numbers)
    energy, _ = term.energy_forces(cluster(), None)
    atoms = term.per_atom_energies(cluster(), None) - term._composition * EV
    assert energy.item() == np.float32(atoms.sum())
    # Here a sum in FP32 gives another value, so the check above is not empty.
    assert mx.sum(mx.array(atoms / EV, dtype=mx.float32)).item() * EV != energy.item()


def test_molecular_virial_matches_rigid_molecule_strain(weights):
    molecules = np.array([0, 0, 1, 1])
    term = PETForceTerm(weights, NUMBERS, dtype=mx.float64)
    found = np.array(term.analytic_virial_tensor(POSITIONS, cell=CELL, molecule_ids=molecules))
    centers = np.array([POSITIONS[molecules == index].mean(axis=0) for index in molecules])
    expected = np.zeros((3, 3))
    for row, column in np.ndindex(3, 3):

        def energy(size, row=row, column=column):
            strain = np.zeros((3, 3))
            strain[row, column] = size
            moved = POSITIONS + centers @ strain
            return term.per_atom_energies(moved, CELL @ (np.eye(3) + strain)).sum()

        full = (energy(2.5e-4) - energy(-2.5e-4)) / 5e-4
        half = (energy(1.25e-4) - energy(-1.25e-4)) / 2.5e-4
        expected[row, column] = -(4 * half - full) / 3
    assert largest(found, expected) <= limits.P5_RELATIVE * np.abs(expected).max()
    atomic = np.array(term.analytic_virial_tensor(POSITIONS, cell=CELL))
    assert largest(found, atomic) > 1.0


def test_md_code_accepts_the_virial(weights):
    cell = Cell(np.array([5.0, 5.4, 5.8]))
    positions = mx.array(POSITIONS, dtype=mx.float32)
    term = PETForceTerm(weights, NUMBERS)
    assert virial_support_state(term) == "analytic"
    _, forces = term.energy_forces(positions, cell)
    for molecules in (None, np.array([0, 0, 1, 1])):
        expected = np.diag(
            finite_difference_configurational_virial_oracle(
                positions, forces, (term,), cell=cell, pairs=None, molecule_ids=molecules
            )
        )
        found = term.analytic_virial_tensor(positions, cell=cell, molecule_ids=molecules)
        # The reference uses FP32 energies and one step of 1e-3, so it is only rough.
        assert largest(np.diag(np.array(found)), expected) <= 5e-3 * np.abs(expected).max()


def test_short_nve_run_conserves_energy(weights):
    term = PETForceTerm(weights, NUMBERS)
    result = simulate_nve(
        mx.array(POSITIONS, dtype=mx.float32),
        mx.zeros((4, 3)),
        masses=np.array([16.0, 1.0, 28.0, 12.0]),
        cell=Cell(CELL),
        force_terms=term,
        config=SimulationConfig(
            steps=40, dt=5e-5, kinetic_energy_scale=0.01, force_to_acceleration_scale=100.0
        ),
    )
    kinetic, total = np.array(result.kinetic_energy), np.array(result.total_energy)
    assert kinetic[-1] > 10.0
    assert np.ptp(total) < 5e-3 * kinetic[-1]


@pytest.mark.parametrize("wrap", [mx.grad, lambda function: mx.compile(function)])
def test_tracing_the_term_is_an_error(weights, wrap):
    # Without the explicit refusal, the gradient would silently be zero.
    term = PETForceTerm(weights, [6, 8])
    positions = mx.array([[0.0, 0, 0], [1.2, 0, 0]])
    with pytest.raises((RuntimeError, ValueError), match="differentiated|eval"):
        mx.eval(wrap(lambda x: term.energy_forces(x)[0])(positions))
    with pytest.raises(RuntimeError, match="energy_forces_virial"):
        mx.grad(lambda h: term.energy_forces(np.array(positions), Cell(h))[0])(8.0 * mx.eye(3))
    with pytest.raises(RuntimeError, match="energy_forces_virial"):
        mx.jvp(lambda x: term.energy_forces(x)[0], [positions], [mx.ones_like(positions)])


def test_invalid_input_is_rejected(weights):
    with pytest.raises(ValueError, match="solver"):
        PETModel(weights, solver="exact")
    with pytest.raises(ValueError, match="dtype"):
        PETModel(weights, dtype=mx.float16)
    with pytest.raises(ValueError, match=r"atomic numbers \[7, 79\]"):
        PETForceTerm(weights, [6, 79, 7])
    for numbers in ([], [[6]], [6.0]):
        with pytest.raises(ValueError, match="atomic_numbers"):
            PETForceTerm(weights, numbers)
    for active in ([2], [-1], [0, 0], []):
        with pytest.raises(ValueError, match="active_indices"):
            PETForceTerm(weights, [6, 8], active_indices=active)
    for skin in (-0.1, np.nan):
        with pytest.raises(ValueError, match="skin"):
            PETForceTerm(weights, [6, 8], skin=skin)
    with pytest.raises(ValueError, match="pbc"):
        PETForceTerm(weights, [6, 8], pbc=[True])
    term = PETForceTerm(weights, [6, 8])
    with pytest.raises(ValueError, match="shape"):
        term.energy_forces(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="finite"):
        term.energy_forces(np.full((2, 3), np.nan))
