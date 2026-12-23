"""Contract of the AceFF solute term, checked on the CPU with synthetic weights."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.artifacts import build_mlx_system_from_artifact
from mlx_atomistic.core import Cell
from mlx_atomistic.md import SimulationConfig, simulate_npt, simulate_nve
from mlx_atomistic.mlmm import AceFFSoluteForceTerm, SoluteGeometryError
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.prep.mlmm import strip_solute_internal_terms
from mlx_atomistic.tensornet2 import AceFFForceTerm, TensorNet2Config, TensorNet2Weights
from mlx_atomistic.units import MDUnitSystem
from tests.helpers.mlmm_alanine import (
    REAL_CUTOFF,
    SOLUTE,
    artifact_from_disk,
    load_full_system,
    solute_atomic_numbers,
)
from tests.helpers.tensornet2_numpy_oracle import (
    make_synthetic_tensornet2_fixture,
    tensornet2_numpy_forces_fd,
)

EV = 96.48533212331002
BOX = np.array([30.0, 32.0, 34.0])
ATOM_COUNT = 40
# The solute is scattered over the system and out of order on purpose.
ACTIVE = np.random.default_rng(3).permutation(ATOM_COUNT)[: SOLUTE.size]
OTHERS = np.setdiff1d(np.arange(ATOM_COUNT), ACTIVE)
ENERGY_LIMIT_EV = 1.0e-5
FORCE_LIMIT_EV_ANGSTROM = 5.0e-4


@pytest.fixture(scope="module")
def alanine():
    return load_full_system()


@pytest.fixture(scope="module")
def synthetic():
    raw, state = make_synthetic_tensornet2_fixture(seed=13, coulomb_cutoff=None)
    config = TensorNet2Config.from_mapping(raw)
    arrays = {name: mx.array(np.asarray(value, np.float32)) for name, value in state.items()}
    return config, TensorNet2Weights.from_state_dict(arrays, config), raw, state


@pytest.fixture(scope="module")
def solute(alanine):
    """Return centered solute coordinates, atomic numbers and local bonds."""

    molecule = np.asarray(alanine.positions, dtype=np.float64)[SOLUTE]
    bonds = np.asarray(alanine.bonds)
    bonds = bonds[np.all(bonds < SOLUTE.size, axis=1)]
    return molecule - molecule.mean(axis=0), solute_atomic_numbers(alanine), bonds


def _model(synthetic, solute, **overrides):
    settings = {"coulomb_cutoff": None, "remove_ref_energy": True, **overrides}
    return AceFFForceTerm(synthetic[1], synthetic[0], solute[1], **settings)


def _term(synthetic, solute, *, length_unit="angstrom", model=None, **overrides):
    length = 0.1 if length_unit == "nanometer" else 1.0
    settings = {
        "active_indices": ACTIVE,
        "solute_bonds": ACTIVE[solute[2]],
        "atom_count": ATOM_COUNT,
        "real_cutoff": REAL_CUTOFF * length,
        "units": MDUnitSystem(coordinates=length_unit),
        **overrides,
    }
    return AceFFSoluteForceTerm(model or _model(synthetic, solute), **settings)


def _system(solute, center=(0.5, 0.5, 0.5)) -> np.ndarray:
    """Place the solute at a fractional box position among unrelated atoms."""

    positions = np.random.default_rng(4).uniform(0.0, 1.0, size=(ATOM_COUNT, 3)) * BOX
    positions[ACTIVE] = solute[0] + np.asarray(center) * BOX
    return positions


def _evaluate(term, positions, box=BOX):
    energy, forces = term.energy_forces(
        mx.array(positions.astype(np.float32)), Cell.orthorhombic(box)
    )
    return energy.item(), np.asarray(forces, dtype=np.float64)


def test_energy_and_forces_are_converted_and_scattered(synthetic, solute):
    positions = _system(solute)
    model = _model(synthetic, solute)
    model_energy, model_forces = model.energy_forces(mx.array(positions[ACTIVE], mx.float32))
    energy, forces = _evaluate(_term(synthetic, solute, model=model), positions)
    assert energy == pytest.approx(EV * model_energy.item(), abs=EV * ENERGY_LIMIT_EV)
    np.testing.assert_allclose(
        forces[ACTIVE], EV * np.asarray(model_forces), atol=EV * FORCE_LIMIT_EV_ANGSTROM
    )
    assert np.abs(forces[ACTIVE]).max() > 1.0
    assert np.all(forces[OTHERS] == 0.0)


def test_nanometer_forces_carry_both_unit_factors(synthetic, solute):
    positions = _system(solute)
    model = _model(synthetic, solute)
    _, model_forces = model.energy_forces(mx.array(positions[ACTIVE], mx.float32))
    energy, _ = _evaluate(_term(synthetic, solute), positions)
    energy_nm, forces_nm = _evaluate(
        _term(synthetic, solute, length_unit="nanometer"), 0.1 * positions, 0.1 * BOX
    )
    assert energy_nm == pytest.approx(energy, abs=EV * ENERGY_LIMIT_EV)
    np.testing.assert_allclose(
        forces_nm[ACTIVE],
        964.8533212331002 * np.asarray(model_forces),
        atol=964.853 * FORCE_LIMIT_EV_ANGSTROM,
    )


@pytest.mark.parametrize("length_unit", ["angstrom", "nanometer"])
def test_forces_match_fp64_finite_differences(synthetic, solute, length_unit):
    length = 0.1 if length_unit == "nanometer" else 1.0
    stored = (length * np.mod(_system(solute, (0.0, 0.5, 1.0)), BOX)).astype(np.float32)
    energy, forces = _evaluate(
        _term(synthetic, solute, length_unit=length_unit), stored, length * BOX
    )
    # Unwrap the stored FP32 coordinates in FP64, independently of the term.
    molecule = stored[ACTIVE].astype(np.float64) / length
    target = solute[0] + np.array([0.0, 0.5, 1.0]) * BOX
    molecule += BOX * np.round((target - molecule) / BOX)
    expected_energy, expected_forces = tensornet2_numpy_forces_fd(
        synthetic[2], synthetic[3], solute[1], molecule, eps=1.0e-5, remove_ref_energy=True
    )
    # The oracle adds the constant molecular mean, which the dynamics leave out.
    expected = expected_energy.item() - synthetic[2]["mean"]
    assert energy / EV == pytest.approx(expected, abs=5.0 * ENERGY_LIMIT_EV)
    np.testing.assert_allclose(
        forces[ACTIVE] / (EV / length), expected_forces, atol=FORCE_LIMIT_EV_ANGSTROM
    )


@pytest.mark.parametrize(
    "center",
    [(0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0), (0, 0, 0.5), (0, 0, 0)],
    ids=["face-x", "face-y", "face-z", "edge", "corner"],
)
def test_solute_split_by_the_box_boundary_gives_the_same_result(synthetic, solute, center):
    term = _term(synthetic, solute)
    energy, forces = _evaluate(term, _system(solute))
    wrapped = np.mod(_system(solute, center), BOX)
    split = np.ptp(wrapped[ACTIVE], axis=0) > 0.5 * BOX
    np.testing.assert_array_equal(split, np.asarray(center) == 0)
    _assert_same(term, wrapped, energy, forces)


def test_random_lattice_vectors_on_single_atoms_change_nothing(synthetic, solute):
    term = _term(synthetic, solute)
    # Every image of these coordinates is an exact FP32 value, so each input
    # describes the same configuration and the result must be identical.
    positions = np.round(_system(solute) * 2.0**17) / 2.0**17
    energy, forces = _evaluate(term, positions)
    for seed in range(10):
        images = np.random.default_rng(seed).integers(-2, 3, size=(ATOM_COUNT, 3))
        moved_energy, moved_forces = _evaluate(term, positions + images * BOX)
        assert moved_energy == energy
        np.testing.assert_array_equal(moved_forces, forces)


def _assert_same(term, positions, energy, forces):
    moved_energy, moved_forces = _evaluate(term, positions)
    assert abs(moved_energy - energy) <= EV * ENERGY_LIMIT_EV
    assert np.abs(moved_forces - forces).max() <= EV * FORCE_LIMIT_EV_ANGSTROM
    assert np.all(moved_forces[OTHERS] == 0.0)


def test_unwrapping_is_the_identity_for_automatic_differentiation(synthetic, solute):
    term = _term(synthetic, solute)
    cell = Cell.orthorhombic(BOX)
    positions = mx.array(np.mod(_system(solute, (0, 0, 0)), BOX).astype(np.float32))

    def energy(x):
        molecule = term._unwrapped_solute(x, mx.diag(cell.matrix))
        return EV * term.model.energy_forces(molecule)[0]

    gradient = np.asarray(mx.grad(energy)(positions), dtype=np.float64)
    _, forces = term.energy_forces(positions, cell)
    np.testing.assert_allclose(
        -gradient, np.asarray(forces), atol=EV * FORCE_LIMIT_EV_ANGSTROM
    )


def test_every_evaluation_rejects_a_solute_pair_beyond_the_cutoff(synthetic, solute):
    term = _term(synthetic, solute)
    cell = Cell.orthorhombic(BOX)
    positions = _system(solute)
    term.energy_forces(mx.array(positions.astype(np.float32)), cell)
    molecule = solute[0].copy()
    # Pull the last atom out along its bond, but by less than half the box.
    direction = molecule[-1] / np.linalg.norm(molecule[-1])
    molecule[-1] += 9.0 * direction
    positions[ACTIVE] = molecule + 0.5 * BOX
    distances = np.linalg.norm(molecule[:, None] - molecule[None], axis=-1)
    pair = np.unravel_index(np.argmax(distances), distances.shape)
    message = (
        f"solute atoms {ACTIVE[pair[0]]} and {ACTIVE[pair[1]]} are "
        f"{distances.max():.3f}\\d apart, which is not below real_cutoff 12"
    )
    for wrapped in (positions, np.mod(positions + 0.5 * BOX, BOX)):
        with pytest.raises(SoluteGeometryError, match=message):
            term.energy_forces(mx.array(wrapped.astype(np.float32)), cell)


def test_unusable_cells_and_positions_are_rejected(synthetic, solute):
    term = _term(synthetic, solute)
    positions = mx.array(_system(solute).astype(np.float32))
    cell = Cell.orthorhombic(BOX)
    with pytest.raises(SoluteGeometryError, match="real_cutoff 12 .* half the shortest box edge"):
        term.energy_forces(positions, Cell.orthorhombic([30.0, 32.0, 23.9]))
    for bad_cell in (None, Cell.triclinic([[30.0, 0, 0], [3.0, 30.0, 0], [0, 0, 30.0]])):
        with pytest.raises(ValueError, match="orthorhombic"):
            term.energy_forces(positions, bad_cell)
    with pytest.raises(ValueError, match="positions must have shape"):
        term.energy_forces(positions[:-1], cell)
    broken = np.asarray(positions).copy()
    broken[ACTIVE[5], 1] = np.nan
    with pytest.raises(SoluteGeometryError, match="finite"):
        term.energy_forces(mx.array(broken), cell)


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ({"coulomb_cutoff": 12.0}, "coulomb_cutoff=None"),
        ({"remove_ref_energy": False}, "remove_ref_energy=True"),
        ({"energy_scale": EV}, "energy_scale=1.0"),
        ({"total_charge": 1.0}, "charge must be zero"),
    ],
)
def test_other_model_settings_are_rejected(synthetic, solute, setting, message):
    with pytest.raises(ValueError, match=message):
        _term(synthetic, solute, model=_model(synthetic, solute, **setting))


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ({"active_indices": np.append(ACTIVE[:-1], ACTIVE[0])}, "unique, in-range"),
        ({"active_indices": np.append(ACTIVE[:-1], ATOM_COUNT)}, "unique, in-range"),
        ({"active_indices": ACTIVE[:-1]}, "22 atoms but the solute has 21"),
        ({"solute_bonds": np.empty((0, 2), dtype=int)}, "do not connect"),
        ({"units": MDUnitSystem(energy="reduced_energy")}, "reduced"),
    ],
)
def test_inconsistent_selections_and_units_are_rejected(synthetic, solute, setting, message):
    with pytest.raises(ValueError, match=message):
        _term(synthetic, solute, **setting)


def test_pressure_diagnostics_and_npt_are_rejected(synthetic, solute):
    term = _term(synthetic, solute)
    assert (term.uses_neighbor_list, term.supports_virial, term.supports_npt) == (False,) * 3
    positions = mx.array(_system(solute).astype(np.float32))
    run = {"cell": Cell.orthorhombic(BOX), "force_terms": (term,)}
    with pytest.raises(ValueError, match="virial support for force terms: aceff_solute"):
        simulate_nve(
            positions,
            mx.zeros_like(positions),
            config=SimulationConfig(steps=1, pressure_diagnostics=True),
            **run,
        )
    with pytest.raises(ValueError, match="aceff_solute does not support NPT"):
        simulate_npt(positions, mx.zeros_like(positions), **run)


def test_one_nve_step_moves_only_the_solute_with_the_model_forces(synthetic, solute):
    model = _model(synthetic, solute)
    start = _system(solute).astype(np.float32)
    masses = np.random.default_rng(5).uniform(1.0, 20.0, size=ATOM_COUNT)
    cell = Cell.orthorhombic(BOX)
    dt = 5.0e-4
    result = simulate_nve(
        mx.array(start),
        mx.zeros(start.shape),
        masses=masses,
        cell=cell,
        force_terms=(_term(synthetic, solute, model=model),),
        # The term reads a value back to the host, so it needs the loop that is not compiled.
        neighbor_manager=NeighborListManager(cell, cutoff=REAL_CUTOFF, skin=1.5),
        config=SimulationConfig(
            steps=1, dt=dt, kinetic_energy_scale=0.01, force_to_acceleration_scale=100.0
        ),
    )
    end = np.asarray(result.final_state.positions)
    velocities = np.asarray(result.final_state.velocities)

    # Velocity Verlet from rest gives v = dt * (F_start + F_end) / (2 m). The forces come
    # from the model alone, in eV per Angstrom.
    solute_forces = [
        np.asarray(model.energy_forces(mx.array(positions[ACTIVE]))[1], dtype=np.float64)
        for positions in (start, end)
    ]
    factor = 0.5 * dt * 100.0 * EV / masses[ACTIVE][:, None]
    expected = factor * (solute_forces[0] + solute_forces[1])
    tolerance = 2.0 * factor * FORCE_LIMIT_EV_ANGSTROM
    assert np.all(np.abs(velocities[ACTIVE] - expected) <= tolerance)
    assert np.abs(expected / tolerance).max() > 50.0
    np.testing.assert_array_equal(end[OTHERS], start[OTHERS])
    assert np.all(velocities[OTHERS] == 0.0)


def test_stripped_artifact_supplies_the_term(alanine, synthetic, solute, tmp_path):
    config, weights, _, _ = synthetic
    complete = artifact_from_disk(alanine, tmp_path / "complete")
    with pytest.raises(ValueError, match="count the solute's internal energy twice"):
        AceFFSoluteForceTerm.from_artifact(complete, weights, config)

    stripped = strip_solute_internal_terms(alanine, SOLUTE)
    artifact = artifact_from_disk(stripped, tmp_path / "stripped")
    term = AceFFSoluteForceTerm.from_artifact(artifact, weights, config)
    system, _, _ = build_mlx_system_from_artifact(artifact)
    positions = mx.array(np.asarray(alanine.positions, dtype=np.float32))
    energy, _ = term.energy_forces(positions, system.cell)
    expected, _ = _model(synthetic, solute).energy_forces(positions[: SOLUTE.size])
    assert energy.item() == pytest.approx(EV * expected.item(), abs=EV * ENERGY_LIMIT_EV)
