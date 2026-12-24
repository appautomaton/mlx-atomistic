"""PET through the ASE calculator and the MD code.

Every test runs with random weights. With ``--run-data`` it also runs with the trained XS
weights, which repeats Gates P5 and P6 through the two interfaces. The ASE tests are skipped
when ASE is not installed.

Both interfaces store positions and cells in FP32. All structures lie on a coarse grid, so
this storage changes nothing and FP64 comparisons stay exact.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.ase import KJ_PER_MOL_TO_EV, MLXCalculator
from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import HarmonicBondPotential
from mlx_atomistic.lj import LennardJonesPotential
from mlx_atomistic.md import (
    LangevinThermostat,
    SimulationConfig,
    _diagnostic_from_terms,
    _make_forces_evaluator,
    configurational_virial_tensor,
    finite_difference_configurational_virial_oracle,
    simulate_npt,
    simulate_nve,
    simulate_nvt,
)
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.pet import PETForceTerm
from mlx_atomistic.protocols import MinimizeThenNVTProtocol, run_minimize_then_nvt
from mlx_atomistic.units import PRODUCTION_MD_UNITS, MDUnitSystem
from tests.helpers import pet_gate_limits as limits
from tests.helpers.pet_numpy_oracle import PETOracle
from tests.helpers.pet_synthetic import synthetic_weights
from tests.test_pet_gates import XS, XS_FILE, central_differences, largest


def on_grid(values):
    return np.round(np.asarray(values) / limits.INTERFACE_GRID) * limits.INTERFACE_GRID


NUMBERS = np.array([8, 1, 14, 6])
MASSES = np.array([16.0, 1.0, 28.0, 12.0])
FRACTIONS = np.array([[0.1, 0.1, 0.05], [0.6, 0.4, 0.2], [0.3, 0.8, 0.6], [0.9, 0.7, 0.8]])
TRICLINIC = on_grid([[4.6, 0.0, 0.0], [1.1, 4.3, 0.0], [-0.7, 0.8, 5.1]])
SKEWED = np.array([[1, 1, 0], [0, 1, 0], [0, -1, 1]]) @ TRICLINIC
BOX = np.diag(on_grid([5.0, 5.4, 5.8]))
WATER = on_grid([[0.0, 0.0, 0.119], [0.0, 0.763, -0.477], [0.05, -0.763, -0.477]])
SYSTEMS = {
    "triclinic": (NUMBERS, on_grid(FRACTIONS @ TRICLINIC), TRICLINIC),
    "skewed": (NUMBERS, on_grid(FRACTIONS @ TRICLINIC), SKEWED),
    "box": (NUMBERS, on_grid(FRACTIONS @ BOX), BOX),
    "molecule": (np.array([8, 1, 1]), WATER, None),
    "nearly isolated atom": (
        np.array([8, 1, 1, 14]),
        np.vstack([WATER, on_grid([3.2, 3.1, 2.9])]),
        None,
    ),
}
PERIODIC = ["triclinic", "skewed", "box"]
# Different sizes, so that a wrong center cannot pass.
MOLECULES = np.array([0, 1, 1, 1])


@pytest.fixture(scope="module", params=["random", pytest.param("XS", marks=pytest.mark.data)])
def weights(request):
    if request.param == "random":
        return synthetic_weights()
    if not XS_FILE.is_file():
        pytest.skip("pet-mad-xs-v1.6.0.ckpt is not installed")
    from mlx_atomistic.pet_weights import load_pet_checkpoint

    return load_pet_checkpoint(XS_FILE, XS)


def fp64_term(weights, numbers, **options):
    return PETForceTerm(weights, numbers, dtype=mx.float64, **options)


def ase_atoms(numbers, positions, cell, terms, **options):
    ase = pytest.importorskip("ase")
    atoms = ase.Atoms(numbers=numbers, positions=positions, cell=cell, pbc=cell is not None)
    atoms.calc = MLXCalculator.from_force_terms(terms, **options)
    return atoms


def reference(weights, numbers, positions, cell):
    """Return interaction energy, forces, and strain derivative of the oracle, in eV."""
    oracle = PETOracle(weights, "polished")
    edges = oracle.edges(positions, np.eye(3) if cell is None else cell, (cell is not None,) * 3)
    species = np.searchsorted(weights.config.atomic_types, numbers)
    energies = oracle.atom_energies(numbers, edges, edges.vector).real
    energy = energies.sum() - weights.composition_energies[species].sum()
    return energy, oracle.forces(numbers, edges), oracle.strain_derivative(numbers, edges)


def voigt(strain_derivative, cell):
    """Return the stress in the order of ASE, written out by hand."""
    tensor = 0.5 * (strain_derivative + strain_derivative.T) / np.linalg.det(cell)
    xx, yy, zz = tensor[0, 0], tensor[1, 1], tensor[2, 2]
    return np.array([xx, yy, zz, tensor[1, 2], tensor[0, 2], tensor[0, 1]])


@pytest.mark.parametrize("name", SYSTEMS)
def test_ase_matches_the_oracle(weights, name):
    numbers, positions, cell = SYSTEMS[name]
    atoms = ase_atoms(numbers, positions, cell, fp64_term(weights, numbers))
    energy, forces, strain = reference(weights, numbers, positions, cell)
    assert abs(atoms.get_potential_energy() - energy) <= limits.P3_ENERGY_PER_ATOM * len(numbers)
    assert largest(atoms.get_forces(), forces) <= limits.P3_FORCE
    if cell is not None:
        expected = voigt(strain, cell)
        # Every component differs from the others, so a wrong order cannot pass.
        assert np.abs(np.subtract.outer(expected, expected))[np.triu_indices(6, 1)].min() > 1e-6
        assert largest(atoms.get_stress(), expected) <= limits.P3_STRESS


@pytest.mark.parametrize("name", SYSTEMS)
def test_ase_forces_and_stress_are_derivatives_of_the_ase_energy(weights, name):
    """Gate P5 through ASE."""
    numbers, positions, cell = SYSTEMS[name]
    atoms = ase_atoms(numbers, positions, cell, fp64_term(weights, numbers))

    def moved(change):
        atoms.positions = positions + change
        return -atoms.get_potential_energy()

    def strained(change):
        atoms.set_cell(cell @ (np.eye(3) + change))
        atoms.positions = positions @ (np.eye(3) + change)
        return atoms.get_potential_energy()

    forces = atoms.get_forces()
    *_, expected = central_differences(moved, positions.shape, limits.INTERFACE_FORCE_STEPS)
    assert largest(forces, expected) <= limits.P5_RELATIVE * np.abs(expected).max()
    if cell is not None:
        atoms.positions = positions
        stress = atoms.get_stress()
        *_, derivative = central_differences(strained, (3, 3), limits.INTERFACE_STRAIN_STEPS)
        expected = voigt(derivative, cell)
        assert largest(stress, expected) <= limits.P5_RELATIVE * np.abs(expected).max()


def test_ase_agrees_about_the_order_and_sign_of_the_stress(weights):
    pytest.importorskip("ase")
    differences = pytest.importorskip("ase.calculators.fd")
    numbers, positions, cell = SYSTEMS["triclinic"]
    atoms = ase_atoms(numbers, positions, cell, fp64_term(weights, numbers))
    expected = differences.calculate_numerical_stress(atoms, eps=1e-3)
    # FP32 storage and one step make this rough, but it does not use any code of ours.
    assert largest(atoms.get_stress(), expected) <= 2e-3 * np.abs(expected).max()


def test_ase_result_does_not_depend_on_the_description(weights):
    """Gate P6 through ASE."""
    rng = np.random.default_rng(20261223)
    for name, (numbers, positions, cell) in SYSTEMS.items():
        count = len(numbers)

        def run(z, x, h):
            atoms = ase_atoms(z, x, h, fp64_term(weights, z))
            stress = np.zeros(6) if h is None else atoms.get_stress()
            return atoms.get_potential_energy(), atoms.get_forces(), stress

        energy, forces, stress = run(numbers, positions, cell)
        order = rng.permutation(count)
        cases = {
            "translation": (numbers, positions + on_grid(rng.uniform(-3, 3, 3)), cell),
            "permutation": (numbers[order], positions[order], cell),
        }
        if cell is not None:
            wraps = rng.integers(-2, 3, (count, 3))
            change = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]])
            cases["wrapping"] = (numbers, positions + wraps @ cell, cell)
            cases["equivalent cell"] = (numbers, positions, change @ cell)
            cases["supercell"] = (
                np.tile(numbers, 2),
                np.vstack([positions, positions + cell[2]]),
                cell * np.array([[1.0], [1.0], [2.0]]),
            )
        for label, case in cases.items():
            found = run(*case)
            copies = len(case[0]) // count
            expected = forces[order] if label == "permutation" else np.tile(forces, (copies, 1))
            message = f"{name}, {label}"
            error = abs(found[0] / copies - energy)
            assert error <= limits.P6_ENERGY_PER_ATOM * count, message
            assert largest(found[1], expected) <= limits.P6_FORCE, message
            assert largest(found[2], stress) <= limits.P6_FORCE, message

        # The model is not exactly invariant here. The oracle gets the stored FP32 values.
        rotation = np.linalg.qr(rng.standard_normal((3, 3)))[0]
        rotation *= np.sign(np.linalg.det(rotation))
        turned = (positions @ rotation).astype(np.float32).astype(float)
        turned_cell = None if cell is None else (cell @ rotation).astype(np.float32).astype(float)
        found = run(numbers, turned, turned_cell)
        expected = reference(weights, numbers, turned, turned_cell)
        assert abs(found[0] - expected[0]) <= limits.P3_ENERGY_PER_ATOM * count, name
        assert largest(found[1], expected[1]) <= limits.P3_FORCE, name
        if cell is not None:
            assert largest(found[2], voigt(expected[2], turned_cell)) <= limits.P3_STRESS, name


def surrounded(name):
    """Add two unsupported atoms between the atoms of a system."""
    numbers, positions, cell = SYSTEMS[name]
    extra = positions[:2] + on_grid([[0.6, 0.5, 0.4], [-0.5, 0.6, 0.7]])
    order = np.array([4, 0, 1, 5, 2, 3])
    all_numbers = np.concatenate([numbers, [110, 110]])[order]
    active = np.argsort(order)[:4]
    return all_numbers, np.vstack([positions, extra])[order], cell, active


def test_inactive_atoms_have_exactly_zero_force_in_ase(weights):
    numbers, positions, cell, active = surrounded("triclinic")
    term = fp64_term(weights, numbers, active_indices=active)
    atoms = ase_atoms(numbers, positions, cell, term)
    alone = ase_atoms(*SYSTEMS["triclinic"], fp64_term(weights, NUMBERS))
    forces = atoms.get_forces()
    assert not np.delete(forces, active, axis=0).any()
    assert largest(forces[active], alone.get_forces()) <= limits.P6_FORCE
    assert largest(atoms.get_stress(), alone.get_stress()) <= limits.P6_FORCE
    error = abs(atoms.get_potential_energy() - alone.get_potential_energy())
    assert error <= limits.P6_ENERGY_PER_ATOM * 4


def test_inactive_atoms_do_not_move_in_md(weights):
    numbers, positions, cell, active = surrounded("box")
    term = PETForceTerm(weights, numbers, active_indices=active)
    result = simulate_nve(
        mx.array(positions, dtype=mx.float32),
        mx.zeros((6, 3)),
        masses=np.ones(6),
        cell=Cell(cell),
        force_terms=term,
        config=SimulationConfig(steps=5, dt=1e-5, compile_force_evaluator=True),
    )
    inactive = np.delete(np.arange(6), active)
    assert not np.array(result.final_state.forces)[inactive].any()
    assert not np.array(result.final_state.velocities)[inactive].any()
    assert np.array(result.final_state.velocities)[active].all()


def test_ase_adds_the_results_of_all_terms(weights):
    numbers, positions, cell = SYSTEMS["triclinic"]
    terms = [
        fp64_term(weights, numbers),
        LennardJonesPotential(epsilon=1.0, sigma=2.2, cutoff=3.0),
        fp64_term(weights, numbers, active_indices=[1, 3]),
    ]
    methods = ("get_stress", "get_forces", "get_potential_energy")
    alone = [ase_atoms(numbers, positions, cell, term) for term in terms]
    for order in ([0, 1, 2], [1, 2, 0], [0, 1]):
        together = ase_atoms(numbers, positions, cell, [terms[index] for index in order])
        for method in methods:
            parts = [getattr(alone[index], method)() for index in order]
            expected = sum(parts)
            limit = 1e-6 * np.abs(expected).max()
            # A term without any effect would make this comparison empty.
            assert min(np.abs(part).max() for part in parts) > 100 * limit
            assert largest(getattr(together, method)(), expected) <= limit, method


class WithoutVirial:
    """Hide the virial of a term, so that only finite differences can give the stress."""

    def __init__(self, term):
        self.energy_forces = term.energy_forces


def test_ase_falls_back_to_finite_differences(weights):
    numbers, positions, cell = SYSTEMS["triclinic"]
    term = fp64_term(weights, numbers)
    exact = ase_atoms(numbers, positions, cell, term).get_stress()
    options = {"finite_difference_strain": 2.0**-11}
    hidden = WithoutVirial(term)
    found = ase_atoms(numbers, positions, cell, hidden, **options).get_stress()
    assert largest(found, exact) <= 1e-3 * np.abs(exact).max()
    both = ase_atoms(numbers, positions, cell, [term, hidden], **options).get_stress()
    assert largest(both, exact + found) <= 1e-12
    # A smaller step gives a smaller error, so the requested step is really used.
    options = {"finite_difference_strain": 2.0**-9}
    coarse = ase_atoms(numbers, positions, cell, hidden, **options).get_stress()
    assert largest(coarse, exact) > 4 * largest(found, exact)


@pytest.mark.parametrize("error", [RuntimeError, ValueError, TypeError])
def test_ase_fallback_accepts_every_expected_error(monkeypatch, error):
    pytest.importorskip("ase")

    def fail(*_):
        raise error("not differentiable")

    monkeypatch.setattr(MLXCalculator, "_force_terms_stress_autograd", fail)
    lj = LennardJonesPotential(epsilon=1.0, sigma=2.2, cutoff=3.0)
    assert ase_atoms(*SYSTEMS["triclinic"], lj).get_stress().any()
    with pytest.raises(error, match="not differentiable"):
        ase_atoms(*SYSTEMS["triclinic"], lj, stress_method="autograd").get_stress()


def test_ase_rejects_another_length_unit(weights):
    pytest.importorskip("ase")
    units = MDUnitSystem(coordinates="nanometer")
    with pytest.raises(ValueError, match="needs angstrom"):
        MLXCalculator.from_force_terms(PETForceTerm(weights, [6]), unit_system=units)


def test_ase_keeps_the_shear_stress_of_terms_with_a_diagonal_virial():
    # This term has ``analytic_virial_supported``, but its tensor holds only the diagonal.
    bond = HarmonicBondPotential(mx.array([[0, 1]]), mx.array([500.0]), mx.array([1.0]))
    assert bond.analytic_virial_supported
    positions = np.array([[1.0, 1.0, 1.0], [2.0, 1.75, 1.5]])
    atoms = ase_atoms([1, 1], positions, 8.0 * np.eye(3), bond)
    vector = positions[1] - positions[0]
    length = np.linalg.norm(vector)
    tension = 500.0 * (length - 1.0) / length * KJ_PER_MOL_TO_EV
    expected = voigt(tension * np.outer(vector, vector), 8.0 * np.eye(3))
    assert expected[3:].min() > 5e-4
    np.testing.assert_allclose(atoms.get_stress(), expected, rtol=1e-5)


def test_other_stress_methods_of_the_calculator(weights):
    numbers, positions, cell = SYSTEMS["triclinic"]
    term = fp64_term(weights, numbers)
    exact = ase_atoms(numbers, positions, cell, term).get_stress()
    options = {"stress_method": "finite_difference", "finite_difference_strain": 2.0**-11}
    found = ase_atoms(numbers, positions, cell, term, **options).get_stress()
    assert 0 < largest(found, exact) <= 1e-3 * np.abs(exact).max()
    with pytest.raises(RuntimeError, match="energy_forces_virial"):
        ase_atoms(numbers, positions, cell, term, stress_method="autograd").get_stress()


def test_ase_uses_the_requested_stress_method_for_other_terms(monkeypatch):
    pytest.importorskip("ase")
    used = []
    for name in ("_force_terms_stress_autograd", "_force_terms_stress_fd"):
        original = getattr(MLXCalculator, name)
        monkeypatch.setattr(
            MLXCalculator,
            name,
            lambda *args, name=name, original=original: used.append(name) or original(*args),
        )
    lj = LennardJonesPotential(epsilon=1.0, sigma=2.2, cutoff=3.0)
    for method in ("auto", "autograd", "finite_difference"):
        ase_atoms(*SYSTEMS["triclinic"], lj, stress_method=method).get_stress()
    assert used == ["_force_terms_stress_autograd"] * 2 + ["_force_terms_stress_fd"]


def test_ase_needs_one_model_evaluation_and_the_right_elements(weights, monkeypatch):
    numbers, positions, cell = SYSTEMS["triclinic"]
    term = fp64_term(weights, numbers)
    calls = []
    original = PETForceTerm._evaluate
    monkeypatch.setattr(
        PETForceTerm, "_evaluate", lambda *args, **kw: calls.append(1) or original(*args, **kw)
    )
    atoms = ase_atoms(numbers, positions, cell, term)
    atoms.get_stress(), atoms.get_forces(), atoms.get_potential_energy()
    assert len(calls) == 1
    with pytest.raises(ValueError, match="atomic numbers"):
        ase_atoms(numbers[::-1], positions, cell, term).get_potential_energy()
    terms = [term, fp64_term(weights, numbers[::-1])]
    with pytest.raises(ValueError, match="atomic numbers"):
        ase_atoms(numbers, positions, cell, terms).get_potential_energy()


def test_ase_relaxes_diamond_with_a_free_cell(weights):
    pytest.importorskip("ase")
    if weights.checkpoint != XS:
        pytest.skip("needs a trained model")
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS

    start = 3.7 * np.array([[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    start = start @ np.array([[1.02, 0.03, 0.0], [0.0, 0.99, 0.02], [0.0, 0.0, 1.0]])
    positions = np.array([[0, 0, 0], [0.26, 0.24, 0.25]]) @ start
    atoms = ase_atoms([6, 6], positions, start, PETForceTerm(weights, [6, 6]))
    assert BFGS(FrechetCellFilter(atoms), logfile=None).run(fmax=0.01, steps=100)
    # The measured lattice constant is 3.567 Angstrom.
    assert (4 * atoms.get_volume()) ** (1 / 3) == pytest.approx(3.567, rel=0.02)
    lengths = atoms.cell.lengths()
    assert np.ptp(lengths) < 0.01 * lengths.mean()


def molecular_strain_derivative(weights, numbers, positions, cell, molecules):
    """Return the oracle derivative for a strain that moves molecule centers only."""
    oracle = PETOracle(weights, "polished")
    edges = oracle.edges(positions, cell, (True,) * 3)
    inside = positions - np.array([positions[molecules == m].mean(axis=0) for m in molecules])
    centers = edges.vector - inside[edges.target] + inside[edges.source]
    result = np.zeros((3, 3))
    for row, column in np.ndindex(3, 3):
        direction = np.zeros_like(edges.vector)
        direction[:, column] = centers[:, row]
        result[row, column] = oracle.derivative(numbers, edges, direction)
    return result


@pytest.mark.parametrize("molecules", [None, MOLECULES], ids=["atomic", "molecular"])
def test_md_virial_matches_the_oracle_and_the_energy(weights, molecules):
    """Gate P5 through the pressure code."""
    numbers, positions, cell = SYSTEMS["box"]
    ids = np.arange(4) if molecules is None else molecules
    term = fp64_term(weights, numbers)
    box = Cell(cell)
    whole = np.array(term.analytic_virial_tensor(positions, cell=box, molecule_ids=molecules))
    strain = molecular_strain_derivative(weights, numbers, positions, cell, ids)
    error = largest(whole * KJ_PER_MOL_TO_EV, -strain)
    assert error / np.linalg.det(cell) <= limits.P3_STRESS

    centers = np.array([positions[ids == index].mean(axis=0) for index in ids])

    def energy(change):
        moved = positions + centers @ change
        return -term.energy_forces(moved, Cell(cell @ (np.eye(3) + change)))[0].item()

    *_, expected = central_differences(energy, (3, 3), limits.INTERFACE_STRAIN_STEPS)
    assert largest(whole, expected) <= limits.P5_RELATIVE * np.abs(expected).max()

    # The pressure code preserves the full 3x3 analytic virial rounded to FP32.
    points = mx.array(positions, dtype=mx.float32)
    _, forces = term.energy_forces(points, box)
    options = {"cell": box, "pairs": None, "molecule_ids": molecules}
    found = configurational_virial_tensor(
        points, forces, (term,), virial_mode="analytic", **options
    )
    np.testing.assert_array_equal(np.array(found), whole.astype(np.float32))
    # The diagonal finite-difference oracle strains FP32 positions for a diagonal sanity check.
    rough = finite_difference_configurational_virial_oracle(points, forces, (term,), **options)
    assert (
        largest(np.diag(np.array(rough)), np.diag(np.array(found)))
        <= 1e-3 * np.abs(np.diag(whole)).max()
    )


def test_md_diagnostics_need_one_model_evaluation(weights, monkeypatch):
    _, positions, cell = SYSTEMS["box"]
    term = fp64_term(weights, NUMBERS)
    energy, forces, virial = term.energy_forces_virial(positions, Cell(cell))
    molecular = term.analytic_virial_tensor(positions, cell=Cell(cell), molecule_ids=MOLECULES)
    calls = []
    original = PETForceTerm._evaluate
    monkeypatch.setattr(
        PETForceTerm, "_evaluate", lambda *args, **kw: calls.append(1) or original(*args, **kw)
    )
    for molecules, expected in ((None, virial), (MOLECULES, molecular)):
        found = _diagnostic_from_terms(
            mx.array(positions, dtype=mx.float32),
            (("pet", term),),
            cell=Cell(cell),
            pairs=None,
            virial_mode="analytic",
            molecule_ids=molecules,
        )
        assert found[0].item() == energy.item()
        assert largest(np.array(found[1]), np.array(forces)) == 0
        assert list(found[2]) == ["pet"]
        diagonal = np.diag(np.array(expected))
        np.testing.assert_allclose(np.diag(np.array(found[3])), diagonal, rtol=1e-6)
    assert len(calls) == 2


def test_md_diagnostics_do_not_depend_on_the_description(weights):
    """Gate P6 through the pressure code."""
    rng = np.random.default_rng(20261224)
    numbers, positions, cell = SYSTEMS["box"]

    def run(z, x, h):
        energy, forces, _, virial = _diagnostic_from_terms(
            mx.array(x, dtype=mx.float32),
            (("pet", fp64_term(weights, z)),),
            cell=Cell(h),
            pairs=None,
            virial_mode="analytic",
        )
        values = (energy.item(), np.array(forces), np.array(virial, dtype=np.float64))
        return tuple(value * KJ_PER_MOL_TO_EV for value in values)

    energy, forces, virial = run(numbers, positions, cell)
    order = rng.permutation(4)
    wrapped = positions + rng.integers(-2, 3, (4, 3)) @ cell
    double = np.vstack([positions, positions + cell[2]])
    cases = {
        "translation": (numbers, positions + on_grid(rng.uniform(-3, 3, 3)), cell),
        "permutation": (numbers[order], positions[order], cell),
        "wrapping": (numbers, wrapped, cell),
        "supercell": (np.tile(numbers, 2), double, cell * np.array([[1.0], [1.0], [2.0]])),
    }
    for label, case in cases.items():
        found = run(*case)
        copies = len(case[0]) // 4
        expected = forces[order] if label == "permutation" else np.tile(forces, (copies, 1))
        assert abs(found[0] / copies - energy) <= limits.P6_ENERGY_PER_ATOM * 4, label
        assert largest(found[1], expected) <= limits.P6_FORCE, label
        # The pressure code rounds the virial to FP32.
        assert largest(found[2] / copies, virial) <= 2e-7 * np.abs(virial).max(), label


def run_nvt(term, compiled, manager=None, **options):
    _, positions, cell = SYSTEMS["box"]
    config = SimulationConfig(
        steps=6, dt=2e-5, compile_force_evaluator=compiled, sample_interval=2, **options
    )
    return simulate_nvt(
        mx.array(positions, dtype=mx.float32),
        mx.zeros((4, 3)),
        masses=MASSES,
        cell=Cell(cell),
        force_terms=term,
        thermostat=LangevinThermostat(temperature=1.0, friction=1.0, seed=3),
        neighbor_manager=manager,
        config=config,
    )


@pytest.mark.parametrize("mode", [None, "analytic", "finite_difference_oracle"])
def test_compiled_md_request_runs_the_term_without_compiling(weights, mode):
    term = PETForceTerm(weights, NUMBERS)
    options = {} if mode is None else {"pressure_diagnostics": True, "pressure_virial_mode": mode}
    compiled, plain = (run_nvt(term, flag, **options) for flag in (True, False))
    for name in ("positions", "velocities", "forces"):
        found = np.array(getattr(compiled.final_state, name))
        np.testing.assert_array_equal(found, np.array(getattr(plain.final_state, name)))
        assert np.isfinite(found).all()
    if mode is not None:
        assert np.array(compiled.pressure).all()


def test_pressure_modes_of_md_agree(weights):
    pressures = [
        np.array(
            run_nvt(
                PETForceTerm(weights, NUMBERS),
                True,
                pressure_diagnostics=True,
                pressure_virial_mode=mode,
            ).pressure
        )
        for mode in ("analytic", "finite_difference_oracle")
    ]
    assert largest(*pressures) <= 1e-2 * np.abs(pressures[0]).max()


def test_block_execution_runs_the_term_step_by_step(weights):
    # Blocks are compiled too. They need a neighbor manager, here for a second term.
    terms = (PETForceTerm(weights, NUMBERS), LennardJonesPotential(sigma=1.0, cutoff=1.8))
    results = [
        run_nvt(terms, True, NeighborListManager(Cell(BOX), cutoff=1.8, skin=0.3), block_size=size)
        for size in (1, 3)
    ]
    found, expected = (np.array(result.final_state.positions) for result in results)
    np.testing.assert_array_equal(found, expected)


def test_default_protocol_runs_with_the_term(weights):
    _, positions, cell = SYSTEMS["box"]
    protocol = MinimizeThenNVTProtocol(
        minimize_steps=5, equilibration_steps=3, production_steps=4, sample_interval=2, dt=2e-5
    )
    assert protocol.compile_force_evaluator
    result = run_minimize_then_nvt(
        mx.array(positions, dtype=mx.float32),
        mx.zeros((4, 3)),
        MASSES,
        force_terms=PETForceTerm(weights, NUMBERS),
        cell=Cell(cell),
        protocol=protocol,
        unit_system=PRODUCTION_MD_UNITS,
    )
    assert np.isfinite(np.array(result.production.final_state.positions)).all()


def test_only_supported_terms_are_compiled(weights, monkeypatch):
    compiled = []
    monkeypatch.setattr(mx, "compile", lambda function: compiled.append(function) or function)
    lj = LennardJonesPotential()
    options = {"cell": None, "pairs": None, "compile_evaluator": True}
    _make_forces_evaluator((lj, PETForceTerm(weights, [6])), **options)
    assert not compiled
    _make_forces_evaluator((lj,), **options)
    assert len(compiled) == 1


def test_npt_is_rejected(weights):
    _, positions, cell = SYSTEMS["box"]
    with pytest.raises(ValueError, match="pet does not support NPT"):
        simulate_npt(
            mx.array(positions, dtype=mx.float32),
            mx.zeros((4, 3)),
            masses=MASSES,
            cell=Cell(cell),
            force_terms=PETForceTerm(weights, NUMBERS),
        )


def test_public_names():
    import mlx_atomistic
    from mlx_atomistic.pet_weights import load_pet_package

    assert mlx_atomistic.PETForceTerm is PETForceTerm
    assert mlx_atomistic.load_pet_package is load_pet_package
    assert {"PETForceTerm", "load_pet_package"} <= set(mlx_atomistic.__all__)
