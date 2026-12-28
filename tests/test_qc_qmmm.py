"""Non-periodic electrostatic QM/MM: forces, classical partner terms and refusals."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.qc._grad_metal as _qc_grad_metal
import mlx_atomistic.qc.embedding as _qc_embedding
from mlx_atomistic import qc
from mlx_atomistic.core import Cell
from mlx_atomistic.force_evaluation import _energy_forces_from_terms
from mlx_atomistic.forcefields import (
    CoulombPotential,
    HarmonicAnglePotential,
    HarmonicBondPotential,
    ImproperDihedralPotential,
    NonbondedPotential,
    PeriodicDihedralPotential,
    PositionalRestraintPotential,
    RBDihedralPotential,
)
from mlx_atomistic.md import LangevinThermostat, SimulationConfig, simulate_nve, simulate_nvt
from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.qc import (
    CISForceTerm,
    ElectrostaticQMMMForceTerm,
    KSForceTerm,
    PointChargeField,
    QCForceTerm,
    TDAForceTerm,
    prepare_cluster_qmmm_classical_terms,
)
from mlx_atomistic.topology import Topology
from mlx_atomistic.units import MDUnitSystem
from tests.helpers.metal import metal_device

_UNITS = MDUnitSystem()
_WATER = np.array([[0.02, -0.01, 0.03], [0.05, 0.76, -0.55], [-0.03, -0.72, -0.60]])
_LIH = np.array([[0.02, -0.01, 0.03], [0.05, 0.76, -1.40]])
_MM_WATER = np.array([[2.70, 0.35, 0.25], [3.20, 1.05, -0.20], [3.25, -0.42, 0.10]])
_CHARGES = np.array([-0.834, 0.417, 0.417])
_SIGMA = np.array([3.15, 0.4, 0.4])
_EPSILON = np.array([0.636, 0.19, 0.19])


def _f64(values: np.ndarray) -> mx.array:
    return mx.array(values, dtype=mx.float64)


def _value(array: mx.array) -> float:
    return float(np.asarray(array))


def _interleaved(qm_term, qm_positions: np.ndarray):
    """Put one MM atom before and two after the QM atoms, which are listed in reverse."""

    n_qm = len(qm_positions)
    positions = np.vstack([_MM_WATER[:1], qm_positions[::-1], _MM_WATER[1:]])
    qm_indices = list(range(n_qm, 0, -1))
    mm_indices = [0, n_qm + 1, n_qm + 2]
    term = ElectrostaticQMMMForceTerm(
        qm_term, qm_indices, mm_indices, _CHARGES, atom_count=n_qm + 3
    )
    return term, positions, qm_indices, mm_indices


_KS = {"grid_level": "coarse", "backend": "cpu"}
_METHODS = {
    "rhf": (lambda: QCForceTerm(["O", "H", "H"], "sto-3g", method="rhf"), _WATER),
    "rimp2": (lambda: QCForceTerm(["Li", "H"], "sto-3g", method="rimp2"), _LIH),
    "rks": (lambda: KSForceTerm(["Li", "H"], "sto-3g", functional="pbe0", **_KS), _LIH),
    "uks": (
        lambda: KSForceTerm(["Li", "H"], "sto-3g", functional="pbe", charge=1, spin=1, **_KS),
        _LIH,
    ),
    "cis": (lambda: CISForceTerm(["Li", "H"], "sto-3g"), _LIH),
    "tda": (
        lambda: TDAForceTerm(
            ["Li", "H"], "sto-3g", functional="pbe0", grid_backend="cpu", **_KS
        ),
        _LIH,
    ),
}


@pytest.mark.parametrize("method", list(_METHODS))
def test_forces_are_the_energy_derivative_on_all_atoms(method: str) -> None:
    """Every force component on QM and MM atoms matches a central energy difference."""

    build, qm_positions = _METHODS[method]
    term, positions, qm_indices, mm_indices = _interleaved(build(), qm_positions)
    energy, forces = term.energy_forces(_f64(positions))
    assert energy.dtype == forces.dtype == mx.float64
    forces = np.asarray(forces)
    assert forces.shape == positions.shape

    step = 1e-4
    numeric = np.empty_like(positions)
    for index in np.ndindex(positions.shape):
        ends = []
        for sign in (1.0, -1.0):
            moved = positions.copy()
            moved[index] += sign * step
            ends.append(_value(term.potential_energy(_f64(moved))))
        numeric[index] = (ends[1] - ends[0]) / (2.0 * step)
    np.testing.assert_allclose(forces, numeric, rtol=0.0, atol=5e-5)
    for indices in (qm_indices, mm_indices):
        assert np.max(np.abs(forces[indices])) > 1.0
    assert np.max(np.abs(forces.sum(axis=0))) < 1e-8


def test_isolated_cluster_has_no_net_force_or_torque() -> None:
    """Action equals reaction across the QM/MM boundary, and a rotation turns the forces."""

    term, positions, qm_indices, mm_indices = _interleaved(_METHODS["rhf"][0](), _WATER)
    energy, forces = term.energy_forces(_f64(positions))
    forces = np.asarray(forces)
    assert np.linalg.norm(forces[mm_indices].sum(axis=0)) > 1.0
    assert np.max(np.abs(forces.sum(axis=0))) < 1e-8
    assert np.max(np.abs(np.cross(positions, forces).sum(axis=0))) < 1e-6

    rotation, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
    rotation *= np.sign(np.linalg.det(rotation))
    moved = positions @ rotation.T + np.array([1.5, -4.0, 2.5])
    energy_moved, forces_moved = term.energy_forces(_f64(moved))
    assert abs(_value(energy_moved) - _value(energy)) < 1e-6
    np.testing.assert_allclose(np.asarray(forces_moved), forces @ rotation.T, atol=1e-5)


def test_adapter_matches_the_embedded_term_in_both_unit_systems() -> None:
    """The adapter scatters the direct result, keeps dtypes and leaves other atoms alone."""

    results = {}
    for unit, energy_unit, scale in (("angstrom", "kJ/mol", 1.0), ("bohr", "hartree", None)):
        length = qc.molecule.BOHR_TO_ANGSTROM if scale is None else 1.0
        qm_term = QCForceTerm(["O", "H", "H"], "sto-3g", unit=unit, energy_unit=energy_unit)
        positions = np.vstack([_WATER, [[9.0, 9.0, 9.0]], _MM_WATER]) / length
        term = ElectrostaticQMMMForceTerm(
            qm_term, (0, 1, 2), np.array([4, 5, 6]), _CHARGES, atom_count=7
        )
        assert (term.unit, term.energy_unit) == (unit, energy_unit)
        energy, forces = term.energy_forces(_f64(positions))
        field = PointChargeField.from_positions(positions[4:], _CHARGES, unit=unit)
        direct = qm_term.energy_forces_with_mm(_f64(positions[:3]), point_charges=field)
        assert _value(energy) == _value(direct[0])
        np.testing.assert_array_equal(np.asarray(forces)[:3], np.asarray(direct[1]))
        np.testing.assert_array_equal(np.asarray(forces)[4:], np.asarray(direct[2]))
        assert not np.any(np.asarray(forces)[3])
        # Input in lower precision does not reduce the precision of the output.
        for dtype in (mx.float32, mx.float16):
            lower = term.energy_forces(mx.array(positions, dtype=dtype))
            assert lower[0].dtype == lower[1].dtype == mx.float64
        results[unit] = (_value(energy), np.asarray(forces))
    hartree = 2625.4996394799
    assert results["bohr"][0] * hartree == pytest.approx(results["angstrom"][0], abs=1e-5)
    np.testing.assert_allclose(
        results["bohr"][1] * hartree / qc.molecule.BOHR_TO_ANGSTROM,
        results["angstrom"][1],
        atol=1e-5,
    )


@pytest.mark.parametrize(
    ("unit", "energy_unit", "atol"), [("bohr", "hartree", 1e-8), ("angstrom", "kJ/mol", 5e-5)]
)
def test_cis_term_returns_point_charge_forces(unit: str, energy_unit: str, atol: float) -> None:
    """CIS forces on MM charges match energy differences, and the override replaces the field."""

    length = 1.0 if unit == "angstrom" else qc.molecule.BOHR_TO_ANGSTROM
    qm_positions, mm_positions = _f64(_LIH / length), _MM_WATER / length
    term = CISForceTerm(["Li", "H"], "sto-3g", unit=unit, energy_unit=energy_unit)

    def field(coords: np.ndarray) -> PointChargeField:
        return PointChargeField.from_positions(coords, _CHARGES, unit=unit)

    energy, qm_forces, mm_forces = term.energy_forces_with_mm(
        qm_positions, point_charges=field(mm_positions)
    )
    step = 2e-4
    numeric = np.empty_like(mm_positions)
    for index in np.ndindex(mm_positions.shape):
        ends = []
        for sign in (1.0, -1.0):
            moved = mm_positions.copy()
            moved[index] += sign * step
            ends.append(_value(term.energy_forces_with_mm(qm_positions, field(moved))[0]))
        numeric[index] = (ends[1] - ends[0]) / (2.0 * step)
    np.testing.assert_allclose(np.asarray(mm_forces), numeric, rtol=0.0, atol=atol)
    assert np.max(np.abs(np.asarray(mm_forces))) > 1e3 * atol

    gas_energy, _, gas_mm_forces = term.energy_forces_with_mm(qm_positions)
    assert gas_mm_forces is None
    assert _value(gas_energy) == _value(term.energy_forces(qm_positions)[0]) != _value(energy)
    embedded = CISForceTerm(
        ["Li", "H"], "sto-3g", unit=unit, energy_unit=energy_unit, point_charges=field(mm_positions)
    )
    default_energy, default_forces = embedded.energy_forces(qm_positions)
    assert _value(default_energy) == _value(energy)
    np.testing.assert_array_equal(np.asarray(default_forces), np.asarray(qm_forces))
    with pytest.raises(ValueError, match="cell must be None"):
        term.energy_forces_with_mm(qm_positions, cell=Cell.orthorhombic((20.0, 20.0, 20.0)))


def _water_pair(**nonbonded):
    """Return a QM water, an MM water and the force field for both molecules."""

    positions = np.vstack([_WATER, _MM_WATER])
    topology = Topology.from_sequences(
        n_atoms=6, bonds=[(0, 1), (0, 2), (3, 4), (3, 5)], exclusions=[(1, 2), (4, 5)]
    )
    force_field = (
        HarmonicBondPotential([(0, 1), (0, 2), (3, 4), (3, 5)], k=4627.5, length=0.9572),
        HarmonicAnglePotential([(1, 0, 2), (4, 3, 5)], k=418.4, angle=np.deg2rad(104.52)),
        NonbondedPotential(
            **{
                "sigma": np.tile(_SIGMA, 2),
                "epsilon": np.tile(_EPSILON, 2),
                "charges": np.tile(_CHARGES, 2),
                "coulomb_constant": _UNITS.coulomb_constant,
                "cutoff": None,
                "topology": topology,
                **nonbonded,
            }
        ),
    )
    qmmm = ElectrostaticQMMMForceTerm(
        QCForceTerm(["O", "H", "H"], "sto-3g"), [0, 1, 2], [3, 4, 5], _CHARGES, atom_count=6
    )
    return positions, force_field, qmmm


def _lennard_jones(positions: np.ndarray, pairs: list[tuple[int, int]]) -> float:
    sigma, epsilon = np.tile(_SIGMA, 2), np.tile(_EPSILON, 2)
    total = 0.0
    for i, j in pairs:
        ratio = 0.5 * (sigma[i] + sigma[j]) / np.linalg.norm(positions[i] - positions[j])
        total += 4.0 * np.sqrt(epsilon[i] * epsilon[j]) * (ratio**12 - ratio**6)
    return total


_CROSS_PAIRS = [(i, j) for i in range(3) for j in range(3, 6)]


def test_classical_terms_hold_only_what_the_qm_term_misses() -> None:
    """The partner terms are QM-MM Lennard-Jones and the internal energy of the MM water."""

    positions, force_field, qmmm = _water_pair()
    terms = prepare_cluster_qmmm_classical_terms(qmmm, force_field)
    assert [type(term) for term in terms] == [type(term) for term in force_field]
    energies = [_value(term.energy_forces(_f64(positions))[0]) for term in terms]

    legs = positions[4:] - positions[3]
    lengths = np.linalg.norm(legs, axis=1)
    angle = np.arccos(np.dot(*legs) / np.prod(lengths))
    expected = [
        0.5 * 4627.5 * np.sum((lengths - 0.9572) ** 2),
        0.5 * 418.4 * (angle - np.deg2rad(104.52)) ** 2,
        _lennard_jones(positions, _CROSS_PAIRS),
    ]
    np.testing.assert_allclose(energies, expected, rtol=2e-5)
    # The force field itself is unchanged and still has the classical Coulomb energy.
    np.testing.assert_array_equal(np.asarray(force_field[2].charges)[:3], _CHARGES.astype("f4"))
    assert abs(_value(force_field[2].energy_forces(_f64(positions))[0]) - expected[2]) > 1.0

    # Without exclusions in the force field, only the QM-QM pairs disappear.
    bare = _water_pair(topology=None)[1][2]
    (kept,) = prepare_cluster_qmmm_classical_terms(qmmm, [bare])
    mm_pairs = [(3, 4), (3, 5), (4, 5)]
    coulomb = sum(
        _UNITS.coulomb_constant
        * _CHARGES[i - 3]
        * _CHARGES[j - 3]
        / np.linalg.norm(positions[i] - positions[j])
        for i, j in mm_pairs
    )
    expected_bare = _lennard_jones(positions, _CROSS_PAIRS + mm_pairs) + coulomb
    assert _value(kept.energy_forces(_f64(positions))[0]) == pytest.approx(expected_bare, rel=2e-5)

    # A separate Coulomb term loses exactly the same interactions.
    separate = CoulombPotential(
        charges=np.tile(_CHARGES, 2), coulomb_constant=_UNITS.coulomb_constant
    )
    (kept,) = prepare_cluster_qmmm_classical_terms(qmmm, [separate])
    assert _value(kept.energy_forces(_f64(positions))[0]) == pytest.approx(coulomb, rel=2e-5)


def test_overrides_and_exceptions_survive_the_split() -> None:
    """A QM-MM NBFIX stays, MM exceptions stay and QM exceptions become exclusions."""

    exceptions = {
        "exception_pairs": [(1, 2), (4, 5)],
        "exception_charge_products": [0.3, 0.2],
        "exception_sigma": [1.0, 1.0],
        "exception_epsilon": [2.0, 0.5],
        "nbfix_pairs": [(0, 3)],
        "nbfix_sigma": [2.9],
        "nbfix_epsilon": [0.9],
    }
    positions, force_field, qmmm = _water_pair(**exceptions)
    (kept,) = prepare_cluster_qmmm_classical_terms(qmmm, force_field[2:])

    def pair(i: int, j: int, sigma: float, epsilon: float) -> float:
        ratio = sigma / np.linalg.norm(positions[i] - positions[j])
        return 4.0 * epsilon * (ratio**12 - ratio**6)

    distance = np.linalg.norm(positions[4] - positions[5])
    expected = (
        _lennard_jones(positions, [p for p in _CROSS_PAIRS if p != (0, 3)])
        + pair(0, 3, 2.9, 0.9)
        + pair(4, 5, 1.0, 0.5)
        + 0.2 * _UNITS.coulomb_constant / distance
    )
    assert _value(kept.energy_forces(_f64(positions))[0]) == pytest.approx(expected, rel=2e-5)


@pytest.mark.parametrize(
    ("kind", "parameters"),
    [
        (PeriodicDihedralPotential, {"k": [1.0, 2.0], "periodicity": [1, 2], "phase": 0.0}),
        (ImproperDihedralPotential, {"k": [1.0, 2.0], "periodicity": [2, 2], "phase": 0.0}),
        (RBDihedralPotential, {f"c{i}": [float(i), i + 5.0] for i in range(6)}),
    ],
)
def test_torsions_keep_only_the_rows_of_the_environment(kind, parameters) -> None:
    """Dropping QM rows keeps the parameters of the other rows aligned."""

    qmmm = ElectrostaticQMMMForceTerm(
        SimpleNamespace(energy_forces_with_mm=print, unit="angstrom", energy_unit="kJ/mol"),
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [0.1, -0.1, 0.2, -0.2],
        atom_count=8,
    )
    term = kind([(0, 1, 2, 3), (4, 5, 6, 7)], **parameters)
    (kept,) = prepare_cluster_qmmm_classical_terms(qmmm, (term,))
    assert type(kept) is kind and kept.name == term.name
    np.testing.assert_array_equal(np.asarray(kept.dihedrals), [[4, 5, 6, 7]])
    for name in parameters:
        assert _value(getattr(kept, name)[0]) == _value(getattr(term, name)[1])
    inside = kind([(0, 1, 2, 3)], **{k: np.ravel(v)[0] for k, v in parameters.items()})
    assert prepare_cluster_qmmm_classical_terms(qmmm, [inside]) == ()
    with pytest.raises(ValueError, match=r"joins QM and MM atoms \[3, 4, 5, 6\]"):
        prepare_cluster_qmmm_classical_terms(
            qmmm, [kind([(3, 4, 5, 6)], **{k: np.ravel(v)[0] for k, v in parameters.items()})]
        )


def test_composite_forces_dynamics_and_minimization() -> None:
    """The complete QM/MM energy drives MD and minimization with consistent forces."""

    positions, force_field, qmmm = _water_pair()
    terms = (qmmm, *prepare_cluster_qmmm_classical_terms(qmmm, force_field))

    def energy(values: np.ndarray) -> float:
        return sum(_value(term.energy_forces(_f64(values))[0]) for term in terms)

    forces = sum(np.asarray(term.energy_forces(_f64(positions))[1]) for term in terms)
    # The classical terms work in FP32, which needs a large step and a fourth-order stencil.
    step = 5e-3
    for seed in range(4):
        direction = np.random.default_rng(seed).normal(size=positions.shape)
        direction /= np.linalg.norm(direction)
        slope = sum(
            weight * energy(positions + shift * step * direction)
            for shift, weight in ((1, 8.0), (-1, -8.0), (2, -1.0), (-2, 1.0))
        ) / (12.0 * step)
        assert -slope == pytest.approx(np.sum(forces * direction), abs=5e-3)

    def config(dt: float, steps: int) -> SimulationConfig:
        return SimulationConfig(
            dt=dt,
            steps=steps,
            sample_interval=steps,
            diagnostic_interval=1,
            kinetic_energy_scale=_UNITS.kinetic_energy_scale,
            force_to_acceleration_scale=_UNITS.force_to_acceleration_scale,
            boltzmann_constant=_UNITS.boltzmann_constant,
        )

    masses = np.tile([15.999, 1.008, 1.008], 2)
    start = mx.array(positions.astype(np.float32))
    drift = []
    for dt, steps in ((5e-4, 4), (2.5e-4, 8)):
        run = simulate_nve(
            start,
            mx.zeros_like(start),
            masses=masses,
            force_terms=terms,
            config=config(dt, steps),
        )
        total = np.asarray(run.total_energy, dtype=np.float64)
        assert total.shape == (steps + 1,) and np.all(np.isfinite(total))
        assert float(np.asarray(run.kinetic_energy)[-1]) > 5.0
        drift.append(abs(total[-1] - total[0]))
    # Velocity Verlet has an error of second order only if the forces belong to the energy.
    assert drift[0] < 0.5
    assert drift[0] / drift[1] == pytest.approx(4.0, abs=0.3)

    run = simulate_nvt(
        start,
        mx.zeros_like(start),
        masses=masses,
        force_terms=terms,
        config=config(5e-4, 2),
        thermostat=LangevinThermostat(temperature=300.0, friction=1.0, seed=7),
    )
    assert np.all(np.isfinite(np.asarray(run.potential_energy)))

    relaxed = minimize_energy(positions, terms, method="l-bfgs-two-loop", max_steps=5)
    assert _value(relaxed.energy) < energy(positions) - 1.0


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"qm_indices": [0, 1, 3]}, r"atoms \[3\] are in both"),
        ({"qm_indices": [0, 1, True]}, "qm_indices must contain integers, not bools"),
        ({"qm_indices": deque([0, 1, True])}, "qm_indices must contain integers, not bools"),
        ({"qm_indices": np.array([True, True, True])}, "qm_indices must be a nonempty 1D"),
        ({"qm_indices": [0.0, 1.0, 2.0]}, "qm_indices must be a nonempty 1D"),
        ({"qm_indices": [0, 1, 1]}, "qm_indices must not repeat"),
        ({"qm_indices": [0, 1]}, "qm_term has 3 atoms, but qm_indices has 2"),
        ({"mm_indices": (), "mm_charges": ()}, "mm_indices must be a nonempty 1D"),
        ({"mm_indices": [3, 4, -1]}, r"mm_indices must lie in \[0, atom_count=6\)"),
        ({"atom_count": 5}, r"mm_indices must lie in \[0, atom_count=5\)"),
        ({"atom_count": True}, "atom_count must be an integer"),
        ({"mm_charges": [0.1, np.nan, 0.1]}, "mm_charges must be finite"),
        ({"mm_charges": [0.1, 0.1]}, r"mm_charges must be finite with shape \(3,\)"),
        ({"mm_charges": [True, False, True]}, "mm_charges must contain real numeric"),
        ({"name": " "}, "name must be a nonempty string"),
    ],
)
def test_invalid_partitions_are_refused(changes: dict, message: str) -> None:
    arguments = {
        "qm_indices": [0, 1, 2],
        "mm_indices": [3, 4, 5],
        "mm_charges": _CHARGES,
        "atom_count": 6,
    }
    qm_term = QCForceTerm(["O", "H", "H"], "sto-3g")
    ElectrostaticQMMMForceTerm(qm_term, **arguments)
    with pytest.raises(ValueError, match=message):
        ElectrostaticQMMMForceTerm(qm_term, **(arguments | changes))


def test_unsuitable_qm_terms_and_coordinates_are_refused() -> None:
    """The adapter needs a free QM term with known units and finite open coordinates."""

    partition = ([0, 1, 2], [3, 4, 5], _CHARGES)
    fixed = QCForceTerm(
        ["O", "H", "H"],
        "sto-3g",
        point_charges=PointChargeField.from_angstrom(_MM_WATER, _CHARGES),
    )
    with pytest.raises(ValueError, match="already has point_charges"):
        ElectrostaticQMMMForceTerm(fixed, *partition, atom_count=6)
    good = {"energy_forces_with_mm": print, "unit": "angstrom", "energy_unit": "eV"}
    for changes, message in (
        ({"energy_forces_with_mm": None}, "must provide energy_forces_with_mm"),
        ({"unit": "nm"}, "unit must be 'angstrom' or 'bohr'"),
        ({"energy_unit": "rydberg"}, "energy_unit"),
        ({"energy_unit": None}, "energy_unit"),
    ):
        with pytest.raises(ValueError, match=message):
            ElectrostaticQMMMForceTerm(
                SimpleNamespace(**(good | changes)), *partition, atom_count=6
            )

    positions, _, qmmm = _water_pair()
    for flag in ("uses_neighbor_list", "supports_virial", "supports_npt", "supports_compile"):
        assert getattr(qmmm, flag) is False
    for method in (qmmm.energy_forces, qmmm.potential_energy):
        with pytest.raises(ValueError, match="non-periodic clusters"):
            method(_f64(positions), Cell.orthorhombic((30.0, 30.0, 30.0)))
        with pytest.raises(ValueError, match=r"shape \(6, 3\)"):
            method(_f64(positions[:5]))
        broken = positions.copy()
        broken[4, 1] = np.inf
        with pytest.raises(ValueError, match="positions must be finite"):
            method(_f64(broken))


def test_output_is_float32_on_a_gpu_and_needs_mm_forces(monkeypatch) -> None:
    """Float64 arrays cannot be used on Metal, whatever dtype the caller passes."""

    def evaluate(positions, *, point_charges, cell):
        mm_forces = mx.ones((3, 3), dtype=mx.float32) if with_forces else None
        return mx.array(-1.5, dtype=mx.float32), mx.ones((3, 3), dtype=mx.float32), mm_forces

    stub = SimpleNamespace(energy_forces_with_mm=evaluate, unit="angstrom", energy_unit="eV")
    term = ElectrostaticQMMMForceTerm(stub, [0, 1, 2], [3, 4, 5], _CHARGES, atom_count=6)
    positions = np.vstack([_WATER, _MM_WATER])
    with_forces = True
    with monkeypatch.context() as patch:
        patch.setattr(mx, "default_device", lambda: mx.gpu)
        for given in (positions, _f64(positions), mx.array(positions, dtype=mx.float16)):
            energy, forces = term.energy_forces(given)
            assert energy.dtype == forces.dtype == mx.float32
            assert _value(energy) == -1.5
    with_forces = False
    with pytest.raises(ValueError, match="energy_forces_with_mm returned no MM forces"):
        term.energy_forces(_f64(positions))


def test_force_fields_that_would_count_twice_are_refused() -> None:
    """Every classical input that does not match the QM/MM partition stops the split."""

    _, (bonds, _, nonbonded), qmmm = _water_pair()
    cut = Topology.from_sequences(n_atoms=6, bonds=[(2, 3)])
    charged = np.tile(_CHARGES, 2)
    charged[4] = 0.5
    cases = [
        (replace(nonbonded, coulomb_constant=332.0637), "need 1389.35"),
        (replace(nonbonded, charges=charged), "gives atom 4 the charge 0.5"),
        (replace(nonbonded, topology=cut), r"topology.bonds joins QM and MM atoms \[2, 3\]"),
        (
            replace(
                nonbonded,
                exception_pairs=[(0, 5)],
                exception_charge_products=[0.0],
                exception_sigma=[1.0],
                exception_epsilon=[0.0],
            ),
            r"exception_pairs joins QM and MM atoms \[0, 5\]",
        ),
        (replace(bonds, bonds=[(0, 1), (0, 2), (3, 4), (2, 5)]), r"joins QM and MM atoms \[2, 5\]"),
        (replace(bonds, bonds=[(0, 1), (0, 2), (3, 4), (3, 6)]), "refers to atom 6"),
        (
            NonbondedPotential(
                sigma=[1.0], epsilon=[1.0], charges=[0.0], coulomb_constant=1389.35
            ),
            "has 1 charges, but the system has 6 atoms",
        ),
        (replace(bonds, bonds=[(0, 1), (0, 2), (3, 4), (3, -1)]), "refers to atom -1"),
        (replace(nonbonded, lambda_lj=0.5), "scales interactions with lambda"),
        (replace(nonbonded, lambda_electrostatics=0.5), "scales interactions with lambda"),
        (
            CoulombPotential(
                charges=nonbonded.charges,
                coulomb_constant=nonbonded.coulomb_constant,
                topology=Topology.from_sequences(n_atoms=7),
            ),
            "topology has 7 atoms, but the system has 6",
        ),
        (replace(nonbonded, electrostatics="ewald_reference"), "needs 'cutoff'"),
        (
            PositionalRestraintPotential(np.zeros((6, 3)), np.ones(6, dtype=bool), k=1.0),
            "cannot remove the QM part of a PositionalRestraintPotential",
        ),
    ]
    for term, message in cases:
        with pytest.raises(ValueError, match=message):
            prepare_cluster_qmmm_classical_terms(qmmm, [term])

    # A charged site that no index set lists, such as the fourth site of a QM water model.
    site = ElectrostaticQMMMForceTerm(
        qmmm.qm_term, [0, 1, 2], [4, 5], _CHARGES[1:], atom_count=6
    )
    with pytest.raises(ValueError, match="gives atom 3 the charge -0.834, .* sees 0"):
        prepare_cluster_qmmm_classical_terms(site, [nonbonded])
    with pytest.raises(ValueError, match="qmmm_term must be"):
        prepare_cluster_qmmm_classical_terms(qmmm.qm_term, [nonbonded])
    with pytest.raises(ValueError, match="force_terms must be a list or tuple"):
        prepare_cluster_qmmm_classical_terms(qmmm, nonbonded)


def _observe_qmmm_metal_operators(
    patch: pytest.MonkeyPatch,
    *,
    include_cphf: bool,
) -> dict[str, int]:
    """Attach pass-through spies for the Metal QC embedding, ERI, and CPHF operators."""

    gpu = mx.Device(mx.gpu, 0)
    counts = {
        "embedding_v": 0,
        "embedding_grad": 0,
        "eri_3c": 0,
        "eri_3c_grad": 0,
        "cphf_response": 0,
    }

    orig_v = _qc_embedding.compute_point_charge_attraction_metal
    orig_g = _qc_embedding.contract_point_charge_gradients_metal
    orig_eri = _qc_grad_metal.compute_eri_3c_metal
    orig_eri_grad = _qc_grad_metal.contract_eri_3c_gradient_metal

    def _spy_v(*args, **kwargs):
        assert mx.default_device() == gpu
        counts["embedding_v"] += 1
        return orig_v(*args, **kwargs)

    def _spy_g(*args, **kwargs):
        assert mx.default_device() == gpu
        counts["embedding_grad"] += 1
        return orig_g(*args, **kwargs)

    def _spy_eri(*args, **kwargs):
        assert mx.default_device() == gpu
        counts["eri_3c"] += 1
        return orig_eri(*args, **kwargs)

    def _spy_eri_grad(*args, **kwargs):
        assert mx.default_device() == gpu
        counts["eri_3c_grad"] += 1
        return orig_eri_grad(*args, **kwargs)

    patch.setattr(_qc_embedding, "compute_point_charge_attraction_metal", _spy_v)
    patch.setattr(_qc_embedding, "contract_point_charge_gradients_metal", _spy_g)
    patch.setattr(_qc_grad_metal, "compute_eri_3c_metal", _spy_eri)
    patch.setattr(_qc_grad_metal, "contract_eri_3c_gradient_metal", _spy_eri_grad)

    if include_cphf:
        orig_cphf = _qc_grad_metal.ClosedShellCPHFMetalOperator.response

        def _spy_cphf(self, *args, **kwargs):
            assert mx.default_device() == gpu
            counts["cphf_response"] += 1
            return orig_cphf(self, *args, **kwargs)

        patch.setattr(_qc_grad_metal.ClosedShellCPHFMetalOperator, "response", _spy_cphf)

    return counts


def _verify_qmmm_metal_workflow(
    monkeypatch: pytest.MonkeyPatch,
    *,
    build_qm_term,
    include_cphf: bool,
    min_energy_drop: float,
) -> None:
    """Verify Metal QM/MM operator dispatch, composition, minimization, and CPU parity."""

    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")

    positions, cpu_force_field, _ = _water_pair()
    qm_cpu = build_qm_term("cpu")
    qmmm_cpu = ElectrostaticQMMMForceTerm(qm_cpu, [0, 1, 2], [3, 4, 5], _CHARGES, atom_count=6)
    classical_cpu = prepare_cluster_qmmm_classical_terms(qmmm_cpu, cpu_force_field)
    terms_cpu = (qmmm_cpu, *classical_cpu)

    e_qmmm_cpu, f_qmmm_cpu = qmmm_cpu.energy_forces(_f64(positions))
    e_total_cpu, f_total_cpu = _energy_forces_from_terms(
        _f64(positions), terms_cpu, cell=None, pairs=None
    )
    mx.eval(e_qmmm_cpu, f_qmmm_cpu, e_total_cpu, f_total_cpu)
    assert e_qmmm_cpu.dtype == f_qmmm_cpu.dtype == mx.float64
    assert e_total_cpu.dtype == f_total_cpu.dtype == mx.float64
    e_qmmm_cpu_val = _value(e_qmmm_cpu)
    f_qmmm_cpu_np = np.asarray(f_qmmm_cpu, dtype=np.float64)
    e_total_cpu_val = _value(e_total_cpu)
    f_total_cpu_np = np.asarray(f_total_cpu, dtype=np.float64)

    relaxed_cpu = minimize_energy(
        mx.array(positions, dtype=mx.float32),
        terms_cpu,
        method="l-bfgs-two-loop",
        max_steps=2,
    )
    mx.eval(relaxed_cpu.positions, relaxed_cpu.energy, relaxed_cpu.energy_history)
    relaxed_cpu_energy = _value(relaxed_cpu.energy)
    relaxed_cpu_pos = np.asarray(relaxed_cpu.positions, dtype=np.float64)

    gpu = mx.Device(mx.gpu, 0)
    sentinel_cache = 256 << 20
    with metal_device(monkeypatch), monkeypatch.context() as patch:
        orig_cache = mx.set_cache_limit(sentinel_cache)
        try:
            assert mx.default_device() == gpu
            counts = _observe_qmmm_metal_operators(patch, include_cphf=include_cphf)

            _, gpu_force_field, _ = _water_pair()
            qm_gpu = build_qm_term("metal")
            qmmm_gpu = ElectrostaticQMMMForceTerm(
                qm_gpu, [0, 1, 2], [3, 4, 5], _CHARGES, atom_count=6
            )
            classical_gpu = prepare_cluster_qmmm_classical_terms(qmmm_gpu, gpu_force_field)
            terms_gpu = (qmmm_gpu, *classical_gpu)
            pos_f32 = mx.array(positions, dtype=mx.float32)

            e_qmmm_gpu, f_qmmm_gpu = qmmm_gpu.energy_forces(pos_f32)
            e_total_gpu, f_total_gpu = _energy_forces_from_terms(
                pos_f32, terms_gpu, cell=None, pairs=None
            )
            mx.eval(e_qmmm_gpu, f_qmmm_gpu, e_total_gpu, f_total_gpu)
            mx.synchronize()
            assert mx.default_device() == gpu

            assert e_qmmm_gpu.dtype == f_qmmm_gpu.dtype == mx.float32
            assert e_total_gpu.dtype == f_total_gpu.dtype == mx.float32
            assert counts["embedding_v"] >= 2
            assert counts["embedding_grad"] >= 2
            assert counts["eri_3c"] >= 2
            assert counts["eri_3c_grad"] >= 2
            if include_cphf:
                assert counts["cphf_response"] >= 2
                assert qm_gpu.last_result is not None
                assert qm_gpu.last_result.cphf_converged

            e_qmmm_gpu_val = _value(e_qmmm_gpu)
            f_qmmm_gpu_np = np.asarray(f_qmmm_gpu, dtype=np.float64)
            e_total_gpu_val = _value(e_total_gpu)
            f_total_gpu_np = np.asarray(f_total_gpu, dtype=np.float64)

            np.testing.assert_allclose(e_qmmm_gpu_val, e_qmmm_cpu_val, rtol=1e-6, atol=5e-2)
            np.testing.assert_allclose(f_qmmm_gpu_np, f_qmmm_cpu_np, rtol=1e-3, atol=5e-2)
            np.testing.assert_allclose(e_total_gpu_val, e_total_cpu_val, rtol=1e-6, atol=5e-2)
            np.testing.assert_allclose(f_total_gpu_np, f_total_cpu_np, rtol=1e-3, atol=5e-2)
            assert float(np.max(np.abs(np.sum(f_total_gpu_np, axis=0)))) < 5e-2

            before_min = dict(counts)
            relaxed_gpu = minimize_energy(
                pos_f32,
                terms_gpu,
                method="l-bfgs-two-loop",
                max_steps=2,
            )
            mx.eval(relaxed_gpu.positions, relaxed_gpu.energy, relaxed_gpu.energy_history)
            mx.synchronize()
            assert mx.default_device() == gpu

            for key in ("embedding_v", "embedding_grad", "eri_3c", "eri_3c_grad"):
                assert counts[key] > before_min[key]
            if include_cphf:
                assert counts["cphf_response"] > before_min["cphf_response"]
                assert qm_gpu.last_result is not None
                assert qm_gpu.last_result.cphf_converged

            assert relaxed_gpu.energy.dtype == mx.float32
            assert relaxed_gpu.positions.dtype == mx.float32
            assert relaxed_gpu.steps == 2
            history = np.asarray(relaxed_gpu.energy_history, dtype=np.float64)
            assert np.all(np.isfinite(history))
            assert np.all(np.diff(history) <= 0.0)
            relaxed_gpu_energy = _value(relaxed_gpu.energy)
            assert relaxed_gpu_energy < e_total_gpu_val - min_energy_drop
            np.testing.assert_allclose(relaxed_gpu_energy, relaxed_cpu_energy, rtol=1e-6, atol=1e-1)
            np.testing.assert_allclose(
                np.asarray(relaxed_gpu.positions, dtype=np.float64),
                relaxed_cpu_pos,
                rtol=0.0,
                atol=5e-3,
            )

            assert mx.set_cache_limit(sentinel_cache) == sentinel_cache
        finally:
            mx.set_cache_limit(orig_cache)


@pytest.mark.gpu
def test_qmmm_rhf_metal_matches_cpu_and_minimizes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ground-state RHF QM/MM runs on Metal, composes classical terms, and minimizes."""

    _verify_qmmm_metal_workflow(
        monkeypatch,
        build_qm_term=lambda backend: QCForceTerm(
            ["O", "H", "H"],
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            method="rhf",
            backend=backend,
        ),
        include_cphf=False,
        min_energy_drop=1.0,
    )


@pytest.mark.gpu
def test_qmmm_cis_metal_matches_cpu_and_minimizes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify excited-state CIS QM/MM runs on Metal, solves CPHF, and minimizes."""

    _verify_qmmm_metal_workflow(
        monkeypatch,
        build_qm_term=lambda backend: CISForceTerm(
            ["O", "H", "H"],
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            state_index=1,
            backend=backend,
        ),
        include_cphf=True,
        min_energy_drop=10.0,
    )
