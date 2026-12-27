"""Harmonic modes, Hessians, torsional inertia and rotation against independent references."""

from __future__ import annotations

import math
import tracemalloc
from dataclasses import replace

import numpy as np
import pytest
import scipy.linalg

from mlx_atomistic import _admission
from mlx_atomistic.hindered_rotor import compute_hindered_rotor_thermal
from mlx_atomistic.qc import (
    HarmonicModes,
    MolecularSystem,
    build_ri_integrals,
    compute_harmonic_modes,
    compute_numerical_hessian,
    compute_rigid_rotor_thermal,
    compute_torsional_inertia,
    load_basis,
    rotate_to_dihedral,
    run_rhf,
    run_rhf_gradient,
)
from mlx_atomistic.qc import vibrations as module

# Wavenumber in 1/cm of a curvature of 1 hartree/(bohr**2 u), from CODATA 2018 in SI units.
_HARTREE_J, _BOHR_M, _U_KG, _LIGHT_CM_S = (
    4.3597447222071e-18, 5.29177210903e-11, 1.66053906660e-27, 2.99792458e10
)  # fmt: skip
_WAVENUMBER = math.sqrt(_HARTREE_J / _U_KG) / _BOHR_M / (2.0 * math.pi * _LIGHT_CM_S)

# A bent molecule and one without any symmetry, in bohr.
_BENT = np.array([[0.0, 0.1, 0.0], [1.4, 1.2, 0.2], [-1.5, 1.1, -0.1]])
_TWISTED = np.array([[0.0, 0.0, 0.0], [2.6, 0.1, 0.0], [3.3, 1.7, 0.4], [-0.8, 0.9, 1.5]])
_MASSES = np.array([16.0, 1.0, 2.0, 12.0])


def _molecule(positions: np.ndarray, symbols: str = "") -> MolecularSystem:
    names = list(symbols) or ["He"] * len(positions)
    return MolecularSystem.from_positions(names, positions, unit="bohr")


def _stretches(positions: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray:
    """Return the derivative of each distance with respect to all coordinates."""

    rows = np.zeros((len(pairs), *positions.shape))
    for row, (i, j) in zip(rows, pairs, strict=True):
        row[i] = (positions[i] - positions[j]) / np.linalg.norm(positions[i] - positions[j])
        row[j] = -row[i]
    return rows.reshape(len(pairs), -1)


def _spring_hessian(positions: np.ndarray, constants: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Return the Hessian of springs at rest between all pairs, and their derivatives."""

    pairs = [(i, j) for i in range(len(positions)) for j in range(i)]
    rows = _stretches(positions, pairs)
    return rows.T @ np.diag(constants) @ rows, rows


def _expected(rows: np.ndarray, constants: list[float], masses: np.ndarray) -> np.ndarray:
    """Return wavenumbers from Wilson's equation in the distances, without rigid motion."""

    inverse_kinetic = rows / np.repeat(masses, 3) @ rows.T
    curvatures = scipy.linalg.eigh(
        np.diag(constants), np.linalg.inv(inverse_kinetic), eigvals_only=True
    )
    return np.sign(curvatures) * np.sqrt(np.abs(curvatures)) * _WAVENUMBER


def _metric(result: HarmonicModes, masses: np.ndarray) -> np.ndarray:
    return np.einsum("pia,i,qia->pq", result.modes, masses, result.modes)


@pytest.mark.parametrize("masses", [(1.0, 1.0), (1.0, 2.0), (12.0, 15.99491462)])
def test_diatomic_scales_with_its_reduced_mass(masses):
    positions = np.array([[0.3, -0.2, 0.5], [1.5, 1.4, 0.2]])
    hessian, _ = _spring_hessian(positions, [0.4])
    result = compute_harmonic_modes(_molecule(positions), masses_u=masses, hessian=hessian)
    reduced = masses[0] * masses[1] / sum(masses)
    assert result.rigid_directions == 5
    np.testing.assert_allclose(
        result.wavenumbers_cm1, [math.sqrt(0.4 / reduced) * _WAVENUMBER], rtol=1e-8
    )
    # In this metric the bond changes by the inverse root of the reduced mass.
    change = result.modes[0, 0] - result.modes[0, 1]
    assert np.sum(change**2) == pytest.approx(1.0 / reduced, rel=1e-12)
    assert result.rigid_residual_cm1 < 1e-2


def test_linear_triatomic_has_a_degenerate_bend():
    length, stretch, bend = 2.2, 0.9, 0.12
    masses = np.array([16.0, 12.0, 16.0])
    along, across, turned = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    positions = np.outer([-length, 0.0, length], along)
    hessian = _spring_hessian(positions, [stretch, 0.0, stretch])[0]
    bends = [np.outer([1.0, -2.0, 1.0], axis).ravel() / length for axis in (across, turned)]
    hessian += bend * sum(np.outer(row, row) for row in bends)
    result = compute_harmonic_modes(_molecule(positions), masses_u=masses, hessian=hessian)
    assert result.rigid_directions == 5
    # Textbook expressions for a symmetric linear molecule.
    expected = [
        bend / length**2 * (2.0 / 16.0 + 4.0 / 12.0),
        bend / length**2 * (2.0 / 16.0 + 4.0 / 12.0),
        stretch / 16.0,
        stretch * (1.0 / 16.0 + 2.0 / 12.0),
    ]
    np.testing.assert_allclose(result.wavenumbers_cm1, np.sqrt(expected) * _WAVENUMBER, rtol=1e-8)
    # Any two orthogonal bends may come back, so compare the plane that they span.
    roots = np.repeat(np.sqrt(masses), 3)
    plane = np.array(bends) / roots
    plane /= np.linalg.norm(plane, axis=1, keepdims=True)
    found = result.modes[:2].reshape(2, -1) * roots
    np.testing.assert_allclose(found.T @ found, plane.T @ plane, atol=1e-12)


@pytest.mark.parametrize(
    ("positions", "constants"),
    [
        pytest.param(_BENT, [0.5, 0.4, -0.05], id="three-atoms"),
        pytest.param(_TWISTED, [0.5, 0.3, 0.6, 0.45, -0.1, 0.02], id="four-atoms"),
    ],
)
def test_saddle_of_a_bent_molecule_keeps_its_negative_mode(positions, constants):
    masses = _MASSES[: len(positions)]
    hessian, rows = _spring_hessian(positions, constants)
    result = compute_harmonic_modes(_molecule(positions), masses_u=masses, hessian=hessian)
    expected = _expected(rows, constants, masses)
    assert expected[0] < -100.0 < 100.0 < expected[1]
    assert result.rigid_directions == 6
    np.testing.assert_allclose(result.wavenumbers_cm1, expected, rtol=1e-8)
    np.testing.assert_allclose(_metric(result, masses), np.eye(len(constants)), atol=1e-12)
    # The modes carry the curvature that their wavenumbers state.
    flat = result.modes.reshape(len(constants), -1)
    curvatures = np.sign(expected) * (expected / _WAVENUMBER) ** 2
    np.testing.assert_allclose(flat @ hessian @ flat.T, np.diag(curvatures), atol=1e-8)
    # No mode moves the center of mass or turns the molecule.
    np.testing.assert_allclose(masses @ result.modes, 0.0, atol=1e-12)
    turning = np.cross(positions, masses[:, None] * result.modes)
    np.testing.assert_allclose(np.sum(turning, axis=1), 0.0, atol=1e-11)


def test_soft_modes_survive_although_rigid_motion_costs_more():
    constants = [0.5, 0.4, 1e-9]
    masses = _MASSES[:3]
    hessian, rows = _spring_hessian(_BENT, constants)
    # An external field holds the atoms in place with a force that grows with their mass.
    held = hessian + np.diag(np.repeat(masses, 3)) * 1e-5
    held -= 1e-5 * rows.T @ np.linalg.solve(rows / np.repeat(masses, 3) @ rows.T, rows)
    molecule = _molecule(_BENT)
    free = compute_harmonic_modes(molecule, masses_u=masses, hessian=hessian)
    kept = compute_harmonic_modes(molecule, masses_u=masses, hessian=held)
    expected = _expected(rows, constants, masses)
    assert 0.1 < expected[0] < 1.0
    for result in (free, kept):
        np.testing.assert_allclose(result.wavenumbers_cm1, expected, rtol=1e-5)
    assert free.rigid_residual_cm1 < 0.02
    assert kept.rigid_residual_cm1 == pytest.approx(math.sqrt(1e-5) * _WAVENUMBER, rel=1e-6)


def test_modes_follow_the_molecule_when_it_moves_turns_or_is_relabeled():
    masses = _MASSES
    constants = [0.5, 0.3, 0.6, 0.45, -0.1, 0.02]
    hessian, _ = _spring_hessian(_TWISTED, constants)
    before = compute_harmonic_modes(_molecule(_TWISTED), masses_u=masses, hessian=hessian)
    turn = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))[0]
    turn *= np.sign(np.linalg.det(turn))
    order = np.array([2, 0, 3, 1])
    blocks = hessian.reshape(4, 3, 4, 3)
    turned = np.einsum("ab,ibjc,dc->iajd", turn, blocks, turn)[order][:, :, order]
    positions = (_TWISTED @ turn.T + [40.0, -70.0, 90.0])[order]
    after = compute_harmonic_modes(
        _molecule(positions), masses_u=masses[order], hessian=turned.reshape(12, 12)
    )
    np.testing.assert_allclose(after.wavenumbers_cm1, before.wavenumbers_cm1, rtol=1e-9)
    overlaps = np.einsum(
        "pia,i,pia->p", after.modes, masses[order], (before.modes @ turn.T)[:, order]
    )
    np.testing.assert_allclose(np.abs(overlaps), 1.0, atol=1e-10)


@pytest.mark.parametrize(("offset", "n_rigid"), [(0.0, 5), (1e-5, 5), (1e-2, 6), (1.0, 6)])
def test_nearly_linear_molecules_count_as_linear(offset, n_rigid):
    positions = np.array([[-2.0, 0.0, 0.0], [0.0, offset, 0.0], [2.0, 0.0, 0.0]])
    hessian, _ = _spring_hessian(positions, [0.4, 0.1, 0.4])
    result = compute_harmonic_modes(_molecule(positions), masses_u=[1.0, 1.0, 1.0], hessian=hessian)
    assert result.rigid_directions == n_rigid
    assert result.wavenumbers_cm1.shape == (9 - n_rigid,)


def test_single_atom_has_no_vibration():
    result = compute_harmonic_modes(
        _molecule(np.zeros((1, 3))), masses_u=[4.0], hessian=np.zeros((3, 3))
    )
    assert result.rigid_directions == 3
    assert result.wavenumbers_cm1.shape == (0,)
    assert result.modes.shape == (0, 1, 3)


def test_noise_is_averaged_and_reported_and_the_input_stays():
    hessian, _ = _spring_hessian(_BENT, [0.5, 0.4, 0.05])
    noisy = hessian.copy()
    noisy[7, 2] += 2e-6
    noisy[2, 7] -= 1e-6
    halved = hessian.copy()
    halved[7, 2] = halved[2, 7] = hessian[2, 7] + 0.5e-6
    copy = noisy.copy()
    molecule, masses = _molecule(_BENT), [16.0, 1.0, 2.0]
    result = compute_harmonic_modes(molecule, masses_u=masses, hessian=noisy)
    assert result.hessian_asymmetry == pytest.approx(3e-6, rel=1e-9)
    symmetric = compute_harmonic_modes(molecule, masses_u=masses, hessian=halved)
    np.testing.assert_allclose(result.wavenumbers_cm1, symmetric.wavenumbers_cm1, rtol=1e-12)
    np.testing.assert_array_equal(noisy, copy)
    assert noisy.flags.writeable
    assert not result.wavenumbers_cm1.flags.writeable
    assert not result.modes.flags.writeable


def _with(value: float) -> np.ndarray:
    matrix = np.eye(9)
    matrix[0, 0] = value
    return matrix


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"hessian": np.eye(9).reshape(3, 3, 3, 3)}, ValueError, r"shape \(9, 9\)"),
        ({"hessian": np.eye(9).ravel()}, ValueError, r"shape \(9, 9\)"),
        ({"hessian": np.eye(6)}, ValueError, r"shape \(9, 9\)"),
        ({"hessian": np.eye(9).tolist()}, TypeError, "NumPy array"),
        ({"hessian": np.eye(9) * 1j}, TypeError, "real numbers"),
        ({"hessian": _with(np.nan)}, ValueError, "finite"),
        ({"hessian": _with(np.inf)}, ValueError, "finite"),
        ({"hessian": np.eye(9) + np.eye(9, k=1) * 1e-3}, ValueError, "differ by 0.001"),
        ({"masses_u": [16.0, 1.0]}, ValueError, r"masses_u must have shape \(3,\)"),
        ({"masses_u": [16.0, 1.0, 0.0]}, ValueError, "positive"),
        ({"masses_u": [16.0, 1.0, -1.0]}, ValueError, "positive"),
        ({"masses_u": [16.0, 1.0, np.nan]}, ValueError, "finite"),
        ({"masses_u": ["O", "H", "H"]}, TypeError, "real numbers"),
        ({"masses_u": [True, 1.0, 1.0]}, TypeError, "real numbers"),
        ({"masses_u": (16, np.True_, 1)}, TypeError, "real numbers"),
        ({"masses_u": np.array([True, True, True])}, TypeError, "real numbers"),
        ({"system": _BENT}, TypeError, "MolecularSystem"),
    ],
)
def test_unsuitable_hessians_and_masses_are_refused(changes, error, message):
    inputs = {"system": _molecule(_BENT), "masses_u": [16.0, 1.0, 1.0], "hessian": np.eye(9)}
    inputs.update(changes)
    with pytest.raises(error, match=message):
        compute_harmonic_modes(inputs.pop("system"), **inputs)


def test_units_agree_with_si_constants():
    planck_j_s, electron_kg = 6.62607015e-34, 9.1093837015e-31
    wavenumber = _HARTREE_J / (planck_j_s * _LIGHT_CM_S)
    assert pytest.approx(wavenumber, rel=1e-9) == module._WAVENUMBER_PER_HARTREE
    assert pytest.approx(_U_KG / electron_kg, rel=1e-9) == module._ELECTRON_MASSES_PER_U
    assert pytest.approx(_WAVENUMBER, rel=1e-9) == module._WAVENUMBER_CM1


def _quadratic(center: np.ndarray, curvature: np.ndarray, slope: np.ndarray):
    """Return a callback with one reused gradient array, and the geometries it has seen."""

    seen: list[MolecularSystem] = []
    buffer = np.empty_like(center)

    def energy_gradient(molecule: MolecularSystem) -> tuple[float, np.ndarray]:
        seen.append(molecule)
        move = (molecule.positions_bohr - center).ravel()
        buffer[:] = (slope + curvature @ move).reshape(-1, 3)
        return float(slope @ move + 0.5 * move @ curvature @ move) - 3.0, buffer

    return energy_gradient, seen


def test_quadratic_energy_gives_its_own_hessian_from_two_calls_per_coordinate():
    raw = np.random.default_rng(6).normal(size=(9, 9))
    curvature = 0.1 * (raw + raw.T)
    assert np.linalg.eigvalsh(curvature)[0] < 0.0
    slope = np.linspace(-0.02, 0.03, 9)
    molecule = MolecularSystem.from_positions(["O", "H", "H"], _BENT, unit="bohr", charge=1, spin=1)
    energy_gradient, seen = _quadratic(_BENT, curvature, slope)
    result = compute_numerical_hessian(molecule, energy_gradient, step_bohr=2e-3)
    np.testing.assert_allclose(result.hessian, curvature, atol=1e-12)
    assert result.asymmetry < 1e-12
    assert result.energy == -3.0
    assert result.gradient_max == pytest.approx(0.03, rel=1e-14)
    assert result.step_bohr == 2e-3
    assert not result.hessian.flags.writeable
    # The given geometry comes first, then each coordinate on both sides.
    assert len(seen) == 19
    moves = np.array([(m.positions_bohr - _BENT).ravel() for m in seen])
    expected = np.zeros((19, 9))
    for coordinate in range(9):
        expected[2 * coordinate + 1 : 2 * coordinate + 3, coordinate] = 2e-3, -2e-3
    np.testing.assert_allclose(moves, expected, atol=1e-15)
    assert {(m.symbols, m.charge, m.spin) for m in seen} == {(("O", "H", "H"), 1, 1)}
    np.testing.assert_array_equal(molecule.positions_bohr, _BENT)


def test_rows_hold_the_response_to_one_displaced_coordinate():
    # A gradient that is no derivative of an energy shows which index is which.
    response = np.zeros((9, 9))
    response[5, 1] = 0.25
    energy_gradient, _ = _quadratic(_BENT, response.T, np.zeros(9))
    result = compute_numerical_hessian(_molecule(_BENT), energy_gradient)
    np.testing.assert_allclose(result.hessian, response, atol=1e-13)
    assert result.asymmetry == pytest.approx(0.25, rel=1e-12)


@pytest.mark.parametrize(
    ("reply", "error", "message"),
    [
        ((0.0, np.zeros(9)), ValueError, r"the gradient with atom 0 .* x must have shape \(3, 3\)"),
        ((0.0, np.full((3, 3), np.nan)), ValueError, "the gradient with atom 0 .* finite"),
        ((0.0, np.zeros((3, 3)) * 1j), TypeError, "the gradient with atom 0 .* real"),
        ((np.nan, np.zeros((3, 3))), ValueError, "the energy with atom 0 .* finite"),
        ((None, np.zeros((3, 3))), TypeError, "the energy with atom 0 .* real"),
        (np.zeros((3, 3)), TypeError, r"return \(energy, gradient\), got ndarray"),
        (RuntimeError("no convergence"), RuntimeError, "no convergence"),
    ],
)
def test_failed_evaluation_ends_the_calculation(reply, error, message):
    calls = []

    def energy_gradient(molecule: MolecularSystem):
        calls.append(molecule)
        if len(calls) < 3:
            return 0.0, np.zeros((3, 3))
        if isinstance(reply, Exception):
            raise reply
        return reply

    with pytest.raises(error, match=message):
        compute_numerical_hessian(_molecule(_BENT), energy_gradient)
    assert len(calls) == 3


def _uncalled(molecule: MolecularSystem):
    raise AssertionError("called")


@pytest.mark.parametrize("step", [0.0, -1e-3, math.nan, math.inf])
def test_steps_that_are_not_positive_are_refused_before_a_call(step):
    with pytest.raises(ValueError, match="step_bohr"):
        compute_numerical_hessian(_molecule(_BENT), _uncalled, step_bohr=step)


@pytest.mark.parametrize("distance", [2.0**42, 2.0**46, -(2.0**46)])
def test_coordinates_that_cannot_hold_the_step_are_refused_before_a_call(distance):
    # At 2**42 the step of 0.001 would become 1/1024, and at 2**46 it would vanish.
    far = _molecule(np.array([[distance, 0.0, 0.0], [distance + 2.0, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="rounding of the coordinates"):
        compute_numerical_hessian(far, _uncalled)


@pytest.mark.parametrize(("distance", "step"), [(1e5, 1e-3), (2.0**42, 1024.0), (0.0, 1e-7)])
def test_any_step_that_the_coordinates_hold_is_used(distance, step):
    positions = np.array([[distance, 0.0, 0.0], [distance + 2.0, 0.0, 0.0]])
    curvature = np.kron([[1.0, -1.0], [-1.0, 1.0]], np.diag([1.0, 0.0, 0.0]))
    energy_gradient, _ = _quadratic(positions, curvature, np.zeros(6))
    result = compute_numerical_hessian(_molecule(positions), energy_gradient, step_bohr=step)
    np.testing.assert_allclose(result.hessian, curvature, atol=1e-6)


def test_refused_memory_comes_before_any_work(monkeypatch):
    def refuse(*, additional_bytes: int) -> None:
        raise MemoryError("refused")

    def fail(*args, **kwargs):
        raise AssertionError("worked before the memory request")

    molecule = _molecule(_BENT)
    bound_modes = compute_harmonic_modes(molecule, masses_u=[16.0, 1.0, 1.0], hessian=np.eye(9))
    monkeypatch.setattr(_admission, "admit", refuse)
    with pytest.raises(MemoryError, match="refused"):
        compute_numerical_hessian(molecule, fail)
    monkeypatch.setattr(module, "_asymmetry", fail)
    monkeypatch.setattr(module, "_rigid_directions", fail)
    with pytest.raises(MemoryError, match="refused"):
        compute_harmonic_modes(
            molecule, masses_u=[16.0, 1.0, 1.0], hessian=np.eye(9, dtype=np.float32)
        )
    monkeypatch.setattr(module, "_real_array", fail)
    with pytest.raises(MemoryError, match="refused"):
        compute_torsional_inertia(molecule, np.eye(3), masses_u=[16.0, 1.0, 1.0])
    with pytest.raises(MemoryError, match="refused"):
        bound_modes.tangent_weights(molecule, np.eye(3, dtype=np.float32))
    monkeypatch.setattr(module, "_real_masses", fail)
    monkeypatch.setattr(module, "_principal_axes", fail)
    with pytest.raises(MemoryError, match="refused"):
        compute_rigid_rotor_thermal(
            molecule, masses_u=[16.0, 1.0, 1.0], symmetry_number=1, temperature_k=300.0
        )


def test_memory_requests_cover_the_measured_peak(monkeypatch):
    requests = []
    monkeypatch.setattr(
        _admission, "admit", lambda *, additional_bytes: requests.append(additional_bytes)
    )
    positions = 3.0 * np.random.default_rng(7).normal(size=(40, 3))
    molecule = _molecule(positions)
    buffer = np.zeros((40, 3))
    hessian = np.eye(120, dtype=np.float32)

    def modes() -> HarmonicModes:
        return compute_harmonic_modes(molecule, masses_u=np.ones(40), hessian=hessian)

    for work in (
        modes,
        lambda: compute_numerical_hessian(molecule, lambda moved: (0.0, buffer)),
    ):
        work()
        tracemalloc.start()
        work()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < requests[-1] < 4 * peak


def test_hydrogen_stretch_agrees_with_the_curvature_of_its_energy():
    length = 1.4

    def molecule(distance: float) -> MolecularSystem:
        return _molecule(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, distance]]), "HH")

    def energy_gradient(system: MolecularSystem) -> tuple[float, np.ndarray]:
        result = run_rhf_gradient(system, "sto-3g")
        return result.total_energy, result.gradient

    def energy(distance: float) -> float:
        system = molecule(distance)
        return run_rhf(build_ri_integrals(system, load_basis(system, "sto-3g"))).total_energy

    second = compute_numerical_hessian(molecule(length), energy_gradient)
    result = compute_harmonic_modes(
        molecule(length), masses_u=[1.00782503, 1.00782503], hessian=second.hessian
    )
    # Five total energies give the curvature along the bond without any gradient.
    h = 0.02
    samples = [energy(length + k * h) for k in (-2, -1, 0, 1, 2)]
    curvature = np.dot([-1.0, 16.0, -30.0, 16.0, -1.0], samples) / (12.0 * h * h)
    expected = math.sqrt(curvature / (0.5 * 1.00782503)) * _WAVENUMBER
    np.testing.assert_allclose(result.wavenumbers_cm1, [expected], rtol=1e-5)
    assert second.energy == pytest.approx(samples[2], abs=1e-10)
    assert second.asymmetry < 1e-6
    # The bond is slightly longer than the relaxed one, which leaves a small residual.
    assert result.rigid_directions == 5


# Hydrogen peroxide and a molecule without symmetry whose fourth to sixth atoms turn, in bohr.
_PEROXIDE = np.array([[-0.3, 1.8, 0.0], [0.0, 0.0, 0.0], [2.7, 0.0, 0.0], [3.1, -0.7, 1.6]])
_UNEVEN = np.array(
    [
        [-0.6, 1.6, 0.8],
        [0.0, 0.0, 0.0],
        [2.75, 0.0, 0.0],
        [3.5, 1.8, 0.7],
        [3.4, -1.7, 0.9],
        [3.9, 0.3, -2.4],
        [-0.7, -1.5, 0.9],
    ]
)
_ANGSTROM2 = (_BOHR_M * 1e10) ** 2


def _aligned_inertia(
    molecule: MolecularSystem, moving: list[int], angle: float, masses: np.ndarray
) -> float:
    """Return the inertia from two rotated molecules after the best rigid superposition."""

    step = 1e-4
    ends = [
        rotate_to_dihedral(molecule, (0, 1, 2, 3), moving, angle + turn)[0].positions_bohr
        for turn in (step, -step)
    ]
    first, last = (end - masses @ end / np.sum(masses) for end in ends)
    left, _, right = np.linalg.svd(last.T @ (masses[:, None] * first))
    superposed = first @ (left * [1.0, 1.0, np.linalg.det(left @ right)] @ right).T
    return float(masses @ np.sum((last - superposed) ** 2, axis=1)) / (2.0 * step) ** 2 * _ANGSTROM2


@pytest.mark.parametrize(
    ("positions", "moving", "masses"),
    [
        (_PEROXIDE, [3], [1.00782503, 15.99491462, 15.99491462, 1.00782503]),
        (_PEROXIDE, [3], [1.00782503, 15.99491462, 17.99915961, 2.01410178]),
        (_UNEVEN, [3, 4, 5], [1.0078, 14.0031, 12.0, 2.0141, 1.0078, 34.9689, 1.0078]),
    ],
)
@pytest.mark.parametrize("angle", [2.0 * math.pi / 3.0, -0.4])
def test_torsional_inertia_agrees_with_superposed_rotations(positions, moving, masses, angle):
    molecule, masses = _molecule(positions), np.array(masses)
    turned, tangent = rotate_to_dihedral(molecule, (0, 1, 2, 3), moving, angle)
    inertia = compute_torsional_inertia(turned, tangent, masses_u=masses)
    assert type(inertia) is float
    expected = _aligned_inertia(molecule, moving, angle, masses)
    assert inertia == pytest.approx(expected, abs=1e-7)
    # Neither a held side nor the two moments about the axis alone describe a free molecule.
    axis = (positions[2] - positions[1]) / np.linalg.norm(positions[2] - positions[1])
    arms = np.sum(np.cross(axis, turned.positions_bohr - positions[1]) ** 2, axis=1)
    held = float(masses[moving] @ arms[moving]) * _ANGSTROM2
    other = float(masses @ arms) * _ANGSTROM2 - held
    assert inertia < held * other / (held + other) - 1e-3 < held


@pytest.mark.parametrize("heavy", [1.00782503, 2.01410178])
def test_coaxial_tops_have_the_reduced_moment_of_their_axis(heavy):
    # Ethane keeps its threefold axis for both isotopes only if each end has equal masses.
    turns = 2.0 * math.pi / 3.0 * np.arange(3)
    ring = 1.9 * np.stack([np.zeros(3), np.cos(turns), np.sin(turns)], axis=1)
    carbons = np.array([[0.0, 0.0, 0.0], [2.9, 0.0, 0.0]])
    positions = np.concatenate([ring[:1] - [0.7, 0, 0], carbons, ring + [3.6, 0, 0]])
    positions = np.concatenate([positions, ring[1:] - [0.7, 0, 0]])
    masses = np.array([1.00782503, 12.0, 12.0, *[heavy] * 3, 1.00782503, 1.00782503])
    turned, tangent = rotate_to_dihedral(_molecule(positions), (0, 1, 2, 3), [3, 4, 5], 0.8)
    first, second = (3.0 * mass * 1.9**2 * _ANGSTROM2 for mass in (1.00782503, heavy))
    assert compute_torsional_inertia(turned, tangent, masses_u=masses) == pytest.approx(
        first * second / (first + second), rel=1e-12
    )


@pytest.mark.parametrize("heavy", [1.0, 1e8])
def test_torsional_inertia_does_not_depend_on_the_frame_or_the_moving_side(heavy):
    # With the large mass the internal part of one tangent is only 1e-4 of its length.
    masses = np.array([1.0, 16.0, 12.0, heavy])
    turned, tangent = rotate_to_dihedral(_molecule(_PEROXIDE), (0, 1, 2, 3), [3], 1.9)
    expected = compute_torsional_inertia(turned, tangent, masses_u=masses)
    opposite = rotate_to_dihedral(_molecule(_PEROXIDE), (3, 2, 1, 0), [0], 1.9)
    assert compute_torsional_inertia(*opposite, masses_u=masses) == pytest.approx(
        expected, rel=1e-10
    )
    rotation = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))[0]
    positions = turned.positions_bohr @ rotation.T + [30.0, -20.0, 10.0]
    moving = tangent @ rotation.T + np.cross([0.3, -0.8, 0.5], positions) + [2.0, 1.0, -3.0]
    for scale in (1.0, -3.0):
        inertia = compute_torsional_inertia(_molecule(positions), scale * moving, masses_u=masses)
        assert inertia == pytest.approx(scale**2 * expected, rel=1e-8)


def test_exact_coordinates_far_from_the_origin_keep_the_torsional_inertia():
    # Whole numbers stay exact in float64, so the shift changes no difference between atoms.
    positions = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    tangent = np.zeros((4, 3))
    tangent[3, 0] = -1.0
    masses = [2.01410178, 15.99491462, 15.99491462, 2.01410178]
    near, far = (
        compute_torsional_inertia(_molecule(positions + shift), tangent, masses_u=masses)
        for shift in (0.0, 2.0**36)
    )
    assert far == near == pytest.approx(0.25334667794257, rel=1e-12)


@pytest.mark.parametrize("shift", [0.0, 1e7])
@pytest.mark.parametrize(
    ("spin", "velocity"),
    [((0, 0, 0), 0.0), ((0, 0, 0), 0.7), ((1, 0, 0), 0.0), ((1, -2, 3), 0.0), ((1, 2, 0), 5.0)],
)
def test_motion_of_the_whole_molecule_has_no_torsional_inertia(shift, spin, velocity):
    tangent = np.cross(spin, _UNEVEN) + velocity
    with pytest.raises(ValueError, match="as a whole"):
        compute_torsional_inertia(
            _molecule(_UNEVEN + shift), tangent, masses_u=[1.0, 14.0, 12.0, 2.0, 1.0, 35.0, 1.0]
        )


@pytest.mark.parametrize("offset", [0.0, 1e-5])
def test_atoms_on_a_line_have_no_torsion(offset):
    positions = _PEROXIDE * [1.0, offset, offset]
    tangent = np.zeros((4, 3))
    tangent[3] = np.cross([1.0, 0.0, 0.0], positions[3])
    with pytest.raises(ValueError, match="linear"):
        compute_torsional_inertia(_molecule(positions), tangent, masses_u=[1.0, 16.0, 16.0, 1.0])


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"system": _BENT}, TypeError, "MolecularSystem"),
        ({"tangent": np.eye(3).tolist()}, TypeError, "NumPy array"),
        ({"tangent": np.eye(3) * 1j}, TypeError, "real numbers"),
        ({"tangent": np.eye(3).ravel()}, ValueError, r"shape \(3, 3\)"),
        ({"tangent": np.ones((4, 3))}, ValueError, r"shape \(3, 3\)"),
        ({"tangent": np.diag([1.0, np.nan, 1.0])}, ValueError, "finite"),
        ({"tangent": np.eye(3) * 1e200}, ValueError, "range of float64"),
        ({"masses_u": [16.0, 1.0]}, ValueError, r"masses_u must have shape \(3,\)"),
        ({"masses_u": [16.0, 1.0, 0.0]}, ValueError, "positive"),
        ({"masses_u": [16.0, 1.0, np.inf]}, ValueError, "finite"),
        ({"masses_u": [16.0, 1.0, True]}, TypeError, "real numbers"),
    ],
)
def test_unsuitable_tangents_and_masses_are_refused(changes, error, message):
    inputs = {"system": _molecule(_BENT), "tangent": np.eye(3), "masses_u": [16.0, 1.0, 1.0]}
    inputs.update(changes)
    with pytest.raises(error, match=message):
        compute_torsional_inertia(inputs.pop("system"), inputs.pop("tangent"), **inputs)


def test_one_small_memory_request_covers_the_torsional_inertia(monkeypatch):
    requests = []
    monkeypatch.setattr(
        _admission, "admit", lambda *, additional_bytes: requests.append(additional_bytes)
    )
    positions, tangent = 20.0 * np.random.default_rng(4).normal(size=(2, 400, 3))
    molecule, masses = _molecule(positions), [1.0] * 400
    tangent = tangent.astype(np.float32)
    compute_torsional_inertia(molecule, tangent, masses_u=masses)
    requests.clear()
    tracemalloc.start()
    compute_torsional_inertia(molecule, tangent, masses_u=masses)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(requests) == 1
    assert peak < requests[0] < 4 * peak


def test_torsional_inertia_sets_the_levels_of_the_free_rotor():
    turned, tangent = rotate_to_dihedral(_molecule(_PEROXIDE), (0, 1, 2, 3), [3], 2.0)
    inertia = compute_torsional_inertia(
        turned, tangent, masses_u=[1.0078, 15.9949, 15.9949, 2.0141]
    )
    rotor = compute_hindered_rotor_thermal(inertia, 298.15, max_angular_momentum=60)
    # The first two levels of a free rotor differ by hbar**2 / (2 I).
    planck, avogadro = 6.62607015e-34 / (2.0 * math.pi), 6.02214076e23
    gap = planck**2 / (2.0 * inertia * _U_KG * 1e-20) * avogadro * 1e-3
    assert rotor.first_excitation_kj_mol == pytest.approx(gap, rel=1e-8)


_PLANCK_J_S, _BOLTZMANN_J_K, _GAS_KJ_MOL_K = 6.62607015e-34, 1.380649e-23, 8.31446261815324e-3


def _inertia_tensor(positions: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Return the tensor in kg m**2 from the distances of all pairs, without a center of mass."""

    tensor = np.zeros((3, 3))
    for i in range(len(positions)):
        for j in range(i):
            arm = (positions[i] - positions[j]) * _BOHR_M
            pair = masses[i] * masses[j] / np.sum(masses) * _U_KG
            tensor += pair * (arm @ arm * np.eye(3) - np.outer(arm, arm))
    return tensor


@pytest.mark.parametrize(("masses", "symmetry"), [((14.0, 14.0), 2), ((12.0, 15.9949), 1)])
def test_dumbbell_rotates_about_two_axes(masses, symmetry):
    positions = np.array([[0.3, -0.2, 0.5], [1.5, 1.4, 0.2]])
    result = compute_rigid_rotor_thermal(
        _molecule(positions), masses_u=masses, symmetry_number=symmetry, temperature_k=310.0
    )
    reduced = masses[0] * masses[1] / sum(masses) * _U_KG
    moment = reduced * float(np.sum((positions[0] - positions[1]) ** 2)) * _BOHR_M**2
    # The textbook form with Planck's constant.
    partition = 8.0 * math.pi**2 * moment * _BOLTZMANN_J_K * 310.0 / _PLANCK_J_S**2 / symmetry
    theta = _PLANCK_J_S**2 / (8.0 * math.pi**2 * moment * _BOLTZMANN_J_K)
    assert result.rotational_temperatures_k == pytest.approx((theta, theta), rel=1e-8)
    assert result.log_partition_function == pytest.approx(math.log(partition), abs=1e-8)
    assert result.internal_energy_kj_mol == pytest.approx(_GAS_KJ_MOL_K * 310.0, rel=1e-14)
    assert result.heat_capacity_kj_mol_k == pytest.approx(_GAS_KJ_MOL_K, rel=1e-14)
    assert result.entropy_kj_mol_k == pytest.approx(
        _GAS_KJ_MOL_K * (1.0 + math.log(partition)), rel=1e-8
    )
    assert (result.temperature_k, result.symmetry_number) == (310.0, symmetry)


# A symmetric top with a threefold axis, as in ammonia, and an asymmetric one.
_PYRAMID = np.array([[0.0, 0.0, 0.7], [1.8, 0.0, 0.0], [-0.9, 1.8, 0.0], [-0.9, -1.8, 0.0]])
_PYRAMID[2:, 1] *= math.sqrt(3.0) / 2.0


@pytest.mark.parametrize(
    ("positions", "masses", "symmetry"),
    [(_PYRAMID, np.array([14.0, 1.0, 1.0, 1.0]), 3), (_TWISTED, _MASSES, 1)],
)
def test_nonlinear_molecule_rotates_about_three_axes(positions, masses, symmetry):
    result = compute_rigid_rotor_thermal(
        _molecule(positions), masses_u=masses, symmetry_number=symmetry, temperature_k=298.15
    )
    tensor = _inertia_tensor(positions, masses)
    scale = 8.0 * math.pi**2 * _BOLTZMANN_J_K / _PLANCK_J_S**2
    # The determinant is the product of the three moments.
    partition = math.sqrt(math.pi * (298.15 * scale) ** 3 * np.linalg.det(tensor)) / symmetry
    temperatures = result.rotational_temperatures_k
    assert type(temperatures) is tuple and all(type(value) is float for value in temperatures)
    assert temperatures == pytest.approx(1.0 / (scale * np.linalg.eigvalsh(tensor)), rel=1e-8)
    assert result.log_partition_function == pytest.approx(math.log(partition), abs=1e-7)
    assert result.internal_energy_kj_mol == pytest.approx(1.5 * _GAS_KJ_MOL_K * 298.15, rel=1e-14)
    assert result.heat_capacity_kj_mol_k == pytest.approx(1.5 * _GAS_KJ_MOL_K, rel=1e-14)
    assert result.helmholtz_energy_kj_mol == pytest.approx(
        result.internal_energy_kj_mol - 298.15 * result.entropy_kj_mol_k, rel=1e-13
    )
    # The entropy is also the slope of the free energy.
    below, above = (
        compute_rigid_rotor_thermal(
            _molecule(positions), masses_u=masses, symmetry_number=symmetry, temperature_k=value
        ).helmholtz_energy_kj_mol
        for value in (298.14, 298.16)
    )
    assert result.entropy_kj_mol_k == pytest.approx((below - above) / 0.02, rel=1e-8)


def test_rotation_depends_on_masses_and_symmetry_but_not_on_the_frame():
    def rotation(positions, masses, symmetry=1):
        return compute_rigid_rotor_thermal(
            _molecule(positions), masses_u=masses, symmetry_number=symmetry, temperature_k=300.0
        )

    expected = rotation(_TWISTED, _MASSES)
    turn = np.linalg.qr(np.random.default_rng(6).normal(size=(3, 3)))[0]
    order = [2, 0, 3, 1]
    moved = rotation(_TWISTED[order] @ turn.T + [40.0, -7.0, 3.0], _MASSES[order])
    assert moved.rotational_temperatures_k == pytest.approx(
        expected.rotational_temperatures_k, rel=1e-12
    )
    assert moved.helmholtz_energy_kj_mol == pytest.approx(
        expected.helmholtz_energy_kj_mol, rel=1e-12
    )

    # A heavier isotope closes the levels, which raises the entropy.
    heavier = rotation(_TWISTED, _MASSES + [0.0, 1.0, 0.0, 0.0])
    for heavy, light in zip(
        heavier.rotational_temperatures_k, expected.rotational_temperatures_k, strict=True
    ):
        assert heavy < light
    assert heavier.entropy_kj_mol_k > expected.entropy_kj_mol_k
    assert heavier.internal_energy_kj_mol == expected.internal_energy_kj_mol

    # Twice the symmetry number halves the distinct orientations.
    halved = rotation(_TWISTED, _MASSES, np.int64(2))
    assert type(halved.symmetry_number) is int
    step = _GAS_KJ_MOL_K * math.log(2.0)
    assert halved.helmholtz_energy_kj_mol - expected.helmholtz_energy_kj_mol == pytest.approx(
        300.0 * step, rel=1e-12
    )
    assert expected.entropy_kj_mol_k - halved.entropy_kj_mol_k == pytest.approx(step, rel=1e-12)
    for name in ("internal_energy_kj_mol", "heat_capacity_kj_mol_k", "rotational_temperatures_k"):
        assert getattr(halved, name) == getattr(expected, name)


@pytest.mark.parametrize(("offset", "n_axes"), [(0.0, 2), (1e-5, 2), (1e-2, 3)])
def test_rotation_counts_axes_like_the_harmonic_modes(offset, n_axes):
    positions = np.array([[-2.2, 0.0, 0.0], [0.0, offset, 0.0], [2.2, 0.0, 0.0]])
    result = compute_rigid_rotor_thermal(
        _molecule(positions), masses_u=[16.0, 12.0, 16.0], symmetry_number=2, temperature_k=300.0
    )
    assert len(result.rotational_temperatures_k) == n_axes
    assert result.heat_capacity_kj_mol_k == pytest.approx(0.5 * n_axes * _GAS_KJ_MOL_K)


def test_low_temperature_shows_in_the_rotational_temperatures():
    # The classical limit fails here. The result says so and is not replaced.
    result = compute_rigid_rotor_thermal(
        _molecule(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]])),
        masses_u=[1.00782503, 1.00782503],
        symmetry_number=2,
        temperature_k=20.0,
    )
    assert max(result.rotational_temperatures_k) > 80.0 > result.temperature_k
    assert result.entropy_kj_mol_k < 0.0


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"system": _BENT}, TypeError, "MolecularSystem"),
        ({"system": _molecule(_BENT[:1])}, ValueError, "at least two atoms"),
        ({"masses_u": [16.0, 1.0]}, ValueError, r"masses_u must have shape \(3,\)"),
        ({"masses_u": [16.0, 1.0, 0.0]}, ValueError, "positive"),
        ({"masses_u": [16.0, 1.0, np.nan]}, ValueError, "finite"),
        ({"masses_u": [16.0, 1.0, True]}, TypeError, "real numbers"),
        ({"masses_u": [1e-320] * 3}, ValueError, "rotational temperatures exceed"),
        ({"symmetry_number": 0}, ValueError, "at least 1"),
        ({"symmetry_number": True}, TypeError, "integer"),
        ({"symmetry_number": 2.0}, TypeError, "integer"),
        ({"temperature_k": 0.0}, ValueError, "positive"),
        ({"temperature_k": -1.0}, ValueError, "positive"),
        ({"temperature_k": np.inf}, ValueError, "finite"),
        ({"temperature_k": True}, TypeError, "real number"),
        ({"temperature_k": [300.0]}, TypeError, "real number"),
        ({"temperature_k": 1.7e308}, ValueError, "thermal quantities exceed"),
        ({"temperature_k": 5e-324}, ValueError, "thermal quantities exceed"),
    ],
)
def test_unsuitable_rotation_inputs_are_refused(changes, error, message):
    inputs = {
        "system": _molecule(_BENT),
        "masses_u": [16.0, 1.0, 1.0],
        "symmetry_number": 1,
        "temperature_k": 300.0,
    }
    inputs.update(changes)
    with pytest.raises(error, match=message):
        compute_rigid_rotor_thermal(inputs.pop("system"), **inputs)


def test_one_small_memory_request_covers_the_rotation(monkeypatch):
    requests = []
    monkeypatch.setattr(
        _admission, "admit", lambda *, additional_bytes: requests.append(additional_bytes)
    )
    molecule = _molecule(20.0 * np.random.default_rng(5).normal(size=(400, 3)))
    inputs = {"masses_u": [4.0] * 400, "symmetry_number": 1, "temperature_k": 300.0}
    compute_rigid_rotor_thermal(molecule, **inputs)
    requests.clear()
    tracemalloc.start()
    compute_rigid_rotor_thermal(molecule, **inputs)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(requests) == 1
    assert peak < requests[0] < 5 * peak


def test_tangent_weights_recover_exact_mode_mixtures_and_ignore_rigid_motion():
    constants = [0.5, 0.3, 0.6, 0.45, -0.1, 0.02]
    hessian, _ = _spring_hessian(_TWISTED, constants)
    molecule = _molecule(_TWISTED)
    modes = compute_harmonic_modes(molecule, masses_u=_MASSES, hessian=hessian)
    assert modes.wavenumbers_cm1[0] < -100.0 < modes.wavenumbers_cm1[3]

    rigid = np.cross([0.7, -1.2, 0.4], _TWISTED) + [2.5, -3.0, 1.5]
    tangent = 3.0 * modes.modes[0] + 4.0 * modes.modes[3] + rigid
    expected = np.array([0.36, 0.0, 0.0, 0.64, 0.0, 0.0])

    weights = modes.tangent_weights(molecule, tangent)
    assert weights.dtype == np.float64
    assert not weights.flags.writeable
    assert weights.shape == modes.wavenumbers_cm1.shape
    np.testing.assert_allclose(weights, expected, atol=1e-10)
    # Value-equal MolecularSystem instances are accepted.
    np.testing.assert_allclose(
        modes.tangent_weights(_molecule(_TWISTED), tangent), expected, atol=1e-10
    )
    # Weights do not depend on sign or nonzero scale.
    for scale in (-1.0, 7.5, -1e-200, 1e200):
        np.testing.assert_allclose(
            modes.tangent_weights(molecule, scale * tangent), expected, atol=1e-10
        )
    np.testing.assert_allclose(
        modes.tangent_weights(molecule, tangent.astype(np.float32)), expected, atol=1e-6
    )
    np.testing.assert_allclose(
        modes.tangent_weights(molecule, np.asfortranarray(tangent)), expected, atol=1e-10
    )

    # Soft modes stay in the original frequency order without being dropped.
    soft_hessian, _ = _spring_hessian(_BENT, [0.5, 0.4, 1e-9])
    soft_mol = _molecule(_BENT)
    soft_modes = compute_harmonic_modes(soft_mol, masses_u=_MASSES[:3], hessian=soft_hessian)
    assert 0.1 < soft_modes.wavenumbers_cm1[0] < 1.0
    np.testing.assert_allclose(
        soft_modes.tangent_weights(soft_mol, soft_modes.modes[0] + [1.0, -2.0, 0.5]),
        [1.0, 0.0, 0.0],
        atol=1e-10,
    )


def test_tangent_weights_compose_with_rotate_to_dihedral():
    masses = np.array([1.00782503, 15.99491462, 17.99915961, 2.01410178])
    angle = math.radians(120.0)
    peroxide = _molecule(_PEROXIDE)
    turned, tangent = rotate_to_dihedral(peroxide, (0, 1, 2, 3), [3], angle)
    hessian, _ = _spring_hessian(turned.positions_bohr, [0.5, 0.3, 0.6, 0.45, 0.15, 0.04])
    modes = compute_harmonic_modes(turned, masses_u=masses, hessian=hessian)

    weights = modes.tangent_weights(turned, tangent)
    assert np.sum(weights) == pytest.approx(1.0, abs=1e-12)

    # Independent reference from superposed finite rotations at +/- 1e-5 rad.
    step = 1e-5
    ends = [
        rotate_to_dihedral(peroxide, (0, 1, 2, 3), [3], angle + turn)[0].positions_bohr
        for turn in (step, -step)
    ]
    first, last = (end - masses @ end / np.sum(masses) for end in ends)
    left, _, right = np.linalg.svd(last.T @ (masses[:, None] * first))
    superposed = first @ (left * [1.0, 1.0, np.linalg.det(left @ right)] @ right).T
    # Align the centered difference to the turned frame by matching the superposed center.
    center = turned.positions_bohr - masses @ turned.positions_bohr / np.sum(masses)
    left_c, _, right_c = np.linalg.svd(center.T @ (masses[:, None] * last))
    rot_c = left_c * [1.0, 1.0, np.linalg.det(left_c @ right_c)] @ right_c
    delta = ((superposed - last) @ rot_c.T) / (2.0 * step)
    mw_delta = (np.sqrt(masses)[:, None] * delta).ravel()
    mw_delta /= np.linalg.norm(mw_delta)
    mw_modes = (np.sqrt(masses)[None, :, None] * modes.modes).reshape(len(weights), -1)
    expected_fd = (mw_modes @ mw_delta) ** 2
    np.testing.assert_allclose(weights, expected_fd, atol=1e-7)

    # Reversing the moving side changes only rigid motion and leaves all weights unchanged.
    turned_other, tangent_other = rotate_to_dihedral(peroxide, (3, 2, 1, 0), [0], angle)
    # Match the exact frame of `turned` with the same rigid rotation used on the opposite side.
    other_pos = turned_other.positions_bohr
    other_center = other_pos - masses @ other_pos / np.sum(masses)
    left_o, _, right_o = np.linalg.svd(center.T @ (masses[:, None] * other_center))
    rot_o = left_o * [1.0, 1.0, np.linalg.det(left_o @ right_o)] @ right_o
    np.testing.assert_allclose(
        modes.tangent_weights(turned, tangent_other @ rot_o.T), weights, atol=1e-12
    )


def test_tangent_weights_on_linear_molecule_and_degenerate_bend():
    length, stretch, bend = 2.2, 0.9, 0.12
    masses = np.array([16.0, 12.0, 16.0])
    along, across, turned = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    positions = np.outer([-length, 0.0, length], along)
    hessian = _spring_hessian(positions, [stretch, 0.0, stretch])[0]
    bends = [np.outer([1.0, -2.0, 1.0], axis).ravel() / length for axis in (across, turned)]
    hessian += bend * sum(np.outer(row, row) for row in bends)
    molecule = _molecule(positions)
    modes = compute_harmonic_modes(molecule, masses_u=masses, hessian=hessian)
    assert modes.rigid_directions == 5

    # Torsional inertia still refuses a linear molecule.
    with pytest.raises(ValueError, match="linear"):
        compute_torsional_inertia(molecule, modes.modes[0], masses_u=masses)

    # Mixing the two degenerate bends shifts individual weights while keeping their sum invariant.
    rigid = np.cross(across, positions) + [1.5, -0.5, 2.0]
    first_weights = []
    for theta in (0.0, 0.6, 1.25):
        bend_mix = math.cos(theta) * modes.modes[0] + math.sin(theta) * modes.modes[1]
        tangent = 3.0 * bend_mix + 4.0 * modes.modes[2] + rigid
        weights = modes.tangent_weights(molecule, tangent)
        assert weights.shape == (4,)
        assert weights[0] + weights[1] == pytest.approx(0.36, abs=1e-10)
        assert weights[2] == pytest.approx(0.64, abs=1e-10)
        assert weights[3] == pytest.approx(0.0, abs=1e-10)
        first_weights.append(float(weights[0]))
    assert max(first_weights) - min(first_weights) > 0.2

    # Pure translation and rotation on a linear molecule are still refused.
    for pure_rigid in (np.ones((3, 3)), np.cross(across, positions), np.zeros((3, 3))):
        with pytest.raises(ValueError, match="as a whole"):
            modes.tangent_weights(molecule, pure_rigid)


def test_tangent_weights_preserve_immutable_source_and_refuse_mismatches():
    masses = np.array([16.0, 1.0, 2.0, 12.0], dtype=np.float64)
    hessian, _ = _spring_hessian(_TWISTED, [0.5, 0.3, 0.6, 0.45, -0.1, 0.02])
    molecule = MolecularSystem.from_positions(
        ["O", "H", "H", "C"], _TWISTED, unit="bohr", charge=0, spin=0
    )
    modes = compute_harmonic_modes(molecule, masses_u=masses, hessian=hessian)
    tangent = 3.0 * modes.modes[0] + 4.0 * modes.modes[3]
    expected = np.array([0.36, 0.0, 0.0, 0.64, 0.0, 0.0])

    # Mutating the caller's mass array after mode construction does not affect stored masses.
    masses[:] = [1.0, 100.0, 200.0, 1.0]
    np.testing.assert_allclose(modes.tangent_weights(molecule, tangent), expected, atol=1e-10)

    # Public constructor, equality and repr stay usable, while detached modes are refused.
    unbound = HarmonicModes(
        wavenumbers_cm1=modes.wavenumbers_cm1,
        modes=modes.modes,
        rigid_directions=modes.rigid_directions,
        rigid_residual_cm1=modes.rigid_residual_cm1,
        hessian_asymmetry=modes.hessian_asymmetry,
    )
    assert np.array_equal(unbound.wavenumbers_cm1, modes.wavenumbers_cm1)
    assert np.array_equal(unbound.modes, modes.modes)
    assert repr(unbound) == repr(modes)
    for detached in (unbound, replace(modes), replace(modes, hessian_asymmetry=0.0)):
        with pytest.raises(ValueError, match="compute_harmonic_modes"):
            detached.tangent_weights(molecule, tangent)

    # Changed coordinate, atom order, charge or spin are refused by value.
    shifted = _TWISTED.copy()
    shifted[0, 0] += 1e-12
    for mismatch in (
        MolecularSystem.from_positions(["O", "H", "H", "C"], shifted, unit="bohr"),
        MolecularSystem.from_positions(["H", "O", "H", "C"], _TWISTED, unit="bohr"),
        MolecularSystem.from_positions(
            ["O", "H", "H", "C"], _TWISTED, unit="bohr", charge=2, spin=0
        ),
        MolecularSystem.from_positions(
            ["O", "H", "H", "C"], _TWISTED, unit="bohr", charge=0, spin=2
        ),
    ):
        with pytest.raises(ValueError, match="must match"):
            modes.tangent_weights(mismatch, tangent)

    # A single atom has no internal motion.
    atom = _molecule(np.zeros((1, 3)))
    atom_modes = compute_harmonic_modes(atom, masses_u=[4.0], hessian=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="at least two atoms"):
        atom_modes.tangent_weights(atom, np.ones((1, 3)))

    # Pure rigid motion on shifted coordinates is refused.
    far_pos = _UNEVEN + 1e7
    far_mol = _molecule(far_pos)
    far_hess, _ = _spring_hessian(far_pos, [0.4] * 21)
    far_modes = compute_harmonic_modes(
        far_mol, masses_u=[1.0, 14.0, 12.0, 2.0, 1.0, 35.0, 1.0], hessian=far_hess
    )
    with pytest.raises(ValueError, match="as a whole"):
        far_modes.tangent_weights(far_mol, np.cross([1.0, -2.0, 3.0], _UNEVEN) + 5.0)


@pytest.mark.parametrize(
    ("use_system", "tangent", "error", "message"),
    [
        (False, np.eye(3), TypeError, "MolecularSystem"),
        (True, np.eye(3).tolist(), TypeError, "NumPy array"),
        (True, np.eye(3) * 1j, TypeError, "real numbers"),
        (True, np.ones((3, 3), dtype=bool), TypeError, "real numbers"),
        (True, np.eye(3).ravel(), ValueError, r"shape \(3, 3\)"),
        (True, np.ones((4, 3)), ValueError, r"shape \(3, 3\)"),
        (True, np.diag([1.0, np.nan, 1.0]), ValueError, "finite"),
        (True, np.diag([1.0, np.inf, 1.0]), ValueError, "finite"),
        (True, np.zeros((3, 3)), ValueError, "as a whole"),
        (True, np.eye(3) * 1e308, ValueError, "range of float64"),
    ],
)
def test_unsuitable_tangent_weight_inputs_are_refused(use_system, tangent, error, message):
    molecule = _molecule(_BENT)
    modes = compute_harmonic_modes(molecule, masses_u=[16.0, 1.0, 1.0], hessian=np.eye(9))
    target = molecule if use_system else _BENT
    with pytest.raises(error, match=message):
        modes.tangent_weights(target, tangent)


def test_one_small_memory_request_covers_tangent_weights(monkeypatch):
    requests = []
    monkeypatch.setattr(
        _admission, "admit", lambda *, additional_bytes: requests.append(additional_bytes)
    )
    positions, tangent = 20.0 * np.random.default_rng(8).normal(size=(2, 200, 3))
    molecule = _molecule(positions)
    modes = compute_harmonic_modes(molecule, masses_u=np.ones(200), hessian=np.eye(600))
    tangent = tangent.astype(np.float32)
    modes.tangent_weights(molecule, tangent)
    requests.clear()
    tracemalloc.start()
    weights = modes.tangent_weights(molecule, tangent)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(requests) == 1
    assert peak < requests[0] < 4 * peak
    # Extra space stays O(N + modes), well below copying the stored mode matrix.
    assert requests[0] < modes.modes.nbytes // 10
    assert np.sum(weights) == pytest.approx(1.0, abs=1e-10)
