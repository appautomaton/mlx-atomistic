"""Refusals of supplied RHF and CIS states that do not belong to the current inputs.

Every refusal is paired with a valid input of the same kind.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mlx_atomistic.qc import (
    MolecularSystem,
    PointChargeField,
    RHFConfig,
    RICCSDConfig,
    build_ri_integrals,
    ccsd,
    compute_riccsd_triples,
    load_basis,
    run_rhf,
    run_riccsd,
)
from mlx_atomistic.qc.excited import run_ri_cis, run_ri_cis_d
from mlx_atomistic.qc.nonadiabatic import compute_cis_wavefunction_overlaps
from mlx_atomistic.qc.polarizable_embedding import PolarizableSiteField, run_polarizable_ri_rhf
from mlx_atomistic.qc.soc import compute_excited_soc

_TIGHT = RHFConfig(backend="cpu", energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)
_WATER = (["O", "H", "H"], [[0.0, 0.0, 0.0], [0.0, 1.43, 1.108], [0.0, -1.43, 1.108]])
_MOVED_WATER = (["O", "H", "H"], [[0.0, 0.0, 0.0], [0.0, 1.45, 1.12], [0.0, -1.43, 1.108]])
_HYDROGEN_FLUORIDE = (["F", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.733]])
# Both have 18 electrons, with 5 core orbitals in H2S and 2 in F2.
_H2S = (["S", "H", "H"], [[0.0, 0.0, 0.0], [0.0, 1.81, 1.75], [0.0, -1.81, 1.75]])
_F2 = (["F", "F"], [[0.0, 0.0, 0.0], [0.0, 0.0, 2.67]])
_CHARGES = ([[0.4, 5.2, 0.4], [-4.8, -1.5, 2.0]], [-0.7, 0.35])


def _solve(molecule: tuple, basis_name: str = "sto-3g", *, field: PointChargeField | None = None):
    """Return the system, basis, integrals and tight RHF state of a molecule."""

    system = MolecularSystem.from_positions(*molecule, unit="bohr")
    basis = load_basis(system, basis_name)
    integrals = build_ri_integrals(system, basis, point_charges=field)
    return system, basis, integrals, run_rhf(integrals, config=_TIGHT)


def _cis(case: tuple, spin_state: str = "singlet", n_roots: int = 3):
    return run_ri_cis(
        case[3], case[2], n_roots=n_roots, spin_state=spin_state, tol=1e-10, backend="cpu"
    )


@pytest.fixture(scope="module")
def water():
    return _solve(_WATER)


@pytest.fixture(scope="module")
def moved_water():
    return _solve(_MOVED_WATER)


@pytest.fixture(scope="module")
def embedded_water():
    # Without the energy between nuclei and charges, both RHF states have one nuclear energy.
    field = PointChargeField(*_CHARGES, include_nuc_mm=False)
    return _solve(_WATER, field=field)


@pytest.mark.parametrize("spin_state", ("singlet", "triplet"))
def test_cis_d_refuses_amplitudes_of_other_orbital_signs(water, spin_state):
    """Verify a sign change that keeps the energy is refused, and a consistent one is not."""

    _, _, integrals, rhf = water
    cis = _cis(water, spin_state)
    options = {"n_roots": 3, "spin_state": spin_state, "backend": "cpu"}
    fresh = run_ri_cis_d(rhf, integrals, tol=1e-10, **options)
    supplied = run_ri_cis_d(rhf, integrals, cis_result=cis, **options)
    np.testing.assert_allclose(
        supplied.excitation_energies, fresh.excitation_energies, rtol=0.0, atol=1e-9
    )

    # The first two roots of water excite into different empty orbitals.
    orbitals = np.array(rhf.mo_coefficients)
    orbitals[:, rhf.n_occ] *= -1.0
    orbitals[:, 0] *= -1.0
    other_signs = replace(rhf, mo_coefficients=orbitals)
    with pytest.raises(ValueError, match="not an eigenpair for the supplied RHF orbitals"):
        run_ri_cis_d(other_signs, integrals, cis_result=cis, **options)

    amplitudes = np.array(cis.amplitudes)
    amplitudes[:, :, 0] *= -1.0
    amplitudes[:, 0, :] *= -1.0
    flipped = run_ri_cis_d(
        other_signs, integrals, cis_result=replace(cis, amplitudes=amplitudes), **options
    )
    np.testing.assert_allclose(
        flipped.excitation_energies, fresh.excitation_energies, rtol=0.0, atol=1e-9
    )


def test_cis_d_residual_limit_follows_the_solver_precision(water):
    """Verify a residual of FP32 size passes with a Metal label and is refused for the CPU."""

    _, _, integrals, rhf = water
    cis = _cis(water)
    options = {"n_roots": 1, "backend": "cpu"}
    exact = run_ri_cis_d(rhf, integrals, cis_result=cis, **options)

    def mixed(residual: float, label: str):
        gap = cis.excitation_energies[1] - cis.excitation_energies[0]
        angle = residual / gap
        amplitudes = np.array(cis.amplitudes)
        first, second = amplitudes[0].copy(), amplitudes[1].copy()
        amplitudes[0] = np.cos(angle) * first + np.sin(angle) * second
        amplitudes[1] = np.cos(angle) * second - np.sin(angle) * first
        return replace(cis, amplitudes=amplitudes, backend_used=label)

    accepted = run_ri_cis_d(rhf, integrals, cis_result=mixed(1e-5, "metal"), **options)
    np.testing.assert_allclose(
        accepted.excitation_energies, exact.excitation_energies, rtol=0.0, atol=1e-5
    )
    with pytest.raises(ValueError, match="not an eigenpair"):
        run_ri_cis_d(rhf, integrals, cis_result=mixed(1e-5, "cpu"), **options)
    with pytest.raises(ValueError, match="not an eigenpair"):
        run_ri_cis_d(rhf, integrals, cis_result=mixed(1e-3, "metal"), **options)


def test_cis_d_accepts_degenerate_roots_and_checks_the_requested_ones():
    """Verify a rotation of two degenerate roots is valid, and a wrong energy is not."""

    case = _solve(_HYDROGEN_FLUORIDE)
    _, _, integrals, rhf = case
    cis = _cis(case, n_roots=4)
    energies = np.array(cis.excitation_energies)
    pair = int(np.argmin(np.diff(energies)))
    assert energies[pair + 1] - energies[pair] < 1e-9
    amplitudes = np.array(cis.amplitudes)
    first, second = amplitudes[pair].copy(), amplitudes[pair + 1].copy()
    amplitudes[pair] = 0.6 * first + 0.8 * second
    amplitudes[pair + 1] = 0.6 * second - 0.8 * first
    options = {"n_roots": pair + 2, "backend": "cpu"}
    rotated = run_ri_cis_d(
        rhf, integrals, cis_result=replace(cis, amplitudes=amplitudes), **options
    )
    assert rotated.excitation_energies.shape == (pair + 2,)

    energies[-1] += 1e-3
    wrong_last = replace(cis, excitation_energies=energies)
    with pytest.raises(ValueError, match=r"cis_result root 4 is not an eigenpair"):
        run_ri_cis_d(rhf, integrals, n_roots=4, cis_result=wrong_last, backend="cpu")
    run_ri_cis_d(rhf, integrals, n_roots=3, cis_result=wrong_last, backend="cpu")

    amplitudes = np.array(cis.amplitudes)
    amplitudes[0] *= 1.01
    with pytest.raises(ValueError, match="must be orthonormal"):
        run_ri_cis_d(
            rhf, integrals, n_roots=1, cis_result=replace(cis, amplitudes=amplitudes),
            backend="cpu",
        )


def test_excited_soc_refuses_the_rhf_state_of_another_geometry_or_basis(
    water, moved_water, embedded_water
):
    """Verify stale orbitals of the same shape are refused and embedded ones are accepted."""

    system, basis, _, rhf = water
    singlet, triplet = (_cis(water, spin).amplitudes[0] for spin in ("singlet", "triplet"))
    assert compute_excited_soc(system, basis, rhf, singlet, triplet).rms_cm_inv > 0.0
    with pytest.raises(ValueError, match="fingerprint does not match"):
        compute_excited_soc(system, basis, moved_water[3], singlet, triplet)

    # The same shells with one other exponent, so every array keeps its shape.
    shells = list(basis.shells)
    shells[0] = replace(shells[0], exponents=np.array(shells[0].exponents) * 1.01)
    other_basis = replace(basis, shells=tuple(shells))
    assert other_basis.n_ao == basis.n_ao
    with pytest.raises(ValueError, match="basis fingerprint does not match"):
        compute_excited_soc(system, other_basis, rhf, singlet, triplet)

    system, basis, _, rhf = embedded_water
    singlet, triplet = (
        _cis(embedded_water, spin).amplitudes[0] for spin in ("singlet", "triplet")
    )
    for lower in (singlet, None):
        res = compute_excited_soc(system, basis, rhf, lower, triplet)
        assert res.rms_cm_inv > 0.0


def test_wavefunction_overlaps_refuse_states_of_another_step(water, moved_water):
    """Verify each step needs its own converged RHF and CIS states."""

    _, basis_prev, _, rhf_prev = water
    _, basis_curr, _, rhf_curr = moved_water
    cis_prev, cis_curr = _cis(water), _cis(moved_water)
    prev, curr = (basis_prev, rhf_prev, cis_prev), (basis_curr, rhf_curr, cis_curr)
    overlaps = compute_cis_wavefunction_overlaps(*prev, *curr)
    assert np.all(np.diag(overlaps) > 0.9)

    refused = (
        ((basis_curr, replace(rhf_curr, converged=False), cis_curr), "rhf_curr must be a conv"),
        ((basis_curr, rhf_curr, replace(cis_curr, converged=False)), "cis_curr must be a conv"),
        (
            (
                basis_curr,
                rhf_curr,
                replace(cis_curr, excitation_energies=-cis_curr.excitation_energies),
            ),
            "cis_curr found a state at or below the RHF reference",
        ),
        ((basis_curr, rhf_prev, cis_prev), "rhf_curr .*basis fingerprint does not match"),
        ((basis_curr, rhf_curr, cis_prev), "ground_energy does not match"),
        (
            (basis_curr, rhf_curr, replace(cis_curr, amplitudes=1.01 * cis_curr.amplitudes)),
            "cis_curr.amplitudes must be orthonormal",
        ),
    )
    for step, message in refused:
        with pytest.raises(ValueError, match=message):
            compute_cis_wavefunction_overlaps(*prev, *step)
    with pytest.raises(ValueError, match="rhf_prev .*basis fingerprint does not match"):
        compute_cis_wavefunction_overlaps(basis_prev, rhf_curr, cis_curr, *curr)

    # States without a fingerprint keep working, as for the other checks of supplied results.
    unlabeled = replace(rhf_curr, basis_fingerprint=None, geometry_basis_fingerprint=None)
    np.testing.assert_array_equal(
        compute_cis_wavefunction_overlaps(*prev, basis_curr, unlabeled, cis_curr), overlaps
    )


def test_ccsd_refuses_another_molecule_with_the_same_electron_count():
    """Verify F2 cannot set the frozen core of an H2S calculation, which would freeze 2 of 5."""

    system, _, integrals, rhf = _solve(_H2S)
    other = MolecularSystem.from_positions(*_F2, unit="bohr")
    assert other.n_electrons == system.n_electrons
    config = RICCSDConfig(frozen_core=True)
    result = run_riccsd(rhf, integrals, system=system, config=config)
    assert result.converged
    assert result.n_frozen == 5
    assert compute_riccsd_triples(result, rhf, integrals, system=system) < 0.0

    for source in ({"integrals": integrals}, {"b_tensor": integrals.b_tensor}):
        with pytest.raises(ValueError, match="geometry fingerprint does not match system"):
            run_riccsd(rhf, system=other, config=config, **source)
        with pytest.raises(ValueError, match="geometry fingerprint does not match system"):
            compute_riccsd_triples(result, rhf, system=other, **source)
        assert run_riccsd(rhf, system=system, config=config, **source).n_frozen == 5


def test_ccsd_refuses_integrals_of_other_point_charges(water, embedded_water):
    """Verify an RHF state only runs with its own integrals, as in RI-MP2."""

    for system, _, integrals, rhf in (embedded_water, water):
        result = run_riccsd(rhf, integrals, system=system)
        assert result.converged
        assert compute_riccsd_triples(result, rhf, integrals, system=system) < 0.0

    # ``rhf`` and ``result`` now describe the molecule without charges.
    with pytest.raises(ValueError, match="point-charge embedding"):
        run_riccsd(rhf, embedded_water[2])
    with pytest.raises(ValueError, match="point-charge embedding"):
        compute_riccsd_triples(result, rhf, embedded_water[2])


def _with_orbitals(rhf, change):
    """Return the RHF result with changed orbitals. Its energies and Fock matrix stay valid."""

    orbitals = np.array(rhf.mo_coefficients)
    change(orbitals)
    return replace(rhf, mo_coefficients=orbitals)


def _flip(*columns: int):
    def change(orbitals):
        orbitals[:, list(columns)] *= -1.0

    return change


@pytest.mark.parametrize("frozen_core", (False, True))
@pytest.mark.parametrize(
    "columns",
    # Orbitals of water in STO-3G: 0 is the core, 1 to 4 are occupied, 5 and 6 are empty.
    ((3,), (5,), (0, 1, 2, 3, 4), (5, 6)),
    ids=("one occupied", "one empty", "all occupied", "all empty"),
)
def test_triples_refuse_amplitudes_of_other_orbital_signs(
    water, monkeypatch, columns, frozen_core
):
    """Verify a sign change is refused, and accepted once the amplitudes follow it.

    With all occupied orbitals changed, the correlation energy of the amplitudes stays the
    same, so it cannot serve as the check.
    """

    system, _, integrals, rhf = water
    config = RICCSDConfig(frozen_core=frozen_core, include_triples=True)
    result = run_riccsd(rhf, integrals, system=system, config=config)
    expected = compute_riccsd_triples(result, rhf, integrals)
    assert expected == pytest.approx(result.triples_energy, abs=1.0e-14)

    changed = _with_orbitals(rhf, _flip(*columns))
    with pytest.raises(ValueError, match="does not solve the CCSD equations"):
        compute_riccsd_triples(result, changed, integrals)

    signs = np.ones(rhf.n_mo)
    signs[list(columns)] = -1.0
    occupied, empty = signs[result.n_frozen : rhf.n_occ], signs[rhf.n_occ :]
    followed = replace(
        result,
        t1=np.einsum("ia,i,a->ia", result.t1, occupied, empty),
        t2=np.einsum("ijab,i,j,a,b->ijab", result.t2, occupied, occupied, empty, empty),
    )
    assert compute_riccsd_triples(followed, changed, integrals) == pytest.approx(
        expected, abs=1.0e-12
    )

    # Orbital 4 is the only one that is odd across the molecular plane. Its sign is a mirror
    # image of the same state, so the amplitudes still fit.
    mirrored = _with_orbitals(rhf, _flip(4))
    assert compute_riccsd_triples(result, mirrored, integrals) == pytest.approx(
        expected, abs=1.0e-12
    )

    # Without the check the energy is wrong, not only different in the last digits.
    monkeypatch.setattr(ccsd, "_SUPPLIED_AMPLITUDE_RESIDUAL_TOL", np.inf)
    assert abs(compute_riccsd_triples(result, changed, integrals) - expected) > 1.0e-6


def test_triples_refuse_rotated_degenerate_orbitals_and_other_integrals():
    """Verify a rotation that keeps the RHF state is refused, and a new solution is accepted."""

    _, _, integrals, rhf = _solve(_HYDROGEN_FLUORIDE, "def2-svp")
    assert rhf.orbital_energies[4] - rhf.orbital_energies[3] < 1.0e-9
    result = run_riccsd(rhf, integrals)

    def rotate(orbitals):
        first, second = orbitals[:, 3].copy(), orbitals[:, 4].copy()
        orbitals[:, 3] = 0.8 * first + 0.6 * second
        orbitals[:, 4] = 0.8 * second - 0.6 * first

    rotated = _with_orbitals(rhf, rotate)
    with pytest.raises(ValueError, match="does not solve the CCSD equations"):
        compute_riccsd_triples(result, rotated, integrals)
    assert compute_riccsd_triples(
        run_riccsd(rotated, integrals), rotated, integrals
    ) == pytest.approx(compute_riccsd_triples(result, rhf, integrals), abs=1.0e-9)

    with pytest.raises(ValueError, match="does not solve the CCSD equations"):
        compute_riccsd_triples(result, rhf, b_tensor=1.01 * integrals.b_tensor)


def test_triples_judge_amplitudes_by_the_residual_they_record(water):
    """Verify loosely converged and unconverged amplitudes pass only for their own orbitals."""

    _, _, integrals, rhf = water
    changed = _with_orbitals(rhf, _flip(3))
    loose = run_riccsd(
        rhf, integrals, config=RICCSDConfig(energy_tol=1.0e-3, amplitude_tol=1.0e-3)
    )
    assert loose.converged
    assert loose.max_residual > 1.0e-5
    stopped = run_riccsd(rhf, integrals, config=RICCSDConfig(max_iterations=2))
    assert not stopped.converged
    for result, options in ((loose, {}), (stopped, {"allow_unconverged": True})):
        assert compute_riccsd_triples(result, rhf, integrals, **options) < 0.0
        with pytest.raises(ValueError, match="does not solve the CCSD equations"):
            compute_riccsd_triples(result, changed, integrals, **options)


def test_ccsd_accepts_the_rhf_state_of_a_polarizable_result():
    """Verify correlation on orbitals that hold the dipoles induced by the RHF density."""

    system = MolecularSystem.from_positions(*_WATER, unit="bohr")
    basis = load_basis(system, "sto-3g")
    field = PolarizableSiteField(*_CHARGES, [8.0, 5.0])
    polarized = run_polarizable_ri_rhf(
        system, basis, polarizable_field=field, rhf_config=_TIGHT, eri_backend="cpu"
    )
    integrals = build_ri_integrals(system, basis, point_charges=field.to_point_charge_field())
    config = RICCSDConfig(include_triples=True)
    result = run_riccsd(polarized.rhf, integrals, system=system, config=config)
    assert result.converged
    assert result.total_energy < polarized.total_energy
