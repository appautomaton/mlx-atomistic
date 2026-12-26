"""Check that a converged RI-UHF result describes one electronic state."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import mlx_atomistic.qc.uhf as uhf_mod
from mlx_atomistic.qc import MolecularSystem, UHFConfig, build_ri_integrals, run_uhf
from mlx_atomistic.qc.integrals import RIIntegrals
from mlx_atomistic.qc.uhf import UHFResult

_AMINO = (["N", "H", "H"], [[0.0, 0.0, 0.0], [0.0, 1.52, 1.2], [0.1, -1.70, 1.05]])
_HYDROXYL_FAR = (["O", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 15.0]])
_HYDROGENS_FAR = (["H", "H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 20.0], [0.0, 0.0, 45.0]])


def _assert_one_state(result: UHFResult, ints: RIIntegrals) -> None:
    """Rebuild densities, Fock matrices, energy and S^2 from the occupied orbitals alone."""

    b = ints.b_tensor
    s = ints.overlap
    h_core = ints.kinetic + ints.nuclear
    counts = (result.n_alpha, result.n_beta)
    coefficients = (result.mo_coefficients_alpha, result.mo_coefficients_beta)
    energies = (result.mo_energies_alpha, result.mo_energies_beta)
    stored_densities = (result.density_matrix_alpha, result.density_matrix_beta)
    stored_focks = (result.fock_matrix_alpha, result.fock_matrix_beta)
    densities = [c[:, :n] @ c[:, :n].T for c, n in zip(coefficients, counts, strict=True)]
    coulomb = np.einsum("P,Pmn->mn", np.einsum("Pmn,mn->P", b, sum(densities)), b)
    energy = ints.nuclear_repulsion_energy
    for c, eps, n, density, stored_density, stored_fock in zip(
        coefficients, energies, counts, densities, stored_densities, stored_focks, strict=True
    ):
        exchange = np.einsum("Pml,ls,Psn->mn", b, density, b, optimize=True)
        fock = h_core + coulomb - exchange
        energy += 0.5 * float(np.sum(density * (h_core + fock)))
        np.testing.assert_allclose(c.T @ s @ c, np.eye(result.n_mo), rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(stored_density, density, rtol=0.0, atol=1e-12)
        assert abs(float(np.sum(density * s)) - n) < 1e-12
        # These differ by the last density change, which is first order in the residual.
        np.testing.assert_allclose(stored_fock, fock, rtol=0.0, atol=1e-7)
        np.testing.assert_allclose(c.T @ fock @ c, np.diag(eps), rtol=0.0, atol=1e-7)
    # The energy error is second order in the residual.
    assert abs(result.total_energy - energy) < 1e-10
    sz = 0.5 * result.spin
    overlap = float(np.sum((densities[0] @ s) * (densities[1] @ s).T))
    assert abs(result.s_squared - (sz * (sz + 1.0) + result.n_beta - overlap)) < 1e-10


@pytest.mark.parametrize(
    ("molecule", "options"),
    [
        (_AMINO, {}),
        (_HYDROXYL_FAR, {}),
        (_HYDROGENS_FAR, {"damping": 0.5, "diis_space": 0}),
        (_HYDROGENS_FAR, {"level_shift": 0.3}),
    ],
    ids=[
        "amino",
        "separated-hydroxyl",
        "damped-separated-hydrogens",
        "level-shifted-separated-hydrogens",
    ],
)
def test_converged_result_is_the_state_of_its_orbitals(molecule: tuple, options: dict) -> None:
    """Verify a bound radical and separated fragments at the default thresholds.

    Without overlap the orbital gradient vanishes for every assignment of electrons to the
    fragments. The run used to report success with the energy and the Fock matrices of one
    assignment and the orbitals of another, one electron per spin apart.
    """

    system = MolecularSystem.from_positions(*molecule, unit="bohr", spin=1)
    ints = build_ri_integrals(system, "sto-3g", eri_backend="cpu")
    result = run_uhf(ints, spin=1, config=UHFConfig(backend="cpu", **options))
    assert result.converged
    _assert_one_state(result, ints)


def test_leaving_a_given_stationary_state_is_reported() -> None:
    """Verify three distant hydrogen atoms that start as an anion, an atom and a proton."""

    system = MolecularSystem.from_positions(*_HYDROGENS_FAR, unit="bohr", spin=1)
    ints = build_ri_integrals(system, "sto-3g", eri_backend="cpu")
    start = (np.diag([1.0, 1.0, 0.0]), np.diag([1.0, 0.0, 0.0]))
    config = UHFConfig(backend="cpu")
    with pytest.warns(RuntimeWarning, match="did not keep the stationary state"):
        result = run_uhf(ints, spin=1, config=config, initial_density=start)
    assert result.converged
    _assert_one_state(result, ints)
    # Three neutral atoms have one electron each.
    electrons = np.diag((result.density_matrix_alpha + result.density_matrix_beta) @ ints.overlap)
    np.testing.assert_allclose(electrons, np.ones(3), rtol=0.0, atol=1e-6)


def test_jump_after_stationarity_level_shift_and_no_duplicate_final_eigh(monkeypatch) -> None:
    """Distinguish jumping off a stationary state from normal guess relaxation."""

    system = MolecularSystem.from_positions(*_HYDROGENS_FAR, unit="bohr", spin=1)
    ints = build_ri_integrals(system, "sto-3g", eri_backend="cpu")
    start = (np.diag([1.0, 1.0, 0.0]), np.diag([1.0, 0.0, 0.0]))
    with pytest.warns(RuntimeWarning, match="did not keep the stationary state"):
        shifted = run_uhf(
            ints,
            spin=1,
            config=UHFConfig(backend="cpu", level_shift=0.3),
            initial_density=start,
        )
    assert shifted.converged
    _assert_one_state(shifted, ints)

    # A slightly perturbed ionic start that first settles on that stationary point still warns.
    theta = 1e-4
    rot = np.eye(3)
    rot[0, 0] = rot[2, 2] = np.cos(theta)
    rot[0, 2] = -np.sin(theta)
    rot[2, 0] = np.sin(theta)
    near_stationary = (rot[:, :2] @ rot[:, :2].T, rot[:, :1] @ rot[:, :1].T)
    with pytest.warns(RuntimeWarning, match="did not keep the stationary state"):
        escaped = run_uhf(
            ints,
            spin=1,
            config=UHFConfig(backend="cpu"),
            initial_density=near_stationary,
        )
    assert escaped.converged
    _assert_one_state(escaped, ints)

    # Normal relaxation from a perturbed radical guess emits no warning and reuses final eigh.
    amino_sys = MolecularSystem.from_positions(*_AMINO, unit="bohr", spin=1)
    amino_ints = build_ri_integrals(amino_sys, "sto-3g", eri_backend="cpu")
    base = run_uhf(amino_ints, spin=1, config=UHFConfig(backend="cpu"))
    ca = base.mo_coefficients_alpha.copy()
    cb = base.mo_coefficients_beta.copy()
    ca_guess = ca.copy()
    ca_guess[:, 4] = np.cos(0.3) * ca[:, 4] + np.sin(0.3) * ca[:, 5]
    ca_guess[:, 5] = -np.sin(0.3) * ca[:, 4] + np.cos(0.3) * ca[:, 5]
    guess = (ca_guess[:, :5] @ ca_guess[:, :5].T, cb[:, :4] @ cb[:, :4].T)

    unshifted_calls = [0]
    orig_diag = uhf_mod._diagonalize_spin_fock

    def counted_diag(fock, ortho, n_occ, *, level_shift=0.0, prev_p_orth=None):
        if level_shift == 0.0 and prev_p_orth is None:
            unshifted_calls[0] += 1
        return orig_diag(fock, ortho, n_occ, level_shift=level_shift, prev_p_orth=prev_p_orth)

    monkeypatch.setattr(uhf_mod, "_diagonalize_spin_fock", counted_diag)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        relaxed = run_uhf(
            amino_ints,
            spin=1,
            config=UHFConfig(backend="cpu", level_shift=0.2),
            initial_density=guess,
        )
    assert relaxed.converged
    assert not caught
    assert unshifted_calls[0] == 2
    _assert_one_state(relaxed, amino_ints)
