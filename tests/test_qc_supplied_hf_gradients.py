"""A supplied HF state must solve the Hamiltonian differentiated by the gradient."""

from dataclasses import replace

import numpy as np
import pytest

import mlx_atomistic.qc.grad as grad
from mlx_atomistic.qc import (
    MolecularSystem,
    RHFConfig,
    UHFConfig,
    build_ri_integrals,
    run_rhf,
    run_rhf_gradient,
    run_rimp2_gradient,
    run_riump2_gradient,
    run_uhf,
    run_uhf_gradient,
)
from mlx_atomistic.qc.polarizable_embedding import PolarizableSiteField, run_polarizable_ri_rhf


@pytest.fixture(scope="module")
def hydrogen():
    system = MolecularSystem.from_positions(
        ["H", "H"], [[0, 0, 0], [0, 0, 1.4]], unit="bohr"
    )
    sites = PolarizableSiteField(
        positions_bohr=np.array([[1.3, 0.0, 2.7], [1.3, 0.0, -1.3]]),
        charges=np.array([0.25, -0.25]),
        polarizabilities_bohr3=np.array([1.0, 1.0]),
    )
    charges = sites.to_point_charge_field()
    integrals = build_ri_integrals(system, "sto-3g", point_charges=charges, eri_backend="cpu")
    config = RHFConfig(backend="cpu")
    rhf = run_rhf(integrals, config=config)
    polarized = run_polarizable_ri_rhf(
        system, "sto-3g", polarizable_field=sites, rhf_config=config, eri_backend="cpu"
    )
    assert rhf.converged and polarized.rhf.converged
    assert rhf.core_hamiltonian_fingerprint == polarized.rhf.core_hamiltonian_fingerprint
    assert np.max(np.abs(polarized.reaction_field_matrix)) > 1e-3
    return system, charges, integrals, rhf, polarized.rhf


@pytest.mark.parametrize("gradient", [run_rhf_gradient, run_rimp2_gradient])
@pytest.mark.parametrize("supply_integrals", [True, False])
def test_permanent_field_rejects_reaction_field_orbitals(hydrogen, gradient, supply_integrals):
    system, charges, integrals, rhf, polarized = hydrogen
    kwargs = dict(
        point_charges=charges, integrals=integrals if supply_integrals else None, backend="cpu"
    )
    result = gradient(system, "sto-3g", rhf_result=rhf, **kwargs)
    assert np.all(np.isfinite(result.gradient))
    with pytest.raises(ValueError, match="Fock residual"):
        gradient(system, "sto-3g", rhf_result=polarized, **kwargs)


def test_rhf_gradient_only_needs_occupied_spectrum(hydrogen):
    system, charges, integrals, rhf, _ = hydrogen
    kwargs = dict(point_charges=charges, integrals=integrals, backend="cpu")
    edited = replace(rhf, orbital_energies=rhf.orbital_energies + [0.0, 0.05])
    expected = run_rhf_gradient(system, "sto-3g", rhf_result=rhf, **kwargs)
    actual = run_rhf_gradient(system, "sto-3g", rhf_result=edited, **kwargs)
    np.testing.assert_array_equal(actual.gradient, expected.gradient)
    with pytest.raises(ValueError, match="Fock residual"):
        run_rimp2_gradient(system, "sto-3g", rhf_result=edited, **kwargs)


def test_only_supplied_states_require_an_independent_fock_build(hydrogen, monkeypatch):
    system, charges, integrals, rhf, _ = hydrogen
    kwargs = dict(point_charges=charges, integrals=integrals, backend="cpu")
    rebuild = grad._rebuild_hf_focks
    calls = 0

    def count_rebuilds(h_core, b_scf, *args):
        nonlocal calls
        calls += 1
        assert b_scf is integrals.b_tensor
        assert h_core.dtype == np.float64
        return rebuild(h_core, b_scf, *args)

    monkeypatch.setattr(grad, "_rebuild_hf_focks", count_rebuilds)
    fresh = run_rhf_gradient(system, "sto-3g", **kwargs)
    assert calls == 0
    supplied = run_rhf_gradient(system, "sto-3g", rhf_result=rhf, **kwargs)
    assert calls == 1
    np.testing.assert_allclose(supplied.gradient, fresh.gradient, atol=1e-7, rtol=0)


@pytest.fixture(scope="module")
def hydroxyl():
    system = MolecularSystem.from_positions(
        ["O", "H"], [[0, 0, 0], [0, 0, 1.8]], spin=1, unit="bohr"
    )
    integrals = build_ri_integrals(system, "sto-3g", eri_backend="cpu")
    uhf = run_uhf(integrals, spin=1, config=UHFConfig(backend="cpu"))
    assert uhf.converged
    return system, integrals, uhf


@pytest.mark.parametrize("gradient", [run_uhf_gradient, run_riump2_gradient])
@pytest.mark.parametrize("spin", ["alpha", "beta"])
def test_supplied_spin_energies_must_match_target(hydroxyl, gradient, spin):
    system, integrals, uhf = hydroxyl
    name = f"mo_energies_{spin}"
    energies = getattr(uhf, name).copy()
    energies[0] += 0.05
    edited = replace(uhf, **{name: energies})
    with pytest.raises(ValueError, match="Fock residual"):
        gradient(system, "sto-3g", uhf_result=edited, backend="cpu", integrals=integrals)


@pytest.mark.parametrize("gradient", [run_uhf_gradient, run_riump2_gradient])
def test_occupied_virtual_mixing_is_not_a_stationary_spin_state(hydroxyl, gradient):
    system, _, uhf = hydroxyl
    coeff = uhf.mo_coefficients_beta.copy()
    coeff[:, [0, -1]] = coeff[:, [0, -1]] @ np.array([[0.8, 0.6], [-0.6, 0.8]])
    occupied = coeff[:, : uhf.n_beta]
    edited = replace(
        uhf, mo_coefficients_beta=coeff, density_matrix_beta=occupied @ occupied.T
    )
    with pytest.raises(ValueError, match="Fock residual"):
        gradient(system, "sto-3g", uhf_result=edited, backend="cpu")


def test_ump2_checks_virtual_spectrum_but_allows_intrablock_rotations(hydroxyl):
    system, _, uhf = hydroxyl
    coeff = uhf.mo_coefficients_beta.copy()
    rotation = np.array([[0.8, 0.6], [-0.6, 0.8]])
    coeff[:, :2] = coeff[:, :2] @ rotation
    coeff[:, -2:] = coeff[:, -2:] @ rotation
    rotated = replace(uhf, mo_coefficients_beta=coeff)
    expected = run_riump2_gradient(system, "sto-3g", uhf_result=uhf, backend="cpu")
    actual = run_riump2_gradient(system, "sto-3g", uhf_result=rotated, backend="cpu")
    np.testing.assert_allclose(actual.gradient, expected.gradient, rtol=0, atol=1e-12)

    energies = uhf.mo_energies_beta.copy()
    energies[-1] += 0.05
    edited = replace(uhf, mo_energies_beta=energies)
    with pytest.raises(ValueError, match="Fock residual"):
        run_riump2_gradient(system, "sto-3g", uhf_result=edited, backend="cpu")


def test_empty_beta_channel_has_no_occupied_residual_but_still_has_virtuals():
    system = MolecularSystem.from_positions(
        ["H", "H"], [[0, 0, 0], [0, 0, 1.8]], charge=1, spin=1, unit="bohr"
    )
    uhf = run_uhf(system, "sto-3g", config=UHFConfig(backend="cpu"), eri_backend="cpu")
    assert uhf.converged and uhf.n_beta == 0
    edited = replace(uhf, mo_energies_beta=uhf.mo_energies_beta + 0.05)
    plain = run_uhf_gradient(system, "sto-3g", uhf_result=edited, backend="cpu")
    correlated = run_riump2_gradient(system, "sto-3g", uhf_result=uhf, backend="cpu")
    np.testing.assert_allclose(plain.gradient, correlated.gradient, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="Fock residual"):
        run_riump2_gradient(system, "sto-3g", uhf_result=edited, backend="cpu")
