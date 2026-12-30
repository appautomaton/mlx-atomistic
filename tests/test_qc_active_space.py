"""Independent occupation-space and molecular checks of fixed-orbital CI."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.qc import (
    MolecularSystem,
    RHFConfig,
    RIIntegrals,
    build_ri_integrals,
    run_rhf,
)
from mlx_atomistic.qc import active_space as ci


def test_active_space_exports():
    from mlx_atomistic import qc

    for name in ci.__all__:
        assert name in qc.__all__ and getattr(qc, name) is getattr(ci, name)


def _model(n=3, na=2, nb=1):
    rng = np.random.default_rng(113)
    h = rng.normal(size=(n, n))
    b = rng.normal(size=(4, n, n)) / 3
    b += b.transpose(0, 2, 1)
    eri = np.einsum("Ppq,Prs->pqrs", b, b)
    return ci.ActiveSpaceHamiltonian(h + h.T, eri, na, nb, constant_energy=1.25)


def _oracle(model):
    """Jordan-Wigner matrices on the entire Fock space, restricted only at the end."""
    n = len(model.one_body)
    assert n <= 3
    dim = 1 << (2 * n)
    z = np.diag([1.0, -1.0])
    a = np.array([[0.0, 1.0], [0.0, 0.0]])
    destroy = []
    for p in range(2 * n):
        op = np.ones((1, 1))
        for j in range(2 * n):
            op = np.kron(z if j < p else a if j == p else np.eye(2), op)
        destroy.append(op)
    masks = [
        (i, j)
        for i, j in product(range(1 << n), repeat=2)
        if i.bit_count() == model.n_alpha and j.bit_count() == model.n_beta
    ]
    basis = np.eye(dim)[:, [i + (j << n) for i, j in masks]]
    single = np.array([op @ basis for op in destroy]).reshape(2, n, dim, -1)
    double = np.array([b @ (a @ basis) for a in destroy for b in destroy])
    double = double.reshape(2, n, 2, n, dim, -1)
    matrix = model.constant_energy * np.eye(len(masks))
    matrix += np.einsum("spki,pq,sqkj->ij", single, model.one_body, single, optimize=True)
    matrix += 0.5 * np.einsum(
        "sptrki,pqru,sqtukj->ij", double, model.two_body, double, optimize=True
    )

    def observables(c):
        s = single @ c
        d = double @ c
        one = np.einsum("spk,sqk->pq", s, s)
        two = np.einsum("sptrk,sqtuk->pqru", d, d)
        plus = sum(destroy[p].T @ s[1, p] for p in range(n))
        ms = (model.n_alpha - model.n_beta) / 2
        return one, two, ms * (ms + 1) + plus @ plus

    return matrix, np.array(masks), observables


def _check_observables(model, result):
    n = model.n_alpha + model.n_beta
    assert np.trace(result.rdm1) == pytest.approx(n, abs=2e-10)
    np.testing.assert_allclose(
        np.einsum("pqrr->pq", result.rdm2), (n - 1) * result.rdm1, atol=2e-10
    )
    assert np.linalg.norm(result.coefficients) == pytest.approx(1.0, abs=1e-12)
    energy = (
        model.constant_energy
        + np.sum(result.rdm1 * model.one_body)
        + 0.5 * np.sum(result.rdm2 * model.two_body)
    )
    assert result.total_energy == pytest.approx(energy, abs=2e-10)


@pytest.mark.parametrize("na,nb", [(2, 1), (1, 2), (0, 2), (3, 3), (2, 0), (0, 0), (1, 1)])
def test_matrix_actions_signs_density_and_spin(na, nb):
    model = _model(3, na, nb)
    h, masks, observe = _oracle(model)
    assert model.dimension == len(masks)
    for i, unit in enumerate(np.eye(len(masks))):
        np.testing.assert_allclose(model.apply(unit), h[:, i], atol=2e-13, rtol=2e-13)
    result = ci.run_active_space_ci(model)
    values, states = np.linalg.eigh(h)
    assert result.total_energy == pytest.approx(values[0], abs=1e-11)
    np.testing.assert_array_equal(result.determinants, masks)
    assert abs(result.coefficients @ states[:, 0]) == pytest.approx(1, abs=1e-11)
    one, two, s2 = observe(states[:, 0])
    np.testing.assert_allclose(result.rdm1, one, atol=1e-11)
    np.testing.assert_allclose(result.rdm2, two, atol=1e-11)
    assert result.spin_squared == pytest.approx(s2, abs=1e-11)
    assert result.residual_norm == result.full_residual_norm
    assert result.full_residual_norm < 1e-10
    assert result.pt2_correction == 0.0
    _check_observables(model, result)


@pytest.mark.reference
@pytest.mark.parametrize("element,bond", [("H", 1.4), ("H", 6.0), ("N", 2.1), ("N", 3.7)])
def test_same_integral_pyscf_full_ci(element, bond):
    """Independent spin-string FCI at fixed geometry and identical fitted integrals."""
    pyscf = pytest.importorskip("pyscf")
    direct_spin1 = pytest.importorskip("pyscf.fci.direct_spin1")

    rhf, ri = _molecule(element, bond)
    model = ci.build_ri_active_space(rhf, ri)
    assert model.dimension == (14400 if element == "N" else 4)
    result = ci.run_active_space_ci(model)
    _check_observables(model, result)

    # Independent AO-to-MO route, with none of the CI builder's intermediates.
    c = rhf.mo_coefficients
    h = c.T @ (ri.kinetic + ri.nuclear) @ c
    factors = np.einsum("Pij,ip,jq->Ppq", ri.b_tensor, c, c, optimize=True)
    eri = np.einsum("Ppq,Prs->pqrs", factors, factors, optimize=True)
    nelec = (rhf.n_occ, rhf.n_occ)
    n = rhf.n_mo
    solver = direct_spin1.FCISolver()
    solver.conv_tol = 1e-13
    solver.conv_tol_residual = 1e-8
    solver.lindep = 1e-18
    solver.max_cycle = 250
    solver.max_space = 48
    solver.max_memory = 256
    energy, vector = solver.kernel(h, eri, n, nelec, ecore=ri.nuclear_repulsion_energy)
    assert solver.converged
    one, two = solver.make_rdm12(vector, n, nelec)
    error = abs(result.total_energy - energy)
    overlap = abs(result.coefficients @ vector.ravel())
    print(
        f"PySCF {pyscf.__version__}, {element}2 at {bond} bohr, E={result.total_energy:.12f}, "
        f"|dE|={error:.3g}, residual={result.full_residual_norm:.3g}, "
        f"overlap={overlap:.12f}, S²={result.spin_squared:.3g}, "
        f"max |dD|={np.max(np.abs(result.rdm1 - one.T)):.3g}, "
        f"max |dG|={np.max(np.abs(result.rdm2 - two)):.3g}"
    )
    assert error < 1e-9
    assert result.full_residual_norm <= 1e-9
    assert overlap > 1 - 1e-8
    assert abs(result.spin_squared) < 1e-8
    np.testing.assert_allclose(result.rdm1, one.T, atol=2e-7, rtol=0)
    np.testing.assert_allclose(result.rdm2, two, atol=2e-7, rtol=0)


def _molecule(element, bond_bohr):
    system = MolecularSystem.from_positions(
        [element, element], [[0.0, 0.0, 0.0], [0.0, 0.0, bond_bohr]], unit="bohr"
    )
    ri = build_ri_integrals(
        system, "sto-3g", aux_basis="def2-svp-jkfit", eri_backend="cpu", eri_precision="fp64"
    )
    rhf = run_rhf(
        ri,
        config=RHFConfig(
            backend="cpu", max_iterations=150, energy_tol=1e-13, density_tol=1e-11, grad_tol=1e-11
        ),
    )
    assert rhf.converged and rhf.backend_used == "cpu" and ri.eri_precision == "fp64"
    return rhf, ri


def test_h2_breaking_bond_tracks_singlet_and_natural_occupations():
    occupations = []
    for bond in (1.4, 3.7, 6.0):
        rhf, ri = _molecule("H", bond)
        model = ci.build_ri_active_space(rhf, ri)
        assert model.constant_energy == pytest.approx(1 / bond)
        matrix, _, obs = _oracle(model)
        assert matrix[0, 0] == pytest.approx(rhf.total_energy, abs=1e-10)
        exact, vectors = np.linalg.eigh(matrix)
        result = ci.run_active_space_ci(model)
        assert result.total_energy == pytest.approx(exact[0], abs=1e-11)
        assert result.total_energy < rhf.total_energy
        assert result.spin_squared == pytest.approx(0.0, abs=1e-10)
        np.testing.assert_allclose(result.rdm1, obs(vectors[:, 0])[0], atol=1e-11)
        occupations.append(np.linalg.eigvalsh(result.rdm1)[0])
        _check_observables(model, result)
    assert occupations[0] < 0.1 < occupations[1] < 0.9 < occupations[2]


def test_orbital_order_frozen_constant_and_excluded_virtual():
    rng = np.random.default_rng(123)
    b = rng.normal(scale=0.08, size=(5, 4, 4))
    b += b.transpose(0, 2, 1)
    ri = RIIntegrals(
        np.eye(4), np.diag([-4.0, -1.0, 1.0, 2.0]), np.zeros((4, 4)), b, 2.0, 4, b_tensor_mp2=b * 3
    )
    rhf = run_rhf(ri, config=RHFConfig(backend="cpu"))
    model = ci.build_ri_active_space(rhf, ri, active_orbitals=(2, 0), frozen_orbitals=(1,))
    assert model.active_orbitals == (2, 0) and model.frozen_orbitals == (1,)
    assert model.n_alpha == model.n_beta == 1
    assert model.dimension == 4
    parent = ci.build_ri_active_space(rhf, ri, active_orbitals=(2, 0, 1))
    # Core is last in parent order. All retained masks include its bit.
    matrix, masks, _ = _oracle(parent)
    keep = np.flatnonzero(((masks[:, 0] & masks[:, 1]) & 4) != 0)
    projected = matrix[np.ix_(keep, keep)]
    result = ci.run_active_space_ci(model)
    assert result.total_energy == pytest.approx(np.linalg.eigvalsh(projected)[0], abs=1e-11)
    assert model.apply(np.eye(4)[-1])[-1] == pytest.approx(rhf.total_energy, abs=1e-10)
    np.testing.assert_allclose(
        np.column_stack([model.apply(c) for c in np.eye(4)]), projected, atol=1e-12
    )
    # Verify from AO tensors without reusing any active-space transformation.
    c = rhf.mo_coefficients[:, [2, 0]]
    eri = np.einsum("Pab,Pcd->abcd", b, b)
    np.testing.assert_allclose(
        model.two_body, np.einsum("abcd,ap,bq,cr,ds->pqrs", eri, c, c, c, c), atol=1e-13
    )
    _check_observables(model, result)


def test_selected_projection_densities_and_epstein_nesbet_from_dense_matrix():
    model = _model()
    h, masks, observe = _oracle(model)
    exact = ci.run_active_space_ci(model)
    selected = ci.run_selected_ci(model, max_determinants=5)
    again = ci.run_selected_ci(model, max_determinants=5)
    assert [n for n, _ in selected.history] == [1, 2, 4, 5]
    assert np.all(np.diff([e for _, e in selected.history]) <= 1e-12)
    assert selected.total_energy > exact.total_energy
    keep = selected.determinant_indices
    np.testing.assert_array_equal(again.determinant_indices, keep)
    np.testing.assert_allclose(again.coefficients, selected.coefficients, atol=1e-13)
    np.testing.assert_array_equal(selected.determinants, masks[keep])
    energy, vectors = np.linalg.eigh(h[np.ix_(keep, keep)])
    assert selected.total_energy == pytest.approx(energy[0], abs=1e-12)
    full = np.zeros(model.dimension)
    full[keep] = vectors[:, 0]
    residual = h @ full - energy[0] * full
    assert selected.residual_norm < 1e-11
    assert selected.full_residual_norm == pytest.approx(np.linalg.norm(residual))
    assert selected.full_residual_norm > 1e-4
    discard = np.setdiff1d(np.arange(model.dimension), keep)
    pt2 = sum(residual[i] ** 2 / (energy[0] - h[i, i]) for i in discard)
    assert selected.pt2_correction == pytest.approx(pt2, abs=1e-12)
    assert selected.corrected_energy == pytest.approx(energy[0] + pt2, abs=1e-12)
    one, two, s2 = observe(full)
    np.testing.assert_allclose(selected.rdm1, one, atol=1e-12)
    np.testing.assert_allclose(selected.rdm2, two, atol=1e-12)
    assert selected.spin_squared == pytest.approx(s2, abs=1e-11)
    _check_observables(model, selected)
    for size in (model.dimension, model.dimension + 1):
        complete = ci.run_selected_ci(model, max_determinants=size)
        assert complete.total_energy == exact.total_energy
        assert complete.corrected_energy == complete.total_energy
        assert complete.min_external_gap is None
        np.testing.assert_allclose(complete.coefficients, exact.coefficients, atol=1e-13)


def test_selection_ties_intruders_and_one_electron_limit():
    h = np.array([[0.0, 0.2, 0.2], [0.2, 1.0, 0.0], [0.2, 0.0, 1.0]])
    model = ci.ActiveSpaceHamiltonian(h, np.zeros((3,) * 4), 1, 0, constant_energy=2.0)
    first = ci.run_selected_ci(model, max_determinants=1)
    assert first.total_energy == 2.0
    assert first.pt2_correction == pytest.approx(-0.08)
    selected = ci.run_selected_ci(model, max_determinants=2)
    np.testing.assert_array_equal(selected.determinant_indices, [0, 1])
    assert selected.spin_squared == pytest.approx(0.75)
    np.testing.assert_allclose(selected.rdm2, 0.0, atol=1e-14)
    h[2, 2] = 1e-12
    intruder = replace(model, one_body=h)
    unsafe = ci.run_selected_ci(intruder, max_determinants=1)
    assert unsafe.pt2_correction is None and unsafe.corrected_energy is None
    assert unsafe.min_external_gap == pytest.approx(1e-12)
    corrected = ci.run_selected_ci(intruder, max_determinants=2)
    np.testing.assert_array_equal(corrected.determinant_indices, [0, 2])
    assert corrected.pt2_correction is not None


def test_rejects_stale_rhf_or_inconsistent_partition():
    rhf, ri = _molecule("H", 1.4)
    for bad in (
        replace(rhf, converged=False),
        replace(rhf, polarizable=True),
        replace(rhf, mo_coefficients=rhf.mo_coefficients[:, ::-1]),
        replace(rhf, mo_coefficients=2 * rhf.mo_coefficients),
        replace(rhf, total_energy=rhf.total_energy + 1),
        replace(rhf, n_occ=0),
        replace(rhf, eri_precision="fp32"),
        replace(rhf, density_matrix=rhf.density_matrix.astype(complex)),
        replace(rhf, geometry_fingerprint="0" * 64),
    ):
        with pytest.raises(ValueError):
            ci.build_ri_active_space(bad, ri)
    with pytest.raises(ValueError, match="Fock matrix"):
        ci.build_ri_active_space(rhf, replace(ri, b_tensor=ri.b_tensor * 1.01))
    for active, frozen in (
        ((1,), ()),
        ((0,), (0,)),
        ((0,), (1,)),
        ((0, 0), ()),
        ((0, 2), ()),
        ((), (0,)),
        ((True,), ()),
        ((0.0,), ()),
        ((-1,), ()),
    ):
        with pytest.raises(ValueError):
            ci.build_ri_active_space(rhf, ri, active_orbitals=active, frozen_orbitals=frozen)


def test_inputs_results_and_signed_spin_are_safe():
    h = _model()
    result = ci.run_active_space_ci(h)
    for a in (
        h.alpha_strings,
        h.beta_strings,
        h.one_body,
        h.two_body,
        result.coefficients,
        result.determinants,
        result.determinant_indices,
        result.rdm1,
        result.rdm2,
    ):
        with pytest.raises(ValueError):
            a.setflags(write=True)
    with pytest.raises(ValueError, match="symmetric"):
        replace(h, one_body=np.triu(h.one_body))
    with pytest.raises(ValueError, match="integral symmetry"):
        replace(h, two_body=h.two_body.swapaxes(1, 2))
    for bad in (np.ones((3, 3), dtype=complex), np.full((3, 3), np.nan), np.eye(3, dtype=bool)):
        with pytest.raises(ValueError):
            replace(h, one_body=bad)
    for v in (-1, 4, True, 1.5):
        with pytest.raises(ValueError):
            replace(h, n_alpha=v)
    for v in (complex(0, 1), np.complex128(2), np.nan, 10**400):
        with pytest.raises(ValueError):
            replace(h, constant_energy=v)
    for v in (np.ones((9, 1)), np.zeros(9, dtype=complex), np.full(9, np.inf)):
        with pytest.raises(ValueError):
            h.apply(v)
    for v in (0, True, 1.5):
        with pytest.raises(ValueError):
            ci.run_selected_ci(h, max_determinants=v)
    with pytest.raises(ValueError):
        ci.run_active_space_ci(h, residual_tol=0.0)


def test_count_and_budget_guards_precede_enumeration_and_actions(monkeypatch):
    model = _model()
    seen = []

    def deny(*args, additional_bytes, **kwargs):
        seen.append(additional_bytes)
        raise MemoryError("test refusal")

    monkeypatch.setattr(_admission, "admit", deny)
    with pytest.raises(ValueError, match="small CI limit"):
        ci.ActiveSpaceHamiltonian(np.eye(12), np.zeros((12,) * 4), 6, 6)
    with pytest.raises(ValueError, match="spatial orbitals"):
        ci.ActiveSpaceHamiltonian(np.eye(17), np.zeros((1,)), 1, 1)
    assert not seen
    with pytest.raises(MemoryError, match="test refusal"):
        _model()
    with pytest.raises(MemoryError, match="test refusal"):
        ci.run_selected_ci(model, max_determinants=1)
    with pytest.raises(MemoryError, match="test refusal"):
        model.apply(np.zeros(model.dimension))
    assert len(seen) == 3 and min(seen) > 0


def test_iteration_limit_and_fresh_residual_refuse_false_success(monkeypatch):
    model = _model(5, 2, 2)
    assert model.dimension > 64
    with pytest.raises(RuntimeError, match="did not converge"):
        ci.run_active_space_ci(model, max_iterations=1)

    def false_success(_op, diagonal, *args, **kwargs):
        return np.array([0.0]), np.ones((len(diagonal), 1)), True, 1

    monkeypatch.setattr(ci, "davidson_eigensolver", false_success)
    with pytest.raises(RuntimeError, match="residual"):
        ci.run_active_space_ci(model)


def test_iterative_full_sector_matches_noninteracting_occupied_projector():
    # The non-diagonal one-body problem has a known Slater ground state even
    # though all 100 determinants can carry amplitude in the original basis.
    q, _ = np.linalg.qr(np.random.default_rng(873).normal(size=(5, 5)))
    h = q @ np.diag([-4.0, -2.0, 0.0, 2.0, 3.0]) @ q.T
    model = ci.ActiveSpaceHamiltonian(h, np.zeros((5,) * 4), 2, 2)
    assert model.dimension == 100
    result = ci.run_active_space_ci(model)
    assert result.total_energy == pytest.approx(-12.0, abs=1e-11)
    assert result.full_residual_norm <= 1e-9
    np.testing.assert_allclose(result.rdm1, 2 * q[:, :2] @ q[:, :2].T, atol=1e-9)
    np.testing.assert_allclose(
        model.apply(result.coefficients), -12 * result.coefficients, atol=1e-9, rtol=0
    )


@pytest.mark.slow
def test_stretched_nitrogen_retains_external_error_and_spin_diagnostics():
    rhf, ri = _molecule("N", 3.7)
    model = ci.build_ri_active_space(rhf, ri)
    full = ci.run_active_space_ci(model)
    # Independent direct_spin1 reference at these exact RI inputs. The
    # reference-marked test also regenerates the labels and checks both RDMs.
    assert full.total_energy == pytest.approx(-107.459343637024, abs=1e-8)
    assert full.dimension == 14400 and full.full_residual_norm <= 1e-9
    assert abs(full.spin_squared) < 1e-8
    selected = ci.run_selected_ci(model, max_determinants=128)
    assert selected.total_energy >= full.total_energy - 1e-10
    assert len(selected.coefficients) == 128
    assert selected.residual_norm <= 1e-9
    c = np.zeros(model.dimension)
    c[selected.determinant_indices] = selected.coefficients
    residual = model.apply(c) - selected.total_energy * c
    assert np.linalg.norm(residual) == pytest.approx(selected.full_residual_norm, abs=1e-10)
    assert selected.full_residual_norm > 1e-4
    # Arbitrary rotations of degenerate orbitals can change which determinants
    # win selection. No fixed spin or PT2 accuracy is assumed for this truncation.
    _check_observables(model, selected)
