"""CPU float64 checks of Kohn-Sham orbital stability against energies of rotated orbitals."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import scipy.linalg

import mlx_atomistic.qc.ks_stability as ks_stability
from mlx_atomistic import _admission
from mlx_atomistic.qc import (
    MolecularSystem,
    PointChargeField,
    RHFConfig,
    RKSConfig,
    UHFConfig,
    UKSConfig,
    analyze_rhf_stability,
    analyze_rks_stability,
    analyze_uhf_stability,
    analyze_uks_stability,
    build_molecular_grid,
    build_ri_integrals,
    build_vxc_matrix,
    build_vxc_matrix_uks,
    load_basis,
    resolve_functional,
    run_rhf,
    run_ri_rks,
    run_rks,
    run_uhf,
    run_uks,
)

_CURVATURE_TOL_HA = 1e-6
_TIGHT = {"energy_tol": 1e-12, "density_tol": 1e-10, "grad_tol": 1e-10, "backend": "cpu"}
_WATER = (["O", "H", "H"], [[0.0, 0.0, 0.0], [0.0, -1.43, 1.107], [0.0, 1.43, 1.107]])


class _Case:
    """One molecule with its basis, integrals and a small custom grid."""

    def __init__(self, elements, positions, basis="sto-3g", *, spin=0, charge=0, field=None):
        self.system = MolecularSystem.from_positions(
            elements, positions, charge=charge, spin=spin, unit="bohr"
        )
        self.basis = load_basis(self.system, basis)
        self.integrals = build_ri_integrals(
            self.system, self.basis, aux_basis="def2-svp-jkfit", point_charges=field
        )
        self.grid = build_molecular_grid(
            self.system, level="coarse", n_radial=20, angular_degree=11
        )

    def inputs(self):
        return {"system": self.system, "basis": self.basis}

    def rks(self, functional, **kwargs):
        config = RKSConfig(functional=functional, **_TIGHT)
        result = run_rks(self.integrals, self.basis, self.grid, config=config, **kwargs)
        assert result.converged
        return result

    def uks(self, functional, **kwargs):
        config = UKSConfig(functional=functional, **_TIGHT)
        result = run_uks(self.integrals, self.basis, self.grid, config=config, **kwargs)
        assert result.converged
        return result

    def energy(self, functional, c_a, c_b):
        """Evaluate the energy of two occupied frames without any response code.

        Equal frames use the closed-shell functional. The Coulomb and exchange terms contract
        the factor directly.
        """

        spec = resolve_functional(functional)
        ints = self.integrals
        p_a, p_b = c_a @ c_a.T, c_b @ c_b.T
        total = p_a + p_b
        gamma = np.einsum("puv,uv->p", ints.b_tensor, total)
        energy = ints.nuclear_repulsion_energy + 0.5 * float(gamma @ gamma)
        energy += float(np.sum(total * (ints.kinetic + ints.nuclear)))
        for c_occ in (c_a, c_b):
            pairs = np.einsum("ui,puv,vj->pij", c_occ, ints.b_tensor, c_occ, optimize=True)
            energy -= 0.5 * spec.hf_exchange_alpha * float(np.sum(pairs * pairs))
        if not spec.has_dft_xc:
            return energy
        if c_a is c_b:
            return energy + build_vxc_matrix(self.basis, self.grid, total, spec)[0]
        return energy + build_vxc_matrix_uks(self.basis, self.grid, p_a, p_b, spec)[0]


def _rotate(c_mo, n_occ, x_mat, angle):
    generator = np.zeros((c_mo.shape[1], c_mo.shape[1]))
    generator[:n_occ, n_occ:] = angle * x_mat
    generator[n_occ:, :n_occ] = -angle * x_mat.T
    return (c_mo @ scipy.linalg.expm(generator))[:, :n_occ]


def _second_derivative(energy, step=4e-3):
    """Fourth-order central second derivative at zero."""

    values = [energy(k * step) for k in (-2, -1, 0, 1, 2)]
    return float(np.dot([-1.0, 16.0, -30.0, 16.0, -1.0], values)) / (12.0 * step**2)


def _capture_operators(monkeypatch):
    """Record the operators that the public functions hand to the eigensolver."""

    captured = {}
    solve = ks_stability._solve_stability_channel

    def record(matvec, diag, **kwargs):
        captured[kwargs["stability_channel"]] = (matvec, diag)
        return solve(matvec, diag, **kwargs)

    monkeypatch.setattr(ks_stability, "_solve_stability_channel", record)
    return captured


@pytest.fixture(scope="module")
def water():
    return _Case(*_WATER)


@pytest.fixture(scope="module")
def stretched_h2():
    return _Case(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]])


@pytest.mark.parametrize("functional", ["lda", "pbe", "blyp", "b3lyp"])
def test_closed_shell_curvature_matches_rotated_energies(water, functional, monkeypatch):
    captured = _capture_operators(monkeypatch)
    state = water.rks(functional)
    results = analyze_rks_stability(state, water.integrals, **water.inputs())
    assert {r.reference_kind for r in results.values()} == {"rks"}
    assert [r.status for r in results.values()] == ["stable", "stable"]

    shape = (state.n_occ, state.n_mo - state.n_occ)
    rng = np.random.default_rng(7)
    x_mat, y_mat = rng.standard_normal((2, *shape))
    x_mat /= np.linalg.norm(x_mat)

    def frame(angle):
        return _rotate(state.mo_coefficients, state.n_occ, x_mat, angle)

    def paired(angle):
        c_occ = frame(angle)
        return water.energy(functional, c_occ, c_occ)

    energies = {
        "rks_internal_singlet": paired,
        "rks_to_uks_triplet": lambda t: water.energy(functional, frame(t), frame(-t)),
    }
    assert paired(0.0) == pytest.approx(state.total_energy, abs=1e-10)
    curvatures = {}
    for channel, energy in energies.items():
        matvec, _ = captured[channel]
        image = matvec(x_mat.ravel())
        curvatures[channel] = 4.0 * float(x_mat.ravel() @ image)
        assert curvatures[channel] == pytest.approx(
            _second_derivative(energy), abs=_CURVATURE_TOL_HA
        )
        assert float(y_mat.ravel() @ image) == pytest.approx(
            float(x_mat.ravel() @ matvec(y_mat.ravel())), abs=1e-11
        )
    # Swapping the channels or losing the spin dependence would fail by a wide margin.
    assert abs(np.subtract(*curvatures.values())) > 1e-2


def test_closed_shell_curvature_includes_fixed_point_charges(monkeypatch):
    field = PointChargeField(np.array([[0.0, 0.0, -4.0]]), np.array([0.6]))
    case = _Case(*_WATER, field=field)
    captured = _capture_operators(monkeypatch)
    state = case.rks("b3lyp")
    analyze_rks_stability(state, case.integrals, **case.inputs())
    x_mat = np.random.default_rng(3).standard_normal((state.n_occ, state.n_mo - state.n_occ))
    x_mat /= np.linalg.norm(x_mat)

    def energy(angle):
        c_occ = _rotate(state.mo_coefficients, state.n_occ, x_mat, angle)
        return case.energy("b3lyp", c_occ, c_occ)

    matvec, _ = captured["rks_internal_singlet"]
    assert 4.0 * float(x_mat.ravel() @ matvec(x_mat.ravel())) == pytest.approx(
        _second_derivative(energy), abs=_CURVATURE_TOL_HA
    )


@pytest.mark.parametrize("functional", ["lda", "pbe", "blyp", "b3lyp"])
@pytest.mark.parametrize("radical", ["NH2", "Li"])
def test_open_shell_curvature_couples_both_spins(functional, radical, monkeypatch):
    case = (
        _Case(["N", "H", "H"], [[0.0, 0.0, 0.0], [0.0, -1.52, 1.2], [0.0, 1.52, 1.2]], spin=1)
        if radical == "NH2"
        else _Case(["Li"], [[0.0, 0.0, 0.0]], "def2-svp", spin=1)
    )
    captured = _capture_operators(monkeypatch)
    state = case.uks(functional)
    result = analyze_uks_stability(state, case.integrals, **case.inputs())
    assert (result.reference_kind, result.stability_channel) == ("uks", "uks_internal")
    matvec, _ = captured["uks_internal"]

    counts = (state.n_alpha, state.n_beta)
    shapes = [(n, state.n_mo - n) for n in counts]
    split = math.prod(shapes[0])
    vec = np.random.default_rng(11).standard_normal(split + math.prod(shapes[1]))
    vec /= np.linalg.norm(vec)
    coefficients = (state.mo_coefficients_alpha, state.mo_coefficients_beta)
    for selected in ((1.0, 1.0), (1.0, 0.0), (0.0, 1.0)):
        x_vec = np.concatenate([selected[0] * vec[:split], selected[1] * vec[split:]])
        parts = (x_vec[:split].reshape(shapes[0]), x_vec[split:].reshape(shapes[1]))

        def energy(angle, parts=parts):
            frames = [
                _rotate(c, n, x, angle)
                for c, n, x in zip(coefficients, counts, parts, strict=True)
            ]
            return case.energy(functional, *frames)

        assert 2.0 * float(x_vec @ matvec(x_vec)) == pytest.approx(
            _second_derivative(energy), abs=_CURVATURE_TOL_HA
        )


def test_hartree_fock_limit_matches_the_existing_analysis(water):
    rhf = run_rhf(water.integrals, config=RHFConfig(**_TIGHT))
    expected = analyze_rhf_stability(rhf, water.integrals)
    found = analyze_rks_stability(water.rks("hf"), water.integrals, **water.inputs())
    for reference, channel in zip(expected.values(), found.values(), strict=True):
        np.testing.assert_allclose(
            channel.lowest_eigenvalues, reference.lowest_eigenvalues, rtol=0.0, atol=1e-9
        )
    cation = _Case(*_WATER, spin=1, charge=1)
    uhf = run_uhf(cation.integrals, spin=1, config=UHFConfig(**_TIGHT))
    np.testing.assert_allclose(
        analyze_uks_stability(
            cation.uks("hf"), cation.integrals, **cation.inputs()
        ).lowest_eigenvalues,
        analyze_uhf_stability(uhf, cation.integrals).lowest_eigenvalues,
        rtol=0.0,
        atol=1e-9,
    )


@pytest.mark.parametrize("functional", ["lda", "blyp", "b3lyp"])
def test_stretched_h2_breaks_spin_symmetry(stretched_h2, functional):
    state = stretched_h2.rks(functional)
    results = analyze_rks_stability(state, stretched_h2.integrals, **stretched_h2.inputs())
    singlet, triplet = results["rks_internal_singlet"], results["rks_to_uks_triplet"]
    assert singlet.status == "stable" and triplet.status == "unstable"
    assert triplet.converged and triplet.min_eigenvalue < -0.01

    # The direction must lower the energy, and the state found from it must be stable.
    x_mat = triplet.unstable_rotation_vector.reshape(1, -1)
    frames = [_rotate(state.mo_coefficients, 1, x_mat, sign * 0.3) for sign in (1, -1)]
    assert stretched_h2.energy(functional, *frames) < state.total_energy - 1e-3
    start = tuple(c @ c.T for c in frames)
    broken = stretched_h2.uks(functional, initial_density=start)
    assert broken.total_energy < state.total_energy - 1e-2
    relaxed = analyze_uks_stability(broken, stretched_h2.integrals, **stretched_h2.inputs())
    assert relaxed.status == "stable"

    # The symmetric state seen as an unrestricted one has both closed-shell spectra.
    half = 0.5 * state.density_matrix
    symmetric = stretched_h2.uks(functional, initial_density=(half, half))
    unrestricted = analyze_uks_stability(
        symmetric, stretched_h2.integrals, **stretched_h2.inputs()
    )
    assert unrestricted.status == "unstable"
    np.testing.assert_allclose(
        unrestricted.lowest_eigenvalues,
        np.sort(np.r_[singlet.lowest_eigenvalues, triplet.lowest_eigenvalues]),
        rtol=0.0,
        atol=1e-7,
    )


def test_rotations_of_a_degenerate_shell_are_not_called_unstable():
    """Turning the open p shell of boron costs nothing, up to the error of the grid."""

    boron = _Case(["B"], [[0.0, 0.0, 0.0]], "def2-svp", spin=1)
    boron.grid = build_molecular_grid(boron.system, level="medium")
    result = analyze_uks_stability(boron.uks("pbe"), boron.integrals, **boron.inputs())
    assert result.status == "stable"
    assert np.max(np.abs(result.lowest_eigenvalues[:2])) < 1e-5
    assert result.lowest_eigenvalues[2] > 0.05


def test_a_stationary_excited_configuration_is_internally_unstable():
    """Both electrons in the antibonding orbital of H2 are stationary by symmetry."""

    case = _Case(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]])
    ground = case.rks("pbe")
    stable = analyze_rks_stability(ground, case.integrals, **case.inputs())
    assert [r.status for r in stable.values()] == ["stable", "stable"]

    c_mo = ground.mo_coefficients[:, ::-1]
    density = 2.0 * np.outer(c_mo[:, 0], c_mo[:, 0])
    core = case.integrals.kinetic + case.integrals.nuclear
    fock = ks_stability._build_rks_fock(
        density, core, case.basis, case.grid, resolve_functional("pbe"),
        case.integrals.b_tensor, None,
    )
    fock_mo = c_mo.T @ fock @ c_mo
    assert abs(fock_mo[0, 1]) < 1e-12
    excited = replace(
        ground, mo_coefficients=c_mo, orbital_energies=fock_mo.diagonal(),
        density_matrix=density, fock_matrix=fock,
    )
    results = analyze_rks_stability(excited, case.integrals, **case.inputs())
    singlet = results["rks_internal_singlet"]
    assert singlet.status == "unstable" and singlet.min_eigenvalue < -0.1

    def energy(angle):
        c_occ = _rotate(c_mo, 1, np.ones((1, 1)), angle)
        return case.energy("pbe", c_occ, c_occ)

    assert 4.0 * singlet.min_eigenvalue == pytest.approx(
        _second_derivative(energy), abs=_CURVATURE_TOL_HA
    )


def test_an_early_stop_is_inconclusive_and_needs_no_dense_hessian(monkeypatch):
    case = _Case(*_WATER, basis="def2-svp")
    state = case.rks("b3lyp")
    n_dim = state.n_occ * (state.n_mo - state.n_occ)
    assert n_dim > 64

    products = []
    contract = ks_stability._RKSGridKernel.contract

    def count(kernel, perturbation):
        products.append(kernel.is_singlet)
        return contract(kernel, perturbation)

    monkeypatch.setattr(ks_stability._RKSGridKernel, "contract", count)
    stopped = analyze_rks_stability(
        state, case.integrals, **case.inputs(), n_roots=1, max_iter=1
    )
    for result in stopped.values():
        assert not result.converged and result.status == "inconclusive"
        assert result.is_stable is None and result.unstable_rotation_vector is None
    products.clear()
    finished = analyze_rks_stability(state, case.integrals, **case.inputs(), n_roots=1)
    assert [r.status for r in finished.values()] == ["stable", "stable"]
    assert max(products.count(True), products.count(False)) < n_dim


def test_a_rebuilt_grid_is_recognized(water):
    state = run_ri_rks(
        water.system, water.basis, aux_basis="def2-svp-jkfit",
        config=RKSConfig(functional="lda", grid_level="coarse", **_TIGHT),
    )
    assert state.converged and state.ks_model.grid is None
    results = analyze_rks_stability(state, water.integrals, **water.inputs())
    assert [r.status for r in results.values()] == ["stable", "stable"]
    with pytest.raises(ValueError, match="is not the one that rks_result was solved on"):
        analyze_rks_stability(state, water.integrals, **water.inputs(), grid=water.grid)


def _with_functional(state, **changes):
    """Edit the recorded functional, keeping its name consistent with the result."""

    spec = replace(state.ks_model.functional, **changes)
    return replace(
        state, functional=spec.name, ks_model=replace(state.ks_model, functional=spec)
    )


_EDITS = {
    "converged": (lambda s: replace(s, converged=False), "must be converged"),
    "model": (lambda s: replace(s, ks_model=None), "name alone does not fix"),
    "name": (lambda s: replace(s, functional="pbe"), "does not match rks_result.ks_model"),
    "range separation": (
        lambda s: _with_functional(s, lr_exchange_beta=0.4, range_sep_omega_bohr_inv=0.3),
        "range-separated functional",
    ),
    "integral precision": (lambda s: replace(s, eri_precision="fp32"), "needs a float64 SCF"),
    "unknown precision": (lambda s: replace(s, eri_precision=None), "needs a float64 SCF"),
    "grid precision": (lambda s: replace(s, grid_backend_used="mlx_fp32"), "float64 SCF"),
    "fingerprint": (lambda s: replace(s, basis_fingerprint=None), "record basis_fingerprint"),
    "auxiliary basis": (
        lambda s: replace(s, aux_basis_fingerprint="0" * 64), "auxiliary basis fingerprint"
    ),
    "grid": (
        lambda s: replace(s, ks_model=replace(s.ks_model, grid_fingerprint="0" * 64)),
        "is not the one",
    ),
}


@pytest.mark.parametrize("edit", _EDITS)
def test_an_unverified_reference_is_refused_before_any_large_array(water, edit, monkeypatch):
    change, message = _EDITS[edit]
    state = change(water.rks("b3lyp"))

    def forbid(*_args, **_kwargs):
        raise AssertionError("allocated before the reference was verified")

    monkeypatch.setattr(ks_stability, "prepare_grid_ao_cache", forbid)
    monkeypatch.setattr(ks_stability, "_transform_b_mo_block", forbid)
    monkeypatch.setattr(ks_stability._memory, "admit_mo_blocks", forbid)
    with pytest.raises(ValueError, match=message):
        analyze_rks_stability(state, water.integrals, **water.inputs())


@pytest.mark.parametrize(
    "change",
    [
        lambda s: _with_functional(s, hf_exchange_alpha=0.21),
        lambda s: replace(s, ks_model=replace(s.ks_model, density_floor=1e-2)),
        lambda s: replace(s, orbital_energies=s.orbital_energies + 1e-5 * np.arange(s.n_mo)),
    ],
    ids=["exchange fraction", "density floor", "orbital energies"],
)
def test_a_model_that_does_not_reproduce_the_state_is_refused(water, change):
    state = change(water.rks("b3lyp"))
    with pytest.raises(ValueError, match="max Fock residual"):
        analyze_rks_stability(state, water.integrals, **water.inputs())


def test_other_inputs_are_refused(water, stretched_h2):
    state = water.rks("lda")
    with pytest.raises(ValueError, match="does not match"):
        analyze_rks_stability(state, stretched_h2.integrals, **water.inputs())
    with pytest.raises(ValueError, match="fingerprint does not match"):
        analyze_rks_stability(
            state, water.integrals, system=water.system,
            basis=load_basis(water.system, "def2-svp"),
        )
    with pytest.raises(ValueError, match="must be an RKSResult"):
        analyze_rks_stability(stretched_h2.uks("lda"), water.integrals, **water.inputs())
    with pytest.raises(ValueError, match="must be a UKSResult"):
        analyze_uks_stability(state, water.integrals, **water.inputs())


def test_a_refused_forecast_stops_before_the_factor_transforms(water, monkeypatch):
    state = water.rks("b3lyp")
    requested = []

    def deny(planned_bytes=0, *, additional_bytes=0, refresh=False):
        requested.append(additional_bytes)
        raise MemoryError("denied")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(ks_stability, "_transform_b_mo_block", None)
    monkeypatch.setattr(ks_stability, "_build_rks_fock", None)
    with pytest.raises(MemoryError, match="denied"):
        analyze_rks_stability(state, water.integrals, **water.inputs())
    n_occ, n_virt = state.n_occ, state.n_mo - state.n_occ
    held = 8 * water.integrals.n_aux * (n_occ**2 + n_virt**2 + n_occ * n_virt)
    assert len(requested) == 1 and requested[0] > held


def test_empty_rotation_spaces():
    helium = _Case(["He"], [[0.0, 0.0, 0.0]])
    results = analyze_rks_stability(helium.rks("lda"), helium.integrals, **helium.inputs())
    assert all(r.status == "stable" and r.min_eigenvalue == math.inf for r in results.values())
    hydrogen = _Case(["H"], [[0.0, 0.0, 0.0]], "def2-svp", spin=1)
    one_spin = analyze_uks_stability(
        hydrogen.uks("lda"), hydrogen.integrals, **hydrogen.inputs()
    )
    assert one_spin.status == "stable" and one_spin.lowest_eigenvalues.size > 0
