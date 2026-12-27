"""CPU float64 checks of Kohn-Sham orbital stability against energies of rotated orbitals."""

from __future__ import annotations

import math
import weakref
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
    build_ri_b_lr_tensor,
    build_ri_integrals,
    build_vxc_matrix,
    build_vxc_matrix_uks,
    load_basis,
    resolve_functional,
    rotate_ks_density,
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

    def __init__(
        self, elements, positions, basis="sto-3g", *, aux_basis="def2-svp-jkfit",
        spin=0, charge=0, field=None,
    ):
        self.system = MolecularSystem.from_positions(
            elements, positions, charge=charge, spin=spin, unit="bohr"
        )
        self.basis = load_basis(self.system, basis)
        self.aux_basis = load_basis(self.system, aux_basis)
        self.integrals = build_ri_integrals(
            self.system, self.basis, aux_basis=self.aux_basis, point_charges=field
        )
        self._long_range_factors = {}
        self.grid = build_molecular_grid(
            self.system, level="coarse", n_radial=20, angular_degree=11
        )

    def inputs(self):
        return {"system": self.system, "basis": self.basis}

    def long_range_factor(self, functional):
        """Return the factor of the long-range exchange, or ``None`` for other functionals."""

        omega = resolve_functional(functional).range_sep_omega_bohr_inv
        if omega == 0.0:
            return None
        if omega not in self._long_range_factors:
            self._long_range_factors[omega] = build_ri_b_lr_tensor(
                self.basis, self.aux_basis, omega
            )
        return self._long_range_factors[omega]

    def rks(self, functional, **kwargs):
        kwargs.setdefault("b_tensor_lr", self.long_range_factor(functional))
        config = RKSConfig(functional=functional, **_TIGHT)
        result = run_rks(self.integrals, self.basis, self.grid, config=config, **kwargs)
        assert result.converged
        return result

    def uks(self, functional, **kwargs):
        kwargs.setdefault("b_tensor_lr", self.long_range_factor(functional))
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
        for weight, factor in (
            (spec.hf_exchange_alpha, ints.b_tensor),
            (spec.lr_exchange_beta, self.long_range_factor(spec)),
        ):
            for c_occ in (c_a, c_b) if weight else ():
                pairs = np.einsum("ui,puv,vj->pij", c_occ, factor, c_occ, optimize=True)
                energy -= 0.5 * weight * float(np.sum(pairs * pairs))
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


@pytest.mark.parametrize("functional", ["lda", "pbe", "blyp", "b3lyp", "cam-b3lyp"])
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


@pytest.mark.parametrize("functional", ["b3lyp", "cam-b3lyp"])
def test_closed_shell_curvature_includes_fixed_point_charges(functional, monkeypatch):
    field = PointChargeField(np.array([[0.0, 0.0, -4.0]]), np.array([0.6]))
    case = _Case(*_WATER, field=field)
    captured = _capture_operators(monkeypatch)
    state = case.rks(functional)
    analyze_rks_stability(state, case.integrals, **case.inputs())
    x_mat = np.random.default_rng(3).standard_normal((state.n_occ, state.n_mo - state.n_occ))
    x_mat /= np.linalg.norm(x_mat)

    def energy(angle):
        c_occ = _rotate(state.mo_coefficients, state.n_occ, x_mat, angle)
        return case.energy(functional, c_occ, c_occ)

    matvec, _ = captured["rks_internal_singlet"]
    assert 4.0 * float(x_mat.ravel() @ matvec(x_mat.ravel())) == pytest.approx(
        _second_derivative(energy), abs=_CURVATURE_TOL_HA
    )


@pytest.mark.parametrize("functional", ["lda", "pbe", "blyp", "b3lyp", "cam-b3lyp"])
@pytest.mark.parametrize("radical", ["NH2", "Li"])
def test_open_shell_curvature_couples_both_spins(functional, radical, monkeypatch):
    case = (
        _Case(["N", "H", "H"], [[0.0, 0.0, 0.0], [0.0, -1.52, 1.2], [0.0, 1.52, 1.2]], spin=1)
        if radical == "NH2"
        else _Case(["Li"], [[0.0, 0.0, 0.0]], "def2-svp", spin=1)
    )
    captured = _capture_operators(monkeypatch)
    start = {}
    if functional == "cam-b3lyp":
        # Its default start for Li leads to the excited 2p configuration tested below.
        other = case.uks("b3lyp")
        start["initial_density"] = (other.density_matrix_alpha, other.density_matrix_beta)
    state = case.uks(functional, **start)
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


def test_long_range_exchange_responds_at_its_own_strength(water, monkeypatch):
    """Rotate the highest occupied orbital of water toward the lowest virtual one."""

    held = []
    transform = ks_stability._spin_blocks

    def record(*args):
        held.append(transform(*args))
        return held[-1]

    monkeypatch.setattr(ks_stability, "_spin_blocks", record)
    captured = _capture_operators(monkeypatch)
    state = water.rks("cam-b3lyp")
    analyze_rks_stability(state, water.integrals, **water.inputs())
    assert state.total_energy == pytest.approx(-75.27981086248249, abs=1e-9)
    (blocks,) = held
    full, long_range = blocks.exchange
    assert (full.weight, long_range.weight) == (0.19, 0.46)
    # The two metrics keep different numbers of auxiliary functions.
    assert full.b_ov is blocks.b_ov
    for part, rank in ((full, 113), (long_range, 104)):
        assert {part.b_ov.shape[0], part.b_oo.shape[0], part.b_vv.shape[0]} == {rank}

    x_mat = np.zeros(blocks.shape)
    x_mat[-1, 0] = 1.0

    def frame(angle):
        return _rotate(state.mo_coefficients, state.n_occ, x_mat, angle)

    def paired(angle):
        c_occ = frame(angle)
        return water.energy("cam-b3lyp", c_occ, c_occ)

    response = 4.0 * float(np.sum(x_mat * long_range.apply(x_mat)))
    assert response > 1e-2
    for channel, energy, expected in (
        ("rks_internal_singlet", paired, 1.91240031),
        (
            "rks_to_uks_triplet",
            lambda t: water.energy("cam-b3lyp", frame(t), frame(-t)),
            1.33213181,
        ),
    ):
        matvec, _ = captured[channel]
        curvature = 4.0 * float(x_mat.ravel() @ matvec(x_mat.ravel()))
        reference = _second_derivative(energy)
        assert curvature == pytest.approx(expected, abs=_CURVATURE_TOL_HA)
        assert curvature == pytest.approx(reference, abs=_CURVATURE_TOL_HA)
        # Without the long-range response the same check fails by a wide margin.
        assert abs(curvature + response - reference) > 1e4 * _CURVATURE_TOL_HA


@pytest.mark.parametrize(("functional", "n_builds"), [("b3lyp", 0), ("cam-b3lyp", 1)])
@pytest.mark.parametrize("spins", ["restricted", "unrestricted"])
def test_one_long_range_factor_serves_a_whole_analysis(
    water, functional, n_builds, spins, monkeypatch
):
    if spins == "restricted":
        case, n_spins, analyze = water, 1, analyze_rks_stability
        state = case.rks(functional)
    else:
        case, n_spins, analyze = _Case(*_WATER, spin=1, charge=1), 2, analyze_uks_stability
        state = case.uks(functional)
    built, transforms, alive = [], [], []
    build = ks_stability.build_ri_b_lr_tensor
    transform = ks_stability._transform_b_mo_block
    solve = ks_stability._solve_stability_channel

    def count_build(*args):
        factor = build(*args)
        built.append(weakref.ref(factor))
        return factor

    def count_transform(*args):
        transforms.append(args[0].shape[0])
        return transform(*args)

    def check_release(*args, **kwargs):
        alive.extend(ref() is not None for ref in built)
        return solve(*args, **kwargs)

    monkeypatch.setattr(ks_stability, "build_ri_b_lr_tensor", count_build)
    monkeypatch.setattr(ks_stability, "_transform_b_mo_block", count_transform)
    monkeypatch.setattr(ks_stability, "_solve_stability_channel", check_release)
    analyze(state, case.integrals, **case.inputs(), aux_basis=case.aux_basis)
    assert len(built) == n_builds
    assert len(transforms) == 3 * n_spins * (1 + n_builds)
    assert not any(alive)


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


@pytest.mark.parametrize("functional", ["lda", "blyp", "b3lyp", "cam-b3lyp"])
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
    start = rotate_ks_density(
        state, triplet.unstable_rotation_vector,
        stability_channel=triplet.stability_channel, step_size=0.3,
    )
    np.testing.assert_allclose(start, [c @ c.T for c in frames], rtol=0.0, atol=1e-13)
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

    # The singlet direction leads back to the closed-shell ground state in either sense.
    for step in (0.7, -0.7):
        start = rotate_ks_density(
            excited, singlet.unstable_rotation_vector,
            stability_channel=singlet.stability_channel, step_size=step,
        )
        relaxed = case.rks("pbe", initial_density=start)
        assert relaxed.total_energy == pytest.approx(ground.total_energy, abs=1e-9)
        checked = analyze_rks_stability(relaxed, case.integrals, **case.inputs())
        assert [r.status for r in checked.values()] == ["stable", "stable"]


def _spin_blocks_of(state):
    """Return the orbitals and occupation of alpha and beta, equal for a restricted state."""

    if hasattr(state, "n_occ"):
        return ((state.mo_coefficients, state.n_occ),) * 2
    return (
        (state.mo_coefficients_alpha, state.n_alpha), (state.mo_coefficients_beta, state.n_beta)
    )


@pytest.mark.parametrize(
    "channel", ["rks_internal_singlet", "rks_to_uks_triplet", "uks_internal", "only beta"]
)
def test_a_rotated_start_holds_the_same_electrons(water, channel):
    if channel.startswith("rks"):
        state = water.rks("lda")
    else:
        state = _Case(*_WATER, spin=1, charge=1).uks("lda")
    spins = _spin_blocks_of(state)
    shapes = [(n, state.n_mo - n) for _, n in spins]
    rng = np.random.default_rng(2)
    turns = [rng.standard_normal(shape) for shape in shapes]
    if channel == "only beta":
        turns[0][:] = 0.0
    if channel.startswith("rks"):
        vector = turns[0].ravel()
        turns[1] = turns[0] if channel == "rks_internal_singlet" else -turns[0]
    else:
        vector = np.concatenate([x.ravel() for x in turns])
        channel = "uks_internal"

    def start(step):
        found = rotate_ks_density(state, vector, stability_channel=channel, step_size=step)
        return (0.5 * found,) * 2 if channel == "rks_internal_singlet" else found

    overlap = state.overlap_matrix
    for step in (0.0, 0.4, -0.4, 3.0):
        for part, (c_mo, n_occ), x_mat in zip(start(step), spins, turns, strict=True):
            frame = _rotate(c_mo, n_occ, x_mat, step)
            np.testing.assert_allclose(part, frame @ frame.T, rtol=0.0, atol=1e-12)
            assert np.sum(part * overlap) == pytest.approx(n_occ, abs=1e-11)
            np.testing.assert_allclose(part @ overlap @ part, part, rtol=0.0, atol=1e-11)
    # First order: an occupied orbital i changes by -x_ia times the virtual orbital a.
    for ahead, behind, (c_mo, n_occ), x_mat in zip(
        start(1e-5), start(-1e-5), spins, turns, strict=True
    ):
        half = -c_mo[:, :n_occ] @ x_mat @ c_mo[:, n_occ:].T
        np.testing.assert_allclose((ahead - behind) / 2e-5, half + half.T, rtol=0.0, atol=1e-7)


def test_a_converged_excited_lithium_atom_is_unstable():
    """With CAM-B3LYP the valence electron stays in 2p, 2 eV above the 2s state."""

    case = _Case(["Li"], [[0.0, 0.0, 0.0]], "def2-svp", spin=1)
    model = case.uks("b3lyp")
    c_a, c_b = model.mo_coefficients_alpha[:, [0, 2]], model.mo_coefficients_beta[:, :1]
    excited = case.uks("cam-b3lyp", initial_density=(c_a @ c_a.T, c_b @ c_b.T))
    ground = case.uks(
        "cam-b3lyp", initial_density=(model.density_matrix_alpha, model.density_matrix_beta)
    )
    assert excited.total_energy > ground.total_energy + 0.05
    stable = analyze_uks_stability(ground, case.integrals, **case.inputs())
    assert stable.status == "stable" and stable.min_eigenvalue > 0.05

    found = analyze_uks_stability(excited, case.integrals, **case.inputs())
    assert found.converged and found.status == "unstable"
    split = excited.n_alpha * (excited.n_mo - excited.n_alpha)
    x_vec = found.unstable_rotation_vector.ravel()

    def energy(angle):
        return case.energy(
            "cam-b3lyp",
            _rotate(excited.mo_coefficients_alpha, 2, x_vec[:split].reshape(2, -1), angle),
            _rotate(excited.mo_coefficients_beta, 1, x_vec[split:].reshape(1, -1), angle),
        )

    assert 2.0 * found.min_eigenvalue == pytest.approx(
        _second_derivative(energy), abs=_CURVATURE_TOL_HA
    )
    assert energy(0.3) < excited.total_energy - 1e-3


@pytest.mark.parametrize("functional", ["b3lyp", "cam-b3lyp"])
def test_an_early_stop_is_inconclusive_and_needs_no_dense_hessian(functional, monkeypatch):
    case = _Case(*_WATER, basis="def2-svp")
    state = case.rks(functional)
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


def _forbid_work(monkeypatch):
    """Fail if an analysis requests memory or builds a large array."""

    def forbid(*_args, **_kwargs):
        raise AssertionError("allocated before the reference was verified")

    for name in ("build_ri_b_lr_tensor", "prepare_grid_ao_cache", "_transform_b_mo_block"):
        monkeypatch.setattr(ks_stability, name, forbid)
    monkeypatch.setattr(ks_stability._memory, "admit_mo_blocks", forbid)


@pytest.mark.parametrize("edit", _EDITS)
def test_an_unverified_reference_is_refused_before_any_large_array(water, edit, monkeypatch):
    change, message = _EDITS[edit]
    state = change(water.rks("b3lyp"))
    _forbid_work(monkeypatch)
    with pytest.raises(ValueError, match=message):
        analyze_rks_stability(state, water.integrals, **water.inputs())


@pytest.mark.parametrize(
    "changes",
    [
        {"range_sep_omega_bohr_inv": 0.34},
        {"lr_exchange_beta": 0.45},
        {"lr_exchange_beta": 0.0},
        {"sr_b88_x_weight": 0.0},
        {"hf_exchange_alpha": 0.2},
        {"name": "my-functional"},
    ],
    ids=lambda changes: "-".join(changes),
)
def test_only_the_canonical_range_separated_model_is_accepted(water, changes, monkeypatch):
    state = _with_functional(water.rks("cam-b3lyp"), **changes)
    _forbid_work(monkeypatch)
    with pytest.raises(ValueError, match="range-separated functional"):
        analyze_rks_stability(state, water.integrals, **water.inputs())


def test_the_auxiliary_basis_must_be_the_one_of_the_scf(water, monkeypatch):
    case = _Case(*_WATER, aux_basis="def2-svp-ri")
    state = case.rks("cam-b3lyp")
    results = analyze_rks_stability(
        state, case.integrals, **case.inputs(), aux_basis="def2-svp-ri"
    )
    assert [r.status for r in results.values()] == ["stable", "stable"]

    unnamed = replace(water.basis, name="custom")
    default, hybrid = water.rks("cam-b3lyp"), water.rks("b3lyp")
    named = analyze_rks_stability(default, water.integrals, **water.inputs())
    explicit = analyze_rks_stability(
        default, water.integrals, system=water.system, basis=unnamed, aux_basis=water.aux_basis
    )
    for channel, result in named.items():
        np.testing.assert_array_equal(
            result.lowest_eigenvalues, explicit[channel].lowest_eigenvalues
        )
    # A global hybrid needs no auxiliary basis, so an unknown default does not matter.
    analyze_rks_stability(hybrid, water.integrals, system=water.system, basis=unnamed)

    _forbid_work(monkeypatch)
    with pytest.raises(ValueError, match="the default auxiliary basis .* as aux_basis"):
        analyze_rks_stability(state, case.integrals, **case.inputs())
    with pytest.raises(ValueError, match="the given auxiliary basis .* as aux_basis"):
        analyze_rks_stability(
            default, water.integrals, **water.inputs(), aux_basis="def2-svp-ri"
        )
    with pytest.raises(ValueError, match="the given auxiliary basis"):
        analyze_rks_stability(
            hybrid, water.integrals, **water.inputs(), aux_basis="def2-svp-ri"
        )
    with pytest.raises(ValueError, match="pass aux_basis explicitly"):
        analyze_rks_stability(default, water.integrals, system=water.system, basis=unnamed)


def test_a_state_of_another_long_range_factor_is_refused(water):
    other = build_ri_b_lr_tensor(water.basis, water.aux_basis, 0.32)
    state = water.rks("cam-b3lyp", b_tensor_lr=other)
    with pytest.raises(ValueError, match="max Fock residual"):
        analyze_rks_stability(state, water.integrals, **water.inputs())
    cation = _Case(*_WATER, spin=1, charge=1)
    state = cation.uks("cam-b3lyp", b_tensor_lr=other)
    with pytest.raises(ValueError, match="max Fock residual"):
        analyze_uks_stability(state, cation.integrals, **cation.inputs())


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


def test_the_forecast_covers_both_exchange_factors(water, monkeypatch):
    state = water.rks("cam-b3lyp")
    requested, allowed = [], []

    def grant(planned_bytes=0, *, additional_bytes=0, refresh=False):
        requested.append(additional_bytes)
        if len(requested) > len(allowed):
            raise MemoryError("denied")

    monkeypatch.setattr(_admission, "admit", grant)
    monkeypatch.setattr(ks_stability, "prepare_grid_ao_cache", None)
    monkeypatch.setattr(ks_stability, "_build_rks_fock", None)
    # First the analysis as a whole is refused, then the construction of the factor.
    for refused in (1, 2):
        requested.clear()
        with pytest.raises(MemoryError, match="denied"):
            analyze_rks_stability(state, water.integrals, **water.inputs())
        assert len(requested) == refused
        allowed.append(True)
    n_occ, n_virt, n_ao = state.n_occ, state.n_mo - state.n_occ, water.integrals.n_ao
    per_aux = n_occ**2 + n_virt**2 + n_occ * n_virt
    rank = water.long_range_factor("cam-b3lyp").shape[0]
    assert requested[0] > 8 * (water.integrals.n_aux * per_aux + rank * (per_aux + n_ao**2))
    assert requested[1] >= 8 * 3 * water.aux_basis.n_ao * n_ao**2


_VECTOR = np.ones(10)  # Water with five occupied and two virtual orbitals.


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"stability_channel": "uks_internal"}, "stability_channel of an RKSResult"),
        ({"stability_channel": "rhf_internal_singlet"}, "stability_channel of an RKSResult"),
        ({"stability_channel": None}, "stability_channel of an RKSResult"),
        ({"rotation_vector": np.ones(9)}, "must hold 10 values"),
        ({"rotation_vector": np.ones(20)}, "must hold 10 values"),
        ({"rotation_vector": np.ones((5, 2))}, "must hold 10 values"),
        ({"rotation_vector": np.full(10, np.nan)}, "only finite values"),
        ({"rotation_vector": 1j * _VECTOR}, "real"),
        ({"step_size": np.inf}, "step_size must be finite"),
        ({"step_size": True}, "step_size must be a finite real number"),
        ({"step_size": 1e30}, "not orthonormal"),
        ({"result": lambda s: replace(s, converged=False)}, "must be converged"),
        ({"result": lambda s: replace(s, mo_coefficients=s.mo_coefficients[:, ::-1])}, "match"),
        ({"result": lambda s: s.ks_model}, "must be an RKSResult or UKSResult"),
    ],
)
def test_a_start_from_unusable_input_is_refused(water, changes, message):
    state = water.rks("lda")
    kept = replace(state)
    inputs = {
        "rotation_vector": _VECTOR, "stability_channel": "rks_internal_singlet", "step_size": 0.5
    } | changes
    result = inputs.pop("result", lambda s: s)(state)
    with pytest.raises(ValueError, match=message):
        rotate_ks_density(result, **inputs)
    assert state == kept and np.array_equal(_VECTOR, np.ones(10))


def test_a_start_needs_an_explicit_step_and_an_admitted_workspace(water, monkeypatch):
    state = water.rks("lda")
    inputs = {"rotation_vector": _VECTOR, "stability_channel": "rks_to_uks_triplet"}
    with pytest.raises(TypeError, match="step_size"):
        rotate_ks_density(state, **inputs)
    alpha, beta = rotate_ks_density(state, **inputs, step_size=0.5)
    assert not (alpha.flags.writeable or beta.flags.writeable)

    # A float32 view has to be converted. Neither a wrong length nor a refusal may do that.
    events = []

    def deny(planned_bytes=0, *, additional_bytes=0, refresh=False):
        events.append(additional_bytes)
        raise MemoryError("denied")

    def convert(*_args, **_kwargs):
        raise AssertionError("converted before the workspace was admitted")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(ks_stability.np, "ascontiguousarray", convert)
    monkeypatch.setattr(ks_stability.np, "isfinite", convert)
    monkeypatch.setattr(ks_stability, "_apply_expm_ov_rotation", None)
    for length, error in ((1000, ValueError), (_VECTOR.size, MemoryError)):
        inputs["rotation_vector"] = np.broadcast_to(np.float32(0.1), (length,))
        with pytest.raises(error, match="must hold 10 values|denied"):
            rotate_ks_density(state, **inputs, step_size=0.5)
    (requested,) = events
    assert requested >= 9 * _VECTOR.size + 8 * 16 * state.n_mo**2


def test_empty_rotation_spaces():
    helium = _Case(["He"], [[0.0, 0.0, 0.0]])
    for functional in ("lda", "cam-b3lyp"):
        state = helium.rks(functional)
        results = analyze_rks_stability(state, helium.integrals, **helium.inputs())
        assert all(
            r.status == "stable" and r.min_eigenvalue == math.inf for r in results.values()
        )
    hydrogen = _Case(["H"], [[0.0, 0.0, 0.0]], "def2-svp", spin=1)
    one_spin = analyze_uks_stability(
        hydrogen.uks("lda"), hydrogen.integrals, **hydrogen.inputs()
    )
    assert one_spin.status == "stable" and one_spin.lowest_eigenvalues.size > 0

    # A spin without electrons or without virtual orbitals keeps its density.
    state = hydrogen.uks("lda")
    vector = np.ones(state.n_mo - 1)
    alpha, beta = rotate_ks_density(
        state, vector, stability_channel="uks_internal", step_size=0.2
    )
    frame = _rotate(state.mo_coefficients_alpha, 1, vector[None], 0.2)
    np.testing.assert_allclose(alpha, frame @ frame.T, rtol=0.0, atol=1e-13)
    assert not beta.any()
    full = helium.rks("lda")
    for channel in ("rks_internal_singlet", "rks_to_uks_triplet"):
        start = rotate_ks_density(full, np.empty(0), stability_channel=channel, step_size=0.2)
        np.testing.assert_allclose(
            np.reshape(start, (-1, 1, 1)).sum(axis=0), full.density_matrix, rtol=0.0, atol=1e-14
        )
