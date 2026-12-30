"""Deterministic tests for molecular Becke grids, XC functionals, and RI-RKS/UKS."""

from __future__ import annotations

import math
import tracemalloc
import warnings
import weakref
from dataclasses import replace
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.qc import _dispatch, mol_grids, mol_ks
from mlx_atomistic.qc._gto_kernels import compute_overlap_matrix
from mlx_atomistic.qc.basis import default_aux_basis, load_basis
from mlx_atomistic.qc.embedding import PointChargeField, nuclear_mm_repulsion_energy
from mlx_atomistic.qc.integrals import build_ri_integrals, compute_eri_2c, compute_eri_3c
from mlx_atomistic.qc.mol_grids import (
    GridAOCache,
    MolecularGrid,
    build_molecular_grid,
    eval_ao_on_grid,
    prepare_grid_ao_cache,
    spherical_quadrature_rule,
)
from mlx_atomistic.qc.mol_ks import (
    RKSConfig,
    UKSConfig,
    UKSResult,
    build_lr_exchange_matrix,
    build_ri_b_lr_tensor,
    compute_eri_2c_lr,
    compute_eri_3c_lr,
    run_ri_rks,
    run_ri_uks,
    run_rks,
    run_uks,
)
from mlx_atomistic.qc.mol_xc import (
    FunctionalSpec,
    build_vxc_matrix,
    build_vxc_matrix_uks,
    eval_xc_rks,
    eval_xc_uks,
    resolve_functional,
    resolve_grid_backend,
)
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.rhf import RHFConfig, run_ri_rhf
from mlx_atomistic.qc.uhf import UHFConfig, run_ri_uhf

ALL_FUNCTIONALS = ("lda", "pbe", "blyp", "pbe0", "b3lyp", "cam-b3lyp")


def _h2_molecule() -> MolecularSystem:
    return MolecularSystem.from_positions(
        ["H", "H"],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]],
        unit="bohr",
    )


def _he_atom() -> MolecularSystem:
    return MolecularSystem.from_positions(["He"], [[0.0, 0.0, 0.0]], unit="bohr")


def _h2o_molecule() -> MolecularSystem:
    return MolecularSystem.from_positions(
        ["O", "H", "H"],
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.430428, 1.107157],
            [0.0, -1.430428, 1.107157],
        ],
        unit="bohr",
    )


def _h_atom() -> MolecularSystem:
    return MolecularSystem.from_positions(["H"], [[0.0, 0.0, 0.0]], spin=1, unit="bohr")


def _li_atom() -> MolecularSystem:
    return MolecularSystem.from_positions(["Li"], [[0.0, 0.0, 0.0]], spin=1, unit="bohr")


@pytest.fixture(scope="module")
def h2o_medium_grid() -> MolecularGrid:
    return build_molecular_grid(_h2o_molecule(), level="medium")


@pytest.fixture(scope="module")
def h2o_coarse_grid() -> MolecularGrid:
    return build_molecular_grid(_h2o_molecule(), level="coarse")


@pytest.fixture(scope="module")
def h2o_fd_grid_and_cache() -> tuple[MolecularGrid, GridAOCache]:
    mol = _h2o_molecule()
    basis = load_basis(mol, "sto-3g")
    grid = build_molecular_grid(mol, level="coarse", n_radial=12, angular_degree=7)
    cache = prepare_grid_ao_cache(basis, grid, deriv=1)
    return grid, cache


def _exact_sphere_monomial_integral(a: int, b: int, c: int) -> float:
    """Return exact integral of x^a y^b z^c over the unit sphere."""

    if (a % 2) or (b % 2) or (c % 2):
        return 0.0
    return (
        2.0
        * math.gamma(0.5 * (a + 1))
        * math.gamma(0.5 * (b + 1))
        * math.gamma(0.5 * (c + 1))
        / math.gamma(0.5 * (a + b + c + 3))
    )


def test_spherical_quadrature_exactness_and_normalization() -> None:
    """Verify unit-sphere normalization and exact polynomial integration up to degree L."""

    for degree in (5, 11, 17, 23):
        xyz, weights = spherical_quadrature_rule(degree)
        assert xyz.flags.writeable is False
        assert weights.flags.writeable is False
        assert np.all(weights > 0.0)
        assert np.allclose(np.sum(xyz * xyz, axis=1), 1.0, atol=1e-15, rtol=0.0)
        assert abs(float(np.sum(weights)) - 4.0 * math.pi) < 1e-14

        for total in range(degree + 1):
            for a in range(total + 1):
                for b in range(total - a + 1):
                    c = total - a - b
                    vals = (xyz[:, 0] ** a) * (xyz[:, 1] ** b) * (xyz[:, 2] ** c)
                    num = float(np.dot(weights, vals))
                    exact = _exact_sphere_monomial_integral(a, b, c)
                    assert abs(num - exact) < 1e-13, (
                        f"degree={degree}, ({a},{b},{c}): num={num}, exact={exact}"
                    )


def test_eval_ao_on_grid_overlap_and_electron_integration(
    h2o_medium_grid: MolecularGrid,
) -> None:
    """Verify AO numerical overlap parity (< 1e-6) and medium/fine electron counts."""

    mol = _h2o_molecule()
    assert h2o_medium_grid.coords_bohr.flags.writeable is False
    assert h2o_medium_grid.weights.flags.writeable is False
    assert h2o_medium_grid.atom_indices.flags.writeable is False
    assert np.all(h2o_medium_grid.weights >= 1e-18)

    for spherical in (True, False):
        basis = load_basis(mol, "def2-svp", spherical=spherical)
        s_exact = compute_overlap_matrix(basis)
        chi = eval_ao_on_grid(basis, h2o_medium_grid.coords_bohr, deriv=0)
        assert chi.shape == (h2o_medium_grid.n_grid, basis.n_ao)
        s_num = (chi * h2o_medium_grid.weights[:, None]).T @ chi
        assert float(np.max(np.abs(s_num - s_exact))) < 1e-6

    basis_sph = load_basis(mol, "def2-svp", spherical=True)
    rhf = run_ri_rhf(mol, basis_sph, config=RHFConfig(backend="cpu"))
    density = rhf.density_matrix

    chi_med = eval_ao_on_grid(basis_sph, h2o_medium_grid.coords_bohr, deriv=0)
    rho_med = np.einsum("gi,ij,gj->g", chi_med, density, chi_med)
    assert abs(float(np.dot(h2o_medium_grid.weights, rho_med)) - 10.0) < 1e-5

    fine_grid = build_molecular_grid(mol, level="fine")
    chi_fine = eval_ao_on_grid(basis_sph, fine_grid.coords_bohr, deriv=0)
    rho_fine = np.einsum("gi,ij,gj->g", chi_fine, density, chi_fine)
    assert abs(float(np.dot(fine_grid.weights, rho_fine)) - 10.0) < 1e-7


def test_eval_ao_on_grid_gradient_finite_difference_parity() -> None:
    """Verify deriv=1 AO spatial gradients match central finite differences to < 1e-9."""

    mol = _h2o_molecule()
    pts = np.array(
        [
            [0.15, -0.42, 0.71],
            [-0.31, 1.12, 0.88],
            [0.77, 0.19, -0.53],
            [-0.64, -0.95, 0.35],
        ],
        dtype=np.float64,
    )
    step = 1e-6

    for spherical in (True, False):
        basis = load_basis(mol, "def2-svp", spherical=spherical)
        ao1 = eval_ao_on_grid(basis, pts, deriv=1)
        ao0 = eval_ao_on_grid(basis, pts, deriv=0)
        assert ao1.shape == (4, pts.shape[0], basis.n_ao)
        assert np.array_equal(ao1[0], ao0)
        for axis in range(3):
            shift = np.zeros((1, 3), dtype=np.float64)
            shift[0, axis] = step
            fd = (
                eval_ao_on_grid(basis, pts + shift, deriv=0)
                - eval_ao_on_grid(basis, pts - shift, deriv=0)
            ) / (2.0 * step)
            assert float(np.max(np.abs(ao1[axis + 1] - fd))) < 1e-9


@pytest.mark.parametrize("functional", ALL_FUNCTIONALS)
def test_xc_vxc_matrix_finite_difference_rks_and_uks(
    functional: str,
    h2o_fd_grid_and_cache: tuple[MolecularGrid, GridAOCache],
) -> None:
    """Verify analytic V_xc matches dE_xc/dD central finite differences (< 1e-8 Ha)."""

    grid, ao_cache = h2o_fd_grid_and_cache
    basis = ao_cache.basis
    n_ao = basis.n_ao

    rng = np.random.default_rng(2026)
    raw_a = rng.standard_normal((n_ao, n_ao))
    raw_b = rng.standard_normal((n_ao, n_ao))
    d_rks = 0.08 * (raw_a @ raw_a.T) + 0.18 * np.eye(n_ao)
    p_a = 0.58 * d_rks + 0.04 * (raw_b @ raw_b.T)
    p_b = 0.42 * d_rks + 0.02 * (raw_a @ raw_a.T)

    step = 1e-6

    _, v_rks, _ = build_vxc_matrix(basis, grid, d_rks, functional, ao_cache=ao_cache)
    v_rks_fd = np.zeros_like(v_rks)
    for u in range(n_ao):
        for v in range(u, n_ao):
            pert = np.zeros((n_ao, n_ao), dtype=np.float64)
            if u == v:
                pert[u, u] = 1.0
            else:
                pert[u, v] = 0.5
                pert[v, u] = 0.5
            ep, _, _ = build_vxc_matrix(
                basis, grid, d_rks + step * pert, functional, ao_cache=ao_cache
            )
            em, _, _ = build_vxc_matrix(
                basis, grid, d_rks - step * pert, functional, ao_cache=ao_cache
            )
            val = (ep - em) / (2.0 * step)
            v_rks_fd[u, v] = val
            v_rks_fd[v, u] = val
    assert float(np.max(np.abs(v_rks - v_rks_fd))) < 1e-8

    _, va, vb, _ = build_vxc_matrix_uks(basis, grid, p_a, p_b, functional, ao_cache=ao_cache)
    va_fd = np.zeros_like(va)
    vb_fd = np.zeros_like(vb)
    for u in range(n_ao):
        for v in range(u, n_ao):
            pert = np.zeros((n_ao, n_ao), dtype=np.float64)
            if u == v:
                pert[u, u] = 1.0
            else:
                pert[u, v] = 0.5
                pert[v, u] = 0.5
            ep_a, _, _, _ = build_vxc_matrix_uks(
                basis, grid, p_a + step * pert, p_b, functional, ao_cache=ao_cache
            )
            em_a, _, _, _ = build_vxc_matrix_uks(
                basis, grid, p_a - step * pert, p_b, functional, ao_cache=ao_cache
            )
            val_a = (ep_a - em_a) / (2.0 * step)
            va_fd[u, v] = val_a
            va_fd[v, u] = val_a

            ep_b, _, _, _ = build_vxc_matrix_uks(
                basis, grid, p_a, p_b + step * pert, functional, ao_cache=ao_cache
            )
            em_b, _, _, _ = build_vxc_matrix_uks(
                basis, grid, p_a, p_b - step * pert, functional, ao_cache=ao_cache
            )
            val_b = (ep_b - em_b) / (2.0 * step)
            vb_fd[u, v] = val_b
            vb_fd[v, u] = val_b

    assert float(np.max(np.abs(va - va_fd))) < 1e-8
    assert float(np.max(np.abs(vb - vb_fd))) < 1e-8


def test_xc_streaming_cache_parity_and_boundary_safety(
    h2o_coarse_grid: MolecularGrid,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify streaming AO evaluation matches cached path and zero densities stay finite."""

    mol = _h2o_molecule()
    basis = load_basis(mol, "sto-3g")
    rhf = run_ri_rhf(mol, basis, config=RHFConfig(backend="cpu"))
    density = rhf.density_matrix

    cached = prepare_grid_ao_cache(basis, h2o_coarse_grid, deriv=1, cache_budget_bytes=64 << 20)
    streamed = prepare_grid_ao_cache(basis, h2o_coarse_grid, deriv=1, cache_budget_bytes=0)
    assert cached.is_cached is True
    assert streamed.is_cached is False

    e_c, v_c, ne_c = build_vxc_matrix(basis, h2o_coarse_grid, density, "b3lyp", ao_cache=cached)
    e_s, v_s, ne_s = build_vxc_matrix(basis, h2o_coarse_grid, density, "b3lyp", ao_cache=streamed)
    assert abs(e_c - e_s) < 1e-14
    assert abs(ne_c - ne_s) < 1e-14
    assert float(np.max(np.abs(v_c - v_s))) < 1e-14

    rho_zero = np.array([0.0, 1e-20, 1e-14, 0.25], dtype=np.float64)
    sig_zero = np.array([0.0, 0.0, 1e-24, 0.09], dtype=np.float64)
    for fn in ALL_FUNCTIONALS:
        r_res = eval_xc_rks(fn, rho_zero, sig_zero)
        u_res = eval_xc_uks(
            fn,
            rho_zero,
            np.zeros_like(rho_zero),
            sig_zero,
            np.zeros(4),
            np.zeros(4),
        )
        assert np.all(np.isfinite(r_res.exc))
        assert np.all(np.isfinite(r_res.v_rho))
        assert np.all(np.isfinite(r_res.v_sigma))
        assert np.all(np.isfinite(u_res.exc))
        assert np.all(np.isfinite(u_res.v_rho_a))
        assert np.all(np.isfinite(u_res.v_rho_b))

    assert resolve_grid_backend("cpu") == "cpu"
    monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "cpu")
    with monkeypatch.context() as mp:
        mp.setattr(mx.metal, "is_available", lambda: False)
        assert resolve_grid_backend("mlx_fp32") == "cpu"
    with monkeypatch.context() as mp:
        mp.setattr(mx.metal, "is_available", lambda: True)
        mp.setattr(mx, "get_active_memory", lambda: 0)
        assert resolve_grid_backend("mlx_fp32") == "mlx_fp32"


@pytest.mark.parametrize("functional", ("pbe", "lda", "hf"))
@pytest.mark.parametrize("unrestricted", (False, True), ids=("rks", "uks"))
def test_xc_releases_streamed_ao_before_evaluating_next_batch(
    monkeypatch: pytest.MonkeyPatch, functional: str, unrestricted: bool
) -> None:
    """Only one streamed AO batch is budgeted, including when LDA uses a GGA cache."""

    mol = _h2_molecule()
    basis = load_basis(mol, "sto-3g")
    grid = build_molecular_grid(mol, n_radial=6, angular_degree=7)
    density = np.eye(basis.n_ao)
    chunk = 41
    size = 4 * grid.n_grid * basis.n_ao * 8
    cached = prepare_grid_ao_cache(basis, grid, chunk_size=chunk, cache_budget_bytes=size)
    streamed = prepare_grid_ao_cache(basis, grid, chunk_size=chunk, cache_budget_bytes=size - 1)
    assert cached.is_cached and not streamed.is_cached

    def build(cache: GridAOCache) -> tuple:
        if unrestricted:
            return build_vxc_matrix_uks(
                basis, grid, density / 2, density / 2, functional, ao_cache=cache
            )
        return build_vxc_matrix(basis, grid, density, functional, ao_cache=cache)

    batches: list[weakref.ReferenceType[np.ndarray]] = []

    def track(*args, **kwargs) -> np.ndarray:
        assert not batches or batches[-1]() is None
        block = eval_ao_on_grid(*args, **kwargs)
        batches.append(weakref.ref(block))
        return block

    monkeypatch.setattr(mol_grids, "eval_ao_on_grid", track)
    expected = build(cached)
    assert not batches
    for repeat in (1, 2):
        actual = build(streamed)
        assert len(batches) == repeat * math.ceil(grid.n_grid / chunk)
        for observed, reference in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(observed, reference)


def test_xc_rejects_invalid_ao_cache_type() -> None:
    mol = _h2_molecule()
    basis = load_basis(mol, "sto-3g")
    grid = build_molecular_grid(mol, n_radial=6, angular_degree=7)
    density = np.eye(basis.n_ao)
    with pytest.raises(ValueError, match="ao_cache must be a GridAOCache or None"):
        build_vxc_matrix(basis, grid, density, "pbe", ao_cache="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ao_cache must be a GridAOCache or None"):
        build_vxc_matrix_uks(
            basis, grid, density, density, "pbe", ao_cache="invalid"  # type: ignore[arg-type]
        )


def test_pbe_correlation_potential_is_bounded_at_vanishing_spin_density() -> None:
    """Match libxc as one spin density vanishes and stay consistent with the energy."""

    # Reference: libxc 7.2.1 gga_c_pbe at rho_a = 0.3, |grad rho_a| = 0.6, grad rho_b = 0.
    rho_b = np.array([1e-4, 1e-8, 1e-12, 1e-15, 1e-20, 1e-40, 0.0])
    v_ref = np.array([-0.0851455413, 3.5358929653, 81.8029240040] + [820.4981117874] * 4)
    pbe_c = FunctionalSpec("pbe_c", True, 0.0, 0.0, 0.0, pbe_c_weight=1.0)

    def evaluate(rho_minor: np.ndarray, *, swap: bool = False) -> tuple[np.ndarray, np.ndarray]:
        major = np.full_like(rho_minor, 0.3)
        sig_major = np.full_like(rho_minor, 0.36)
        zeros = np.zeros_like(rho_minor)
        if swap:
            res = eval_xc_uks(pbe_c, rho_minor, major, zeros, zeros, sig_major)
            return res.exc, res.v_rho_a
        res = eval_xc_uks(pbe_c, major, rho_minor, sig_major, zeros, zeros)
        return res.exc, res.v_rho_b

    for swap in (False, True):
        np.testing.assert_allclose(evaluate(rho_b, swap=swap)[1], v_ref, rtol=1e-8)

    above_floor = np.array([1e-8, 1e-10, 1e-12, 1e-14])
    step = 3e-2 * above_floor
    slope = (evaluate(above_floor + step)[0] - evaluate(above_floor - step)[0]) / (2.0 * step)
    np.testing.assert_allclose(evaluate(above_floor)[1], slope, rtol=2e-4)


@pytest.mark.parametrize(("functional", "distance"), [("pbe", 16.0), ("pbe0", 15.75)])
def test_separated_radical_and_closed_shell_atom_energy_is_additive(
    functional: str, distance: float
) -> None:
    """Verify H + He far apart does not converge to a wrong charge-transfer state."""

    config = UKSConfig(backend="cpu")

    def solve(symbols: list[str], positions: list[list[float]], spin: int):
        mol = MolecularSystem.from_positions(symbols, positions, unit="bohr", spin=spin)
        return run_ri_uks(
            mol, "def2-svp", functional=functional, grid_level="coarse", config=config
        )

    hydrogen = solve(["H"], [[0.0, 0.0, 0.0]], 1)
    helium = solve(["He"], [[0.0, 0.0, 0.0]], 0)
    pair = solve(["H", "He"], [[0.0, 0.0, 0.0], [0.0, 0.0, distance]], 1)

    assert pair.converged is True
    assert abs(pair.total_energy - hydrogen.total_energy - helium.total_energy) < 1e-4
    assert float(np.max(np.abs(pair.vxc_matrix_beta))) < 1e4


def _uks_on_axis(
    symbols: list[str], z_bohr: list[float], spin: int, functional: str, **options
) -> tuple[UKSResult, list[UKSResult], list[str]]:
    """Call `_uks_stages` for atoms on the z axis."""

    return _uks_stages(symbols, [[0.0, 0.0, z] for z in z_bohr], spin, functional, **options)


def _uks_stages(
    symbols: list[str],
    positions: list[list[float]],
    spin: int,
    functional: str,
    *,
    charge: int = 0,
    initial_density: tuple[np.ndarray, np.ndarray] | None = None,
    config: UKSConfig | None = None,
) -> tuple[UKSResult, list[UKSResult], list[str]]:
    """Run CPU UKS and return the result, every SCF stage, and the warnings."""

    mol = MolecularSystem.from_positions(
        symbols, positions, unit="bohr", spin=spin, charge=charge
    )
    basis = load_basis(mol, "def2-svp")
    stages: list[UKSResult] = []
    run_stage = mol_ks._run_uks_scf

    def record_stage(*args, **kwargs):
        state = run_stage(*args, **kwargs)
        stages.append(state[0])
        return state

    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        patch.setattr(mol_ks, "_run_uks_scf", record_stage)
        result = run_uks(
            build_ri_integrals(mol, basis, eri_backend="cpu"),
            basis,
            build_molecular_grid(mol, level="coarse"),
            spin=spin,
            functional=functional,
            config=UKSConfig(backend="cpu") if config is None else config,
            initial_density=initial_density,
        )
    return result, stages, [str(w.message) for w in caught if w.category is RuntimeWarning]


@pytest.mark.parametrize("functional", ["pbe", "pbe0"])
@pytest.mark.parametrize(
    ("atom", "spin", "distance"), [("N", 3, 16.0), ("O", 2, 16.0), ("F", 1, 16.0), ("F", 1, 10.0)]
)
def test_uks_leaves_wrong_charge_transfer_states(
    atom: str, spin: int, distance: float, functional: str
) -> None:
    """Verify atom + He ends at the fragment sum. The first SCF alone is often 0.8 Ha higher."""

    fragments = (
        _uks_on_axis([atom], [0.0], spin, functional)[0].total_energy
        + _uks_on_axis(["He"], [0.0], 0, functional)[0].total_energy
    )
    pair, stages, messages = _uks_on_axis([atom, "He"], [0.0, distance], spin, functional)
    # Rounding decides whether the first SCF ends in the wrong state, so only the result is fixed.
    assert pair.converged is True
    assert abs(pair.total_energy - fragments) < 1e-4
    assert pair.iterations == sum(stage.iterations for stage in stages)
    assert messages == []


def test_uks_reports_unresolved_charge_transfer_and_keeps_a_chosen_state() -> None:
    """Flag He+ Ne, where the hole belongs on Ne, but keep a state the caller starts from."""

    fragments = (
        _uks_on_axis(["He"], [0.0], 0, "pbe")[0].total_energy
        + _uks_on_axis(["Ne"], [0.0], 1, "pbe", charge=1)[0].total_energy
    )
    pair, stages, messages = _uks_on_axis(["He", "Ne"], [0.0, 12.0], 1, "pbe", charge=1)
    assert stages[0].converged is True
    assert stages[0].total_energy - fragments > 0.1
    assert pair.converged is False
    assert pair.charge_transfer_suspected is True
    assert len(messages) == 1
    assert "reported as not converged" in messages[0]

    chosen, chosen_stages, chosen_messages = _uks_on_axis(
        ["He", "Ne"],
        [0.0, 12.0],
        1,
        "pbe",
        charge=1,
        initial_density=(stages[0].density_matrix_alpha, stages[0].density_matrix_beta),
    )
    assert chosen.converged is True
    assert chosen.charge_transfer_suspected is False
    assert len(chosen_stages) == 1
    assert abs(chosen.total_energy - stages[0].total_energy) < 1e-8
    assert len(chosen_messages) == 1
    assert "kept the state reached from initial_density" in chosen_messages[0]


def test_uks_does_not_accept_a_repeat_above_an_unconverged_state() -> None:
    """Verify stretched BO, where the repeated SCF settles 84 mHa above the first one."""

    result, stages, _ = _uks_on_axis(["B", "O"], [0.0, 7.296], 1, "pbe0")
    assert result.total_energy < -99.48
    assert result.total_energy <= stages[0].total_energy + 1e-6


@pytest.mark.parametrize(
    ("converges", "shift", "expected", "warns"),
    [
        ((False, True), 0.05, False, False),
        ((False, True), 0.0, True, False),
        ((True, False), -0.05, True, True),
        ((True, False), 0.05, True, False),
    ],
)
def test_uks_compares_a_repeat_with_the_first_energy(
    converges: tuple[bool, bool],
    shift: float,
    expected: bool,
    warns: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify which state is returned, and the warning, for set energies and flags."""

    real = mol_ks._run_uks_scf
    runs: list[UKSResult] = []

    def staged(*args, **kwargs) -> tuple[UKSResult, float | None]:
        stage, moved = real(*args, **kwargs)
        if len(runs) != 1:
            is_repeat = len(runs) == 2
            stage = replace(
                stage,
                converged=converges[is_repeat],
                spin_contamination=1.0,
                total_energy=-3.0 + shift * is_repeat,
            )
        runs.append(stage)
        return stage, moved

    monkeypatch.setattr(mol_ks, "_run_uks_scf", staged)
    result, _, messages = _uks_on_axis(["H", "He"], [0.0, 6.0], 1, "pbe0")
    assert len(runs) == 3
    assert result.converged is expected
    assert result.total_energy == -3.0
    assert len(messages) == int(warns)
    assert all("did not settle there" in message for message in messages)


@pytest.mark.parametrize("functional", ["pbe", "pbe0"])
@pytest.mark.parametrize(
    ("symbols", "z_bohr", "spin", "charge"),
    [
        (["O", "O"], [0.0, 2.282], 2, 0),
        (["O", "H"], [0.0, 1.834], 1, 0),
        (["O", "O"], [0.0, 2.55], 1, -1),
        (["He", "He"], [0.0, 2.04], 1, 1),
        (["Li", "F"], [0.0, 8.0], 2, 0),
        (["H"], [0.0], 1, 0),
    ],
)
def test_uks_does_not_repeat_the_scf_for_correct_states(
    symbols: list[str], z_bohr: list[float], spin: int, charge: int, functional: str
) -> None:
    """Verify molecules, ions and neutral fragments run one SCF without a warning."""

    result, stages, messages = _uks_on_axis(symbols, z_bohr, spin, functional, charge=charge)
    assert result.converged is True
    assert len(stages) == 1
    assert messages == []


@pytest.mark.parametrize(
    ("functional", "max_iterations", "converges", "contamination"),
    [("pbe", 100, False, 0.0), ("pbe0", 100, True, 1.0), ("pbe0", 20, False, 1.0)],
)
def test_uks_repeats_the_scf_for_failed_runs_and_wrong_fragment_spin(
    functional: str, max_iterations: int, converges: bool, contamination: float
) -> None:
    """Verify CH3 + H2, which stalls with PBE and gives CH3 beside triplet H2 with PBE0."""

    methyl = [[0.0, 0.0, 0.0], [2.04, 0.0, 0.0], [-1.02, 1.7667, 0.0], [-1.02, -1.7667, 0.0]]
    hydrogen = [[0.0, 0.0, 18.0], [0.0, 0.0, 19.4]]
    fragments = (
        _uks_stages(["C", "H", "H", "H"], methyl, 1, functional)[0].total_energy
        + _uks_stages(["H", "H"], hydrogen, 0, functional)[0].total_energy
    )
    pair, stages, messages = _uks_stages(
        ["C", "H", "H", "H", "H", "H"],
        methyl + hydrogen,
        1,
        functional,
        config=UKSConfig(backend="cpu", max_iterations=max_iterations),
    )
    assert stages[0].converged is converges
    assert stages[0].total_energy - fragments > 0.3
    if contamination:
        assert abs(stages[0].spin_contamination - contamination) < 0.1
    assert len(stages) == 3
    assert pair.converged is True
    assert pair.charge_transfer_suspected is False
    assert abs(pair.total_energy - fragments) < 1e-4
    assert pair.iterations == sum(stage.iterations for stage in stages)
    assert messages == []


def test_uks_keeps_a_broken_symmetry_state_and_a_callers_start() -> None:
    """Verify a repeated SCF that finds nothing better does not change the result."""

    mixed = UKSConfig(backend="cpu", mix_homo_lumo=True)
    result, stages, messages = _uks_on_axis(["H", "H"], [0.0, 6.0], 0, "pbe0", config=mixed)
    assert len(stages) == 3
    assert result.converged is True and result.spin_contamination > 0.9
    assert messages == []
    assert result == replace(stages[0], iterations=sum(stage.iterations for stage in stages))

    # A start from the caller is never repeated.
    start = (result.density_matrix_alpha, result.density_matrix_beta)
    for config in (None, UKSConfig(backend="cpu", max_iterations=2)):
        kept, stages, messages = _uks_on_axis(
            ["H", "H"], [0.0, 6.4], 0, "pbe0", initial_density=start, config=config
        )
        assert len(stages) == 1
        assert kept.converged is (config is None) and kept.spin_contamination > 0.9
        assert messages == []


def test_uks_finishes_a_run_that_ends_just_before_convergence() -> None:
    """Verify a state with the right energy is accepted although it is not lower."""

    def solve(max_iterations: int) -> tuple[UKSResult, list[UKSResult], list[str]]:
        config = UKSConfig(backend="cpu", max_iterations=max_iterations)
        return _uks_on_axis(["O", "H"], [0.0, 1.834], 1, "pbe", config=config)

    full, _, _ = solve(100)
    result, stages, messages = solve(full.iterations - 1)
    assert [stage.converged for stage in stages] == [False, True, True]
    assert abs(stages[0].total_energy - full.total_energy) < 1e-7
    assert result.converged is True and result.charge_transfer_suspected is False
    assert abs(result.total_energy - full.total_energy) < 1e-9
    assert messages == []

    result, stages, messages = solve(2)
    assert len(stages) == 3
    assert result.converged is False and result.charge_transfer_suspected is False
    assert messages == []
    assert result == replace(stages[0], iterations=sum(stage.iterations for stage in stages))


@pytest.mark.parametrize(
    ("functional", "density_floor", "distance"), [("pbe", 1e-4, 16.0), ("blyp", 1e-15, 1.8)]
)
def test_uks_does_not_test_other_functionals_or_coarse_floors(
    functional: str, density_floor: float, distance: float
) -> None:
    """Verify an unconverged run is not repeated where the test does not apply."""

    config = UKSConfig(backend="cpu", density_floor=density_floor, max_iterations=2)
    result, stages, messages = _uks_on_axis(
        ["N", "He"], [0.0, distance], 3, functional, config=config
    )
    assert result.converged is False
    assert len(stages) == 1
    assert messages == []


@pytest.mark.parametrize("level_shift", [0.0, 0.3])
def test_uks_potential_matches_the_returned_density(
    level_shift: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify H + Ne, where the PBE0 potential keeps moving after the usual criteria are met."""

    mol = MolecularSystem.from_positions(
        ["H", "Ne"], [[0.0, 0.0, 0.0], [0.0, 0.0, 11.0]], unit="bohr", spin=1
    )
    basis = load_basis(mol, "def2-svp")
    ints = build_ri_integrals(mol, basis, eri_backend="cpu")
    grid = build_molecular_grid(mol, level="coarse")

    def solve(
        start: tuple[np.ndarray, np.ndarray] | None, grad_tol: float = 1e-8
    ) -> tuple[UKSResult, float]:
        config = UKSConfig(
            backend="cpu", level_shift=level_shift, max_iterations=200, grad_tol=grad_tol
        )
        result = run_uks(
            ints, basis, grid, spin=1, functional="pbe0", config=config, initial_density=start
        )
        densities = (result.density_matrix_alpha, result.density_matrix_beta)
        _, v_a, v_b, _ = build_vxc_matrix_uks(basis, grid, *densities, "pbe0")
        assert result.converged is True
        return result, max(
            float(np.max(np.abs(v_a - result.vxc_matrix_alpha))),
            float(np.max(np.abs(v_b - result.vxc_matrix_beta))),
        )

    reference, mismatch = solve(None)
    assert mismatch <= 1e-7
    # The returned orbitals keep the density of the potential, whatever the threshold.
    assert solve(None, grad_tol=1e-6)[1] <= 1e-7

    # A start that meets every other criterion at the first iteration must settle as well.
    with monkeypatch.context() as patch:
        patch.setattr(mol_ks, "_VXC_CONSISTENCY_TOL_HA", math.inf)
        unsettled, _ = solve(None)
    settled, mismatch = solve((unsettled.density_matrix_alpha, unsettled.density_matrix_beta))
    assert settled.iterations > 1
    assert mismatch <= 1e-7
    # Without the test of the potential, the energies of empty orbitals are still far off.
    shift = np.abs(unsettled.mo_energies_beta - reference.mo_energies_beta)
    assert float(np.max(shift)) > 1e-4
    np.testing.assert_allclose(
        settled.mo_energies_beta, reference.mo_energies_beta, rtol=0.0, atol=1e-5
    )


def test_range_separated_ri_b_lr_limits_and_monotonicity() -> None:
    """Verify B_lr(omega) exact full-range limit (< 1e-10 Ha) and monotonic decay."""

    mol = _h2_molecule()
    orb = load_basis(mol, "def2-svp")
    aux = load_basis(mol, default_aux_basis("def2-svp", role="jkfit"))
    integrals = build_ri_integrals(mol, orb, aux_basis=aux)
    rhf = run_ri_rhf(mol, orb, aux_basis=aux, config=RHFConfig(backend="cpu"))
    density = rhf.density_matrix

    k_full = build_lr_exchange_matrix(integrals.b_tensor, density)
    e_k_full = 0.5 * float(np.sum(density * k_full))

    b_lr_1e6 = build_ri_b_lr_tensor(orb, aux, 1e6)
    k_lr_1e6 = build_lr_exchange_matrix(b_lr_1e6, density)
    e_k_1e6 = 0.5 * float(np.sum(density * k_lr_1e6))
    assert float(np.max(np.abs(k_lr_1e6 - k_full))) < 1e-10
    assert abs(e_k_1e6 - e_k_full) < 1e-10

    energies: list[float] = []
    for omega in (10.0, 0.33, 0.05, 0.0):
        b_lr = build_ri_b_lr_tensor(orb, aux, omega)
        k_lr = build_lr_exchange_matrix(b_lr, density)
        energies.append(0.5 * float(np.sum(density * k_lr)))

    assert energies[0] < e_k_full
    assert energies[0] > energies[1] > energies[2] > energies[3]
    assert energies[3] == 0.0

    aux_cart = load_basis(mol, "sto-3g", spherical=False)
    j2_full_c = compute_eri_2c(aux_cart)
    j2_lr_c = compute_eri_2c_lr(aux_cart, 1e8)
    e3_full_c = compute_eri_3c(orb, aux_cart)
    e3_lr_c = compute_eri_3c_lr(orb, aux_cart, 1e8)
    assert float(np.max(np.abs(j2_lr_c - j2_full_c))) < 1e-12
    assert float(np.max(np.abs(e3_lr_c - e3_full_c))) < 1e-12


def test_pure_hf_limit_matches_rhf_and_uhf(h2o_coarse_grid: MolecularGrid) -> None:
    """Verify FunctionalSpec with hf_exchange_alpha=1.0 and zero XC matches RI-RHF and RI-UHF."""

    hf_spec = FunctionalSpec(
        name="exact-hf",
        is_gga=False,
        hf_exchange_alpha=1.0,
        lr_exchange_beta=0.0,
        range_sep_omega_bohr_inv=0.0,
    )
    h2o = _h2o_molecule()
    rhf = run_ri_rhf(h2o, "sto-3g", config=RHFConfig(backend="cpu"))
    rks_hf = run_ri_rks(
        h2o,
        "sto-3g",
        functional=hf_spec,
        grid=h2o_coarse_grid,
        config=RKSConfig(backend="cpu"),
    )
    assert rks_hf.converged
    assert rks_hf.xc_energy == 0.0
    assert abs(rks_hf.total_energy - rhf.total_energy) < 1e-10
    assert float(np.max(np.abs(rks_hf.density_matrix - rhf.density_matrix))) < 1e-9

    li = _li_atom()
    uhf = run_ri_uhf(li, "def2-svp", config=UHFConfig(backend="cpu"))
    uks_hf = run_ri_uks(
        li,
        "def2-svp",
        functional=hf_spec,
        grid_level="coarse",
        config=UKSConfig(backend="cpu"),
    )
    assert uks_hf.converged
    assert uks_hf.xc_energy == 0.0
    assert abs(uks_hf.total_energy - uhf.total_energy) < 1e-10
    assert abs(uks_hf.s_squared - uhf.s_squared) < 1e-10


def test_closed_shell_rks_and_spin_zero_uks_parity(
    h2o_coarse_grid: MolecularGrid,
    h2o_medium_grid: MolecularGrid,
) -> None:
    """Verify H2, He, and H2O convergence across functionals and RKS/UKS(spin=0) parity."""

    h2 = _h2_molecule()
    h2_grid = build_molecular_grid(h2, level="medium")
    he = _he_atom()
    he_grid = build_molecular_grid(he, level="medium")

    r_he = run_ri_rks(
        he,
        "def2-svp",
        functional="pbe",
        grid=he_grid,
        config=RKSConfig(backend="cpu"),
    )
    assert r_he.converged
    assert r_he.max_diis_error < 1e-8
    assert abs(r_he.integrated_electrons - 2.0) < 1e-5
    assert -2.95 < r_he.total_energy < -2.80

    orb_h2 = load_basis(h2, "def2-svp")
    aux_h2 = load_basis(h2, default_aux_basis("def2-svp", role="jkfit"))
    ints_h2 = build_ri_integrals(h2, orb_h2, aux_basis=aux_h2)
    b_lr_h2 = build_ri_b_lr_tensor(orb_h2, aux_h2, 0.33)
    for fn in ("lda", "pbe", "pbe0", "b3lyp", "cam-b3lyp"):
        r_h2 = run_rks(
            ints_h2,
            orb_h2,
            h2_grid,
            functional=fn,
            b_tensor_lr=b_lr_h2 if fn == "cam-b3lyp" else None,
            config=RKSConfig(backend="cpu"),
        )
        assert r_h2.converged
        assert r_h2.max_diis_error < 1e-8
        assert abs(r_h2.integrated_electrons - 2.0) < 1e-5
        assert r_h2.functional == resolve_functional(fn).name

    h2o = _h2o_molecule()
    orb_sto3g = load_basis(h2o, "sto-3g")
    aux_sto3g = load_basis(h2o, default_aux_basis("sto-3g", role="jkfit"))
    ints_sto3g = build_ri_integrals(h2o, orb_sto3g, aux_basis=aux_sto3g)
    b_lr_cam = build_ri_b_lr_tensor(orb_sto3g, aux_sto3g, 0.33)

    for fn in ALL_FUNCTIONALS:
        b_lr = b_lr_cam if fn == "cam-b3lyp" else None
        r_res = run_rks(
            ints_sto3g,
            orb_sto3g,
            h2o_coarse_grid,
            functional=fn,
            b_tensor_lr=b_lr,
            config=RKSConfig(backend="cpu"),
        )
        u_res = run_uks(
            ints_sto3g,
            orb_sto3g,
            h2o_coarse_grid,
            spin=0,
            functional=fn,
            b_tensor_lr=b_lr,
            config=UKSConfig(backend="cpu"),
        )
        assert r_res.converged and u_res.converged
        assert r_res.max_diis_error < 1e-8
        assert u_res.max_diis_error < 1e-8
        assert abs(r_res.total_energy - u_res.total_energy) < 1e-9
        assert abs(r_res.xc_energy - u_res.xc_energy) < 1e-9
        assert abs(u_res.s_squared) < 1e-10
        assert r_res == r_res
        assert u_res == u_res

    r_h2o_svp = run_ri_rks(
        h2o,
        "def2-svp",
        functional="cam-b3lyp",
        grid=h2o_medium_grid,
        config=RKSConfig(backend="cpu"),
    )
    assert r_h2o_svp.converged
    assert r_h2o_svp.max_diis_error < 1e-8
    assert abs(r_h2o_svp.integrated_electrons - 10.0) < 1e-5
    assert -76.40 < r_h2o_svp.total_energy < -76.25

    # Verify converged-density restart exercises density-based K and K_lr in 1 step.
    r_cam_sto = run_rks(
        ints_sto3g,
        orb_sto3g,
        h2o_coarse_grid,
        functional="cam-b3lyp",
        b_tensor_lr=b_lr_cam,
        config=RKSConfig(backend="cpu"),
    )
    r_cam_restart = run_rks(
        ints_sto3g,
        orb_sto3g,
        h2o_coarse_grid,
        functional="cam-b3lyp",
        b_tensor_lr=b_lr_cam,
        config=RKSConfig(backend="cpu"),
        initial_density=r_cam_sto.density_matrix,
    )
    assert r_cam_restart.converged
    assert r_cam_restart.iterations == 1
    assert abs(r_cam_restart.total_energy - r_cam_sto.total_energy) < 1e-11

    u_cam_restart = run_uks(
        ints_sto3g,
        orb_sto3g,
        h2o_coarse_grid,
        spin=0,
        functional="cam-b3lyp",
        b_tensor_lr=b_lr_cam,
        config=UKSConfig(backend="cpu"),
        initial_density=(0.5 * r_cam_sto.density_matrix, 0.5 * r_cam_sto.density_matrix),
    )
    assert u_cam_restart.converged
    assert u_cam_restart.iterations == 1
    assert abs(u_cam_restart.total_energy - r_cam_sto.total_energy) < 1e-11


def test_open_shell_uks_and_qmmm_point_charge_embedding(
    h2o_coarse_grid: MolecularGrid,
) -> None:
    """Verify open-shell H and Li UKS convergence, electron integration, and PointChargeField."""

    h_atom = _h_atom()
    li_atom = _li_atom()
    h_grid = build_molecular_grid(h_atom, level="medium")
    li_grid = build_molecular_grid(li_atom, level="medium")

    u_h = run_ri_uks(
        h_atom,
        "def2-svp",
        functional="pbe",
        grid=h_grid,
        config=UKSConfig(backend="cpu"),
    )
    assert u_h.converged
    assert u_h.max_diis_error < 1e-8
    assert abs(u_h.integrated_electrons - 1.0) < 1e-5
    assert abs(u_h.s_squared - 0.75) < 1e-10
    assert -0.52 < u_h.total_energy < -0.47

    u_li = run_ri_uks(
        li_atom,
        "def2-svp",
        functional="b3lyp",
        grid=li_grid,
        config=UKSConfig(backend="cpu"),
    )
    assert u_li.converged
    assert u_li.max_diis_error < 1e-8
    assert abs(u_li.integrated_electrons - 3.0) < 1e-5
    assert abs(u_li.s_squared - 0.75) < 1e-4
    assert -7.52 < u_li.total_energy < -7.40

    pc_with_nuc = PointChargeField.from_positions(
        [[0.0, 0.0, 5.5], [2.5, -1.5, 4.0]],
        [0.45, -0.30],
        unit="bohr",
        include_nuc_mm=True,
    )
    pc_no_nuc = PointChargeField.from_positions(
        [[0.0, 0.0, 5.5], [2.5, -1.5, 4.0]],
        [0.45, -0.30],
        unit="bohr",
        include_nuc_mm=False,
    )

    h2o = _h2o_molecule()
    r_vac = run_ri_rks(
        h2o,
        "sto-3g",
        functional="b3lyp",
        grid=h2o_coarse_grid,
        config=RKSConfig(backend="cpu"),
    )
    r_emb = run_ri_rks(
        h2o,
        "sto-3g",
        functional="b3lyp",
        grid=h2o_coarse_grid,
        point_charges=pc_with_nuc,
        config=RKSConfig(backend="cpu"),
    )
    r_emb_no_nuc = run_ri_rks(
        h2o,
        "sto-3g",
        functional="b3lyp",
        grid=h2o_coarse_grid,
        point_charges=pc_no_nuc,
        config=RKSConfig(backend="cpu"),
    )
    e_nuc_mm = nuclear_mm_repulsion_energy(h2o, pc_with_nuc)
    assert r_emb.converged and r_emb_no_nuc.converged
    assert abs((r_emb.total_energy - r_emb_no_nuc.total_energy) - e_nuc_mm) < 1e-11
    assert abs(r_emb.electronic_energy - r_emb_no_nuc.electronic_energy) < 1e-11
    assert abs(r_emb.total_energy - r_vac.total_energy) > 1e-4
    assert r_emb.electronic_embedding_fingerprint != r_vac.electronic_embedding_fingerprint
    assert r_emb.electronic_embedding_fingerprint == r_emb_no_nuc.electronic_embedding_fingerprint
    assert r_emb.geometry_fingerprint == r_vac.geometry_fingerprint
    assert r_emb.core_hamiltonian_fingerprint != r_vac.core_hamiltonian_fingerprint

    u_li_emb = run_ri_uks(
        li_atom,
        "def2-svp",
        functional="b3lyp",
        grid=li_grid,
        point_charges=pc_with_nuc,
        config=UKSConfig(backend="cpu"),
    )
    assert u_li_emb.converged
    assert abs(u_li_emb.total_energy - u_li.total_energy) > 1e-4
    assert u_li_emb.electronic_embedding_fingerprint != u_li.electronic_embedding_fingerprint


def test_eval_ao_on_grid_gradients_stay_within_scratch_cap() -> None:
    """One AO evaluation fits the scratch cap, and streaming keeps no reference to it."""

    waters = [
        [x, y + 6.0 * i, z]
        for i in range(4)
        for x, y, z in ([0.0, 0.0, 0.0], [0.0, 1.43, 1.11], [0.0, -1.43, 1.11])
    ]
    mol = MolecularSystem.from_positions(["O", "H", "H"] * 4, waters, unit="bohr")
    basis = load_basis(mol, "def2-svp")
    n_pts = mol_grids._chunk_size_for_ao(basis.n_ao, deriv=1, max_chunk=1 << 30)
    coords = np.random.default_rng(4).uniform(-6.0, 6.0, size=(n_pts, 3))

    tracemalloc.start()
    try:
        ao = eval_ao_on_grid(basis, coords, deriv=1)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert ao.shape == (4, n_pts, basis.n_ao)
    assert ao.flags.c_contiguous
    assert peak <= mol_grids._GRID_SCRATCH_CAP_BYTES
    np.testing.assert_array_equal(ao[0], eval_ao_on_grid(basis, coords, deriv=0))

    grid = build_molecular_grid(_h2o_molecule(), level="coarse", n_radial=12, angular_degree=7)
    cache = prepare_grid_ao_cache(
        load_basis(_h2o_molecule(), "sto-3g"), grid, chunk_size=64, cache_budget_bytes=0
    )
    batches = cache.iter_batches()
    _, batch = next(batches)
    released = weakref.ref(batch)
    del batch
    assert released() is None


def test_validation_guards_for_grids_xc_and_ks(h2o_coarse_grid: MolecularGrid) -> None:
    """Verify clear ValueError messages for invalid inputs across grids, XC, and KS solvers."""

    with pytest.raises(ValueError, match="unsupported XC functional"):
        resolve_functional("nonexistent-xc")

    h2o = _h2o_molecule()
    basis = load_basis(h2o, "sto-3g")
    with pytest.raises(ValueError, match="deriv must be 0 or 1"):
        eval_ao_on_grid(basis, np.zeros((2, 3), dtype=np.float64), deriv=2)

    with pytest.raises(ValueError, match="pass either grid or grid_level"):
        run_ri_rks(h2o, "sto-3g", grid=h2o_coarse_grid, grid_level="coarse")

    ints = build_ri_integrals(h2o, basis)
    with pytest.raises(ValueError, match="requires b_tensor_lr"):
        run_rks(ints, basis, h2o_coarse_grid, functional="cam-b3lyp")

    with pytest.raises(ValueError, match="even electron count"):
        run_ri_rks(_h_atom(), "def2-svp", functional="pbe", grid_level="coarse")


@pytest.mark.parametrize("functional", ["lda", "pbe"])
def test_explicit_ozaki_reports_cpu_when_no_exact_exchange_runs(
    functional: str, h2o_coarse_grid: MolecularGrid, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pure functionals run no Ozaki product, so results must not claim that backend."""

    monkeypatch.setattr(
        _dispatch,
        "ensure_ozaki_available",
        lambda **_kwargs: SimpleNamespace(recommended_bytes=8 << 30),
    )
    h2o = _h2o_molecule()
    basis = load_basis(h2o, "sto-3g")
    ints = build_ri_integrals(h2o, basis)
    rks = run_rks(
        ints, basis, h2o_coarse_grid, functional=functional, config=RKSConfig(backend="ozaki")
    )
    uks = run_uks(
        ints,
        basis,
        h2o_coarse_grid,
        functional=functional,
        spin=0,
        config=UKSConfig(backend="ozaki"),
    )
    for res in (rks, uks):
        assert res.converged
        assert res.gemm_info == ()
        assert res.backend_used == "cpu"

    # An explicit request still fails on a host without Ozaki support.
    def _unavailable(**_kwargs: object) -> None:
        raise RuntimeError("no Ozaki host")

    monkeypatch.setattr(_dispatch, "ensure_ozaki_available", _unavailable)
    for run, config in ((run_rks, RKSConfig), (run_uks, UKSConfig)):
        with pytest.raises(RuntimeError, match="no Ozaki host"):
            run(
                ints,
                basis,
                h2o_coarse_grid,
                functional=functional,
                config=config(backend="ozaki"),
            )


@pytest.mark.gpu
def test_metal_fp32_grid_and_jk_parity_and_cache_restore() -> None:
    """Verify Metal FP32 grid and RI J/K paths match CPU and restore MLX cache limit."""

    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")

    mol = _h2o_molecule()
    grid = build_molecular_grid(mol, level="medium")
    sentinel_cache = 512 << 20
    orig_cache = mx.set_cache_limit(sentinel_cache)
    try:
        r_cpu = run_ri_rks(
            mol,
            "sto-3g",
            functional="b3lyp",
            grid=grid,
            config=RKSConfig(backend="cpu", grid_backend="cpu"),
        )
        r_gpu = run_ri_rks(
            mol,
            "sto-3g",
            functional="b3lyp",
            grid=grid,
            config=RKSConfig(
                backend="mlx_fp32",
                grid_backend="mlx_fp32",
                energy_tol=1e-6,
                density_tol=1e-5,
                grad_tol=1e-5,
            ),
        )
        after_cache = mx.set_cache_limit(sentinel_cache)
        assert after_cache == sentinel_cache
        assert r_gpu.converged
        assert r_gpu.backend_used == "mlx_fp32"
        assert r_gpu.grid_backend_used == "mlx_fp32"
        assert r_gpu.gemm_info and all(info.route == "gpu_fp32" for info in r_gpu.gemm_info)
        assert all(info.peak_bytes > 0 for info in r_gpu.gemm_info)
        assert abs(r_gpu.total_energy - r_cpu.total_energy) < 5e-5
        assert abs(r_gpu.xc_energy - r_cpu.xc_energy) < 5e-5
    finally:
        mx.set_cache_limit(orig_cache)
