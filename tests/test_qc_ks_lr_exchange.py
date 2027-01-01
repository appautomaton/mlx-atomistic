"""CAM-B3LYP exchange, independent spin contractions and backend routing."""

from dataclasses import replace
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.qc import (
    MolecularSystem,
    RKSConfig,
    UKSConfig,
    _dispatch,
    _grid_metal,
    _memory,
    build_ri_integrals,
    load_basis,
    mol_ks,
    run_rks,
    run_rks_gradient,
    run_uks,
    run_uks_gradient,
)
from mlx_atomistic.qc.mol_grids import build_molecular_grid
from mlx_atomistic.qc.mol_xc import resolve_functional
from tests.helpers.metal import metal_device

CAM = resolve_functional("cam-b3lyp")


class _Case:
    def __init__(self, spin):
        self.spin = spin
        if spin:
            symbols, positions = ["O", "H"], [[0, 0, 0], [0.12, -0.18, 1.85]]
        else:
            symbols = ["O", "H", "H"]
            positions = [[0, 0, 0], [0, 1.45, 1.12], [0.1, -1.4, 1.08]]
        self.system = MolecularSystem.from_positions(symbols, positions, spin=spin, unit="bohr")
        self.basis = load_basis(self.system, "sto-3g")
        self.aux = load_basis(self.system, "def2-svp-jkfit")
        self.ri = build_ri_integrals(self.system, self.basis, aux_basis=self.aux, eri_backend="cpu")
        self.grid = build_molecular_grid(self.system, level="coarse", n_radial=6, angular_degree=5)
        self.lr = mol_ks.build_ri_b_lr_tensor(self.basis, self.aux, CAM.range_sep_omega_bohr_inv)
        self.config = (UKSConfig if spin else RKSConfig)(functional=CAM, backend="cpu")
        self.cpu = self.solve(self.config)
        assert self.cpu.converged
        self.density = (
            (self.cpu.density_matrix_alpha, self.cpu.density_matrix_beta)
            if spin else self.cpu.density_matrix
        )

    def solve(self, config, *, initial_density=None, factor=None):
        kwargs = {"spin": self.spin} if self.spin else {}
        return (run_uks if self.spin else run_rks)(
            self.ri, self.basis, self.grid, config=config, initial_density=initial_density,
            b_tensor_lr=self.lr if factor is None else factor, **kwargs,
        )

    def forces(self, result):
        kwargs = {"uks_result": result} if self.spin else {"rks_result": result}
        return (run_uks_gradient if self.spin else run_rks_gradient)(
            self.system, self.basis, aux_basis=self.aux, grid=self.grid, integrals=self.ri,
            b_tensor_lr=self.lr, backend="cpu", eri_backend="cpu", **kwargs,
        ).forces


@pytest.fixture(scope="module", params=[0, 1], ids=["water-rks", "hydroxyl-uks"])
def case(request):
    return _Case(request.param)


def _check_exchange(case, result, atol):
    if case.spin:
        densities = result.density_matrix_alpha, result.density_matrix_beta
        focks = result.fock_matrix_alpha, result.fock_matrix_beta
    else:
        densities = (0.5 * result.density_matrix,) * 2
        focks = (result.fock_matrix,)
    for fock in focks:
        np.testing.assert_array_equal(fock, fock.T)

    def energy(factor):
        return -0.5 * sum(
            np.sum(p * np.einsum("Pij,jk,Pkl->il", factor, p, factor)) for p in densities
        )

    full = CAM.hf_exchange_alpha * energy(case.ri.b_tensor)
    long_range = CAM.lr_exchange_beta * energy(case.lr)
    assert abs(long_range) > 1e-3
    assert abs(long_range - CAM.lr_exchange_beta * energy(case.ri.b_tensor)) > 1e-3
    assert result.exact_exchange_energy == pytest.approx(full + long_range, abs=atol, rel=0)
    assert result.ks_model.functional == CAM


def test_cam_cpu_density_and_occupied_exchange_use_the_range_factor(case):
    assert 0 < len(case.lr) < case.ri.n_aux
    _check_exchange(case, case.cpu, 1e-10)
    auto = case.solve(replace(case.config, backend="auto"), initial_density=case.density)
    assert auto.converged and auto.backend_used == "cpu"
    assert auto.total_energy == pytest.approx(case.cpu.total_energy, abs=1e-10, rel=0)
    _check_exchange(case, auto, 1e-10)
    reference = case.forces(case.cpu)
    assert np.max(np.abs(reference)) > 1e-4
    np.testing.assert_allclose(case.forces(auto), reference, atol=1e-8, rtol=0)


def test_cam_requires_symmetric_ao_factors_and_skips_zero_range(case):
    asymmetric = case.lr.copy()
    asymmetric[0, 0, 1] += 0.01
    with pytest.raises(ValueError, match="b_tensor_lr slices must be symmetric"):
        case.solve(case.config, factor=asymmetric)
    zero = replace(CAM, range_sep_omega_bohr_inv=0.0)
    config = replace(case.config, functional=zero)
    result = case.solve(config)
    without = case.solve(replace(config, functional=replace(zero, lr_exchange_beta=0.0)))
    assert result.converged and without.converged
    assert result.exact_exchange_energy == without.exact_exchange_energy
    assert result.total_energy == without.total_energy


def test_cam_fock_admission_precedes_either_upload(case, monkeypatch):
    row = 4 * case.ri.n_ao**2
    cap = case.ri.n_aux * row
    slab = 5 * row * 7
    monkeypatch.setattr(mol_ks, "_KS_GPU_FP32_RESIDENT_CAP_BYTES", cap)
    monkeypatch.setattr(mol_ks, "_KS_GPU_FP32_SLAB_CAP_BYTES", slab)
    peak, full, lr = _memory.plan_fp32_ks_fock(
        case.ri.n_aux, len(case.lr), case.ri.n_ao, slab_cap=slab, resident_cap=cap
    )
    assert full == (7, True) and lr == (7, False)
    assert peak >= cap + 2 * 7 * row + 6 * 7 * row
    requests = []

    def deny(planned_bytes, *, additional_bytes):
        requests.append((planned_bytes, additional_bytes))
        raise MemoryError("denied before Fock staging")

    def forbidden(*args, **kwargs):
        pytest.fail("an upload preceded admission")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(mol_ks, "_MetalFP32KSJKBuilder", forbidden)
    for backend in ("cpu", "mlx_fp32"):
        with pytest.raises(MemoryError, match="before Fock staging"):
            case.solve(replace(case.config, backend=backend))
    assert len(requests) == 2
    assert requests[1] == tuple(value + peak for value in requests[0])


def test_cam_auto_plans_both_metric_ranks_against_all_live_factors(case, monkeypatch):
    ri = replace(case.ri, b_tensor_mp2=case.ri.b_tensor.copy())
    total = ri.b_tensor.nbytes + ri.b_tensor_mp2.nbytes + case.lr.nbytes
    config = mol_ks.RHFConfig(ozaki_min_dim=0, ozaki_min_ops=0)
    host = SimpleNamespace(recommended_bytes=8 << 30)
    monkeypatch.setattr(_dispatch, "_MIN_EXCHANGE_ROWS", 1)
    monkeypatch.setattr(_dispatch, "_auto_host", lambda _: (host, total))
    args = (config, ri, case.lr, (2,))
    options = dict(need_full_k=True, has_initial_density=True)
    assert mol_ks._plan_ks_exchange(*args, **options)[0] == "cpu"
    monkeypatch.setattr(_dispatch, "_auto_host", lambda _: (host, 8 << 30))
    route, full, lr = mol_ks._plan_ks_exchange(*args, **options)
    assert route == "ozaki"
    assert full == (ri.n_aux,) and lr == (len(case.lr),)
    # A full-range Gram product can meet the cutoff while the smaller LR rank misses it.
    cutoff = 2 * ri.n_ao**2 * 2 * len(case.lr) + 1
    config = replace(config, ozaki_min_ops=cutoff)
    assert _dispatch.plan_exchange(config, ri.n_ao, ri.n_aux, (2,))[0] == "ozaki"
    assert mol_ks._plan_ks_exchange(config, ri, case.lr, (2,), **options)[0] == "cpu"


def _check_metal(case, config, route, atol):
    reference_forces = case.forces(case.cpu)
    for mode, density in (("occupied", None), ("density", case.density)):
        result = case.solve(config, initial_density=density)
        assert result.converged and result.backend_used == config.backend
        assert result.total_energy == pytest.approx(case.cpu.total_energy, abs=atol, rel=0)
        _check_exchange(case, result, atol)
        infos = [
            item for item in result.gemm_info
            if item.reason.startswith(f"long-range {mode} exchange")
        ]
        assert any(g.route == route and g.peak_bytes > 0 and g.copy_bytes > 0 for g in infos)
        np.testing.assert_allclose(case.forces(result), reference_forces, atol=atol, rtol=0)


@pytest.mark.gpu
def test_cam_metal_fp32_uses_exchange_only_for_the_lr_factor(case, monkeypatch):
    calls = []
    original = mol_ks._MetalFP32KSJKBuilder._iter_slabs
    coulomb = mol_ks._gpu_coulomb_df
    gram = mol_ks._gpu_syrk_df
    product = mol_ks._gpu_gemm_fp32_nt
    current = None

    def slabs(builder):
        nonlocal current
        for slab in original(builder):
            current = builder._b_tensor
            yield slab
            current = None

    def record(fn, name):
        def execute(*args):
            if current is case.lr:
                assert mx.default_device() == mx.gpu
                calls.append(name)
            return fn(*args)
        return execute

    monkeypatch.setattr(mol_ks._MetalFP32KSJKBuilder, "_iter_slabs", slabs)
    monkeypatch.setattr(mol_ks, "_gpu_coulomb_df", record(coulomb, "J"))
    monkeypatch.setattr(mol_ks, "_gpu_syrk_df", record(gram, "occupied K"))
    monkeypatch.setattr(mol_ks, "_gpu_gemm_fp32_nt", record(product, "density K"))
    # Force the UKS factor through several streamed slabs, including a short tail.
    if case.spin:
        row = 4 * case.ri.n_ao**2
        monkeypatch.setattr(mol_ks, "_KS_GPU_FP32_RESIDENT_CAP_BYTES", row * case.ri.n_aux)
        monkeypatch.setattr(mol_ks, "_KS_GPU_FP32_SLAB_CAP_BYTES", 5 * row * 19)
    config = replace(
        case.config, backend="mlx_fp32", energy_tol=1e-6, density_tol=1e-5, grad_tol=1e-5,
    )
    with metal_device(monkeypatch):
        _check_metal(case, config, "gpu_fp32", 5e-5)
    assert set(calls) == {"occupied K", "density K"}


@pytest.mark.gpu
def test_cam_ozaki_routes_and_small_blas_fallback(case, ozaki_gpu):
    config = replace(case.config, backend="ozaki", ozaki_min_dim=0, ozaki_min_ops=0)
    _check_metal(case, config, "gpu", 1e-8)
    # The occupied width is smaller than the AO count for both molecules.
    mixed = case.solve(replace(config, ozaki_min_dim=case.ri.n_ao))
    assert mixed.converged and mixed.backend_used == "ozaki"
    assert mixed.total_energy == pytest.approx(case.cpu.total_energy, rel=0, abs=1e-8)
    for long_range in (False, True):
        infos = [
            item for item in mixed.gemm_info
            if item.reason.startswith("long-range occupied exchange") == long_range
        ]
        assert any(g.route == "blas" and "[occupied half-transform]" in g.reason for g in infos)
        assert any(g.route == "gpu" and g.copy_bytes > 0 for g in infos)
    small = case.solve(replace(case.config, backend="ozaki"), initial_density=case.density)
    lr = [item for item in small.gemm_info if item.reason.startswith("long-range density")]
    assert small.converged and lr
    assert any("[density half-transform]" in item.reason for item in lr)
    assert all(item.route == "blas" and "below ozaki crossover" in item.reason for item in lr)


@pytest.mark.parametrize("functional", ["pbe", "cam-b3lyp"])
def test_fock_and_panel_storage_share_one_preflight(case, functional, monkeypatch):
    """A later admission for one allocation cannot cover another planned allocation."""
    n = case.basis.n_ao
    panel = 4 * 4 * n * case.grid.n_grid
    n_lr = len(case.lr) if functional == "cam-b3lyp" else 0
    peak, _, _ = _memory.plan_fp32_ks_fock(
        case.ri.n_aux, n_lr, n, slab_cap=mol_ks._KS_GPU_FP32_SLAB_CAP_BYTES,
        resident_cap=mol_ks._KS_GPU_FP32_RESIDENT_CAP_BYTES,
    )
    requests = []

    def deny(planned_bytes, *, additional_bytes):
        requests.append((planned_bytes, additional_bytes))
        raise MemoryError("joint preflight")

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected allocation before joint preflight")

    monkeypatch.setattr(mol_ks, "resolve_grid_backend", lambda name: name)
    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(_grid_metal, "_upload_ao_panel", forbidden)
    monkeypatch.setattr(mol_ks, "_MetalFP32KSJKBuilder", forbidden)
    for backend in ("cpu", "mlx_fp32"):
        for budget in (0, panel):
            config = replace(
                case.config, functional=functional, backend=backend, grid_backend="mlx_fp32",
                ao_cache_budget_bytes=0, ao_device_cache_budget_bytes=budget,
            )
            with pytest.raises(MemoryError, match="joint preflight"):
                case.solve(config)
    assert len(requests) == 4
    for row, offset in zip(requests, (0, panel, peak, peak + panel), strict=True):
        assert row == tuple(value + offset for value in requests[0])


@pytest.mark.gpu
def test_cam_retained_grid_and_long_range_gemm_together(case, monkeypatch):
    cfg = replace(
        case.config, backend="mlx_fp32", grid_backend="mlx_fp32", ao_cache_budget_bytes=0,
        energy_tol=1e-6, density_tol=1e-5, grad_tol=1e-5,
    )
    uploaded = []
    upload = _grid_metal._upload_ao_panel

    def measure(ao, *, is_gga):
        assert is_gga and mx.default_device() == mx.gpu
        uploaded.append(ao.nbytes // 2)
        return upload(ao, is_gga=is_gga)

    monkeypatch.setattr(_grid_metal, "_upload_ao_panel", measure)
    with metal_device(monkeypatch):
        baseline = case.solve(cfg)
        assert baseline.converged and len(uploaded) > 1
        budget = uploaded[0]
        uploaded.clear()
        actual = case.solve(replace(cfg, ao_device_cache_budget_bytes=budget))
        assert actual.converged and uploaded == [budget]
        assert actual.grid_backend_used == actual.backend_used == "mlx_fp32"
        assert any(
            info.route == "gpu_fp32" and info.reason.startswith("long-range")
            for info in actual.gemm_info
        )
        assert actual.iterations == baseline.iterations
        assert actual.total_energy == baseline.total_energy
        assert actual.total_energy == pytest.approx(case.cpu.total_energy, abs=5e-5, rel=0)
        _check_exchange(case, actual, 5e-5)
