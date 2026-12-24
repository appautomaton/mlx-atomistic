"""CPU contract and Metal GPU parity tests for QM/MM embedding, CPHF, and gradients."""

from __future__ import annotations

import inspect
import re

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.qc._embedding_metal as _emb_metal_mod
import mlx_atomistic.qc._grad_metal as _grad_metal_mod
import mlx_atomistic.qc.excited_grad as _excited_grad_mod
import mlx_atomistic.qc.grad as _grad_mod
from mlx_atomistic.qc import (
    BasisSet,
    BasisShell,
    CISForceTerm,
    MolecularSystem,
    PointChargeField,
    QCForceTerm,
    RHFConfig,
    RHFGradientConfig,
    RIMP2GradientConfig,
    RIUMP2GradientConfig,
    UHFConfig,
    UHFGradientConfig,
    build_ri_integrals,
    compute_point_charge_attraction,
    contract_point_charge_gradients,
    load_basis,
    run_rhf,
    run_rhf_gradient,
    run_ri_cis_gradient,
    run_rimp2_gradient,
    run_riump2_gradient,
    run_uhf,
    run_uhf_gradient,
)
from mlx_atomistic.qc._embedding_metal import resolve_embedding_backend
from mlx_atomistic.qc._grad_metal import resolve_grad_backend
from mlx_atomistic.qc._gto_grad_kernels import contract_eri_3c_gradient
from tests.helpers.metal import metal_device

_H2O_ANGSTROM = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, -0.757, 0.587)),
    ("H", (0.0, 0.757, 0.587)),
]
_H2CO_ASYM_ANGSTROM = [
    ("C", (0.0, 0.0, 0.0)),
    ("O", (0.0, 0.0, 1.21)),
    ("H", (0.0, 0.94, -0.58)),
    ("H", (0.10, -0.94, -0.58)),
]
_CH2_TRIPLET_ANGSTROM = [
    ("C", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.86, 0.65)),
    ("H", (0.0, -0.86, 0.65)),
]
_OH_RADICAL_ANGSTROM = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 0.97)),
]

_TIGHT_RHF_CFG = RHFConfig(
    max_iterations=150,
    energy_tol=1e-12,
    density_tol=1e-10,
    grad_tol=1e-10,
)
_TIGHT_UHF_CFG = UHFConfig(
    max_iterations=200,
    energy_tol=1e-12,
    density_tol=1e-10,
    grad_tol=1e-10,
)


def _sys_from_atoms(
    atoms: list[tuple[str, tuple[float, float, float]]],
    *,
    charge: int = 0,
    spin: int = 0,
) -> MolecularSystem:
    symbols = [sym for sym, _ in atoms]
    coords = [pos for _, pos in atoms]
    return MolecularSystem.from_positions(
        symbols,
        coords,
        charge=charge,
        spin=spin,
        unit="angstrom",
    )


def _make_neutral_water_shell_field(
    n_waters: int,
    *,
    seed: int = 2026,
    radius_bohr: float = 9.0,
    include_nuc_mm: bool = True,
) -> PointChargeField:
    """Create ``3 * n_waters`` neutral TIP3P-like point charges surrounding the origin."""

    rng = np.random.default_rng(seed)
    coords = np.empty((3 * n_waters, 3), dtype=np.float64)
    charges = np.empty(3 * n_waters, dtype=np.float64)
    for idx in range(n_waters):
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        r_o = u * (radius_bohr + rng.uniform(0.0, 12.0))
        v = rng.normal(size=3)
        v -= np.dot(v, u) * u
        v /= np.linalg.norm(v)
        w = np.cross(u, v)
        r_h1 = r_o + 1.809 * (0.612 * u + 0.791 * v)
        r_h2 = r_o + 1.809 * (0.612 * u - 0.791 * v + 0.05 * w)
        base = 3 * idx
        coords[base] = r_o
        coords[base + 1] = r_h1
        coords[base + 2] = r_h2
        charges[base] = -0.834
        charges[base + 1] = 0.417
        charges[base + 2] = 0.417
    return PointChargeField(coords_bohr=coords, charges=charges, include_nuc_mm=include_nuc_mm)


def _make_spdf_basis(system: MolecularSystem, *, spherical: bool) -> BasisSet:
    """Build a synthetic 2-atom ``s/p/d/f`` basis exercising ``l_a + l_b <= 6``."""

    c0 = system.positions_bohr[0]
    c1 = system.positions_bohr[1]
    shells = (
        BasisShell(0, c0, 0, np.array([120.0, 18.0, 2.5]), np.array([0.15, 0.45, 0.55])),
        BasisShell(0, c0, 1, np.array([3.2, 0.75]), np.array([0.5, 0.6])),
        BasisShell(0, c0, 2, np.array([1.8, 0.45]), np.array([0.6, 0.5])),
        BasisShell(0, c0, 3, np.array([1.15]), np.array([1.0])),
        BasisShell(1, c1, 0, np.array([40.0, 4.2]), np.array([0.3, 0.75])),
        BasisShell(1, c1, 1, np.array([2.1, 0.55]), np.array([0.45, 0.65])),
        BasisShell(1, c1, 2, np.array([1.3]), np.array([1.0])),
        BasisShell(1, c1, 3, np.array([0.85]), np.array([1.0])),
    )
    return BasisSet(name="synthetic-spdf", shells=shells, spherical=spherical)


def _require_metal() -> None:
    if not mx.metal.is_available():
        pytest.skip("Apple Silicon Metal GPU unavailable")


def test_embedding_and_grad_backend_validation_and_static_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fail-closed backend checks and removal of pure-CPU duplicates."""

    # Confirm duplicate _contract_point_charge_gradient and direct compute_eri_3c_tensor
    # calls were completely removed from grad.py and excited_grad.py.
    assert not hasattr(_excited_grad_mod, "_contract_point_charge_gradient")
    grad_src = inspect.getsource(_grad_mod)
    exc_grad_src = inspect.getsource(_excited_grad_mod)
    assert not re.search(r"\bcompute_eri_3c_tensor\b", grad_src)
    assert not re.search(r"\bcompute_eri_3c_tensor\b", exc_grad_src)
    assert not re.search(r"\b_contract_point_charge_gradient\b", exc_grad_src)

    h2o = _sys_from_atoms(_H2O_ANGSTROM)
    orb = load_basis(h2o, "sto-3g")
    aux = load_basis(h2o, "def2-svp-jkfit")
    empty_pc = PointChargeField(
        coords_bohr=np.empty((0, 3), dtype=np.float64),
        charges=np.empty((0,), dtype=np.float64),
    )
    dens = np.eye(orb.n_ao, dtype=np.float64)
    gamma = np.zeros((aux.n_ao, orb.n_ao, orb.n_ao), dtype=np.float64)

    with pytest.raises(ValueError, match="backend"):
        compute_point_charge_attraction(empty_pc, orb, backend="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="backend"):
        contract_point_charge_gradients(
            h2o,
            orb,
            empty_pc,
            dens,
            backend="bogus",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="backend"):
        contract_eri_3c_gradient(orb, aux, gamma, backend="bogus")  # type: ignore[arg-type]
    for cfg_cls in (
        RHFGradientConfig,
        RIMP2GradientConfig,
        UHFGradientConfig,
        RIUMP2GradientConfig,
    ):
        with pytest.raises(ValueError, match="backend"):
            cfg_cls(backend="bogus")  # type: ignore[arg-type]

    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    # Fail closed even on empty point-charge fields when backend="metal".
    with pytest.raises(RuntimeError, match="Metal"):
        compute_point_charge_attraction(empty_pc, orb, backend="metal")
    with pytest.raises(RuntimeError, match="Metal"):
        contract_point_charge_gradients(h2o, orb, empty_pc, dens, backend="metal")
    with pytest.raises(RuntimeError, match="Metal"):
        contract_eri_3c_gradient(orb, aux, gamma, backend="metal")
    with pytest.raises(RuntimeError, match="Metal"):
        run_rhf_gradient(h2o, "sto-3g", aux_basis="def2-svp-jkfit", backend="metal")
    with pytest.raises(RuntimeError, match="Metal"):
        run_ri_cis_gradient(h2o, "sto-3g", aux_basis="def2-svp-jkfit", backend="metal")


def test_embedding_and_grad_auto_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify auto backend routing respects Metal availability, env, device, and size."""

    assert resolve_embedding_backend("cpu", n_ao=500, n_mm=50_000) == "cpu"
    assert resolve_grad_backend("cpu", n_ao=500, n_aux=2_000) == "cpu"
    assert mx.default_device() == mx.cpu
    assert resolve_embedding_backend("auto", n_ao=500, n_mm=50_000) == "cpu"
    assert resolve_grad_backend("auto", n_ao=500, n_aux=2_000) == "cpu"

    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "cpu")
    assert resolve_embedding_backend("auto", n_ao=500, n_mm=50_000) == "cpu"
    assert resolve_grad_backend("auto", n_ao=500, n_aux=2_000) == "cpu"
    assert resolve_embedding_backend("metal", n_ao=5, n_mm=1) == "metal"
    assert resolve_grad_backend("metal", n_ao=5, n_aux=10) == "metal"

    monkeypatch.delenv("MLX_ATOMISTIC_DEVICE", raising=False)
    assert resolve_embedding_backend("auto", n_ao=10, n_mm=8) == "cpu"
    assert resolve_embedding_backend("auto", n_ao=10, n_mm=64) == "metal"
    assert resolve_grad_backend("auto", n_ao=16, n_aux=50) == "cpu"
    assert resolve_grad_backend("auto", n_ao=64, n_aux=100) == "metal"

    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    assert resolve_embedding_backend("auto", n_ao=500, n_mm=50_000) == "cpu"
    assert resolve_grad_backend("auto", n_ao=500, n_aux=2_000) == "cpu"
    with pytest.raises(RuntimeError, match="Metal"):
        resolve_embedding_backend("metal", n_ao=10, n_mm=10)
    with pytest.raises(RuntimeError, match="Metal"):
        resolve_grad_backend("metal", n_ao=10, n_aux=10)


@pytest.mark.gpu
@pytest.mark.parametrize("spherical", [True, False])
def test_point_charge_spdf_metal_parity_and_translational_invariance(
    spherical: bool,
) -> None:
    """Verify Metal V_mm and QM/MM gradients match CPU float64 for s/p/d/f shells."""

    _require_metal()
    dimer = MolecularSystem.from_positions(
        ["O", "C"],
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.35]], dtype=np.float64),
        unit="bohr",
    )
    basis = _make_spdf_basis(dimer, spherical=spherical)
    field = _make_neutral_water_shell_field(200, seed=11 if spherical else 17)

    rng = np.random.default_rng(42)
    raw = rng.standard_normal((basis.n_ao, basis.n_ao))
    dens = 0.5 * (raw + raw.T)

    v_cpu = compute_point_charge_attraction(field, basis, backend="cpu")
    v_gpu = compute_point_charge_attraction(field, basis, backend="metal")
    np.testing.assert_allclose(v_gpu, v_cpu, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(v_gpu, v_gpu.T, rtol=0.0, atol=1e-12)

    g_qm_cpu, g_mm_cpu = contract_point_charge_gradients(
        dimer, basis, field, dens, backend="cpu"
    )
    g_qm_gpu, g_mm_gpu = contract_point_charge_gradients(
        dimer, basis, field, dens, backend="metal"
    )
    np.testing.assert_allclose(g_qm_gpu, g_qm_cpu, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(g_mm_gpu, g_mm_cpu, rtol=1e-5, atol=1e-5)

    ti_err = float(np.max(np.abs(np.sum(g_qm_gpu, axis=0) + np.sum(g_mm_gpu, axis=0))))
    assert ti_err <= 1e-6


@pytest.mark.gpu
def test_point_charge_10k_mm_charges_and_multichunk_metal_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Metal embedding parity and translational invariance on 10,200 MM charges."""

    _require_metal()
    h2o = _sys_from_atoms(_H2O_ANGSTROM)
    basis = load_basis(h2o, "def2-tzvp")
    # 3,400 TIP3P water molecules = 10,200 classical MM point charges.
    field = _make_neutral_water_shell_field(3_400, seed=99)
    assert field.n_charges == 10_200

    v_cpu = compute_point_charge_attraction(field, basis, backend="cpu")
    v_gpu = compute_point_charge_attraction(field, basis, backend="metal")
    np.testing.assert_allclose(v_gpu, v_cpu, rtol=1e-5, atol=1e-5)

    # Also verify forced small chunk tiling matches CPU.
    with monkeypatch.context() as patch:
        patch.setattr(_emb_metal_mod, "_DEFAULT_CHUNK_BYTES", 512 << 10)
        v_chunked = compute_point_charge_attraction(field, basis, backend="metal")
    np.testing.assert_allclose(v_chunked, v_cpu, rtol=1e-5, atol=1e-5)

    ri_cpu = build_ri_integrals(
        h2o,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        point_charges=field,
        eri_backend="cpu",
    )
    with metal_device(monkeypatch):
        ri_gpu = build_ri_integrals(
            h2o,
            "def2-svp",
            aux_basis="def2-svp-jkfit",
            point_charges=field,
            eri_precision="fp32",
            eri_backend="metal",
        )
    np.testing.assert_allclose(ri_gpu.nuclear, ri_cpu.nuclear, rtol=1e-5, atol=1e-5)

    rhf = run_rhf(ri_cpu, config=_TIGHT_RHF_CFG)
    orb_svp = load_basis(h2o, "def2-svp")
    g_qm_cpu, g_mm_cpu = contract_point_charge_gradients(
        h2o,
        orb_svp,
        field,
        rhf.density_matrix,
        backend="cpu",
    )
    g_qm_gpu, g_mm_gpu = contract_point_charge_gradients(
        h2o,
        orb_svp,
        field,
        rhf.density_matrix,
        backend="metal",
    )
    np.testing.assert_allclose(g_qm_gpu, g_qm_cpu, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(g_mm_gpu, g_mm_cpu, rtol=1e-5, atol=1e-5)
    ti_err = float(np.max(np.abs(np.sum(g_qm_gpu, axis=0) + np.sum(g_mm_gpu, axis=0))))
    assert ti_err <= 1e-6


@pytest.mark.gpu
@pytest.mark.parametrize("spherical", [True, False])
def test_eri_3c_gradient_metal_parity(spherical: bool) -> None:
    """Verify Metal 3-center ERI gradient contractions match CPU float64."""

    _require_metal()
    h2co = _sys_from_atoms(_H2CO_ASYM_ANGSTROM)
    orb = load_basis(h2co, "def2-svp", spherical=spherical)
    aux = load_basis(h2co, "def2-svp-jkfit", spherical=spherical)
    rng = np.random.default_rng(123 if spherical else 456)
    raw = rng.standard_normal((aux.n_ao, orb.n_ao, orb.n_ao))
    gamma = np.ascontiguousarray(0.5 * (raw + raw.transpose(0, 2, 1)), dtype=np.float64)

    g_cpu = contract_eri_3c_gradient(orb, aux, gamma, backend="cpu")
    g_gpu = contract_eri_3c_gradient(orb, aux, gamma, backend="metal")
    np.testing.assert_allclose(g_gpu, g_cpu, rtol=1e-5, atol=1e-5)
    assert float(np.max(np.abs(np.sum(g_gpu, axis=0)))) <= 1e-6


@pytest.mark.gpu
def test_ground_and_excited_qmmm_gradients_metal_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Metal RHF, RI-MP2, UHF, RI-UMP2, and RI-CIS QM/MM gradients vs CPU."""

    _require_metal()
    h2co = _sys_from_atoms(_H2CO_ASYM_ANGSTROM)
    field_inc = _make_neutral_water_shell_field(40, seed=31, include_nuc_mm=True)
    field_no_nuc = _make_neutral_water_shell_field(40, seed=31, include_nuc_mm=False)

    # 1. Closed-shell RHF & RI-MP2 QM/MM gradients (exercises Metal 3c-ERI, CPHF, embedding).
    # Verify explicit backend="metal" genuinely runs compute_eri_3c_metal even
    # under CPU default MLX device (without metal_device context).
    g_rhf_cpu = run_rhf_gradient(
        h2co,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        rhf_config=_TIGHT_RHF_CFG,
        point_charges=field_inc,
        backend="cpu",
    )
    g_mp2_cpu = run_rimp2_gradient(
        h2co,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        rhf_config=_TIGHT_RHF_CFG,
        grad_config=RIMP2GradientConfig(backend="cpu"),
        point_charges=field_inc,
    )
    assert mx.default_device() == mx.cpu
    orig_eri3c_metal = _grad_metal_mod.compute_eri_3c_metal
    eri3c_metal_calls = 0

    def _spy_eri3c_metal(*args, **kwargs):
        nonlocal eri3c_metal_calls
        eri3c_metal_calls += 1
        return orig_eri3c_metal(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_grad_metal_mod, "compute_eri_3c_metal", _spy_eri3c_metal)
        g_rhf_gpu = run_rhf_gradient(
            h2co,
            "def2-svp",
            aux_basis="def2-svp-jkfit",
            rhf_config=_TIGHT_RHF_CFG,
            point_charges=field_inc,
            backend="metal",
        )
    assert eri3c_metal_calls >= 1

    g_mp2_gpu = run_rimp2_gradient(
        h2co,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        rhf_config=_TIGHT_RHF_CFG,
        grad_config=RIMP2GradientConfig(backend="metal"),
        point_charges=field_inc,
    )
    np.testing.assert_allclose(g_rhf_gpu.gradient, g_rhf_cpu.gradient, rtol=1e-4, atol=1e-4)
    assert g_rhf_cpu.mm_gradient is not None and g_rhf_gpu.mm_gradient is not None
    np.testing.assert_allclose(g_rhf_gpu.mm_gradient, g_rhf_cpu.mm_gradient, rtol=1e-4, atol=1e-4)

    assert g_mp2_gpu.cphf_converged
    np.testing.assert_allclose(g_mp2_gpu.gradient, g_mp2_cpu.gradient, rtol=1e-4, atol=1e-4)
    assert g_mp2_cpu.mm_gradient is not None and g_mp2_gpu.mm_gradient is not None
    np.testing.assert_allclose(g_mp2_gpu.mm_gradient, g_mp2_cpu.mm_gradient, rtol=1e-4, atol=1e-4)

    # 2. Excited-state S1 and T1 RI-CIS QM/MM gradients (both include_nuc_mm settings).
    for spin_state, pc_field in (("singlet", field_inc), ("triplet", field_no_nuc)):
        g_cis_cpu = run_ri_cis_gradient(
            h2co,
            "def2-svp",
            aux_basis="def2-svp-jkfit",
            spin_state=spin_state,
            state_index=1,
            rhf_config=_TIGHT_RHF_CFG,
            point_charges=pc_field,
            backend="cpu",
        )
        g_cis_gpu = run_ri_cis_gradient(
            h2co,
            "def2-svp",
            aux_basis="def2-svp-jkfit",
            spin_state=spin_state,
            state_index=1,
            rhf_config=_TIGHT_RHF_CFG,
            point_charges=pc_field,
            backend="metal",
        )
        assert g_cis_gpu.cphf_converged
        np.testing.assert_allclose(g_cis_gpu.gradient, g_cis_cpu.gradient, rtol=1e-4, atol=1e-4)
        assert g_cis_cpu.mm_gradient is not None and g_cis_gpu.mm_gradient is not None
        np.testing.assert_allclose(
            g_cis_gpu.mm_gradient,
            g_cis_cpu.mm_gradient,
            rtol=1e-4,
            atol=1e-4,
        )

    # 3. Open-shell UHF & RI-UMP2 QM/MM gradients (exercises Metal UHF CPHF Z-vector).
    ch2 = _sys_from_atoms(_CH2_TRIPLET_ANGSTROM, spin=2)
    g_uhf_cpu = run_uhf_gradient(
        ch2,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        uhf_config=_TIGHT_UHF_CFG,
        point_charges=field_inc,
        backend="cpu",
    )
    g_ump2_cpu = run_riump2_gradient(
        ch2,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        uhf_config=_TIGHT_UHF_CFG,
        grad_config=RIUMP2GradientConfig(backend="cpu"),
        point_charges=field_inc,
    )
    with metal_device(monkeypatch):
        g_uhf_gpu = run_uhf_gradient(
            ch2,
            "def2-svp",
            aux_basis="def2-svp-jkfit",
            uhf_config=_TIGHT_UHF_CFG,
            point_charges=field_inc,
            backend="metal",
        )
        g_ump2_gpu = run_riump2_gradient(
            ch2,
            "def2-svp",
            aux_basis="def2-svp-jkfit",
            uhf_config=_TIGHT_UHF_CFG,
            grad_config=RIUMP2GradientConfig(backend="metal"),
            point_charges=field_inc,
        )
    np.testing.assert_allclose(g_uhf_gpu.gradient, g_uhf_cpu.gradient, rtol=1e-4, atol=1e-4)
    assert g_uhf_cpu.mm_gradient is not None and g_uhf_gpu.mm_gradient is not None
    np.testing.assert_allclose(g_uhf_gpu.mm_gradient, g_uhf_cpu.mm_gradient, rtol=1e-4, atol=1e-4)
    assert g_ump2_gpu.cphf_converged
    np.testing.assert_allclose(g_ump2_gpu.gradient, g_ump2_cpu.gradient, rtol=1e-4, atol=1e-4)
    assert g_ump2_cpu.mm_gradient is not None and g_ump2_gpu.mm_gradient is not None
    np.testing.assert_allclose(g_ump2_gpu.mm_gradient, g_ump2_cpu.mm_gradient, rtol=1e-4, atol=1e-4)

    # 4. QCForceTerm and CISForceTerm backend="metal" parity.
    pos_ang = mx.array(h2co.positions_angstrom, dtype=mx.float32)
    qc_term_cpu = QCForceTerm(
        h2co,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        method="ri-rhf",
        point_charges=field_inc,
        backend="cpu",
    )
    qc_term_gpu = QCForceTerm(
        h2co,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        method="ri-rhf",
        point_charges=field_inc,
        backend="metal",
    )
    e_qc_cpu, f_qc_cpu = qc_term_cpu.energy_and_forces(pos_ang)
    with metal_device(monkeypatch):
        e_qc_gpu, f_qc_gpu = qc_term_gpu.energy_and_forces(pos_ang)
    assert abs(float(e_qc_gpu.item()) - float(e_qc_cpu.item())) <= 1e-2
    np.testing.assert_allclose(np.asarray(f_qc_gpu), np.asarray(f_qc_cpu), rtol=1e-3, atol=1e-2)

    cis_term_cpu = CISForceTerm(
        h2co,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        state_index=1,
        point_charges=field_inc,
        backend="cpu",
    )
    cis_term_gpu = CISForceTerm(
        h2co,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        state_index=1,
        point_charges=field_inc,
        backend="metal",
    )
    e_cis_cpu, f_cis_cpu = cis_term_cpu.energy_and_forces(pos_ang)
    with metal_device(monkeypatch):
        e_cis_gpu, f_cis_gpu = cis_term_gpu.energy_and_forces(pos_ang)
    assert abs(float(e_cis_gpu.item()) - float(e_cis_cpu.item())) <= 1e-2
    np.testing.assert_allclose(np.asarray(f_cis_gpu), np.asarray(f_cis_cpu), rtol=1e-3, atol=1e-2)


@pytest.mark.gpu
def test_embedding_and_grad_metal_cache_restoration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Metal embedding, 3c-ERI grad, and CPHF gradients restore cache limits."""

    _require_metal()
    sentinel_cache = 321 << 20
    sentinel_mem = 654 << 20
    orig_cache = mx.set_cache_limit(sentinel_cache)
    orig_mem = mx.set_memory_limit(sentinel_mem)
    try:
        h2o = _sys_from_atoms(_H2O_ANGSTROM)
        orb = load_basis(h2o, "def2-svp")
        field = _make_neutral_water_shell_field(64, seed=5)
        ri = build_ri_integrals(h2o, "def2-svp", aux_basis="def2-svp-jkfit", point_charges=field)
        rhf = run_rhf(ri, config=_TIGHT_RHF_CFG)

        compute_point_charge_attraction(field, orb, backend="metal")
        contract_point_charge_gradients(h2o, orb, field, rhf.density_matrix, backend="metal")
        with metal_device(monkeypatch):
            run_rimp2_gradient(
                h2o,
                "def2-svp",
                aux_basis="def2-svp-jkfit",
                grad_config=RIMP2GradientConfig(backend="metal"),
                point_charges=field,
            )
            run_ri_cis_gradient(
                h2o,
                "def2-svp",
                aux_basis="def2-svp-jkfit",
                point_charges=field,
                backend="metal",
            )
            ch2 = _sys_from_atoms(_CH2_TRIPLET_ANGSTROM, spin=2)
            ri_ch2 = build_ri_integrals(
                ch2,
                "def2-svp",
                aux_basis="def2-svp-jkfit",
                point_charges=field,
            )
            uhf_ch2 = run_uhf(ri_ch2, spin=2, config=_TIGHT_UHF_CFG)
            run_riump2_gradient(
                ch2,
                "def2-svp",
                aux_basis="def2-svp-jkfit",
                uhf_result=uhf_ch2,
                integrals=ri_ch2,
                grad_config=RIUMP2GradientConfig(backend="metal"),
                point_charges=field,
            )

        assert mx.set_cache_limit(sentinel_cache) == sentinel_cache
        assert mx.set_memory_limit(sentinel_mem) == sentinel_mem
        mx.clear_cache()
        assert mx.get_active_memory() < (8 << 20)
    finally:
        mx.set_cache_limit(orig_cache)
        mx.set_memory_limit(orig_mem)
