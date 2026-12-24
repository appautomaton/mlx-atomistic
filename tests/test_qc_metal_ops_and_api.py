"""CPU contract and targeted Metal GPU parity tests for Wave D PR 3 QC ops and API."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.qc._grad_metal as _grad_metal_mod
import mlx_atomistic.qc._mp2_metal as _mp2_metal_mod
import mlx_atomistic.qc.integrals as _integrals_mod
import mlx_atomistic.qc.mp2 as _mp2_mod
import mlx_atomistic.qc.rhf as _rhf_mod
import mlx_atomistic.qc.uhf as _uhf_mod
import mlx_atomistic.qc.ump2 as _ump2_mod
from mlx_atomistic.qc import (
    CISForceTerm,
    MolecularSystem,
    QCForceTerm,
    RHFConfig,
    RIMP2Config,
    RIUMP2Config,
    UHFConfig,
    build_ri_b_tensor,
    build_ri_integrals,
    compute_eri_2c,
    compute_eri_3c,
    load_basis,
    run_rhf,
    run_rhf_gradient,
    run_ri_cis,
    run_ri_cis_gradient,
    run_ri_mp2,
    run_ri_rhf,
    run_ri_uhf,
    run_ri_ump2,
    run_rimp2,
    run_riump2,
    run_uhf,
)
from mlx_atomistic.qc._backend import ensure_ozaki_available
from mlx_atomistic.qc._dispatch import plan_exchange
from mlx_atomistic.qc._mp2_metal import (
    _build_b_iap_ozaki,
    build_coulomb_metal_df64,
    contract_ri_b_metal,
)
from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM
from tests.helpers.metal import metal_device

_H2O_ANGSTROM = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, -0.757, 0.587)),
    ("H", (0.0, 0.757, 0.587)),
]
_H2CO_ANGSTROM = [
    ("C", (0.0, 0.0, 0.0)),
    ("O", (0.0, 0.0, 1.21)),
    ("H", (0.0, 0.94, -0.58)),
    ("H", (0.05, -0.94, -0.58)),
]
_CH2_ANGSTROM = [
    ("C", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.86, 0.65)),
    ("H", (0.0, -0.86, 0.65)),
]

_TIGHT_RHF = RHFConfig(
    max_iterations=150,
    energy_tol=1e-12,
    density_tol=1e-10,
    grad_tol=1e-10,
    backend="cpu",
)
_TIGHT_UHF = UHFConfig(
    max_iterations=200,
    energy_tol=1e-12,
    density_tol=1e-10,
    grad_tol=1e-10,
    backend="cpu",
)


def _sys_from_atoms(
    atoms: list[tuple[str, tuple[float, float, float]]],
    *,
    charge: int = 0,
    spin: int = 0,
) -> MolecularSystem:
    return MolecularSystem.from_positions(
        [s for s, _ in atoms],
        [p for _, p in atoms],
        charge=charge,
        spin=spin,
        unit="angstrom",
    )


def _require_metal() -> None:
    if not mx.metal.is_available():
        pytest.skip("Apple Silicon Metal GPU unavailable")


def _has_ozaki_gpu() -> bool:
    try:
        ensure_ozaki_available()
    except (RuntimeError, MemoryError):
        return False
    return True


def test_build_ri_b_tensor_and_scf_mp2_eri_option_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CPU contracts for build_ri_b_tensor, RHFConfig mlx_fp32, and ERI pass-throughs."""

    h2o = _sys_from_atoms(_H2O_ANGSTROM)
    ch2 = _sys_from_atoms(_CH2_ANGSTROM, spin=2)
    orb = load_basis(h2o, "sto-3g")
    aux = load_basis(h2o, "def2-svp-jkfit")
    j2c = compute_eri_2c(aux)
    e3c = compute_eri_3c(orb, aux, backend="cpu")

    # 1. build_ri_b_tensor validation and CPU parity.
    b_cpu = build_ri_b_tensor(j2c, e3c, backend="cpu", precision="fp64")
    b_auto = build_ri_b_tensor(j2c, e3c, backend="auto", precision="fp64")
    np.testing.assert_array_equal(b_auto, b_cpu)

    with pytest.raises(ValueError, match="backend"):
        build_ri_b_tensor(j2c, e3c, backend="cuda")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="backend"):
        build_ri_b_tensor(j2c, e3c, backend=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="precision"):
        build_ri_b_tensor(j2c, e3c, precision="fp16")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="precision"):
        build_ri_b_tensor(j2c, e3c, precision=True)  # type: ignore[arg-type]

    # 2. RHFConfig accepts explicit mlx_fp32, rejects bogus, and auto never selects mlx_fp32.
    cfg_fp32 = RHFConfig(backend="mlx_fp32")
    assert cfg_fp32.backend == "mlx_fp32"
    with pytest.raises(ValueError, match="backend"):
        RHFConfig(backend="bogus")  # type: ignore[arg-type]

    # Auto stays on cpu or ozaki only (never auto-selects mlx_fp32).
    assert plan_exchange(RHFConfig(backend="auto"), 2048, 256, (100,))[0] in ("cpu", "ozaki")

    # 3. Fail-closed checks when Metal is unavailable.
    ri_h2o = build_ri_integrals(h2o, "sto-3g", aux_basis="def2-svp-jkfit")
    with monkeypatch.context() as patch:
        patch.setattr(mx.metal, "is_available", lambda: False)
        with pytest.raises(RuntimeError, match="Metal"):
            build_ri_b_tensor(j2c, e3c, backend="metal", precision="fp32")
        with pytest.raises(RuntimeError, match="Metal"):
            build_ri_b_tensor(j2c, e3c, backend="metal", precision="fp64")
        with pytest.raises(RuntimeError, match="Metal"):
            run_rhf(ri_h2o, config=RHFConfig(backend="mlx_fp32"))
        with pytest.raises(RuntimeError, match="Metal"):
            build_coulomb_metal_df64(b_cpu, np.eye(orb.n_ao, dtype=np.float64))

    # 4. build_coulomb_metal_df64 CPU fallback on zero, extreme, and multi-scale aux rows.
    z_dens = np.zeros((orb.n_ao, orb.n_ao), dtype=np.float64)
    np.testing.assert_array_equal(build_coulomb_metal_df64(b_cpu, z_dens), z_dens)
    big_dens = np.eye(orb.n_ao, dtype=np.float64) * 1e160
    b_flat = b_cpu.reshape(b_cpu.shape[0], -1)
    j_ref_big = ((b_flat @ big_dens.ravel()) @ b_flat).reshape(orb.n_ao, orb.n_ao)
    j_ref_big = 0.5 * (j_ref_big + j_ref_big.T)
    np.testing.assert_allclose(build_coulomb_metal_df64(b_cpu, big_dens), j_ref_big, rtol=1e-12)

    # 4b. FP32 operand magnitude guard prevents float32 subnormal underflow to 0.0.
    eye_aux = np.eye(2, dtype=np.float64)
    tiny_eri = np.ones((2, 4), dtype=np.float64) * 1e-25
    with monkeypatch.context() as patch:
        patch.setattr(_mp2_metal_mod, "ensure_metal_fp32_available", lambda: None)
        got_tiny = contract_ri_b_metal(eye_aux, tiny_eri, precision="fp32")
    np.testing.assert_allclose(got_tiny, tiny_eri, rtol=1e-12, atol=0.0)
    assert np.all(got_tiny > 0.0)

    # 5. run_uhf forbids ERI build options with prebuilt RIIntegrals.
    for kw in (
        {"schwarz_tol": 1e-10},
        {"eri_precision": "fp32"},
        {"eri_backend": "cpu"},
    ):
        with pytest.raises(ValueError, match="prebuilt RIIntegrals"):
            run_uhf(ri_h2o, **kw)  # type: ignore[arg-type]

    # 6. Verify schwarz_tol, eri_precision, eri_backend forwarding across SCF and MP2 drivers.
    captured: list[tuple[str, float, str, str]] = []
    orig_build = _integrals_mod.build_ri_integrals

    def _make_spy(tag: str):
        def _spy(*args, **kwargs):
            captured.append(
                (
                    tag,
                    float(kwargs["schwarz_tol"]),
                    str(kwargs["eri_precision"]),
                    str(kwargs["eri_backend"]),
                )
            )
            return orig_build(*args, **kwargs)

        return _spy

    with monkeypatch.context() as patch:
        patch.setattr(_rhf_mod, "build_ri_integrals", _make_spy("ri_rhf"))
        patch.setattr(_mp2_mod, "build_ri_integrals", _make_spy("ri_mp2"))
        patch.setattr(_uhf_mod, "build_ri_integrals", _make_spy("uhf"))
        patch.setattr(_ump2_mod, "build_ri_integrals", _make_spy("ri_ump2"))

        run_ri_rhf(
            h2o,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            config=_TIGHT_RHF,
            schwarz_tol=1e-9,
            eri_precision="fp32",
            eri_backend="cpu",
        )
        run_ri_mp2(
            h2o,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            rhf_config=_TIGHT_RHF,
            mp2_config=RIMP2Config(backend="cpu"),
            schwarz_tol=2e-9,
            eri_precision="fp32",
            eri_backend="cpu",
        )
        run_uhf(
            ch2,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            config=_TIGHT_UHF,
            schwarz_tol=3e-9,
            eri_precision="fp32",
            eri_backend="cpu",
        )
        run_ri_uhf(
            ch2,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            config=_TIGHT_UHF,
            schwarz_tol=4e-9,
            eri_precision="fp32",
            eri_backend="cpu",
        )
        run_ri_ump2(
            ch2,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            uhf_config=_TIGHT_UHF,
            ump2_config=RIUMP2Config(backend="cpu"),
            schwarz_tol=5e-9,
            eri_precision="fp32",
            eri_backend="cpu",
        )

    assert captured == [
        ("ri_rhf", 1e-9, "fp32", "cpu"),
        ("ri_mp2", 2e-9, "fp32", "cpu"),
        ("uhf", 3e-9, "fp32", "cpu"),
        ("uhf", 4e-9, "fp32", "cpu"),
        ("ri_ump2", 5e-9, "fp32", "cpu"),
    ]


@pytest.mark.gpu
def test_gpu_build_coulomb_metal_df64_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ~48-bit double-float Coulomb J helper on Metal with scaling and range guards."""

    _require_metal()
    h2co = _sys_from_atoms(_H2CO_ANGSTROM)
    ri = build_ri_integrals(h2co, "def2-svp", aux_basis="def2-svp-jkfit")
    rhf = run_rhf(ri, config=_TIGHT_RHF)
    b_tensor = ri.b_tensor
    b_flat = b_tensor.reshape(ri.n_aux, -1)
    dens = rhf.density_matrix

    j_cpu = ((b_flat @ dens.ravel()) @ b_flat).reshape(ri.n_ao, ri.n_ao)
    j_cpu = 0.5 * (j_cpu + j_cpu.T)

    # Single-slab and forced multi-slab parity.
    j_gpu = build_coulomb_metal_df64(b_tensor, dens)
    np.testing.assert_allclose(j_gpu, j_cpu, rtol=1e-12, atol=1e-12)

    with monkeypatch.context() as patch:
        patch.setattr(_mp2_metal_mod, "_COULOMB_DF64_SLAB_CAP_BYTES", 256 << 10)
        j_stream = build_coulomb_metal_df64(b_tensor, dens)
    np.testing.assert_allclose(j_stream, j_cpu, rtol=1e-12, atol=1e-12)

    # Multi-scale aux rows (ratio 1e-24) fall back cleanly without underflowing to 0.0.
    b_ms = np.zeros((2, 2, 2), dtype=np.float64)
    b_ms[0, 0, 0] = 1.0
    b_ms[1, 1, 1] = 1e-24
    d_ms = np.eye(2, dtype=np.float64)
    j_ms = build_coulomb_metal_df64(b_ms, d_ms)
    assert j_ms[0, 0] == pytest.approx(1.0, rel=1e-12)
    assert j_ms[1, 1] == pytest.approx(1e-48, rel=1e-12)

    # Power-of-two exponent scaling accuracy across 30 orders of magnitude.
    for scale_d, scale_b in ((1e-15, 1.0), (1e15, 1.0), (1.0, 1e-12)):
        j_ref_s = j_cpu * (scale_d * scale_b * scale_b)
        j_gpu_s = build_coulomb_metal_df64(b_tensor * scale_b, dens * scale_d)
        np.testing.assert_allclose(
            j_gpu_s, j_ref_s, rtol=1e-12, atol=1e-12 * max(1.0, abs(scale_d))
        )


@pytest.mark.gpu
def test_gpu_build_ri_b_tensor_metal_fp64_and_fp32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Metal build_ri_b_tensor on both Cholesky and eigh paths in fp64 and fp32."""

    _require_metal()
    h2co = _sys_from_atoms(_H2CO_ANGSTROM)
    orb = load_basis(h2co, "def2-svp")
    aux = load_basis(h2co, "def2-svp-jkfit")
    j2c = compute_eri_2c(aux)
    e3c = compute_eri_3c(orb, aux, backend="cpu")

    # Well-conditioned Cholesky path and rank-reduced eigh paths (well- vs ill-conditioned).
    b_chol_cpu = build_ri_b_tensor(j2c, e3c, lindep=1e-12, backend="cpu")
    b_eigh_well_cpu = build_ri_b_tensor(j2c, e3c, lindep=0.5, backend="cpu")
    b_eigh_ill_cpu = build_ri_b_tensor(j2c, e3c, lindep=1e-2, backend="cpu")

    # Verify Metal FP32 runs contract_ri_b_metal on well-conditioned Cholesky and eigh,
    # refuses ill-conditioned eigh (eval_ratio < 1e-3), and refuses tiny operands (no underflow).
    j2c_well = j2c + 5.0 * np.eye(j2c.shape[0], dtype=np.float64)
    b_well_cpu = build_ri_b_tensor(j2c_well, e3c, lindep=1e-12, backend="cpu")
    orig_contract = _integrals_mod.contract_ri_b_metal
    contract_precisions: list[str] = []

    def _spy_contract(*args, **kwargs):
        contract_precisions.append(str(kwargs.get("precision", "fp64")))
        return orig_contract(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_integrals_mod, "contract_ri_b_metal", _spy_contract)
        b_well_f32 = build_ri_b_tensor(
            j2c_well, e3c, lindep=1e-12, backend="metal", precision="fp32"
        )
        b_eigh_well_f32 = build_ri_b_tensor(
            j2c, e3c, lindep=0.5, backend="metal", precision="fp32"
        )
        b_eigh_ill_f32 = build_ri_b_tensor(
            j2c, e3c, lindep=1e-2, backend="metal", precision="fp32"
        )
        b_tiny_f32 = build_ri_b_tensor(
            j2c_well, e3c * 1e-25, lindep=1e-12, backend="metal", precision="fp32"
        )
    assert contract_precisions[:2] == ["fp32", "fp32"]
    assert all(p != "fp32" for p in contract_precisions[2:])
    np.testing.assert_allclose(b_well_f32, b_well_cpu, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(b_eigh_well_f32, b_eigh_well_cpu, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(b_eigh_ill_f32, b_eigh_ill_cpu, rtol=1e-11, atol=1e-11)
    b_tiny_ref = b_well_cpu * 1e-25
    np.testing.assert_allclose(
        b_tiny_f32,
        b_tiny_ref,
        rtol=1e-11,
        atol=1e-11 * float(np.max(np.abs(b_tiny_ref))),
    )
    assert float(np.max(np.abs(b_tiny_f32))) > 1e-27

    b_chol_f32 = build_ri_b_tensor(j2c, e3c, lindep=1e-12, backend="metal", precision="fp32")
    np.testing.assert_allclose(b_chol_f32, b_chol_cpu, rtol=1e-4, atol=1e-4)

    if _has_ozaki_gpu():
        contract_precisions.clear()
        with metal_device(monkeypatch), monkeypatch.context() as patch:
            patch.setattr(_integrals_mod, "contract_ri_b_metal", _spy_contract)
            # backend="auto", precision="fp64" keeps Cholesky on backward-stable solve_triangular.
            b_auto_well = build_ri_b_tensor(
                j2c_well, e3c, lindep=1e-12, backend="auto", precision="fp64"
            )
            # Explicit backend="metal", precision="fp64" contracts well-conditioned Cholesky + eigh.
            b_well_f64 = build_ri_b_tensor(
                j2c_well, e3c, lindep=1e-12, backend="metal", precision="fp64"
            )
            b_chol_f64 = build_ri_b_tensor(
                j2c, e3c, lindep=1e-12, backend="metal", precision="fp64"
            )
            b_eigh_f64 = build_ri_b_tensor(
                j2c, e3c, lindep=1e-2, backend="metal", precision="fp64"
            )
        np.testing.assert_array_equal(b_auto_well, b_well_cpu)
        assert contract_precisions == ["fp64", "fp64"]
        np.testing.assert_allclose(b_well_f64, b_well_cpu, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(b_chol_f64, b_chol_cpu, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(b_eigh_f64, b_eigh_ill_cpu, rtol=1e-11, atol=1e-11)

    with metal_device(monkeypatch):
        ri_f32 = build_ri_integrals(
            h2co,
            "def2-svp",
            aux_basis="def2-svp-jkfit",
            eri_precision="fp32",
            eri_backend="metal",
        )
        # When 3c-ERI falls back to FP64 CPU, build_ri_b_tensor must stay FP64 too.
        with monkeypatch.context() as patch:
            patch.setattr(_integrals_mod, "can_use_metal_eri_3c", lambda *a, **k: False)
            ri_fb = build_ri_integrals(
                h2co,
                "def2-svp",
                aux_basis="def2-svp-jkfit",
                eri_precision="fp32",
                eri_backend="metal",
            )
    assert ri_f32.eri_precision == "fp32"
    assert ri_fb.eri_precision == "fp64"
    ri_f64 = build_ri_integrals(h2co, "def2-svp", aux_basis="def2-svp-jkfit", eri_backend="cpu")
    np.testing.assert_allclose(ri_fb.b_tensor, ri_f64.b_tensor, rtol=1e-11, atol=1e-11)
    e_f64 = run_rhf(ri_f64, config=_TIGHT_RHF).total_energy
    e_f32 = run_rhf(ri_f32, config=_TIGHT_RHF).total_energy
    assert abs(e_f32 - e_f64) < 1e-4


@pytest.mark.gpu
def test_gpu_rhf_uhf_metal_fp32_and_ozaki_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify RHF mlx_fp32 (resident/streaming/init density) and RHF/UHF Ozaki Metal J+K."""

    _require_metal()
    h2co = _sys_from_atoms(_H2CO_ANGSTROM)
    ri_h2co = build_ri_integrals(h2co, "def2-svp", aux_basis="def2-svp-jkfit")
    rhf_cpu = run_rhf(ri_h2co, config=_TIGHT_RHF)
    assert rhf_cpu.converged

    # 1. RHF explicit mlx_fp32 (resident, explicit initial_density, and forced streaming).
    rhf_f32 = run_rhf(
        ri_h2co,
        config=RHFConfig(backend="mlx_fp32", energy_tol=1e-8, density_tol=1e-6, grad_tol=1e-5),
    )
    assert rhf_f32.converged
    assert rhf_f32.backend_used == "mlx_fp32"
    assert abs(rhf_f32.total_energy - rhf_cpu.total_energy) < 1e-5

    rhf_f32_init = run_rhf(
        ri_h2co,
        config=RHFConfig(backend="mlx_fp32", energy_tol=1e-8, density_tol=1e-6, grad_tol=1e-5),
        initial_density=rhf_cpu.density_matrix,
    )
    assert rhf_f32_init.converged
    assert abs(rhf_f32_init.total_energy - rhf_cpu.total_energy) < 1e-5

    with monkeypatch.context() as patch:
        patch.setattr(_rhf_mod, "_RHF_GPU_FP32_RESIDENT_CAP_BYTES", 1024)
        patch.setattr(_rhf_mod, "_RHF_GPU_FP32_SLAB_CAP_BYTES", 256 << 10)
        rhf_f32_stream = run_rhf(
            ri_h2co,
            config=RHFConfig(
                backend="mlx_fp32", energy_tol=1e-8, density_tol=1e-6, grad_tol=1e-5
            ),
        )
    assert rhf_f32_stream.converged
    assert abs(rhf_f32_stream.total_energy - rhf_cpu.total_energy) < 1e-5

    # 1b. Minimal H2 STO-3G (n_ao=2, n_occ=1) under explicit RHFConfig(backend="mlx_fp32").
    h2 = MolecularSystem.from_positions(
        ["H", "H"], [(0.0, 0.0, 0.0), (0.0, 0.0, 1.4)], unit="bohr"
    )
    ri_h2 = build_ri_integrals(h2, "sto-3g", aux_basis="def2-svp-jkfit")
    rhf_h2_cpu = run_rhf(ri_h2, config=_TIGHT_RHF)
    rhf_h2_f32 = run_rhf(
        ri_h2,
        config=RHFConfig(backend="mlx_fp32", energy_tol=1e-8, density_tol=1e-6, grad_tol=1e-5),
    )
    assert rhf_h2_f32.converged and rhf_h2_f32.backend_used == "mlx_fp32"
    assert abs(rhf_h2_f32.total_energy - rhf_h2_cpu.total_energy) < 1e-5

    # 2. RHF and UHF Ozaki-II exact binary64 Coulomb + Ozaki exchange and fallback GemmInfo.
    if _has_ozaki_gpu():
        with metal_device(monkeypatch):
            rhf_oz = run_rhf(
                ri_h2co,
                config=RHFConfig(
                    backend="ozaki",
                    energy_tol=1e-11,
                    density_tol=1e-9,
                    grad_tol=1e-9,
                    ozaki_min_dim=0,
                    ozaki_min_ops=0,
                ),
            )
            assert rhf_oz.converged and rhf_oz.backend_used == "ozaki"
            assert rhf_oz.gemm_info and all(g.route == "gpu" for g in rhf_oz.gemm_info)
            assert abs(rhf_oz.total_energy - rhf_cpu.total_energy) < 1e-11

            rhf_oz_init = run_rhf(
                ri_h2co,
                config=RHFConfig(
                    backend="ozaki",
                    energy_tol=1e-11,
                    density_tol=1e-9,
                    grad_tol=1e-9,
                    ozaki_min_dim=0,
                    ozaki_min_ops=0,
                ),
                initial_density=rhf_cpu.density_matrix,
            )
            assert rhf_oz_init.converged
            assert abs(rhf_oz_init.total_energy - rhf_cpu.total_energy) < 1e-11

            # Explicit ozaki initial_density fallback to BLAS still records GemmInfo.
            rhf_oz_fb = run_rhf(
                ri_h2co,
                config=RHFConfig(
                    backend="ozaki",
                    energy_tol=1e-11,
                    density_tol=1e-9,
                    grad_tol=1e-9,
                    ozaki_min_dim=10000,
                    ozaki_min_ops=0,
                ),
                initial_density=rhf_cpu.density_matrix,
            )
            assert rhf_oz_fb.converged
            assert rhf_oz_fb.gemm_info and any(g.route == "blas" for g in rhf_oz_fb.gemm_info)

            ch2 = _sys_from_atoms(_CH2_ANGSTROM, spin=2)
            ri_ch2 = build_ri_integrals(ch2, "def2-svp", aux_basis="def2-svp-jkfit")
            uhf_cpu = run_uhf(ri_ch2, spin=2, config=_TIGHT_UHF)
            uhf_oz = run_uhf(
                ri_ch2,
                spin=2,
                config=UHFConfig(
                    backend="ozaki",
                    energy_tol=1e-11,
                    density_tol=1e-9,
                    grad_tol=1e-9,
                    ozaki_min_dim=0,
                    ozaki_min_ops=0,
                ),
            )
            assert uhf_oz.converged and uhf_oz.backend_used == "ozaki"
            assert uhf_oz.gemm_info and all(g.route == "gpu" for g in uhf_oz.gemm_info)
            assert abs(uhf_oz.total_energy - uhf_cpu.total_energy) < 1e-11

            uhf_oz_init = run_uhf(
                ri_ch2,
                spin=2,
                config=UHFConfig(
                    backend="ozaki",
                    energy_tol=1e-11,
                    density_tol=1e-9,
                    grad_tol=1e-9,
                    ozaki_min_dim=0,
                    ozaki_min_ops=0,
                ),
                initial_density=(uhf_cpu.density_matrix_alpha, uhf_cpu.density_matrix_beta),
            )
            assert uhf_oz_init.converged
            assert abs(uhf_oz_init.total_energy - uhf_cpu.total_energy) < 1e-11

            uhf_oz_fb = run_uhf(
                ri_ch2,
                spin=2,
                config=UHFConfig(
                    backend="ozaki",
                    energy_tol=1e-11,
                    density_tol=1e-9,
                    grad_tol=1e-9,
                    ozaki_min_dim=10000,
                    ozaki_min_ops=0,
                ),
                initial_density=(uhf_cpu.density_matrix_alpha, uhf_cpu.density_matrix_beta),
            )
            assert uhf_oz_fb.converged
            assert uhf_oz_fb.gemm_info and any(g.route == "blas" for g in uhf_oz_fb.gemm_info)

            # 1-electron H2+ preserves exact J - K = 0 self-interaction cancellation in UHF ozaki.
            h2_plus = MolecularSystem.from_positions(
                ["H", "H"], [(0.0, 0.0, 0.0), (0.0, 0.0, 2.0)], charge=1, spin=1, unit="bohr"
            )
            ri_h2p = build_ri_integrals(h2_plus, "def2-svp", aux_basis="def2-svp-jkfit")
            uhf_h2p_cpu = run_uhf(ri_h2p, spin=1, config=_TIGHT_UHF)
            uhf_h2p_oz = run_uhf(
                ri_h2p,
                spin=1,
                config=UHFConfig(
                    backend="ozaki",
                    energy_tol=1e-12,
                    density_tol=1e-10,
                    grad_tol=1e-10,
                    ozaki_min_dim=0,
                    ozaki_min_ops=0,
                ),
            )
            assert uhf_h2p_oz.converged
            assert abs(uhf_h2p_oz.total_energy - uhf_h2p_cpu.total_energy) < 1e-12
            h_core_h2p = ri_h2p.kinetic + ri_h2p.nuclear
            c_occ_h2p = uhf_h2p_oz.mo_coefficients_alpha[:, :1]
            np.testing.assert_allclose(
                uhf_h2p_oz.fock_matrix_alpha @ c_occ_h2p,
                h_core_h2p @ c_occ_h2p,
                atol=1e-12,
            )
            f_diff_h2p = uhf_h2p_oz.fock_matrix_alpha - h_core_h2p
            e_si = float(np.sum(uhf_h2p_oz.density_matrix_alpha * f_diff_h2p))
            assert abs(e_si) < 1e-12
            np.testing.assert_allclose(
                uhf_h2p_oz.fock_matrix_alpha,
                uhf_h2p_cpu.fock_matrix_alpha,
                atol=1e-12,
            )


@pytest.mark.gpu
def test_gpu_mp2_ump2_metal_b_iap_and_driver_eri_passthrough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Metal _build_b_iap in MP2/UMP2 and end-to-end ERI pass-through + cache limits."""

    _require_metal()
    sentinel_cache = 321 << 20
    sentinel_mem = 654 << 20
    orig_cache = mx.set_cache_limit(sentinel_cache)
    orig_mem = mx.set_memory_limit(sentinel_mem)
    try:
        h2co = _sys_from_atoms(_H2CO_ANGSTROM)
        ch2 = _sys_from_atoms(_CH2_ANGSTROM, spin=2)
        ri_h2co = build_ri_integrals(h2co, "def2-svp", aux_basis="def2-svp-jkfit")
        rhf_h2co = run_rhf(ri_h2co, config=_TIGHT_RHF)
        mp2_cpu = run_rimp2(rhf_h2co, ri_h2co, config=RIMP2Config(backend="cpu"))

        # 1. Explicit mlx_fp32 RI-MP2 builds b_iap on Metal GPU (never calls CPU _build_b_iap).
        orig_metal_biap = _mp2_mod._build_spin_b_iap_metal
        metal_biap_calls = 0

        def _spy_metal_biap(*args, **kwargs):
            nonlocal metal_biap_calls
            metal_biap_calls += 1
            assert kwargs.get("return_gpu") is True
            return orig_metal_biap(*args, **kwargs)

        def _fail_cpu_biap(*args, **kwargs):
            pytest.fail("CPU _build_b_iap must not run for explicit mlx_fp32 RI-MP2")

        with monkeypatch.context() as patch:
            patch.setattr(_mp2_mod, "_build_spin_b_iap_metal", _spy_metal_biap)
            patch.setattr(_mp2_mod, "_build_b_iap", _fail_cpu_biap)
            mp2_f32 = run_rimp2(rhf_h2co, ri_h2co, config=RIMP2Config(backend="mlx_fp32"))
        assert metal_biap_calls == 1
        assert mp2_f32.backend_used == "mlx_fp32"
        assert abs(mp2_f32.correlation_energy - mp2_cpu.correlation_energy) < 1e-5

        # 2. Explicit ozaki RI-MP2 and RI-UMP2 use _build_b_iap_ozaki and keep gemm_info clean.
        if _has_ozaki_gpu():
            ri_ch2 = build_ri_integrals(ch2, "def2-svp", aux_basis="def2-svp-jkfit")
            uhf_ch2 = run_uhf(ri_ch2, spin=2, config=_TIGHT_UHF)
            ump2_cpu = run_riump2(uhf_ch2, ri_ch2, config=RIUMP2Config(backend="cpu"))

            orig_oz_mp2 = _mp2_mod._build_b_iap_ozaki
            orig_oz_ump2 = _ump2_mod._build_b_iap_ozaki
            oz_calls = [0, 0]

            def _spy_oz_mp2(*args, **kwargs):
                oz_calls[0] += 1
                return orig_oz_mp2(*args, **kwargs)

            def _spy_oz_ump2(*args, **kwargs):
                oz_calls[1] += 1
                return orig_oz_ump2(*args, **kwargs)

            with metal_device(monkeypatch), monkeypatch.context() as patch:
                patch.setattr(_mp2_mod, "_build_b_iap_ozaki", _spy_oz_mp2)
                patch.setattr(_ump2_mod, "_build_b_iap_ozaki", _spy_oz_ump2)
                mp2_oz = run_rimp2(
                    rhf_h2co,
                    ri_h2co,
                    config=RIMP2Config(backend="ozaki", ozaki_min_dim=0, ozaki_min_ops=0),
                )
                ump2_oz = run_riump2(
                    uhf_ch2,
                    ri_ch2,
                    config=RIUMP2Config(backend="ozaki", ozaki_min_dim=0, ozaki_min_ops=0),
                )
            assert oz_calls[0] == 1 and oz_calls[1] == 2
            assert mp2_oz.gemm_info and all(
                g.route == "gpu" and g.reason == "prepacked Metal 4" for g in mp2_oz.gemm_info
            )
            assert ump2_oz.gemm_info and all(
                g.route == "gpu" and g.reason == "prepacked Metal 4" for g in ump2_oz.gemm_info
            )
            assert abs(mp2_oz.correlation_energy - mp2_cpu.correlation_energy) < 1e-11
            assert abs(ump2_oz.correlation_energy - ump2_cpu.correlation_energy) < 1e-11

            # H2+ (n_alpha=1, n_beta=0) Ozaki half-transform parity (active alpha + empty beta).
            h2_plus = MolecularSystem.from_positions(
                ["H", "H"], [(0.0, 0.0, 0.0), (0.0, 0.0, 2.0)], charge=1, spin=1, unit="bohr"
            )
            ri_h2p = build_ri_integrals(h2_plus, "def2-svp", aux_basis="def2-svp-jkfit")
            uhf_h2p = run_uhf(ri_h2p, spin=1, config=_TIGHT_UHF)
            c_occ_a = uhf_h2p.mo_coefficients_alpha[:, :1]
            c_vir_a = uhf_h2p.mo_coefficients_alpha[:, 1:]
            c_occ_b = uhf_h2p.mo_coefficients_beta[:, :0]
            c_vir_b = uhf_h2p.mo_coefficients_beta[:, 0:]
            b_iap_a_cpu = _ump2_mod._build_spin_b_iap(ri_h2p.b_tensor, c_occ_a, c_vir_a)
            with metal_device(monkeypatch):
                b_iap_a_oz = _build_b_iap_ozaki(
                    ri_h2p.b_tensor, c_occ_a, c_vir_a, min_dim=0, min_ops=0
                )
                b_iap_b_oz = _build_b_iap_ozaki(
                    ri_h2p.b_tensor, c_occ_b, c_vir_b, min_dim=0, min_ops=0
                )
                ump2_h2p_oz = run_riump2(
                    uhf_h2p,
                    ri_h2p,
                    config=RIUMP2Config(backend="ozaki", ozaki_min_dim=0, ozaki_min_ops=0),
                )
            np.testing.assert_allclose(b_iap_a_oz, b_iap_a_cpu, rtol=1e-12, atol=1e-12)
            assert b_iap_b_oz.shape == (0, uhf_h2p.n_mo, ri_h2p.n_aux)
            assert ump2_h2p_oz.correlation_energy == 0.0

        # 3. End-to-end eri_precision="fp32", eri_backend="metal", schwarz_tol=1e-12 pass-through
        # with spies proving Metal 3c-ERI kernels actually ran across all 9 drivers.
        orig_int_eri3c = _integrals_mod.compute_eri_3c_metal
        orig_grad_eri3c = _grad_metal_mod.compute_eri_3c_metal
        int_eri3c_calls: list[float] = []
        grad_eri3c_calls: list[float] = []

        def _spy_int_eri3c(*args, **kwargs):
            int_eri3c_calls.append(float(kwargs.get("schwarz_tol", -1.0)))
            return orig_int_eri3c(*args, **kwargs)

        def _spy_grad_eri3c(*args, **kwargs):
            grad_eri3c_calls.append(float(kwargs.get("schwarz_tol", -1.0)))
            return orig_grad_eri3c(*args, **kwargs)

        with metal_device(monkeypatch), monkeypatch.context() as patch:
            patch.setattr(_integrals_mod, "compute_eri_3c_metal", _spy_int_eri3c)
            patch.setattr(_grad_metal_mod, "compute_eri_3c_metal", _spy_grad_eri3c)
            r_rhf = run_ri_rhf(
                h2co,
                "sto-3g",
                aux_basis="def2-svp-jkfit",
                eri_precision="fp32",
                eri_backend="metal",
                schwarz_tol=1e-12,
            )
            r_mp2 = run_ri_mp2(
                h2co,
                "sto-3g",
                aux_basis="def2-svp-jkfit",
                mp2_config=RIMP2Config(backend="mlx_fp32"),
                eri_precision="fp32",
                eri_backend="metal",
                schwarz_tol=1e-12,
            )
            r_uhf = run_ri_uhf(
                ch2,
                "sto-3g",
                aux_basis="def2-svp-jkfit",
                config=UHFConfig(
                    backend="mlx_fp32",
                    energy_tol=1e-8,
                    density_tol=1e-6,
                    grad_tol=1e-5,
                ),
                eri_precision="fp32",
                eri_backend="metal",
                schwarz_tol=1e-12,
            )
            r_ump2 = run_ri_ump2(
                ch2,
                "sto-3g",
                aux_basis="def2-svp-jkfit",
                ump2_config=RIUMP2Config(backend="mlx_fp32"),
                eri_precision="fp32",
                eri_backend="metal",
                schwarz_tol=1e-12,
            )
            r_cis = run_ri_cis(
                h2co,
                "sto-3g",
                aux_basis="def2-svp-jkfit",
                n_roots=2,
                eri_precision="fp32",
                eri_backend="metal",
                schwarz_tol=1e-12,
                backend="metal",
            )
            g_rhf = run_rhf_gradient(
                h2co,
                "sto-3g",
                aux_basis="def2-svp-jkfit",
                eri_precision="fp32",
                eri_backend="metal",
                schwarz_tol=1e-12,
                backend="metal",
            )
            g_cis = run_ri_cis_gradient(
                h2co,
                "sto-3g",
                aux_basis="def2-svp-jkfit",
                state_index=1,
                eri_precision="fp32",
                eri_backend="metal",
                schwarz_tol=1e-12,
                backend="metal",
            )
            pos_ang = mx.array(h2co.positions_bohr * BOHR_TO_ANGSTROM, dtype=mx.float32)
            qc_ft = QCForceTerm(
                h2co.symbols,
                "sto-3g",
                aux_basis="def2-svp-jkfit",
                method="ri-rhf",
                eri_precision="fp32",
                eri_backend="metal",
                schwarz_tol=1e-12,
                backend="metal",
            )
            cis_ft = CISForceTerm(
                h2co.symbols,
                "sto-3g",
                aux_basis="def2-svp-jkfit",
                state_index=1,
                eri_precision="fp32",
                eri_backend="metal",
                schwarz_tol=1e-12,
                backend="metal",
            )
            e_qc, f_qc = qc_ft.energy_forces(pos_ang)
            e_cis, f_cis = cis_ft.energy_forces(pos_ang)

        assert len(int_eri3c_calls) == 5
        assert len(grad_eri3c_calls) == 4
        assert all(t == pytest.approx(1e-12) for t in int_eri3c_calls + grad_eri3c_calls)

        assert r_rhf.converged and r_uhf.converged
        assert np.isfinite(r_mp2.total_energy) and np.isfinite(r_ump2.total_energy)
        assert r_cis.converged and g_cis.cphf_converged
        assert np.all(np.isfinite(g_rhf.gradient)) and np.all(np.isfinite(g_cis.gradient))
        assert np.isfinite(float(e_qc.item())) and np.all(np.isfinite(np.asarray(f_qc)))
        assert np.isfinite(float(e_cis.item())) and np.all(np.isfinite(np.asarray(f_cis)))

        assert mx.set_cache_limit(sentinel_cache) == sentinel_cache
        assert mx.set_memory_limit(sentinel_mem) == sentinel_mem
        mx.clear_cache()
        assert mx.get_active_memory() < (8 << 20)
    finally:
        mx.set_cache_limit(orig_cache)
        mx.set_memory_limit(orig_mem)
