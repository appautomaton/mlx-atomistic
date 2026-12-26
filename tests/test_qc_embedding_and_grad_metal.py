"""CPU contract and Metal GPU parity tests for QM/MM embedding, CPHF, and gradients."""

from __future__ import annotations

import contextlib
import inspect
import re

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.qc._embedding_metal as _emb_metal_mod
import mlx_atomistic.qc._grad_metal as _grad_metal_mod
import mlx_atomistic.qc.excited as _excited_mod
import mlx_atomistic.qc.excited_grad as _excited_grad_mod
import mlx_atomistic.qc.grad as _grad_mod
import mlx_atomistic.qc.integrals as _integrals_mod
from mlx_atomistic.qc import (
    BasisSet,
    BasisShell,
    CISForceTerm,
    MolecularSystem,
    PointChargeField,
    QCForceTerm,
    RHFConfig,
    RHFGradientConfig,
    RIIntegrals,
    RIMP2Config,
    RIMP2GradientConfig,
    RIUMP2Config,
    RIUMP2GradientConfig,
    UHFConfig,
    UHFGradientConfig,
    build_ri_integrals,
    compute_point_charge_attraction,
    contract_point_charge_gradients,
    load_basis,
    run_rhf,
    run_rhf_gradient,
    run_ri_adc2,
    run_ri_cis,
    run_ri_cis_d,
    run_ri_cis_gradient,
    run_ri_uadc2,
    run_ri_ucis,
    run_rimp2_gradient,
    run_riump2_gradient,
    run_uhf,
    run_uhf_gradient,
)
from mlx_atomistic.qc._embedding_metal import resolve_embedding_backend
from mlx_atomistic.qc._grad_metal import (
    ClosedShellCPHFMetalOperator,
    OpenShellCPHFMetalOperator,
    compute_eri_3c_for_grad,
    contract_eri_3c_gradient_metal,
    resolve_grad_backend,
)
from mlx_atomistic.qc._gto_grad_kernels import contract_eri_3c_gradient
from mlx_atomistic.qc._spherical import n_cart
from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM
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
        BasisShell(
            0,
            c0,
            0,
            np.array([120.0, 18.0, 2.5]),
            np.array([0.15, 0.45, 0.55]),
            spherical=spherical,
        ),
        BasisShell(0, c0, 1, np.array([3.2, 0.75]), np.array([0.5, 0.6]), spherical=spherical),
        BasisShell(0, c0, 2, np.array([1.8, 0.45]), np.array([0.6, 0.5]), spherical=spherical),
        BasisShell(0, c0, 3, np.array([1.15]), np.array([1.0]), spherical=spherical),
        BasisShell(1, c1, 0, np.array([40.0, 4.2]), np.array([0.3, 0.75]), spherical=spherical),
        BasisShell(1, c1, 1, np.array([2.1, 0.55]), np.array([0.45, 0.65]), spherical=spherical),
        BasisShell(1, c1, 2, np.array([1.3]), np.array([1.0]), spherical=spherical),
        BasisShell(1, c1, 3, np.array([0.85]), np.array([1.0]), spherical=spherical),
    )
    n_ao = sum(
        (2 * sh.angular_momentum + 1) if spherical else n_cart(sh.angular_momentum)
        for sh in shells
    )
    return BasisSet(
        name="synthetic-spdf",
        role="orbital",
        spherical=spherical,
        shells=shells,
        n_ao=n_ao,
        max_l=3,
    )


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
    with pytest.raises(ValueError, match="backend"):
        compute_eri_3c_for_grad(orb, aux, backend="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="precision"):
        compute_eri_3c_for_grad(orb, aux, precision="fp16")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="eri_precision"):
        RIIntegrals(
            overlap=np.eye(1),
            kinetic=np.eye(1),
            nuclear=-np.eye(1),
            b_tensor=np.ones((1, 1, 1)),
            nuclear_repulsion_energy=0.0,
            n_electrons=1,
            eri_precision="fp16",  # type: ignore[arg-type]
        )
    for cfg_cls in (
        RHFGradientConfig,
        RIMP2GradientConfig,
        UHFGradientConfig,
        RIUMP2GradientConfig,
    ):
        with pytest.raises(ValueError, match="backend"):
            cfg_cls(backend="bogus")  # type: ignore[arg-type]

    if mx.metal.is_available():
        b_small = np.ones((2, 2, 2), dtype=np.float64)
        with pytest.raises(ValueError, match="resident_cap_bytes"):
            ClosedShellCPHFMetalOperator(b_small, resident_cap_bytes=True)
        with pytest.raises(ValueError, match="stream_slab_bytes"):
            OpenShellCPHFMetalOperator(b_small, stream_slab_bytes=False)

    # Under CPU default device, build_ri_integrals(eri_precision="fp32", eri_backend="metal")
    # falls back to CPU float64 for 3c-ERIs and records eri_precision="fp64".
    ri_cpu_fallback = build_ri_integrals(
        h2o,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        eri_precision="fp32",
        eri_backend="metal",
    )
    assert ri_cpu_fallback.eri_precision == "fp64"

    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    # Fail closed even on empty point-charge fields when backend="metal".
    with pytest.raises(RuntimeError, match="Metal"):
        compute_point_charge_attraction(empty_pc, orb, backend="metal")
    with pytest.raises(RuntimeError, match="Metal"):
        contract_point_charge_gradients(h2o, orb, empty_pc, dens, backend="metal")
    with pytest.raises(RuntimeError, match="Metal"):
        contract_eri_3c_gradient(orb, aux, gamma, backend="metal")
    with pytest.raises(RuntimeError, match="Metal"):
        compute_eri_3c_for_grad(orb, aux, precision="fp64", backend="metal")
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


def test_vacuum_embedding_validates_device_even_for_an_empty_field(monkeypatch):
    system = _sys_from_atoms(_H2O_ANGSTROM)
    basis = load_basis(system, "sto-3g")
    vacuum = build_ri_integrals(system, basis, eri_backend="cpu")
    empty = PointChargeField(np.empty((0, 3)), np.empty(0))
    with pytest.raises(ValueError, match="backend"):
        vacuum.with_point_charges(system, basis, empty, backend="invalid")
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="Metal"):
        vacuum.with_point_charges(system, basis, empty, backend="metal")


@pytest.mark.gpu
def test_fixed_geometry_embedding_dispatches_real_metal_chunks(monkeypatch):
    """Straddle the 64-charge threshold with whole waters on a Metal default device."""
    system = _sys_from_atoms(_H2O_ANGSTROM)
    basis = load_basis(system, "sto-3g")
    vacuum = build_ri_integrals(system, basis, eri_backend="cpu")
    small = _make_neutral_water_shell_field(21)
    large = _make_neutral_water_shell_field(22)
    calls = []
    evaluate = _emb_metal_mod._eval_r_hat_sum_metal

    def observe(*args, **kwargs):
        value = evaluate(*args, **kwargs)
        calls.append(mx.default_device().type)
        return value

    monkeypatch.setattr(_emb_metal_mod, "_eval_r_hat_sum_metal", observe)
    with metal_device(monkeypatch):
        large_cpu = vacuum.with_point_charges(system, basis, large)
        small_cpu = vacuum.with_point_charges(system, basis, small, backend="auto")
        assert calls == []
        for field, mode, expected in ((large, "auto", large_cpu), (small, "metal", small_cpu)):
            calls.clear()
            got = vacuum.with_point_charges(system, basis, field, backend=mode)
            assert calls and all(device == mx.DeviceType.gpu for device in calls)
            assert got.b_tensor is vacuum.b_tensor
            assert got.nuclear_repulsion_energy == expected.nuclear_repulsion_energy
            np.testing.assert_allclose(
                got.nuclear - vacuum.nuclear,
                expected.nuclear - vacuum.nuclear,
                rtol=1e-5,
                atol=1e-5,
            )


def test_grad_and_force_term_eri_option_validation_and_forwarding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CPU-only ERI option validation, conflict checks, and forwarding."""

    # Verify _exchange_slab_k_gpu resolves _CPHF_EXCH_SCRATCH_CAP_BYTES at call time.
    sig = inspect.signature(_grad_metal_mod._exchange_slab_k_gpu)
    assert sig.parameters["exch_scratch_cap"].default is None

    h2o = _sys_from_atoms(_H2O_ANGSTROM)
    ch2 = _sys_from_atoms(_CH2_TRIPLET_ANGSTROM, spin=2)
    orb = load_basis(h2o, "sto-3g")
    aux = load_basis(h2o, "def2-svp-jkfit")

    # 1. compute_eri_3c_for_grad validates and forwards schwarz_tol on CPU and Metal paths.
    for bad_tol in (-1e-12, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="schwarz_tol"):
            compute_eri_3c_for_grad(orb, aux, schwarz_tol=bad_tol, backend="cpu")  # type: ignore[arg-type]

    cpu_seen: list[dict[str, object]] = []
    orig_compute_eri_3c = _integrals_mod.compute_eri_3c

    def _spy_eri_3c(*args, **kwargs):
        cpu_seen.append(dict(kwargs))
        return orig_compute_eri_3c(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_integrals_mod, "compute_eri_3c", _spy_eri_3c)
        e3_cpu = compute_eri_3c_for_grad(
            orb, aux, schwarz_tol=1e-9, precision="fp64", backend="cpu"
        )
    assert len(cpu_seen) == 1
    assert cpu_seen[0]["schwarz_tol"] == pytest.approx(1e-9)

    metal_seen: list[dict[str, object]] = []

    def _stub_eri_3c_metal(*args, **kwargs):
        metal_seen.append(dict(kwargs))
        return e3_cpu

    with monkeypatch.context() as patch:
        patch.setattr(mx.metal, "is_available", lambda: True)
        patch.setattr(_grad_metal_mod, "compute_eri_3c_metal", _stub_eri_3c_metal)
        e3_stub = compute_eri_3c_for_grad(
            orb, aux, schwarz_tol=1e-8, precision="fp32", backend="metal"
        )
    assert e3_stub is e3_cpu
    assert len(metal_seen) == 1
    assert metal_seen[0]["schwarz_tol"] == pytest.approx(1e-8)
    assert metal_seen[0]["precision"] == "fp32"
    assert metal_seen[0]["require_default_gpu"] is False

    # 2. Gradient configs validate schwarz_tol, eri_precision, and eri_backend.
    for cfg_cls in (
        RHFGradientConfig,
        UHFGradientConfig,
        RIMP2GradientConfig,
        RIUMP2GradientConfig,
    ):
        cfg_ok = cfg_cls(schwarz_tol=1e-9, eri_precision="fp32", eri_backend="cpu")
        assert cfg_ok.schwarz_tol == pytest.approx(1e-9)
        assert cfg_ok.eri_precision == "fp32"
        assert cfg_ok.eri_backend == "cpu"
        assert cfg_cls().schwarz_tol is None
        with pytest.raises(ValueError, match="schwarz_tol"):
            cfg_cls(schwarz_tol=-1.0)
        with pytest.raises(ValueError, match="schwarz_tol"):
            cfg_cls(schwarz_tol=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="eri_precision"):
            cfg_cls(eri_precision="fp16")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="eri_backend"):
            cfg_cls(eri_backend="bogus")  # type: ignore[arg-type]

    # Validate exch_scratch_cap rejects bool, non-int, and non-positive values.
    dummy_b = mx.zeros((1, 2, 2), dtype=mx.float32)
    dummy_m = mx.zeros((2, 2), dtype=mx.float32)
    for bad_cap in (False, True, 0, -1, 1.5):
        with pytest.raises(ValueError, match="exch_scratch_cap"):
            _grad_metal_mod._exchange_slab_k_gpu(
                dummy_b,
                dummy_m,
                exch_scratch_cap=bad_cap,  # type: ignore[arg-type]
            )

    # 3. _resolve_grad_eri_options defaults, overrides, prebuilt alignment, and fail-closed Metal.
    assert _grad_mod._resolve_grad_eri_options(
        "cpu", eri_backend=None, eri_precision=None
    ) == ("cpu", "fp64")
    assert _grad_mod._resolve_grad_eri_options(
        "cpu", eri_backend="cpu", eri_precision="fp32"
    ) == ("cpu", "fp32")
    with monkeypatch.context() as patch:
        patch.setattr(mx.metal, "is_available", lambda: True)
        assert _grad_mod._resolve_grad_eri_options(
            "metal", eri_backend=None, eri_precision=None
        ) == ("metal", "fp32")
        assert _grad_mod._resolve_grad_eri_options(
            "metal", eri_backend=None, eri_precision="fp64"
        ) == ("metal", "fp64")
        assert _grad_mod._resolve_grad_eri_options(
            "metal", eri_backend="cpu", eri_precision=None
        ) == ("cpu", "fp64")
        assert _grad_mod._resolve_grad_eri_options(
            "cpu", eri_backend="metal", eri_precision=None
        ) == ("metal", "fp32")
        # Prebuilt integrals align precision and keep fp64 omitted backend on CPU.
        assert _grad_mod._resolve_grad_eri_options(
            "metal", eri_backend=None, eri_precision=None, integrals_eri_precision="fp64"
        ) == ("cpu", "fp64")
        assert _grad_mod._resolve_grad_eri_options(
            "metal", eri_backend=None, eri_precision=None, integrals_eri_precision="fp32"
        ) == ("metal", "fp32")
        assert _grad_mod._resolve_grad_eri_options(
            "cpu", eri_backend=None, eri_precision=None, integrals_eri_precision="fp32"
        ) == ("cpu", "fp32")
        with pytest.raises(ValueError, match="conflicts with prebuilt"):
            _grad_mod._resolve_grad_eri_options(
                "metal", eri_backend=None, eri_precision="fp32", integrals_eri_precision="fp64"
            )
        with pytest.raises(ValueError, match="conflicts with prebuilt"):
            _grad_mod._resolve_grad_eri_options(
                "cpu", eri_backend=None, eri_precision="fp64", integrals_eri_precision="fp32"
            )

    with monkeypatch.context() as patch:
        patch.setattr(mx.metal, "is_available", lambda: False)
        with pytest.raises(RuntimeError, match="Metal"):
            _grad_mod._resolve_grad_eri_options("cpu", eri_backend="metal", eri_precision=None)
        with pytest.raises(RuntimeError, match="Metal"):
            run_rhf_gradient(h2o, "sto-3g", aux_basis="def2-svp-jkfit", eri_backend="metal")
        with pytest.raises(RuntimeError, match="Metal"):
            run_rimp2_gradient(h2o, "sto-3g", aux_basis="def2-svp-jkfit", eri_backend="metal")
        with pytest.raises(RuntimeError, match="Metal"):
            run_uhf_gradient(ch2, "sto-3g", aux_basis="def2-svp-jkfit", eri_backend="metal")
        with pytest.raises(RuntimeError, match="Metal"):
            run_riump2_gradient(ch2, "sto-3g", aux_basis="def2-svp-jkfit", eri_backend="metal")
        with pytest.raises(RuntimeError, match="Metal"):
            run_ri_cis_gradient(h2o, "sto-3g", aux_basis="def2-svp-jkfit", eri_backend="metal")
        with pytest.raises(RuntimeError, match="Metal"):
            QCForceTerm(
                h2o.symbols, "sto-3g", aux_basis="def2-svp-jkfit", eri_backend="metal"
            )
        with pytest.raises(RuntimeError, match="Metal"):
            CISForceTerm(
                h2o.symbols, "sto-3g", aux_basis="def2-svp-jkfit", eri_backend="metal"
            )

    # 4. Direct vs grad_config conflicts raise ValueError across all drivers and ForceTerms.
    # Explicit 1e-12 must also conflict with config 1e-8 (None sentinel distinguishes omission).
    with pytest.raises(ValueError, match="schwarz_tol"):
        run_rhf_gradient(
            h2o,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            grad_config=RHFGradientConfig(schwarz_tol=1e-8),
            schwarz_tol=1e-12,
        )
    with pytest.raises(ValueError, match="schwarz_tol"):
        run_rhf_gradient(
            h2o,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            grad_config=RHFGradientConfig(schwarz_tol=1e-9),
            schwarz_tol=1e-8,
        )
    with pytest.raises(ValueError, match="eri_precision"):
        run_rimp2_gradient(
            h2o,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            grad_config=RIMP2GradientConfig(eri_precision="fp64"),
            eri_precision="fp32",
        )
    with pytest.raises(ValueError, match="eri_backend"):
        run_uhf_gradient(
            ch2,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            grad_config=UHFGradientConfig(eri_backend="cpu"),
            eri_backend="auto",
        )
    with pytest.raises(ValueError, match="schwarz_tol"):
        run_riump2_gradient(
            ch2,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            grad_config=RIUMP2GradientConfig(schwarz_tol=1e-10),
            schwarz_tol=1e-9,
        )
    with pytest.raises(ValueError, match="eri_precision"):
        run_ri_cis_gradient(
            h2o,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            grad_config=RIMP2GradientConfig(eri_precision="fp32"),
            eri_precision="fp64",
        )
    with pytest.raises(ValueError, match="eri_backend"):
        QCForceTerm(
            h2o.symbols,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            grad_config=RHFGradientConfig(eri_backend="cpu"),
            eri_backend="auto",
        )
    with pytest.raises(ValueError, match="schwarz_tol"):
        CISForceTerm(
            h2o.symbols,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            grad_config=RIMP2GradientConfig(schwarz_tol=1e-10),
            schwarz_tol=1e-8,
        )

    # 4b. Prebuilt integrals reject conflicting eri_precision and accept matching eri_precision.
    ri_h2o_f64 = build_ri_integrals(h2o, "sto-3g", aux_basis="def2-svp-jkfit", eri_backend="cpu")
    ri_ch2_f64 = build_ri_integrals(ch2, "sto-3g", aux_basis="def2-svp-jkfit", eri_backend="cpu")
    ri_h2o_f32_tag = RIIntegrals(
        overlap=ri_h2o_f64.overlap,
        kinetic=ri_h2o_f64.kinetic,
        nuclear=ri_h2o_f64.nuclear,
        b_tensor=ri_h2o_f64.b_tensor,
        nuclear_repulsion_energy=ri_h2o_f64.nuclear_repulsion_energy,
        n_electrons=ri_h2o_f64.n_electrons,
        eri_precision="fp32",
    )
    with pytest.raises(ValueError, match="conflicts with prebuilt"):
        run_rhf_gradient(
            h2o,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            integrals=ri_h2o_f64,
            eri_precision="fp32",
            backend="cpu",
        )
    with pytest.raises(ValueError, match="conflicts with prebuilt"):
        run_rimp2_gradient(
            h2o,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            integrals=ri_h2o_f64,
            eri_precision="fp32",
            backend="cpu",
        )
    with pytest.raises(ValueError, match="conflicts with prebuilt"):
        run_uhf_gradient(
            ch2,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            integrals=ri_ch2_f64,
            eri_precision="fp32",
            backend="cpu",
        )
    with pytest.raises(ValueError, match="conflicts with prebuilt"):
        run_riump2_gradient(
            ch2,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            integrals=ri_ch2_f64,
            eri_precision="fp32",
            backend="cpu",
        )
    with pytest.raises(ValueError, match="conflicts with prebuilt"):
        run_ri_cis_gradient(
            h2o,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            integrals=ri_h2o_f64,
            eri_precision="fp32",
            backend="cpu",
        )
    with pytest.raises(ValueError, match="conflicts with prebuilt"):
        run_rhf_gradient(
            h2o,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            integrals=ri_h2o_f32_tag,
            eri_precision="fp64",
            backend="cpu",
        )
    with pytest.raises(ValueError, match="conflicts with prebuilt"):
        run_ri_cis_gradient(
            h2o,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            integrals=ri_h2o_f32_tag,
            eri_precision="fp64",
            backend="cpu",
        )
    # Matching eri_precision succeeds and default-None config allows explicit schwarz_tol.
    g_match = run_rhf_gradient(
        h2o,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        integrals=ri_h2o_f64,
        grad_config=RHFGradientConfig(backend="cpu"),
        schwarz_tol=1e-8,
        eri_precision="fp64",
    )
    assert np.all(np.isfinite(g_match.gradient))
    # Prebuilt FP64 integrals with missing b_tensor_mp2 stay FP64/CPU even on Metal grad backend.
    mp2_rebuild_calls: list[dict[str, object]] = []
    orig_grad_eri = _grad_mod.compute_eri_3c_for_grad

    def _spy_mp2_rebuild(*args, **kwargs):
        mp2_rebuild_calls.append(dict(kwargs))
        return orig_grad_eri(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(mx.metal, "is_available", lambda: False)
        patch.setattr(
            _grad_mod,
            "resolve_grad_backend",
            lambda req, *a, **k: "cpu" if req == "cpu" else "metal",
        )
        patch.setattr(_grad_mod, "compute_eri_3c_for_grad", _spy_mp2_rebuild)
        # Keep CPHF and 3c-grad on CPU for this unit check while testing ERI option resolution.
        orig_3c_grad = _grad_mod.contract_eri_3c_gradient
        patch.setattr(
            _grad_mod,
            "contract_eri_3c_gradient",
            lambda *a, **k: orig_3c_grad(*a, **{**k, "backend": "cpu"}),
        )
        orig_cphf = _grad_mod._solve_cphf_zvector
        orig_jk = _grad_mod._ri_jk_response
        patch.setattr(
            _grad_mod,
            "ClosedShellCPHFMetalOperator",
            lambda *a, **k: contextlib.nullcontext(None),
        )
        patch.setattr(
            _grad_mod,
            "_ri_jk_response",
            lambda b, d, **k: orig_jk(b, d, backend="cpu", metal_op=None),
        )
        patch.setattr(
            _grad_mod,
            "_solve_cphf_zvector",
            lambda *a, **k: orig_cphf(*a, **{**k, "backend": "cpu", "metal_op": None}),
        )
        run_rimp2_gradient(
            h2o,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            aux_basis_mp2="def2-svp-rifit",
            integrals=ri_h2o_f64,
            backend="auto",
        )
    assert len(mp2_rebuild_calls) == 1
    assert mp2_rebuild_calls[0]["precision"] == "fp64"
    assert mp2_rebuild_calls[0]["backend"] == "cpu"

    # 5. Verify forwarding and actual ints_local / ints_work eri_precision recording on CPU.
    recorded_precs: list[str] = []
    eri_calls: list[dict[str, object]] = []
    orig_run_rhf_grad = _grad_mod.run_rhf
    orig_run_uhf_grad = _grad_mod.run_uhf
    orig_run_rhf_cis = _excited_grad_mod.run_rhf

    def _spy_grad_eri(b_orb, b_aux, **kwargs):
        eri_calls.append(dict(kwargs))
        return orig_compute_eri_3c(
            b_orb,
            b_aux,
            pair_screen_tol=kwargs.get("pair_screen_tol", 1e-15),
            precision="fp64",
            backend="cpu",
        )

    def _spy_rhf(ints, *args, **kwargs):
        recorded_precs.append(ints.eri_precision)
        return orig_run_rhf_grad(ints, *args, **kwargs)

    def _spy_uhf(ints, *args, **kwargs):
        recorded_precs.append(ints.eri_precision)
        return orig_run_uhf_grad(ints, *args, **kwargs)

    def _spy_rhf_cis(ints, *args, **kwargs):
        recorded_precs.append(ints.eri_precision)
        return orig_run_rhf_cis(ints, *args, **kwargs)

    for eri_bknd, eri_prec, expected_recorded in (
        ("cpu", "fp32", "fp64"),
        ("metal", "fp64", "fp64"),
        ("metal", "fp32", "fp32"),
    ):
        recorded_precs.clear()
        eri_calls.clear()

        with monkeypatch.context() as patch:
            patch.setattr(mx.metal, "is_available", lambda: True)
            patch.setattr(_grad_mod, "compute_eri_3c_for_grad", _spy_grad_eri)
            patch.setattr(_excited_grad_mod, "compute_eri_3c_for_grad", _spy_grad_eri)
            patch.setattr(_grad_mod, "run_rhf", _spy_rhf)
            patch.setattr(_grad_mod, "run_uhf", _spy_uhf)
            patch.setattr(_excited_grad_mod, "run_rhf", _spy_rhf_cis)

            run_rhf_gradient(
                h2o,
                "sto-3g",
                aux_basis="def2-svp-jkfit",
                schwarz_tol=1e-9,
                eri_precision=eri_prec,
                eri_backend=eri_bknd,
                backend="cpu",
            )
            run_rimp2_gradient(
                h2o,
                "sto-3g",
                aux_basis="def2-svp-jkfit",
                schwarz_tol=1e-9,
                eri_precision=eri_prec,
                eri_backend=eri_bknd,
                backend="cpu",
            )
            run_uhf_gradient(
                ch2,
                "sto-3g",
                aux_basis="def2-svp-jkfit",
                schwarz_tol=1e-9,
                eri_precision=eri_prec,
                eri_backend=eri_bknd,
                backend="cpu",
            )
            run_riump2_gradient(
                ch2,
                "sto-3g",
                aux_basis="def2-svp-jkfit",
                schwarz_tol=1e-9,
                eri_precision=eri_prec,
                eri_backend=eri_bknd,
                backend="cpu",
            )
            run_ri_cis_gradient(
                h2o,
                "sto-3g",
                aux_basis="def2-svp-jkfit",
                state_index=1,
                schwarz_tol=1e-9,
                eri_precision=eri_prec,
                eri_backend=eri_bknd,
                backend="cpu",
            )

        assert len(recorded_precs) == 5
        assert all(p == expected_recorded for p in recorded_precs)
        assert len(eri_calls) == 5
        for call in eri_calls:
            assert call["schwarz_tol"] == pytest.approx(1e-9)
            assert call["precision"] == eri_prec
            assert call["backend"] == eri_bknd

    # 6. QCForceTerm and CISForceTerm store and forward schwarz_tol, eri_precision, eri_backend.
    pos_h2o = mx.array(h2o.positions_bohr * BOHR_TO_ANGSTROM, dtype=mx.float64)
    pos_ch2 = mx.array(ch2.positions_bohr * BOHR_TO_ANGSTROM, dtype=mx.float64)
    ft_calls: list[dict[str, object]] = []
    orig_fn = _grad_mod.compute_eri_3c_for_grad

    def _spy_ft_eri(*args, **kwargs):
        ft_calls.append(dict(kwargs))
        return orig_fn(*args, **kwargs)

    for method_name, sys_obj, pos_arr in (
        ("rhf", h2o, pos_h2o),
        ("rimp2", h2o, pos_h2o),
        ("uhf", ch2, pos_ch2),
        ("riump2", ch2, pos_ch2),
    ):
        term = QCForceTerm(
            sys_obj.symbols,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            method=method_name,
            spin=sys_obj.spin,
            schwarz_tol=1e-10,
            eri_precision="fp64",
            eri_backend="cpu",
            backend="cpu",
        )
        assert term.schwarz_tol == pytest.approx(1e-10)
        assert term.eri_precision == "fp64"
        assert term.eri_backend == "cpu"
        ft_calls.clear()

        with monkeypatch.context() as patch:
            patch.setattr(_grad_mod, "compute_eri_3c_for_grad", _spy_ft_eri)
            term.energy_forces(pos_arr)
        assert len(ft_calls) >= 1
        assert all(c["schwarz_tol"] == pytest.approx(1e-10) for c in ft_calls)
        assert all(c["precision"] == "fp64" for c in ft_calls)
        assert all(c["backend"] == "cpu" for c in ft_calls)

    cis_term = CISForceTerm(
        h2o.symbols,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        state_index=1,
        schwarz_tol=1e-10,
        eri_precision="fp64",
        eri_backend="cpu",
        backend="cpu",
    )
    assert cis_term.schwarz_tol == pytest.approx(1e-10)
    assert cis_term.eri_precision == "fp64"
    assert cis_term.eri_backend == "cpu"
    cis_calls: list[dict[str, object]] = []
    orig_cis_eri = _excited_grad_mod.compute_eri_3c_for_grad

    def _spy_cis_eri(*args, **kwargs):
        cis_calls.append(dict(kwargs))
        return orig_cis_eri(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_excited_grad_mod, "compute_eri_3c_for_grad", _spy_cis_eri)
        cis_term.energy_forces(pos_h2o)
    assert len(cis_calls) == 1
    assert cis_calls[0]["schwarz_tol"] == pytest.approx(1e-10)
    assert cis_calls[0]["precision"] == "fp64"
    assert cis_calls[0]["backend"] == "cpu"


def test_excited_state_drivers_eri_option_validation_and_forwarding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify all 5 excited drivers validate up front and forward ERI options."""

    h2o = _sys_from_atoms(_H2O_ANGSTROM)
    ch2 = _sys_from_atoms(_CH2_TRIPLET_ANGSTROM, spin=2)
    ri_h2o = build_ri_integrals(h2o, "sto-3g", aux_basis="def2-svp-jkfit", eri_backend="cpu")
    rhf_h2o = run_rhf(ri_h2o, config=_TIGHT_RHF_CFG)
    ri_ch2 = build_ri_integrals(ch2, "sto-3g", aux_basis="def2-svp-jkfit", eri_backend="cpu")
    uhf_ch2 = run_uhf(ri_ch2, spin=2, config=_TIGHT_UHF_CFG)

    # 1. Bad values and non-None ERI build options with prebuilt (scf, integrals) raise ValueError.
    for driver, scf_res, ri_res in (
        (run_ri_cis, rhf_h2o, ri_h2o),
        (run_ri_cis_d, rhf_h2o, ri_h2o),
        (run_ri_adc2, rhf_h2o, ri_h2o),
        (run_ri_ucis, uhf_ch2, ri_ch2),
        (run_ri_uadc2, uhf_ch2, ri_ch2),
    ):
        with pytest.raises(ValueError, match="schwarz_tol"):
            driver(scf_res, ri_res, n_roots=1, schwarz_tol=-1.0, backend="cpu")
        with pytest.raises(ValueError, match="schwarz_tol"):
            driver(scf_res, ri_res, n_roots=1, schwarz_tol=True, backend="cpu")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="eri_precision"):
            driver(scf_res, ri_res, n_roots=1, eri_precision="fp16", backend="cpu")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="eri_backend"):
            driver(scf_res, ri_res, n_roots=1, eri_backend="bogus", backend="cpu")  # type: ignore[arg-type]
        for kw in (
            {"schwarz_tol": 1e-12},
            {"eri_precision": "fp64"},
            {"eri_backend": "auto"},
        ):
            with pytest.raises(ValueError, match="prebuilt RIIntegrals"):
                driver(scf_res, ri_res, n_roots=1, backend="cpu", **kw)  # type: ignore[arg-type]

    # 2. Autonomous (system, basis) calls resolve None defaults and forward explicit ERI options.
    orig_build = _excited_mod.build_ri_integrals
    seen: list[dict[str, object]] = []

    def _spy_build(*args, **kwargs):
        seen.append(dict(kwargs))
        return orig_build(*args, **kwargs)

    for driver, sys_obj in (
        (run_ri_cis, h2o),
        (run_ri_cis_d, h2o),
        (run_ri_adc2, h2o),
        (run_ri_ucis, ch2),
        (run_ri_uadc2, ch2),
    ):
        seen.clear()
        with monkeypatch.context() as patch:
            patch.setattr(_excited_mod, "build_ri_integrals", _spy_build)
            driver(
                sys_obj,
                "sto-3g",
                aux_basis="def2-svp-jkfit",
                n_roots=1,
                backend="cpu",
            )
            driver(
                sys_obj,
                "sto-3g",
                aux_basis="def2-svp-jkfit",
                n_roots=1,
                schwarz_tol=1e-9,
                eri_precision="fp32",
                eri_backend="cpu",
                backend="cpu",
            )
        assert len(seen) == 2
        assert seen[0]["schwarz_tol"] == pytest.approx(1e-12)
        assert seen[0]["eri_precision"] == "fp64"
        assert seen[0]["eri_backend"] == "auto"
        assert seen[1]["schwarz_tol"] == pytest.approx(1e-9)
        assert seen[1]["eri_precision"] == "fp32"
        assert seen[1]["eri_backend"] == "cpu"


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

    # Also verify forced small chunk tiling actually launches multiple MM chunks and matches CPU.
    orig_r_sum_kernel = _emb_metal_mod._emb_r_sum_kernel
    r_sum_launches = 0
    max_chunk_n_mm = 0

    def _spy_r_sum_kernel(l_max: int):
        base_kernel = orig_r_sum_kernel(l_max)

        def _wrapped(*args, **kwargs):
            nonlocal r_sum_launches, max_chunk_n_mm
            r_sum_launches += 1
            chunk_n_mm = int(kwargs["inputs"][5][1].item())
            max_chunk_n_mm = max(max_chunk_n_mm, chunk_n_mm)
            return base_kernel(*args, **kwargs)

        return _wrapped

    with monkeypatch.context() as patch:
        # 128 KiB -> mm_upload_cap = (128 KiB // 4) // 20 = 1638 < 10,200 charges (>= 7 chunks).
        patch.setattr(_emb_metal_mod, "_DEFAULT_CHUNK_BYTES", 128 << 10)
        patch.setattr(_emb_metal_mod, "_emb_r_sum_kernel", _spy_r_sum_kernel)
        v_chunked = compute_point_charge_attraction(field, basis, backend="metal")
    assert 0 < max_chunk_n_mm < field.n_charges
    assert r_sum_launches >= 70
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
    assert (
        float(
            np.max(
                np.abs(np.sum(g_rhf_gpu.gradient, axis=0) + np.sum(g_rhf_gpu.mm_gradient, axis=0))
            )
        )
        <= 1e-4
    )

    assert g_mp2_gpu.cphf_converged
    np.testing.assert_allclose(g_mp2_gpu.gradient, g_mp2_cpu.gradient, rtol=1e-4, atol=1e-4)
    assert g_mp2_cpu.mm_gradient is not None and g_mp2_gpu.mm_gradient is not None
    np.testing.assert_allclose(g_mp2_gpu.mm_gradient, g_mp2_cpu.mm_gradient, rtol=1e-4, atol=1e-4)
    assert (
        float(
            np.max(
                np.abs(np.sum(g_mp2_gpu.gradient, axis=0) + np.sum(g_mp2_gpu.mm_gradient, axis=0))
            )
        )
        <= 1e-4
    )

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
        if pc_field.include_nuc_mm:
            assert (
                float(
                    np.max(
                        np.abs(
                            np.sum(g_cis_gpu.gradient, axis=0)
                            + np.sum(g_cis_gpu.mm_gradient, axis=0)
                        )
                    )
                )
                <= 1e-4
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
    assert (
        float(
            np.max(
                np.abs(np.sum(g_uhf_gpu.gradient, axis=0) + np.sum(g_uhf_gpu.mm_gradient, axis=0))
            )
        )
        <= 1e-4
    )
    assert g_ump2_gpu.cphf_converged
    np.testing.assert_allclose(g_ump2_gpu.gradient, g_ump2_cpu.gradient, rtol=1e-4, atol=1e-4)
    assert g_ump2_cpu.mm_gradient is not None and g_ump2_gpu.mm_gradient is not None
    np.testing.assert_allclose(g_ump2_gpu.mm_gradient, g_ump2_cpu.mm_gradient, rtol=1e-4, atol=1e-4)
    assert (
        float(
            np.max(
                np.abs(
                    np.sum(g_ump2_gpu.gradient, axis=0) + np.sum(g_ump2_gpu.mm_gradient, axis=0)
                )
            )
        )
        <= 1e-4
    )

    # 4. QCForceTerm and CISForceTerm backend="metal" parity.
    pos_ang = mx.array(h2co.positions_bohr * BOHR_TO_ANGSTROM, dtype=mx.float32)
    qc_term_cpu = QCForceTerm(
        h2co.symbols,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        method="ri-rhf",
        point_charges=field_inc,
        backend="cpu",
    )
    qc_term_gpu = QCForceTerm(
        h2co.symbols,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        method="ri-rhf",
        point_charges=field_inc,
        backend="metal",
    )
    e_qc_cpu, f_qc_cpu = qc_term_cpu.energy_forces(pos_ang)
    with metal_device(monkeypatch):
        e_qc_gpu, f_qc_gpu = qc_term_gpu.energy_forces(pos_ang)
    np.testing.assert_allclose(
        float(e_qc_gpu.item()),
        float(e_qc_cpu.item()),
        rtol=1e-6,
        atol=5e-2,
    )
    np.testing.assert_allclose(np.asarray(f_qc_gpu), np.asarray(f_qc_cpu), rtol=1e-3, atol=5e-2)

    cis_term_cpu = CISForceTerm(
        h2co.symbols,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        state_index=1,
        point_charges=field_inc,
        backend="cpu",
    )
    cis_term_gpu = CISForceTerm(
        h2co.symbols,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        state_index=1,
        point_charges=field_inc,
        backend="metal",
    )
    e_cis_cpu, f_cis_cpu = cis_term_cpu.energy_forces(pos_ang)
    with metal_device(monkeypatch):
        e_cis_gpu, f_cis_gpu = cis_term_gpu.energy_forces(pos_ang)
    np.testing.assert_allclose(
        float(e_cis_gpu.item()),
        float(e_cis_cpu.item()),
        rtol=1e-6,
        atol=5e-2,
    )
    np.testing.assert_allclose(np.asarray(f_cis_gpu), np.asarray(f_cis_cpu), rtol=1e-3, atol=5e-2)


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


def _make_nondyadic_protein_field(
    n_triplets: int = 13_332, *, seed: int = 2027
) -> PointChargeField:
    """Create a 40k-scale neutral non-dyadic protein + ion point-charge field."""

    rng = np.random.default_rng(seed)
    n_mm = 3 * n_triplets + 3
    coords = np.empty((n_mm, 3), dtype=np.float64)
    charges = np.empty(n_mm, dtype=np.float64)
    for idx in range(n_triplets):
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        r0 = u * (10.0 + rng.uniform(0.0, 25.0))
        v = rng.normal(size=3)
        v -= np.dot(v, u) * u
        v /= np.linalg.norm(v)
        base = 3 * idx
        coords[base] = r0
        coords[base + 1] = r0 + 1.9 * v
        coords[base + 2] = r0 - 1.7 * v + 0.4 * np.cross(u, v)
        # Non-dyadic AMBER/CHARMM-like neutral triplet (0.7 - 0.3 - 0.4 = 0.0 in FP64).
        charges[base] = 0.7
        charges[base + 1] = -0.3
        charges[base + 2] = -0.4
    # Add Mg2+ and two Cl- counterions so exact float64 sum remains 0.0.
    coords[-3] = np.array([15.0, -4.0, 6.0], dtype=np.float64)
    coords[-2] = np.array([-14.0, 7.0, -5.0], dtype=np.float64)
    coords[-1] = np.array([4.0, 16.0, -8.0], dtype=np.float64)
    charges[-3] = 2.0
    charges[-2] = -1.0
    charges[-1] = -1.0
    return PointChargeField(coords_bohr=coords, charges=charges, include_nuc_mm=True)


@pytest.mark.gpu
def test_point_charge_40k_nondyadic_df_charge_and_edge_cases() -> None:
    """Verify double-float charge splitting eliminates 40k non-dyadic monopole drift."""

    _require_metal()
    h2o = _sys_from_atoms(_H2O_ANGSTROM)
    orb = load_basis(h2o, "def2-svp")
    field_40k = _make_nondyadic_protein_field(13_332, seed=77)
    assert field_40k.n_charges == 39_999
    assert abs(float(np.sum(field_40k.charges))) < 1e-10

    v_cpu = compute_point_charge_attraction(field_40k, orb, backend="cpu")
    v_gpu = compute_point_charge_attraction(field_40k, orb, backend="metal")
    # Without double-float (q_hi, q_lo) charge splitting, 40k non-dyadic charges drift
    # by ~1e-3 Ha, whereas double-float charge splitting keeps V_mm parity tight (< 1e-5 Ha).
    np.testing.assert_allclose(v_gpu, v_cpu, rtol=1e-5, atol=1e-5)

    ri_cpu = build_ri_integrals(h2o, "def2-svp", aux_basis="def2-svp-jkfit")
    rhf = run_rhf(ri_cpu, config=_TIGHT_RHF_CFG)
    g_qm_cpu, g_mm_cpu = contract_point_charge_gradients(
        h2o, orb, field_40k, rhf.density_matrix, backend="cpu"
    )
    g_qm_gpu, g_mm_gpu = contract_point_charge_gradients(
        h2o, orb, field_40k, rhf.density_matrix, backend="metal"
    )
    np.testing.assert_allclose(g_qm_gpu, g_qm_cpu, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(g_mm_gpu, g_mm_cpu, rtol=1e-5, atol=1e-5)
    ti_err = float(np.max(np.abs(np.sum(g_qm_gpu, axis=0) + np.sum(g_mm_gpu, axis=0))))
    assert ti_err <= 1e-5

    # Edge cases: l=4 g-shell CPU fallback + coincident r=0 and q=0 point charges.
    o_atom = MolecularSystem.from_positions(["O"], [(0.0, 0.0, 0.0)], unit="bohr")
    c0 = o_atom.positions_bohr[0]
    g_shells = (
        BasisShell(0, c0, 0, np.array([2.5]), np.array([1.0]), spherical=True),
        BasisShell(0, c0, 4, np.array([1.2]), np.array([1.0]), spherical=True),
    )
    g_basis = BasisSet(
        name="synthetic-sg",
        role="orbital",
        spherical=True,
        shells=g_shells,
        n_ao=1 + 9,
        max_l=4,
    )
    edge_field = PointChargeField(
        coords_bohr=np.array(
            [
                c0,
                c0 + np.array([0.0, 0.0, 2.0]),
                c0 + np.array([1.5, -1.2, 0.8]),
            ],
            dtype=np.float64,
        ),
        charges=np.array([0.5, 0.0, -0.5], dtype=np.float64),
        include_nuc_mm=False,
    )
    v_edge_cpu = compute_point_charge_attraction(edge_field, g_basis, backend="cpu")
    v_edge_gpu = compute_point_charge_attraction(edge_field, g_basis, backend="metal")
    np.testing.assert_allclose(v_edge_gpu, v_edge_cpu, rtol=1e-5, atol=1e-5)

    rng = np.random.default_rng(101)
    d_raw = rng.standard_normal((g_basis.n_ao, g_basis.n_ao))
    d_sym = 0.5 * (d_raw + d_raw.T)
    g_e_qm_cpu, g_e_mm_cpu = contract_point_charge_gradients(
        o_atom, g_basis, edge_field, d_sym, backend="cpu"
    )
    g_e_qm_gpu, g_e_mm_gpu = contract_point_charge_gradients(
        o_atom, g_basis, edge_field, d_sym, backend="metal"
    )
    np.testing.assert_allclose(g_e_qm_gpu, g_e_qm_cpu, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(g_e_mm_gpu, g_e_mm_cpu, rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
def test_cphf_streaming_gmres_and_eri3c_grad_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CPHF streaming/sub-slab caps, GMRES fallbacks, and l_tot>10/chunked 3c grad."""

    _require_metal()
    h2co = _sys_from_atoms(_H2CO_ASYM_ANGSTROM)
    ri = build_ri_integrals(h2co, "def2-svp", aux_basis="def2-svp-jkfit")
    n_ao = ri.n_ao
    rng = np.random.default_rng(2028)
    m_a = rng.standard_normal((n_ao, n_ao))
    m_a = 0.5 * (m_a + m_a.T)
    m_b = rng.standard_normal((n_ao, n_ao))
    m_b = 0.5 * (m_b + m_b.T)

    # 1. Force streaming over B slabs and exchange sub-slab chunking.
    g_cs_cpu = _grad_mod._ri_jk_response(ri.b_tensor, m_a, backend="cpu")
    ga_cpu, gb_cpu = _grad_mod._ri_uhf_jk_response(ri.b_tensor, m_a, m_b, backend="cpu")
    orig_exch_slab = _grad_metal_mod._exchange_slab_k_gpu
    exch_subslab_host_returns = 0

    def _spy_exch_slab(*args, **kwargs):
        nonlocal exch_subslab_host_returns
        out = orig_exch_slab(*args, **kwargs)
        if isinstance(out, np.ndarray):
            exch_subslab_host_returns += 1
        return out

    with monkeypatch.context() as patch:
        patch.setattr(_grad_metal_mod, "_CPHF_EXCH_SCRATCH_CAP_BYTES", 64 << 10)
        patch.setattr(_grad_metal_mod, "_exchange_slab_k_gpu", _spy_exch_slab)
        with ClosedShellCPHFMetalOperator(
            ri.b_tensor,
            resident_cap_bytes=1024,
            stream_slab_bytes=128 << 10,
        ) as cs_op:
            assert not cs_op.is_resident
            g_cs_gpu = cs_op.response(m_a)
        cs_subslab_returns = exch_subslab_host_returns
        with OpenShellCPHFMetalOperator(
            ri.b_tensor,
            resident_cap_bytes=1024,
            stream_slab_bytes=128 << 10,
        ) as os_op:
            assert not os_op.is_resident
            ga_gpu, gb_gpu = os_op.response(m_a, m_b)
    assert cs_subslab_returns >= 1
    assert exch_subslab_host_returns > cs_subslab_returns
    np.testing.assert_allclose(g_cs_gpu, g_cs_cpu, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(ga_gpu, ga_cpu, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(gb_gpu, gb_cpu, rtol=1e-5, atol=1e-5)

    # 2. Verify Metal UHF CPHF CG solver converges cleanly when rhs_l2 > 1.
    ch2 = _sys_from_atoms(_CH2_TRIPLET_ANGSTROM, spin=2)
    ri_ch2 = build_ri_integrals(ch2, "def2-svp", aux_basis="def2-svp-jkfit")
    uhf_ch2 = run_uhf(ri_ch2, spin=2, config=_TIGHT_UHF_CFG)
    n_oa, n_ob, n_mo = uhf_ch2.n_alpha, uhf_ch2.n_beta, uhf_ch2.n_mo
    lag_a = 2.5 * rng.standard_normal((n_mo - n_oa, n_oa))
    lag_b = 2.5 * rng.standard_normal((n_mo - n_ob, n_ob))
    za_cpu, zb_cpu, conv_c, _, _ = _grad_mod._solve_uhf_cphf_zvector(
        ri_ch2.b_tensor,
        uhf_ch2.mo_coefficients_alpha[:, :n_oa],
        uhf_ch2.mo_coefficients_alpha[:, n_oa:],
        uhf_ch2.mo_energies_alpha[:n_oa],
        uhf_ch2.mo_energies_alpha[n_oa:],
        uhf_ch2.mo_coefficients_beta[:, :n_ob],
        uhf_ch2.mo_coefficients_beta[:, n_ob:],
        uhf_ch2.mo_energies_beta[:n_ob],
        uhf_ch2.mo_energies_beta[n_ob:],
        lag_a,
        lag_b,
        tol=1e-10,
        max_iter=100,
        backend="cpu",
    )
    assert conv_c
    za_gpu, zb_gpu, conv_g, _, _ = _grad_mod._solve_uhf_cphf_zvector(
        ri_ch2.b_tensor,
        uhf_ch2.mo_coefficients_alpha[:, :n_oa],
        uhf_ch2.mo_coefficients_alpha[:, n_oa:],
        uhf_ch2.mo_energies_alpha[:n_oa],
        uhf_ch2.mo_energies_alpha[n_oa:],
        uhf_ch2.mo_coefficients_beta[:, :n_ob],
        uhf_ch2.mo_coefficients_beta[:, n_ob:],
        uhf_ch2.mo_energies_beta[:n_ob],
        uhf_ch2.mo_energies_beta[n_ob:],
        lag_a,
        lag_b,
        tol=1e-10,
        max_iter=100,
        backend="metal",
    )
    assert conv_g
    np.testing.assert_allclose(za_gpu, za_cpu, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(zb_gpu, zb_cpu, rtol=1e-4, atol=1e-4)

    # 2b. Verify Metal GMRES fallbacks trigger on p_ap <= 0 and floor rtol at 5e-6 when
    # eff_tol / max(1, rhs_l2) < 5e-6, while CPU closed-shell CPHF keeps raising ValueError.
    import scipy.sparse.linalg as _sp_la

    b_indef = np.array([[[2.0, 0.0], [0.0, 2.0]]], dtype=np.float64)
    c_occ_1 = np.array([[1.0], [0.0]], dtype=np.float64)
    c_vir_1 = np.array([[0.0], [1.0]], dtype=np.float64)
    e_occ_1 = np.array([0.0], dtype=np.float64)
    e_vir_1 = np.array([1.0], dtype=np.float64)
    # rhs_norm = 0.1 -> eff_tol = 1e-6 -> eff_tol / max(1, rhs_l2) = 1e-6 < 5e-6 floor.
    lag_sub = np.array([[0.1]], dtype=np.float64)

    with pytest.raises(ValueError, match="not positive definite"):
        _grad_mod._solve_cphf_zvector(
            b_indef,
            c_occ_1,
            c_vir_1,
            e_occ_1,
            e_vir_1,
            lag_sub,
            tol=1e-10,
            max_iter=20,
            backend="cpu",
        )

    orig_gmres = _sp_la.gmres
    gmres_rtols: list[float] = []

    def _spy_gmres(*args, **kwargs):
        gmres_rtols.append(float(kwargs["rtol"]))
        return orig_gmres(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_sp_la, "gmres", _spy_gmres)
        z_cs_g, conv_cs_g, _, _ = _grad_mod._solve_cphf_zvector(
            b_indef,
            c_occ_1,
            c_vir_1,
            e_occ_1,
            e_vir_1,
            lag_sub,
            tol=1e-10,
            max_iter=20,
            backend="metal",
        )
        za_in_g, zb_in_g, conv_u_g, _, _ = _grad_mod._solve_uhf_cphf_zvector(
            b_indef,
            c_occ_1,
            c_vir_1,
            e_occ_1,
            e_vir_1,
            c_occ_1,
            c_vir_1,
            e_occ_1,
            e_vir_1,
            lag_sub,
            lag_sub,
            tol=1e-10,
            max_iter=20,
            backend="metal",
        )
    assert conv_cs_g and conv_u_g
    assert len(gmres_rtols) == 2
    assert all(r == pytest.approx(5e-6) for r in gmres_rtols)
    np.testing.assert_allclose(z_cs_g, lag_sub / 3.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(za_in_g, lag_sub / 3.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(zb_in_g, lag_sub / 3.0, rtol=1e-5, atol=1e-5)

    # 3. Verify 3c-ERI gradient Metal l_tot > 10 CPU fallback and small chunk_bytes tiling.
    dimer = MolecularSystem.from_positions(
        ["O", "C"],
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.2]], dtype=np.float64),
        unit="bohr",
    )
    c0, c1 = dimer.positions_bohr[0], dimer.positions_bohr[1]
    orb_g = BasisSet(
        name="orb-sg",
        role="orbital",
        spherical=True,
        shells=(
            BasisShell(0, c0, 0, np.array([2.5]), np.array([1.0]), spherical=True),
            BasisShell(0, c0, 4, np.array([1.1]), np.array([1.0]), spherical=True),
            BasisShell(1, c1, 1, np.array([1.5]), np.array([1.0]), spherical=True),
        ),
        n_ao=1 + 9 + 3,
        max_l=4,
    )
    aux_f = BasisSet(
        name="aux-sf",
        role="jkfit",
        spherical=True,
        shells=(
            BasisShell(0, c0, 0, np.array([2.0]), np.array([1.0]), spherical=True),
            BasisShell(1, c1, 3, np.array([1.3]), np.array([1.0]), spherical=True),
        ),
        n_ao=1 + 7,
        max_l=3,
    )
    g3_raw = rng.standard_normal((aux_f.n_ao, orb_g.n_ao, orb_g.n_ao))
    g3_sym = np.ascontiguousarray(0.5 * (g3_raw + g3_raw.transpose(0, 2, 1)), dtype=np.float64)
    grad_cpu = contract_eri_3c_gradient(orb_g, aux_f, g3_sym, backend="cpu")
    grad_gpu = contract_eri_3c_gradient_metal(orb_g, aux_f, g3_sym, chunk_bytes=32 << 10)
    np.testing.assert_allclose(grad_gpu, grad_cpu, rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
def test_prebuilt_fp32_integrals_small_qm_auto_and_regimes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify prebuilt FP32 RIIntegrals, small-QM+large-MM auto, frozen-core, H2+, split-aux."""

    _require_metal()
    h2co = _sys_from_atoms(_H2CO_ASYM_ANGSTROM)
    field_small = _make_neutral_water_shell_field(25, seed=55)

    # 1. Prebuilt Metal FP32 RIIntegrals passed to backend="cpu" and backend="auto".
    with metal_device(monkeypatch):
        ri_fp32 = build_ri_integrals(
            h2co,
            "def2-svp",
            aux_basis="def2-svp-jkfit",
            aux_basis_mp2="def2-svp-rifit",
            eri_precision="fp32",
            eri_backend="metal",
            point_charges=field_small,
        )
    assert ri_fp32.eri_precision == "fp32"
    rhf_fp32 = run_rhf(ri_fp32, config=_TIGHT_RHF_CFG)

    g_rhf_ref = run_rhf_gradient(
        h2co,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        rhf_config=_TIGHT_RHF_CFG,
        point_charges=field_small,
        backend="cpu",
    )
    g_rhf_from_fp32_cpu = run_rhf_gradient(
        h2co,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        rhf_result=rhf_fp32,
        integrals=ri_fp32,
        point_charges=field_small,
        backend="cpu",
    )
    g_rhf_from_fp32_auto = run_rhf_gradient(
        h2co,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        rhf_result=rhf_fp32,
        integrals=ri_fp32,
        point_charges=field_small,
        backend="auto",
    )
    np.testing.assert_allclose(
        g_rhf_from_fp32_cpu.gradient, g_rhf_ref.gradient, rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
        g_rhf_from_fp32_auto.gradient, g_rhf_ref.gradient, rtol=1e-4, atol=1e-4
    )

    # Reject a 1%-corrupted FP32 B tensor (confirming tight ERI-space gauge tolerance).
    ri_bad = RIIntegrals(
        overlap=ri_fp32.overlap,
        kinetic=ri_fp32.kinetic,
        nuclear=ri_fp32.nuclear,
        b_tensor=ri_fp32.b_tensor * 1.01,
        nuclear_repulsion_energy=ri_fp32.nuclear_repulsion_energy,
        n_electrons=ri_fp32.n_electrons,
        point_charges=field_small,
        eri_precision="fp32",
    )
    with pytest.raises(ValueError, match="gauge"):
        run_rhf_gradient(
            h2co,
            "def2-svp",
            aux_basis="def2-svp-jkfit",
            rhf_result=rhf_fp32,
            integrals=ri_bad,
            point_charges=field_small,
            backend="cpu",
        )

    # 2. Frozen-core + split-aux RI-MP2 gradient on Metal vs CPU.
    g_mp2_fc_cpu = run_rimp2_gradient(
        h2co,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-rifit",
        mp2_config=RIMP2Config(frozen_core=True),
        rhf_config=_TIGHT_RHF_CFG,
        point_charges=field_small,
        backend="cpu",
    )
    g_mp2_fc_gpu = run_rimp2_gradient(
        h2co,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-rifit",
        rhf_result=rhf_fp32,
        integrals=ri_fp32,
        mp2_config=RIMP2Config(frozen_core=True),
        point_charges=field_small,
        backend="metal",
    )
    assert g_mp2_fc_gpu.cphf_converged
    np.testing.assert_allclose(
        g_mp2_fc_gpu.gradient, g_mp2_fc_cpu.gradient, rtol=1e-4, atol=1e-4
    )
    assert g_mp2_fc_cpu.mm_gradient is not None and g_mp2_fc_gpu.mm_gradient is not None
    np.testing.assert_allclose(
        g_mp2_fc_gpu.mm_gradient, g_mp2_fc_cpu.mm_gradient, rtol=1e-4, atol=1e-4
    )

    # 3. Frozen-core + split-aux RI-UMP2 and fully polarized H2+ (n_beta == 0) on Metal vs CPU.
    ch2 = _sys_from_atoms(_CH2_TRIPLET_ANGSTROM, spin=2)
    g_ump2_fc_cpu = run_riump2_gradient(
        ch2,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-rifit",
        uhf_config=_TIGHT_UHF_CFG,
        ump2_config=RIUMP2Config(frozen_core=True),
        point_charges=field_small,
        backend="cpu",
    )
    g_ump2_fc_gpu = run_riump2_gradient(
        ch2,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-rifit",
        uhf_config=_TIGHT_UHF_CFG,
        ump2_config=RIUMP2Config(frozen_core=True),
        point_charges=field_small,
        backend="metal",
    )
    assert g_ump2_fc_gpu.cphf_converged
    np.testing.assert_allclose(
        g_ump2_fc_gpu.gradient, g_ump2_fc_cpu.gradient, rtol=1e-4, atol=1e-4
    )

    h2_plus = MolecularSystem.from_positions(
        ["H", "H"],
        [(0.0, 0.0, 0.0), (0.0, 0.0, 2.0)],
        charge=1,
        spin=1,
        unit="bohr",
    )
    g_h2p_cpu = run_riump2_gradient(
        h2_plus,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        uhf_config=_TIGHT_UHF_CFG,
        point_charges=field_small,
        backend="cpu",
    )
    g_h2p_gpu = run_riump2_gradient(
        h2_plus,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        uhf_config=_TIGHT_UHF_CFG,
        point_charges=field_small,
        backend="metal",
    )
    assert g_h2p_gpu.cphf_converged
    np.testing.assert_allclose(g_h2p_gpu.gradient, g_h2p_cpu.gradient, rtol=1e-4, atol=1e-4)

    # 4. Small QM (H2O STO-3G, n_ao=7) + large MM (300 charges) routes embedding to Metal
    # under backend="auto" on Metal-default device.
    h2o = _sys_from_atoms(_H2O_ANGSTROM)
    field_300 = _make_neutral_water_shell_field(100, seed=88)
    import mlx_atomistic.qc.embedding as _emb_mod

    orig_v_metal = _emb_mod.compute_point_charge_attraction_metal
    orig_g_metal = _emb_mod.contract_point_charge_gradients_metal
    v_metal_calls = 0
    g_metal_calls = 0

    def _spy_v_metal(*args, **kwargs):
        nonlocal v_metal_calls
        v_metal_calls += 1
        return orig_v_metal(*args, **kwargs)

    def _spy_g_metal(*args, **kwargs):
        nonlocal g_metal_calls
        g_metal_calls += 1
        return orig_g_metal(*args, **kwargs)

    with metal_device(monkeypatch), monkeypatch.context() as patch:
        patch.setattr(_emb_mod, "compute_point_charge_attraction_metal", _spy_v_metal)
        patch.setattr(_emb_mod, "contract_point_charge_gradients_metal", _spy_g_metal)
        g_auto = run_rhf_gradient(
            h2o,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            rhf_config=_TIGHT_RHF_CFG,
            point_charges=field_300,
            backend="auto",
        )
    assert v_metal_calls >= 1
    assert g_metal_calls >= 1
    g_auto_cpu = run_rhf_gradient(
        h2o,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        rhf_config=_TIGHT_RHF_CFG,
        point_charges=field_300,
        backend="cpu",
    )
    np.testing.assert_allclose(g_auto.gradient, g_auto_cpu.gradient, rtol=1e-4, atol=1e-4)
    assert g_auto.mm_gradient is not None and g_auto_cpu.mm_gradient is not None
    np.testing.assert_allclose(g_auto.mm_gradient, g_auto_cpu.mm_gradient, rtol=1e-4, atol=1e-4)
