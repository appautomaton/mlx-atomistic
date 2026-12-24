"""CPU contract and Metal GPU parity tests for excited states, UHF, and UMP2."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.qc._excited_metal as _excited_metal_mod
import mlx_atomistic.qc._ump2_metal as _ump2_metal_mod
import mlx_atomistic.qc.uhf as _uhf_mod
from mlx_atomistic.qc import (
    MolecularSystem,
    RHFConfig,
    RIUMP2Config,
    UHFConfig,
    build_ri_integrals,
    compute_dipole_integrals,
    davidson_eigensolver,
    load_basis,
    run_rhf,
    run_ri_adc2,
    run_ri_cis,
    run_ri_cis_d,
    run_ri_uadc2,
    run_ri_ucis,
    run_riump2,
    run_uhf,
)
from mlx_atomistic.qc._excited_metal import resolve_excited_backend
from mlx_atomistic.qc.excited import (
    _ClosedShellADC2Context,
    _OpenShellUADC2Context,
    _solve_folded_adc2_roots,
)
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
    ("H", (0.0, -0.94, -0.58)),
]
_ETHYLENE_ANGSTROM = [
    ("C", (0.0, 0.0, 0.6695)),
    ("C", (0.0, 0.0, -0.6695)),
    ("H", (0.0, 0.9289, 1.2321)),
    ("H", (0.0, -0.9289, 1.2321)),
    ("H", (0.0, 0.9289, -1.2321)),
    ("H", (0.0, -0.9289, -1.2321)),
]
_BUTADIENE_ANGSTROM = [
    ("C", (-1.841, 0.140, 0.0)),
    ("C", (-0.610, -0.394, 0.0)),
    ("C", (0.610, 0.394, 0.0)),
    ("C", (1.841, -0.140, 0.0)),
    ("H", (-2.742, -0.464, 0.0)),
    ("H", (-1.976, 1.219, 0.0)),
    ("H", (-0.506, -1.477, 0.0)),
    ("H", (0.506, 1.477, 0.0)),
    ("H", (2.742, 0.464, 0.0)),
    ("H", (1.976, -1.219, 0.0)),
]
_O2_TRIPLET_ANGSTROM = [
    ("O", (0.0, 0.0, 0.0)),
    ("O", (0.0, 0.0, 1.208)),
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
_H2_TRIPLET_ANGSTROM = [
    ("H", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 0.74)),
]
_H2_PLUS_ANGSTROM = [
    ("H", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 1.06)),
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


def _require_metal() -> None:
    if not mx.metal.is_available():
        pytest.skip("Apple Silicon Metal GPU unavailable")


def test_excited_and_uhf_backend_validation_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify invalid backend strings and unavailable Metal fail closed on CPU."""

    h2o = _sys_from_atoms(_H2O_ANGSTROM)
    ri_h2o = build_ri_integrals(h2o, "sto-3g", aux_basis="def2-svp-jkfit")
    rhf_h2o = run_rhf(ri_h2o, config=_TIGHT_RHF_CFG)

    oh = _sys_from_atoms(_OH_RADICAL_ANGSTROM, spin=1)
    ri_oh = build_ri_integrals(oh, "sto-3g", aux_basis="def2-svp-jkfit")
    uhf_oh = run_uhf(ri_oh, spin=1, config=_TIGHT_UHF_CFG)

    for fn, args in (
        (run_ri_cis, (rhf_h2o, ri_h2o)),
        (run_ri_cis_d, (rhf_h2o, ri_h2o)),
        (run_ri_adc2, (rhf_h2o, ri_h2o)),
        (run_ri_ucis, (uhf_oh, ri_oh)),
        (run_ri_uadc2, (uhf_oh, ri_oh)),
    ):
        with pytest.raises(ValueError, match="backend"):
            fn(*args, n_roots=1, backend="bogus")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="backend"):
        UHFConfig(backend="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="backend"):
        RIUMP2Config(backend="bogus")  # type: ignore[arg-type]

    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    for fn, args in (
        (run_ri_cis, (rhf_h2o, ri_h2o)),
        (run_ri_cis_d, (rhf_h2o, ri_h2o)),
        (run_ri_adc2, (rhf_h2o, ri_h2o)),
        (run_ri_ucis, (uhf_oh, ri_oh)),
        (run_ri_uadc2, (uhf_oh, ri_oh)),
    ):
        with pytest.raises(RuntimeError, match="Metal"):
            fn(*args, n_roots=1, backend="metal")

    with pytest.raises(RuntimeError, match="Metal"):
        run_uhf(ri_oh, spin=1, config=UHFConfig(backend="mlx_fp32"))
    with pytest.raises(RuntimeError, match="Metal"):
        run_riump2(uhf_oh, ri_oh, system=oh, config=RIUMP2Config(backend="mlx_fp32"))
    with pytest.raises(RuntimeError, match="Metal|Apple10|Ozaki"):
        run_uhf(ri_oh, spin=1, config=UHFConfig(backend="ozaki"))
    with pytest.raises(RuntimeError, match="Metal|Apple10|Ozaki"):
        run_riump2(uhf_oh, ri_oh, system=oh, config=RIUMP2Config(backend="ozaki"))


def test_davidson_eigensolver_rejects_asymmetric_operator_by_default() -> None:
    """Verify default Davidson residual check fails closed on asymmetric operators."""

    n_dim = 80
    diag = np.linspace(1.0, 20.0, n_dim)
    mat = np.diag(diag)
    mat[0, 1] = 0.5
    mat[1, 0] = -0.5
    _, _, converged, _ = davidson_eigensolver(
        lambda v: mat @ v,
        diag,
        2,
        tol=1e-6,
        max_iter=30,
    )
    assert not converged

    _, _, converged_bounded, _ = davidson_eigensolver(
        lambda v: mat @ v,
        diag,
        2,
        tol=1e-6,
        max_iter=30,
        antisymmetry_tol=1e-4,
    )
    assert not converged_bounded


def test_folded_adc2_warm_start_inexact_newton_edge_cases() -> None:
    """Verify irrep crossings, max_iter=1, and safe_upper clamping in folded ADC(2)."""

    # 1. Two-irrep block-diagonal 80-dim folded operator where a doubles-coupled
    # state in irrep B crosses below irrep A roots at higher omega.
    n_dim = 80
    d2_min = 0.45
    diag = np.linspace(0.50, 2.50, n_dim)
    diag[0] = 0.20
    diag[1] = 0.36
    diag[2] = 0.36
    diag[3] = 0.40
    # Put the crossing irrep state at index 20 (outside initial 3 vectors).
    diag[20] = 0.42
    coupling_sq = 0.008

    def irrep_matvec(v: np.ndarray, omega: float) -> tuple[np.ndarray, float]:
        assert omega <= d2_min - 1e-4 + 1e-12
        out = diag * v
        denom = d2_min - omega
        out[20] -= (coupling_sq / denom) * v[20]
        x2_n2 = float((coupling_sq / (denom * denom)) * (v[20] ** 2))
        return out, x2_n2

    # Exact root for state 20 satisfies 0.42 - coupling_sq / (0.45 - w) = w.
    # (0.42 - w)(0.45 - w) = 0.008 -> w^2 - 0.87 w + 0.181 = 0 -> w = (0.87 - sqrt(0.0329)) / 2
    w_cross = 0.5 * (0.87 - np.sqrt(0.87 * 0.87 - 4.0 * 0.181))
    assert 0.20 < w_cross < 0.36

    init_vecs = np.zeros((n_dim, 5), dtype=np.float64)
    for col in range(5):
        init_vecs[col, col] = 1.0
    roots, _, _, conv, _ = _solve_folded_adc2_roots(
        irrep_matvec,
        diag,
        3,
        np.array([0.20, 0.36, 0.36]),
        init_vecs,
        d2_min,
        tol=1e-7,
        max_iter=40,
    )
    assert conv
    np.testing.assert_allclose(roots, np.array([0.20, w_cross, 0.36]), rtol=0.0, atol=1e-6)

    # 2. Exact initial guess with max_iter=1 certifies convergence cleanly.
    roots_1, _, _, conv_1, _ = _solve_folded_adc2_roots(
        lambda v, _om: (diag * v, 0.0),
        diag,
        2,
        np.array([0.20, 0.36]),
        init_vecs,
        0.50,
        tol=1e-7,
        max_iter=1,
    )
    assert conv_1
    np.testing.assert_allclose(roots_1, np.array([0.20, 0.36]), rtol=0.0, atol=1e-7)

    # 3. Coarse tol near d2_min never evaluates omega past safe_upper.
    max_omega_seen = -np.inf
    d2_pole = 0.50
    safe_up = d2_pole - 1e-4
    diag_pole = np.linspace(0.60, 2.0, n_dim)
    diag_pole[0] = 0.5002

    def pole_matvec(v: np.ndarray, omega: float) -> tuple[np.ndarray, float]:
        nonlocal max_omega_seen
        max_omega_seen = max(max_omega_seen, omega)
        return diag_pole * v, 0.0

    for guess_om in (safe_up, safe_up - 1e-5):
        max_omega_seen = -np.inf
        _, _, _, conv_pole, _ = _solve_folded_adc2_roots(
            pole_matvec,
            diag_pole,
            1,
            np.array([guess_om]),
            init_vecs[:, :3],
            d2_pole,
            tol=1e-3,
            max_iter=10,
        )
        assert max_omega_seen <= safe_up + 1e-12
        assert not conv_pole

    # 4. Orthogonal-irrep state crossing during small local Newton shift (< 1e-2)
    # must still be detected when final certification probes the full subspace.
    d2_loc = 0.40
    diag_loc = np.linspace(0.55, 2.50, n_dim)
    diag_loc[0] = 0.35
    diag_loc[1] = 0.3445
    diag_loc[2] = 0.3448
    diag_loc[20] = 0.38
    c0_sq = 0.0004
    c20_sq = 0.0023

    def local_cross_matvec(v: np.ndarray, omega: float) -> tuple[np.ndarray, float]:
        out = diag_loc * v
        denom = d2_loc - omega
        out[0] -= (c0_sq / denom) * v[0]
        out[20] -= (c20_sq / denom) * v[20]
        x2_n2 = float((c0_sq * (v[0] ** 2) + c20_sq * (v[20] ** 2)) / (denom * denom))
        return out, x2_n2

    w20_exact = 0.5 * (0.78 - np.sqrt(0.78 * 0.78 - 4.0 * (0.38 * 0.40 - c20_sq)))
    w0_exact = 0.5 * (0.75 - np.sqrt(0.75 * 0.75 - 4.0 * (0.35 * 0.40 - c0_sq)))
    assert w20_exact < w0_exact < 0.3445
    # At omega_guess=0.334, state 20 sits above states {0, 1, 2}, then drops below
    # state 0 within a < 1e-2 Newton step toward 0.343.
    roots_loc, _, _, conv_loc, _ = _solve_folded_adc2_roots(
        local_cross_matvec,
        diag_loc,
        2,
        np.array([0.334, 0.3445]),
        init_vecs[:, :3],
        d2_loc,
        tol=1e-7,
        max_iter=40,
    )
    assert conv_loc
    np.testing.assert_allclose(roots_loc, np.array([w20_exact, w0_exact]), rtol=0.0, atol=1e-6)


def test_resolve_excited_backend_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify auto routing honors Metal availability, env, device, size, and tolerance."""

    assert resolve_excited_backend("cpu", n_dim=10_000, n_aux=2_000) == "cpu"

    # Under pytest's CPU default device, auto stays on CPU regardless of size.
    assert mx.default_device() == mx.cpu
    assert resolve_excited_backend("auto", n_dim=10_000, n_aux=2_000) == "cpu"

    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    # MLX_ATOMISTIC_DEVICE=cpu overrides auto even before mx.default_device changes.
    monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "cpu")
    assert resolve_excited_backend("auto", n_dim=10_000, n_aux=2_000) == "cpu"
    assert resolve_excited_backend("metal", n_dim=10, n_aux=10) == "metal"

    monkeypatch.delenv("MLX_ATOMISTIC_DEVICE", raising=False)
    assert resolve_excited_backend("auto", n_dim=64, n_aux=100) == "cpu"
    assert resolve_excited_backend("auto", n_dim=512, n_aux=100) == "metal"
    assert resolve_excited_backend("auto", n_dim=200, n_aux=5_000) == "metal"
    assert resolve_excited_backend("auto", n_dim=2_000, n_aux=2_000, tol=1e-8) == "metal"
    assert resolve_excited_backend("auto", n_dim=2_000, n_aux=2_000, tol=1e-10) == "cpu"
    assert resolve_excited_backend("metal", n_dim=10, n_aux=10, tol=1e-10) == "metal"

    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    assert resolve_excited_backend("auto", n_dim=10_000, n_aux=2_000) == "cpu"
    with pytest.raises(RuntimeError, match="Metal"):
        resolve_excited_backend("metal", n_dim=10, n_aux=10)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("name", "atoms", "n_roots", "n_frozen"),
    [
        ("h2o", _H2O_ANGSTROM, 4, 0),
        ("h2co", _H2CO_ANGSTROM, 4, 1),
        ("ethylene", _ETHYLENE_ANGSTROM, 4, 2),
        ("butadiene", _BUTADIENE_ANGSTROM, 3, 4),
    ],
)
def test_closed_shell_excited_metal_parity(
    name: str,
    atoms: list[tuple[str, tuple[float, float, float]]],
    n_roots: int,
    n_frozen: int,
) -> None:
    """Verify Metal RI-CIS, RI-CIS(D), and RI-ADC(2) parity against CPU float64."""

    _require_metal()
    sys = _sys_from_atoms(atoms)
    ri = build_ri_integrals(
        sys,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-rifit" if name == "h2o" else None,
    )
    rhf = run_rhf(ri, config=_TIGHT_RHF_CFG)
    assert rhf.converged
    dipole_ao = compute_dipole_integrals(load_basis(sys, "def2-svp"))

    spin_states = ("singlet", "triplet") if name in ("h2o", "h2co") else ("singlet",)
    for spin_state in spin_states:
        cis_cpu = run_ri_cis(
            rhf,
            ri,
            dipole_ao=dipole_ao,
            spin_state=spin_state,
            n_roots=n_roots,
            n_frozen=n_frozen,
            backend="cpu",
        )
        cis_gpu = run_ri_cis(
            rhf,
            ri,
            dipole_ao=dipole_ao,
            spin_state=spin_state,
            n_roots=n_roots,
            n_frozen=n_frozen,
            backend="metal",
        )
        assert cis_cpu.converged and cis_gpu.converged
        np.testing.assert_allclose(
            cis_gpu.excitation_energies,
            cis_cpu.excitation_energies,
            rtol=0.0,
            atol=1e-4,
        )
        assert cis_cpu.oscillator_strengths is not None
        assert cis_gpu.oscillator_strengths is not None
        np.testing.assert_allclose(
            cis_gpu.oscillator_strengths,
            cis_cpu.oscillator_strengths,
            rtol=0.0,
            atol=1e-3,
        )

        cisd_cpu = run_ri_cis_d(
            rhf,
            ri,
            dipole_ao=dipole_ao,
            spin_state=spin_state,
            n_roots=n_roots,
            n_frozen=n_frozen,
            backend="cpu",
        )
        cisd_gpu = run_ri_cis_d(
            rhf,
            ri,
            dipole_ao=dipole_ao,
            spin_state=spin_state,
            n_roots=n_roots,
            n_frozen=n_frozen,
            backend="metal",
        )
        assert cisd_cpu.converged and cisd_gpu.converged
        np.testing.assert_allclose(
            cisd_gpu.excitation_energies,
            cisd_cpu.excitation_energies,
            rtol=0.0,
            atol=1e-4,
        )
        assert abs(cisd_gpu.mp2_correlation_energy - cisd_cpu.mp2_correlation_energy) <= 1e-4

        adc_cpu = run_ri_adc2(
            rhf,
            ri,
            dipole_ao=dipole_ao,
            spin_state=spin_state,
            n_roots=n_roots,
            n_frozen=n_frozen,
            backend="cpu",
        )
        adc_gpu = run_ri_adc2(
            rhf,
            ri,
            dipole_ao=dipole_ao,
            spin_state=spin_state,
            n_roots=n_roots,
            n_frozen=n_frozen,
            backend="metal",
        )
        assert adc_cpu.converged and adc_gpu.converged
        np.testing.assert_allclose(
            adc_gpu.excitation_energies,
            adc_cpu.excitation_energies,
            rtol=0.0,
            atol=1e-4,
        )
        assert adc_cpu.oscillator_strengths is not None
        assert adc_gpu.oscillator_strengths is not None
        np.testing.assert_allclose(
            adc_gpu.oscillator_strengths,
            adc_cpu.oscillator_strengths,
            rtol=0.0,
            atol=1e-3,
        )
        np.testing.assert_allclose(
            adc_gpu.singles_norm_sq,
            adc_cpu.singles_norm_sq,
            rtol=0.0,
            atol=1e-3,
        )
        assert abs(adc_gpu.mp2_correlation_energy - adc_cpu.mp2_correlation_energy) <= 1e-4


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("name", "atoms", "charge", "spin", "n_roots", "n_frozen"),
    [
        ("o2_triplet", _O2_TRIPLET_ANGSTROM, 0, 2, 3, 2),
        ("ch2_triplet", _CH2_TRIPLET_ANGSTROM, 0, 2, 3, 1),
        ("oh_radical", _OH_RADICAL_ANGSTROM, 0, 1, 3, 1),
        ("h2_plus", _H2_PLUS_ANGSTROM, 1, 1, 2, 0),
    ],
)
def test_open_shell_excited_metal_parity(
    name: str,
    atoms: list[tuple[str, tuple[float, float, float]]],
    charge: int,
    spin: int,
    n_roots: int,
    n_frozen: int,
) -> None:
    """Verify Metal RI-UCIS and RI-UADC(2) parity against CPU float64."""

    _require_metal()
    sys = _sys_from_atoms(atoms, charge=charge, spin=spin)
    ri = build_ri_integrals(
        sys,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-rifit" if name == "ch2_triplet" else None,
    )
    uhf = run_uhf(ri, spin=spin, config=_TIGHT_UHF_CFG)
    assert uhf.converged
    dipole_ao = compute_dipole_integrals(load_basis(sys, "def2-svp"))

    ucis_cpu = run_ri_ucis(
        uhf,
        ri,
        dipole_ao=dipole_ao,
        n_roots=n_roots,
        n_frozen=n_frozen,
        backend="cpu",
    )
    ucis_gpu = run_ri_ucis(
        uhf,
        ri,
        dipole_ao=dipole_ao,
        n_roots=n_roots,
        n_frozen=n_frozen,
        backend="metal",
    )
    assert ucis_cpu.converged and ucis_gpu.converged
    np.testing.assert_allclose(
        ucis_gpu.excitation_energies,
        ucis_cpu.excitation_energies,
        rtol=0.0,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        ucis_gpu.excited_s_squared,
        ucis_cpu.excited_s_squared,
        rtol=0.0,
        atol=1e-3,
    )
    assert ucis_cpu.oscillator_strengths is not None
    assert ucis_gpu.oscillator_strengths is not None
    np.testing.assert_allclose(
        ucis_gpu.oscillator_strengths,
        ucis_cpu.oscillator_strengths,
        rtol=0.0,
        atol=1e-3,
    )

    uadc_cpu = run_ri_uadc2(
        uhf,
        ri,
        dipole_ao=dipole_ao,
        n_roots=n_roots,
        n_frozen=n_frozen,
        backend="cpu",
    )
    uadc_gpu = run_ri_uadc2(
        uhf,
        ri,
        dipole_ao=dipole_ao,
        n_roots=n_roots,
        n_frozen=n_frozen,
        backend="metal",
    )
    assert uadc_cpu.converged and uadc_gpu.converged
    np.testing.assert_allclose(
        uadc_gpu.excitation_energies,
        uadc_cpu.excitation_energies,
        rtol=0.0,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        uadc_gpu.excited_s_squared,
        uadc_cpu.excited_s_squared,
        rtol=0.0,
        atol=1e-3,
    )
    assert uadc_cpu.oscillator_strengths is not None
    assert uadc_gpu.oscillator_strengths is not None
    np.testing.assert_allclose(
        uadc_gpu.oscillator_strengths,
        uadc_cpu.oscillator_strengths,
        rtol=0.0,
        atol=1e-3,
    )
    assert abs(uadc_gpu.ump2_correlation_energy - uadc_cpu.ump2_correlation_energy) <= 1e-4


@pytest.mark.gpu
def test_excited_metal_multislab_and_auto_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify multi-slab/multi-tile Metal streaming and auto-backend routing."""

    _require_metal()
    h2co = _sys_from_atoms(_H2CO_ANGSTROM)
    ri_h2co = build_ri_integrals(h2co, "def2-svp", aux_basis="def2-svp-jkfit")
    rhf_h2co = run_rhf(ri_h2co, config=_TIGHT_RHF_CFG)

    ch2 = _sys_from_atoms(_CH2_TRIPLET_ANGSTROM, spin=2)
    ri_ch2 = build_ri_integrals(ch2, "def2-svp", aux_basis="def2-svp-jkfit")
    uhf_ch2 = run_uhf(ri_ch2, spin=2, config=_TIGHT_UHF_CFG)

    dip_h2co = compute_dipole_integrals(load_basis(h2co, "def2-svp"))
    dip_ch2 = compute_dipole_integrals(load_basis(ch2, "def2-svp"))
    adc_cpu = run_ri_adc2(rhf_h2co, ri_h2co, dipole_ao=dip_h2co, n_roots=3, backend="cpu")
    uadc_cpu = run_ri_uadc2(uhf_ch2, ri_ch2, dipole_ao=dip_ch2, n_roots=2, backend="cpu")

    # Force multi-slab and multi-tile execution paths on small systems.
    with monkeypatch.context() as patch:
        patch.setattr(_excited_metal_mod, "_TRANSFORM_CHUNK_CAP_BYTES", 8192)
        patch.setattr(_excited_metal_mod, "_CIS_RESIDENT_CAP_BYTES", 1024)
        patch.setattr(_excited_metal_mod, "_CIS_SLAB_CAP_BYTES", 4096)
        patch.setattr(_excited_metal_mod, "_ADC2_SLAB_CAP_BYTES", 4096)
        patch.setattr(_excited_metal_mod, "_ADC2_PAIR_CAP_BYTES", 4096)
        patch.setattr(_excited_metal_mod, "_V_RESIDENT_CAP_BYTES", 1024)
        adc_tiled = run_ri_adc2(
            rhf_h2co,
            ri_h2co,
            dipole_ao=dip_h2co,
            n_roots=3,
            backend="metal",
        )
        uadc_tiled = run_ri_uadc2(
            uhf_ch2,
            ri_ch2,
            dipole_ao=dip_ch2,
            n_roots=2,
            backend="metal",
        )

    np.testing.assert_allclose(
        adc_tiled.excitation_energies,
        adc_cpu.excitation_energies,
        rtol=0.0,
        atol=1e-4,
    )
    assert adc_cpu.oscillator_strengths is not None
    assert adc_tiled.oscillator_strengths is not None
    np.testing.assert_allclose(
        adc_tiled.oscillator_strengths,
        adc_cpu.oscillator_strengths,
        rtol=0.0,
        atol=1e-3,
    )
    np.testing.assert_allclose(
        uadc_tiled.excitation_energies,
        uadc_cpu.excitation_energies,
        rtol=0.0,
        atol=1e-4,
    )
    assert uadc_cpu.oscillator_strengths is not None
    assert uadc_tiled.oscillator_strengths is not None
    np.testing.assert_allclose(
        uadc_tiled.oscillator_strengths,
        uadc_cpu.oscillator_strengths,
        rtol=0.0,
        atol=1e-3,
    )

    # Confirm multi-slab apply_m11_2 stays GPU-resident between pass 1 and pass 2
    # on both singlet and triplet closed-shell ADC(2) and open-shell UADC(2).
    rng = np.random.default_rng(7)
    orig_mx_array = mx.array
    for spin_state in ("singlet", "triplet"):
        with (
            monkeypatch.context() as patch,
            _ClosedShellADC2Context(
                rhf_h2co,
                ri_h2co,
                n_frozen=0,
                spin_state=spin_state,
                backend="cpu",
            ) as ctx_cpu,
            _ClosedShellADC2Context(
                rhf_h2co,
                ri_h2co,
                n_frozen=0,
                spin_state=spin_state,
                backend="metal",
            ) as ctx_gpu,
        ):
            assert ctx_gpu._adc2_metal is not None
            ctx_gpu._adc2_metal.bi_slab = 2
            x_probe = rng.standard_normal((ctx_cpu.n_occ_act, ctx_cpu.n_virt))
            sig_cpu = ctx_cpu.apply_m11_2(x_probe)
            ctx_gpu._adc2_metal.precompute_mp2_and_self_energies()

            upload_count = 0

            def _counting_mx_array(*args, _orig=orig_mx_array, **kwargs):
                nonlocal upload_count
                if kwargs.get("dtype") != mx.int32:
                    upload_count += 1
                return _orig(*args, **kwargs)

            patch.setattr(_excited_metal_mod.mx, "array", _counting_mx_array)
            sig_gpu = ctx_gpu.apply_m11_2(x_probe)
            # Only the input x_vec is uploaded because y1 and y2 stay on GPU between passes.
            assert upload_count == 1
            np.testing.assert_allclose(sig_gpu, sig_cpu, rtol=0.0, atol=1e-4)

    with (
        monkeypatch.context() as patch,
        _OpenShellUADC2Context(uhf_ch2, ri_ch2, n_frozen=0, backend="cpu") as uctx_cpu,
        _OpenShellUADC2Context(uhf_ch2, ri_ch2, n_frozen=0, backend="metal") as uctx_gpu,
    ):
        assert uctx_gpu._uadc2_metal is not None
        uctx_gpu._uadc2_metal.bi_slab_a = 1
        uctx_gpu._uadc2_metal.bi_slab_b = 1
        uctx_gpu._uadc2_metal.bi_slab_ab = 1
        xa_probe = rng.standard_normal((uctx_cpu.noa, uctx_cpu.nva))
        xb_probe = rng.standard_normal((uctx_cpu.nob, uctx_cpu.nvb))
        sa_cpu, sb_cpu = uctx_cpu.apply_m11_2(xa_probe, xb_probe)
        uctx_gpu._uadc2_metal.precompute_ump2_and_self_energies()

        orig_mx_array = mx.array
        u_upload_count = 0

        def _counting_u_mx_array(*args, **kwargs):
            nonlocal u_upload_count
            if kwargs.get("dtype") != mx.int32:
                u_upload_count += 1
            return orig_mx_array(*args, **kwargs)

        patch.setattr(_excited_metal_mod.mx, "array", _counting_u_mx_array)
        sa_gpu, sb_gpu = uctx_gpu.apply_m11_2(xa_probe, xb_probe)
        # Only xa_gpu and xb_gpu are uploaded because pass-1 intermediates stay on GPU.
        assert u_upload_count == 2
        np.testing.assert_allclose(sa_gpu, sa_cpu, rtol=0.0, atol=1e-4)
        np.testing.assert_allclose(sb_gpu, sb_cpu, rtol=0.0, atol=1e-4)

    # Confirm backend="auto" engages Metal on a larger system when Metal is default.
    but = _sys_from_atoms(_BUTADIENE_ANGSTROM)
    ri_but = build_ri_integrals(but, "def2-svp", aux_basis="def2-svp-jkfit")
    rhf_but = run_rhf(ri_but, config=_TIGHT_RHF_CFG)
    cis_cpu = run_ri_cis(rhf_but, ri_but, n_roots=3, n_frozen=4, backend="cpu")
    with metal_device(monkeypatch):
        n_dim = (rhf_but.n_occ - 4) * (rhf_but.n_mo - rhf_but.n_occ)
        assert resolve_excited_backend("auto", n_dim=n_dim, n_aux=ri_but.n_aux) == "metal"
        cis_auto = run_ri_cis(rhf_but, ri_but, n_roots=3, n_frozen=4, backend="auto")
    np.testing.assert_allclose(
        cis_auto.excitation_energies,
        cis_cpu.excitation_energies,
        rtol=0.0,
        atol=1e-4,
    )


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("name", "atoms", "charge", "spin"),
    [
        ("o2_triplet", _O2_TRIPLET_ANGSTROM, 0, 2),
        ("ch2_triplet", _CH2_TRIPLET_ANGSTROM, 0, 2),
        ("oh_radical", _OH_RADICAL_ANGSTROM, 0, 1),
        ("h2_triplet", _H2_TRIPLET_ANGSTROM, 0, 2),
        ("h2_plus", _H2_PLUS_ANGSTROM, 1, 1),
    ],
)
def test_uhf_and_ump2_mlx_fp32_metal_parity(
    name: str,
    atoms: list[tuple[str, tuple[float, float, float]]],
    charge: int,
    spin: int,
) -> None:
    """Verify Metal mlx_fp32 UHF and UMP2 parity against CPU float64."""

    _require_metal()
    sys = _sys_from_atoms(atoms, charge=charge, spin=spin)
    ri = build_ri_integrals(sys, "def2-svp", aux_basis="def2-svp-jkfit")

    uhf_cpu = run_uhf(ri, spin=spin, config=_TIGHT_UHF_CFG)
    uhf_gpu = run_uhf(
        ri,
        spin=spin,
        config=UHFConfig(
            max_iterations=200,
            energy_tol=1e-9,
            density_tol=1e-7,
            grad_tol=1e-6,
            backend="mlx_fp32",
        ),
    )
    assert uhf_cpu.converged and uhf_gpu.converged
    assert uhf_gpu.backend_used == "mlx_fp32"
    assert any(info.route == "gpu_fp32" for info in uhf_gpu.gemm_info)
    assert abs(uhf_gpu.total_energy - uhf_cpu.total_energy) <= 1e-5
    assert abs(uhf_gpu.s_squared - uhf_cpu.s_squared) <= 1e-4

    # Evaluate UMP2 from the shared CPU UHF reference to isolate UMP2 Metal error.
    ump2_cpu = run_riump2(uhf_cpu, ri, system=sys, config=RIUMP2Config(backend="cpu"))
    ump2_gpu = run_riump2(uhf_cpu, ri, system=sys, config=RIUMP2Config(backend="mlx_fp32"))
    assert ump2_gpu.backend_used == "mlx_fp32"
    if ump2_cpu.correlation_energy != 0.0:
        assert any(info.route == "gpu_fp32" for info in ump2_gpu.gemm_info)
    assert abs(ump2_gpu.total_energy - ump2_cpu.total_energy) <= 1e-5
    assert abs(ump2_gpu.correlation_energy - ump2_cpu.correlation_energy) <= 1e-5
    assert abs(ump2_gpu.alpha_alpha_energy - ump2_cpu.alpha_alpha_energy) <= 1e-5
    assert abs(ump2_gpu.beta_beta_energy - ump2_cpu.beta_beta_energy) <= 1e-5
    assert abs(ump2_gpu.opposite_spin_energy - ump2_cpu.opposite_spin_energy) <= 1e-5

    # Also verify initial_density entry path on OH radical.
    if name == "oh_radical":
        uhf_from_density = run_uhf(
            ri,
            spin=spin,
            initial_density=(uhf_cpu.density_matrix_alpha, uhf_cpu.density_matrix_beta),
            config=UHFConfig(backend="mlx_fp32"),
        )
        assert uhf_from_density.converged
        assert abs(uhf_from_density.total_energy - uhf_cpu.total_energy) <= 1e-5


@pytest.mark.gpu
def test_uhf_mlx_fp32_resident_and_streaming_budgets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify separated resident-input vs scratch-slab budgets in Metal mlx_fp32 UHF."""

    _require_metal()
    ch2 = _sys_from_atoms(_CH2_TRIPLET_ANGSTROM, spin=2)
    ri = build_ri_integrals(ch2, "def2-svp", aux_basis="def2-svp-jkfit")
    uhf_cpu = run_uhf(ri, spin=2, config=_TIGHT_UHF_CFG)

    # Small scratch slab cap with large resident cap keeps B on GPU across iterations.
    with monkeypatch.context() as patch:
        patch.setattr(_uhf_mod, "_UHF_GPU_FP32_SLAB_CAP_BYTES", 8192)
        uhf_resident = run_uhf(ri, spin=2, config=UHFConfig(backend="mlx_fp32"))
    assert uhf_resident.converged
    assert len(uhf_resident.gemm_info) > uhf_resident.iterations
    assert abs(uhf_resident.total_energy - uhf_cpu.total_energy) <= 1e-5
    b_fp32_bytes = 4 * ri.b_tensor.size
    total_resident_copy = sum(info.copy_bytes for info in uhf_resident.gemm_info)

    # Tight resident cap forces bounded host->GPU streaming fallback per slab.
    with monkeypatch.context() as patch:
        patch.setattr(_uhf_mod, "_UHF_GPU_FP32_SLAB_CAP_BYTES", 8192)
        patch.setattr(_uhf_mod, "_UHF_GPU_FP32_RESIDENT_CAP_BYTES", 8192)
        uhf_stream = run_uhf(ri, spin=2, config=UHFConfig(backend="mlx_fp32"))
    assert uhf_stream.converged
    assert len(uhf_stream.gemm_info) > uhf_stream.iterations
    assert abs(uhf_stream.total_energy - uhf_cpu.total_energy) <= 1e-5
    total_stream_copy = sum(info.copy_bytes for info in uhf_stream.gemm_info)
    assert total_stream_copy - total_resident_copy >= (uhf_stream.iterations - 1) * b_fp32_bytes


@pytest.mark.gpu
def test_ump2_metal_multitile_frozen_core_and_gpu_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multi-tile, frozen-core, aux_basis_mp2, and GPU b_iap reuse on Metal UMP2."""

    _require_metal()
    ch2 = _sys_from_atoms(_CH2_TRIPLET_ANGSTROM, spin=2)
    ri = build_ri_integrals(
        ch2,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-rifit",
    )
    uhf_cpu = run_uhf(ri, spin=2, config=_TIGHT_UHF_CFG)

    # Verify frozen_core=True + separate aux_basis_mp2 + block_size=1 multi-tile on mlx_fp32.
    cfg_cpu = RIUMP2Config(backend="cpu", frozen_core=True, block_size=1)
    cfg_gpu = RIUMP2Config(backend="mlx_fp32", frozen_core=True, block_size=1)
    ump2_cpu = run_riump2(uhf_cpu, ri, system=ch2, config=cfg_cpu)
    ump2_gpu = run_riump2(uhf_cpu, ri, system=ch2, config=cfg_gpu)
    assert ump2_gpu.n_frozen == 1
    assert any(info.route == "gpu_fp32" for info in ump2_gpu.gemm_info)
    assert len(ump2_gpu.gemm_info) >= 6
    assert abs(ump2_gpu.total_energy - ump2_cpu.total_energy) <= 1e-5
    assert abs(ump2_gpu.alpha_alpha_energy - ump2_cpu.alpha_alpha_energy) <= 1e-5
    assert abs(ump2_gpu.beta_beta_energy - ump2_cpu.beta_beta_energy) <= 1e-5
    assert abs(ump2_gpu.opposite_spin_energy - ump2_cpu.opposite_spin_energy) <= 1e-5

    # Verify _build_spin_b_iap_metal returns GPU mx.array directly and feeds OS without copy.
    b_corr = ri.b_tensor_mp2
    assert b_corr is not None
    c_oa = uhf_cpu.mo_coefficients_alpha[:, 1 : uhf_cpu.n_alpha]
    c_va = uhf_cpu.mo_coefficients_alpha[:, uhf_cpu.n_alpha :]
    c_ob = uhf_cpu.mo_coefficients_beta[:, 1 : uhf_cpu.n_beta]
    c_vb = uhf_cpu.mo_coefficients_beta[:, uhf_cpu.n_beta :]
    b_iap_a_gpu = _ump2_metal_mod._build_spin_b_iap_metal(
        b_corr,
        c_oa,
        c_va,
        return_gpu=True,
    )
    b_iap_b_gpu = _ump2_metal_mod._build_spin_b_iap_metal(
        b_corr,
        c_ob,
        c_vb,
        return_gpu=True,
    )
    assert isinstance(b_iap_a_gpu, mx.array)
    assert isinstance(b_iap_b_gpu, mx.array)
    e_os_multi, infos_multi = _ump2_metal_mod.run_riump2_os_mlx_fp32(
        b_iap_a_gpu,
        b_iap_b_gpu,
        uhf_cpu.mo_energies_alpha[1 : uhf_cpu.n_alpha],
        uhf_cpu.mo_energies_alpha[uhf_cpu.n_alpha :],
        uhf_cpu.mo_energies_beta[1 : uhf_cpu.n_beta],
        uhf_cpu.mo_energies_beta[uhf_cpu.n_beta :],
        block_a=1,
        block_b=1,
        working_set_bytes=None,
        _cap_bytes=1,
    )
    assert abs(e_os_multi - ump2_cpu.opposite_spin_energy) <= 1e-5
    assert len(infos_multi) == (uhf_cpu.n_alpha - 1) * (uhf_cpu.n_beta - 1)
    # GPU-resident b_iap feeds opposite-spin tiles without host->GPU re-uploads
    # (only small double-float partial readbacks are counted in copy_bytes).
    e_os_host, infos_host = _ump2_metal_mod.run_riump2_os_mlx_fp32(
        np.asarray(b_iap_a_gpu, dtype=np.float32),
        np.asarray(b_iap_b_gpu, dtype=np.float32),
        uhf_cpu.mo_energies_alpha[1 : uhf_cpu.n_alpha],
        uhf_cpu.mo_energies_alpha[uhf_cpu.n_alpha :],
        uhf_cpu.mo_energies_beta[1 : uhf_cpu.n_beta],
        uhf_cpu.mo_energies_beta[uhf_cpu.n_beta :],
        block_a=1,
        block_b=1,
        working_set_bytes=None,
        _cap_bytes=1,
    )
    assert abs(e_os_host - e_os_multi) <= 1e-6
    assert sum(info.copy_bytes for info in infos_multi) < sum(
        info.copy_bytes for info in infos_host
    )
    # Also verify low-budget host-staging fallback.
    with monkeypatch.context() as patch:
        patch.setattr(_ump2_metal_mod, "_UMP2_METAL_RESIDENT_B_IAP_CAP_BYTES", 0)
        b_iap_a_host = _ump2_metal_mod._build_spin_b_iap_metal(
            b_corr,
            c_oa,
            c_va,
            return_gpu=True,
        )
        assert isinstance(b_iap_a_host, np.ndarray)
    del b_iap_a_gpu, b_iap_b_gpu


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("atoms", "charge", "spin"),
    [
        (_O2_TRIPLET_ANGSTROM, 0, 2),
        (_CH2_TRIPLET_ANGSTROM, 0, 2),
        (_OH_RADICAL_ANGSTROM, 0, 1),
        (_H2_TRIPLET_ANGSTROM, 0, 2),
        (_H2_PLUS_ANGSTROM, 1, 1),
    ],
)
def test_uhf_and_ump2_ozaki_metal_parity(
    ozaki_gpu,
    atoms: list[tuple[str, tuple[float, float, float]]],
    charge: int,
    spin: int,
) -> None:
    """Verify Apple10 Ozaki-II UHF and UMP2 match CPU float64 to <= 1e-10 Ha."""

    del ozaki_gpu
    sys = _sys_from_atoms(atoms, charge=charge, spin=spin)
    ri = build_ri_integrals(sys, "def2-svp", aux_basis="def2-svp-jkfit")

    uhf_cpu = run_uhf(ri, spin=spin, config=_TIGHT_UHF_CFG)
    uhf_oz = run_uhf(
        ri,
        spin=spin,
        config=UHFConfig(
            max_iterations=200,
            energy_tol=1e-13,
            density_tol=1e-11,
            grad_tol=1e-11,
            backend="ozaki",
            ozaki_min_dim=1,
            ozaki_min_ops=1,
        ),
    )
    assert uhf_cpu.converged and uhf_oz.converged
    assert uhf_oz.backend_used == "ozaki"
    assert any(info.route == "gpu" for info in uhf_oz.gemm_info)
    assert abs(uhf_oz.total_energy - uhf_cpu.total_energy) <= 1e-10
    assert abs(uhf_oz.s_squared - uhf_cpu.s_squared) <= 1e-10

    ump2_cpu = run_riump2(uhf_cpu, ri, system=sys, config=RIUMP2Config(backend="cpu"))
    ump2_oz = run_riump2(
        uhf_cpu,
        ri,
        system=sys,
        config=RIUMP2Config(
            backend="ozaki",
            ozaki_min_dim=1,
            ozaki_min_ops=1,
        ),
    )
    assert ump2_oz.backend_used == "ozaki"
    if ump2_cpu.correlation_energy != 0.0:
        assert any(info.route == "gpu" for info in ump2_oz.gemm_info)
    assert abs(ump2_oz.total_energy - ump2_cpu.total_energy) <= 1e-10
    assert abs(ump2_oz.correlation_energy - ump2_cpu.correlation_energy) <= 1e-10
    assert abs(ump2_oz.alpha_alpha_energy - ump2_cpu.alpha_alpha_energy) <= 1e-10
    assert abs(ump2_oz.beta_beta_energy - ump2_cpu.beta_beta_energy) <= 1e-10
    assert abs(ump2_oz.opposite_spin_energy - ump2_cpu.opposite_spin_energy) <= 1e-10

    # Also verify Ozaki-II multi-tile + frozen_core + aux_basis_mp2 on CH2 triplet.
    if spin == 2 and len(atoms) == 3:
        ri_rifit = build_ri_integrals(
            sys,
            "def2-svp",
            aux_basis="def2-svp-jkfit",
            aux_basis_mp2="def2-svp-rifit",
        )
        uhf_ri = run_uhf(ri_rifit, spin=spin, config=_TIGHT_UHF_CFG)
        ump2_fc_cpu = run_riump2(
            uhf_ri,
            ri_rifit,
            system=sys,
            config=RIUMP2Config(backend="cpu", frozen_core=True, block_size=1),
        )
        ump2_fc_oz = run_riump2(
            uhf_ri,
            ri_rifit,
            system=sys,
            config=RIUMP2Config(
                backend="ozaki",
                frozen_core=True,
                block_size=1,
                ozaki_min_dim=1,
                ozaki_min_ops=1,
            ),
        )
        assert ump2_fc_oz.n_frozen == 1
        assert any(info.route == "gpu" for info in ump2_fc_oz.gemm_info)
        assert abs(ump2_fc_oz.total_energy - ump2_fc_cpu.total_energy) <= 1e-10
        assert abs(ump2_fc_oz.opposite_spin_energy - ump2_fc_cpu.opposite_spin_energy) <= 1e-10


@pytest.mark.gpu
def test_metal_cache_and_memory_limits_restored() -> None:
    """Verify Metal excited-state and UHF/UMP2 runs restore MLX cache and memory limits."""

    _require_metal()
    sentinel_cache = 321 << 20
    sentinel_mem = 654 << 20
    orig_cache = mx.set_cache_limit(sentinel_cache)
    orig_mem = mx.set_memory_limit(sentinel_mem)
    try:
        h2co = _sys_from_atoms(_H2CO_ANGSTROM)
        ri_h2co = build_ri_integrals(h2co, "def2-svp", aux_basis="def2-svp-jkfit")
        rhf_h2co = run_rhf(ri_h2co, config=_TIGHT_RHF_CFG)

        run_ri_cis(rhf_h2co, ri_h2co, n_roots=2, backend="metal")
        run_ri_cis_d(rhf_h2co, ri_h2co, n_roots=2, backend="metal")
        run_ri_adc2(rhf_h2co, ri_h2co, n_roots=2, backend="metal")

        ch2 = _sys_from_atoms(_CH2_TRIPLET_ANGSTROM, spin=2)
        ri_ch2 = build_ri_integrals(ch2, "def2-svp", aux_basis="def2-svp-jkfit")
        uhf_ch2 = run_uhf(ri_ch2, spin=2, config=UHFConfig(backend="mlx_fp32"))
        run_riump2(uhf_ch2, ri_ch2, system=ch2, config=RIUMP2Config(backend="mlx_fp32"))
        run_ri_ucis(uhf_ch2, ri_ch2, n_roots=2, backend="metal")
        run_ri_uadc2(uhf_ch2, ri_ch2, n_roots=2, backend="metal")

        assert mx.set_cache_limit(sentinel_cache) == sentinel_cache
        assert mx.set_memory_limit(sentinel_mem) == sentinel_mem
        mx.clear_cache()
        assert mx.get_active_memory() < (8 << 20)
    finally:
        mx.set_cache_limit(orig_cache)
        mx.set_memory_limit(orig_mem)
