"""Closed-shell ADC(2) operator diagnostics and root ordering."""

from dataclasses import replace

import numpy as np
import pytest

from mlx_atomistic.qc import (
    MolecularSystem,
    RHFConfig,
    build_ri_integrals,
    excited,
    run_rhf,
    run_ri_adc2,
)
from tests.helpers.metal import metal_device


@pytest.fixture(scope="module")
def water():
    mol = MolecularSystem.from_positions(
        ["O", "H", "H"], [[0, 0, 0], [0, -0.757, 0.587], [0, 0.757, 0.587]], unit="angstrom"
    )
    ri = build_ri_integrals(
        mol,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-rifit",
        eri_backend="cpu",
        eri_precision="fp64",
    )
    ground = run_rhf(ri, config=RHFConfig(backend="cpu"))
    assert ground.converged and ri.b_tensor_mp2 is not None
    return ground, ri


def _reapply(water, result, backend):
    residuals = []
    with excited._ClosedShellADC2Context(
        *water, n_frozen=result.n_frozen, spin_state=result.spin_state, backend=backend
    ) as ctx:
        for energy, amp, weight in zip(
            result.excitation_energies, result.amplitudes, result.singles_norm_sq, strict=True
        ):
            assert 0 < weight < 1
            x = amp.ravel()
            assert x @ x == pytest.approx(weight, abs=1e-13, rel=0)
            unit = x / np.linalg.norm(x)
            sigma, doubles = ctx.m_eff_matvec(unit, energy)
            norm_tol = 1e-12 if result.backend_used == "cpu" else 1e-6
            assert weight * (1 + doubles) == pytest.approx(1, abs=norm_tol, rel=0)
            residuals.append(np.linalg.norm(sigma - energy * unit))
    return np.array(residuals)


@pytest.mark.parametrize("spin", ["singlet", "triplet"])
@pytest.mark.parametrize("budget", [1, 100])
def test_folded_residuals_at_returned_energies(water, spin, budget):
    result = run_ri_adc2(
        *water, n_frozen=1, n_roots=3, spin_state=spin, tol=1e-9, max_iter=budget, backend="auto"
    )
    assert result.backend_used == "cpu"
    assert result.eri_precision == "fp64"
    assert result.converged == (budget == 100)
    norms = result.folded_residual_norms
    assert norms.shape == (3,) and norms.dtype == np.float64 and not norms.flags.writeable
    np.testing.assert_allclose(norms, _reapply(water, result, "cpu"), rtol=0, atol=2e-14)
    assert (max(norms) <= 1e-9) == result.converged


def test_diagnostic_validation_and_copy(water):
    result = run_ri_adc2(*water, n_roots=2, backend="cpu")
    values = result.folded_residual_norms.copy()
    copied = replace(result, folded_residual_norms=values)
    values[:] = 1
    assert copied == result
    with pytest.raises(ValueError, match="read-only"):
        copied.folded_residual_norms[0] = 0.0
    for bad in ([0], [[0, 0]], [0, -1], [0, np.inf], [np.nan, 0]):
        with pytest.raises(ValueError, match="folded_residual_norms"):
            replace(result, folded_residual_norms=bad)
    with pytest.raises(ValueError, match="backend_used"):
        replace(result, backend_used="auto")
    with pytest.raises(ValueError, match="eri_precision"):
        replace(result, eri_precision="fp16")
    for field in ("backend_used", "eri_precision", "folded_residual_norms"):
        assert replace(result, **{field: None}) != result
    assert replace(result, folded_residual_norms=values) != result


def test_precision_includes_second_fitting_basis(water):
    # Model a mixed RI build where the SCF factor alone has full precision.
    ground, ri = water
    mixed = replace(ri, eri_precision="fp32", eri_precision_scf="fp64")
    adc = run_ri_adc2(ground, mixed, n_roots=1, backend="cpu")
    assert adc.backend_used == "cpu" and ground.eri_precision == "fp64"
    assert adc.eri_precision == "fp32"


@pytest.mark.parametrize("partner", [True, False], ids=["partner", "reordered"])
def test_diagnostic_order_and_action_count(partner):
    # A certified partner shares omega but has a different residual. Reversed
    # seeds with a single macro step exercise sorting of unconverged roots.
    diag = np.array([0.2, 0.2000005]) if partner else np.array([0.2, 0.6])
    seeds = np.array([0.2, 0.2]) if partner else np.array([0.5, 0.1])
    calls = 0

    def action(x, omega):
        nonlocal calls
        calls += 1
        return diag * x, 0.25

    args = action, diag, 2, seeds, np.eye(2), 1.0
    baseline = excited._solve_folded_adc2_roots(*args, tol=1e-6, max_iter=1)
    old_calls, calls = calls, 0
    norms = np.full(2, np.nan)
    roots, vecs, weights, converged, iters = excited._solve_folded_adc2_roots(
        *args, tol=1e-6, max_iter=1, residuals_out=norms
    )
    assert calls == old_calls
    assert converged == partner and iters == (1 if partner else 2)
    for left, right in zip(baseline, (roots, vecs, weights, converged, iters), strict=True):
        np.testing.assert_array_equal(left, right)
    np.testing.assert_allclose(roots, np.sort(seeds), atol=1e-15, rtol=0)
    np.testing.assert_allclose(norms, [0, 5e-7] if partner else [0.5, 0.3], atol=1e-15, rtol=0)


@pytest.mark.gpu
def test_adc2_metal_diagnostics_on_same_fp64_factors(water, monkeypatch):
    cpu = run_ri_adc2(*water, n_roots=2, backend="cpu", tol=1e-9)
    actions = 0
    original = excited.ClosedShellADC2MetalOps.apply_folded_doubles

    def counted(self, *args, **kwargs):
        nonlocal actions
        out = original(self, *args, **kwargs)
        if out[0] is not None:
            actions += 1
        return out

    monkeypatch.setattr(excited.ClosedShellADC2MetalOps, "apply_folded_doubles", counted)
    with metal_device(monkeypatch):
        gpu = run_ri_adc2(*water, n_roots=2, backend="metal")
        assert actions > 0 and gpu.backend_used == "metal" and gpu.eri_precision == "fp64"
        assert cpu.converged and gpu.converged
        np.testing.assert_allclose(
            gpu.excitation_energies, cpu.excitation_energies, rtol=0, atol=1e-4
        )
        np.testing.assert_allclose(gpu.singles_norm_sq, cpu.singles_norm_sq, rtol=0, atol=1e-3)
        np.testing.assert_allclose(
            gpu.folded_residual_norms, _reapply(water, gpu, "metal"), rtol=0, atol=1e-7
        )
    # Independently check the Metal roots with the CPU operator on the same RI factors.
    assert np.max(_reapply(water, gpu, "cpu")) < 1e-4
