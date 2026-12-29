"""Closed-shell ADC(2) operator diagnostics and root ordering."""

from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.qc import (
    ADC2Residual,
    MolecularSystem,
    RHFConfig,
    build_ri_integrals,
    evaluate_adc2_residuals,
    excited,
    run_rhf,
    run_ri_adc2,
)
from mlx_atomistic.qc import _excited_metal as metal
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
    checks = evaluate_adc2_residuals(*water, result)
    assert [r.state_index for r in checks] == [1, 2, 3]
    for r, norm, weight in zip(checks, norms, result.singles_norm_sq, strict=True):
        assert isinstance(r, ADC2Residual)
        assert r.residual_norm == pytest.approx(norm, abs=2e-14, rel=0)
        assert abs(r.rayleigh_defect) <= r.residual_norm + 1e-15
        assert r.doubles_norm_sq == pytest.approx(1 - weight, abs=1e-12, rel=0)
        assert r.normalization_error < 1e-12
        assert r.doubles_pole_min > result.excitation_energies.max()


def test_selected_states_share_one_streaming_context_without_resolving(water, monkeypatch):
    result = run_ri_adc2(*water, n_roots=3, backend="cpu", tol=1e-9)
    original = excited._ClosedShellADC2Context.m_eff_matvec
    calls = []

    def count(ctx, x, omega):
        assert ctx.backend == "cpu" and not ctx._dense_4index
        calls.append((ctx, omega))
        return original(ctx, x, omega)

    def forbidden(*args, **kwargs):
        pytest.fail("residual check attempted to solve or rebuild the reference")

    monkeypatch.setattr(excited, "_DENSE_4INDEX_CAP_BYTES", 0)
    monkeypatch.setattr(excited._ClosedShellADC2Context, "m_eff_matvec", count)
    for name in ("run_rhf", "build_ri_integrals", "_solve_folded_adc2_roots"):
        monkeypatch.setattr(excited, name, forbidden)
    measured = evaluate_adc2_residuals(*water, result, state_indices=np.array([3, 1]))
    assert [r.state_index for r in measured] == [3, 1]
    assert calls[0][0] is calls[1][0]
    assert [w for _, w in calls] == list(result.excitation_energies[[2, 0]])
    assert max(r.residual_norm for r in measured) < 1e-9


def test_replay_does_not_trust_native_diagnostics_or_convergence(water):
    result = run_ri_adc2(*water, n_roots=2, backend="cpu", tol=1e-9)
    assert result.converged
    shifted = replace(
        result,
        excitation_energies=result.excitation_energies + 5e-5,
        folded_residual_norms=np.zeros(2),
    )
    (check,) = evaluate_adc2_residuals(*water, shifted, state_indices=[1])
    assert check.residual_norm > 4.9e-5
    assert check.rayleigh_defect < -4.9e-5
    assert shifted.converged and not shifted.folded_residual_norms.any()


def test_cpu_residual_rejects_mismatches_and_invalid_states(water):
    result = run_ri_adc2(*water, n_roots=2, backend="cpu")
    for indices in ((), (0,), (3,), (1, 1), (True,), (1.0,), 1, np.array(1), np.array([[1]])):
        with pytest.raises(ValueError, match="state_indices"):
            evaluate_adc2_residuals(*water, result, state_indices=indices)
    for changes in (
        dict(rhf_energy=result.rhf_energy + 0.001),
        dict(n_virt=result.n_virt + 1),
        dict(amplitudes=result.amplitudes[:1]),
        dict(amplitudes=np.zeros_like(result.amplitudes)),
        dict(singles_norm_sq=0.5 * result.singles_norm_sq),
        dict(excitation_energies=np.full(2, 1e4)),
    ):
        with pytest.raises(ValueError):
            evaluate_adc2_residuals(*water, replace(result, **changes))
    with pytest.raises(ValueError, match="overlap"):
        evaluate_adc2_residuals(water[0], replace(water[1], overlap=water[1].overlap * 1.1), result)
    with pytest.raises(ValueError, match="RHFResult"):
        evaluate_adc2_residuals(None, water[1], result)
    with pytest.raises(ValueError, match="ADC2Result"):
        evaluate_adc2_residuals(*water, None)
    for changes in (
        dict(total_energy=np.nan),
        dict(orbital_energies=water[0].orbital_energies[:-1]),
        dict(orbital_energies=water[0].orbital_energies * np.inf),
        dict(mo_coefficients=water[0].mo_coefficients.astype(complex) + 1j),
        dict(mo_coefficients=water[0].mo_coefficients[:-1]),
        dict(eri_precision="fp32"),
    ):
        with pytest.raises(ValueError):
            evaluate_adc2_residuals(replace(water[0], **changes), water[1], result)
    with pytest.raises(ValueError, match="precision"):
        evaluate_adc2_residuals(*water, replace(result, eri_precision="fp32"))
    legacy = replace(result, eri_precision=None, folded_residual_norms=None)
    assert len(evaluate_adc2_residuals(*water, legacy)) == 2


def test_cpu_check_normalizes_before_evaluating_a_tiny_singles_component(water):
    original = run_ri_adc2(*water, n_roots=1, backend="cpu")
    small = replace(
        original,
        amplitudes=original.amplitudes * 1e-155,
        singles_norm_sq=original.singles_norm_sq * 1e-310,
        excitation_energies=original.excitation_energies + 1e-7,
    )
    (measured,) = evaluate_adc2_residuals(*water, small)
    assert measured.residual_norm > 1e-8 and measured.normalization_error > 0.99
    for weight in (0.0, -1e-310):
        with pytest.raises(ValueError, match="singles"):
            evaluate_adc2_residuals(*water, replace(small, singles_norm_sq=np.array([weight])))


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
    calls = {"seed": 0, "sigma": 0, "full": 0}
    original = excited.ClosedShellADC2MetalOps._folded_action

    def counted(self, *args, return_sigma, reduce_scalars):
        if not return_sigma:
            assert reduce_scalars
            calls["seed"] += 1
        else:
            calls["full" if reduce_scalars else "sigma"] += 1
        return original(self, *args, return_sigma=return_sigma, reduce_scalars=reduce_scalars)

    monkeypatch.setattr(excited.ClosedShellADC2MetalOps, "_folded_action", counted)
    with metal_device(monkeypatch):
        gpu = run_ri_adc2(*water, n_roots=2, backend="metal")
        assert calls["seed"] == 2 and calls["sigma"] > 0 and calls["full"] >= 2
        assert gpu.backend_used == "metal" and gpu.eri_precision == "fp64"
        assert cpu.converged and gpu.converged
        # Hold factors and precision fixed. Force the original full-action
        # callback for every inner product, including complement probes.
        solve = excited._solve_folded_adc2_roots

        def full_actions(*args, **kwargs):
            assert kwargs.pop("sigma_only") is not None
            return solve(*args, **kwargs)

        inner_calls = calls["sigma"]
        with monkeypatch.context() as patch:
            patch.setattr(excited, "_solve_folded_adc2_roots", full_actions)
            baseline = run_ri_adc2(*water, n_roots=2, backend="metal")
        assert calls["sigma"] == inner_calls
        assert baseline.converged and baseline.iterations == gpu.iterations
        for field in (
            "excitation_energies",
            "amplitudes",
            "singles_norm_sq",
            "folded_residual_norms",
        ):
            np.testing.assert_array_equal(getattr(gpu, field), getattr(baseline, field))
        np.testing.assert_allclose(
            gpu.excitation_energies, cpu.excitation_energies, rtol=0, atol=1e-4
        )
        np.testing.assert_allclose(gpu.singles_norm_sq, cpu.singles_norm_sq, rtol=0, atol=1e-3)
        np.testing.assert_allclose(
            gpu.folded_residual_norms, _reapply(water, gpu, "metal"), rtol=0, atol=1e-7
        )
    # Independently check the Metal roots with the CPU operator on the same RI factors.
    checked = evaluate_adc2_residuals(*water, gpu)
    assert max(row.residual_norm for row in checked) < 1e-4
    assert max(row.normalization_error for row in checked) < 1e-4


@pytest.mark.parametrize("dim", [2, 65], ids=["direct", "davidson"])
def test_sigma_only_preserves_newton_and_partner_norms(dim):
    # A nonzero frequency derivative makes the Newton step depend on X2.
    # An exactly degenerate partner needs a separate norm at the accepted root.
    diag = np.linspace(0.6, 0.9, dim)
    diag[:2] = 0.2
    full_omegas = []
    inner_omegas = []

    def sigma(x, omega):
        return (diag - 0.25 * (omega - 0.2)) * x

    def action(x, omega):
        full_omegas.append(omega)
        return sigma(x, omega), 0.25

    def vector(x, omega):
        inner_omegas.append(omega)
        return sigma(x, omega)

    args = action, diag, 2, np.full(2, 0.18), np.eye(dim, 2), 1.0
    before, after = np.empty(2), np.empty(2)
    baseline = excited._solve_folded_adc2_roots(*args, tol=1e-7, max_iter=5, residuals_out=before)
    calls = len(full_omegas)
    full_omegas.clear()
    actual = excited._solve_folded_adc2_roots(
        *args, tol=1e-7, max_iter=5, residuals_out=after, sigma_only=vector
    )
    assert inner_omegas and len(inner_omegas) + len(full_omegas) == calls
    assert actual[3] and len(full_omegas) == actual[4] + 1
    np.testing.assert_allclose(full_omegas[:2], [0.18, 0.2], atol=1e-14, rtol=0)
    np.testing.assert_allclose(actual[2], 0.8, atol=1e-15, rtol=0)
    np.testing.assert_array_equal(before, after)
    for a, b in zip(baseline, actual, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.gpu
@pytest.mark.parametrize("spin", ["singlet", "triplet"])
@pytest.mark.parametrize("host", [False, True], ids=["device", "host"])
def test_metal_inner_action_omits_both_tile_reductions(water, monkeypatch, spin, host):
    # Split 5 occupied rows as 2 + 2 + 1. The rectangular tails require both
    # directions, and the host accumulator must still read the vector blocks.
    monkeypatch.setattr(metal, "_ADC2_PAIR_CAP_BYTES", 4 * (2 * 2) ** 2)
    if host:
        monkeypatch.setattr(metal, "_V_RESIDENT_CAP_BYTES", 0)
    vec = np.random.default_rng(94).normal(size=10)
    vec /= np.linalg.norm(vec)
    options = dict(n_frozen=0, spin_state=spin, need_cis_op=True)
    with excited._ClosedShellADC2Context(*water, backend="cpu", **options) as ctx:
        reference, norm = ctx.m_eff_matvec(vec, 0.18)

    reductions = []
    original = mx.sum

    def record(array, *args, **kwargs):
        if array.ndim == 4 and kwargs.get("axis") == (2, 3):
            reductions.append(array.shape)
        return original(array, *args, **kwargs)

    with (
        metal_device(monkeypatch),
        excited._ClosedShellADC2Context(*water, backend="metal", **options) as ctx,
    ):
        assert ctx._adc2_metal.bi_pair == 2
        monkeypatch.setattr(mx, "sum", record)
        full, n2 = ctx.m_eff_matvec(vec, 0.18)
        assert len(reductions) == 2 * 6
        reductions.clear()
        fast = ctx._metal_davidson_sigma(vec, 0.18)
        mx.synchronize()
        assert not reductions
    np.testing.assert_array_equal(fast, full)
    np.testing.assert_allclose(fast, reference, rtol=1e-5, atol=2e-6)
    np.testing.assert_allclose(n2, norm, rtol=1e-5, atol=2e-6)
