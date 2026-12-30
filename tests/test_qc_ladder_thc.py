"""Hypercontracted RI-CCSD ladder checked against explicit and exact contractions."""

import tracemalloc
from dataclasses import replace

import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.qc import MolecularSystem, build_ri_integrals, ccsd, ladder_thc, run_rhf
from mlx_atomistic.qc.basis import load_basis
from mlx_atomistic.qc.ccsd import RICCSDConfig, run_riccsd
from mlx_atomistic.qc.ladder_thc import (
    THCLadderConfig,
    THCLadderFactors,
    build_thc_ladder_factors,
    contract_thc_ladder,
    run_riccsd_thc,
)
from mlx_atomistic.qc.mol_grids import build_molecular_grid, eval_ao_on_grid

WATER = (["O", "H", "H"], [[0.0, 0.0, 0.0], [0.0, 1.43, 1.107], [0.0, -1.43, 1.107]])


def _reference(symbols, positions, basis_name, aux=None):
    system = MolecularSystem.from_positions(symbols, positions, unit="bohr")
    basis = load_basis(system, basis_name)
    integrals = build_ri_integrals(system, basis, aux_basis=aux)
    return system, basis, integrals, run_rhf(integrals)


def test_ladder_exports():
    from mlx_atomistic import qc

    for name in ladder_thc.__all__:
        assert name in qc.__all__ and getattr(qc, name) is getattr(ladder_thc, name)


@pytest.fixture(scope="module")
def water():
    return _reference(*WATER, "def2-svp")


@pytest.fixture(scope="module")
def stretched_nitrogen():
    return _reference(["N", "N"], [[0, 0, 0], [0, 0, 3.0]], "sto-3g", "def2-svp-jkfit")


@pytest.fixture(scope="module")
def water_blocks(water):
    system, basis, integrals, rhf = water
    c_occ, c_vir = rhf.mo_coefficients[:, : rhf.n_occ], rhf.mo_coefficients[:, rhf.n_occ :]
    _, b_ov, b_vv = ccsd._transform_b_to_mo_blocks(integrals.b_tensor, c_occ, c_vir)
    grid = build_molecular_grid(system, n_radial=12, angular_degree=11)
    values = eval_ao_on_grid(basis, grid.coords_bohr, deriv=0) * grid.weights[:, None] ** 0.25
    return b_ov, b_vv, (values @ c_occ).T, (values @ c_vir).T


def _amplitudes(n_o, n_v, seed=3):
    rng = np.random.default_rng(seed)
    t1 = 0.2 * rng.normal(size=(n_o, n_v))
    t2 = rng.normal(size=(n_o, n_o, n_v, n_v))
    return t1, t2 + t2.transpose(1, 0, 3, 2)


def _dressed(b_ov, b_vv, t1):
    return b_vv - np.einsum("ka,Pkc->Pac", t1, b_ov)


def _explicit(dressed, t2):
    """Contract through the four-index integrals that production code avoids."""
    integrals = np.einsum("Pac,Pbd->abcd", dressed, dressed, optimize=True)
    return np.einsum("abcd,ijcd->ijab", integrals, t2, optimize=True)


def _synthetic(n_aux=7, n_o=3, n_v=5, points=9, seed=11):
    """Factors that are an exact sum over ``points`` separable terms."""
    rng = np.random.default_rng(seed)
    x_occ, x_vir = rng.normal(size=(n_o, points)), rng.normal(size=(n_v, points))
    weights = rng.normal(size=(n_aux, points))
    b_ov = np.einsum("Pm,km,cm->Pkc", weights, x_occ, x_vir)
    b_vv = np.einsum("Pm,am,cm->Pac", weights, x_vir, x_vir)
    return b_ov, b_vv, x_occ, x_vir


def test_separable_factors_reproduce_the_explicit_nonsymmetric_ladder():
    b_ov, b_vv, x_occ, x_vir = _synthetic()
    t1, t2 = _amplitudes(3, 5)
    factors = build_thc_ladder_factors(
        b_ov, b_vv, x_occ, x_vir, config=THCLadderConfig(fit_tolerance=1e-12)
    )
    dressed = _dressed(b_ov, b_vv, t1)
    expected = _explicit(dressed, t2)
    assert factors.fit_error < 1e-11
    np.testing.assert_allclose(ccsd._contract_vvvv_ladder(dressed, t2), expected, atol=1e-10)
    np.testing.assert_allclose(contract_thc_ladder(factors, t1, t2), expected, atol=1e-9)
    # The dressing matters, and so does the side it acts on.
    size = np.abs(expected).max()
    assert np.abs(_explicit(b_vv, t2) - expected).max() > 0.1 * size
    assert np.abs(_explicit(dressed.transpose(0, 2, 1), t2) - expected).max() > 0.1 * size


def test_zero_factors_give_a_zero_ladder():
    b_ov, b_vv, x_occ, x_vir = _synthetic()
    factors = build_thc_ladder_factors(0.0 * b_ov, 0.0 * b_vv, x_occ, x_vir)
    assert factors.rank == 1 and factors.fit_error == 0.0
    assert not np.any(contract_thc_ladder(factors, *_amplitudes(3, 5)))


def test_fit_tolerance_controls_the_error_of_real_dressed_factors(water_blocks):
    b_ov, b_vv, x_occ, x_vir = water_blocks
    t1, t2 = _amplitudes(b_ov.shape[1], b_ov.shape[2])
    t1 *= 0.1
    expected = _explicit(_dressed(b_ov, b_vv, t1), t2)
    ranks, errors = [], []
    for tolerance in (0.2, 0.02, 0.002):
        factors = build_thc_ladder_factors(
            b_ov, b_vv, x_occ, x_vir,
            config=THCLadderConfig(fit_tolerance=tolerance, max_points_per_orbital=40.0),
        )
        # An independent least-squares fit on the same points must find the same error.
        pairs = ((b_ov, factors.x_occ), (b_vv, factors.x_vir))
        products = np.concatenate(
            [np.einsum("km,cm->kcm", left, factors.x_vir).reshape(-1, factors.rank)
             for _, left in pairs]
        )
        target = np.concatenate([b.reshape(len(b), -1).T for b, _ in pairs])
        weights = np.linalg.lstsq(products, target, rcond=None)[0]
        best = np.linalg.norm(products @ weights - target) / np.linalg.norm(target)
        assert factors.fit_error == pytest.approx(best, rel=1e-3)
        assert factors.fit_error <= tolerance * (1.0 + 1e-6)
        error = np.linalg.norm(contract_thc_ladder(factors, t1, t2) - expected)
        assert error <= factors.ladder_error_bound(t1, t2)
        ranks.append(factors.rank)
        errors.append(error / np.linalg.norm(expected))
    assert ranks[0] < ranks[1] < ranks[2]
    assert errors[0] > 5.0 * errors[1] > 25.0 * errors[2]


def test_point_limit_is_reported_as_an_unmet_fit_error(water_blocks):
    config = THCLadderConfig(fit_tolerance=1e-3, max_points_per_orbital=2.0)
    factors = build_thc_ladder_factors(*water_blocks, config=config)
    assert factors.rank == 2 * sum(water_blocks[0].shape[1:])
    assert factors.fit_error > 0.1


def _exact_residuals(rhf, integrals, t1, t2):
    """Evaluate the CCSD equations at given amplitudes without the new ladder."""
    c_occ = rhf.mo_coefficients[:, rhf.n_occ - t1.shape[0] : rhf.n_occ]
    c_vir = rhf.mo_coefficients[:, rhf.n_occ :]
    b_oo, b_ov, b_vv = ccsd._transform_b_to_mo_blocks(integrals.b_tensor, c_occ, c_vir)
    f_oo, f_vv, f_ov = (
        left.T @ rhf.fock_matrix @ right
        for left, right in ((c_occ, c_occ), (c_vir, c_vir), (c_occ, c_vir))
    )
    ovov = np.einsum("Pia,Pjb->iajb", b_ov, b_ov, optimize=True)
    return ccsd._compute_t1_dressed_residuals(
        t1, t2, b_oo, b_ov, b_vv, f_oo, f_vv, f_ov, ovov
    )


@pytest.mark.parametrize("frozen_core", [False, True])
def test_corrected_solver_matches_the_exact_solver_with_fewer_exact_ladders(water, frozen_core):
    system, basis, integrals, rhf = water
    config = RICCSDConfig(frozen_core=frozen_core, include_triples=True)
    exact = run_riccsd(rhf, integrals, system=system, config=config)
    result = run_riccsd_thc(rhf, integrals, system=system, basis=basis, config=config)
    assert result.ccsd.converged and result.ladder.fallback is None
    assert result.ladder.exact_ladders < exact.iterations // 2
    assert result.ladder.approximate_ladders == result.ccsd.iterations + 1
    assert 0.0 < result.ladder.relative_defect < 0.05
    r1, r2 = _exact_residuals(rhf, integrals, result.ccsd.t1, result.ccsd.t2)
    residual = max(np.abs(r1).max(), np.abs(r2).max())
    assert residual <= config.amplitude_tol
    assert result.ccsd.max_residual == pytest.approx(residual, rel=1e-3, abs=1e-13)
    assert result.ccsd.correlation_energy == pytest.approx(exact.correlation_energy, abs=3e-9)
    assert result.ccsd.triples_energy == pytest.approx(exact.triples_energy, abs=3e-9)
    np.testing.assert_allclose(result.ccsd.t2, exact.t2, rtol=0.0, atol=2e-8)


def test_every_check_leaves_the_exact_doubles_residual(water, monkeypatch):
    system, basis, integrals, rhf = water
    outcomes = []
    settle = ladder_thc._CorrectedLadder.settle

    def compare(self, r1, r2, t1, t2, *args, **kwargs):
        exact = _exact_residuals(rhf, integrals, t1, t2)[1]
        before = np.abs(r2 - exact).max()
        done = settle(self, r1, r2, t1, t2, *args, **kwargs)
        outcomes.append((done, before, np.abs(r2 - exact).max()))
        return done

    monkeypatch.setattr(ladder_thc._CorrectedLadder, "settle", compare)
    result = run_riccsd_thc(rhf, integrals, system=system, basis=basis)
    assert result.ccsd.converged and result.ladder.fallback is None
    checks = [(before, after) for done, before, after in outcomes if done]
    assert len(checks) == result.ladder.exact_ladders < len(outcomes)
    assert outcomes[0][0] and outcomes[-1][0]
    assert max(after for _, after in checks) < 1e-13
    # The stored error shrinks with the remaining change in the amplitudes.
    assert checks[-1][0] < 1e-3 * checks[0][0]


def test_solver_never_converges_on_an_unchecked_residual(water, monkeypatch):
    system, basis, integrals, rhf = water
    settle = ladder_thc._CorrectedLadder.settle

    def skip(self, *args, **kwargs):
        if self.exact == 0:
            return settle(self, *args, **kwargs)
        self._arrays.pop("ladder")
        return False

    monkeypatch.setattr(ladder_thc._CorrectedLadder, "settle", skip)
    config = RICCSDConfig(max_iterations=30)
    result = run_riccsd_thc(rhf, integrals, system=system, basis=basis, config=config)
    assert result.ladder.fallback == "unconverged"
    assert result.ladder.approximate_ladders == config.max_iterations + 1


def test_loose_tolerances_do_not_wait_for_a_scheduled_check(water):
    system, basis, integrals, rhf = water
    config = RICCSDConfig(amplitude_tol=2e-3, energy_tol=1e-2)
    exact = run_riccsd(rhf, integrals, config=config)
    result = run_riccsd_thc(rhf, integrals, system=system, basis=basis, config=config)
    assert exact.converged and result.ladder.fallback is None
    assert result.ccsd.iterations == exact.iterations


@pytest.mark.parametrize(
    ("fallback", "thc", "config"),
    [
        ("rejected", THCLadderConfig(max_relative_defect=1e-8), RICCSDConfig()),
        ("unconverged", None, RICCSDConfig(max_iterations=4)),
    ],
)
def test_failed_attempt_returns_the_default_result(water, fallback, thc, config):
    system, basis, integrals, rhf = water
    result = run_riccsd_thc(rhf, integrals, system=system, basis=basis, config=config, thc=thc)
    assert result.ladder.fallback == fallback
    assert result.ccsd == run_riccsd(rhf, integrals, config=config)
    # A restart that fails as well is reported as unconverged.
    assert result.ccsd.converged is (fallback == "rejected")


def test_stretched_bond_stalls_and_returns_the_default_result(stretched_nitrogen):
    system, basis, integrals, rhf = stretched_nitrogen
    config = RICCSDConfig(max_iterations=150)
    result = run_riccsd_thc(rhf, integrals, system=system, basis=basis, config=config)
    assert result.ladder.fallback == "stalled"
    assert result.ladder.approximate_ladders < config.max_iterations
    assert result.ccsd == run_riccsd(rhf, integrals, config=config)


@pytest.mark.parametrize(
    ("module", "source"),
    [
        (ladder_thc, "_apply_ladder"),
        (ladder_thc, "_contract_vvvv_ladder"),
        (ccsd, "_compute_t1_dressed_residuals"),
    ],
)
def test_nonfinite_values_raise_instead_of_falling_back(water, monkeypatch, module, source):
    system, basis, integrals, rhf = water
    report = run_riccsd_thc(rhf, integrals, system=system, basis=basis).ladder
    original = getattr(module, source)
    exact = source == "_contract_vvvv_ladder"
    calls = report.exact_ladders if exact else report.approximate_ladders
    monkeypatch.setattr(ladder_thc, "run_riccsd", lambda *a, **k: pytest.fail("fell back"))
    for value in (np.nan, np.inf):
        for target in range(calls):
            seen = []

            def spoil(*args, target=target, value=value, seen=seen, **kwargs):
                out = original(*args, **kwargs)
                seen.append(None)
                if len(seen) == target + 1:
                    # The residual function returns singles first.
                    (out[0] if isinstance(out, tuple) else out).flat[0] = value
                return out

            monkeypatch.setattr(module, source, spoil)
            with pytest.raises(ValueError, match="non-finite"):
                run_riccsd_thc(rhf, integrals, system=system, basis=basis)
            assert len(seen) == target + 1


def test_invalid_references_and_refused_memory_raise_instead_of_falling_back(water, monkeypatch):
    system, basis, integrals, rhf = water
    monkeypatch.setattr(ladder_thc, "run_riccsd", lambda *a, **k: pytest.fail("fell back"))
    orbitals = rhf.mo_coefficients.copy()
    orbitals[0, 0] = np.nan
    for changes, config, message in (
        ({"converged": False}, None, "requires a converged"),
        ({"mo_coefficients": orbitals}, None, "finite"),
        ({"mo_coefficients": 1.1 * rhf.mo_coefficients}, None, "orthonormal"),
        ({}, "tight", "RICCSDConfig"),
        ({}, RICCSDConfig(n_frozen=rhf.n_occ + 1), "n_frozen"),
    ):
        with pytest.raises(ValueError, match=message):
            run_riccsd_thc(
                replace(rhf, **changes), integrals, system=system, basis=basis, config=config
            )
    monkeypatch.setattr(ladder_thc, "_fit_factors", lambda *a: pytest.fail("fit ran"))

    def deny(*args, **kwargs):
        raise MemoryError("solver denied")

    monkeypatch.setattr(ccsd._memory, "admit_mo_blocks", deny)
    with pytest.raises(MemoryError, match="solver denied"):
        run_riccsd_thc(rhf, integrals, system=system, basis=basis)


def test_no_correlated_pairs_need_no_ladder(water):
    system, basis, integrals, rhf = water
    config = RICCSDConfig(n_frozen=rhf.n_occ)
    result = run_riccsd_thc(rhf, integrals, system=system, basis=basis, config=config)
    assert result.ladder is None and result.ccsd.correlation_energy == 0.0


def _peak(function, *args, **kwargs):
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        function(*args, **kwargs)
        return tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()


def test_memory_forecasts_cover_the_measured_peaks(water, water_blocks, monkeypatch):
    requested = []
    admit = _admission.admit

    def record(*args, **kwargs):
        requested.append(kwargs["additional_bytes"])
        return admit(*args, **kwargs)

    monkeypatch.setattr(_admission, "admit", record)
    blocks = [np.ascontiguousarray(block) for block in water_blocks]
    fit_peak = _peak(build_thc_ladder_factors, *blocks)
    assert 0 < fit_peak <= requested.pop()
    factors = build_thc_ladder_factors(*blocks)
    amplitudes = _amplitudes(*blocks[0].shape[1:])
    requested.clear()
    apply_peak = _peak(contract_thc_ladder, factors, *amplitudes)
    assert 0 < apply_peak <= requested.pop()

    system, basis, integrals, rhf = water
    requested.clear()
    solve_peak = _peak(run_riccsd_thc, rhf, integrals, system=system, basis=basis)
    assert 0 < solve_peak <= sum(requested)


def test_refused_memory_stops_before_any_fit(water, water_blocks, monkeypatch):
    def deny(*args, **kwargs):
        raise MemoryError("denied")

    monkeypatch.setattr(ladder_thc, "_fit_factors", lambda *a: pytest.fail("fit ran"))
    monkeypatch.setattr(
        ladder_thc, "build_molecular_grid", lambda *a, **k: pytest.fail("grid allocated")
    )
    monkeypatch.setattr(ladder_thc, "eval_ao_on_grid", lambda *a, **k: pytest.fail("grid ran"))
    monkeypatch.setattr(_admission, "admit", deny)
    system, basis, integrals, rhf = water
    with pytest.raises(MemoryError, match="denied"):
        build_thc_ladder_factors(*water_blocks)
    with pytest.raises(MemoryError, match="denied"):
        run_riccsd_thc(rhf, integrals, system=system, basis=basis)


def test_thc_storage_is_reserved_before_conversions_and_has_no_writable_alias(monkeypatch):
    blocks = _synthetic()
    factors = build_thc_ladder_factors(*blocks)
    raw = factors.core.copy()
    snapshot = replace(factors, core=raw)
    raw.fill(0.0)
    np.testing.assert_array_equal(snapshot.core, factors.core)
    with pytest.raises(ValueError, match="nonnegative"):
        replace(factors, block_norms=-factors.block_norms)
    a, b = _amplitudes(3, 5)

    def deny(*, additional_bytes):
        assert additional_bytes >= 8 * b.size
        raise MemoryError("refused before copying")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(np, "ascontiguousarray", lambda *a, **k: pytest.fail("copied before grant"))
    with pytest.raises(MemoryError, match="before copying"):
        build_thc_ladder_factors(*(block.astype(np.float32) for block in blocks))
    with pytest.raises(MemoryError, match="before copying"):
        contract_thc_ladder(factors, a, b.astype(np.float32))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("fit_tolerance", 0.0),
        ("fit_tolerance", 1.0),
        ("fit_tolerance", float("nan")),
        ("max_points_per_orbital", -1.0),
        ("max_relative_defect", float("inf")),
        ("n_radial", 0),
        ("angular_degree", 2.5),
    ],
)
def test_configuration_rejects_unusable_values(field, value):
    with pytest.raises(ValueError, match=field):
        THCLadderConfig(**{field: value})


def test_fit_rejects_inconsistent_inputs():
    b_ov, b_vv, x_occ, x_vir = _synthetic()
    skewed = b_vv.copy()
    skewed[0, 0, 1] += 0.1
    broken = x_vir.copy()
    broken[0, 0] = np.nan
    for arguments, message in (
        ((b_ov[:-1], b_vv, x_occ, x_vir), "shapes must be"),
        ((b_ov, b_vv, x_occ[:, :-1], x_vir), "shapes must be"),
        ((b_ov[0], b_vv, x_occ, x_vir), "non-empty"),
        ((b_ov, skewed, x_occ, x_vir), "symmetric in its virtual pair"),
        ((b_ov, b_vv, x_occ, broken), "finite"),
        ((b_ov, b_vv, 0.0 * x_occ, 0.0 * x_vir), "vanish at every candidate"),
        ((b_ov.astype(complex), b_vv, x_occ, x_vir), "real"),
    ):
        with pytest.raises(ValueError, match=message):
            build_thc_ladder_factors(*arguments)


def test_contraction_rejects_inconsistent_inputs():
    factors = build_thc_ladder_factors(*_synthetic())
    t1, t2 = _amplitudes(3, 5)
    lopsided = t2.copy()
    lopsided[0, 1, 2, 3] += 1e-3
    for arguments, message in (
        ((None, t1, t2), "THCLadderFactors"),
        ((factors, t1.T, t2), "must have shapes"),
        ((factors, t1, t2[:, :, :-1]), "must have shapes"),
        ((factors, t1, lopsided), "must satisfy"),
        ((factors, np.full_like(t1, np.inf), t2), "finite"),
    ):
        with pytest.raises(ValueError, match=message):
            contract_thc_ladder(*arguments)
    with pytest.raises(ValueError, match="disagree"):
        THCLadderFactors(
            factors.x_occ, factors.x_vir[:, :-1], factors.core,
            factors.block_norms, factors.error_norms,
        )
    with pytest.raises(ValueError, match="read-only"):
        factors.core[0, 0] = 1.0


def test_solver_rejects_a_basis_or_molecule_of_another_calculation(water):
    system, basis, integrals, rhf = water
    moved = MolecularSystem.from_positions(WATER[0], np.array(WATER[1]) * 1.01, unit="bohr")
    with pytest.raises(ValueError, match="functions but integrals"):
        run_riccsd_thc(rhf, integrals, system=system, basis=load_basis(system, "sto-3g"))
    with pytest.raises(ValueError, match="geometry"):
        run_riccsd_thc(rhf, integrals, system=moved, basis=basis)
    with pytest.raises(ValueError, match="basis"):
        run_riccsd_thc(rhf, integrals, system=system, basis=load_basis(moved, "def2-svp"))
    with pytest.raises(ValueError, match="thc must be"):
        run_riccsd_thc(rhf, integrals, system=system, basis=basis, thc=RICCSDConfig())
