"""Check the curvature search after RI-UHF and the way down from a saddle point."""

from __future__ import annotations

import tracemalloc
import warnings
from dataclasses import replace
from functools import cache

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.qc._rohf_newton as rohf_newton_mod
import mlx_atomistic.qc._uhf_newton as newton_mod
import mlx_atomistic.qc.rohf as rohf_mod
import mlx_atomistic.qc.uhf as uhf_mod
from mlx_atomistic import _admission
from mlx_atomistic.qc import (
    MolecularSystem,
    RHFConfig,
    RIIntegrals,
    ROHFConfig,
    UHFConfig,
    UHFResult,
    _memory,
    analyze_uhf_stability,
    build_ri_integrals,
    load_basis,
    project_scf_guess,
    run_rhf,
    run_ri_uhf,
    run_rohf,
    run_uhf,
    summarize_scf,
)
from mlx_atomistic.qc._backend import ensure_ozaki_available
from mlx_atomistic.qc._rohf_newton import CurvatureScreen
from mlx_atomistic.qc.stability import build_uhf_stability_hvp, rotate_uhf_orbitals

# Symbols, positions in Angstrom, charge and number of unpaired electrons.
_MOLECULES = {
    "nitrogen": (["N"], [[0, 0, 0]], 0, 3),
    "mercapto": (["S", "H"], [[0, 0, 0.079083], [0, 0, -1.26533]], 0, 1),
    "disilicon": (["Si", "Si"], [[0, 0, 1.130054], [0, 0, -1.130054]], 0, 2),
    "dinitrogen cation": (["N", "N"], [[0, 0, 0.56499], [0, 0, -0.56499]], 1, 1),
    "hydroxyl": (["O", "H"], [[0, 0, 0], [0, 0, 0.97]], 0, 1),
    "methyl": (
        ["C", "H", "H", "H"],
        [[0, 0, 0], [0, 1.07841, 0], [0.93393, -0.539205, 0], [-0.93393, -0.539205, 0]],
        0,
        1,
    ),
    "sulfur dioxide cation": (
        ["S", "O", "O"],
        [[0, 0, 0.370268], [0, 1.277617, -0.370268], [0, -1.277617, -0.370268]],
        1,
        1,
    ),
    "stretched hydrogens": (["H"] * 3, [[0, 0, 0], [0, 0, 1.6], [0, 0, 3.2]], 0, 1),
    "hydrogen": (["H"], [[0, 0, 0]], 0, 1),
}


def _molecule(name: str) -> MolecularSystem:
    symbols, positions, charge, spin = _MOLECULES[name]
    return MolecularSystem.from_positions(
        symbols, positions, unit="angstrom", charge=charge, spin=spin
    )


@cache
def _integrals(name: str, basis: str) -> RIIntegrals:
    return build_ri_integrals(_molecule(name), basis, eri_backend="cpu")


def _solve(name: str, basis: str, stability: str, start: dict | None = None, **options):
    config = UHFConfig(**{"backend": "cpu", "stability": stability, **options})
    return run_uhf(
        _integrals(name, basis), spin=_MOLECULES[name][3], config=config, **(start or {})
    )


def _densities(result: UHFResult) -> dict:
    return {"initial_density": (result.density_matrix_alpha, result.density_matrix_beta)}


def _slightly_rotated_saddle() -> tuple[UHFResult, tuple[np.ndarray, np.ndarray]]:
    """Return the nitrogen saddle point and its occupied orbitals after a tiny rotation.

    The gradient stays below 1e-8, but the density moves by more than 1e-12. Rounding, which
    differs between machines, therefore does not decide how many iterations confirm the state.
    """

    saddle = _solve("nitrogen", "sto-3g", "off", energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-9)
    alpha = saddle.mo_coefficients_alpha[:, : saddle.n_alpha].copy()
    beta = saddle.mo_coefficients_beta[:, : saddle.n_beta].copy()
    beta[:, -1] += 1e-10 * saddle.mo_coefficients_beta[:, saddle.n_beta]
    return saddle, (alpha, beta)


def _energy(ri: RIIntegrals, coefficients: tuple, n_occ: tuple[int, int]) -> float:
    """Return the UHF energy of occupied orbitals with plain contractions."""

    h_core = ri.kinetic + ri.nuclear
    pair = [c[:, :n] @ c[:, :n].T for c, n in zip(coefficients, n_occ, strict=True)]
    total = pair[0] + pair[1]
    energy = ri.nuclear_repulsion_energy + np.sum(total * h_core)
    energy += 0.5 * np.sum(np.einsum("Pmn,mn->P", ri.b_tensor, total) ** 2)
    for density in pair:
        half = np.einsum("Pml,ls->Pms", ri.b_tensor, density)
        energy -= 0.5 * np.einsum("Pms,Psm->", half, half)
    return float(energy)


def _derivatives(energy_at, step: float = 2e-3) -> tuple[float, float]:
    """Return the first and second derivative at zero, with an error of fourth order."""

    minus2, minus1, middle, plus1, plus2 = (energy_at(k * step) for k in (-2, -1, 0, 1, 2))
    first = (minus2 - 8.0 * minus1 + 8.0 * plus1 - plus2) / (12.0 * step)
    second = (-minus2 + 16.0 * minus1 - 30.0 * middle + 16.0 * plus1 - plus2) / (12.0 * step**2)
    return first, second


def test_product_is_the_full_second_derivative_and_twice_the_analysis_operator() -> None:
    """Verify both conventions with mixed rotations of alpha and beta orbitals.

    The search reports ``d^2 E / dt^2 = x^T H x`` and `analyze_uhf_stability` uses half of it.
    """

    ri = _integrals("hydroxyl", "sto-3g")
    result = _solve("hydroxyl", "sto-3g", "off", energy_tol=1e-12, grad_tol=1e-10)
    n_occ = (result.n_alpha, result.n_beta)
    n_alpha_pairs = result.n_alpha * (result.n_mo - result.n_alpha)
    n_pairs = n_alpha_pairs + result.n_beta * (result.n_mo - result.n_beta)
    rng = np.random.default_rng(20261231)
    x, y = rng.standard_normal((2, n_pairs))
    x, y = x / np.linalg.norm(x), y / np.linalg.norm(y)
    # Both spins and their coupling must contribute.
    assert min(np.linalg.norm(x[:n_alpha_pairs]), np.linalg.norm(x[n_alpha_pairs:])) > 0.3
    focks = (result.fock_matrix_alpha, result.fock_matrix_beta)
    ortho = result.mo_coefficients_alpha

    def model_at(coefficients: tuple, focks: tuple):
        in_mo, gradient, diagonal = newton_mod.uhf_orbital_blocks(coefficients, focks, n_occ)
        product = newton_mod.build_uhf_hessian_product(coefficients, in_mo, ri.b_tensor, n_occ)
        return gradient, diagonal, product

    # At the converged state, against the public operator and its own rotation.
    converged = (result.mo_coefficients_alpha, result.mo_coefficients_beta)
    _, diagonal, product = model_at(converged, focks)
    half, _ = build_uhf_stability_hvp(result, ri)
    np.testing.assert_allclose(product(x), 2.0 * half(x), rtol=0.0, atol=1e-8)
    assert abs(y @ product(x) - x @ product(y)) < 1e-12
    _, second = _derivatives(
        lambda t: _energy(ri, rotate_uhf_orbitals(result, x, step_size=t), n_occ)
    )
    assert abs(second - x @ product(x)) < 1e-6
    # The diagonal leaves out the two-electron response, and only preconditions.
    assert np.all(diagonal > 0.0)

    # At random orbitals, where the gradient is large and no Fock block vanishes.
    identity = (np.eye(result.n_mo), np.eye(result.n_mo))
    away = newton_mod.rotate_orbitals(identity, 3.0 * y, n_occ)
    coefficients = tuple(ortho @ u for u in away)
    pair = [c[:, :n] @ c[:, :n].T for c, n in zip(coefficients, n_occ, strict=True)]
    coulomb = np.einsum(
        "P,Pmn->mn", np.einsum("Pmn,mn->P", ri.b_tensor, pair[0] + pair[1]), ri.b_tensor
    )
    focks = tuple(
        ri.kinetic
        + ri.nuclear
        + coulomb
        - np.einsum("Pml,ls,Psn->mn", ri.b_tensor, density, ri.b_tensor, optimize=True)
        for density in pair
    )
    gradient, _, product = model_at(coefficients, focks)

    def rotated_energy(t: float) -> float:
        rotated = newton_mod.rotate_orbitals(away, t * x, n_occ)
        return _energy(ri, tuple(ortho @ u for u in rotated), n_occ)

    first, second = _derivatives(rotated_energy)
    assert abs(first) > 0.1
    assert abs(first - x @ gradient) < 1e-7
    assert abs(second - x @ product(x)) < 1e-6


@pytest.mark.parametrize(
    ("name", "basis", "gain", "s_squared"),
    [
        ("nitrogen", "sto-3g", 0.459748, (3.7500, 3.7500)),
        ("mercapto", "def2-svp", 0.156760, (0.7808, 0.7583)),
        ("disilicon", "def2-svp", 0.010312, (2.0235, 2.6037)),
        ("dinitrogen cation", "sto-3g", 0.019348, (0.7643, 1.2809)),
    ],
)
def test_saddle_point_is_reported_and_left_on_request(
    name: str, basis: str, gain: float, s_squared: tuple[float, float]
) -> None:
    """Verify that check keeps every number of the state and follow ends at a stable one.

    The two last cases gain energy at the price of more spin contamination.
    """

    ri = _integrals(name, basis)
    off = _solve(name, basis, "off")
    assert off.converged
    assert (off.stability, off.lowest_curvature, off.stability_moves) == ("not_checked", None, 0)
    with pytest.warns(RuntimeWarning, match="saddle point.*stability='follow'"):
        checked = _solve(name, basis, "check")
    assert checked.stability == "unstable"
    assert replace(checked, stability="not_checked", lowest_curvature=None) == off
    analysis = analyze_uhf_stability(checked, ri)
    assert analysis.status == "unstable"
    # An upper bound on the lowest eigenvalue, in units twice as large.
    assert 2.0 * analysis.min_eigenvalue - 1e-6 <= checked.lowest_curvature < -1e-4

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lower = _solve(name, basis, "follow")
    assert lower.converged and lower.stability_moves == 1
    assert lower.stability in ("marginal", "no_instability_found")
    assert lower.lowest_curvature > -1e-4
    assert checked.iterations < lower.iterations <= UHFConfig().max_iterations
    assert checked.total_energy - lower.total_energy == pytest.approx(gain, abs=2e-6)
    assert (checked.s_squared, lower.s_squared) == pytest.approx(s_squared, abs=2e-4)
    assert lower.max_diis_error <= UHFConfig().grad_tol
    assert analyze_uhf_stability(lower, ri).status == "stable"

    # The stored matrices all describe the new state, and its SCF starts converged.
    coefficients = (lower.mo_coefficients_alpha, lower.mo_coefficients_beta)
    assert abs(_energy(ri, coefficients, (lower.n_alpha, lower.n_beta)) - lower.total_energy) < 1e-9
    again = _solve(name, basis, "off", _densities(lower), energy_tol=1e-7, density_tol=1e-5)
    assert again.iterations == 1
    assert again.total_energy == pytest.approx(lower.total_energy, abs=1e-9)


@pytest.mark.parametrize(
    ("name", "basis"), [("methyl", "def2-svp"), ("stretched hydrogens", "sto-3g")]
)
def test_state_without_an_instability_stays_as_it_is(name: str, basis: str) -> None:
    """Verify a stable radical and a stable state with strong spin contamination."""

    off = _solve(name, basis, "off")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for stability in ("check", "follow"):
            result = _solve(name, basis, stability)
            assert result.stability == "no_instability_found" and result.lowest_curvature > 1e-4
            assert replace(result, stability="not_checked", lowest_curvature=None) == off
    assert analyze_uhf_stability(off, _integrals(name, basis)).status == "stable"


def test_off_builds_no_hessian_product_and_check_builds_no_fock_matrix(monkeypatch) -> None:
    """Count the extra work of each setting."""

    products, builds, refined = [], [], []
    build_product, build_fock = newton_mod.build_uhf_hessian_product, uhf_mod._build_fock_and_energy
    search = uhf_mod.screen_uhf_curvature

    def counted_product(*args):
        product = build_product(*args)

        def call(x):
            products.append(x.size)
            return product(x)

        return call

    def counted_build(*args, **options):
        builds.append(1)
        return build_fock(*args, **options)

    def recorded_search(*args, refine_mode: bool):
        refined.append(refine_mode)
        return search(*args, refine_mode=refine_mode)

    monkeypatch.setattr(newton_mod, "build_uhf_hessian_product", counted_product)
    monkeypatch.setattr(uhf_mod, "_build_fock_and_energy", counted_build)
    monkeypatch.setattr(uhf_mod, "screen_uhf_curvature", recorded_search)
    counts = {}
    for stability in ("off", "check", "follow"):
        for calls in (products, builds, refined):
            calls.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = _solve("nitrogen", "sto-3g", stability)
        counts[stability] = (len(products), list(refined))
        assert len(builds) == result.iterations
    assert counts["off"] == (0, [])
    assert 0 < counts["check"][0] <= 60 and counts["check"][1] == [False]
    # Follow searches again after the move, so its verdict describes the returned state.
    assert counts["follow"][0] > counts["check"][0] and counts["follow"][1] == [True, True]


def test_stationary_density_from_the_caller_is_checked_and_kept() -> None:
    """Verify that follow never leaves a chosen state, but does leave a guess."""

    saddle = _solve("nitrogen", "sto-3g", "off", energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-9)
    with pytest.warns(RuntimeWarning, match="saddle point") as record:
        kept = _solve("nitrogen", "sto-3g", "follow", _densities(saddle))
    assert (kept.stability, kept.stability_moves, kept.iterations) == ("unstable", 0, 1)
    assert "max_iterations" not in str(record[0].message)
    assert kept.total_energy == pytest.approx(saddle.total_energy, abs=1e-11)

    # Tighter limits need more iterations to confirm the same state.
    _, occupied = _slightly_rotated_saddle()
    start = {"initial_density": tuple(c @ c.T for c in occupied)}
    with pytest.warns(RuntimeWarning, match="saddle point") as record:
        kept = _solve("nitrogen", "sto-3g", "follow", start, density_tol=1e-12)
    assert len(record) == 1
    assert kept.iterations > 1 and (kept.stability, kept.stability_moves) == ("unstable", 0)
    assert kept.total_energy == pytest.approx(saddle.total_energy, abs=1e-11)


@pytest.mark.parametrize("density_tol", [1e-8, 1e-12])
def test_stationary_guess_is_left(density_tol: float) -> None:
    """Verify that a guess is no choice of a state, even if it is stationary at once."""

    saddle, occupied = _slightly_rotated_saddle()
    system, ri = _molecule("nitrogen"), _integrals("nitrogen", "sto-3g")
    basis = load_basis(system, "sto-3g")
    guess = project_scf_guess(
        saddle,
        source_system=system,
        source_basis=basis,
        target_system=system,
        target_basis=basis,
        target_integrals=ri,
    )
    guess = replace(guess, occupied_coefficients=occupied)
    start, limits = {"initial_guess": guess}, {"density_tol": density_tol}
    first = _solve("nitrogen", "sto-3g", "off", start, **limits)
    assert (first.iterations == 1) == (density_tol == 1e-8)
    assert first.total_energy == pytest.approx(saddle.total_energy, abs=1e-11)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        left = _solve("nitrogen", "sto-3g", "follow", start, **limits)
    assert left.stability_moves == 1 and left.total_energy < saddle.total_energy - 0.4


def test_follow_continues_from_the_state_that_replaces_a_wrong_order(monkeypatch) -> None:
    """Verify a given state with an occupied orbital above an empty one.

    The iterations leave it with their own warning, so the state they reach is no longer the
    one that the caller chose.
    """

    system = MolecularSystem.from_positions(
        ["H"] * 3, [[0, 0, 0], [0, 0, 20], [0, 0, 45]], unit="bohr", spin=1
    )
    ri = build_ri_integrals(system, "sto-3g", eri_backend="cpu")
    start = (np.diag([1.0, 1.0, 0.0]), np.diag([1.0, 0.0, 0.0]))
    searches = []
    search = uhf_mod.screen_uhf_curvature

    def record_search(*args, refine_mode: bool):
        searches.append(refine_mode)
        return search(*args, refine_mode=refine_mode)

    monkeypatch.setattr(uhf_mod, "screen_uhf_curvature", record_search)
    config = UHFConfig(backend="cpu", stability="follow")
    with pytest.warns(RuntimeWarning, match="did not keep the stationary state") as record:
        result = run_uhf(ri, spin=1, config=config, initial_density=start)
    assert len(record) == 1 and record[0].filename == __file__
    # The search was free to move, and found nothing to leave.
    assert searches == [True] and result.stability == "no_instability_found"
    assert analyze_uhf_stability(result, ri).status == "stable"


@pytest.mark.parametrize(
    ("method", "limits"),
    [
        ("rhf", {}),
        ("rhf", {"density_tol": 1e-12}),
        ("uhf", {}),
        ("uhf", {"density_tol": 1e-12}),
        ("uhf", {"level_shift": 0.3}),
    ],
)
def test_only_a_given_density_is_named_when_a_wrong_order_is_replaced(
    method: str, limits: dict
) -> None:
    """Verify distant atoms with an occupied orbital above an empty one.

    The same orbitals as a guess lead to the same state, but without a warning about an
    ``initial_density`` that nobody passed.
    """

    if method == "rhf":
        system = MolecularSystem.from_positions(
            ["He", "H"], [[0, 0, 0], [0, 0, 20]], unit="bohr", charge=1
        )
        solve, config, occupied = run_rhf, RHFConfig, (np.array([[0.0], [1.0]]),)
        given = 2.0 * occupied[0] @ occupied[0].T
    else:
        system = MolecularSystem.from_positions(
            ["H"] * 3, [[0, 0, 0], [0, 0, 20], [0, 0, 45]], unit="bohr", spin=1
        )
        solve, config, occupied = run_uhf, UHFConfig, (np.eye(3)[:, :2], np.eye(3)[:, :1])
        given = tuple(c @ c.T for c in occupied)
    basis = load_basis(system, "sto-3g")
    ri = build_ri_integrals(system, basis, eri_backend="cpu")
    options = {"spin": 1} if method == "uhf" else {}
    options["config"] = config(backend="cpu", **limits)
    ground = solve(ri, **options)
    guess = project_scf_guess(
        ground,
        source_system=system,
        source_basis=basis,
        target_system=system,
        target_basis=basis,
        target_integrals=ri,
    )
    guess = replace(guess, occupied_coefficients=tuple(np.ascontiguousarray(c) for c in occupied))
    with pytest.warns(RuntimeWarning, match="given as initial_density"):
        from_density = solve(ri, initial_density=given, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from_guess = solve(ri, initial_guess=guess, **options)
    assert from_guess.converged and from_density.converged
    assert from_guess.iterations == from_density.iterations > 1
    assert from_guess.total_energy == pytest.approx(from_density.total_energy, abs=1e-12)


def test_follow_without_iterations_left_reports_the_saddle_point() -> None:
    """Verify that follow respects max_iterations and warns at the line of the caller."""

    used = _solve("nitrogen", "sto-3g", "off")
    for spare in (0, 3):
        limit = used.iterations + spare
        with pytest.warns(RuntimeWarning, match="larger max_iterations may help") as record:
            result = _solve("nitrogen", "sto-3g", "follow", max_iterations=limit)
        assert [entry.filename for entry in record] == [__file__]
        assert result.converged and result.stability == "unstable" and result.stability_moves == 0
        assert result.iterations <= limit
        assert result.total_energy == used.total_energy
    with pytest.warns(RuntimeWarning, match="saddle point") as record:
        run_ri_uhf(_molecule("nitrogen"), "sto-3g", config=UHFConfig(backend="cpu"))
    assert [entry.filename for entry in record] == [__file__]


def test_follow_stops_after_three_moves(monkeypatch) -> None:
    """Verify the limit, with a search that never ends and a minimizer that always gains."""

    energies = []

    def gain(evaluate, start, *args, **options):
        energies.append((energies[-1] if energies else start.e_tot) - 100.0)
        return replace(start, e_tot=energies[-1], max_err=0.0), 1

    def search(point, *args, **options):
        # No rotation at all, so that every state still holds its lowest orbitals.
        return CurvatureScreen("unstable", -1.0, np.zeros(point.gradient.size), 1)

    monkeypatch.setattr(uhf_mod, "minimize_uhf_energy", gain)
    monkeypatch.setattr(uhf_mod, "screen_uhf_curvature", search)
    with pytest.warns(RuntimeWarning, match="saddle point") as record:
        result = _solve("methyl", "sto-3g", "follow")
    assert result.stability == "unstable" and result.stability_moves == 3
    assert "max_iterations" not in str(record[0].message)


def test_results_without_a_search_say_so() -> None:
    """Verify missing rotations, unconverged runs and rejected settings."""

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        atom = _solve("hydrogen", "sto-3g", "follow")
        assert (atom.stability, atom.lowest_curvature) == ("no_instability_found", None)
        stopped = _solve("mercapto", "sto-3g", "follow", max_iterations=1)
    assert not stopped.converged
    assert (stopped.stability, stopped.lowest_curvature) == ("not_checked", None)
    for change in ({"stability": "marginal"}, {"lowest_curvature": 1.0}, {"stability_moves": 1}):
        assert replace(atom, **change) != atom
    with pytest.raises(ValueError, match="stability must be"):
        UHFConfig(stability="always")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="stability must be one of"):
        replace(atom, stability="stable")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="lowest_curvature"):
        replace(atom, lowest_curvature=float("nan"))


def test_summary_tells_the_short_search_from_the_analysis() -> None:
    """Verify that a short search is never presented as a converged analysis."""

    ri = _integrals("methyl", "sto-3g")
    result = _solve("methyl", "sto-3g", "check")
    short, full = summarize_scf(result), summarize_scf(result, check_stability_with=ri)
    assert (short.stability_check, full.stability_check) == ("screen", "davidson")
    assert short.channels == full.channels == (("uhf_internal", "no_instability_found"),)
    with pytest.warns(RuntimeWarning, match="saddle point"):
        saddle = summarize_scf(_solve("nitrogen", "sto-3g", "check"))
    assert (saddle.stability_check, saddle.stability) == ("screen", "unstable")
    assert summarize_scf(replace(result, stability="marginal")).stability == "inconclusive"
    assert summarize_scf(_solve("methyl", "sto-3g", "off")).stability == "not_checked"


def _traced_peak(call) -> int:
    """Return the most bytes that ``call`` holds at once beyond those held before it."""

    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        call()
        return tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("width", [60, 25])
def test_exchange_response_reuses_two_panels(width: int, monkeypatch) -> None:
    """Verify values and storage in one block, and in three of which the last is shorter."""

    n_aux, n_ao, n_occ, n_closed = 60, 40, 30, 12
    rng = np.random.default_rng(3)
    b_tensor = rng.standard_normal((n_aux, n_ao, n_ao))
    b_tensor += b_tensor.transpose(0, 2, 1)
    c_occ, dc_occ = rng.standard_normal((2, n_ao, n_occ))
    panels = 16 * width * n_ao * n_occ
    monkeypatch.setattr(rohf_newton_mod, "_HOST_BUFFER_CAP_BYTES", panels)
    results = []
    peak = _traced_peak(
        lambda: results.extend(
            rohf_newton_mod._exchange_response(b_tensor, c_occ, dc_occ, n_closed)
        )
    )
    # The rest is AO matrices. One more panel would exceed this.
    assert panels < peak < panels + 8 * 8 * n_ao**2 < 1.5 * panels
    for exchange, n in zip(results, (n_occ, n_closed), strict=True):
        density = dc_occ[:, :n] @ c_occ[:, :n].T
        expected = np.einsum(
            "Pml,ls,Psn->mn", b_tensor, density + density.T, b_tensor, optimize=True
        )
        error = np.abs(exchange - expected).max()
        assert error < 1e-13 * np.abs(expected).max()


@pytest.mark.parametrize("panel_width", [None, 60])
@pytest.mark.parametrize("stability", ["off", "check", "follow"])
@pytest.mark.parametrize(("solve", "config"), [(run_uhf, UHFConfig), (run_rohf, ROHFConfig)])
def test_traced_peak_stays_within_the_admitted_storage(
    solve, config, stability: str, panel_width: int | None, monkeypatch
) -> None:
    """Compare a whole run with its request, for one and for five exchange panels.

    Both methods leave a saddle point here with ``"follow"``.
    """

    ri = _integrals("sulfur dioxide cation", "def2-svp")
    if panel_width is not None:
        cap = 8 * panel_width * ri.n_ao * (ri.n_electrons + 1) // 2
        monkeypatch.setattr(_memory, "_EXCHANGE_PANEL_BYTES", cap)
        monkeypatch.setattr(uhf_mod, "_UHF_HOST_BUFFER_CAP_BYTES", cap)
        monkeypatch.setattr(rohf_mod, "_ROHF_HOST_BUFFER_CAP_BYTES", cap)
        monkeypatch.setattr(rohf_newton_mod, "_HOST_BUFFER_CAP_BYTES", cap)
    requests, results = [], []
    monkeypatch.setattr(
        _admission, "admit", lambda total, *, additional_bytes: requests.append(additional_bytes)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        peak = _traced_peak(
            lambda: results.append(
                solve(ri, spin=1, config=config(backend="cpu", stability=stability))
            )
        )
    assert results[0].converged and results[0].stability_moves == (stability == "follow")
    assert len(requests) == 1
    assert 0.6 * requests[0] < peak <= requests[0]


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["mlx_fp32", "ozaki"])
def test_gpu_iterations_report_and_leave_the_saddle_point_as_the_cpu_does(backend: str) -> None:
    """Verify the search in float64 after both GPU routes."""

    if not mx.metal.is_available():
        pytest.skip("Apple Silicon Metal GPU unavailable")
    options = {"backend": backend, "grad_tol": 1e-6}
    if backend == "ozaki":
        try:
            ensure_ozaki_available()
        except (RuntimeError, MemoryError) as exc:
            pytest.skip(f"Ozaki Metal 4 unavailable: {exc}")
        options |= {"ozaki_min_dim": 0, "ozaki_min_ops": 0}
    route = "gpu" if backend == "ozaki" else "gpu_fp32"
    cpu = _solve("mercapto", "def2-svp", "follow")
    with pytest.warns(RuntimeWarning, match="saddle point"):
        checked = _solve("mercapto", "def2-svp", "check", **options)
    lower = _solve("mercapto", "def2-svp", "follow", **options)
    for result in (checked, lower):
        assert result.converged and result.backend_used == backend
        assert any(info.route == route for info in result.gemm_info)
    assert checked.stability == "unstable" and checked.stability_moves == 0
    assert lower.stability == cpu.stability and lower.stability_moves == cpu.stability_moves == 1
    assert lower.total_energy == pytest.approx(cpu.total_energy, rel=0.0, abs=1e-8)
    # Only a move needs the rebuild in float64, so a stable state costs no Fock build.
    stable = [_solve("methyl", "def2-svp", kind, **options) for kind in ("check", "follow")]
    assert stable[0] == stable[1] and stable[0].stability == "no_instability_found"
    # A limit that the SCF just meets leaves no room to move.
    with pytest.warns(RuntimeWarning, match="larger max_iterations may help"):
        tight = _solve(
            "mercapto", "def2-svp", "follow", **options, max_iterations=checked.iterations
        )
    assert tight.iterations == checked.iterations and tight.stability_moves == 0
