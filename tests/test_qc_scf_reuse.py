"""CPU checks for molecular force terms that start the SCF from the previous geometry."""

import gc
import weakref
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.qc import (
    ElectrostaticQMMMForceTerm,
    KSForceTerm,
    MolecularSystem,
    PointChargeField,
    QCForceTerm,
    RHFConfig,
    UHFConfig,
    UKSConfig,
    grad,
    load_basis,
    mol_ks_grad,
    project_scf_guess,
    run_rhf_gradient,
    run_rimp2_gradient,
    run_riump2_gradient,
    run_rks_gradient,
    run_uhf_gradient,
    run_uks_gradient,
    scf_guess,
)
from mlx_atomistic.qc._validation import compute_geometry_basis_fingerprint

WATER = np.array([[0.0, 0.0, 0.2217], [0.0, 1.4309, -0.8867], [0.0, -1.4309, -0.8867]])
AMINO = np.array([[0.0, 0.0, 0.15], [0.0, 1.52, -1.05], [0.0, -1.52, -1.05]])
STEP = np.array([[0.01, 0.0, -0.02], [0.0, 0.03, 0.01], [-0.02, 0.01, 0.0]])
FAR = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, -2.5, 1.0]])

# The gradient drivers converge the SCF until no element of the orbital gradient is above
# 1e-10. The rotation that is left has at most the norm 1e-10 * sqrt(pairs) / curvature. That is
# 2.4e-9 for the 22 occupied-virtual pairs of NH2 and a low curvature of 0.2 Ha. Forces and
# correlation energies depend on it in first order with derivatives of a few Ha, so two runs
# differ by at most 2 * 2.4e-9 * 5 Ha.
FIRST_ORDER_LIMIT = 2.4e-8
# An SCF energy depends on the rotation in second order. What remains is the energy limit of both
# runs, 1e-12 each, and the rounding of about 75 Ha.
SCF_ENERGY_LIMIT = 1e-11

UNITS = {"unit": "bohr", "energy_unit": "hartree", "backend": "cpu"}
KS = {**UNITS, "grid_level": "coarse"}
# Module with the solver, name of the solver, symbols, first geometry, term and options.
METHODS = {
    "rhf": (grad, "run_rhf", "OHH", WATER, QCForceTerm, UNITS),
    "mp2": (grad, "run_rhf", "OHH", WATER, QCForceTerm, {**UNITS, "method": "rimp2"}),
    "uhf": (grad, "run_uhf", "NHH", AMINO, QCForceTerm, {**UNITS, "method": "uhf", "spin": 1}),
    "ump2": (grad, "run_uhf", "NHH", AMINO, QCForceTerm, {**UNITS, "method": "riump2", "spin": 1}),
    "rks": (mol_ks_grad, "run_rks", "OHH", WATER, KSForceTerm, KS),
    "uks": (mol_ks_grad, "run_uks", "NHH", AMINO, KSForceTerm, {**KS, "spin": 1}),
}
DRIVERS = {
    "rhf": (run_rhf_gradient, "rhf_result"),
    "mp2": (run_rimp2_gradient, "rhf_result"),
    "uhf": (run_uhf_gradient, "uhf_result"),
    "ump2": (run_riump2_gradient, "uhf_result"),
    "rks": (run_rks_gradient, "rks_result"),
    "uks": (run_uks_gradient, "uks_result"),
}


def build(method, **options):
    _, _, symbols, _, term, defaults = METHODS[method]
    return term(list(symbols), "sto-3g", **{**defaults, **options})


def molecule(method, positions):
    _, _, symbols, _, _, defaults = METHODS[method]
    return MolecularSystem.from_positions(
        list(symbols), positions, unit="bohr", spin=defaults.get("spin", 0)
    )


def evaluate(term, positions, charges=None):
    """Return energy, forces and forces on point charges as NumPy arrays."""
    outputs = term.energy_forces_with_mm(mx.array(positions, dtype=mx.float64), charges)
    return tuple(None if value is None else np.array(value) for value in outputs)


def assert_close(actual, expected, method):
    limit = FIRST_ORDER_LIMIT if method.endswith("mp2") else SCF_ENERGY_LIMIT
    assert abs(actual[0] - expected[0]) <= limit
    for forces, reference in zip(actual[1:], expected[1:], strict=True):
        if reference is not None:
            np.testing.assert_allclose(forces, reference, rtol=0, atol=FIRST_ORDER_LIMIT)


def assert_same(actual, expected):
    for value, reference in zip(actual, expected, strict=True):
        assert (value is None) == (reference is None)
        if value is not None:
            assert value.tobytes() == reference.tobytes()


@pytest.fixture
def solves(monkeypatch):
    """Record the start and the iterations of each SCF, and change results on request."""

    class Solves(list):
        change = staticmethod(lambda guess, result: result)

        def watch(self, method):
            module, name = METHODS[method][:2]
            solver = getattr(module, name)

            def solve(*args, initial_guess=None, **options):
                result = solver(*args, initial_guess=initial_guess, **options)
                self.append((initial_guess, result.iterations))
                return self.change(initial_guess, result)

            monkeypatch.setattr(module, name, solve)
            return self

        @property
        def starts(self):
            return [guess for guess, _ in self]

    return Solves()


@pytest.mark.parametrize("method", METHODS)
def test_next_geometry_starts_from_the_projected_state(method, solves):
    solves.watch(method)
    first = METHODS[method][3]
    term = build(method, reuse_previous_scf=True)
    assert_same(evaluate(term, first), evaluate(build(method), first))
    warm = evaluate(term, first + STEP)
    cold = evaluate(build(method), first + STEP)

    guess = solves.starts[2]
    target = molecule(method, first + STEP)
    assert guess.geometry_basis_fingerprint == compute_geometry_basis_fingerprint(
        target, load_basis(target, "sto-3g")
    )
    assert guess.min_projected_weight > 0.99
    assert [start is None for start in solves.starts] == [True, True, False, True]
    assert_close(warm, cold, method)


@pytest.mark.parametrize("method", ["rhf", "uhf", "rks", "uks"])
def test_path_needs_no_more_iterations_in_total(method, solves, record_property):
    # The start saves the first iterations. How many DIIS then needs down to 1e-10 varies by a few
    # from one geometry to the next, so a single step proves nothing. In STO-3G that variation is
    # as large as the saving.
    solves.watch(method)
    _, _, symbols, first, term, options = METHODS[method]
    totals = {}
    for reuse in (True, False):
        path = term(list(symbols), "def2-svp", reuse_previous_scf=reuse, **options)
        for step in range(4):
            evaluate(path, first + step * STEP)
        totals[reuse] = sum(iterations for _, iterations in solves[1:])
        assert [start is None for start in solves.starts] == [True] + [not reuse] * 3
        solves.clear()
    record_property("scf_iterations", {"reused": totals[True], "default": totals[False]})
    assert totals[True] <= totals[False]


@pytest.mark.parametrize("method", METHODS)
def test_without_the_option_every_start_is_the_default_one(method, solves):
    solves.watch(method)
    first = METHODS[method][3]
    term = build(method)
    assert term.reuse_previous_scf is False
    evaluate(term, first)
    second = evaluate(term, first + STEP)
    run, _ = DRIVERS[method]
    options = {"grid_level": "coarse"} if method.endswith("ks") else {}
    direct = run(molecule(method, first + STEP), "sto-3g", backend="cpu", **options)
    assert solves.starts == [None] * 3
    assert_same(second, (np.array(direct.total_energy), direct.forces, None))
    assert direct.scf_result is None and term._previous_scf is None


@pytest.mark.parametrize("method", METHODS)
def test_driver_takes_a_guess_and_returns_the_state_on_request(method, solves):
    run, supplied = DRIVERS[method]
    options = {"backend": "cpu", "keep_scf_result": True}
    if method.endswith("ks"):
        options["grid_level"] = "coarse"
    source = molecule(method, METHODS[method][3])
    target = molecule(method, METHODS[method][3] + STEP)
    previous = run(source, "sto-3g", **options).scf_result
    guess = project_scf_guess(
        previous,
        source_system=source,
        source_basis=load_basis(source, "sto-3g"),
        target_system=target,
        target_basis=load_basis(target, "sto-3g"),
    )
    solves.watch(method)
    warm = run(target, "sto-3g", initial_guess=guess, **options)
    assert solves.starts == [guess]
    assert warm.scf_result.converged and "scf_result" not in repr(warm)
    # The state is an extra. Two results with equal numbers stay equal without it.
    assert warm == replace(warm, scf_result=None)
    if method.endswith("ks"):
        assert warm.scf_result.ks_model.grid is None
    with pytest.raises(ValueError, match=f"either {supplied} or initial_guess"):
        run(target, "sto-3g", initial_guess=guess, **{supplied: warm.scf_result}, **options)
    with pytest.raises(ValueError, match="initial_guess geometry"):
        run(source, "sto-3g", initial_guess=guess, **options)


@pytest.mark.parametrize("method", ["rhf", "uks"])
def test_point_charges_use_the_same_path(method, solves):
    solves.watch(method)
    first = METHODS[method][3]
    sites = np.array([[0.0, 0.0, 6.0], [3.0, 4.0, 5.0]])
    fields = [PointChargeField(sites + shift, np.array([-0.8, 0.4])) for shift in (0.0, 0.1)]
    term = build(method, reuse_previous_scf=True)
    evaluate(term, first, fields[0])
    warm = evaluate(term, first + STEP, fields[1])
    cold = evaluate(build(method), first + STEP, fields[1])
    assert [start is None for start in solves.starts] == [True, False, True]
    assert warm[2].shape == (2, 3)
    assert_close(warm, cold, method)


def test_qmmm_term_reuses_the_state_of_its_quantum_term(solves):
    solves.watch("rhf")
    positions = np.vstack([WATER, [[0.0, 0.0, 6.0]]])
    results = []
    for reuse in (True, False):
        quantum = build("rhf", reuse_previous_scf=reuse)
        term = ElectrostaticQMMMForceTerm(quantum, [0, 1, 2], [3], [-0.4], atom_count=4)
        for shift in (0.0, 0.03):
            energy, forces = term.energy_forces(mx.array(positions + shift, dtype=mx.float64))
        results.append((np.array(energy), np.array(forces)))
    assert [start is None for start in solves.starts] == [True, False, True, True]
    assert_close(*results, "rhf")


@pytest.mark.parametrize("method", ["rhf", "uks"])
def test_refused_projection_starts_as_without_the_option(method, solves):
    solves.watch(method)
    first = METHODS[method][3]
    term = build(method, reuse_previous_scf=True)
    evaluate(term, first)
    jumped = evaluate(term, first + FAR)
    assert solves.starts[1] is None
    assert_same(jumped, evaluate(build(method), first + FAR))
    # The state of the new geometry is the next start.
    evaluate(term, first + FAR + STEP)
    assert solves.starts[3] is not None


def test_only_a_refused_admission_of_the_projection_is_skipped(solves, monkeypatch):
    solves.watch("rhf")
    term = build("rhf", reuse_previous_scf=True)
    evaluate(term, WATER)
    kept = term._previous_scf

    def stop_with(error):
        def project(*args, **kwargs):
            raise error

        monkeypatch.setattr(scf_guess, "project_scf_guess", project)

    stop_with(MemoryError("a real allocation failed"))
    with pytest.raises(MemoryError, match="real allocation"):
        evaluate(term, WATER + STEP)
    assert term._previous_scf is kept and len(solves) == 1
    stop_with(_admission._Denied("denied", shortfall=1, reclaimable=0))
    assert_same(evaluate(term, WATER + STEP), evaluate(build("rhf"), WATER + STEP))
    assert solves.starts == [None] * 3


@pytest.mark.parametrize("method", METHODS)
def test_failed_scf_with_a_guess_is_repeated_once_from_the_default_start(method, solves):
    solves.watch(method)
    first = METHODS[method][3]
    term = build(method, reuse_previous_scf=True)
    evaluate(term, first)
    changes = {"converged": False}
    if method == "uks":
        changes["charge_transfer_suspected"] = True
    solves.change = lambda guess, result: replace(result, **changes) if guess else result
    repeated = evaluate(term, first + STEP)
    assert [start is None for start in solves.starts] == [True, False, True]
    assert_same(repeated, evaluate(build(method), first + STEP))

    # The default start can fail too. Then the error and the old state stay.
    kept = term._previous_scf
    solves.change = lambda guess, result: replace(result, converged=False)
    with pytest.raises(ValueError, match="failed to converge"):
        evaluate(term, first + 2 * STEP)
    assert [start is None for start in solves.starts[-2:]] == [False, True]
    assert term._previous_scf is kept
    with pytest.raises(ValueError, match="failed to converge"):
        evaluate(build(method), first)


def test_failed_run_is_released_before_the_default_start(solves):
    factors = []

    def change(guess, result):
        gc.collect()
        factors.append([ref() is None for ref in alive])
        return replace(result, converged=False) if guess else result

    alive = []
    solves.watch("rhf")
    solve = grad.run_rhf

    def watched(integrals, **options):
        alive.append(weakref.ref(integrals.b_tensor))
        return solve(integrals, **options)

    term = build("rhf", reuse_previous_scf=True)
    solves.change = change
    grad.run_rhf = watched
    try:
        evaluate(term, WATER)
        evaluate(term, WATER + STEP)
    finally:
        grad.run_rhf = solve
    # Only the factor of the running solve is in memory each time.
    assert factors == [[False], [True, False], [True, True, False]]


@pytest.mark.parametrize("error", [RuntimeError("injected"), KeyboardInterrupt()])
@pytest.mark.parametrize("method", ["rhf", "ump2", "rks"])
@pytest.mark.parametrize("place", ["forces", "output"])
def test_failure_after_the_scf_keeps_the_old_state(method, error, place, solves, monkeypatch):
    solves.watch(method)
    module, _, _, first, _, _ = METHODS[method]
    term = build(method, reuse_previous_scf=True)
    evaluate(term, first)
    kept = term._previous_scf
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise error

        patch.setattr(module, "contract_1e_gradients" if place == "forces" else "as_mx_array", fail)
        if method == "rks" and place == "forces":
            patch.setattr(module, "_contract_1e_gradients", fail)
        with pytest.raises(type(error)):
            evaluate(term, first + STEP)
    assert term._previous_scf is kept
    assert len(solves) == 2
    assert_close(evaluate(term, first + STEP), evaluate(build(method), first + STEP), method)
    for repeated, start in zip(
        solves.starts[2].occupied_coefficients,
        solves.starts[1].occupied_coefficients,
        strict=True,
    ):
        np.testing.assert_array_equal(repeated, start)


def test_callers_cannot_change_the_next_start(solves):
    solves.watch("uhf")
    touched, untouched = (build("uhf", reuse_previous_scf=True) for _ in range(2))
    positions = AMINO.copy()
    charges, sites = np.array([0.2]), np.array([[0.0, 0.0, 7.0]])
    for term in (touched, untouched):
        outputs = term.energy_forces_with_mm(positions, PointChargeField(sites, charges))
        if term is touched:
            for value in outputs:
                value[...] = 7.0
            positions[:] = sites[:] = charges[:] = 3.0
            mx.eval(outputs)
            positions, charges, sites = AMINO.copy(), np.array([0.2]), np.array([[0.0, 0.0, 7.0]])
    results = [evaluate(term, AMINO + STEP) for term in (touched, untouched)]
    assert_same(*results)
    for left, right in zip(
        solves.starts[2].occupied_coefficients, solves.starts[3].occupied_coefficients, strict=True
    ):
        np.testing.assert_array_equal(left, right)


def test_reset_history_drops_the_state(solves):
    solves.watch("rhf")
    term = build("rhf", reuse_previous_scf=True)
    evaluate(term, WATER)
    term.reset_history()
    assert_same(evaluate(term, WATER + STEP), evaluate(build("rhf"), WATER + STEP))
    assert solves.starts == [None] * 3


@pytest.mark.parametrize(
    ("method", "changes"),
    [
        ("rhf", {"rhf_config": RHFConfig(energy_tol=1e-11)}),
        ("rhf", {"method": "uhf"}),
        ("rhf", {"charge": 2}),
        ("rhf", {"basis": "def2-svp"}),
        ("rks", {"functional": mol_ks_grad.resolve_functional("lda")}),
        ("rks", {"unrestricted": True}),
    ],
)
def test_changed_settings_drop_the_state(method, changes, solves):
    solves.watch(method)
    term, fresh = build(method, reuse_previous_scf=True), build(method)
    evaluate(term, WATER)
    for name, value in changes.items():
        setattr(term, name, value)
        setattr(fresh, name, value)
    assert_same(evaluate(term, WATER), evaluate(fresh, WATER))
    assert not any(solves.starts)


@pytest.mark.parametrize("method", ["mp2", "uks"])
def test_kept_state_holds_no_integrals_or_grid(method, monkeypatch):
    module, name, _, first, _, _ = METHODS[method]
    solver, released = getattr(module, name), []

    def solve(integrals, *args, **options):
        released.extend(weakref.ref(item) for item in (integrals, integrals.b_tensor, *args))
        return solver(integrals, *args, **options)

    monkeypatch.setattr(module, name, solve)
    term = build(method, reuse_previous_scf=True)
    for shift in (0.0, 1.0, 2.0):
        evaluate(term, first + shift * STEP)
    gc.collect()
    assert len(released) >= 6 and all(ref() is None for ref in released)
    # One state is kept, and its largest arrays are AO matrices.
    arrays = [v for v in vars(term._previous_scf.result).values() if isinstance(v, np.ndarray)]
    assert max(array.size for array in arrays) == 7 * 7


def test_mixed_start_and_reuse_are_refused_together():
    with pytest.raises(ValueError, match="mix_homo_lumo"):
        build("uhf", reuse_previous_scf=True, uhf_config=UHFConfig(mix_homo_lumo=True))
    with pytest.raises(ValueError, match="mix_homo_lumo"):
        build("uks", reuse_previous_scf=True, uks_config=UKSConfig(mix_homo_lumo=True))
    for method in ("rhf", "rks"):
        with pytest.raises(ValueError, match="reuse_previous_scf must be a bool"):
            build(method, reuse_previous_scf=1)
