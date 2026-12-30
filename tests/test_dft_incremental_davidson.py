from __future__ import annotations

import gc
import weakref

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.dft._periodic_davidson as periodic_davidson
import mlx_atomistic.dft._periodic_davidson_subspace as periodic_davidson_subspace
import mlx_atomistic.dft._periodic_orthonormalization as periodic_orthonormalization
from mlx_atomistic.dft import (
    GTHProjectorChannel,
    PeriodicDavidsonConfig,
    PeriodicGTHNonlocalOperator,
    PeriodicKohnShamOperator,
    PlaneWaveBasis,
    PseudopotentialData,
    PseudopotentialFormat,
    RealSpaceGrid,
    solve_periodic_eigenproblem,
)
from mlx_atomistic.dft._compact import _CompactBatch, _CompactBatchPolicy
from mlx_atomistic.dft._periodic_davidson import (
    _Complex64RankPolicy,
    _DavidsonEngine,
    _DavidsonLaneRequest,
)
from mlx_atomistic.dft._periodic_davidson_context import _FixedHamiltonianToken
from mlx_atomistic.dft._periodic_davidson_planner import (
    _finite_lane_capacity,
    _finite_vector_capacity,
)
from mlx_atomistic.dft._periodic_davidson_scheduler import (
    _DavidsonApplicationTicket,
    _DavidsonScheduler,
)
from mlx_atomistic.dft._periodic_davidson_subspace import _PairedDavidsonState
from mlx_atomistic.dft._periodic_orthonormalization import _RankResult
from mlx_atomistic.dft._runtime_observer import RuntimeObserver


class _FailureFrameSentinel:
    pass


def _problem(
    *,
    lane_label: str = "incremental",
) -> tuple[PlaneWaveBasis, PeriodicKohnShamOperator]:
    grid = RealSpaceGrid((6, 6, 6), (6.0, 6.0, 6.0))
    basis = PlaneWaveBasis.from_reduced_kpoint(
        grid,
        3.5,
        (0.25, 0.125, 0.0),
        lane_label=lane_label,
    )
    coordinates = grid.coordinates()
    potential = (
        0.31 * mx.cos(2.0 * np.pi * coordinates[..., 0] / 6.0)
        + 0.17 * mx.sin(4.0 * np.pi * coordinates[..., 1] / 6.0)
        + 0.07 * mx.cos(2.0 * np.pi * coordinates[..., 2] / 6.0)
    )
    return basis, PeriodicKohnShamOperator(basis, potential)


def _direct_result_residuals(
    operator: PeriodicKohnShamOperator,
    result,
) -> np.ndarray:
    action = operator._apply_compact(result._compact_coefficients)
    residual = action.values - result.eigenvalues[:, None] * result._compact_coefficients.values
    return np.asarray(mx.sqrt(mx.sum(mx.abs(residual) ** 2, axis=1)))


def test_fixed_hamiltonian_snapshots_input_and_returns_fresh_potential_copies():
    basis, template = _problem(lane_label="potential:snapshot")
    source = template.effective_local_potential
    operator = PeriodicKohnShamOperator(basis, source)
    seed = periodic_davidson._initial_coefficients(basis, 2)
    expected = operator._apply_compact(seed)
    mx.eval(expected.values)

    first_public = operator.effective_local_potential
    second_public = operator.effective_local_potential
    assert first_public is not second_public
    source[:] = mx.full(source.shape, 19.0)
    first_public[:] = mx.full(first_public.shape, -23.0)

    observed = operator._apply_compact(seed)
    current_public = operator.effective_local_potential
    np.testing.assert_allclose(
        np.asarray(observed.values),
        np.asarray(expected.values),
        atol=2e-6,
    )
    np.testing.assert_allclose(
        np.asarray(current_public),
        np.asarray(second_public),
        atol=0.0,
    )
    assert not np.array_equal(np.asarray(current_public), np.asarray(source))
    assert not np.array_equal(np.asarray(current_public), np.asarray(first_public))


def test_returned_residuals_are_direct_even_when_iteration_limit_is_reached():
    basis, template = _problem(lane_label="direct-residual:max-iterations")
    observer = RuntimeObserver()
    operator = PeriodicKohnShamOperator(
        basis,
        template.effective_local_potential,
        observer=observer,
    )
    result = solve_periodic_eigenproblem(
        operator,
        n_bands=2,
        config=PeriodicDavidsonConfig(
            max_iterations=1,
            tolerance=1e-12,
            max_subspace_size=6,
        ),
        observer=observer,
    )

    work = observer.snapshot()["work_counters"]
    # Two projected 2 x 2 solves, then the compact X and H(X) stacks.
    bands = result.eigenvalues.size
    assert work["cpu_bridge_calls"] == 4
    assert work["cpu_bridge_elements"] == 2 * bands**2 + 2 * bands * basis.active_count
    np.testing.assert_allclose(
        np.asarray(result.residuals),
        _direct_result_residuals(operator, result),
        atol=2e-7,
    )
    assert not result.converged
    assert work["davidson_hv_new_vectors"] == 2
    final_event = observer.snapshot()["events"][-1]
    assert final_event["event"] == "davidson_iteration"
    assert final_event["residual_source"] == "direct_operator"


@pytest.mark.parametrize("detail_events", [None, False, True])
def test_terminal_band_scan_requires_a_detailed_event(monkeypatch, detail_events):
    _, operator = _problem()
    observer = None if detail_events is None else RuntimeObserver(detail_events=detail_events)
    scan = _DavidsonEngine._unconverged_indices
    counts = []

    def record_scan(ritz_pair, tolerance):
        indices = scan(ritz_pair, tolerance)
        counts.append(indices.size)
        return indices

    monkeypatch.setattr(_DavidsonEngine, "_unconverged_indices", staticmethod(record_scan))
    # Stop before any correction step needs its own band indices.
    result = solve_periodic_eigenproblem(
        operator,
        n_bands=2,
        config=PeriodicDavidsonConfig(max_iterations=1, tolerance=1e-12, max_subspace_size=6),
        observer=observer,
    )
    assert not result.converged
    assert counts == ([2] if detail_events else [])
    if observer is not None:
        events = observer.snapshot()["events"]
        assert [
            event["unconverged_band_count"]
            for event in events
            if event["event"] == "davidson_iteration"
        ] == counts


def test_observed_rayleigh_sum_keeps_float64_precision_without_another_eval(monkeypatch):
    basis, _ = _problem()
    raw = np.zeros((1, basis.active_count), dtype=np.complex64)
    raw[0, :3] = (1, 1j, 1)
    vectors = basis._state_from_compact(mx.array(raw))
    # A float32 sum loses the middle contribution before cancellation.
    action = np.zeros_like(raw)
    action[0, :3] = (2**24, 1j, -(2**24))
    applied = basis._state_from_compact(mx.array(action), kind="hamiltonian_action")
    mx.eval(vectors.values, applied.values)
    observer = RuntimeObserver()

    def unexpected_eval(*args):
        pytest.fail("Davidson already evaluated both stacks across lanes")

    monkeypatch.setattr(mx, "eval", unexpected_eval)
    quotients = periodic_davidson_subspace._rayleigh_quotients_float64(
        vectors, applied, observer=observer
    )
    assert quotients.dtype == np.float64
    np.testing.assert_array_equal(quotients, [1 / 3])
    assert observer.snapshot()["work_counters"]["device_materializations"] == 0


def test_direct_validation_refines_the_rayleigh_quotient_without_another_hpsi():
    basis, _operator = _problem(lane_label="direct-residual:rayleigh-refinement")
    vector_values = np.zeros((1, basis.active_count), dtype=np.complex64)
    vector_values[0, 0] = 1.0
    vectors = basis._state_from_compact(mx.array(vector_values))
    cached_applied = basis._state_from_compact(
        mx.array(1.9 * vector_values),
        kind="hamiltonian_action",
    )
    candidate = periodic_davidson_subspace._DavidsonRitzPair(
        eigenvalues=mx.array((1.9,), dtype=mx.float32),
        vectors=vectors,
        applied=cached_applied,
        residual_stack=mx.zeros_like(vectors.values),
        residuals=mx.zeros((1,), dtype=mx.float32),
        max_residual=0.0,
        transform=mx.ones((1, 1), dtype=mx.complex64),
    )
    direct_values = np.zeros_like(vector_values)
    direct_values[0, 0] = 2.0
    direct_values[0, 1] = 3.0e-4
    direct_applied = basis._state_from_compact(
        mx.array(direct_values),
        kind="hamiltonian_action",
    )

    refined = periodic_davidson_subspace._ritz_pair_with_direct_action(
        candidate,
        direct_applied,
    )

    assert float(refined.eigenvalues[0]) == pytest.approx(2.0, abs=1.0e-7)
    assert float(refined.residuals[0]) == pytest.approx(3.0e-4, abs=1.0e-7)
    np.testing.assert_allclose(
        np.asarray(refined.residual_stack[0, 0]),
        0.0,
        atol=1.0e-7,
    )


def test_direct_residual_rejects_injected_cached_drift_and_continues(
    monkeypatch,
):
    basis, operator = _problem(lane_label="direct-residual:replacement")
    dimension = basis.active_count
    matrix = np.zeros((dimension, dimension), dtype=np.complex64)
    matrix[0, 0] = 1.0
    matrix[1, 1] = 2.0
    matrix[2, 2] = 3.0
    matrix = mx.array(matrix)
    applications = 0

    def injected_drift_action(self, coefficients, **_kwargs):
        nonlocal applications
        applications += 1
        values = coefficients.values
        drift = mx.zeros_like(values)
        if applications == 2:
            drift[:, 2] = 0.2 * values[:, 0]
        return self.basis._state_from_compact(
            values @ matrix + drift,
            kind="hamiltonian_action",
        )

    monkeypatch.setattr(
        PeriodicKohnShamOperator,
        "_apply_compact",
        injected_drift_action,
    )
    observer = RuntimeObserver()
    result = solve_periodic_eigenproblem(
        operator,
        n_bands=2,
        config=PeriodicDavidsonConfig(
            max_iterations=2,
            tolerance=1e-3,
            max_subspace_size=6,
        ),
        observer=observer,
    )

    events = [
        event for event in observer.snapshot()["events"] if event["event"] == "davidson_iteration"
    ]
    assert events[0]["iteration"] == 1
    assert events[0]["residual_source"] == "direct_operator"
    assert not events[0]["converged"]
    assert events[-1]["iteration"] == 2
    assert events[-1]["residual_source"] == "direct_operator"
    assert events[-1]["converged"]
    assert result.converged
    assert result.iterations == 2
    assert observer.snapshot()["work_counters"]["davidson_hv_new_vectors"] > 2
    np.testing.assert_allclose(
        np.asarray(result.residuals),
        _direct_result_residuals(operator, result),
        atol=2e-7,
    )


def test_davidson_callback_mutation_cannot_mix_fixed_hamiltonian_potentials():
    basis, template = _problem(lane_label="potential:callback")
    source = template.effective_local_potential
    reference_potential = mx.array(source)
    mx.eval(reference_potential)
    holder: dict[str, PeriodicKohnShamOperator] = {}
    mutated_iterations: list[int] = []

    def mutate_after_ritz(event):
        if event["event"] != "davidson_iteration" or mutated_iterations:
            return
        mutated_iterations.append(int(event["iteration"]))
        source[:] = mx.full(source.shape, 31.0)
        public_copy = holder["operator"].effective_local_potential
        public_copy[:] = mx.full(public_copy.shape, -37.0)
        public_kinetic = basis.active_kinetic_energies
        public_kinetic[:] = mx.full(public_kinetic.shape, 41.0)

    observer = RuntimeObserver(callback=mutate_after_ritz)
    operator = PeriodicKohnShamOperator(basis, source, observer=observer)
    holder["operator"] = operator
    config = PeriodicDavidsonConfig(
        max_iterations=4,
        tolerance=1e-10,
        max_subspace_size=12,
    )

    mutated = solve_periodic_eigenproblem(
        operator,
        n_bands=2,
        config=config,
        observer=observer,
    )
    reference = solve_periodic_eigenproblem(
        PeriodicKohnShamOperator(basis, reference_potential),
        n_bands=2,
        config=config,
    )

    assert mutated_iterations == [1]
    assert observer.snapshot()["work_counters"]["hpsi_calls"] == 5
    np.testing.assert_allclose(
        np.asarray(mutated.eigenvalues),
        np.asarray(reference.eigenvalues),
        atol=2e-6,
    )
    np.testing.assert_allclose(
        np.asarray(mutated.residuals),
        np.asarray(reference.residuals),
        atol=2e-6,
    )
    np.testing.assert_allclose(
        np.asarray(operator.effective_local_potential),
        np.asarray(reference_potential),
        atol=0.0,
    )


@pytest.mark.parametrize(
    ("field_name", "value"),
    (
        ("max_iterations", 2.5),
        ("max_iterations", float("nan")),
        ("max_iterations", float("inf")),
        ("max_iterations", True),
        ("max_subspace_size", 4.5),
        ("max_subspace_size", float("nan")),
        ("max_subspace_size", float("inf")),
        ("max_subspace_size", False),
        ("tolerance", float("nan")),
        ("tolerance", float("inf")),
        ("tolerance", True),
        ("preconditioner_floor", float("nan")),
        ("preconditioner_floor", float("inf")),
        ("preconditioner_floor", False),
    ),
)
def test_davidson_config_rejects_noninteger_or_nonfinite_controls(
    field_name,
    value,
):
    controls = {
        "max_iterations": 4,
        "tolerance": 1e-5,
        "max_subspace_size": 8,
        "preconditioner_floor": 0.5,
    }
    controls[field_name] = value

    with pytest.raises(ValueError, match=field_name):
        PeriodicDavidsonConfig(**controls)


@pytest.mark.parametrize("n_bands", (1.5, float("nan"), float("inf"), True))
def test_davidson_rejects_noninteger_or_nonfinite_band_counts(n_bands):
    _, operator = _problem(lane_label="invalid-band-count")

    with pytest.raises(ValueError, match="n_bands"):
        solve_periodic_eigenproblem(operator, n_bands=n_bands)


def test_nonconvergent_davidson_stops_at_integer_iteration_bound():
    _, operator = _problem(lane_label="bounded-nonconvergence")
    observer = RuntimeObserver()
    result = solve_periodic_eigenproblem(
        operator,
        n_bands=2,
        config=PeriodicDavidsonConfig(
            max_iterations=3,
            tolerance=1e-12,
            max_subspace_size=8,
        ),
        observer=observer,
    )

    assert not result.converged
    assert result.iterations == 3
    assert [
        event["iteration"]
        for event in observer.snapshot()["events"]
        if event["event"] == "davidson_iteration"
    ] == [1, 2, 3]


def test_incremental_hv_and_projected_blocks_are_reused(monkeypatch):
    basis, operator = _problem()
    observer = RuntimeObserver()
    application_widths: list[int] = []
    projected_widths: list[int] = []
    original_apply = PeriodicKohnShamOperator._apply_compact
    original_project = periodic_davidson_subspace._subspace_matrix

    def recording_apply(self, coefficients, *, observer=None, **kwargs):
        application_widths.append(coefficients.vector_count)
        return original_apply(self, coefficients, observer=observer, **kwargs)

    def recording_project(vectors, applied):
        projected_widths.append(int(vectors.shape[0]))
        return original_project(vectors, applied)

    monkeypatch.setattr(PeriodicKohnShamOperator, "_apply_compact", recording_apply)
    monkeypatch.setattr(
        periodic_davidson_subspace,
        "_subspace_matrix",
        recording_project,
    )

    result = solve_periodic_eigenproblem(
        operator,
        n_bands=2,
        config=PeriodicDavidsonConfig(
            max_iterations=4,
            tolerance=1e-10,
            max_subspace_size=12,
        ),
        observer=observer,
    )

    work = observer.snapshot()["work_counters"]
    event_widths = [
        event["subspace_size"]
        for event in observer.snapshot()["events"]
        if event["event"] == "davidson_iteration"
    ]
    assert result.iterations == 4
    assert application_widths == [2, 2, 2, 2, 2]
    assert projected_widths == application_widths[:-1]
    assert event_widths == [2, 4, 6, 8]
    assert work["hpsi_calls"] == len(application_widths)
    assert work["davidson_hv_new_vectors"] == sum(application_widths[:-1])
    assert work["davidson_hv_reused_vectors"] == sum(event_widths[:-1])
    assert work["projected_old_old_rebuilds"] == 0


def test_restart_reuses_ritz_v_and_hv_without_reapplying_h(monkeypatch):
    _, operator = _problem(lane_label="restart")
    observer = RuntimeObserver()
    application_widths: list[int] = []
    paired_initializations: list[tuple[int, int, int]] = []
    rank_calls: list[tuple[int, int, int | None]] = []
    original_apply = PeriodicKohnShamOperator._apply_compact
    original_initialize = _PairedDavidsonState.initialize.__func__
    original_orthonormalize = _Complex64RankPolicy.orthonormalize

    def recording_apply(self, coefficients, *, observer=None, **kwargs):
        application_widths.append(coefficients.vector_count)
        return original_apply(self, coefficients, observer=observer, **kwargs)

    def recording_initialize(cls, vectors, applied, token):
        result = original_initialize(cls, vectors, applied, token)
        paired_initializations.append(
            (
                vectors.vector_count,
                applied.vector_count,
                result.vector_count,
            )
        )
        return result

    def recording_orthonormalize(
        self,
        values,
        *,
        locked_count=0,
        required_count=0,
        max_count=None,
        single_pass_tolerance=None,
    ):
        rank_calls.append((int(values.shape[0]), locked_count, max_count))
        return original_orthonormalize(
            self,
            values,
            locked_count=locked_count,
            required_count=required_count,
            max_count=max_count,
            single_pass_tolerance=single_pass_tolerance,
        )

    monkeypatch.setattr(PeriodicKohnShamOperator, "_apply_compact", recording_apply)
    monkeypatch.setattr(
        _PairedDavidsonState,
        "initialize",
        classmethod(recording_initialize),
    )
    monkeypatch.setattr(
        _Complex64RankPolicy,
        "orthonormalize",
        recording_orthonormalize,
    )

    result = solve_periodic_eigenproblem(
        operator,
        n_bands=2,
        config=PeriodicDavidsonConfig(
            max_iterations=5,
            tolerance=1e-10,
            max_subspace_size=3,
        ),
        observer=observer,
    )

    work = observer.snapshot()["work_counters"]
    assert result.restart_count >= 1
    assert application_widths[0] == 2
    assert application_widths[-1] == 2
    assert application_widths[1:-1]
    assert set(application_widths[1:-1]) == {1}
    assert all(
        v_width == hv_width == output_width
        for v_width, hv_width, output_width in paired_initializations
    )
    assert len(paired_initializations) >= result.restart_count + 1
    assert not any(locked_count == 3 for _, locked_count, _ in rank_calls)
    assert not any(
        row_count == 2 and locked_count == 0 and max_count == 2
        for row_count, locked_count, max_count in rank_calls
    )
    assert work["davidson_hv_new_vectors"] == sum(application_widths[:-1])
    assert work["projected_old_old_rebuilds"] == 0

    independently_applied = original_apply(
        operator,
        result._compact_coefficients,
        observer=None,
    )
    independent_values = mx.real(
        mx.sum(
            mx.conjugate(result._compact_coefficients.values) * independently_applied.values,
            axis=1,
        )
    )
    independent_residuals = mx.sqrt(
        mx.sum(
            mx.abs(
                independently_applied.values
                - independent_values[:, None] * result._compact_coefficients.values
            )
            ** 2,
            axis=1,
        )
    )
    np.testing.assert_allclose(
        np.asarray(result.eigenvalues),
        np.asarray(independent_values),
        atol=3e-5,
    )
    np.testing.assert_allclose(
        np.asarray(result.residuals),
        np.asarray(independent_residuals),
        atol=3e-5,
    )


def test_davidson_only_builds_corrections_for_unconverged_bands(monkeypatch):
    grid = RealSpaceGrid((6, 6, 6), (6.0, 6.0, 6.0))
    basis = PlaneWaveBasis.from_reduced_kpoint(
        grid,
        3.5,
        (0.25, 0.125, 0.0),
        lane_label="selective-corrections",
    )
    operator = PeriodicKohnShamOperator(basis, mx.zeros(grid.shape))
    kinetic = np.asarray(basis.active_kinetic_energies)
    order = np.argsort(kinetic)
    mixed_slot = next(int(slot) for slot in order[2:] if kinetic[slot] > kinetic[order[1]] + 0.1)
    values = np.zeros((2, basis.active_count), dtype=np.complex64)
    values[0, order[0]] = 1.0
    values[1, order[1]] = 1.0 / np.sqrt(2.0)
    values[1, mixed_slot] = 1.0 / np.sqrt(2.0)
    trial = basis._state_from_compact(mx.array(values))
    observer = RuntimeObserver()
    application_widths: list[int] = []
    original_apply = PeriodicKohnShamOperator._apply_compact

    def recording_apply(self, coefficients, *, observer=None, **kwargs):
        application_widths.append(coefficients.vector_count)
        return original_apply(self, coefficients, observer=observer, **kwargs)

    monkeypatch.setattr(PeriodicKohnShamOperator, "_apply_compact", recording_apply)

    result = solve_periodic_eigenproblem(
        operator,
        n_bands=2,
        config=PeriodicDavidsonConfig(
            max_iterations=2,
            tolerance=1e-7,
            max_subspace_size=4,
        ),
        initial_coefficients=trial,
        observer=observer,
    )

    assert not result.converged
    assert application_widths == [2, 2]
    iterations = [
        event for event in observer.snapshot()["events"] if event["event"] == "davidson_iteration"
    ]
    assert iterations[0]["unconverged_band_count"] == 1
    assert observer.snapshot()["work_counters"]["orthogonalization_vectors"] == 3


def test_incremental_projection_preserves_small_hermitian_couplings():
    basis, operator = _problem(lane_label="incremental:coupling")
    token = _FixedHamiltonianToken.create(operator, PeriodicDavidsonConfig(), 1)
    # The orthonormal rows V and C span a Hermitian two-level system. At
    # complex64 precision the weak coupling rounds away in HC but survives in HV.
    rows = np.zeros((2, basis.active_count), dtype=np.complex128)
    rows[0, :4] = [0.5, 0.5, 0.5j, 0.5j]
    rows[1, :4] = [0.5j, -0.5j, 0.5, -0.5]
    coupling = 1j * 2.0**-20
    projected = np.array([[1.0, coupling], [coupling.conjugate(), 40.0]])
    actions = projected.T @ rows

    def pair(i):
        return (
            basis._state_from_compact(mx.array(rows[i : i + 1], dtype=mx.complex64)),
            basis._state_from_compact(
                mx.array(actions[i : i + 1], dtype=mx.complex64),
                kind="hamiltonian_action",
            ),
        )

    state = _PairedDavidsonState.initialize(*pair(0), token)
    expanded = state.append(*pair(1), token=token)
    np.testing.assert_allclose(np.asarray(expanded.projected), projected, rtol=1e-6, atol=0)


def test_ranked_rebase_keeps_authoritative_vectors_and_transforms_only_hv():
    basis, operator = _problem(lane_label="ranked-rebase")
    config = PeriodicDavidsonConfig(max_iterations=3, max_subspace_size=6)
    vectors = periodic_davidson._initial_coefficients(basis, 2)
    applied = operator._apply_compact(vectors)
    token = _FixedHamiltonianToken.create(operator, config, 2)
    paired = _PairedDavidsonState.initialize(vectors, applied, token)
    transform = mx.eye(2, dtype=mx.float32).astype(mx.complex64)
    authoritative = vectors.values + mx.zeros_like(vectors.values)
    authoritative[1, 0] = authoritative[1, 0] + 1e-5j
    rank = _RankResult(authoritative, transform, 0)

    rebased = paired.rebase_ranked(
        rank,
        applied,
        token=token,
    )

    np.testing.assert_array_equal(
        np.asarray(rebased.vectors.values),
        np.asarray(authoritative),
    )
    np.testing.assert_array_equal(
        np.asarray(rebased.applied.values),
        np.asarray(applied.values),
    )
    assert not np.array_equal(
        np.asarray(rebased.vectors.values),
        np.asarray(transform @ vectors.values),
    )


def test_fixed_hamiltonian_token_invalidates_hv_across_every_new_solve(monkeypatch):
    basis, operator = _problem(lane_label="token")
    config = PeriodicDavidsonConfig(max_iterations=3, max_subspace_size=6)
    rank_policy = _Complex64RankPolicy()
    vectors = periodic_davidson._initial_coefficients(basis, 2)
    applied = operator._apply_compact(vectors)
    first = _FixedHamiltonianToken.create(operator, config, 2, rank_policy)
    paired = _PairedDavidsonState.initialize(vectors, applied, first)

    second = _FixedHamiltonianToken.create(operator, config, 2, rank_policy)
    with pytest.raises(ValueError, match="cannot cross a solve token"):
        paired.require_token(second)

    changed_operator = PeriodicKohnShamOperator(
        basis,
        operator.effective_local_potential + 0.01,
    )
    with pytest.raises(ValueError, match=r"token does not match"):
        first.validate(changed_operator, config, 2, rank_policy)
    with pytest.raises(ValueError, match=r"token does not match"):
        first.validate(
            operator,
            PeriodicDavidsonConfig(max_iterations=4, max_subspace_size=6),
            2,
            rank_policy,
        )
    with pytest.raises(ValueError, match=r"token does not match"):
        first.validate(operator, config, 1, rank_policy)
    with pytest.raises(ValueError, match=r"token does not match"):
        first.validate(
            operator,
            config,
            2,
            _Complex64RankPolicy(relative_tolerance=2.0 * rank_policy.relative_tolerance),
        )
    with pytest.raises(ValueError, match="cached Hamiltonian action"):
        solve_periodic_eigenproblem(
            operator,
            n_bands=2,
            config=config,
            initial_coefficients=applied,
        )

    grid = basis.grid
    changed_kpoint_basis = PlaneWaveBasis.from_reduced_kpoint(
        grid,
        basis.cutoff_hartree,
        (0.125, 0.125, 0.0),
        reciprocal_grid=basis.reciprocal_grid,
        lane_label="token:kpoint",
    )
    changed_basis_order = PlaneWaveBasis.from_reduced_kpoint(
        grid,
        basis.cutoff_hartree + 0.5,
        (0.25, 0.125, 0.0),
        reciprocal_grid=basis.reciprocal_grid,
        lane_label="token:basis",
    )
    changed_cell_grid = RealSpaceGrid((6, 6, 6), (7.0, 6.0, 6.0))
    changed_cell_basis = PlaneWaveBasis.from_reduced_kpoint(
        changed_cell_grid,
        basis.cutoff_hartree,
        (0.25, 0.125, 0.0),
        lane_label="token:cell",
    )
    context_changes = (
        PeriodicKohnShamOperator(
            changed_kpoint_basis,
            operator.effective_local_potential,
        ),
        PeriodicKohnShamOperator(
            changed_basis_order,
            operator.effective_local_potential,
        ),
        PeriodicKohnShamOperator(
            changed_cell_basis,
            mx.zeros(changed_cell_grid.shape),
        ),
        PeriodicKohnShamOperator(
            basis,
            operator.effective_local_potential.astype(mx.float16),
        ),
    )
    for changed_context in context_changes:
        with pytest.raises(ValueError, match=r"token does not match"):
            first.validate(changed_context, config, 2, rank_policy)

    original_device = str(mx.default_device())
    monkeypatch.setattr(
        periodic_davidson.mx,
        "default_device",
        lambda: f"changed:{original_device}",
    )
    with pytest.raises(ValueError, match=r"token does not match"):
        first.validate(operator, config, 2, rank_policy)


def test_fixed_hamiltonian_token_invalidates_geometry_and_pseudopotential():
    basis, local_operator = _problem(lane_label="token:gth")
    config = PeriodicDavidsonConfig(max_iterations=2, max_subspace_size=4)
    rank_policy = _Complex64RankPolicy()
    pseudo = PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.25,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )
    changed_pseudo = PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.25,
        gth_coefficients=(-1.1,),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )
    nonlocal_operators = (
        PeriodicGTHNonlocalOperator(pseudo, basis, ((1.0, 2.0, 3.0),)),
        PeriodicGTHNonlocalOperator(pseudo, basis, ((1.5, 2.0, 3.0),)),
        PeriodicGTHNonlocalOperator(
            changed_pseudo,
            basis,
            ((1.0, 2.0, 3.0),),
        ),
    )
    try:
        operator = PeriodicKohnShamOperator(
            basis,
            local_operator.effective_local_potential,
            nonlocal_operators[0],
        )
        token = _FixedHamiltonianToken.create(
            operator,
            config,
            1,
            rank_policy,
        )
        for changed_nonlocal in nonlocal_operators[1:]:
            changed_operator = PeriodicKohnShamOperator(
                basis,
                local_operator.effective_local_potential,
                changed_nonlocal,
            )
            with pytest.raises(ValueError, match=r"token does not match"):
                token.validate(changed_operator, config, 1, rank_policy)
    finally:
        for nonlocal_operator in nonlocal_operators:
            nonlocal_operator.close()


def test_complex64_rank_policy_deflates_or_fails_near_dependent_input():
    policy = _Complex64RankPolicy()
    first = np.zeros(8, dtype=np.complex64)
    first[0] = 1.0
    near_duplicate = first.copy()
    near_duplicate[1] = 1e-8
    independent = np.zeros(8, dtype=np.complex64)
    independent[2] = 1.0
    values = mx.array(np.stack([first, near_duplicate, independent]))

    result = policy.orthonormalize(values, required_count=2)
    assert result.deflated_count == 1
    assert result.values.shape == (2, 8)
    assert policy.overlap_error(result.values) <= policy.guard_tolerance(2)

    with pytest.raises(ValueError, match="1 vectors but 2 are required"):
        policy.orthonormalize(values[:2], required_count=2)

    basis, operator = _problem(lane_label="rank")
    seed = periodic_davidson._initial_coefficients(basis, 2)
    nearly_rank_one = basis._state_from_compact(
        mx.stack(
            [
                seed.values[0],
                seed.values[0] + 1e-8 * seed.values[1],
            ]
        )
    )
    with pytest.raises(ValueError, match="1 vectors but 2 are required"):
        solve_periodic_eigenproblem(
            operator,
            n_bands=2,
            config=PeriodicDavidsonConfig(max_iterations=2, max_subspace_size=6),
            initial_coefficients=nearly_rank_one,
        )


def test_complex64_rank_policy_retains_resolvable_active_space_component():
    policy = _Complex64RankPolicy()
    values = np.zeros((2, 8), dtype=np.complex64)
    values[0, 0] = 1.0
    values[1, 0] = 1.0
    values[1, 1] = 1e-4

    result = policy.orthonormalize(mx.array(values), required_count=2)

    assert result.deflated_count == 0
    assert result.values.shape == (2, 8)
    np.testing.assert_allclose(
        np.asarray(result.values),
        np.asarray(result.transform @ mx.array(values)),
        atol=2e-6,
    )
    assert policy.overlap_error(result.values) <= policy.guard_tolerance(2)


@pytest.mark.parametrize(
    ("threshold_scale", "retained_count"),
    [(0.5, 1), (2.0, 2)],
)
def test_complex64_rank_policy_preserves_relative_deflation_threshold(
    threshold_scale,
    retained_count,
):
    policy = _Complex64RankPolicy()
    values = np.zeros((2, 8), dtype=np.complex64)
    values[0, 0] = 1.0
    values[1, 0] = 1.0
    values[1, 1] = threshold_scale * policy.relative_tolerance

    result = policy.orthonormalize(mx.array(values), required_count=1)

    assert result.values.shape == (retained_count, 8)
    assert result.deflated_count == 2 - retained_count


def test_complex64_rank_policy_reserves_choleskyqr2_for_tight_residuals():
    policy = _Complex64RankPolicy()

    assert (
        policy.single_pass_tolerance(
            residual_tolerance=8.0 * policy.relative_tolerance,
            vector_count=64,
        )
        is None
    )
    assert policy.single_pass_tolerance(
        residual_tolerance=1e-2,
        vector_count=64,
    ) == pytest.approx(policy.guard_tolerance(64))
    assert policy.single_pass_tolerance(
        residual_tolerance=1e-4,
        vector_count=64,
    ) == pytest.approx(5e-6)


@pytest.mark.parametrize("residual_tolerance", [0.0, -1.0, np.nan, np.inf])
def test_complex64_rank_policy_rejects_invalid_residual_tolerance(
    residual_tolerance,
):
    policy = _Complex64RankPolicy()

    with pytest.raises(ValueError, match="finite and positive"):
        policy.single_pass_tolerance(
            residual_tolerance=residual_tolerance,
            vector_count=16,
        )


def test_complex64_rank_policy_keeps_full_active_axis_on_mlx(monkeypatch):
    policy = _Complex64RankPolicy()
    rng = np.random.default_rng(123)
    values = np.zeros((5, 97), dtype=np.complex64)
    values[:2, :2] = np.eye(2, dtype=np.complex64)
    values[2:] = (rng.normal(size=(3, 97)) + 1j * rng.normal(size=(3, 97))).astype(np.complex64)
    stack = mx.array(values)
    array_type = type(stack)
    original_asarray = np.asarray
    transferred_shapes: list[tuple[int, ...]] = []

    def guarded_asarray(value, *args, **kwargs):
        if isinstance(value, array_type):
            transferred_shapes.append(tuple(int(size) for size in value.shape))
            if int(value.size) > values.shape[0] ** 2:
                raise AssertionError("rank policy copied the active plane-wave axis")
        return original_asarray(value, *args, **kwargs)

    monkeypatch.setattr(np, "asarray", guarded_asarray)
    result = policy.orthonormalize(
        stack,
        locked_count=2,
        required_count=5,
    )
    monkeypatch.undo()

    assert transferred_shapes
    np.testing.assert_allclose(
        np.asarray(result.values),
        np.asarray(result.transform @ stack),
        atol=2e-6,
    )
    np.testing.assert_array_equal(
        np.asarray(result.values[:2]),
        values[:2],
    )


def test_complex64_rank_policy_preserves_incremental_near_dependent_values():
    policy = _Complex64RankPolicy()
    locked_count = 4
    dimension = 16
    rng = np.random.default_rng(133)
    identity = np.eye(dimension, dtype=np.complex64)
    locked = identity[:locked_count]
    coupling = (
        rng.normal(size=(locked_count, locked_count))
        + 1j * rng.normal(size=(locked_count, locked_count))
    ).astype(np.complex64)
    locked = locked + 1e-6 * (np.triu(coupling, 1) @ locked)
    locked /= np.sqrt(np.real(np.sum(np.conjugate(locked) * locked, axis=1)))[:, None]
    candidates = []
    for index in range(4):
        coefficients = (rng.normal(size=locked_count) + 1j * rng.normal(size=locked_count)).astype(
            np.complex64
        )
        candidate = coefficients @ locked
        candidate += 4e-6 * identity[locked_count + index]
        candidates.append(candidate)
    values = mx.array(np.concatenate([locked, np.stack(candidates)]).astype(np.complex64))

    result = policy.orthonormalize(
        values,
        locked_count=locked_count,
        required_count=locked_count,
    )

    assert result.values.shape == (5, dimension)
    assert result.deflated_count == 3
    assert policy.overlap_error(result.values) <= policy.orthonormality_tolerance(5)
    np.testing.assert_array_equal(np.asarray(result.values[:locked_count]), locked)


def test_complex64_rank_policy_falls_back_for_unstable_block_projection():
    policy = _Complex64RankPolicy()
    values = mx.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.4e-5, 1.0, 0.0, 0.0],
            [1.000014, 1.0, 6.5e-6, 0.0],
        ],
        dtype=mx.complex64,
    )

    result = policy.orthonormalize(
        values,
        locked_count=2,
        required_count=3,
    )

    assert result.values.shape == (3, 4)
    assert result.deflated_count == 0
    assert policy.overlap_error(result.values) <= policy.orthonormality_tolerance(3)
    np.testing.assert_array_equal(
        np.asarray(result.values[:2]),
        np.asarray(values[:2]),
    )


def test_complex64_rank_policy_admits_complex_choleskyqr1_append(monkeypatch):
    policy = _Complex64RankPolicy()
    original_normalizer = periodic_orthonormalization._cholesky_row_normalizer
    normalizer_calls = 0

    def recording_normalizer(*args, **kwargs):
        nonlocal normalizer_calls
        normalizer_calls += 1
        return original_normalizer(*args, **kwargs)

    monkeypatch.setattr(
        periodic_orthonormalization,
        "_cholesky_row_normalizer",
        recording_normalizer,
    )
    rng = np.random.default_rng(2026)
    dimension = 64
    locked_count = 2
    candidate_count = 16
    locked = np.eye(dimension, dtype=np.complex64)[:locked_count]
    residual_source = rng.normal(
        size=(dimension - locked_count, candidate_count)
    ) + 1j * rng.normal(size=(dimension - locked_count, candidate_count))
    residual_columns, _ = np.linalg.qr(residual_source)
    residual_rows = residual_columns.T.astype(np.complex64)
    lower = np.eye(candidate_count, dtype=np.complex64)
    lower += np.tril(
        (
            0.08 * rng.normal(size=(candidate_count, candidate_count))
            + 0.25j * rng.normal(size=(candidate_count, candidate_count))
        ).astype(np.complex64),
        -1,
    )
    candidates = lower @ residual_rows
    candidates = np.pad(candidates, ((0, 0), (locked_count, 0)))
    locked_components = (
        0.2
        * (
            rng.normal(size=(candidate_count, locked_count))
            + 1j * rng.normal(size=(candidate_count, locked_count))
        )
    ).astype(np.complex64)
    candidates += locked_components @ locked
    stack_np = np.concatenate([locked, candidates]).astype(np.complex64)
    candidate_norms = mx.sqrt(
        mx.real(
            mx.sum(
                mx.conjugate(mx.array(stack_np[locked_count:]))
                * mx.array(stack_np[locked_count:]),
                axis=1,
            )
        )
    )

    result = policy._try_batched_choleskyqr(
        mx.array(stack_np),
        candidate_norms=candidate_norms,
        locked_count=locked_count,
        required_count=locked_count + candidate_count,
        limit=locked_count + candidate_count,
        single_pass_tolerance=policy.guard_tolerance(
            locked_count + candidate_count
        ),
    )

    assert result is not None
    assert normalizer_calls == 1
    assert result.values.shape == (locked_count + candidate_count, dimension)
    assert policy.overlap_error(result.values) <= policy.orthonormality_tolerance(
        locked_count + candidate_count
    )
    np.testing.assert_array_equal(
        np.asarray(result.values[:locked_count]),
        locked,
    )


def test_complex64_rank_policy_repeats_choleskyqr_when_first_pass_needs_repair(
    monkeypatch,
):
    policy = _Complex64RankPolicy()
    stack = mx.array(np.eye(3, 8, dtype=np.complex64))
    candidate_norms = mx.ones((2,), dtype=mx.float32)
    original_normalizer = periodic_orthonormalization._cholesky_row_normalizer
    normalizer_calls = 0

    def perturb_first_normalizer(*args, **kwargs):
        nonlocal normalizer_calls
        normalizer_calls += 1
        result = original_normalizer(*args, **kwargs)
        assert result is not None
        solve, lower = result
        if normalizer_calls == 1:
            solve = 1.01 * solve
        return solve, lower

    monkeypatch.setattr(
        periodic_orthonormalization,
        "_cholesky_row_normalizer",
        perturb_first_normalizer,
    )

    result = policy._try_batched_choleskyqr(
        stack,
        candidate_norms=candidate_norms,
        locked_count=1,
        required_count=3,
        limit=3,
        single_pass_tolerance=policy.guard_tolerance(3),
    )

    assert result is not None
    assert normalizer_calls == 2
    assert policy.overlap_error(result.values) <= policy.orthonormality_tolerance(3)


def test_engine_reuses_solver_validated_orthonormal_trial_without_reprocessing():
    basis, operator = _problem(lane_label="trusted-trial")
    observer = RuntimeObserver()
    trial = periodic_davidson._initial_coefficients(basis, 2)
    request = _DavidsonLaneRequest(
        lane_id="trusted-trial",
        operator=operator,
        n_bands=2,
        config=PeriodicDavidsonConfig(max_iterations=2, max_subspace_size=4),
        trial=trial,
        observer=observer,
        trial_is_orthonormal=True,
    )

    progress = _DavidsonEngine()._prepare_lane(request)

    assert progress.initial_vectors is trial
    assert observer.snapshot()["work_counters"]["orthogonalization_vectors"] == 0


def test_engine_returns_requested_final_orbital_density():
    basis, operator = _problem(lane_label="captured-density")
    request = _DavidsonLaneRequest(
        lane_id="captured-density",
        operator=operator,
        n_bands=2,
        config=PeriodicDavidsonConfig(max_iterations=2, max_subspace_size=4),
        trial=periodic_davidson._initial_coefficients(basis, 2),
        observer=None,
        trial_is_orthonormal=True,
        capture_orbital_density=True,
    )

    outcome = _DavidsonEngine().solve((request,))
    result = outcome.result_for(request.lane_id)
    reference_orbitals = _CompactBatch.from_states((result._compact_coefficients,)).to_real()[
        0, : result._compact_coefficients.vector_count
    ]
    reference_density = mx.sum(mx.abs(reference_orbitals) ** 2, axis=0)

    assert not outcome.failures
    np.testing.assert_allclose(
        np.asarray(outcome.orbital_density_for(request.lane_id)),
        np.asarray(reference_density),
        atol=3e-6,
    )


def test_engine_can_defer_direct_validation_without_changing_the_default():
    basis, operator = _problem(lane_label="deferred-validation")
    observer = RuntimeObserver()
    request = _DavidsonLaneRequest(
        lane_id="deferred-validation",
        operator=operator,
        n_bands=2,
        config=PeriodicDavidsonConfig(
            max_iterations=2,
            tolerance=1e2,
            max_subspace_size=4,
        ),
        trial=periodic_davidson._initial_coefficients(basis, 2),
        observer=observer,
        trial_is_orthonormal=True,
        require_direct_validation=False,
    )

    outcome = _DavidsonEngine().solve((request,))
    result = outcome.result_for(request.lane_id)
    work = observer.snapshot()["work_counters"]
    iteration_events = [
        event
        for event in observer.snapshot()["events"]
        if event["event"] == "davidson_iteration"
    ]

    assert not outcome.failures
    assert result.converged
    assert work["hpsi_vector_equivalents"] == 2
    assert work["davidson_hv_new_vectors"] == 2
    assert iteration_events[-1]["residual_source"] == "paired_subspace"
    with pytest.raises(ValueError, match="no orbital density"):
        outcome.orbital_density_for(request.lane_id)


def test_deferred_direct_validation_rejects_density_capture():
    basis, operator = _problem(lane_label="deferred-density")
    request = _DavidsonLaneRequest(
        lane_id="deferred-density",
        operator=operator,
        n_bands=2,
        config=PeriodicDavidsonConfig(max_iterations=2, max_subspace_size=4),
        trial=periodic_davidson._initial_coefficients(basis, 2),
        observer=None,
        trial_is_orthonormal=True,
        require_direct_validation=False,
        capture_orbital_density=True,
    )

    outcome = _DavidsonEngine().solve((request,))

    assert "deferred-density" in outcome.failures
    assert str(outcome.failures["deferred-density"]) == (
        "orbital density capture requires direct validation"
    )


def test_engine_emits_collective_round_progress_when_detail_is_disabled():
    basis, operator = _problem(lane_label="round-summary")
    observer = RuntimeObserver(detail_events=False)
    config = PeriodicDavidsonConfig(max_iterations=1, max_subspace_size=3)
    requests = tuple(
        _DavidsonLaneRequest(
            lane_id=lane_id,
            operator=operator,
            n_bands=1,
            config=config,
            trial=periodic_davidson._initial_coefficients(basis, 1),
            observer=observer,
            trial_is_orthonormal=True,
        )
        for lane_id in ("left", "right")
    )

    result = _DavidsonEngine(
        scheduler=_DavidsonScheduler(policy=_CompactBatchPolicy(batch_cap=2))
    ).solve(requests)
    events = observer.snapshot()["events"]

    assert not result.failures
    assert not any(event["event"] == "davidson_iteration" for event in events)
    rounds = [event for event in events if event["event"] == "davidson_round"]
    assert len(rounds) == 1
    assert rounds[0]["active_lane_count"] == 2
    assert rounds[0]["maximum_subspace_size"] == 1


def test_scheduler_groups_batch_one_and_many_but_failure_stays_lane_local():
    basis, operator = _problem(lane_label="scheduler")
    config = PeriodicDavidsonConfig(max_iterations=2, max_subspace_size=6)
    rank_policy = _Complex64RankPolicy()
    token = _FixedHamiltonianToken.create(operator, config, 2, rank_policy)
    one = periodic_davidson._initial_coefficients(basis, 1)
    two = periodic_davidson._initial_coefficients(basis, 2)
    nonfinite = basis._state_from_compact(mx.full((1, basis.active_count), complex(np.nan, 0.0)))
    observer = RuntimeObserver()
    scheduler = _DavidsonScheduler(policy=_CompactBatchPolicy(batch_cap=1))

    result = scheduler.apply(
        [
            _DavidsonApplicationTicket(
                lane_id="good",
                operator=operator,
                config=config,
                n_bands=2,
                rank_policy=rank_policy,
                token=token,
                vectors=one,
                observer=observer,
            ),
            _DavidsonApplicationTicket(
                lane_id="peer",
                operator=operator,
                config=config,
                n_bands=2,
                rank_policy=rank_policy,
                token=token,
                vectors=one,
                observer=observer,
            ),
            _DavidsonApplicationTicket(
                lane_id="divergent",
                operator=operator,
                config=config,
                n_bands=2,
                rank_policy=rank_policy,
                token=token,
                vectors=nonfinite,
                observer=observer,
            ),
            _DavidsonApplicationTicket(
                lane_id="wide",
                operator=operator,
                config=config,
                n_bands=2,
                rank_policy=rank_policy,
                token=token,
                vectors=two,
                observer=observer,
            ),
        ]
    )

    assert result.compatibility_groups == (("good", "peer"), ("wide",))
    assert result.groups == (("good",), ("peer",), ("wide",))
    assert result.submission_count == 3
    assert set(result.actions) == {"good", "peer", "wide"}
    assert set(result.failures) == {"divergent"}
    assert result.action_for("good").vector_count == 1
    stored_failure = result.failures["divergent"]
    assert stored_failure.__traceback__ is None
    assert stored_failure.__context__ is None
    assert stored_failure.__cause__ is None
    with pytest.raises(ValueError, match="must be finite") as raised_failure:
        result.action_for("divergent")
    assert raised_failure.value is not stored_failure
    assert stored_failure.__traceback__ is None
    work = observer.snapshot()["work_counters"]
    assert work["hpsi_calls"] == result.submission_count
    assert work["fft_submissions"] == 2 * result.submission_count

    before_batch = observer.snapshot()["work_counters"]
    batched = _DavidsonScheduler(policy=_CompactBatchPolicy(batch_cap=2)).apply(
        [
            _DavidsonApplicationTicket(
                lane_id=lane_id,
                operator=operator,
                config=config,
                n_bands=2,
                rank_policy=rank_policy,
                token=token,
                vectors=one,
                observer=observer,
            )
            for lane_id in ("batch-left", "batch-right")
        ]
    )
    after_batch = observer.snapshot()["work_counters"]
    assert batched.groups == (("batch-left", "batch-right"),)
    assert set(batched.actions) == {"batch-left", "batch-right"}
    assert after_batch["hpsi_calls"] - before_batch["hpsi_calls"] == 1
    assert after_batch["fft_submissions"] - before_batch["fft_submissions"] == 2

    with pytest.raises(ValueError, match="positive non-bool integer"):
        _CompactBatchPolicy(batch_cap=True)

    singleton = scheduler.apply(
        [
            _DavidsonApplicationTicket(
                lane_id="single",
                operator=operator,
                config=config,
                n_bands=2,
                rank_policy=rank_policy,
                token=token,
                vectors=one,
                observer=observer,
            )
        ]
    )
    assert singleton.groups == (("single",),)


def test_finite_capacity_buckets_are_bounded_and_reject_invalid_counts():
    assert [_finite_lane_capacity(value, 8) for value in range(1, 9)] == [
        1,
        2,
        4,
        4,
        8,
        8,
        8,
        8,
    ]
    assert [_finite_vector_capacity(value, 16) for value in (1, 4, 5, 8, 9, 16)] == [
        4,
        4,
        8,
        8,
        16,
        16,
    ]
    with pytest.raises(ValueError, match="no larger than its maximum"):
        _finite_lane_capacity(9, 8)
    with pytest.raises(ValueError, match="no larger than its maximum"):
        _finite_vector_capacity(17, 16)


def test_finite_bucket_scheduler_uses_only_smallest_fitting_physical_shapes():
    basis, operator = _problem(lane_label="finite-buckets")
    observer = RuntimeObserver()
    observed_operator = PeriodicKohnShamOperator(
        basis,
        operator.effective_local_potential,
        observer=observer,
    )
    config = PeriodicDavidsonConfig(max_iterations=1, max_subspace_size=32)
    rank_policy = _Complex64RankPolicy()
    token = _FixedHamiltonianToken.create(observed_operator, config, 16, rank_policy)
    tickets = tuple(
        _DavidsonApplicationTicket(
            lane_id=f"width-{width}",
            operator=observed_operator,
            config=config,
            n_bands=16,
            rank_policy=rank_policy,
            token=token,
            vectors=periodic_davidson._initial_coefficients(basis, width),
            observer=observer,
        )
        for width in (1, 3, 5, 9)
    )
    scheduler = _DavidsonScheduler(
        policy=_CompactBatchPolicy(
            batch_cap=8,
            shape_policy="finite-buckets",
        )
    )
    scheduler.bind(tickets)

    outcome = scheduler.apply(tickets)
    snapshot = observer.snapshot()

    assert not outcome.failures
    assert set(outcome.actions) == {"width-1", "width-3", "width-5", "width-9"}
    assert snapshot["hpsi_shapes"] == [
        {"lane_capacity": 1, "vector_capacity": 8, "calls": 1},
        {"lane_capacity": 1, "vector_capacity": 16, "calls": 1},
        {"lane_capacity": 2, "vector_capacity": 4, "calls": 1},
    ]
    work = snapshot["work_counters"]
    assert work["hpsi_vector_equivalents"] == 18
    assert work["hpsi_submitted_vector_equivalents"] == 32


def test_compact_batch_policy_rejects_unknown_shape_policy():
    with pytest.raises(ValueError, match="shape_policy"):
        _CompactBatchPolicy(shape_policy="unbounded")


def test_engine_tail_submission_reuses_solve_local_physical_shape(monkeypatch):
    basis, operator = _problem(lane_label="engine:stable-tail")
    observer = RuntimeObserver()
    observed_operator = PeriodicKohnShamOperator(
        basis,
        operator.effective_local_potential,
        observer=observer,
    )
    shapes: list[tuple[int, ...]] = []
    original_apply = PeriodicKohnShamOperator._apply_compact_batch

    def recording_apply(operators, coefficients, **kwargs):
        prepared = kwargs.get("prepared_batch")
        assert prepared is not None
        shapes.append(tuple(int(size) for size in prepared.values.shape))
        return original_apply(operators, coefficients, **kwargs)

    monkeypatch.setattr(
        PeriodicKohnShamOperator,
        "_apply_compact_batch",
        staticmethod(recording_apply),
    )
    config = PeriodicDavidsonConfig(max_iterations=1, max_subspace_size=3)
    requests = tuple(
        _DavidsonLaneRequest(
            lane_id,
            observed_operator,
            1,
            config,
            periodic_davidson._initial_coefficients(basis, 1),
            observer,
        )
        for lane_id in ("left", "middle", "tail")
    )

    outcome = _DavidsonEngine(
        scheduler=_DavidsonScheduler(policy=_CompactBatchPolicy(batch_cap=2))
    ).solve(requests)

    assert not outcome.failures
    assert set(outcome.results) == {"left", "middle", "tail"}
    assert outcome.submission_groups == (
        ("left", "middle"),
        ("tail",),
        ("left", "middle"),
        ("tail",),
    )
    assert shapes == [
        (2, 1, basis.active_count),
        (2, 1, basis.active_count),
        (2, 1, basis.active_count),
        (2, 1, basis.active_count),
    ]
    work = observer.snapshot()["work_counters"]
    assert work["hpsi_calls"] == 4
    assert work["hpsi_vector_equivalents"] == 6
    assert work["davidson_hv_new_vectors"] == 3
    assert work["fft_vector_equivalents"] == 12


def test_incremental_multilane_engine_progresses_ragged_lanes_and_submits_work():
    basis, unobserved = _problem(lane_label="engine")
    observer = RuntimeObserver()
    operator = PeriodicKohnShamOperator(
        basis,
        unobserved.effective_local_potential,
        observer=observer,
    )
    nonfinite = basis._state_from_compact(mx.full((1, basis.active_count), complex(np.nan, 0.0)))
    requests = (
        _DavidsonLaneRequest(
            lane_id="one-band",
            operator=operator,
            n_bands=1,
            config=PeriodicDavidsonConfig(
                max_iterations=5,
                tolerance=0.03,
                max_subspace_size=5,
            ),
            trial=periodic_davidson._initial_coefficients(basis, 1),
            observer=observer,
        ),
        _DavidsonLaneRequest(
            lane_id="two-band",
            operator=operator,
            n_bands=2,
            config=PeriodicDavidsonConfig(
                max_iterations=5,
                tolerance=1e-10,
                max_subspace_size=4,
            ),
            trial=periodic_davidson._initial_coefficients(basis, 2),
            observer=observer,
        ),
        _DavidsonLaneRequest(
            lane_id="nonfinite",
            operator=operator,
            n_bands=1,
            config=PeriodicDavidsonConfig(max_iterations=2, max_subspace_size=3),
            trial=nonfinite,
            observer=observer,
        ),
    )

    outcome = _DavidsonEngine(
        scheduler=_DavidsonScheduler(policy=_CompactBatchPolicy(batch_cap=1))
    ).solve(requests)

    assert set(outcome.results) == {"one-band", "two-band"}
    assert set(outcome.failures) == {"nonfinite"}
    one_band = outcome.result_for("one-band")
    two_band = outcome.result_for("two-band")
    assert one_band.converged
    assert one_band.iterations == 3
    assert one_band.restart_count == 0
    assert not two_band.converged
    assert two_band.iterations == 5
    assert two_band.restart_count == 3
    assert outcome.ready_rounds == (
        ("one-band", "two-band"),
        ("one-band", "two-band"),
        ("one-band", "two-band"),
        ("one-band", "two-band"),
        ("two-band",),
        ("two-band",),
    )
    assert outcome.compatibility_groups[0] == ("one-band", "two-band")
    assert all(len(group) == 1 for group in outcome.submission_groups)
    assert len(outcome.submission_groups) == 10
    assert outcome.scheduler_calls == 6
    snapshot = observer.snapshot()
    work = snapshot["work_counters"]
    assert work["hpsi_calls"] == len(outcome.submission_groups)
    assert work["fft_submissions"] == 2 * work["hpsi_calls"]
    assert work["hpsi_vector_equivalents"] == 16
    assert work["davidson_hv_new_vectors"] == 13
    assert work["davidson_hv_reused_vectors"] == 11
    iteration_events = [
        event for event in snapshot["events"] if event["event"] == "davidson_iteration"
    ]
    assert [event["iteration"] for event in iteration_events if event["lane_id"] == "one-band"] == [
        1,
        2,
        3,
    ]
    assert [event["iteration"] for event in iteration_events if event["lane_id"] == "two-band"] == [
        1,
        2,
        3,
        4,
        5,
    ]
    assert [
        event["residual_source"] for event in iteration_events if event["lane_id"] == "one-band"
    ][-1] == "direct_operator"
    assert [
        event["residual_source"] for event in iteration_events if event["lane_id"] == "two-band"
    ][-1] == "direct_operator"


def test_incremental_multilane_engine_splits_ready_waves_at_real_batch_cap_one():
    basis, unobserved = _problem(lane_label="engine:compatible")
    observer = RuntimeObserver()
    operator = PeriodicKohnShamOperator(
        basis,
        unobserved.effective_local_potential,
        observer=observer,
    )
    config = PeriodicDavidsonConfig(
        max_iterations=2,
        tolerance=1e-10,
        max_subspace_size=3,
    )
    requests = tuple(
        _DavidsonLaneRequest(
            lane_id=lane_id,
            operator=operator,
            n_bands=1,
            config=config,
            trial=periodic_davidson._initial_coefficients(basis, 1),
            observer=observer,
        )
        for lane_id in ("left", "right")
    )

    outcome = _DavidsonEngine(
        scheduler=_DavidsonScheduler(policy=_CompactBatchPolicy(batch_cap=1))
    ).solve(requests)

    assert outcome.ready_rounds == (
        ("left", "right"),
        ("left", "right"),
        ("left", "right"),
    )
    assert outcome.compatibility_groups == (
        ("left", "right"),
        ("left", "right"),
        ("left", "right"),
    )
    assert outcome.submission_groups == (
        ("left",),
        ("right",),
        ("left",),
        ("right",),
        ("left",),
        ("right",),
    )
    assert outcome.scheduler_calls == 3
    assert not outcome.failures
    work = observer.snapshot()["work_counters"]
    assert work["hpsi_calls"] == 6
    assert work["fft_submissions"] == 12


def test_incremental_multilane_initial_projection_failure_is_lane_local(monkeypatch):
    basis, unobserved = _problem(lane_label="engine:projected-failure")
    observer = RuntimeObserver()
    operator = PeriodicKohnShamOperator(
        basis,
        unobserved.effective_local_potential,
        observer=observer,
    )
    original_project = periodic_davidson_subspace._subspace_matrix

    def injected_projection(vectors, applied):
        if int(vectors.shape[0]) == 2:
            raise RuntimeError("injected projected-state failure")
        return original_project(vectors, applied)

    monkeypatch.setattr(
        periodic_davidson_subspace,
        "_subspace_matrix",
        injected_projection,
    )
    requests = (
        _DavidsonLaneRequest(
            "healthy",
            operator,
            1,
            PeriodicDavidsonConfig(max_iterations=1, max_subspace_size=3),
            periodic_davidson._initial_coefficients(basis, 1),
            observer,
        ),
        _DavidsonLaneRequest(
            "failed",
            operator,
            2,
            PeriodicDavidsonConfig(max_iterations=1, max_subspace_size=4),
            periodic_davidson._initial_coefficients(basis, 2),
            observer,
        ),
    )

    outcome = _DavidsonEngine().solve(requests)

    assert set(outcome.results) == {"healthy"}
    assert set(outcome.failures) == {"failed"}
    with pytest.raises(RuntimeError, match="injected projected-state failure"):
        outcome.result_for("failed")
    assert observer.snapshot()["work_counters"]["hpsi_calls"] == 3


def test_incremental_failure_records_release_frames_and_raise_fresh_errors(monkeypatch):
    basis, template = _problem(lane_label="engine:detached-failure")
    healthy_operator = PeriodicKohnShamOperator(
        basis,
        template.effective_local_potential,
    )
    failed_operator = PeriodicKohnShamOperator(
        basis,
        template.effective_local_potential,
    )
    sentinel_refs: list[weakref.ReferenceType[_FailureFrameSentinel]] = []
    original_apply = PeriodicKohnShamOperator._apply_compact

    def injected_apply(self, coefficients, *, observer=None, **kwargs):
        if self is failed_operator:
            sentinel = _FailureFrameSentinel()
            sentinel_refs.append(weakref.ref(sentinel))
            frame_scratch = mx.zeros(
                (coefficients.vector_count, *basis.grid.shape),
                dtype=mx.complex64,
            )
            if frame_scratch.shape[0] != coefficients.vector_count:
                raise AssertionError("unreachable failure-frame scratch check")
            raise RuntimeError("injected detached-frame failure")
        return original_apply(self, coefficients, observer=observer, **kwargs)

    monkeypatch.setattr(
        PeriodicKohnShamOperator,
        "_apply_compact",
        injected_apply,
    )
    config = PeriodicDavidsonConfig(max_iterations=1, max_subspace_size=3)
    requests = tuple(
        _DavidsonLaneRequest(
            lane_id,
            operator,
            1,
            config,
            periodic_davidson._initial_coefficients(basis, 1),
            None,
        )
        for lane_id, operator in (
            ("healthy", healthy_operator),
            ("failed", failed_operator),
        )
    )

    outcome = _DavidsonEngine().solve(requests)
    stored = outcome.failures["failed"]
    gc.collect()

    assert set(outcome.results) == {"healthy"}
    assert outcome.result_for("healthy").iterations == 1
    assert stored.__traceback__ is None
    assert stored.__context__ is None
    assert stored.__cause__ is None
    assert len(sentinel_refs) == 1
    assert sentinel_refs[0]() is None
    with pytest.raises(RuntimeError, match="injected detached-frame failure") as first:
        outcome.result_for("failed")
    with pytest.raises(RuntimeError, match="injected detached-frame failure") as second:
        outcome.result_for("failed")
    assert first.value is not stored
    assert second.value is not stored
    assert second.value is not first.value
    assert stored.__traceback__ is None
    assert stored.__context__ is None
    assert stored.__cause__ is None


def test_nonconverged_incremental_result_keeps_public_compatibility(monkeypatch):
    basis, operator = _problem(lane_label="failure")
    application_widths: list[int] = []
    engine_lane_counts: list[int] = []
    original_apply = PeriodicKohnShamOperator._apply_compact
    original_engine_solve = _DavidsonEngine.solve

    def recording_apply(self, coefficients, *, observer=None, **kwargs):
        application_widths.append(coefficients.vector_count)
        return original_apply(self, coefficients, observer=observer, **kwargs)

    def recording_engine_solve(self, requests):
        engine_lane_counts.append(len(requests))
        return original_engine_solve(self, requests)

    monkeypatch.setattr(PeriodicKohnShamOperator, "_apply_compact", recording_apply)
    monkeypatch.setattr(_DavidsonEngine, "solve", recording_engine_solve)
    result = solve_periodic_eigenproblem(
        operator,
        n_bands=2,
        config=PeriodicDavidsonConfig(
            max_iterations=1,
            tolerance=1e-12,
            max_subspace_size=6,
        ),
    )

    coefficients = np.asarray(result.coefficients)
    assert not result.converged
    assert engine_lane_counts == [1]
    assert application_widths == [2, 2]
    assert result.eigenvalues.dtype == mx.float32
    assert result.residuals.dtype == mx.float32
    assert result._compact_coefficients.values.dtype == mx.complex64
    assert coefficients.shape == (2, *basis.grid.shape)
    assert np.count_nonzero(coefficients[:, ~np.asarray(basis.mask)]) == 0
    assert np.isfinite(np.asarray(result.eigenvalues)).all()
    assert np.isfinite(np.asarray(result.residuals)).all()


def test_choleskyqr2_reprojects_against_locked_block_and_tightens_large_subspace_tolerance():
    policy = _Complex64RankPolicy()
    assert policy.orthonormality_tolerance(96) < 2.0e-4

    rng = np.random.default_rng(314)
    dimension = 256
    locked_count = 48
    candidate_count = 16
    q_matrix, _ = np.linalg.qr(
        rng.normal(size=(dimension, locked_count + candidate_count))
        + 1j * rng.normal(size=(dimension, locked_count + candidate_count))
    )
    locked = q_matrix[:, :locked_count].T.astype(np.complex64)
    cand_basis = q_matrix[:, locked_count:].T.astype(np.complex64)
    scales = np.geomspace(5.0e-2, 4.0e-3, candidate_count).astype(np.float32)
    unitary, _ = np.linalg.qr(
        rng.normal(size=(candidate_count, candidate_count))
        + 1j * rng.normal(size=(candidate_count, candidate_count))
    )
    candidates = (unitary.astype(np.complex64) * scales[:, None]) @ cand_basis
    locked_mix = (
        rng.normal(size=(candidate_count, locked_count))
        + 1j * rng.normal(size=(candidate_count, locked_count))
    ).astype(np.complex64)
    locked_mix /= np.linalg.norm(locked_mix, axis=1, keepdims=True)
    candidates = candidates + locked_mix @ locked
    stack = mx.array(np.concatenate([locked, candidates], axis=0))
    candidate_norms = mx.sqrt(
        mx.real(
            mx.sum(
                mx.conjugate(stack[locked_count:]) * stack[locked_count:],
                axis=1,
            )
        )
    )

    result = policy._try_batched_choleskyqr(
        stack,
        candidate_norms=candidate_norms,
        locked_count=locked_count,
        required_count=locked_count + candidate_count,
        limit=locked_count + candidate_count,
    )

    assert result is not None
    overlap = np.asarray(
        result.values @ mx.conjugate(mx.transpose(result.values)),
        dtype=np.complex64,
    )
    locked_candidate_error = float(np.max(np.abs(overlap[:locked_count, locked_count:])))
    assert locked_candidate_error <= 2.0e-6
    assert policy.overlap_error(result.values) <= policy.guard_tolerance(
        locked_count + candidate_count
    )


def test_direct_validation_diagonalizes_projected_manifold_and_eliminates_offdiagonal_drift():
    basis, _operator = _problem(lane_label="direct-residual:manifold-rotation")
    dimension = basis.active_count
    vectors_np = np.zeros((3, dimension), dtype=np.complex64)
    vectors_np[0, 0] = 1.0
    vectors_np[1, 1] = 1.0
    vectors_np[2, 2] = 1.0
    vectors = basis._state_from_compact(mx.array(vectors_np))
    # Build an exact invariant 3-band semicore manifold with O(3e-6) off-diagonal
    # coupling inside span(X) and zero orthogonal leakage outside span(X).
    hamiltonian_block = np.array(
        [
            [-2.0, 3.0e-6 + 1.5e-6j, -2.0e-6],
            [3.0e-6 - 1.5e-6j, -2.0, 2.5e-6j],
            [-2.0e-6, -2.5e-6j, -1.999995],
        ],
        dtype=np.complex64,
    )
    applied_np = np.zeros((3, dimension), dtype=np.complex64)
    applied_np[:, :3] = hamiltonian_block.T
    applied = basis._state_from_compact(mx.array(applied_np), kind="hamiltonian_action")
    candidate = periodic_davidson_subspace._DavidsonRitzPair(
        eigenvalues=mx.array((-2.0, -2.0, -1.999995), dtype=mx.float32),
        vectors=vectors,
        applied=applied,
        residual_stack=mx.zeros_like(vectors.values),
        residuals=mx.zeros((3,), dtype=mx.float32),
        max_residual=0.0,
        transform=mx.eye(3, dtype=mx.float32).astype(mx.complex64),
    )

    refined = periodic_davidson_subspace._ritz_pair_with_direct_action(
        candidate,
        applied,
    )
    expected_eigenvalues = np.linalg.eigvalsh(hamiltonian_block.astype(np.complex128))

    assert refined.max_residual <= 3.0e-7
    np.testing.assert_allclose(
        np.asarray(refined.eigenvalues),
        expected_eigenvalues,
        atol=5.0e-7,
    )
    overlap = np.asarray(
        refined.vectors.values @ mx.conjugate(mx.transpose(refined.vectors.values)),
        dtype=np.complex64,
    )
    np.testing.assert_allclose(overlap, np.eye(3, dtype=np.complex64), atol=1.0e-6)
