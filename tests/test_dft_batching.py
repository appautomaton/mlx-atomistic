from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.dft import (
    GTHProjectorChannel,
    KPoint,
    KPointMesh,
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicGTHNonlocalOperator,
    PeriodicKohnShamOperator,
    PeriodicSCFConfig,
    PlaneWaveBasis,
    PseudopotentialData,
    PseudopotentialFormat,
    RealSpaceGrid,
    ReciprocalGrid,
    XCResult,
    build_time_reversal_ownership,
    reduce_kpoint_mesh_by_symmetry,
    run_periodic_scf,
)
from mlx_atomistic.dft._compact import _CompactBatch, _CompactBatchPolicy
from mlx_atomistic.dft._periodic_davidson import (
    _DavidsonEngine,
    _DavidsonLaneRequest,
    _initial_coefficients,
)
from mlx_atomistic.dft._periodic_davidson_planner import (
    _CompactBatchCapacity,
    _plan_compact_submissions,
    _stable_compact_capacity_groups,
)
from mlx_atomistic.dft._periodic_davidson_scheduler import (
    _DavidsonApplicationTicket,
    _DavidsonScheduler,
)
from mlx_atomistic.dft._periodic_davidson_subspace import _projected_eigh_batch
from mlx_atomistic.dft._periodic_density import _density_from_kpoints
from mlx_atomistic.dft._periodic_density_symmetry import _build_density_symmetry_plan
from mlx_atomistic.dft._periodic_orthonormalization import (
    _CompactOrthonormalizer,
    _Complex64RankPolicy,
    _complex_matmul_nax_tf32,
    _WaveOrthonormalizeItem,
)
from mlx_atomistic.dft._periodic_scf_engine import (
    _next_scf_eigensolver_tolerance,
    _PeriodicSCFController,
    _scf_eigensolver_tolerance,
)
from mlx_atomistic.dft._runtime_observer import RuntimeObserver
from mlx_atomistic.dft.mixing import PulayDIISMixer
from mlx_atomistic.dft.periodic_forces import periodic_scf_forces
from mlx_atomistic.dft.periodic_gth import (
    _default_projector_cache_budget_bytes,
    _GTHProjectorCache,
)
from mlx_atomistic.dft.periodic_scf import (
    PeriodicEigenResult,
    PeriodicKPointResult,
)
from mlx_atomistic.dft.runtime_state import serialize_periodic_scf_state


def _bases() -> tuple[PlaneWaveBasis, PlaneWaveBasis]:
    grid = RealSpaceGrid((8, 8, 8), (8.0, 8.0, 8.0))
    reciprocal = ReciprocalGrid.from_real_space(grid)
    return (
        PlaneWaveBasis.from_reduced_kpoint(
            grid,
            3.0,
            (0.0, 0.0, 0.0),
            reciprocal_grid=reciprocal,
            lane_label="batch:gamma",
        ),
        PlaneWaveBasis.from_reduced_kpoint(
            grid,
            3.0,
            (0.25, 0.0, 0.0),
            reciprocal_grid=reciprocal,
            lane_label="batch:shifted",
        ),
    )


def _state(
    basis: PlaneWaveBasis,
    *,
    vectors: int = 2,
    seed: int,
):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(vectors, basis.active_count)) + 1j * rng.normal(
        size=(vectors, basis.active_count)
    )
    return basis._state_from_compact(mx.array(values.astype(np.complex64)))


def _kpoint_result(
    basis: PlaneWaveBasis,
    state,
    *,
    reduced_kpoint: tuple[float, float, float],
    weight: float,
) -> PeriodicKPointResult:
    eigen = PeriodicEigenResult._from_compact(
        eigenvalues=mx.zeros((state.vector_count,), dtype=mx.float32),
        compact_coefficients=state,
        basis=basis,
        residuals=mx.zeros((state.vector_count,), dtype=mx.float32),
        orthonormality_error=0.0,
        iterations=1,
        converged=True,
        subspace_size=state.vector_count,
        restart_count=0,
    )
    return PeriodicKPointResult(
        reduced_kpoint=reduced_kpoint,
        weight=weight,
        basis=basis,
        eigen=eigen,
    )


def _hydrogen_gth() -> PseudopotentialData:
    return PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.25,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )


def _paired_scf_problem(
    *,
    batch_size: int,
) -> tuple[PeriodicDFTSystem, KPointMesh, PeriodicSCFConfig]:
    system = PeriodicDFTSystem(
        (6.0, 6.0, 6.0),
        (6, 6, 6),
        ((2.0, 3.0, 3.0), (4.0, 3.0, 3.0)),
        _hydrogen_gth(),
    )
    mesh = KPointMesh(
        [
            KPoint((-0.25, 0.0, 0.0), weight=0.25, coordinate_system="reduced"),
            KPoint((0.25, 0.0, 0.0), weight=0.25, coordinate_system="reduced"),
            KPoint((0.0, -0.25, 0.0), weight=0.25, coordinate_system="reduced"),
            KPoint((0.0, 0.25, 0.0), weight=0.25, coordinate_system="reduced"),
        ]
    )
    config = PeriodicSCFConfig(
        max_iterations=6,
        min_iterations=2,
        density_tolerance=0.2,
        energy_tolerance=0.1,
        orbital_tolerance=2e-3,
        mixing_beta=0.5,
        mixer="diis",
        davidson=PeriodicDavidsonConfig(
            max_iterations=20,
            tolerance=2e-3,
            max_subspace_size=12,
        ),
        kpoint_batch_size=batch_size,
        hpsi_shape_policy="stable",
    )
    return system, mesh, config


def test_default_batch_and_projector_cache_policy_stays_bounded():
    config = PeriodicSCFConfig()

    assert config.adaptive_eigensolver_tolerance is False
    assert config.batch_policy() == {
        "kpoint_batch_size": 8,
        "max_batch_padding_fraction": 0.25,
        "max_batch_transient_bytes": 512 * 1024 * 1024,
        "hpsi_shape_policy": "finite-buckets",
        "hpsi_lane_capacity_buckets": [1, 2, 4, 8],
        "hpsi_vector_capacity_buckets": [4, 8, 16],
    }
    assert (
        256 * 1024 * 1024
        <= _GTHProjectorCache.DEFAULT_BUDGET_BYTES
        <= 2 * 1024 * 1024 * 1024
    )
    assert _default_projector_cache_budget_bytes() == _GTHProjectorCache.DEFAULT_BUDGET_BYTES


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("adaptive_eigensolver_tolerance", 1, "must be a bool"),
        ("initial_eigensolver_tolerance", 0.0, "finite and positive"),
        ("initial_eigensolver_tolerance", float("nan"), "finite and positive"),
        ("eigensolver_tolerance_scale", False, "finite and positive"),
        ("eigensolver_tolerance_scale", float("inf"), "finite and positive"),
        ("hpsi_shape_policy", "dynamic", "must be 'stable' or 'finite-buckets'"),
    ],
)
def test_adaptive_eigensolver_controls_reject_malformed_values(field, value, message):
    with pytest.raises(ValueError, match=message):
        PeriodicSCFConfig(**{field: value})


def test_adaptive_eigensolver_tolerance_is_monotone_and_strictly_floored():
    config = PeriodicSCFConfig(
        adaptive_eigensolver_tolerance=True,
        initial_eigensolver_tolerance=1e-2,
        eigensolver_tolerance_scale=0.1,
        davidson=PeriodicDavidsonConfig(tolerance=1e-6),
    )
    history = [
        {"eigensolver_tolerance": 1e-2, "density_residual": 1.0},
        {"eigensolver_tolerance": 3.125e-3, "density_residual": 0.1},
        {"eigensolver_tolerance": 3.125e-4, "density_residual": 1e-8},
    ]

    assert _scf_eigensolver_tolerance(config, history, 32.0) == pytest.approx(1e-6)
    assert _next_scf_eigensolver_tolerance(config, 1e-4, 1.0, 32.0) == 1e-4
    assert _next_scf_eigensolver_tolerance(config, 1e-4, 0.0, 32.0) == 1e-6


def test_adaptive_eigensolver_resume_requires_an_exact_recorded_schedule():
    config = PeriodicSCFConfig(
        adaptive_eigensolver_tolerance=True,
        davidson=PeriodicDavidsonConfig(tolerance=1e-6),
    )

    with pytest.raises(ValueError, match="malformed tolerance schedule"):
        _scf_eigensolver_tolerance(config, [{"density_residual": 0.1}], 32.0)
    with pytest.raises(ValueError, match="inconsistent tolerance schedule"):
        _scf_eigensolver_tolerance(
            config,
            [{"eigensolver_tolerance": 1e-3, "density_residual": 0.1}],
            32.0,
        )


def test_adaptive_scf_records_the_tolerance_and_keeps_the_strict_final_gate():
    system, mesh, fixed = _paired_scf_problem(batch_size=2)
    config = replace(
        fixed,
        adaptive_eigensolver_tolerance=True,
        initial_eigensolver_tolerance=5e-2,
        eigensolver_tolerance_scale=0.1,
    )
    observer = RuntimeObserver(detail_events=False)

    result = run_periodic_scf(
        system,
        cutoff_hartree=2.5,
        kpoint_mesh=mesh,
        n_bands=1,
        config=config,
        observer=observer,
    )

    tolerances = [float(row["eigensolver_tolerance"]) for row in result.history]
    residual_sources = [str(row["orbital_residual_source"]) for row in result.history]
    assert tolerances[0] == 5e-2
    assert tolerances == sorted(tolerances, reverse=True)
    assert all(value >= config.davidson.tolerance for value in tolerances)
    assert residual_sources[0] == "paired_subspace"
    assert residual_sources[-1] == "direct_operator"
    assert tolerances[-1] == config.davidson.tolerance
    assert result.converged
    assert max(point.eigen.residuals.item() for point in result.kpoints) <= (
        config.orbital_tolerance
    )
    iteration_events = [
        event for event in observer.snapshot()["events"] if event["event"] == "scf_iteration"
    ]
    assert [event["eigensolver_tolerance"] for event in iteration_events[::2]] == tolerances
    assert [event["eigensolver_tolerance"] for event in iteration_events[1::2]] == tolerances


def test_direct_scf_refreshes_small_norm_drift_in_reused_orbitals(monkeypatch):
    from mlx_atomistic.dft import _periodic_scf_engine as scf_engine

    system, mesh, config = _paired_scf_problem(batch_size=2)
    initial_trial = scf_engine._initial_trial
    prepare_lane = _DavidsonEngine._prepare_lane
    refreshed_errors = []

    def trial_with_drift(basis, n_bands, previous):
        trial = initial_trial(basis, n_bands, previous)
        if previous is None:
            return trial
        # A scale error below the single-band orthogonality guard can build
        # up when each SCF iteration reuses the preceding Ritz vectors.
        values = trial.values / mx.linalg.norm(trial.values)
        return basis._state_from_compact(values * (1.0 + 3.0 * np.finfo(np.float32).eps))

    def inspect_lane(engine, request):
        progress = prepare_lane(engine, request)
        if request.rank_policy.overlap_error(request.trial.values) > 5e-7:
            refreshed_errors.append(
                request.rank_policy.overlap_error(progress.initial_vectors.values)
            )
        return progress

    monkeypatch.setattr(scf_engine, "_initial_trial", trial_with_drift)
    monkeypatch.setattr(_DavidsonEngine, "_prepare_lane", inspect_lane)
    run_periodic_scf(system, cutoff_hartree=2.5, kpoint_mesh=mesh, n_bands=1, config=config)

    assert refreshed_errors
    assert max(refreshed_errors) < 5e-7


def test_compact_hpsi_batches_ragged_lanes_with_one_fft_pair(monkeypatch):
    first, second = _bases()
    states = (_state(first, seed=10), _state(second, seed=11))
    potential = mx.full(first.grid.shape, 0.35, dtype=mx.float32)
    mx.eval(potential)
    operators = tuple(
        PeriodicKohnShamOperator._from_shared_potential(basis, potential)
        for basis in (first, second)
    )
    expected = tuple(
        operator._apply_compact(state) for operator, state in zip(operators, states, strict=True)
    )
    observer = RuntimeObserver()
    observed_operators = tuple(
        PeriodicKohnShamOperator._from_shared_potential(
            basis,
            potential,
            observer=observer,
        )
        for basis in (first, second)
    )
    assert (
        observed_operators[0]._effective_local_potential
        is observed_operators[1]._effective_local_potential
    )
    calls = {"fftn": 0, "ifftn": 0}
    original_fftn = mx.fft.fftn
    original_ifftn = mx.fft.ifftn

    def counted_fftn(*args, **kwargs):
        calls["fftn"] += 1
        return original_fftn(*args, **kwargs)

    def counted_ifftn(*args, **kwargs):
        calls["ifftn"] += 1
        return original_ifftn(*args, **kwargs)

    monkeypatch.setattr(mx.fft, "fftn", counted_fftn)
    monkeypatch.setattr(mx.fft, "ifftn", counted_ifftn)
    outcome = PeriodicKohnShamOperator._apply_compact_batch(
        observed_operators,
        states,
        observer=observer,
    )

    assert not outcome.failures
    assert outcome.batch is not None
    assert calls == {"fftn": 1, "ifftn": 1}
    for index, reference in enumerate(expected):
        np.testing.assert_allclose(
            np.asarray(outcome.action_for(index).values),
            np.asarray(reference.values),
            atol=3e-6,
        )
    retained_action = np.asarray(outcome.action_for(0).values).copy()
    states[0].values[:] = mx.zeros_like(states[0].values)
    mx.eval(states[0].values)
    np.testing.assert_array_equal(
        np.asarray(outcome.action_for(0).values),
        retained_action,
    )
    work = observer.snapshot()["work_counters"]
    assert work["hpsi_calls"] == 1
    assert work["fft_submissions"] == 2
    assert work["fft_vector_equivalents"] == 8
    assert work["padding_elements"] == abs(first.active_count - second.active_count)


def test_compact_hpsi_captures_only_requested_orbital_density():
    first, second = _bases()
    states = (
        _state(first, vectors=1, seed=110),
        _state(second, vectors=2, seed=111),
    )
    potential = mx.full(first.grid.shape, 0.35, dtype=mx.float32)
    operators = tuple(
        PeriodicKohnShamOperator._from_shared_potential(basis, potential)
        for basis in (first, second)
    )
    reference_batch = _CompactBatch.from_states(states)
    reference_orbitals = reference_batch.to_real()
    reference_density = mx.sum(
        mx.abs(reference_orbitals[0, : states[0].vector_count]) ** 2,
        axis=0,
    )

    outcome = PeriodicKohnShamOperator._apply_compact_batch(
        operators,
        states,
        capture_orbital_densities=(True, False),
    )

    assert not outcome.failures
    assert set(outcome.orbital_densities) == {0}
    np.testing.assert_allclose(
        np.asarray(outcome.orbital_density_for(0)),
        np.asarray(reference_density),
        atol=3e-6,
    )
    with pytest.raises(ValueError, match="no orbital density"):
        outcome.orbital_density_for(1)


def test_compact_hpsi_stable_capacity_masks_lane_vector_and_active_padding():
    first, second = _bases()
    states = (
        _state(first, vectors=1, seed=112),
        _state(second, vectors=2, seed=113),
    )
    potential = mx.full(first.grid.shape, 0.35, dtype=mx.float32)
    mx.eval(potential)
    operators = tuple(
        PeriodicKohnShamOperator._from_shared_potential(basis, potential)
        for basis in (first, second)
    )
    expected = tuple(
        operator._apply_compact(state) for operator, state in zip(operators, states, strict=True)
    )
    active_capacity = max(first.active_count, second.active_count)
    prepared = _CompactBatch.from_states(
        states,
        lane_capacity=3,
        vector_capacity=2,
        active_capacity=active_capacity,
    )
    observer = RuntimeObserver()

    outcome = PeriodicKohnShamOperator._apply_compact_batch(
        tuple(
            PeriodicKohnShamOperator._from_shared_potential(
                basis,
                potential,
                observer=observer,
            )
            for basis in (first, second)
        ),
        states,
        observer=observer,
        prepared_batch=prepared,
    )

    assert not outcome.failures
    assert outcome.batch is prepared
    assert prepared.values.shape == (3, 2, active_capacity)
    assert prepared.lane_count == 2
    assert prepared.lane_capacity == 3
    assert prepared.vector_counts == (1, 2)
    assert prepared.lane_padding_elements == 2 * active_capacity
    assert prepared.vector_padding_elements == active_capacity
    np.testing.assert_array_equal(
        np.asarray(prepared.values[2]),
        np.zeros((2, active_capacity), dtype=np.complex64),
    )
    for index, reference in enumerate(expected):
        observed = outcome.action_for(index)
        assert observed.values.shape == reference.values.shape
        np.testing.assert_allclose(
            np.asarray(observed.values),
            np.asarray(reference.values),
            atol=3e-6,
        )
    work = observer.snapshot()["work_counters"]
    assert work["hpsi_calls"] == 1
    assert work["hpsi_vector_equivalents"] == 3
    assert work["hpsi_submitted_vector_equivalents"] == 6
    assert work["hpsi_lane_padding_vector_equivalents"] == 2
    assert work["hpsi_vector_padding_equivalents"] == 1
    assert work["hpsi_submitted_vector_equivalents"] == (
        work["hpsi_vector_equivalents"]
        + work["hpsi_lane_padding_vector_equivalents"]
        + work["hpsi_vector_padding_equivalents"]
    )
    assert work["fft_vector_equivalents"] == 6
    memory = observer.snapshot()["memory"]
    assert memory["hpsi_fft_workspace_bytes"] == memory["fft_workspace_bytes"]
    assert memory["hpsi_peak_temporary_bytes"] == memory["peak_temporary_bytes"]


def test_compact_submission_planner_respects_byte_and_padding_bounds():
    first, second = _bases()
    repeated = PlaneWaveBasis.from_reduced_kpoint(
        first.grid,
        first.cutoff_hartree,
        (0.0, 0.0, 0.0),
        reciprocal_grid=first.reciprocal_grid,
        lane_label="batch:gamma-repeat",
    )
    equal_states = (
        _state(first, vectors=1, seed=20),
        _state(repeated, vectors=1, seed=21),
        _state(first, vectors=1, seed=22),
    )
    two_lane_budget = _CompactBatch.from_states(equal_states[:2]).estimated_transient_bytes
    byte_bounded = _plan_compact_submissions(
        equal_states,
        policy=_CompactBatchPolicy(
            batch_cap=3,
            max_padding_fraction=0.25,
            max_transient_bytes=two_lane_budget,
        ),
    )

    assert not byte_bounded.failures
    assert [submission.indices for submission in byte_bounded.submissions] == [
        (0, 1),
        (2,),
    ]

    narrow = PlaneWaveBasis.from_reduced_kpoint(
        first.grid,
        0.5,
        (0.0, 0.0, 0.0),
        reciprocal_grid=first.reciprocal_grid,
        lane_label="batch:narrow",
    )
    padding_bounded = _plan_compact_submissions(
        (_state(narrow, vectors=1, seed=23), _state(second, vectors=1, seed=24)),
        policy=_CompactBatchPolicy(batch_cap=2),
    )

    assert not padding_bounded.failures
    assert [submission.indices for submission in padding_bounded.submissions] == [
        (0,),
        (1,),
    ]


def test_candidate_planning_and_density_capture_check_bytes_without_packing(monkeypatch):
    first, second = _bases()
    bases = (first, second, first)
    states = (_state(first, seed=30), _state(second, seed=31), _state(first, vectors=3, seed=32))
    operators = tuple(
        PeriodicKohnShamOperator(
            basis,
            mx.zeros(basis.grid.shape),
            PeriodicGTHNonlocalOperator(_hydrogen_gth(), basis, ((1.0, 2.0, 3.0),)),
        )
        for basis in bases
    )
    policy = _CompactBatchPolicy(batch_cap=8, hpsi_precision="compensated")

    def estimate(indices, batch):
        return PeriodicKohnShamOperator._estimated_batch_transient_bytes(
            [operators[i] for i in indices], batch, captured_density_lanes=len(indices)
        )

    # Three logical lanes share four physical lanes and the widest vector block.
    packed = _CompactBatch.from_states(states, policy=policy, lane_capacity=4)
    fixed = _CompactBatchCapacity(4, 3, packed.bucket_size)
    complete = estimate(range(3), packed)
    dynamic = _CompactBatch.from_states(states[:2], policy=policy).estimated_transient_bytes

    def unexpected(*args, **kwargs):
        pytest.fail("planning constructed or evaluated an MLX operand")

    monkeypatch.setattr(_CompactBatch, "from_states", unexpected)
    for name in ("array", "zeros", "ones", "arange", "concatenate", "stack", "eval"):
        monkeypatch.setattr(mx, name, unexpected)

    for delta, fits in ((0, True), (-1, False)):
        limited = replace(policy, max_transient_bytes=complete + delta)
        scheduler = _DavidsonScheduler(policy=limited)
        assert scheduler.can_capture_densities(operators, states, 2) is fits
        stable = _plan_compact_submissions(
            states, policy=limited, capacity=fixed, batch_byte_estimator=estimate
        )
        assert not stable.failures
        assert [len(s.indices) for s in stable.submissions] == ([3] if fits else [2, 1])
        planned = _plan_compact_submissions(
            states[:2], policy=replace(policy, max_transient_bytes=dynamic + delta)
        )
        assert not planned.failures
        assert [len(s.indices) for s in planned.submissions] == ([2] if fits else [1, 1])

    invalid = _plan_compact_submissions(
        states[:1],
        policy=replace(policy, max_padding_fraction=0.99),
        capacity=replace(fixed, active=first.grid.size + 1),
    )
    assert "insufficient inactive padding indices" in str(invalid.failures[0])


def test_stable_capacity_groups_split_only_when_padding_bound_requires_it():
    first, second = _bases()
    nearby_states = (
        _state(first, vectors=1, seed=114),
        _state(second, vectors=1, seed=115),
    )
    nearby = _stable_compact_capacity_groups(
        nearby_states,
        range(2),
        lane_capacity=2,
        vector_capacity=1,
        max_padding_fraction=0.25,
    )

    assert len(nearby) == 1
    assert nearby[0][0] == tuple(
        sorted(range(2), key=lambda index: nearby_states[index].layout.active_count)
    )
    assert nearby[0][1].active == max(state.layout.active_count for state in nearby_states)

    narrow = PlaneWaveBasis.from_reduced_kpoint(
        first.grid,
        0.5,
        (0.0, 0.0, 0.0),
        reciprocal_grid=first.reciprocal_grid,
        lane_label="batch:stable-narrow",
    )
    wide_states = (
        _state(narrow, vectors=1, seed=116),
        _state(second, vectors=1, seed=117),
    )
    split = _stable_compact_capacity_groups(
        wide_states,
        range(2),
        lane_capacity=2,
        vector_capacity=1,
        max_padding_fraction=0.25,
    )

    assert len(split) == 2
    assert [indices for indices, _capacity in split] == [(0,), (1,)]
    assert [capacity.active for _indices, capacity in split] == [
        narrow.active_count,
        second.active_count,
    ]


def test_gth_projectors_use_one_k_batched_matrix_path_and_batch_cache_guard(
    monkeypatch,
):
    first, second = _bases()
    states = (_state(first, seed=25), _state(second, seed=26))
    pseudo = _hydrogen_gth()
    references = []
    reference_gth = []
    for basis, state in zip((first, second), states, strict=True):
        gth = PeriodicGTHNonlocalOperator(
            pseudo,
            basis,
            ((1.0, 2.0, 3.0),),
        )
        reference_gth.append(gth)
        references.append(
            PeriodicKohnShamOperator(
                basis,
                mx.full(basis.grid.shape, 0.2),
                gth,
            )._apply_compact(state)
        )

    cache = _GTHProjectorCache(byte_budget=max(first.active_count, second.active_count) * 8)
    observer = RuntimeObserver()
    potential = mx.full(first.grid.shape, 0.2)
    mx.eval(potential)
    gth_operators = tuple(
        PeriodicGTHNonlocalOperator(
            pseudo,
            basis,
            ((1.0, 2.0, 3.0),),
            cache=cache,
        )
        for basis in (first, second)
    )
    operators = tuple(
        PeriodicKohnShamOperator._from_shared_potential(
            basis,
            potential,
            gth,
            observer,
        )
        for basis, gth in zip((first, second), gth_operators, strict=True)
    )
    prepared = _CompactBatch.from_states(states)
    complete_bytes = PeriodicKohnShamOperator._estimated_batch_transient_bytes(
        operators,
        prepared,
    )
    singleton_bytes = [
        PeriodicKohnShamOperator._estimated_batch_transient_bytes(
            (operator,),
            _CompactBatch.from_states((state,)),
        )
        for operator, state in zip(operators, states, strict=True)
    ]
    bounded_bytes = max(prepared.estimated_transient_bytes, *singleton_bytes)
    assert bounded_bytes < complete_bytes
    bounded_plan = _plan_compact_submissions(
        states,
        policy=_CompactBatchPolicy(
            batch_cap=2,
            max_transient_bytes=bounded_bytes,
        ),
        batch_byte_estimator=lambda indices, batch: (
            PeriodicKohnShamOperator._estimated_batch_transient_bytes(
                [operators[index] for index in indices],
                batch,
            )
        ),
    )
    assert [submission.indices for submission in bounded_plan.submissions] == [
        (0,),
        (1,),
    ]
    rejected = PeriodicKohnShamOperator._apply_compact_batch(
        operators,
        states,
        observer=observer,
        policy=_CompactBatchPolicy(max_transient_bytes=bounded_bytes),
        prepared_batch=prepared,
    )
    assert not rejected.actions
    assert set(rejected.failures) == {0, 1}
    assert rejected.batch is None
    assert observer.snapshot()["work_counters"]["hpsi_calls"] == 0

    matmul_calls = 0
    original_matmul = mx.matmul

    def counted_matmul(*args, **kwargs):
        nonlocal matmul_calls
        matmul_calls += 1
        return original_matmul(*args, **kwargs)

    monkeypatch.setattr(mx, "matmul", counted_matmul)
    outcome = PeriodicKohnShamOperator._apply_compact_batch(
        operators,
        states,
        observer=observer,
    )

    assert not outcome.failures
    assert matmul_calls == 3
    for index, reference in enumerate(references):
        np.testing.assert_allclose(
            np.asarray(outcome.action_for(index).values),
            np.asarray(reference.values),
            atol=3e-6,
        )
    assert cache.entry_count == 1
    assert cache.current_bytes <= cache.byte_budget
    work = observer.snapshot()["work_counters"]
    assert work["projector_cache_misses"] == 2
    assert work["projector_elements_generated"] == (first.active_count + second.active_count)
    assert (
        observer.snapshot()["memory"]["projector_payload_bytes"]
        == (first.active_count + second.active_count) * 8
    )

    cache.close()
    for gth in reference_gth:
        gth.close()


def test_batched_hpsi_keeps_nonlocal_failure_lane_local():
    first, second = _bases()
    states = (_state(first, seed=30), _state(second, seed=31))

    class FailingNonlocal:
        def _apply_compact(self, coefficients, *, evaluate=True):
            raise RuntimeError("injected nonlocal lane failure")

    observer = RuntimeObserver()
    operators = (
        PeriodicKohnShamOperator(
            first,
            mx.full(first.grid.shape, 0.2),
            observer=observer,
        ),
        PeriodicKohnShamOperator(
            second,
            mx.full(second.grid.shape, 0.2),
            FailingNonlocal(),
            observer,
        ),
    )
    outcome = PeriodicKohnShamOperator._apply_compact_batch(
        operators,
        states,
        observer=observer,
    )

    assert set(outcome.actions) == {0}
    assert set(outcome.failures) == {1}
    with pytest.raises(RuntimeError, match="injected nonlocal lane failure"):
        outcome.action_for(1)
    work = observer.snapshot()["work_counters"]
    assert work["hpsi_calls"] == 1
    assert work["fft_submissions"] == 2


def test_batched_davidson_keeps_divergent_lane_restart_and_convergence_local():
    first, second = _bases()
    observer = RuntimeObserver()
    coordinates = first.grid.coordinates()
    potential = 0.3 * mx.cos(2.0 * np.pi * coordinates[..., 0] / first.grid.lengths[0])
    mx.eval(potential)
    operators = tuple(
        PeriodicKohnShamOperator._from_shared_potential(
            basis,
            potential,
            observer=observer,
        )
        for basis in (first, second)
    )
    requests = (
        _DavidsonLaneRequest(
            lane_id="fast",
            operator=operators[0],
            n_bands=1,
            config=PeriodicDavidsonConfig(
                max_iterations=4,
                tolerance=1.0,
                max_subspace_size=3,
            ),
            trial=_initial_coefficients(first, 1),
            observer=observer,
        ),
        _DavidsonLaneRequest(
            lane_id="slow",
            operator=operators[1],
            n_bands=1,
            config=PeriodicDavidsonConfig(
                max_iterations=4,
                tolerance=1e-10,
                max_subspace_size=3,
            ),
            trial=_initial_coefficients(second, 1),
            observer=observer,
        ),
    )
    outcome = _DavidsonEngine(
        scheduler=_DavidsonScheduler(policy=_CompactBatchPolicy(batch_cap=2))
    ).solve(requests)

    assert not outcome.failures
    assert outcome.result_for("fast").converged
    assert outcome.result_for("fast").iterations == 1
    assert not outcome.result_for("slow").converged
    assert outcome.result_for("slow").iterations == 4
    assert outcome.result_for("slow").restart_count > 0
    assert outcome.ready_rounds[0] == ("fast", "slow")
    assert outcome.submission_groups[:2] == (
        ("fast", "slow"),
        ("fast", "slow"),
    )
    assert all(group == ("slow",) for group in outcome.submission_groups[2:])


def test_density_batch_one_and_many_have_the_same_ordered_sum():
    first, second = _bases()
    states = (_state(first, seed=40), _state(second, seed=41))
    results = (
        _kpoint_result(
            first,
            states[0],
            reduced_kpoint=(0.0, 0.0, 0.0),
            weight=0.4,
        ),
        _kpoint_result(
            second,
            states[1],
            reduced_kpoint=(0.25, 0.0, 0.0),
            weight=0.6,
        ),
    )
    singleton_observer = RuntimeObserver()
    batched_observer = RuntimeObserver()
    cached_observer = RuntimeObserver()
    singleton = _density_from_kpoints(
        results,
        occupation=2.0,
        policy=_CompactBatchPolicy(batch_cap=1),
        observer=singleton_observer,
    )
    batched = _density_from_kpoints(
        results,
        occupation=2.0,
        policy=_CompactBatchPolicy(batch_cap=2),
        observer=batched_observer,
    )
    orbital_densities = tuple(
        mx.sum(
            mx.abs(_CompactBatch.from_states((state,)).to_real()[0, : state.vector_count]) ** 2,
            axis=0,
        ).astype(mx.float32)
        for state in states
    )
    cached = _density_from_kpoints(
        results,
        occupation=2.0,
        policy=_CompactBatchPolicy(batch_cap=2),
        observer=cached_observer,
        orbital_densities=orbital_densities,
    )
    mesh = KPointMesh(
        tuple(
            KPoint(
                result.reduced_kpoint,
                weight=result.weight,
                coordinate_system="reduced",
            )
            for result in results
        )
    )
    reduced_mesh = reduce_kpoint_mesh_by_symmetry(
        mesh,
        (((1, 0, 0), (0, 1, 0), (0, 0, 1)),),
    )
    symmetry_plan = _build_density_symmetry_plan(
        reduced_mesh,
        build_time_reversal_ownership(reduced_mesh),
        first.grid.shape,
    )
    indexed_results = tuple(
        replace(result, explicit_index=index) for index, result in enumerate(results)
    )
    symmetry_direct = _density_from_kpoints(
        indexed_results,
        occupation=2.0,
        policy=_CompactBatchPolicy(batch_cap=2),
        symmetry_plan=symmetry_plan,
    )
    symmetry_cached = _density_from_kpoints(
        indexed_results,
        occupation=2.0,
        policy=_CompactBatchPolicy(batch_cap=2),
        orbital_densities=orbital_densities,
        symmetry_plan=symmetry_plan,
    )
    resolved_results = tuple(
        replace(result, occupations=(1.0, 0.5)) for result in results
    )
    indexed_resolved_results = tuple(
        replace(result, explicit_index=index)
        for index, result in enumerate(resolved_results)
    )
    resolved = _density_from_kpoints(
        resolved_results,
        policy=_CompactBatchPolicy(batch_cap=2),
    )
    symmetry_resolved = _density_from_kpoints(
        indexed_resolved_results,
        policy=_CompactBatchPolicy(batch_cap=2),
        symmetry_plan=symmetry_plan,
    )

    np.testing.assert_allclose(np.asarray(batched), np.asarray(singleton), atol=3e-6)
    np.testing.assert_allclose(np.asarray(cached), np.asarray(batched), atol=3e-6)
    np.testing.assert_allclose(np.asarray(symmetry_direct), np.asarray(batched), atol=3e-6)
    np.testing.assert_allclose(np.asarray(symmetry_cached), np.asarray(batched), atol=3e-6)
    np.testing.assert_allclose(np.asarray(symmetry_resolved), np.asarray(resolved), atol=3e-6)
    singleton_work = singleton_observer.snapshot()["work_counters"]
    batched_work = batched_observer.snapshot()["work_counters"]
    assert singleton_work["fft_submissions"] == 2
    assert batched_work["fft_submissions"] == 1
    assert singleton_work["fft_vector_equivalents"] == 4
    assert batched_work["fft_vector_equivalents"] == 4
    cached_work = cached_observer.snapshot()["work_counters"]
    assert cached_work["fft_submissions"] == 0
    assert cached_work["fft_vector_equivalents"] == 0


@pytest.mark.parametrize(
    ("kpoints", "batch_cap", "widths"),
    [
        (("gamma",), 8, [1]),
        (("gamma", "shifted"), 8, [2]),
        # The padding limit keeps the narrow basis in its own group.
        (("narrow", "shifted"), 8, [1, 1]),
        (("gamma", "shifted"), 2, [2]),
        (("gamma", "shifted", "gamma"), 2, [2, 2]),
    ],
    ids=["one", "two", "two-groups", "full", "padded-tail"],
)
def test_density_fft_is_no_wider_than_its_states(monkeypatch, kpoints, batch_cap, widths):
    gamma, shifted = _bases()
    narrow = PlaneWaveBasis.from_reduced_kpoint(
        gamma.grid,
        0.5,
        (0.0, 0.0, 0.0),
        reciprocal_grid=gamma.reciprocal_grid,
        lane_label="batch:density-narrow",
    )
    bases = [{"gamma": gamma, "shifted": shifted, "narrow": narrow}[name] for name in kpoints]
    states = [_state(basis, seed=210 + index) for index, basis in enumerate(bases)]
    weights = (0.5, 0.3, 0.2)[: len(states)]
    results = [
        replace(
            _kpoint_result(basis, state, reduced_kpoint=(0.0, 0.0, 0.0), weight=weight),
            occupations=(1.0, 0.25),
        )
        for basis, state, weight in zip(bases, states, weights, strict=True)
    ]
    grid_size, volume = 8**3, 8.0**3
    orbital_densities = [
        np.abs(np.fft.ifftn(np.asarray(state.full_grid_fresh(), np.complex128), axes=(1, 2, 3)))
        ** 2
        * grid_size**2
        / volume
        for state in states
    ]
    expected = sum(
        weight * (bands[0] + 0.25 * bands[1])
        for weight, bands in zip(weights, orbital_densities, strict=True)
    )
    seen = []
    inverse_fft = mx.fft.ifftn

    def spy(values, *args, **kwargs):
        seen.append(values.shape[0])
        return inverse_fft(values, *args, **kwargs)

    monkeypatch.setattr(mx.fft, "ifftn", spy)
    policy = _CompactBatchPolicy(batch_cap=batch_cap)
    observer = RuntimeObserver()
    density = _density_from_kpoints(results, policy=policy, observer=observer)

    assert seen == widths
    np.testing.assert_allclose(np.asarray(density), expected, atol=2.0e-6, rtol=0.0)

    needed = observer.snapshot()["memory"]["peak_temporary_bytes"]
    exact = replace(policy, max_transient_bytes=needed)
    short = replace(policy, max_transient_bytes=needed - 1)
    np.testing.assert_array_equal(
        np.asarray(_density_from_kpoints(results, policy=exact)), np.asarray(density)
    )
    with pytest.raises(ValueError, match="transient byte budget"):
        _density_from_kpoints(results, policy=short)
    if max(widths) < batch_cap:
        with pytest.raises(ValueError, match="transient byte budget"):
            _CompactBatch.from_states(states[-1:], policy=exact, lane_capacity=batch_cap)

    def unexpected(*args, **kwargs):
        raise AssertionError("a fit check must not pack or evaluate a batch")

    # The SCF chooses its route from the same limit, without building the batch.
    with monkeypatch.context() as patch:
        patch.setattr(_CompactBatch, "from_states", unexpected)
        for name in ("zeros", "stack", "eval"):
            patch.setattr(mx, name, unexpected)
        for limited, fits in ((exact, True), (short, False)):
            setup = SimpleNamespace(
                compact_policy=limited, band_count=2, density_symmetry_plan=None
            )
            controller = SimpleNamespace(setup=setup)
            assert _PeriodicSCFController._separate_density_fits(controller, states) is fits

    monkeypatch.setattr(_CompactBatch, "from_states", unexpected)
    captured_observer = RuntimeObserver()
    captured = _density_from_kpoints(
        results,
        occupation=1.0,
        policy=policy,
        observer=captured_observer,
        orbital_densities=[mx.array(bands.sum(axis=0), mx.float32) for bands in orbital_densities],
    )
    np.testing.assert_allclose(
        np.asarray(captured),
        sum(
            weight * bands.sum(axis=0)
            for weight, bands in zip(weights, orbital_densities, strict=True)
        ),
        atol=2.0e-6,
        rtol=0.0,
    )
    captured_peak = captured_observer.snapshot()["memory"]["peak_temporary_bytes"]
    assert captured_peak == (max(widths) + 1) * grid_size * 4


def test_pulay_diis_only_moves_the_small_gram_matrix_to_numpy(monkeypatch):
    current = mx.full((8, 8, 8), 0.2, dtype=mx.float32)
    first_target = current + 0.01
    second_target = current + 0.02
    mixer = PulayDIISMixer(beta=0.4)
    array_type = type(current)
    original_asarray = np.asarray

    def guarded_asarray(value, *args, **kwargs):
        if isinstance(value, array_type) and int(value.size) > mixer.history_size**2:
            raise AssertionError("DIIS copied a full density grid to NumPy")
        return original_asarray(value, *args, **kwargs)

    monkeypatch.setattr(np, "asarray", guarded_asarray)
    first = mixer.mix(current, first_target)
    second = mixer.mix(first, second_target)
    mx.eval(second)
    monkeypatch.undo()

    assert all(isinstance(values, array_type) for values in mixer._densities)
    assert all(isinstance(values, array_type) for values in mixer._residuals)
    assert np.isfinite(np.asarray(second)).all()


def test_pulay_diis_restarts_when_coefficients_exceed_float32(monkeypatch):
    mixer = PulayDIISMixer(beta=0.4)
    current = mx.full((4, 4, 4), 0.2, dtype=mx.float32)
    first_target = current + 0.01
    first = mixer.mix(current, first_target)
    second_target = first + 0.02
    expected = (0.6 * first + 0.4 * second_target).astype(mx.float32)

    monkeypatch.setattr(
        np.linalg,
        "solve",
        lambda matrix, rhs: np.array([1e300, -1e300, 0.0]),
    )
    second = mixer.mix(first, second_target)

    np.testing.assert_allclose(np.asarray(second), np.asarray(expected), atol=1e-7)
    assert mixer.metadata()["stored"] == 1
    assert mixer.metadata()["last_coefficients"] == [1.0]


def test_pulay_diis_restarts_when_combination_has_no_positive_mass(monkeypatch):
    mixer = PulayDIISMixer(beta=0.4)
    high = mx.full((4, 4, 4), 10.0, dtype=mx.float32)
    low = mx.full((4, 4, 4), 1.0, dtype=mx.float32)
    mixer.mix(high, high)

    monkeypatch.setattr(
        np.linalg,
        "solve",
        lambda matrix, rhs: np.array([-1.0, 2.0, 0.0]),
    )
    mixed = mixer.mix(low, low)

    np.testing.assert_array_equal(np.asarray(mixed), np.asarray(low))
    assert mixer.metadata()["stored"] == 1
    assert mixer.metadata()["last_coefficients"] == [1.0]


def test_pulay_diis_restarts_when_combination_has_mixed_signs(monkeypatch):
    mixer = PulayDIISMixer(beta=0.4)
    first = mx.array([10.0, 1.0], dtype=mx.float32)
    second = mx.array([1.0, 10.0], dtype=mx.float32)
    mixer.mix(first, first)

    monkeypatch.setattr(
        np.linalg,
        "solve",
        lambda matrix, rhs: np.array([2.0, -1.0, 0.0]),
    )
    mixed = mixer.mix(second, second)

    np.testing.assert_array_equal(np.asarray(mixed), np.asarray(second))
    assert mixer.metadata()["stored"] == 1
    assert mixer.metadata()["last_coefficients"] == [1.0]


def test_pulay_diis_restarts_when_finite_coefficients_overflow_product(monkeypatch):
    mixer = PulayDIISMixer(beta=0.4)
    maximum = np.finfo(np.float32).max
    high = mx.array([float(maximum)], dtype=mx.float32)
    low = mx.array([1.0], dtype=mx.float32)
    mixer.mix(high, high)

    monkeypatch.setattr(
        np.linalg,
        "solve",
        lambda matrix, rhs: np.array([2.0, -1.0, 0.0]),
    )
    mixed = mixer.mix(low, low)

    np.testing.assert_array_equal(np.asarray(mixed), np.asarray(low))
    assert mixer.metadata()["stored"] == 1
    assert mixer.metadata()["last_coefficients"] == [1.0]


def test_pulay_diis_scales_regularization_for_tiny_near_converged_gram_entries():
    mixer = PulayDIISMixer(beta=0.5, regularization=1.0e-10)
    base = np.full((8, 8, 8), 1.0e-3, dtype=np.float32)
    pattern = np.linspace(-1.0, 1.0, base.size, dtype=np.float32).reshape(base.shape)
    pattern /= float(np.linalg.norm(pattern))
    # Choose residual norms so diag(gram) is ~1e-11, well below 1e-10.
    first_residual = 3.0e-6 * pattern
    second_residual = 1.5e-6 * pattern
    first_current = mx.array(base)
    first_target = mx.array(base + first_residual)
    second_current = mx.array(base + 0.5 * first_residual)
    second_target = mx.array(base + 0.5 * first_residual + second_residual)

    mixer.mix(first_current, first_target)
    mixed = mixer.mix(second_current, second_target)
    mx.eval(mixed)

    # Optimal DIIS combination of r1 and r2 = 0.5 * r1 satisfies c1 + 0.5 * c2 = 0
    # and c1 + c2 = 1, giving c1 = -1 and c2 = 2.
    np.testing.assert_allclose(
        mixer.metadata()["last_coefficients"],
        [-1.0, 2.0],
        atol=1.0e-3,
    )
    assert np.all(np.isfinite(np.asarray(mixed)))


def test_periodic_scf_rejects_nonfinite_xc_before_hpsi():
    system, mesh, config = _paired_scf_problem(batch_size=2)
    observer = RuntimeObserver(synchronize=mx.synchronize)

    class NonFiniteXC:
        name = "non-finite-test-xc"

        def evaluate(self, density, grid=None, *, density_floor=1e-12):
            del density_floor
            assert grid is not None
            return XCResult(
                name=self.name,
                energy_density=mx.zeros_like(density),
                potential=mx.full(grid.shape, float("nan")),
                total_energy=mx.array(0.0),
            )

    with pytest.raises(
        ValueError,
        match="SCF exchange-correlation result is non-finite",
    ):
        run_periodic_scf(
            system,
            cutoff_hartree=2.5,
            kpoint_mesh=mesh,
            n_bands=1,
            config=config,
            xc_functional=NonFiniteXC(),
            observer=observer,
        )

    snapshot = observer.snapshot()
    assert snapshot["work_counters"]["hpsi_calls"] == 0
    assert not any(event["event"] == "kpoint_batch" for event in snapshot["events"])


def test_representative_scf_k_batch_one_and_many_match_trajectory_and_events():
    singleton_problem = _paired_scf_problem(batch_size=1)
    batched_problem = _paired_scf_problem(batch_size=2)
    singleton_observer = RuntimeObserver(synchronize=mx.synchronize)
    batched_observer = RuntimeObserver(synchronize=mx.synchronize)
    singleton = run_periodic_scf(
        singleton_problem[0],
        cutoff_hartree=2.5,
        kpoint_mesh=singleton_problem[1],
        n_bands=1,
        config=singleton_problem[2],
        observer=singleton_observer,
    )
    batched = run_periodic_scf(
        batched_problem[0],
        cutoff_hartree=2.5,
        kpoint_mesh=batched_problem[1],
        n_bands=1,
        config=batched_problem[2],
        observer=batched_observer,
    )

    assert len(singleton.owned_kpoints) == len(batched.owned_kpoints) == 2
    assert singleton.iterations == batched.iterations
    # Batch-one vs batch-many total energy differs only by float32 summation order;
    # add a relative band on top of the absolute floor so it is not backend-fragile.
    assert singleton.total_energy == pytest.approx(batched.total_energy, rel=1e-5, abs=5e-5)
    assert singleton.electron_count == pytest.approx(
        batched.electron_count,
        abs=5e-6,
    )
    np.testing.assert_allclose(
        np.asarray(singleton.density),
        np.asarray(batched.density),
        atol=5e-5,
    )
    for left, right in zip(singleton.history, batched.history, strict=True):
        assert left["total_energy_hartree"] == pytest.approx(
            right["total_energy_hartree"],
            abs=5e-5,
        )
        assert left["density_residual"] == pytest.approx(
            right["density_residual"],
            abs=5e-5,
        )
        assert left["electron_count"] == pytest.approx(
            right["electron_count"],
            abs=5e-6,
        )
    for singleton_kpoint, batched_kpoint in zip(
        singleton.owned_kpoints,
        batched.owned_kpoints,
        strict=True,
    ):
        np.testing.assert_allclose(
            np.asarray(singleton_kpoint.eigen.eigenvalues),
            np.asarray(batched_kpoint.eigen.eigenvalues),
            atol=5e-5,
        )
    assert batched.batch_policy == {
        "kpoint_batch_size": 2,
        "max_batch_padding_fraction": 0.25,
        "max_batch_transient_bytes": 512 * 1024 * 1024,
        "hpsi_shape_policy": "stable",
        "hpsi_lane_capacity_buckets": [1, 2, 4, 8],
        "hpsi_vector_capacity_buckets": [4, 8, 16],
    }
    assert batched.to_dict()["batch_policy"] == batched.batch_policy
    metadata = json.loads(serialize_periodic_scf_state(batched)["metadata.json"])
    assert metadata["batch_policy"] == batched.batch_policy
    events = [
        event for event in batched_observer.snapshot()["events"] if event["event"] == "kpoint_batch"
    ]
    assert events
    assert [event["status"] for event in events].count("started") == [
        event["status"] for event in events
    ].count("completed")
    assert any(event["batch_size"] == 2 for event in events)
    assert {purpose for event in events for purpose in event["purposes"]} == {
        "initial",
        "correction",
        "direct_validation",
    }
    assert all(len(event["purposes"]) == event["batch_size"] for event in events)
    assert all("padding_elements" in event for event in events)
    assert all(
        event["estimated_transient_bytes"] >= event["compact_batch_transient_bytes"]
        for event in events
    )
    assert all(
        event["estimated_transient_bytes"] <= event["batch_policy"]["max_batch_transient_bytes"]
        for event in events
    )
    singleton_work = singleton_observer.snapshot()["work_counters"]
    batched_work = batched_observer.snapshot()["work_counters"]
    assert batched_work["hpsi_calls"] < singleton_work["hpsi_calls"]
    assert batched_work["hpsi_vector_equivalents"] == singleton_work["hpsi_vector_equivalents"]
    assert batched_work["fft_submissions"] < singleton_work["fft_submissions"]
    assert batched_work["fft_vector_equivalents"] == (2 * batched_work["hpsi_vector_equivalents"])


def test_finite_hpsi_buckets_preserve_small_scf_trajectory():
    stable_system, stable_mesh, stable_config = _paired_scf_problem(batch_size=2)
    finite_system, finite_mesh, finite_config = _paired_scf_problem(batch_size=2)
    stable_observer = RuntimeObserver(synchronize=mx.synchronize)
    finite_observer = RuntimeObserver(synchronize=mx.synchronize)

    stable = run_periodic_scf(
        stable_system,
        cutoff_hartree=2.5,
        kpoint_mesh=stable_mesh,
        n_bands=1,
        config=stable_config,
        observer=stable_observer,
    )
    finite = run_periodic_scf(
        finite_system,
        cutoff_hartree=2.5,
        kpoint_mesh=finite_mesh,
        n_bands=1,
        config=replace(finite_config, hpsi_shape_policy="finite-buckets"),
        observer=finite_observer,
    )

    assert stable.iterations == finite.iterations
    assert stable.total_energy == pytest.approx(finite.total_energy, abs=5e-5)
    assert stable.electron_count == pytest.approx(finite.electron_count, abs=5e-6)
    np.testing.assert_allclose(
        np.asarray(stable.density),
        np.asarray(finite.density),
        atol=5e-5,
    )
    for left, right in zip(stable.owned_kpoints, finite.owned_kpoints, strict=True):
        np.testing.assert_allclose(
            np.asarray(left.eigen.eigenvalues),
            np.asarray(right.eigen.eigenvalues),
            atol=5e-5,
        )
    assert finite.batch_policy["hpsi_shape_policy"] == "finite-buckets"
    assert finite_observer.snapshot()["hpsi_shapes"]


def test_representative_k_batch_failure_event_identifies_only_failed_lane(
    monkeypatch,
):
    system, mesh, config = _paired_scf_problem(batch_size=2)
    observer = RuntimeObserver(synchronize=mx.synchronize)
    original_batch_apply = PeriodicGTHNonlocalOperator._apply_compact_batch

    def injected_batch_apply(operators, coefficients, *, batch, evaluate=True):
        if len(operators) > 1:
            raise RuntimeError("injected collective GTH evaluation failure")
        if operators[0].basis.kpoint_cartesian[1] < -1e-8:
            raise RuntimeError("injected representative projector failure")
        return original_batch_apply(
            operators,
            coefficients,
            batch=batch,
            evaluate=evaluate,
        )

    monkeypatch.setattr(
        PeriodicGTHNonlocalOperator,
        "_apply_compact_batch",
        staticmethod(injected_batch_apply),
    )
    with pytest.raises(
        RuntimeError,
        match="injected representative projector failure",
    ):
        run_periodic_scf(
            system,
            cutoff_hartree=2.5,
            kpoint_mesh=mesh,
            n_bands=1,
            config=config,
            observer=observer,
        )

    events = observer.snapshot()["events"]
    completed = [
        event
        for event in events
        if event["event"] == "kpoint_batch"
        and event["status"] == "completed"
        and event.get("failed_explicit_indices")
    ]
    assert completed
    assert completed[0]["batch_size"] == 2
    assert completed[0]["failed_explicit_indices"] == [2]
    failure_events = [event for event in events if event["event"] == "failure"]
    assert len(failure_events) == 1
    assert failure_events[0]["failed_explicit_indices"] == [2]


@pytest.mark.parametrize(
    ("lane_count", "expected_capacity"),
    [(1, 1), (2, 2), (3, 4), (4, 4), (5, 8)],
)
def test_scheduler_bind_clamps_lane_capacity_below_batch_cap(
    lane_count: int,
    expected_capacity: int,
):
    from mlx_atomistic.dft._periodic_davidson_context import _FixedHamiltonianToken

    basis, _second = _bases()
    operator = PeriodicKohnShamOperator(basis, mx.zeros(basis.grid.shape))
    config = PeriodicDavidsonConfig(max_iterations=1, max_subspace_size=4)
    policy = _Complex64RankPolicy()
    token = _FixedHamiltonianToken.create(operator, config, 1, policy)
    tickets = tuple(
        _DavidsonApplicationTicket(
            lane_id=f"lane-{index}",
            operator=operator,
            config=config,
            n_bands=1,
            rank_policy=policy,
            token=token,
            vectors=_initial_coefficients(basis, 1),
            observer=None,
        )
        for index in range(lane_count)
    )
    scheduler = _DavidsonScheduler(
        policy=_CompactBatchPolicy(batch_cap=8, shape_policy="stable")
    )
    scheduler.bind(tickets)

    capacities = {
        scheduler._capacity_by_lane[ticket.lane_id].lanes for ticket in tickets
    }
    assert capacities == {expected_capacity}


def test_parallel_projected_eigh_batch_matches_serial_to_zero_ulp():
    rng = np.random.default_rng(2026)
    matrices_np = []
    matrices_mx = []
    for _ in range(16):
        raw = rng.normal(size=(24, 24)) + 1j * rng.normal(size=(24, 24))
        hermitian = (0.5 * (raw + raw.conj().T)).astype(np.complex64)
        matrices_np.append(hermitian.astype(np.complex128))
        matrices_mx.append(mx.array(hermitian))

    batched = _projected_eigh_batch(matrices_mx)

    assert len(batched) == len(matrices_np)
    for (vals_mx, vecs_mx), matrix_f64 in zip(batched, matrices_np, strict=True):
        ref_vals, ref_vecs = np.linalg.eigh(matrix_f64)
        np.testing.assert_array_equal(
            np.asarray(vals_mx),
            ref_vals.astype(np.float32),
        )
        np.testing.assert_array_equal(
            np.asarray(vecs_mx),
            ref_vecs.astype(np.complex64),
        )


def test_compact_orthonormalizer_collective_wave_handles_ragged_and_fallback_lanes():
    policy = _Complex64RankPolicy()
    orthonormalizer = _CompactOrthonormalizer(policy)
    rng = np.random.default_rng(77)

    items = []
    for lane_index, (locked_n, cand_n, dim) in enumerate(
        [(4, 4, 64), (6, 3, 71), (3, 5, 59)]
    ):
        q_mat, _ = np.linalg.qr(
            rng.normal(size=(dim, locked_n)) + 1j * rng.normal(size=(dim, locked_n))
        )
        locked = mx.array(q_mat.T.astype(np.complex64))
        raw = mx.array(
            (
                rng.normal(size=(cand_n, dim)) + 1j * rng.normal(size=(cand_n, dim))
            ).astype(np.complex64)
        )
        items.append(
            _WaveOrthonormalizeItem(
                lane_id=f"healthy-{lane_index}",
                locked_values=locked,
                raw_candidates=raw,
                limit=locked_n + cand_n,
                single_pass_tolerance=policy.guard_tolerance(locked_n + cand_n)
                if lane_index == 0
                else None,
            )
        )

    # Add one rank-deficient lane to exercise per-lane fallback isolation.
    locked_def = mx.array(np.eye(2, 16, dtype=np.complex64))
    raw_def = np.zeros((2, 16), dtype=np.complex64)
    raw_def[0, 0] = 1.0
    raw_def[0, 2] = 1.0e-8
    raw_def[1, 3] = 1.0
    items.append(
        _WaveOrthonormalizeItem(
            lane_id="deficient",
            locked_values=locked_def,
            raw_candidates=mx.array(raw_def),
            limit=4,
            single_pass_tolerance=None,
        )
    )

    accepted, failures = orthonormalizer.orthonormalize_append_wave(items)

    assert not failures
    assert set(accepted) == {"healthy-0", "healthy-1", "healthy-2", "deficient"}
    for item in items[:3]:
        combined = mx.concatenate([item.locked_values, accepted[item.lane_id]], axis=0)
        assert accepted[item.lane_id].shape[0] == item.raw_candidates.shape[0]
        assert policy.overlap_error(combined) <= policy.orthonormality_tolerance(
            int(combined.shape[0])
        )
    assert accepted["deficient"].shape == (1, 16)
    combined_def = mx.concatenate([locked_def, accepted["deficient"]], axis=0)
    assert policy.overlap_error(combined_def) <= policy.orthonormality_tolerance(3)


def test_nax_tf32_hybrid_choleskyqr2_achieves_tight_orthonormality_on_64_vectors():
    policy = _Complex64RankPolicy()
    rng = np.random.default_rng(1234)
    m = 64
    n_pw = 512
    raw = (
        rng.normal(size=(m, n_pw)) + 1j * rng.normal(size=(m, n_pw))
    ).astype(np.complex64)
    a = mx.array(raw)
    b = mx.conjugate(mx.transpose(a))
    nax_gram = _complex_matmul_nax_tf32(a, b)
    ref_gram = a @ b
    mx.eval(nax_gram, ref_gram)
    is_cpu = mx.default_device().type == mx.DeviceType.cpu
    np.testing.assert_allclose(
        np.asarray(nax_gram),
        np.asarray(ref_gram),
        rtol=5.0e-5 if is_cpu else 3.0e-2,
        atol=5.0e-4 if is_cpu else 1.5,
    )

    # Induce moderate conditioning so Pass 1 NAX TF32 must be healed by 24-bit Pass 2.
    scales = np.geomspace(1.0, 0.05, m).astype(np.float32)
    conditioned = mx.array((raw * scales[:, None]).astype(np.complex64))
    norms = mx.sqrt(
        mx.real(mx.sum(mx.conjugate(conditioned) * conditioned, axis=1))
    )
    result = policy._try_batched_choleskyqr(
        conditioned,
        candidate_norms=norms,
        locked_count=0,
        required_count=m,
        limit=m,
        single_pass_tolerance=1.0e-2,
        locked_is_certified=True,
        force_nax_pass1=True,
    )

    assert result is not None
    assert result.values.shape == (m, n_pw)
    error = policy.overlap_error(result.values)
    assert error < 5.0e-6


def test_scf_retains_projector_cache_for_forces_without_regeneration(monkeypatch):
    system, mesh, config = _paired_scf_problem(batch_size=2)
    result = run_periodic_scf(
        system,
        cutoff_hartree=2.5,
        kpoint_mesh=mesh,
        n_bands=1,
        config=config,
    )
    assert result.converged
    retained_cache = getattr(result, "_retained_projector_cache", None)
    assert isinstance(retained_cache, _GTHProjectorCache)
    assert retained_cache.entry_count > 0

    generate_calls = 0
    original_generate = PeriodicGTHNonlocalOperator._generate_flattened_projectors

    def counted_generate(self, vectors):
        nonlocal generate_calls
        generate_calls += 1
        return original_generate(self, vectors)

    monkeypatch.setattr(
        PeriodicGTHNonlocalOperator,
        "_generate_flattened_projectors",
        counted_generate,
    )
    cached_forces = periodic_scf_forces(system, result)
    assert generate_calls == 0

    # Keeping the result for an equation-of-state sweep need not pin projectors.
    before = result.to_dict()
    assert replace(result)._retained_projector_cache is None
    result.release_runtime_caches()
    result.release_runtime_caches()
    assert result.to_dict() == before
    assert retained_cache.current_bytes == 0 and retained_cache._closed
    assert result._retained_projector_cache is None
    assert result._retained_nonlocal_operators is None
    uncached_forces = periodic_scf_forces(system, result)
    assert generate_calls > 0
    np.testing.assert_allclose(
        np.asarray(cached_forces.forces),
        np.asarray(uncached_forces.forces),
        atol=1.0e-6,
    )


def test_compensated_hpsi_policy_is_explicit_and_budgeted():
    system, mesh, config = _paired_scf_problem(batch_size=2)
    with pytest.raises(ValueError, match="hpsi_precision"):
        replace(config, hpsi_precision="unknown")
    accurate = replace(config, hpsi_precision="compensated")
    assert "hpsi_precision" not in config.batch_policy()
    assert accurate.batch_policy()["hpsi_precision"] == "compensated"
    with mx.stream(mx.cpu), pytest.raises(RuntimeError, match="requires Metal"):
        run_periodic_scf(system, cutoff_hartree=2.5, kpoint_mesh=mesh, config=accurate)
    first, _ = _bases()
    state = _state(first, seed=14)
    op = PeriodicKohnShamOperator(first, mx.ones(first.grid.shape))
    standard = _CompactBatch.from_states((state,))
    limit = op._estimated_batch_transient_bytes((op,), standard)
    policy = replace(accurate._compact_batch_policy(), max_transient_bytes=limit)
    with pytest.raises(ValueError, match="transient byte budget"):
        op._apply_compact(state, policy=policy, prepared_batch=standard)


@pytest.mark.gpu
def test_public_compensated_hpsi_hydrogen_scf_matches_cpu_and_restores_fft(monkeypatch):
    if not mx.metal.is_available():
        pytest.skip("Metal unavailable")
    with mx.stream(mx.cpu):
        system, mesh, config = _paired_scf_problem(batch_size=2)
        reference = run_periodic_scf(
            system, cutoff_hartree=2.5, kpoint_mesh=mesh, n_bands=1, config=config
        )
    assert reference.converged
    monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "gpu")
    with mx.stream(mx.gpu):
        system, mesh, config = _paired_scf_problem(batch_size=2)
        for mode in ("compensated", "standard"):
            seen = []
            observer = RuntimeObserver(callback=lambda row, seen=seen: seen.append(row["event"]))
            result = run_periodic_scf(
                system,
                cutoff_hartree=2.5,
                kpoint_mesh=mesh,
                n_bands=1,
                config=replace(config, hpsi_precision=mode),
                observer=observer,
            )
            assert result.converged
            work = observer.snapshot()["work_counters"]
            assert work["hpsi_calls"] > 0
            assert seen.count("compensated_hpsi") == (
                work["hpsi_calls"] if mode == "compensated" else 0
            )
            assert result.total_energy == pytest.approx(reference.total_energy, abs=2e-5, rel=0)
            np.testing.assert_allclose(result.density, reference.density, atol=2e-5, rtol=0)
