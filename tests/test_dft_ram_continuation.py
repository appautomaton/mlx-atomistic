from __future__ import annotations

import builtins
import os
import pickle
import weakref
from copy import deepcopy
from dataclasses import replace
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic._session import model_contracts as session_model_contracts
from mlx_atomistic.dft import (
    GammaCenteredGrid,
    GTHProjectorChannel,
    KPoint,
    KPointMesh,
    LDAExchangeCorrelation,
    PeriodicCollinearSpinConfig,
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicFermiDiracSmearing,
    PeriodicKohnShamOperator,
    PeriodicSCFAdmissionError,
    PeriodicSCFConfig,
    PeriodicSCFContinuation,
    ProductionPBEExchangeCorrelation,
    ProductionSpinPBEExchangeCorrelation,
    PseudopotentialData,
    PseudopotentialFormat,
    evaluate_periodic_phonon_sample,
    optimize_periodic_cell,
    optimize_periodic_geometry,
    periodic_scf_calculation_contract,
    periodic_scf_forces,
    periodic_upf,
    plan_periodic_phonon_displacements,
    publish_periodic_scf_checkpoint,
    run_periodic_scf,
    run_periodic_scf_checkpointed,
)
from mlx_atomistic.dft import _periodic_artifact_contracts as artifact_contracts
from mlx_atomistic.dft import _periodic_checkpoint_codec as checkpoint_codec
from mlx_atomistic.dft import _periodic_checkpoint_runner as checkpoint_runner
from mlx_atomistic.dft import _periodic_resume as periodic_resume
from mlx_atomistic.dft import _periodic_scf_engine as scf_engine
from mlx_atomistic.dft import _periodic_state as periodic_state
from mlx_atomistic.dft import periodic_scf as periodic_scf_module
from mlx_atomistic.dft._periodic_scf_engine import _run_periodic_scf_controlled
from mlx_atomistic.dft._runtime_observer import RuntimeObserver
from mlx_atomistic.dft.grids import RealSpaceGrid
from mlx_atomistic.dft.kpoints import (
    cubic_reciprocal_symmetry_operations,
    reduce_kpoint_mesh_by_symmetry,
)
from mlx_atomistic.dft.mixing import LinearMixer
from mlx_atomistic.dft.xc import _float64_grid_integral
from tests.test_dft_upf_nlcc_scf import (
    _asymmetric_triclinic_case,
    _build_smooth_upf,
    _spin_nlcc_mixed_fixture,
    _spin_nlcc_scf_config,
    _tight_scf_config,
)


def _problem():
    pseudo = PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.25,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )
    system = PeriodicDFTSystem(
        (8.0, 8.0, 8.0),
        (10, 10, 10),
        ((2.5, 4.0, 4.0), (5.5, 4.0, 4.0)),
        pseudo,
    )
    mesh = KPointMesh(
        (
            KPoint((-0.125, 0.0, 0.0), weight=0.5, coordinate_system="reduced"),
            KPoint((0.125, 0.0, 0.0), weight=0.5, coordinate_system="reduced"),
        )
    )
    config = PeriodicSCFConfig(
        max_iterations=4,
        min_iterations=4,
        density_tolerance=1e-12,
        energy_tolerance=1e-12,
        orbital_tolerance=5e-3,
        mixing_beta=0.5,
        davidson=PeriodicDavidsonConfig(max_iterations=10, tolerance=5e-3, max_subspace_size=10),
    )
    return {
        "system": system,
        "cutoff_hartree": 4.0,
        "kpoint_mesh": mesh,
        "config": config,
    }


def _unexpected(*_args, **_kwargs):
    pytest.fail("called an excluded runtime path")


@pytest.fixture
def forbid_persistence(monkeypatch):
    path_open = Path.open

    def telemetry_only(path, mode="r", *args, **kwargs):
        # Linux reports RAM and process identity through read-only kernel files.
        counter = (
            str(path) in {"/proc/meminfo", "/proc/self/cgroup", "/proc/self/mountinfo"}
            or (path.match("/proc/*/stat") and path.parent.name.isdecimal())
            or (
                path.is_relative_to("/sys/fs/cgroup")
                and path.name in {"memory.max", "memory.current"}
            )
        )
        if not counter or mode not in {"r", "rt", "rb"} or ".." in path.parts:
            pytest.fail(f"unexpected {mode!r} access to {path}")
        return path_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", telemetry_only)
    for module, name in (
        (builtins, "open"),
        (os, "open"),
        (checkpoint_codec, "_publish_checkpoint_state"),
        (checkpoint_codec, "load_periodic_scf_checkpoint"),
        (checkpoint_codec, "_load_checkpoint_state"),
        (checkpoint_codec, "_npy_bytes"),
        (np, "save"),
        (np, "load"),
    ):
        monkeypatch.setattr(module, name, _unexpected)


@pytest.mark.usefixtures("forbid_persistence")
@pytest.mark.parametrize("spin", [False, True])
def test_split_periodic_scf_matches_uninterrupted(spin):
    problem = _problem()
    config = problem["config"]
    if spin:
        config = replace(
            config,
            mixer="linear",
            spin=PeriodicCollinearSpinConfig(magnetization=0.4),
            smearing=PeriodicFermiDiracSmearing(width_hartree=0.1),
        )
        problem["n_bands"] = 2
    else:
        config = replace(
            config,
            adaptive_eigensolver_tolerance=True,
            initial_eigensolver_tolerance=5e-2,
        )
    problem["config"] = config

    assert mx.default_device().type == mx.DeviceType.cpu
    baseline = run_periodic_scf(**problem)
    split = run_periodic_scf(**problem, pause_after_iteration=2)
    first = split.continuation
    assert isinstance(first, PeriodicSCFContinuation)
    assert first.completed_iteration == split.iterations == 2
    assert split.status == split.numerical_status == "paused"
    assert split.timing_admission_status == "ineligible_paused"
    assert split._checkpoint_state is None
    assert "continuation" not in split.to_dict()

    # Mutating public diagnostics must leave the owned snapshot intact.
    split.density[...] = 0
    split.history[-1]["total_energy_hartree"] = 0.0
    events: list[dict[str, object]] = []
    next_split = run_periodic_scf(
        **problem,
        continue_from=first,
        pause_after_iteration=3,
        observer=RuntimeObserver(callback=events.append),
    )
    second = next_split.continuation
    assert isinstance(second, PeriodicSCFContinuation)
    assert second.completed_iteration == next_split.iterations == 3
    assert first.calculation_fingerprint == second.calculation_fingerprint
    assert next_split.lineage == (first.provenance_id,)
    assert [
        event["iteration"]
        for event in events
        if event["event"] == "scf_iteration" and event["status"] == "started"
    ] == [3]
    assert all(event["event"] != "persistence" for event in events)

    resumed = run_periodic_scf(**problem, continue_from=second)
    assert resumed.continuation is None
    assert resumed.lineage == (first.provenance_id, second.provenance_id)
    assert resumed.timing_admission_status == "ineligible_resumed_state"
    assert resumed.resume_integrity_status == "validated"
    assert resumed.status == baseline.status
    assert resumed.iterations == baseline.iterations == 4
    assert resumed.time_reversal_ownership == baseline.time_reversal_ownership
    assert resumed.time_reversal_ownership.owned_indices == (0,)
    assert resumed.total_energy == pytest.approx(baseline.total_energy, abs=2e-6, rel=0.0)
    np.testing.assert_allclose(resumed.density, baseline.density, atol=2e-6, rtol=0.0)
    for resumed_row, baseline_row in zip(resumed.history, baseline.history, strict=True):
        for key, expected in baseline_row.items():
            if isinstance(expected, float):
                assert resumed_row[key] == pytest.approx(expected, abs=2e-6, rel=0.0), key
            else:
                assert resumed_row[key] == expected, key

    if spin:
        assert resumed.integrated_magnetization == pytest.approx(0.4, abs=2e-6)
        for channel, expected in zip(resumed.spin_channels, baseline.spin_channels, strict=True):
            np.testing.assert_allclose(channel.density, expected.density, atol=2e-6, rtol=0.0)
            _assert_kpoint_values(channel.kpoints, expected.kpoints)
    else:
        _assert_kpoint_values(resumed.kpoints, baseline.kpoints)


def _assert_kpoint_values(points, expected_points):
    for point, expected in zip(points, expected_points, strict=True):
        np.testing.assert_allclose(point.eigen.eigenvalues, expected.eigen.eigenvalues, atol=2e-6)
        np.testing.assert_allclose(point.occupations, expected.occupations, atol=2e-6)


@pytest.mark.usefixtures("forbid_persistence")
def test_adaptive_continuation_replays_warm_start_cap_across_pauses():
    problem = _problem()
    seed = run_periodic_scf(**problem, pause_after_iteration=1)
    guesses = dict(
        initial_density=seed.density,
        initial_coefficients=seed.continuation_coefficients,
    )
    problem["config"] = replace(
        problem["config"],
        adaptive_eigensolver_tolerance=True,
        initial_eigensolver_tolerance=np.float32(1e-2),
        davidson=replace(problem["config"].davidson, tolerance=np.float32(1e-5)),
    )
    uninterrupted = run_periodic_scf(**problem, **guesses)
    first = run_periodic_scf(**problem, **guesses, pause_after_iteration=1)
    assert first.history[0]["eigensolver_tolerance"] == 1e-4
    second = run_periodic_scf(**problem, continue_from=first.continuation, pause_after_iteration=2)
    assert second.continuation is not None
    resumed = run_periodic_scf(**problem, continue_from=second.continuation)
    assert resumed.iterations == uninterrupted.iterations
    for a, b in zip(resumed.history, uninterrupted.history, strict=True):
        assert a["eigensolver_tolerance"] == pytest.approx(b["eigensolver_tolerance"], rel=1e-6)
    assert resumed.total_energy == pytest.approx(uninterrupted.total_energy, abs=2e-6, rel=0.0)
    np.testing.assert_allclose(resumed.density, uninterrupted.density, atol=2e-6, rtol=0.0)


@pytest.mark.usefixtures("forbid_persistence")
def test_incompatible_requests_fail_before_solver(monkeypatch):
    problem = _problem()
    result = run_periodic_scf(**problem, pause_after_iteration=1)
    handle = result.continuation
    monkeypatch.setattr(periodic_scf_module, "_run_periodic_scf_controlled", _unexpected)

    for change in (
        {"cutoff_hartree": 4.1},
        {"config": replace(problem["config"], max_iterations=5)},
        {"config": replace(problem["config"], mixing_beta=0.4)},
        {"kpoint_mesh": KPointMesh.gamma()},
        {"system": problem["system"].with_positions(((2.6, 4.0, 4.0), (5.5, 4.0, 4.0)))},
    ):
        with pytest.raises(ValueError, match="calculation identity"):
            run_periodic_scf(**(problem | change), continue_from=handle)
    with pytest.raises(ValueError, match="fresh initial guesses"):
        run_periodic_scf(**problem, continue_from=handle, initial_density=result.density)
    with pytest.raises(ValueError, match="fresh initial guesses"):
        run_periodic_scf(**problem, continue_from=handle, initial_coefficients=())
    with pytest.raises(ValueError, match="follow the continued iteration"):
        run_periodic_scf(**problem, continue_from=handle, pause_after_iteration=1)
    with pytest.raises(TypeError, match="PeriodicSCFContinuation handle"):
        run_periodic_scf(**problem, continue_from="checkpoint-path")
    for invalid_iteration in (0, True, 4):
        with pytest.raises(ValueError, match="before the SCF iteration limit"):
            run_periodic_scf(**problem, pause_after_iteration=invalid_iteration)
    with pytest.raises(ValueError, match="requires a pause"):
        run_periodic_scf(**problem, continuation_max_array_bytes=10)
    with pytest.raises(TypeError, match="process-local"):
        pickle.dumps(handle)
    with pytest.raises(TypeError, match="returned by paused runs"):
        PeriodicSCFContinuation()
    with pytest.raises(ValueError, match="not eligible"):
        publish_periodic_scf_checkpoint("unused", result, **problem, execution_context={})
    monkeypatch.setattr(periodic_state, "getpid", lambda: os.getpid() + 1)
    with pytest.raises(ValueError, match="originating process"):
        run_periodic_scf(**problem, continue_from=handle)


@pytest.mark.usefixtures("forbid_persistence")
def test_pause_checks_array_limit_before_copy(monkeypatch):
    problem = _problem()
    sample = run_periodic_scf(**problem, pause_after_iteration=1)
    # One charge grid, one DIIS density and residual, and one compact owner.
    (owner,) = sample.owned_kpoints
    required = 3 * sample.density.nbytes + 8 * owner.basis.active_count
    within_limit = run_periodic_scf(
        **problem,
        pause_after_iteration=1,
        continuation_max_array_bytes=required,
    )
    assert within_limit.continuation is not None

    monkeypatch.setattr(periodic_resume, "_owned_device_copy", _unexpected)
    with pytest.raises(MemoryError, match=f"requires {required} array bytes"):
        run_periodic_scf(
            **problem,
            pause_after_iteration=1,
            continuation_max_array_bytes=required - 1,
        )


@pytest.mark.usefixtures("forbid_persistence")
@pytest.mark.parametrize("requested_iteration", [2, 3])
def test_convergence_takes_precedence_over_pause(monkeypatch, requested_iteration):
    problem = _problem()
    problem["config"] = replace(
        problem["config"],
        min_iterations=2,
        density_tolerance=1.0,
        energy_tolerance=1.0,
    )
    monkeypatch.setattr(periodic_resume, "_continuation_state_from_boundary", _unexpected)
    result = run_periodic_scf(**problem, pause_after_iteration=requested_iteration)
    assert result.status == "converged"
    assert result.converged
    assert result.iterations == 2
    assert result.timing_admission_status == "fresh"
    assert result.continuation is None


@pytest.mark.usefixtures("forbid_persistence")
def test_checkpoint_boundary_still_calls_explicit_publisher():
    events: list[dict[str, object]] = []
    published = []

    def publish(state):
        assert events[-1]["event"] == "persistence"
        assert events[-1]["status"] == "started"
        published.append(state)
        return True

    result = _run_periodic_scf_controlled(
        **_problem(),
        checkpoint_iteration=1,
        checkpoint_callback=publish,
        observer=RuntimeObserver(callback=events.append),
    )
    assert result.status == "checkpointed"
    assert result.continuation is None
    assert len(published) == 1
    assert result._checkpoint_state is published[0]
    assert [event["status"] for event in events if event["event"] == "persistence"] == [
        "started",
        "completed",
    ]


def _refuse_pressure(patch, *, after: int) -> None:
    """Check at every boundary and refuse the existing grant after one iteration."""
    ticks = count(step=2)
    checks = count(1)
    reserve = _admission.admit

    def admit(*, additional_bytes, refresh=False):
        if not refresh:
            return reserve(additional_bytes=additional_bytes)
        assert additional_bytes == 0
        if next(checks) == after:
            raise MemoryError("elevated pressure")

    patch.setattr(scf_engine, "monotonic", lambda: float(next(ticks)))
    patch.setattr(_admission, "admit", admit)


def _boundary_arrays(state):
    return (
        state.density,
        *(state.spin_densities or ()),
        *(values for _, values in (*state.owned_coefficients, *state.down_owned_coefficients)),
        *state.mixer_state.densities,
        *state.mixer_state.residuals,
    )


def _assert_same_boundary(moved, copied):
    """Compare every array and record that the next iteration reads."""
    for name in ("completed_iteration", "previous_energy", "history", "owned_lanes", "ownership"):
        assert getattr(moved, name) == getattr(copied, name), name
    assert moved.mixer_state.last_coefficients == copied.mixer_state.last_coefficients
    for a, b in zip(_boundary_arrays(moved), _boundary_arrays(copied), strict=True):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)


@pytest.mark.usefixtures("forbid_persistence")
@pytest.mark.parametrize("mixer", ["diis", "linear", "spin_diis"])
def test_pressure_refusal_moves_the_last_iteration_into_a_continuation(monkeypatch, mixer):
    problem = _problem()
    if mixer != "diis":
        smeared = mixer == "linear"  # The paired mixer needs fixed occupations.
        problem["n_bands"] = 2
        problem["config"] = replace(
            problem["config"],
            mixer=mixer,
            spin=PeriodicCollinearSpinConfig(magnetization=0.4 if smeared else 2.0),
            smearing=PeriodicFermiDiracSmearing(width_hartree=0.1) if smeared else None,
        )
    baseline = run_periodic_scf(**problem)
    paused = run_periodic_scf(**problem, pause_after_iteration=2).continuation
    events: list[dict[str, object]] = []
    controllers = []
    capture = scf_engine._PeriodicSCFController._capture_boundary

    def capture_boundary(controller, iteration, **options):
        controllers.append(weakref.ref(controller))
        state = capture(controller, iteration, **options)
        # The stopped solver hands over its own arrays. Pressure is the wrong time to copy.
        live = controller.progress
        channels = live.final_spin_owned_results or (live.final_owned_results, ())
        mixer = controller.setup.mixer
        held = [
            live.density,
            *(live.spin_densities or ()),
            *(point.eigen._compact_coefficients.values for points in channels for point in points),
            *getattr(mixer, "_densities", ()),
            *getattr(mixer, "_residuals", ()),
        ]
        assert all(a is b for a, b in zip(_boundary_arrays(state), held, strict=True))
        return state

    with monkeypatch.context() as patch:
        _refuse_pressure(patch, after=2)
        patch.setattr(scf_engine._PeriodicSCFController, "_capture_boundary", capture_boundary)
        with pytest.raises(
            PeriodicSCFAdmissionError, match="after iteration 2.*elevated pressure"
        ) as caught:
            run_periodic_scf(**problem, observer=RuntimeObserver(callback=events.append))
    error = caught.value
    handle = error.continuation
    assert isinstance(handle, PeriodicSCFContinuation)
    assert error.completed_iteration == handle.completed_iteration == 2
    _assert_same_boundary(handle._state, paused._state)
    iterations = [e["iteration"] for e in events if e["event"] == "scf_iteration"]
    assert iterations == [1, 1, 2, 2]
    assert events[-1]["event"] == "failure" and events[-1]["resume_eligible"]
    # A saved error must not keep the potentials, projectors and subspaces alive.
    assert [controller() for controller in controllers] == [None]
    reported = pickle.loads(pickle.dumps(error))
    assert type(reported) is PeriodicSCFAdmissionError and str(reported) == str(error)
    assert reported.completed_iteration == 2 and reported.continuation is None

    for _ in range(2):  # Continuing must leave the handle reusable.
        resumed = run_periodic_scf(**problem, continue_from=handle)
        assert resumed.lineage == (handle.provenance_id,)
        assert resumed.status == baseline.status and resumed.iterations == baseline.iterations
        assert resumed.total_energy == pytest.approx(baseline.total_energy, abs=2e-6, rel=0.0)
        np.testing.assert_allclose(resumed.density, baseline.density, atol=2e-6, rtol=0.0)
        for channel, expected in zip(resumed.spin_channels, baseline.spin_channels, strict=True):
            np.testing.assert_allclose(channel.density, expected.density, atol=2e-6, rtol=0.0)
            _assert_kpoint_values(channel.kpoints, expected.kpoints)
        _assert_kpoint_values(resumed.kpoints, baseline.kpoints)


@pytest.mark.usefixtures("forbid_persistence")
def test_pressure_can_stop_a_continued_run_again(monkeypatch):
    problem = _problem()
    baseline = run_periodic_scf(**problem)
    first = run_periodic_scf(**problem, pause_after_iteration=1).continuation
    with monkeypatch.context() as patch:
        _refuse_pressure(patch, after=1)
        with pytest.raises(PeriodicSCFAdmissionError) as caught:
            run_periodic_scf(**problem, continue_from=first)
    second = caught.value.continuation
    assert second.completed_iteration == 2
    resumed = run_periodic_scf(**problem, continue_from=second)
    assert resumed.lineage == (first.provenance_id, second.provenance_id)
    np.testing.assert_allclose(resumed.density, baseline.density, atol=2e-6, rtol=0.0)


@pytest.mark.usefixtures("forbid_persistence")
def test_pressure_refusal_reports_routes_that_cannot_continue(monkeypatch):
    problem = _problem()
    for options, reason in (
        ({"xc_functional": LDAExchangeCorrelation()}, "No continuation.*production PBE"),
        (
            {"pause_after_iteration": 3, "continuation_max_array_bytes": 1},
            "No continuation.*1-byte limit",
        ),
    ):
        with monkeypatch.context() as patch:
            _refuse_pressure(patch, after=1)
            with pytest.raises(PeriodicSCFAdmissionError, match=reason) as caught:
                run_periodic_scf(**problem, **options)
        assert caught.value.completed_iteration == 1
        assert caught.value.continuation is None

    # A refusal before the requested boundary never publishes an earlier checkpoint.
    _refuse_pressure(monkeypatch, after=1)
    with pytest.raises(PeriodicSCFAdmissionError, match="elevated pressure") as caught:
        _run_periodic_scf_controlled(
            **problem, checkpoint_iteration=3, checkpoint_callback=_unexpected
        )
    assert caught.value.continuation is None


@pytest.mark.usefixtures("forbid_persistence")
@pytest.mark.parametrize("changed", [False, True])
def test_pressure_handle_is_bound_to_the_inputs_at_entry(nlcc_ram_case, monkeypatch, changed):
    source = nlcc_ram_case["mixed_sys"]
    pseudos = deepcopy(source.pseudopotentials)
    system = PeriodicDFTSystem(
        source.grid.cell,
        source.grid.shape,
        source.positions,
        electron_count=source.electron_count,
        pseudopotentials=pseudos,
    )
    problem = nlcc_ram_case["call_kwargs"] | {"system": system}

    def callback(event):
        # The solver has built its potentials by now and would not notice.
        if changed and event["event"] == "setup" and event["status"] == "completed":
            pseudos[0].local_grid.values[...] *= 1.001

    with monkeypatch.context() as patch:
        _refuse_pressure(patch, after=1)
        with pytest.raises(PeriodicSCFAdmissionError, match="elevated pressure") as caught:
            run_periodic_scf(**problem, observer=RuntimeObserver(callback=callback))
    if changed:
        assert caught.value.continuation is None
        assert "identity changed during the run" in str(caught.value)
    else:
        assert caught.value.continuation is not None
        resumed = run_periodic_scf(**problem, continue_from=caught.value.continuation)
        assert resumed.converged


@pytest.mark.usefixtures("forbid_persistence")
def test_inputs_without_an_identity_still_run_and_report_pressure(monkeypatch):
    problem = _problem()
    source = problem["system"]
    pseudo = replace(source.pseudopotentials[0], gth_rloc=np.float32(0.25))
    # JSON rejects the NumPy scalar. The solver treats it as the same number.
    scalar = problem | {
        "system": PeriodicDFTSystem(
            source.grid.cell, source.grid.shape, source.positions, pseudo
        )
    }
    with pytest.raises(TypeError, match="not JSON serializable"):
        artifact_contracts._calculation_fingerprint(periodic_scf_calculation_contract(**scalar))
    expected = run_periodic_scf(**problem)
    result = run_periodic_scf(**scalar)
    assert result.total_energy == expected.total_energy
    np.testing.assert_array_equal(result.density, expected.density)

    _refuse_pressure(monkeypatch, after=1)
    with pytest.raises(
        PeriodicSCFAdmissionError, match="elevated pressure.*no resumable identity.*TypeError"
    ) as caught:
        run_periodic_scf(**scalar)
    assert caught.value.completed_iteration == 1 and caught.value.continuation is None


@pytest.mark.usefixtures("forbid_persistence")
def test_failing_observer_cannot_hide_pressure_or_keep_the_solver(monkeypatch):
    problem = _problem()
    controllers, alive = [], []
    broken = ValueError("display went away")
    start = scf_engine._PeriodicSCFController.run

    def run(controller):
        controllers.append(weakref.ref(controller))
        return start(controller)

    def callback(event):
        if event["event"] == "failure":
            alive.extend(controller() for controller in controllers)
            raise broken

    _refuse_pressure(monkeypatch, after=1)
    monkeypatch.setattr(scf_engine._PeriodicSCFController, "run", run)
    with pytest.raises(PeriodicSCFAdmissionError, match="elevated pressure") as caught:
        run_periodic_scf(**problem, observer=RuntimeObserver(callback=callback))
    assert caught.value.continuation.completed_iteration == 1
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    assert caught.value.__notes__ == ["The runtime observer raised ValueError: display went away"]
    # Both exceptions are still held here. Neither may reach the solver frames.
    assert broken.__traceback__ is not None
    assert len(controllers) == 1 and alive == [None] and controllers[0]() is None


def _boundary_density(first: float, second: float) -> mx.array:
    values = np.zeros((2, 2, 2), dtype=np.float32)
    values[0, 0, 0] = np.float32(first)
    values[0, 0, 1] = np.float32(second)
    array = mx.array(values, dtype=mx.float32)
    mx.eval(array)
    return array


def _exercise_restore_boundary_decisions(monkeypatch, *, expected_device: mx.DeviceType) -> None:
    """Assert exact SCF-consistent charge and spin-moment boundary decisions."""

    grid = RealSpaceGrid((2, 2, 2), (2.0, 2.0, 2.0))
    assert grid.dv == 1.0
    assert mx.default_device().type == expected_device

    # 1. Total density boundary: 32 + 1680 * 2^-24 exceeds 1e-4 and must be
    #    rejected, while 4 + 1677 * 2^-24 is within 1e-4 and must be accepted.
    from mlx_atomistic.dft import xc as xc_module

    def forbid_host_fallback(*args, **kwargs):
        pytest.fail("restore density reduction unexpectedly fell back to host NumPy")

    no_host_np = SimpleNamespace(isfinite=np.isfinite, asarray=forbid_host_fallback)
    invalid_total = _boundary_density(32.0, 1680.0 * 2.0**-24)
    assert abs(_float64_grid_integral(invalid_total, grid.dv) - 32.0) > 1.0e-4
    with monkeypatch.context() as scoped:
        scoped.setattr(xc_module, "np", no_host_np)
        with pytest.raises(ValueError, match="misnormalized"):
            periodic_resume._restore_density(
                SimpleNamespace(density=invalid_total),
                grid=grid,
                electron_count=32.0,
            )

        valid_total = _boundary_density(4.0, 1677.0 * 2.0**-24)
        assert abs(_float64_grid_integral(valid_total, grid.dv) - 4.0) < 1.0e-4
        restored = periodic_resume._restore_density(
            SimpleNamespace(density=valid_total),
            grid=grid,
            electron_count=4.0,
        )
    assert restored.shape == grid.shape and restored.dtype == mx.float32
    np.testing.assert_array_equal(np.asarray(restored), np.asarray(valid_total))

    # Negative density fails before running grid reduction.
    negative_total = _boundary_density(4.0, -1.0e-3)
    with monkeypatch.context() as scoped:
        scoped.setattr(periodic_resume, "_float64_grid_integral", forbid_host_fallback)
        with pytest.raises(ValueError, match="misnormalized"):
            periodic_resume._restore_density(
                SimpleNamespace(density=negative_total),
                grid=grid,
                electron_count=4.0,
            )

    # 2. Spin-moment boundary: total charge passes in both cases, while up - down
    #    crosses 1e-4 only under high-precision channel integration and subtraction.
    for first, second, total_target, should_accept in (
        (32.0, 1680.0 * 2.0**-24, 64.0001, False),
        (4.0, 1677.0 * 2.0**-24, 8.0001, True),
    ):
        up = _boundary_density(first, second)
        down = _boundary_density(first, 0.0)
        total = up + down
        mx.eval(total)
        mag_mixer = LinearMixer(beta=0.5)
        state = SimpleNamespace(
            density=total,
            spin_densities=(up, down),
            magnetization_mixer_state=mag_mixer._checkpoint_state(),
        )
        with monkeypatch.context() as scoped:
            scoped.setattr(xc_module, "np", no_host_np)
            scoped.setattr(
                periodic_resume,
                "_restore_continuation_state",
                lambda *_a, total=total, **_kw: (total, {}, 0.0, [], {}),
            )
            scoped.setattr(
                periodic_resume,
                "_restore_down_owner_states",
                lambda *_a, **_kw: {},
            )
            call_kwargs = dict(
                up_bases=(),
                down_bases=(),
                ownership=None,
                band_count=1,
                grid=grid,
                electron_count=total_target,
                expected_magnetization=0.0,
                mixer=LinearMixer(beta=0.5),
                magnetization_mixer=mag_mixer,
            )
            if should_accept:
                res_dens, _states, (res_up, res_down), *_rest = (
                    periodic_resume._restore_spin_continuation_state(state, **call_kwargs)
                )
                np.testing.assert_array_equal(np.asarray(res_dens), np.asarray(total))
                np.testing.assert_array_equal(np.asarray(res_up), np.asarray(up))
                np.testing.assert_array_equal(np.asarray(res_down), np.asarray(down))
            else:
                with pytest.raises(ValueError, match="charge or moment"):
                    periodic_resume._restore_spin_continuation_state(state, **call_kwargs)


@pytest.mark.usefixtures("forbid_persistence")
def test_restore_density_and_spin_moment_match_scf_reduction_precision_cpu(monkeypatch):
    _exercise_restore_boundary_decisions(monkeypatch, expected_device=mx.DeviceType.cpu)


@pytest.mark.gpu
def test_restore_density_and_spin_moment_match_scf_reduction_precision_metal(monkeypatch):
    if not mx.metal.is_available():
        pytest.skip("Metal backend unavailable")
    monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "gpu")
    previous_device = mx.default_device()
    try:
        mx.set_default_device(mx.gpu)
        mx.reset_peak_memory()
        _exercise_restore_boundary_decisions(monkeypatch, expected_device=mx.DeviceType.gpu)

        # Public split vs uninterrupted SCF on real Metal using the exact same tolerance.
        problem = _problem()
        baseline = run_periodic_scf(**problem)
        paused = run_periodic_scf(**problem, pause_after_iteration=2)
        assert paused.continuation is not None
        resumed = run_periodic_scf(**problem, continue_from=paused.continuation)
        assert mx.default_device().type == mx.DeviceType.gpu
        assert mx.get_peak_memory() > 0
        assert resumed.iterations == baseline.iterations == 4
        assert resumed.total_energy == pytest.approx(baseline.total_energy, abs=2e-6, rel=0.0)
        np.testing.assert_allclose(resumed.density, baseline.density, atol=2e-6, rtol=0.0)
    finally:
        mx.set_default_device(previous_device)


@pytest.fixture(scope="module")
def nlcc_ram_case(tmp_path_factory):
    """Build one mixed NLCC + plain UPF fixture and a CPU paused handle."""

    root = tmp_path_factory.mktemp("nlcc_ram")
    base_sys, p_nlcc = _asymmetric_triclinic_case(
        root, nlcc_amplitude=0.25, grid_shape=(12, 12, 12), name="ram_nlcc.upf"
    )
    p_plain = _build_smooth_upf(root / "ram_plain.upf", nlcc_amplitude=None)
    p_changed_val = _build_smooth_upf(
        root / "ram_nlcc_val.upf", nlcc_amplitude=0.33, element=p_nlcc.element
    )
    p_us = _build_smooth_upf(
        root / "ram_nlcc_us.upf",
        nlcc_amplitude=0.25,
        is_ultrasoft="T",
        pseudo_type="US",
    )
    assert p_nlcc.core_charge_grid is not None
    assert p_nlcc.local_grid is not None
    assert p_nlcc.core_charge_grid.integration_weights is not None
    mutated_weights = np.array(p_nlcc.core_charge_grid.integration_weights, dtype=np.float64)
    mutated_weights[10] *= 1.01
    p_changed_wt = replace(
        p_nlcc,
        local_grid=replace(p_nlcc.local_grid, integration_weights=mutated_weights),
        core_charge_grid=replace(p_nlcc.core_charge_grid, integration_weights=mutated_weights),
        nonlocal_projectors=tuple(
            replace(
                proj,
                radial_grid=(
                    None
                    if proj.radial_grid is None
                    else replace(proj.radial_grid, integration_weights=mutated_weights)
                ),
            )
            for proj in p_nlcc.nonlocal_projectors
        ),
    )
    assert p_changed_wt.periodic_upf_nlcc_compatible is True

    mixed_sys = PeriodicDFTSystem(
        base_sys.grid.cell,
        base_sys.grid.shape,
        base_sys.positions,
        pseudopotentials=(p_nlcc, p_plain),
    )
    plain_sys = PeriodicDFTSystem(
        base_sys.grid.cell,
        base_sys.grid.shape,
        base_sys.positions,
        pseudopotentials=(p_plain, p_plain),
    )
    call_kwargs = {
        "system": mixed_sys,
        "cutoff_hartree": 5.0,
        "kpoint_mesh": GammaCenteredGrid((1, 1, 1)),
        "config": _tight_scf_config(),
    }
    previous_device = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        paused = run_periodic_scf(**call_kwargs, pause_after_iteration=1)
    finally:
        mx.set_default_device(previous_device)
    assert paused.continuation is not None
    return {
        "mixed_sys": mixed_sys,
        "plain_sys": plain_sys,
        "p_nlcc": p_nlcc,
        "p_plain": p_plain,
        "p_changed_val": p_changed_val,
        "p_changed_wt": p_changed_wt,
        "p_us": p_us,
        "call_kwargs": call_kwargs,
        "paused": paused,
    }


@pytest.mark.usefixtures("forbid_persistence")
def test_nlcc_mixed_ram_continuation_parity(nlcc_ram_case, monkeypatch):
    """Verify mixed NLCC pause/continue parity, single setup core build, and force reuse."""

    assert mx.default_device().type == mx.DeviceType.cpu
    mixed_sys = nlcc_ram_case["mixed_sys"]
    call_kwargs = nlcc_ram_case["call_kwargs"]

    baseline = run_periodic_scf(**call_kwargs)
    assert baseline.converged and baseline.iterations >= 4
    forces_base = periodic_scf_forces(mixed_sys, baseline)

    events: list[str] = []
    orig_density_build = periodic_upf._upf_core_charge_density_grid_impl
    orig_radial = periodic_upf._upf_core_charge_radial_transform

    def _record_event(event: dict[str, object]) -> None:
        if event["event"] == "scf_iteration" and event["status"] == "started":
            events.append(f"iter:{event['iteration']}")

    def _spy_density(*args, **kwargs):
        events.append("core_build")
        return orig_density_build(*args, **kwargs)

    def _spy_radial(*args, **kwargs):
        events.append("core_radial")
        return orig_radial(*args, **kwargs)

    monkeypatch.setattr(periodic_upf, "_upf_core_charge_density_grid_impl", _spy_density)
    monkeypatch.setattr(periodic_upf, "_upf_core_charge_radial_transform", _spy_radial)

    split = run_periodic_scf(
        **call_kwargs,
        pause_after_iteration=2,
        observer=RuntimeObserver(callback=_record_event),
    )
    handle = split.continuation
    assert isinstance(handle, PeriodicSCFContinuation)
    assert split.status == split.numerical_status == "paused"
    assert split.iterations == handle.completed_iteration == 2
    first_iter_idx = events.index("iter:1")
    assert events[:first_iter_idx].count("core_build") == 1
    assert events[:first_iter_idx].count("core_radial") == 1
    assert "core_build" not in events[first_iter_idx:]
    assert "core_radial" not in events[first_iter_idx:]

    # Core charge never enters saved valence density or DIIS mixer history.
    saved_state = handle._state
    for stored_rho in (saved_state.density, *saved_state.mixer_state.densities):
        assert _float64_grid_integral(stored_rho, mixed_sys.grid.dv) == pytest.approx(
            mixed_sys.electron_count, abs=1.0e-4
        )

    split.density[...] = 0
    split.history[-1]["total_energy_hartree"] = 0.0
    events.clear()
    resumed = run_periodic_scf(
        **call_kwargs,
        continue_from=handle,
        observer=RuntimeObserver(callback=_record_event),
    )
    assert resumed.converged and resumed.continuation is None
    assert resumed.lineage == (handle.provenance_id,)
    assert resumed.iterations == baseline.iterations
    first_resumed_idx = events.index("iter:3")
    assert [int(e.split(":")[1]) for e in events if e.startswith("iter:")][0] == 3
    assert events[:first_resumed_idx].count("core_build") == 1
    assert events[:first_resumed_idx].count("core_radial") == 1
    assert "core_build" not in events[first_resumed_idx:]
    assert "core_radial" not in events[first_resumed_idx:]

    assert resumed.total_energy == pytest.approx(baseline.total_energy, abs=2.0e-6, rel=0.0)
    assert resumed.density_residual == pytest.approx(baseline.density_residual, abs=2.0e-6, rel=0.0)
    assert resumed.electron_count == pytest.approx(mixed_sys.electron_count, abs=1.0e-4)
    np.testing.assert_allclose(resumed.density, baseline.density, atol=2.0e-6, rtol=0.0)
    for row_r, row_b in zip(resumed.history, baseline.history, strict=True):
        for key, expected in row_b.items():
            if isinstance(expected, float):
                assert row_r[key] == pytest.approx(expected, abs=2.0e-6, rel=0.0), key
            else:
                assert row_r[key] == expected, key

    events.clear()
    monkeypatch.setattr(periodic_scf_module, "run_periodic_scf", _unexpected)
    forces_resumed = periodic_scf_forces(mixed_sys, resumed)
    assert "core_build" not in events
    assert forces_resumed.nlcc is not None
    np.testing.assert_allclose(
        np.asarray(forces_resumed.forces, dtype=np.float64),
        np.asarray(forces_base.forces, dtype=np.float64),
        atol=2.0e-5,
        rtol=0.0,
    )
    assert float(np.max(np.abs(np.asarray(forces_resumed.nlcc)[0]))) > 1.0e-3
    np.testing.assert_array_equal(
        np.asarray(forces_resumed.nlcc)[1], np.zeros(3, dtype=np.float32)
    )


@pytest.mark.usefixtures("forbid_persistence")
def test_nlcc_mixed_ram_continuation_budget_and_identity(nlcc_ram_case, monkeypatch):
    """Verify non-NLCC contract invariance, byte ceiling, NLCC identity, and tamper refusal."""

    assert mx.default_device().type == mx.DeviceType.cpu
    mixed_sys = nlcc_ram_case["mixed_sys"]
    plain_sys = nlcc_ram_case["plain_sys"]
    p_plain = nlcc_ram_case["p_plain"]
    call_kwargs = nlcc_ram_case["call_kwargs"]
    paused = nlcc_ram_case["paused"]
    handle = paused.continuation

    # Existing non-NLCC contracts and fingerprints stay byte-identical.
    for kwargs in (_problem(), call_kwargs | {"system": plain_sys}):
        c_pub = periodic_scf_calculation_contract(**kwargs)
        c_ram = artifact_contracts._periodic_scf_calculation_contract(
            **kwargs, allow_in_process_nlcc=True
        )
        assert c_ram == c_pub
        assert artifact_contracts._calculation_fingerprint(
            c_ram
        ) == artifact_contracts._calculation_fingerprint(c_pub)

    # Byte ceiling rejects before copying continuation arrays.
    (owner,) = paused.owned_kpoints
    required_bytes = (
        paused.density.nbytes
        + sum(arr.nbytes for arr in handle._state.mixer_state.densities)
        + sum(arr.nbytes for arr in handle._state.mixer_state.residuals)
        + 8 * owner.eigen.eigenvalues.size * owner.basis.active_count
    )
    with monkeypatch.context() as scoped:
        scoped.setattr(periodic_resume, "_owned_device_copy", _unexpected)
        with pytest.raises(MemoryError, match=f"requires {required_bytes} array bytes"):
            run_periodic_scf(
                **call_kwargs,
                pause_after_iteration=1,
                continuation_max_array_bytes=required_bytes - 1,
            )

    # Core-value, integration-weight, and physical-input changes reject before solver entry.
    def _with_first_pseudo(pseudo):
        return PeriodicDFTSystem(
            mixed_sys.grid.cell,
            mixed_sys.grid.shape,
            mixed_sys.positions,
            pseudopotentials=(pseudo, p_plain),
        )

    moved_sys = mixed_sys.with_positions(
        mixed_sys.positions + np.array([[0.05, 0.0, 0.0], [0.0, 0.0, 0.0]])
    )
    with monkeypatch.context() as scoped:
        scoped.setattr(periodic_scf_module, "_run_periodic_scf_controlled", _unexpected)
        for override in (
            {"system": _with_first_pseudo(nlcc_ram_case["p_changed_val"])},
            {"system": _with_first_pseudo(nlcc_ram_case["p_changed_wt"])},
            {"system": moved_sys},
            {"cutoff_hartree": call_kwargs["cutoff_hartree"] + 0.2},
        ):
            with pytest.raises(ValueError, match="calculation identity"):
                run_periodic_scf(**(call_kwargs | override), continue_from=handle)

    # Tampered handle fails during restore before starting any SCF iteration.
    bad_state = replace(handle._state, density=handle._state.density * 2.0)
    bad_handle = PeriodicSCFContinuation._capture(bad_state, handle.calculation_fingerprint)
    started: list[int] = []
    with pytest.raises(ValueError, match="misnormalized"):
        run_periodic_scf(
            **call_kwargs,
            continue_from=bad_handle,
            observer=RuntimeObserver(
                callback=lambda ev: (
                    started.append(int(ev["iteration"]))
                    if ev["event"] == "scf_iteration" and ev["status"] == "started"
                    else None
                )
            ),
        )
    assert started == []


def test_nlcc_mixed_ram_continuation_unavailable_routes(nlcc_ram_case, tmp_path, monkeypatch):
    """Verify durable checkpoints, outer callers, and unsupported physics stay closed for NLCC."""

    mixed_sys = nlcc_ram_case["mixed_sys"]
    p_nlcc = nlcc_ram_case["p_nlcc"]
    p_plain = nlcc_ram_case["p_plain"]
    call_kwargs = nlcc_ram_case["call_kwargs"]
    paused = nlcc_ram_case["paused"]
    handle = paused.continuation
    cfg = call_kwargs["config"]
    opt_kwargs = {
        "cutoff_hartree": call_kwargs["cutoff_hartree"],
        "kpoint_mesh": call_kwargs["kpoint_mesh"],
    }

    with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
        periodic_scf_calculation_contract(**call_kwargs)
    with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
        session_model_contracts._pseudopotential(p_nlcc)
    with pytest.raises(ValueError, match="not eligible"):
        publish_periodic_scf_checkpoint("unused", paused, **call_kwargs, execution_context={})
    with monkeypatch.context() as scoped:
        scoped.setattr(checkpoint_runner, "_coerce_identity", lambda _ctx: object())
        with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
            run_periodic_scf_checkpointed(
                **call_kwargs,
                execution_context={},
                checkpoint_to=tmp_path / "ckpt",
                checkpoint_iteration=1,
            )
    with pytest.raises(ValueError, match="does not support durable checkpoints"):
        _run_periodic_scf_controlled(
            **call_kwargs, checkpoint_iteration=1, checkpoint_callback=lambda _s: True
        )
    with pytest.raises(ValueError, match="does not support durable checkpoints"):
        _run_periodic_scf_controlled(**call_kwargs, resume_state=handle._state)
    with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
        optimize_periodic_geometry(mixed_sys, **opt_kwargs)
    with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
        optimize_periodic_cell(mixed_sys, **opt_kwargs)
    phonon_plan = plan_periodic_phonon_displacements(mixed_sys)
    with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
        evaluate_periodic_phonon_sample(mixed_sys, phonon_plan, 0, **opt_kwargs)

    reduced_mesh = reduce_kpoint_mesh_by_symmetry(
        GammaCenteredGrid((1, 1, 1)),
        cubic_reciprocal_symmetry_operations(),
    )
    us_sys = PeriodicDFTSystem(
        mixed_sys.grid.cell,
        mixed_sys.grid.shape,
        mixed_sys.positions,
        pseudopotentials=(nlcc_ram_case["p_us"], p_plain),
    )
    gth_sys = PeriodicDFTSystem(
        mixed_sys.grid.cell,
        mixed_sys.grid.shape,
        mixed_sys.positions,
        pseudopotentials=(p_nlcc, _problem()["system"].pseudopotentials[0]),
    )
    for override, match in (
        (
            {
                "n_bands": 3,
                "config": replace(
                    cfg,
                    spin=PeriodicCollinearSpinConfig(mode="unconstrained", magnetization=None),
                    smearing=PeriodicFermiDiracSmearing(width_hartree=0.01),
                ),
            },
            "fixed_magnetization",
        ),
        (
            {
                "n_bands": 3,
                "config": replace(
                    cfg,
                    spin=PeriodicCollinearSpinConfig(magnetization=0.0),
                    smearing=PeriodicFermiDiracSmearing(width_hartree=0.01),
                ),
            },
            "fixed occupations",
        ),
        (
            {
                "n_bands": 3,
                "config": replace(cfg, smearing=PeriodicFermiDiracSmearing(width_hartree=0.01)),
            },
            "fixed occupations",
        ),
        ({"xc_functional": LDAExchangeCorrelation()}, "ProductionPBEExchangeCorrelation only"),
        ({"kpoint_mesh": reduced_mesh}, "point-group-reduced"),
        ({"system": us_sys}, "scalar norm-conserving"),
        ({"system": gth_sys}, "one pseudopotential format per system"),
    ):
        with pytest.raises(ValueError, match=match):
            run_periodic_scf(**(call_kwargs | override), pause_after_iteration=1)


@pytest.mark.gpu
@pytest.mark.usefixtures("forbid_persistence")
@pytest.mark.parametrize("stop", ["pause", "pressure"])
def test_nlcc_mixed_ram_continuation_metal_parity_and_limits(nlcc_ram_case, monkeypatch, stop):
    """Verify mixed NLCC RAM pause/continue on real Metal with active+cache and limit restore."""

    if not mx.metal.is_available():
        pytest.skip("Metal backend unavailable")

    mixed_sys = nlcc_ram_case["mixed_sys"]
    call_kwargs = nlcc_ram_case["call_kwargs"]
    cpu_handle = nlcc_ram_case["paused"].continuation
    previous_device = mx.default_device()
    strict_cache_limit = 32 * 1024 * 1024
    previous_cache_limit: int | None = None
    try:
        monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "gpu")
        mx.set_default_device(mx.gpu)
        previous_cache_limit = mx.set_cache_limit(strict_cache_limit)

        with pytest.raises(ValueError, match="calculation identity"):
            run_periodic_scf(**call_kwargs, continue_from=cpu_handle)

        baseline = run_periodic_scf(**call_kwargs)
        assert baseline.converged
        forces_base = periodic_scf_forces(mixed_sys, baseline)

        xc_gpu = 0
        hpsi_gpu = 0
        core_builds = 0
        orig_xc = ProductionPBEExchangeCorrelation.evaluate
        orig_hpsi = PeriodicKohnShamOperator._apply_compact_batch
        orig_core = periodic_upf._upf_core_charge_density_grid_impl

        def _spy_xc(self, density, grid, *args, **kwargs):
            nonlocal xc_gpu
            assert mx.default_device().type == mx.DeviceType.gpu
            assert mx.default_stream(mx.default_device()).device.type == mx.DeviceType.gpu
            current_cache = mx.set_cache_limit(strict_cache_limit)
            mx.set_cache_limit(current_cache)
            assert current_cache <= strict_cache_limit
            xc_gpu += 1
            return orig_xc(self, density, grid, *args, **kwargs)

        def _spy_hpsi(*args, **kwargs):
            nonlocal hpsi_gpu
            assert mx.default_device().type == mx.DeviceType.gpu
            assert mx.default_stream(mx.default_device()).device.type == mx.DeviceType.gpu
            hpsi_gpu += 1
            return orig_hpsi(*args, **kwargs)

        def _spy_core(*args, **kwargs):
            nonlocal core_builds
            core_builds += 1
            return orig_core(*args, **kwargs)

        with monkeypatch.context() as scoped:
            scoped.setattr(ProductionPBEExchangeCorrelation, "evaluate", _spy_xc)
            scoped.setattr(
                PeriodicKohnShamOperator,
                "_apply_compact_batch",
                staticmethod(_spy_hpsi),
            )
            scoped.setattr(periodic_upf, "_upf_core_charge_density_grid_impl", _spy_core)

            mx.reset_peak_memory()
            if stop == "pressure":
                with monkeypatch.context() as pressure:
                    _refuse_pressure(pressure, after=2)
                    with pytest.raises(PeriodicSCFAdmissionError) as caught:
                        run_periodic_scf(**call_kwargs)
                    handle = caught.value.continuation
            else:
                handle = run_periodic_scf(**call_kwargs, pause_after_iteration=2).continuation
            assert handle is not None and handle.completed_iteration == 2
            assert core_builds == 1

            resumed = run_periodic_scf(**call_kwargs, continue_from=handle)
            peak_bytes = mx.get_peak_memory()
            live_plus_cache = mx.get_active_memory() + mx.get_cache_memory()
            assert resumed.converged and resumed.continuation is None
            assert resumed.iterations == baseline.iterations
            assert core_builds == 2
            assert xc_gpu >= baseline.iterations
            assert hpsi_gpu >= baseline.iterations
            assert peak_bytes > 0 and live_plus_cache > 0

            scoped.setattr(periodic_scf_module, "run_periodic_scf", _unexpected)
            forces_resumed = periodic_scf_forces(mixed_sys, resumed)
            assert core_builds == 2

            restored_cache = mx.set_cache_limit(strict_cache_limit)
            assert restored_cache == strict_cache_limit

        assert resumed.total_energy == pytest.approx(baseline.total_energy, abs=5.0e-6, rel=0.0)
        assert resumed.density_residual == pytest.approx(
            baseline.density_residual, abs=5.0e-6, rel=0.0
        )
        np.testing.assert_allclose(resumed.density, baseline.density, atol=5.0e-6, rtol=0.0)
        np.testing.assert_allclose(
            np.asarray(forces_resumed.forces, dtype=np.float64),
            np.asarray(forces_base.forces, dtype=np.float64),
            atol=5.0e-5,
            rtol=0.0,
        )
        assert forces_resumed.provenance["nlcc_xc_device"] == "gpu"
    finally:
        if previous_cache_limit is not None:
            mx.set_cache_limit(previous_cache_limit)
        mx.set_default_device(previous_device)


@pytest.mark.usefixtures("forbid_persistence")
def test_spin_resume_validates_array_metadata_before_copy(monkeypatch):
    """Reject malformed spin resume arrays before copying any continuation buffers."""

    assert mx.default_device().type == mx.DeviceType.cpu
    pseudo = PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.35,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )
    system = PeriodicDFTSystem(
        (6.0, 6.0, 6.0),
        (5, 5, 5),
        ((3.0, 3.0, 3.0),),
        pseudo,
    )
    kwargs = {
        "system": system,
        "cutoff_hartree": 3.0,
        "kpoint_mesh": GammaCenteredGrid((1, 1, 1)),
        "n_bands": 2,
        "config": PeriodicSCFConfig(
            max_iterations=6,
            min_iterations=2,
            density_tolerance=1e-6,
            energy_tolerance=1e-6,
            orbital_tolerance=1e-3,
            mixer="diis",
            mixing_beta=0.5,
            spin=PeriodicCollinearSpinConfig(
                mode="fixed_magnetization",
                magnetization=1.0,
                magnetization_mixing_beta=0.5,
            ),
            davidson=PeriodicDavidsonConfig(
                max_iterations=12, tolerance=1e-3, max_subspace_size=10
            ),
        ),
    }

    baseline = run_periodic_scf(**kwargs)
    paused = run_periodic_scf(**kwargs, pause_after_iteration=1)
    handle = paused.continuation
    assert handle is not None
    resumed = run_periodic_scf(**kwargs, continue_from=handle)
    assert resumed.iterations == baseline.iterations
    assert resumed.total_energy == pytest.approx(baseline.total_energy, abs=2e-6, rel=0.0)
    assert resumed.integrated_magnetization == pytest.approx(1.0, abs=1e-5)

    state = handle._state
    assert state.spin_densities is not None
    up_valid, down_valid = state.spin_densities
    complex_minority = mx.zeros(system.grid.shape, dtype=mx.complex64) + 1.0j
    mx.eval(complex_minority)
    float16_up = up_valid.astype(mx.float16)
    mx.eval(float16_up)
    wrong_shape = mx.zeros((2, 2, 2), dtype=mx.float32)
    mx.eval(wrong_shape)
    down_idx, down_coeff = state.down_owned_coefficients[0]
    bad_down_coeff = mx.zeros(down_coeff.shape, dtype=mx.float32)
    mx.eval(bad_down_coeff)

    copy_calls = 0
    orig_copy = periodic_resume._owned_device_copy

    def spy_copy(values, *, dtype):
        nonlocal copy_calls
        copy_calls += 1
        return orig_copy(values, dtype=dtype)

    monkeypatch.setattr(periodic_resume, "_owned_device_copy", spy_copy)
    malformed_cases = (
        ({"spin_densities": (up_valid, complex_minority)}, "shape or dtype"),
        ({"spin_densities": (float16_up, down_valid)}, "shape or dtype"),
        ({"spin_densities": (wrong_shape, down_valid)}, "shape or dtype"),
        ({"spin_densities": (up_valid, down_valid, down_valid)}, "two channels"),
        ({"spin_densities": (up_valid,)}, "two channels"),
        ({"spin_densities": None}, "incomplete"),
        ({"density": state.density.astype(mx.float16)}, "shape or dtype"),
        ({"down_owned_coefficients": ((down_idx, bad_down_coeff),)}, "down coefficients"),
    )
    for overrides, match in malformed_cases:
        copy_calls = 0
        tampered = PeriodicSCFContinuation._capture(
            replace(state, **overrides),
            handle.calculation_fingerprint,
        )
        with pytest.raises(ValueError, match=match):
            run_periodic_scf(**kwargs, continue_from=tampered)
        assert copy_calls == 0


@pytest.fixture(scope="module")
def spin_nlcc_ram_case(tmp_path_factory):
    """Build one mixed spin+NLCC UPF fixture and an altered-core variant."""

    root = tmp_path_factory.mktemp("spin_nlcc_ram")
    system, p_nlcc, p_plain, mesh = _spin_nlcc_mixed_fixture(root)
    p_changed_core = _build_smooth_upf(
        root / "spin_nlcc_changed.upf",
        nlcc_amplitude=0.33,
        z_valence=p_nlcc.valence_charge,
        element=p_nlcc.element,
    )
    return {
        "system": system,
        "p_nlcc": p_nlcc,
        "p_plain": p_plain,
        "p_changed_core": p_changed_core,
        "mesh": mesh,
        "cfg": _spin_nlcc_scf_config(magnetization=1.0),
    }


def _spin_handle_array_bytes(paused) -> int:
    saved = paused.continuation._state
    return (
        3 * paused.density.nbytes
        + sum(arr.nbytes for arr in saved.mixer_state.densities)
        + sum(arr.nbytes for arr in saved.mixer_state.residuals)
        + sum(
            8 * ch.kpoints[idx].eigen.eigenvalues.size * ch.kpoints[idx].basis.active_count
            for ch in paused.spin_channels
            for idx in paused.time_reversal_ownership.owned_indices
        )
    )


def _assert_spin_continuation_parity(
    resumed,
    baseline,
    forces_resumed,
    forces_base,
    *,
    atol: float,
    force_atol: float,
) -> None:
    assert resumed.iterations == baseline.iterations
    assert resumed.total_energy == pytest.approx(baseline.total_energy, abs=atol, rel=0.0)
    assert resumed.density_residual == pytest.approx(baseline.density_residual, abs=atol, rel=0.0)
    assert resumed.integrated_magnetization == pytest.approx(1.0, abs=1.0e-5)
    np.testing.assert_allclose(resumed.density, baseline.density, atol=atol, rtol=0.0)
    for ch_r, ch_b in zip(resumed.spin_channels, baseline.spin_channels, strict=True):
        np.testing.assert_allclose(ch_r.density, ch_b.density, atol=atol, rtol=0.0)
        for pt_r, pt_b in zip(ch_r.kpoints, ch_b.kpoints, strict=True):
            np.testing.assert_array_equal(pt_r.occupations, pt_b.occupations)
            np.testing.assert_allclose(
                pt_r.eigen.eigenvalues, pt_b.eigen.eigenvalues, atol=atol, rtol=0.0
            )
    for row_r, row_b in zip(resumed.history, baseline.history, strict=True):
        for key, expected in row_b.items():
            if isinstance(expected, float):
                assert row_r[key] == pytest.approx(expected, abs=atol, rel=0.0), key
            else:
                assert row_r[key] == expected, key
    np.testing.assert_allclose(
        np.asarray(forces_resumed.forces, dtype=np.float64),
        np.asarray(forces_base.forces, dtype=np.float64),
        atol=force_atol,
        rtol=0.0,
    )


@pytest.mark.usefixtures("forbid_persistence")
def test_nlcc_spin_ram_continuation_cpu_parity_budget_and_closures(
    spin_nlcc_ram_case, tmp_path, monkeypatch
):
    """Verify CPU spin+NLCC RAM continuation parity, core reuse, budgets, and closures."""

    assert mx.default_device().type == mx.DeviceType.cpu
    system = spin_nlcc_ram_case["system"]
    p_plain = spin_nlcc_ram_case["p_plain"]
    p_changed_core = spin_nlcc_ram_case["p_changed_core"]
    mesh = spin_nlcc_ram_case["mesh"]
    cfg = spin_nlcc_ram_case["cfg"]
    call_kwargs = {
        "system": system,
        "cutoff_hartree": 6.0,
        "kpoint_mesh": mesh,
        "n_bands": 3,
        "config": cfg,
    }

    # Count requests for bytes only. Hold the pressure clock still.
    monkeypatch.setattr(scf_engine, "monotonic", lambda: 0.0)
    admit_requests: list[int] = []
    orig_admit = _admission.admit

    def spy_admit(*, additional_bytes: int, **kwargs):
        admit_requests.append(additional_bytes)
        return orig_admit(additional_bytes=additional_bytes, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(_admission, "admit", spy_admit)
        baseline = run_periodic_scf(**call_kwargs)
        fresh_admits = list(admit_requests)
    assert baseline.converged and baseline.iterations >= 4
    forces_base = periodic_scf_forces(system, baseline)

    events: list[str] = []
    orig_build = periodic_upf._upf_core_charge_density_grid_impl
    orig_radial = periodic_upf._upf_core_charge_radial_transform

    def record_event(event: dict[str, object]) -> None:
        if event["event"] == "scf_iteration" and event["status"] == "started":
            events.append(f"iter:{event['iteration']}")

    def spy_build(*args, **kwargs):
        events.append("core_build")
        return orig_build(*args, **kwargs)

    def spy_radial(*args, **kwargs):
        events.append("core_radial")
        return orig_radial(*args, **kwargs)

    admit_requests.clear()
    with monkeypatch.context() as scoped:
        scoped.setattr(_admission, "admit", spy_admit)
        scoped.setattr(periodic_upf, "_upf_core_charge_density_grid_impl", spy_build)
        scoped.setattr(periodic_upf, "_upf_core_charge_radial_transform", spy_radial)
        split = run_periodic_scf(
            **call_kwargs,
            pause_after_iteration=2,
            observer=RuntimeObserver(callback=record_event),
        )
        pause_admits = list(admit_requests)

    handle = split.continuation
    assert isinstance(handle, PeriodicSCFContinuation)
    assert split.status == split.numerical_status == "paused"
    assert split.iterations == handle.completed_iteration == 2
    assert len(pause_admits) == len(fresh_admits)
    assert pause_admits[-1] > fresh_admits[-1]
    first_iter_idx = events.index("iter:1")
    assert events[:first_iter_idx].count("core_build") == 1
    assert events[:first_iter_idx].count("core_radial") == 1
    assert "core_build" not in events[first_iter_idx:]
    assert "core_radial" not in events[first_iter_idx:]

    # Core charge stays excluded from saved valence densities, spin channels, and DIIS history.
    saved = handle._state
    assert saved.spin_densities is not None
    up_saved, down_saved = saved.spin_densities
    for stored_rho in (saved.density, *saved.mixer_state.densities):
        assert _float64_grid_integral(stored_rho, system.grid.dv) == pytest.approx(
            system.electron_count, abs=1.0e-4
        )
    up_int = _float64_grid_integral(up_saved, system.grid.dv)
    down_int = _float64_grid_integral(down_saved, system.grid.dv)
    assert up_int + down_int == pytest.approx(system.electron_count, abs=1.0e-4)
    assert up_int - down_int == pytest.approx(1.0, abs=1.0e-4)

    # Mutating returned arrays must not alter the owned snapshot.
    split.density[...] = 0
    split.spin_channels[0].density[...] = 0
    split.history[-1]["total_energy_hartree"] = 0.0

    events.clear()
    admit_requests.clear()
    with monkeypatch.context() as scoped:
        scoped.setattr(_admission, "admit", spy_admit)
        scoped.setattr(periodic_upf, "_upf_core_charge_density_grid_impl", spy_build)
        scoped.setattr(periodic_upf, "_upf_core_charge_radial_transform", spy_radial)
        resumed = run_periodic_scf(
            **call_kwargs,
            continue_from=handle,
            observer=RuntimeObserver(callback=record_event),
        )
        resume_admits = list(admit_requests)

    assert resumed.converged and resumed.continuation is None
    assert resumed.lineage == (handle.provenance_id,)
    assert resumed.iterations == baseline.iterations
    assert len(resume_admits) == len(fresh_admits)
    first_resumed_idx = events.index("iter:3")
    assert [int(e.split(":")[1]) for e in events if e.startswith("iter:")][0] == 3
    assert events[:first_resumed_idx].count("core_build") == 1
    assert events[:first_resumed_idx].count("core_radial") == 1
    assert "core_build" not in events[first_resumed_idx:]
    assert "core_radial" not in events[first_resumed_idx:]

    # Forces reuse the solved frozen core without rerunning SCF or rebuilding the core.
    events.clear()
    with monkeypatch.context() as scoped:
        scoped.setattr(periodic_upf, "_upf_core_charge_density_grid_impl", spy_build)
        scoped.setattr(periodic_scf_module, "run_periodic_scf", _unexpected)
        forces_resumed = periodic_scf_forces(system, resumed)
    assert "core_build" not in events
    assert forces_resumed.nlcc is not None
    _assert_spin_continuation_parity(
        resumed, baseline, forces_resumed, forces_base, atol=2.0e-6, force_atol=2.0e-5
    )
    assert float(np.max(np.abs(np.asarray(forces_resumed.nlcc)[0]))) > 1.0e-3
    np.testing.assert_array_equal(
        np.asarray(forces_resumed.nlcc)[1], np.zeros(3, dtype=np.float32)
    )

    # Exact handle byte ceiling succeeds and one-byte-short refuses before copying.
    required_bytes = _spin_handle_array_bytes(split)
    exact_limit = run_periodic_scf(
        **call_kwargs,
        pause_after_iteration=2,
        continuation_max_array_bytes=required_bytes,
    )
    assert exact_limit.continuation is not None
    with monkeypatch.context() as scoped:
        scoped.setattr(periodic_resume, "_owned_device_copy", _unexpected)
        with pytest.raises(MemoryError, match=f"requires {required_bytes} array bytes"):
            run_periodic_scf(
                **call_kwargs,
                pause_after_iteration=2,
                continuation_max_array_bytes=required_bytes - 1,
            )

    # Altered physical input, core charge, or magnetization cannot resume.
    changed_core_sys = PeriodicDFTSystem(
        system.grid.cell,
        system.grid.shape,
        system.positions,
        pseudopotentials=(p_changed_core, p_plain),
    )
    moved_sys = system.with_positions(
        system.positions + np.array([[0.05, 0.0, 0.0], [0.0, 0.0, 0.0]])
    )
    with monkeypatch.context() as scoped:
        scoped.setattr(periodic_scf_module, "_run_periodic_scf_controlled", _unexpected)
        for override in (
            {"config": _spin_nlcc_scf_config(magnetization=-1.0)},
            {"system": changed_core_sys},
            {"system": moved_sys},
            {"cutoff_hartree": 6.2},
        ):
            with pytest.raises(ValueError, match="calculation identity"):
                run_periodic_scf(**(call_kwargs | override), continue_from=handle)

    # Durable checkpoints, callbacks, and excluded spin+NLCC options stay closed.
    with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
        periodic_scf_calculation_contract(**call_kwargs)
    with pytest.raises(ValueError, match="not eligible"):
        publish_periodic_scf_checkpoint("unused", split, **call_kwargs, execution_context={})
    with monkeypatch.context() as scoped:
        scoped.setattr(checkpoint_runner, "_coerce_identity", lambda _ctx: object())
        with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
            run_periodic_scf_checkpointed(
                **call_kwargs,
                execution_context={},
                checkpoint_to=tmp_path / "spin_ckpt",
                checkpoint_iteration=1,
            )
    with pytest.raises(ValueError, match="does not support durable checkpoints"):
        _run_periodic_scf_controlled(
            **call_kwargs, checkpoint_iteration=1, checkpoint_callback=lambda _s: True
        )
    with pytest.raises(ValueError, match="does not support durable checkpoints"):
        _run_periodic_scf_controlled(**call_kwargs, resume_state=saved)

    reduced_mesh = reduce_kpoint_mesh_by_symmetry(
        GammaCenteredGrid((1, 1, 1)),
        cubic_reciprocal_symmetry_operations(),
    )
    with pytest.raises(ValueError, match="point-group-reduced"):
        run_periodic_scf(**(call_kwargs | {"kpoint_mesh": reduced_mesh}), pause_after_iteration=1)
    with monkeypatch.context() as scoped:
        gpu_device = mx.Device(mx.DeviceType.gpu, 0)
        scoped.setattr(mx, "default_device", lambda: gpu_device)
        scoped.setattr(mx.metal, "is_available", lambda: True)
        with pytest.raises(ValueError, match="standard Hpsi precision"):
            run_periodic_scf(
                **(call_kwargs | {"config": replace(cfg, hpsi_precision="compensated")}),
                pause_after_iteration=1,
            )


@pytest.mark.gpu
@pytest.mark.usefixtures("forbid_persistence")
def test_nlcc_spin_ram_continuation_metal_parity_and_limits(spin_nlcc_ram_case, monkeypatch):
    """Verify spin+NLCC RAM pause/continue on real Metal with active+cache and limit restore."""

    if not mx.metal.is_available():
        pytest.skip("Metal backend unavailable")

    system = spin_nlcc_ram_case["system"]
    mesh = spin_nlcc_ram_case["mesh"]
    cfg = spin_nlcc_ram_case["cfg"]
    call_kwargs = {
        "system": system,
        "cutoff_hartree": 6.0,
        "kpoint_mesh": mesh,
        "n_bands": 3,
        "config": cfg,
    }

    previous_device = mx.default_device()
    strict_cache_limit = 32 * 1024 * 1024
    previous_cache_limit: int | None = None
    try:
        mx.set_default_device(mx.cpu)
        cpu_paused = run_periodic_scf(**call_kwargs, pause_after_iteration=1)
        assert cpu_paused.continuation is not None

        monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "gpu")
        mx.set_default_device(mx.gpu)
        previous_cache_limit = mx.set_cache_limit(strict_cache_limit)

        with pytest.raises(ValueError, match="calculation identity"):
            run_periodic_scf(**call_kwargs, continue_from=cpu_paused.continuation)

        baseline = run_periodic_scf(**call_kwargs)
        assert baseline.converged
        forces_base = periodic_scf_forces(system, baseline)

        xc_gpu = 0
        hpsi_gpu = 0
        core_builds = 0
        orig_xc = ProductionSpinPBEExchangeCorrelation.evaluate
        orig_hpsi = PeriodicKohnShamOperator._apply_compact_batch
        orig_core = periodic_upf._upf_core_charge_density_grid_impl

        def _spy_xc(self, up_density, down_density, grid, *args, **kwargs):
            nonlocal xc_gpu
            assert mx.default_device().type == mx.DeviceType.gpu
            assert mx.default_stream(mx.default_device()).device.type == mx.DeviceType.gpu
            current_cache = mx.set_cache_limit(strict_cache_limit)
            mx.set_cache_limit(current_cache)
            assert current_cache <= strict_cache_limit
            xc_gpu += 1
            return orig_xc(self, up_density, down_density, grid, *args, **kwargs)

        def _spy_hpsi(*args, **kwargs):
            nonlocal hpsi_gpu
            assert mx.default_device().type == mx.DeviceType.gpu
            assert mx.default_stream(mx.default_device()).device.type == mx.DeviceType.gpu
            hpsi_gpu += 1
            return orig_hpsi(*args, **kwargs)

        def _spy_core(*args, **kwargs):
            nonlocal core_builds
            core_builds += 1
            return orig_core(*args, **kwargs)

        with monkeypatch.context() as scoped:
            scoped.setattr(ProductionSpinPBEExchangeCorrelation, "evaluate", _spy_xc)
            scoped.setattr(
                PeriodicKohnShamOperator,
                "_apply_compact_batch",
                staticmethod(_spy_hpsi),
            )
            scoped.setattr(periodic_upf, "_upf_core_charge_density_grid_impl", _spy_core)

            mx.reset_peak_memory()
            paused = run_periodic_scf(**call_kwargs, pause_after_iteration=2)
            assert paused.continuation is not None and paused.iterations == 2
            assert core_builds == 1

            # One-byte-short handle ceiling fails cleanly and restores cache limit.
            required_bytes = _spin_handle_array_bytes(paused)
            with pytest.raises(MemoryError, match=f"requires {required_bytes} array bytes"):
                run_periodic_scf(
                    **call_kwargs,
                    pause_after_iteration=2,
                    continuation_max_array_bytes=required_bytes - 1,
                )
            restored_after_error = mx.set_cache_limit(strict_cache_limit)
            assert restored_after_error == strict_cache_limit
            assert core_builds == 2

            resumed = run_periodic_scf(**call_kwargs, continue_from=paused.continuation)
            peak_bytes = mx.get_peak_memory()
            live_plus_cache = mx.get_active_memory() + mx.get_cache_memory()
            assert resumed.converged and resumed.continuation is None
            assert resumed.iterations == baseline.iterations
            assert core_builds == 3
            assert xc_gpu >= baseline.iterations
            assert hpsi_gpu >= 2 * baseline.iterations
            assert peak_bytes > 0 and live_plus_cache > 0

            scoped.setattr(periodic_scf_module, "run_periodic_scf", _unexpected)
            forces_resumed = periodic_scf_forces(system, resumed)
            assert core_builds == 3

            restored_cache = mx.set_cache_limit(strict_cache_limit)
            assert restored_cache == strict_cache_limit

        _assert_spin_continuation_parity(
            resumed, baseline, forces_resumed, forces_base, atol=5.0e-6, force_atol=5.0e-5
        )
        assert forces_resumed.provenance["nlcc_xc_device"] == "gpu"
    finally:
        if previous_cache_limit is not None:
            mx.set_cache_limit(previous_cache_limit)
        mx.set_default_device(previous_device)
