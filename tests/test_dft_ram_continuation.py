from __future__ import annotations

import builtins
import os
import pickle
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.dft import (
    GTHProjectorChannel,
    KPoint,
    KPointMesh,
    PeriodicCollinearSpinConfig,
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicFermiDiracSmearing,
    PeriodicSCFConfig,
    PeriodicSCFContinuation,
    PseudopotentialData,
    PseudopotentialFormat,
    publish_periodic_scf_checkpoint,
    run_periodic_scf,
)
from mlx_atomistic.dft import _periodic_checkpoint_codec as checkpoint_codec
from mlx_atomistic.dft import _periodic_resume as periodic_resume
from mlx_atomistic.dft import _periodic_state as periodic_state
from mlx_atomistic.dft import periodic_scf as periodic_scf_module
from mlx_atomistic.dft._periodic_scf_engine import _run_periodic_scf_controlled
from mlx_atomistic.dft._runtime_observer import RuntimeObserver
from mlx_atomistic.dft.grids import RealSpaceGrid
from mlx_atomistic.dft.mixing import LinearMixer
from mlx_atomistic.dft.xc import _float64_grid_integral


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
