"""Check on-grid, non-perturbing H-bond analysis in live and direct MD."""

import numpy as np
import pytest

from mlx_atomistic import (
    Cell,
    HBondPathQuery,
    LangevinThermostat,
    LennardJonesPotential,
    MonteCarloBarostat,
    OnlineHBondPaths,
    Simulation,
    SimulationConfig,
    _admission,
    simulate_npt,
    simulate_nve,
    simulate_nvt,
)


def _query(**kwargs):
    return HBondPathQuery(
        donor_hydrogen_pairs=[[0, 1], [3, 4]], acceptors=[2], target=2, max_edges=1, **kwargs
    )


def _inputs():
    # The second donor passes the target exactly at step one with dt=1.
    x = np.array([[0, 0, 0], [1, 0, 0], [3, 0, 0], [7, -3, 0], [7, -2, 0]], dtype=np.float32)
    v = np.zeros_like(x)
    v[3:, 0] = -4
    return x, v


def _params():
    return dict(
        force_terms=LennardJonesPotential(epsilon=0.0),
        thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=19),
    )


def _sim(**changes):
    return Simulation(*_inputs(), **(_params() | dict(dt=1.0, sample_interval=1) | changes))


def test_overflow_mid_run_records_uncertainty_and_preserves_the_trajectory(monkeypatch):
    baseline = _sim()
    baseline.run(2)
    paths = OnlineHBondPaths(_query(max_paths=1))
    sim = _sim(sinks=[paths])

    # Simulation uses its own bound admit reference for the stage. Any
    # fresh Workspace request during the callback would call this one.
    def forbidden(*args, **kwargs):
        pytest.fail("requested more memory in a callback")

    monkeypatch.setattr(_admission, "admit", forbidden)
    sim.run(2)
    summary = paths.summary()
    assert sim.step == 2 and not sim.advance_incomplete
    assert summary.observed == 3 and summary.limit_counts == (("max_paths", 1),)
    assert summary.path.hits == summary.resolved == 2
    assert summary.path.longest_run == summary.path.current_run == 1
    assert summary.path.bounds == (2 / 3, 1.0)
    for field in ("positions", "velocities", "forces"):
        np.testing.assert_array_equal(getattr(sim.state, field), getattr(baseline.state, field))
    sim.run(1)
    assert paths.summary().path.current_run == 2


@pytest.mark.parametrize("final", [False, True])
def test_split_reports_the_same_grid_as_one_segment(final):
    results = []
    for segments in ([13], [2, 3, 2, 6]):
        paths = OnlineHBondPaths(_query(), stride_steps=5)
        sim = _sim(dt=0.005, sample_interval=5, evaluation_interval=3)
        for steps in segments:
            sim.run(steps, reporters=[paths], record_final_frame=final)
        results.append(paths.summary())
    assert results[0] == results[1]
    assert results[0].last_step == 10
    assert results[0].observed == results[0].path.longest_run == 3


def test_segment_refusal_precedes_any_state_change_and_is_recoverable():
    paths = OnlineHBondPaths(_query())
    sim = _sim(sinks=[paths])
    refusals = [
        (dict(reporters=[paths]), ValueError, "duplicate"),
        (dict(sample_interval=2), ValueError, "stride"),
        (dict(reporters=[OnlineHBondPaths(_query(n_atoms=6))]), ValueError, "atom count"),
        (
            dict(reporters=[OnlineHBondPaths(_query(memory_budget_bytes=48000))]),
            MemoryError,
            "budget",
        ),
        (
            dict(max_working_set_bytes=sim.memory_usage()["total_bytes"] + 1024),
            MemoryError,
            "max_working_set",
        ),
    ]
    for options, error, pattern in refusals:
        with pytest.raises(error, match=pattern):
            sim.run(2, **options)
        assert not sim.advance_incomplete and sim.inspect().step == 0
        assert paths.summary().observed == 0
    sim.run(2)
    assert paths.summary().observed == 3


def test_checkpoint_rewind_requires_fresh_observations():
    paths = OnlineHBondPaths(_query())
    sim = _sim()
    sim.run(1, reporters=[paths])
    checkpoint = sim.checkpoint()
    sim.run(1, reporters=[paths])
    before = paths.summary()
    resumed = Simulation.from_checkpoint(checkpoint, **_params())
    with pytest.raises(ValueError, match="clear"):
        resumed.run(1, reporters=[paths])
    assert not resumed.advance_incomplete and resumed.step == 1 and paths.summary() is before
    paths.clear()
    resumed.run(1, reporters=[paths])
    assert paths.summary().last_step == 2


@pytest.mark.parametrize("run", [simulate_nve, simulate_nvt, simulate_npt])
def test_direct_md_preflights_and_ignores_off_stride_last_event(run, monkeypatch):
    paths = OnlineHBondPaths(_query(), stride_steps=2)
    options = _params()
    if run is simulate_nve:
        del options["thermostat"]
    if run is simulate_npt:
        options.update(
            cell=Cell.cubic(20),
            barostat=MonteCarloBarostat(pressure=1e-6, temperature=1, seed=7, interval=2),
        )
        options["thermostat"] = LangevinThermostat(temperature=1, friction=0.1, seed=13)
    with pytest.raises(ValueError, match="stride"):
        run(*_inputs(), reporters=paths, config=SimulationConfig(steps=2), **options)
    assert paths.summary().observed == 0
    real = _admission.admit
    calls = []

    def record(*args, **kw):
        calls.append(kw["additional_bytes"])
        return real(*args, **kw)

    monkeypatch.setattr(_admission, "admit", record)
    config = SimulationConfig(steps=3, sample_interval=2)
    run(*_inputs(), reporters=paths, config=config, **options)
    assert len(calls) == 1
    assert paths.summary().observed == 2 and paths.summary().last_step == 2
    with pytest.raises(ValueError, match="repeated"):
        run(*_inputs(), reporters=paths, config=config, **options)


def test_npt_samples_use_the_cell_accepted_at_that_step(monkeypatch):
    seen = []
    paths = OnlineHBondPaths(_query())
    real = paths.observe_frame

    def record(positions, *, step, cell):
        seen.append((step, np.asarray(cell.matrix).copy()))
        real(positions, step=step, cell=cell)

    monkeypatch.setattr(paths, "observe_frame", record)
    sim = _sim(
        cell=Cell.cubic(20),
        dt=0.001,
        sinks=[paths],
        thermostat=LangevinThermostat(temperature=1, friction=0.1, seed=13),
        barostat=MonteCarloBarostat(pressure=1e-6, temperature=1, interval=1, seed=23),
    )
    for step in range(1, 6):
        sim.run(1)
        assert seen[-1][0] == step
        np.testing.assert_array_equal(seen[-1][1], sim.inspect().cell.matrix)
    assert [i for i, _ in seen] == list(range(6))
    assert any(not np.array_equal(cell, seen[0][1]) for _, cell in seen)


@pytest.mark.gpu
def test_metal_samples_cross_once_to_the_cpu_path_search(monkeypatch):
    import mlx.core as mx

    from mlx_atomistic import hbond_paths
    from tests.helpers.metal import metal_device

    transfers = []
    original = hbond_paths._materialize_geometry_positions

    def inspect_sample(positions, **kwargs):
        assert mx.default_stream(mx.default_device()).device.type == mx.DeviceType.gpu
        assert isinstance(positions, mx.array) and positions.dtype == mx.float32
        result = original(positions, **kwargs)
        assert isinstance(result[0], np.ndarray)
        transfers.append((positions.nbytes, mx.get_active_memory() + mx.get_cache_memory()))
        return result

    simulated = OnlineHBondPaths(_query(max_paths=1))
    with metal_device(monkeypatch):
        old = mx.set_cache_limit(8 << 20)
        try:
            baseline = _sim()
            baseline.run(2)
            sim = _sim(sinks=[simulated])
            monkeypatch.setattr(hbond_paths, "_materialize_geometry_positions", inspect_sample)
            sim.run(2)
            mx.eval(sim.state.positions, baseline.state.positions)
            mx.synchronize()
            np.testing.assert_array_equal(sim.state.positions, baseline.state.positions)
        finally:
            mx.set_cache_limit(old)
    assert [size for size, _ in transfers] == [5 * 12] * 3
    assert max(usage for _, usage in transfers) > 0
    assert simulated.summary().path.hits == 2
    assert simulated.summary().unresolved == 1


def test_unsupported_staged_runners_refuse_before_minimization_or_file_creation(
    monkeypatch, tmp_path
):
    from mlx_atomistic import protocols, run_minimize_then_nvt
    from mlx_atomistic.prep import run_mlx, synthetic_prepared_system

    paths = OnlineHBondPaths(_query())

    def forbidden(*args, **kwargs):
        pytest.fail("started minimization")

    monkeypatch.setattr(protocols, "minimize_energy", forbidden)
    with pytest.raises(ValueError, match="Simulation.run"):
        run_minimize_then_nvt(*_inputs(), np.ones(5), LennardJonesPotential(), reporters=paths)
    with pytest.raises(ValueError, match="Simulation.run"):
        run_mlx(synthetic_prepared_system(), reporters=[paths], dcd_out=tmp_path / "samples.dcd")
    assert list(tmp_path.iterdir()) == []
    assert paths.summary().observed == 0


def test_nonfinite_md_sample_preserves_integrator_error_type():
    from types import SimpleNamespace

    xyz, _ = _inputs()
    xyz[2, 0] = np.nan
    online = OnlineHBondPaths(_query())
    with pytest.raises(ValueError, match="finite"):
        online.observe_frame(xyz, step=0)
    event = SimpleNamespace(
        event_type="sample", step=0, cell=None, state=SimpleNamespace(positions=xyz)
    )
    with pytest.raises(FloatingPointError, match="finite"):
        online(event)
    assert online.summary().observed == 0


def test_sequential_observers_reserve_the_largest_workspace_once(monkeypatch):
    small, large = _query(max_paths=2), _query(max_paths=20)
    params = dict(
        n_atoms=5, cell=None, start_step=0, steps=1, sample_interval=1, include_initial=True
    )
    size = OnlineHBondPaths(large)._md_sample_workspace(**params)[1]
    original = _admission.admit
    grants = []

    def record(*args, **kwargs):
        grants.append(kwargs["additional_bytes"])
        return original(*args, **kwargs)

    monkeypatch.setattr(_admission, "admit", record)
    for reporters in ([lambda event: None], [OnlineHBondPaths(small), OnlineHBondPaths(large)]):
        simulate_nve(
            *_inputs(),
            force_terms=LennardJonesPotential(epsilon=0),
            config=SimulationConfig(steps=1),
            reporters=reporters,
        )
    assert len(grants) == 2 and grants[1] - grants[0] == size
