"""Direct MD and minimization admission with small in-memory CPU workloads."""

from io import BytesIO

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission, md
from mlx_atomistic.core import Cell
from mlx_atomistic.io import RuntimeTraceReporter, StreamingDCDReporter
from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.nonbonded import estimate_dense_nonbonded_bytes

_POSITIONS = np.array([[1.0, 1.0, 1.0], [2.0, 1.0, 1.0]], dtype=np.float32)
_VELOCITIES = np.zeros_like(_POSITIONS)


class _HarmonicWell:
    def energy_forces(self, positions, cell=None, pairs=None):
        return 0.5 * mx.sum(positions * positions), -positions


class _UnexpectedForce:
    def energy_forces(self, positions, cell=None, pairs=None):
        pytest.fail("force evaluation ran before admission")


@pytest.fixture
def grants(monkeypatch):
    issued = []

    def grant(*, additional_bytes):
        assert additional_bytes > 0
        issued.append(additional_bytes)
        return additional_bytes

    monkeypatch.setattr(_admission, "admit", grant)
    return issued


@pytest.mark.parametrize("ensemble", ["nve", "nvt", "npt", "minimize"])
def test_denial_precedes_first_force(ensemble, monkeypatch):
    def deny(*, additional_bytes):
        assert additional_bytes > 0
        raise MemoryError("test budget exhausted")

    monkeypatch.setattr(_admission, "admit", deny)
    force = _UnexpectedForce()
    with pytest.raises(MemoryError, match="test budget exhausted"):
        if ensemble == "minimize":
            minimize_energy(_POSITIONS, force, max_steps=2, record_trajectory=True)
        else:
            run = getattr(md, f"simulate_{ensemble}")
            run(
                _POSITIONS, _VELOCITIES, cell=Cell.cubic(8), force_terms=force,
                config=md.SimulationConfig(steps=2),
            )


def test_npt_admits_once_and_private_segments_preserve_results(grants):
    options = dict(
        cell=Cell.cubic(8),
        force_terms=_HarmonicWell(),
        thermostat=md.LangevinThermostat(friction=0.5, seed=4),
        barostat=md.MonteCarloBarostat(interval=2, seed=6),
        config=md.SimulationConfig(steps=5, sample_interval=3, diagnostic_interval=2),
    )
    direct = md.simulate_npt(_POSITIONS, _VELOCITIES, **options)
    assert len(grants) == 1
    assert direct.barostat_attempts == 2
    np.testing.assert_array_equal(direct.sampled_steps, [0, 3, 5])

    private = md._simulate_npt(_POSITIONS, _VELOCITIES, **options)
    assert len(grants) == 1
    np.testing.assert_array_equal(direct.final_state.positions, private.final_state.positions)
    np.testing.assert_array_equal(direct.cell_matrix, private.cell_matrix)


def test_nve_frames_include_initial_and_off_stride_final_step(grants):
    def run(steps, retain):
        return md.simulate_nve(
            _POSITIONS, _VELOCITIES, force_terms=_HarmonicWell(),
            config=md.SimulationConfig(
                initial_step=1, steps=steps, sample_interval=4,
                retain_sampled_frames=retain, retain_diagnostics=False,
            ),
        )

    assert run(0, False).sampled_steps.size == 0
    np.testing.assert_array_equal(run(0, True).sampled_steps, [1])
    assert run(5, False).sampled_steps.size == 0
    np.testing.assert_array_equal(run(5, True).sampled_steps, [1, 4, 6])
    no_frames, initial, streamed, retained = grants
    assert retained - streamed == 3 * (initial - no_frames) > 0


def test_lj_projection_distinguishes_dense_tiled_and_neighbor_paths(grants):
    cell = Cell.cubic(8)
    config = md.SimulationConfig.production(steps=0, dt=0.001)
    for term, manager in (
        (md.LennardJonesPotential(), None),
        (md.LennardJonesPotential(memory_budget_bytes=1, tile_size=1), None),
        (md.LennardJonesPotential(), NeighborListManager(cell, cutoff=2.5)),
    ):
        md.simulate_nve(
            _POSITIONS, _VELOCITIES, cell=cell, config=config,
            force_terms=term, neighbor_manager=manager,
        )
    dense, tiled, neighbors = grants
    expected = estimate_dense_nonbonded_bytes(len(_POSITIONS), components="lj")
    assert dense == neighbors + expected
    assert tiled == neighbors + expected // 2


def test_nvt_reserves_collecting_reporter_output_without_retaining_frames(grants):
    config = md.SimulationConfig.production(
        steps=6, dt=0.001, sample_interval=2, diagnostic_interval=2,
    )
    trace = RuntimeTraceReporter(include_diagnostics=False)
    with StreamingDCDReporter(BytesIO()) as dcd:
        result = md.simulate_nvt(
            _POSITIONS, _VELOCITIES, force_terms=_HarmonicWell(), config=config, reporters=dcd,
        )
        assert dcd.frame_count == 4
    combined = md.simulate_nvt(
        _POSITIONS, _VELOCITIES, force_terms=_HarmonicWell(), config=config, reporters=trace,
    )
    streamed = md.simulate_nvt(
        _POSITIONS, _VELOCITIES, force_terms=_HarmonicWell(),
        config=config, reporters=lambda event: None,
    )
    assert all(r.sampled_steps.size == 0 for r in (result, combined, streamed))
    assert [event["step"] for event in trace.events] == [0, 2, 4, 6]
    assert len(grants) == 3
    assert grants[0] > grants[2]
    assert grants[1] > grants[2]


def test_minimization_reserves_selected_history_and_preserves_final_state(grants):
    options = dict(max_steps=3, step_size=0.1, method="steepest-descent")
    plain = minimize_energy(_POSITIONS, _HarmonicWell(), **options)
    recorded = minimize_energy(_POSITIONS, _HarmonicWell(), record_trajectory=True, **options)
    assert len(grants) == 2 and grants[1] > grants[0]
    assert plain.positions_history is None
    assert recorded.positions_history.shape == (4, 2, 3)
    np.testing.assert_array_equal(plain.positions, recorded.positions_history[-1])


def test_standalone_pair_workspace_uses_actual_tile_shape(grants):
    from mlx_atomistic.nonbonded import _check_pair_workspace

    _check_pair_workspace(5000, components="lj", tile_size=128, topology=None)
    assert grants == [5000 * 128 * 14 * 4]
    _check_pair_workspace(5000, components="lj", tile_size=5000, topology=None)
    assert grants[-1] == 5000 * 5000 * 14 * 4


def test_neb_forecast_rejects_large_history_before_first_force(monkeypatch):
    from mlx_atomistic.neb import NEBConfig, run_neb

    requests = []

    def deny(*, additional_bytes):
        requests.append(additional_bytes)
        raise MemoryError("shape only")

    monkeypatch.setattr(_admission, "admit", deny)
    for history in (False, True):
        with pytest.raises(MemoryError, match="shape only"):
            run_neb(
                np.zeros((5, 2, 3), dtype=np.float32),
                _UnexpectedForce(),
                config=NEBConfig(max_steps=10**7, record_history=history),
            )
    assert len(requests) == 2 and requests[0] < 4096 and requests[1] > 1 << 30
