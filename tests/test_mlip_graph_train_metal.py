"""Training of MACE on Metal: agreement with FP64, restart, compiled shapes, energy conservation.

Run with ``--run-gpu``. The limits are in ``tests/helpers/mace_training_gate_limits.py``.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.core import Cell, _stricter_limit
from mlx_atomistic.mace import MACEConfig, MACEForceTerm, MACEModel
from mlx_atomistic.md import SimulationConfig, simulate_nve
from mlx_atomistic.mlip_frames import frame_statistics
from mlx_atomistic.mlip_graph_train import PotentialTrainingConfig, train_potential
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K
from tests.helpers import mace_training_gate_limits as limits
from tests.helpers.mace_cases import on_cpu, small_config
from tests.helpers.mace_gate_limits import check
from tests.helpers.metal import metal_device
from tests.helpers.pet_statistics import fit_drift
from tests.helpers.training_cases import FCC, lennard_jones, rattled_frames

pytestmark = pytest.mark.gpu


@pytest.fixture(autouse=True)
def metal(monkeypatch):
    """Make Metal the default device and limit the memory that MLX keeps for reuse."""
    with metal_device(monkeypatch), _stricter_limit(mx.set_cache_limit, 1_000_000_000):
        yield


@pytest.fixture(scope="module")
def argon_frames():
    """Label rattled crystals of a Lennard-Jones solid."""

    def potential(positions, cell):
        return lennard_jones(positions, cell, 4.0, epsilon=0.05, sigma=2.5)

    return rattled_frames(potential, FCC, 4.0, 18, count=48, spread=0.10, seed=2)


def argon_config(frames, **settings):
    return MACEConfig(**frame_statistics(frames, cutoff=4.0).settings(), **settings)


def test_training_on_metal_follows_the_fp64_run(tmp_path, argon_frames):
    """Compiled steps with averages and AMSGrad give the FP64 weights.

    A second run with a restart gives the same bits, because the kernels add in a fixed order.
    """
    config = argon_config(argon_frames, channels=16, radial_widths=(16, 16))
    settings = PotentialTrainingConfig(epochs=2, batch_size=4)
    start = {k: np.array(v) for k, v in MACEModel(config, seed=2).parameters.items()}

    def trained(dtype, stops=(None,)):
        for stop in stops:
            model = MACEModel(config, parameters=start, dtype=dtype)
            train_potential(
                model,
                argon_frames,
                config=settings,
                checkpoint=tmp_path / "run.safetensors" if len(stops) > 1 else None,
                on_step=lambda progress, stop=stop: progress.step == stop,
            )
        return {name: np.array(v, dtype=np.float64) for name, v in model.parameters.items()}

    expected = on_cpu(trained, mx.float64)
    first, second = trained(mx.float32), trained(mx.float32, stops=(7, None))
    for name, value in expected.items():
        np.testing.assert_array_equal(first[name], second[name], err_msg=name)
        change = np.linalg.norm(value - start[name])
        error = np.linalg.norm(first[name] - value) / change
        assert error <= limits.G4_PARAMETER_GRADIENT_RELATIVE, name


def test_new_frames_reuse_the_compiled_step(monkeypatch, argon_frames):
    """Batches have few shapes, so MLX traces the model only once for each of them."""
    traces = []
    evaluate_model = MACEModel.atomic_energies

    def traced(self, parameters, species, pairs, vectors):
        traces.append(vectors.shape)
        return evaluate_model(self, parameters, species, pairs, vectors)

    monkeypatch.setattr(MACEModel, "atomic_energies", traced)
    model = MACEModel(small_config(elements=(18,), reference_energies=(0.0,)))
    result = train_potential(
        model, argon_frames, config=PotentialTrainingConfig(epochs=3, batch_size=5)
    )
    assert result.steps == 30
    assert len(traces) == len(set(traces)) <= 2


def test_gate_6_energy_conservation(argon_frames):
    """Run a trained model at constant energy with two time steps, as in PET gate P8."""
    config = argon_config(argon_frames, channels=32, l_max=2, radial_widths=(32, 32))
    model = MACEModel(config, seed=0)
    settings = PotentialTrainingConfig(epochs=100, batch_size=4)
    history = train_potential(model, argon_frames, config=settings).history
    print(f"\n  force error {history[-1]['training_force_rmse']:.4f} eV/A", end="")
    corners = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing="ij"), -1).reshape(-1, 1, 3)
    positions, cell = 4.0 * (corners + FCC).reshape(-1, 3), 12.0 * np.eye(3)
    count, mass, temperature = len(positions), 39.948, 200.0
    velocities = np.random.default_rng(3).standard_normal((count, 3))
    velocities -= velocities.mean(axis=0)
    target = 1.5 * (count - 1) * BOLTZMANN_CONSTANT_KJ_MOL_K * temperature
    velocities *= np.sqrt(target / (0.005 * mass * np.sum(velocities**2)))
    term = MACEForceTerm(model, np.full(count, 18))

    def run(positions, velocities, time_step, picoseconds):
        rows = []

        def record(event):
            if event.event_type == "diagnostic":
                kinetic = 0.005 * mass * np.sum(np.array(event.state.velocities, np.float64) ** 2)
                potential = np.sum(term.per_atom_energies(event.state.positions, Cell(cell)))
                rows.append((event.step * time_step, potential + kinetic, kinetic))

        steps = round(picoseconds / time_step)
        state = simulate_nve(
            mx.array(positions, dtype=mx.float32),
            mx.array(velocities, dtype=mx.float32),
            masses=np.full(count, mass),
            cell=Cell(cell),
            force_terms=term,
            reporters=record,
            config=SimulationConfig(
                steps=steps,
                dt=time_step,
                kinetic_energy_scale=0.01,
                force_to_acceleration_scale=100.0,
                boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
                sample_interval=steps,
                diagnostic_interval=round(0.02 / time_step),
                retain_sampled_frames=False,
            ),
        ).final_state
        return np.array(state.positions), np.array(state.velocities), np.array(rows)

    *start, _ = run(positions, velocities, 0.002, 1.0)
    spreads = []
    for time_step in (0.004, 0.002):
        rebuilds = term._graphs.rebuild_count
        _, _, rows = run(*start, time_step, 8.0)
        slope, bound, spread = fit_drift(rows[:, 0], rows[:, 1], 20)
        spreads.append(spread)
        warm = rows[:, 2].mean() / (1.5 * (count - 1) * BOLTZMANN_CONSTANT_KJ_MOL_K)
        check(
            f"{1e3 * time_step:.0f} fs at {warm:.0f} K, drift {slope / count:+.1e}, "
            f"{term._graphs.rebuild_count - rebuilds} rebuilds, bound per atom",
            bound / count,
            limits.G6_DRIFT_BOUND_PER_ATOM,
        )
    print(f"\n  fluctuation ratio {spreads[0] / spreads[1]:.2f}, 4 for a second-order method")
