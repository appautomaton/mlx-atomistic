from dataclasses import dataclass, replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.artifacts import MLXCompatibilityError, validate_mlx_compatibility
from mlx_atomistic.forcefields import NonbondedPotential
from mlx_atomistic.md import SimulationConfig, SimulationState
from mlx_atomistic.replica_exchange import (
    simulate_replica_exchange,
    temperature_exchange_probability,
)


@dataclass(frozen=True)
class HarmonicWell:
    k: float = 1.0
    name: str = "harmonic"
    supports_virial: bool = True

    def energy_forces(self, positions, cell=None, pairs=None):
        del cell, pairs
        positions = mx.array(positions)
        return 0.5 * self.k * mx.sum(positions * positions), -self.k * positions


def _state(x):
    positions = mx.array([[x, 0.0, 0.0]], dtype=mx.float32)
    return SimulationState(
        positions=positions,
        velocities=mx.zeros_like(positions),
        masses=mx.array([1.0], dtype=mx.float32),
        forces=mx.zeros_like(positions),
    )


def test_temperature_exchange_probability_matches_metropolis_formula():
    probability, log_acceptance = temperature_exchange_probability(
        energy_left=1.0,
        energy_right=3.0,
        beta_left=0.8,
        beta_right=0.2,
    )

    expected_log = (0.8 - 0.2) * (1.0 - 3.0)

    assert log_acceptance == pytest.approx(expected_log)
    assert probability == pytest.approx(np.exp(expected_log))


def test_exchange_histogram_proxy_satisfies_boltzmann_ratio():
    forward, _ = temperature_exchange_probability(
        energy_left=0.5,
        energy_right=2.0,
        beta_left=0.9,
        beta_right=0.3,
    )
    reverse, _ = temperature_exchange_probability(
        energy_left=2.0,
        energy_right=0.5,
        beta_left=0.9,
        beta_right=0.3,
    )

    expected_ratio = np.exp((0.9 - 0.3) * (0.5 - 2.0))

    assert forward / reverse == pytest.approx(expected_ratio)


def test_simulate_replica_exchange_swaps_adjacent_temperature_replicas():
    result = simulate_replica_exchange(
        [_state(2.0), _state(0.0)],
        HarmonicWell(),
        temperatures=[1.0, 2.0],
        config=SimulationConfig(dt=0.001, steps=1, sample_interval=1, diagnostic_interval=1),
        swap_interval=1,
        thermostat_friction=0.0,
        seed=7,
    )

    assert len(result.replica_states) == 2
    assert len(result.swap_attempts) == 1
    assert result.accepted_swaps == 1
    np.testing.assert_array_equal(np.asarray(result.state_index_history[-1]), np.array([1, 0]))
    assert np.asarray(result.energy_history).shape == (2, 2)


def test_simulate_replica_exchange_accepts_lambda_scaled_hamiltonians():
    term = NonbondedPotential(
        sigma=[1.0, 1.0],
        epsilon=[0.2, 0.2],
        charges=[0.5, -0.5],
        cutoff=None,
        lj_shift=False,
    )
    state_a = SimulationState(
        positions=mx.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]], dtype=mx.float32),
        velocities=mx.zeros((2, 3), dtype=mx.float32),
        masses=mx.ones((2,), dtype=mx.float32),
        forces=mx.zeros((2, 3), dtype=mx.float32),
    )
    state_b = SimulationState(
        positions=mx.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]], dtype=mx.float32),
        velocities=mx.zeros((2, 3), dtype=mx.float32),
        masses=mx.ones((2,), dtype=mx.float32),
        forces=mx.zeros((2, 3), dtype=mx.float32),
    )

    result = simulate_replica_exchange(
        [state_a, state_b],
        term,
        temperatures=[1.0, 1.0],
        lambdas=[1.0, 0.5],
        config=SimulationConfig(dt=0.001, steps=1, sample_interval=1, diagnostic_interval=1),
        swap_interval=1,
        thermostat_friction=0.0,
        seed=3,
    )

    assert result.lambdas == (1.0, 0.5)
    assert len(result.swap_attempts) == 1
    assert np.isfinite(np.asarray(result.energy_history)).all()


def test_simulate_replica_exchange_accepts_shared_multi_term_hamiltonian_matching_replica_count():
    result = simulate_replica_exchange(
        [_state(1.0), _state(0.0)],
        [HarmonicWell(k=1.0), HarmonicWell(k=0.1)],
        temperatures=[1.0, 1.0],
        config=SimulationConfig(dt=0.001, steps=1),
        swap_interval=1,
        thermostat_friction=0.0,
        seed=5,
    )

    assert len(result.swap_attempts) == 1
    assert np.isfinite(np.asarray(result.energy_history)).all()


def test_simulate_replica_exchange_accepts_explicit_single_term_hamiltonians():
    result = simulate_replica_exchange(
        [_state(1.0), _state(0.0)],
        [(HarmonicWell(k=1.0),), (HarmonicWell(k=0.5),)],
        temperatures=[1.0, 1.0],
        config=SimulationConfig(dt=0.001, steps=1),
        swap_interval=1,
        thermostat_friction=0.0,
        seed=5,
    )

    assert len(result.swap_attempts) == 1
    assert np.isfinite(np.asarray(result.energy_history)).all()


def test_simulate_replica_exchange_fails_closed_for_unsupported_runtime_inputs():
    with pytest.raises(ValueError, match="neighbor_manager"):
        simulate_replica_exchange(
            [_state(1.0), _state(0.0)],
            HarmonicWell(),
            temperatures=[1.0, 1.0],
            config=SimulationConfig(dt=0.001, steps=1),
            neighbor_manager=object(),
        )


def test_simulate_replica_exchange_uses_odd_even_swap_pairing():
    result = simulate_replica_exchange(
        [_state(3.0), _state(2.0), _state(0.0)],
        HarmonicWell(),
        temperatures=[1.0, 2.0, 3.0],
        config=SimulationConfig(dt=0.001, steps=2),
        swap_interval=1,
        thermostat_friction=0.0,
        seed=7,
    )

    assert [(attempt.step, attempt.left, attempt.right) for attempt in result.swap_attempts] == [
        (1, 0, 1),
        (2, 1, 2),
    ]


def test_artifact_accepts_replica_exchange_metadata():
    metadata = {
        "compatibility_report": {
            "production_force_field": False,
            "supported_terms": ["replica_exchange"],
            "required_terms": ["replica_exchange"],
            "unsupported_terms": [],
        },
        "replica_exchange": {
            "swap_interval": 10,
            "temperatures": [300.0, 310.0],
            "lambdas": [1.0, 0.5],
        },
    }

    assert validate_mlx_compatibility(metadata, require_production=False) is None


def test_artifact_rejects_invalid_replica_exchange_metadata():
    metadata = {
        "compatibility_report": {
            "production_force_field": False,
            "supported_terms": ["replica_exchange"],
            "required_terms": ["replica_exchange"],
            "unsupported_terms": [],
        },
        "replica_exchange": "enabled",
    }

    with pytest.raises(MLXCompatibilityError, match="replica_exchange metadata"):
        validate_mlx_compatibility(metadata, require_production=False)


@pytest.mark.parametrize(
    "replica_exchange",
    [
        {"swap_interval": 0, "temperatures": [300.0, 310.0]},
        {"swap_interval": 1.5, "temperatures": [300.0, 310.0]},
        {"swap_interval": 10, "temperatures": [300.0, -1.0]},
        {"swap_interval": 10, "temperatures": [300.0]},
        {"swap_interval": 10, "temperatures": [300.0, 310.0], "lambdas": [1.2, 0.5]},
        {"swap_interval": 10, "temperatures": [300.0, 310.0], "lambdas": [1.0]},
    ],
)
def test_artifact_rejects_invalid_replica_exchange_ranges(replica_exchange):
    metadata = {
        "compatibility_report": {
            "production_force_field": False,
            "supported_terms": ["replica_exchange"],
            "required_terms": ["replica_exchange"],
            "unsupported_terms": [],
        },
        "replica_exchange": replica_exchange,
    }

    with pytest.raises(MLXCompatibilityError, match="replica_exchange"):
        validate_mlx_compatibility(metadata, require_production=False)


def test_temperature_remd_reuses_chunk_energies_and_skips_redundant_swap_evals():
    class CountingHarmonicWell:
        name = "counting_harmonic"
        supports_virial = True

        def __init__(self, k: float = 1.0) -> None:
            self.k = k
            self.calls = 0

        def energy_forces(self, positions, cell=None, pairs=None):
            del cell, pairs
            self.calls += 1
            positions = mx.array(positions)
            return 0.5 * self.k * mx.sum(positions * positions), -self.k * positions

    term = CountingHarmonicWell(k=1.0)
    result = simulate_replica_exchange(
        [_state(2.0), _state(0.0)],
        term,
        temperatures=[1.0, 2.0],
        config=SimulationConfig(
            dt=0.001,
            steps=1,
            sample_interval=1,
            diagnostic_interval=1,
            compile_force_evaluator=False,
        ),
        swap_interval=1,
        thermostat_friction=0.0,
        seed=7,
    )

    assert result.accepted_swaps == 1
    # 2 initial energies + 2 replicas * (step 0 + step 1 in simulate_nvt) = 6 calls total.
    # Previously: +2 discarded chunk energy recomputes + 2 cross evals + 2 swap force evals = 12.
    assert term.calls == 6
    # Swapped states retain exact forces matching their swapped positions.
    for state in result.replica_states:
        _, expected_forces = HarmonicWell(k=1.0).energy_forces(state.positions)
        np.testing.assert_allclose(
            np.asarray(state.forces),
            np.asarray(expected_forces),
            atol=1e-6,
        )


def test_accepted_swaps_rescale_velocities_to_the_new_temperature():
    """A state that moves from T = 1 to T = 4 must double its velocities."""

    @dataclass(frozen=True)
    class ZeroForce:
        name: str = "zero"

        def energy_forces(self, positions, cell=None, pairs=None):
            del cell, pairs
            return mx.sum(positions * 0.0), mx.zeros_like(positions)

    cold = replace(_state(0.0), velocities=mx.array([[1.0, -2.0, 0.5]]))
    hot = replace(_state(0.0), velocities=mx.array([[6.0, 2.0, -4.0]]))
    result = simulate_replica_exchange(
        [cold, hot],
        ZeroForce(),
        temperatures=[1.0, 4.0],
        config=SimulationConfig(dt=0.001, steps=1, sample_interval=1, diagnostic_interval=1),
        swap_interval=1,
        thermostat_friction=0.0,
        seed=7,
    )
    # Equal energies give an acceptance probability of one.
    assert result.accepted_swaps == 1
    np.testing.assert_array_equal(np.asarray(result.state_index_history[-1]), [1, 0])
    at_cold, at_hot = (np.asarray(state.velocities) for state in result.replica_states)
    np.testing.assert_allclose(at_cold, [[3.0, 1.0, -2.0]], rtol=1.0e-6)
    np.testing.assert_allclose(at_hot, [[2.0, -4.0, 1.0]], rtol=1.0e-6)


def test_hamiltonian_exchange_uses_each_well_at_the_position_of_the_other_replica():
    """Two wells at two temperatures give four different energies in the acceptance rule."""

    boltzmann, stiffness, temperatures, places = 0.5, (1.0, 3.0), (1.0, 4.0), (0.4, 1.0)
    result = simulate_replica_exchange(
        [_state(places[0]), _state(places[1])],
        [(HarmonicWell(k=stiffness[0]),), (HarmonicWell(k=stiffness[1]),)],
        temperatures=list(temperatures),
        # The step is too short to move an atom that starts at rest.
        config=SimulationConfig(dt=1.0e-6, steps=1, boltzmann_constant=boltzmann),
        swap_interval=1,
        thermostat_friction=0.0,
        seed=5,
    )

    def energy(well, place):
        return 0.5 * stiffness[well] * places[place] ** 2

    # log A = beta_0 [U_0(x_0) - U_0(x_1)] + beta_1 [U_1(x_1) - U_1(x_0)]
    expected = (energy(0, 0) - energy(0, 1)) / (boltzmann * temperatures[0])
    expected += (energy(1, 1) - energy(1, 0)) / (boltzmann * temperatures[1])
    assert expected == pytest.approx(-0.21)
    (attempt,) = result.swap_attempts
    assert attempt.log_acceptance == pytest.approx(expected, abs=1.0e-6)
    assert attempt.probability == pytest.approx(np.exp(expected), abs=1.0e-6)
    assert attempt.accepted == (attempt.random_value < np.exp(expected))
