from dataclasses import dataclass, replace

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.md as md_mod
import mlx_atomistic.neighbors as neighbors_mod
from mlx_atomistic import _admission
from mlx_atomistic.artifacts import MLXCompatibilityError, validate_mlx_compatibility
from mlx_atomistic.constraints import (
    CompositeConstraints,
    DistanceConstraints,
    SettleWaterConstraints,
)
from mlx_atomistic.core import Cell
from mlx_atomistic.enhanced_sampling.alchemical import (
    AlchemicalState,
    build_alchemical_force_terms,
)
from mlx_atomistic.forcefields import NonbondedPotential, PMEConfig
from mlx_atomistic.lj import LennardJonesPotential
from mlx_atomistic.md import SimulationConfig, SimulationState
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.replica_exchange import (
    metropolis_acceptance_probability,
    replica_exchange_initial_state,
    simulate_replica_exchange,
    temperature_exchange_probability,
)
from tests.helpers.metal import metal_device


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
    # 2 initial energy+force evaluations + 2 replicas * 1 step in _simulate_nvt = 4 calls total.
    # Step 0 reuses initial_forces and same-term swaps reuse chunk energies and forces.
    assert term.calls == 4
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


def test_simulate_replica_exchange_rejects_virtual_sites():
    with pytest.raises(ValueError, match="virtual_sites"):
        simulate_replica_exchange(
            [_state(1.0), _state(0.0)],
            HarmonicWell(),
            temperatures=[1.0, 2.0],
            config=SimulationConfig(
                dt=0.001,
                steps=1,
                virtual_sites=object(),  # type: ignore[arg-type]
            ),
        )


def test_simulate_replica_exchange_carries_prng_without_linear_advance_and_is_deterministic(
    monkeypatch: pytest.MonkeyPatch,
):
    import mlx_atomistic.md as md_mod

    def _forbid_advance(*_args, **_kwargs):
        raise AssertionError("_advance_prng_key must not run across REMD swap rounds")

    monkeypatch.setattr(md_mod, "_advance_prng_key", _forbid_advance)

    states = [_state(0.5), _state(0.5), _state(0.5)]
    config = SimulationConfig(
        dt=0.01,
        steps=12,
        sample_interval=1,
        diagnostic_interval=1,
        evaluation_interval=4,
    )
    first = simulate_replica_exchange(
        states,
        HarmonicWell(k=1.0),
        temperatures=[1.0, 1.0, 1.0],
        config=config,
        swap_interval=2,
        thermostat_friction=2.0,
        seed=42,
    )
    second = simulate_replica_exchange(
        states,
        HarmonicWell(k=1.0),
        temperatures=[1.0, 1.0, 1.0],
        config=config,
        swap_interval=2,
        thermostat_friction=2.0,
        seed=42,
    )

    np.testing.assert_allclose(
        np.asarray(first.energy_history),
        np.asarray(second.energy_history),
        atol=1e-7,
    )
    np.testing.assert_array_equal(
        np.asarray(first.state_index_history),
        np.asarray(second.state_index_history),
    )
    for left, right in zip(first.replica_states, second.replica_states, strict=True):
        np.testing.assert_allclose(
            np.asarray(left.positions),
            np.asarray(right.positions),
            atol=1e-7,
        )
        np.testing.assert_allclose(
            np.asarray(left.velocities),
            np.asarray(right.velocities),
            atol=1e-7,
        )

    # Identical starting states at equal temperature must diverge under split replica keys.
    pos_0 = np.asarray(first.replica_states[0].positions)
    pos_1 = np.asarray(first.replica_states[1].positions)
    pos_2 = np.asarray(first.replica_states[2].positions)
    assert not np.allclose(pos_0, pos_1)
    assert not np.allclose(pos_1, pos_2)

    # seed=None uses independent random keys and also avoids _advance_prng_key.
    unseeded = simulate_replica_exchange(
        [_state(0.5), _state(0.5)],
        HarmonicWell(k=1.0),
        temperatures=[1.0, 1.5],
        config=SimulationConfig(dt=0.01, steps=4),
        swap_interval=2,
        thermostat_friction=1.0,
        seed=None,
    )
    assert np.isfinite(np.asarray(unseeded.energy_history)).all()


def test_simulate_replica_exchange_multi_round_flags_force_reuse_and_hamiltonian_swaps(
    monkeypatch: pytest.MonkeyPatch,
):
    import mlx_atomistic.replica_exchange as remd_mod

    observed_chunks: list[dict[str, object]] = []
    orig_sim_nvt = remd_mod._simulate_nvt

    def _spy_sim_nvt(*args, **kwargs):
        chunk_cfg = kwargs["config"]
        observed_chunks.append(
            {
                "retain_sampled_frames": chunk_cfg.retain_sampled_frames,
                "retain_diagnostics": chunk_cfg.retain_diagnostics,
                "record_initial_frame": kwargs["record_initial_frame"],
                "record_final_frame_always": kwargs["record_final_frame_always"],
                "resumed_boundary": kwargs["resumed_boundary"],
                "has_initial_forces": kwargs["initial_forces"] is not None,
                "carry_id": id(kwargs["segment_carry"]),
            }
        )
        return orig_sim_nvt(*args, **kwargs)

    monkeypatch.setattr(remd_mod, "_simulate_nvt", _spy_sim_nvt)

    class CountingWell:
        name = "counting"
        supports_virial = True

        def __init__(self, k: float) -> None:
            self.k = k
            self.calls = 0

        def energy_forces(self, positions, cell=None, pairs=None):
            del cell, pairs
            self.calls += 1
            pos = mx.array(positions)
            return 0.5 * self.k * mx.sum(pos * pos), -self.k * pos

    shared_term = CountingWell(k=1.0)
    t_remd = simulate_replica_exchange(
        [_state(2.0), _state(0.0)],
        shared_term,
        temperatures=[1.0, 2.0],
        config=SimulationConfig(dt=0.001, steps=3, compile_force_evaluator=False),
        swap_interval=1,
        thermostat_friction=0.5,
        seed=7,
    )
    assert len(observed_chunks) == 6
    assert all(
        chunk["retain_sampled_frames"] is False
        and chunk["retain_diagnostics"] is False
        and chunk["record_initial_frame"] is False
        and chunk["record_final_frame_always"] is True
        and chunk["resumed_boundary"] is True
        and chunk["has_initial_forces"] is True
        for chunk in observed_chunks
    )
    # Two persistent _NVTSegmentCarry objects are reused across all 3 swap rounds.
    assert len({chunk["carry_id"] for chunk in observed_chunks}) == 2
    # 2 initial calls + 3 rounds * 2 replicas * 1 step = 8 calls total.
    assert shared_term.calls == 8
    assert t_remd.accepted_swaps >= 1

    # Multi-round Hamiltonian REMD keeps forces and energies synced with each slot after swaps.
    well_a = HarmonicWell(k=1.0)
    well_b = HarmonicWell(k=4.0)
    h_remd = simulate_replica_exchange(
        [_state(0.0), _state(2.0)],
        [(well_a,), (well_b,)],
        temperatures=[1.0, 1.0],
        config=SimulationConfig(dt=0.001, steps=3, compile_force_evaluator=False),
        swap_interval=1,
        thermostat_friction=0.5,
        seed=7,
    )
    assert h_remd.accepted_swaps >= 1
    assert h_remd.swap_attempts[0].accepted is True
    for slot_index, (state, well) in enumerate(
        zip(h_remd.replica_states, (well_a, well_b), strict=True)
    ):
        expected_energy, expected_forces = well.energy_forces(state.positions)
        np.testing.assert_allclose(
            np.asarray(state.forces),
            np.asarray(expected_forces),
            atol=1e-6,
        )
        assert float(np.asarray(h_remd.energy_history[-1, slot_index])) == pytest.approx(
            float(np.asarray(expected_energy)),
            abs=1e-6,
        )


def test_simulate_replica_exchange_zero_steps_evaluates_initial_forces():
    result = simulate_replica_exchange(
        [_state(1.5), _state(-0.5)],
        HarmonicWell(k=2.0),
        temperatures=[1.0, 2.0],
        config=SimulationConfig(dt=0.001, steps=0),
        swap_interval=1,
        seed=3,
    )
    assert result.swap_attempts == ()
    assert result.accepted_swaps == 0
    assert np.asarray(result.energy_history).shape == (1, 2)
    assert np.asarray(result.state_index_history).shape == (1, 2)
    for state in result.replica_states:
        _, expected_forces = HarmonicWell(k=2.0).energy_forces(state.positions)
        np.testing.assert_allclose(
            np.asarray(state.forces),
            np.asarray(expected_forces),
            atol=1e-6,
        )


def test_simulate_replica_exchange_validates_initial_step_and_time():
    mismatched_step = replace(_state(1.0), step=2)
    with pytest.raises(ValueError, match=r"state\.step"):
        simulate_replica_exchange(
            [mismatched_step, _state(0.0)],
            HarmonicWell(),
            temperatures=[1.0, 2.0],
            config=SimulationConfig(dt=0.001, steps=1, initial_step=0, initial_time=0.0),
        )

    mismatched_time = replace(_state(0.0), time=0.5)
    with pytest.raises(ValueError, match=r"state\.time"):
        simulate_replica_exchange(
            [_state(1.0), mismatched_time],
            HarmonicWell(),
            temperatures=[1.0, 2.0],
            config=SimulationConfig(dt=0.001, steps=1, initial_step=0, initial_time=0.0),
        )

    nan_time = replace(_state(0.0), time=float("nan"))
    with pytest.raises(ValueError, match=r"state\.time"):
        simulate_replica_exchange(
            [_state(1.0), nan_time],
            HarmonicWell(),
            temperatures=[1.0, 2.0],
            config=SimulationConfig(dt=0.001, steps=1, initial_step=0, initial_time=0.0),
        )

    # Matching non-zero initial_step and initial_time run cleanly and align swap step numbers.
    aligned = [
        replace(_state(2.0), step=5, time=0.005),
        replace(_state(1.0), step=5, time=0.005),
        replace(_state(0.0), step=5, time=0.005),
    ]
    res = simulate_replica_exchange(
        aligned,
        HarmonicWell(),
        temperatures=[1.0, 2.0, 3.0],
        config=SimulationConfig(dt=0.001, steps=2, initial_step=5, initial_time=0.005),
        swap_interval=1,
        thermostat_friction=0.0,
        seed=7,
    )
    assert [attempt.step for attempt in res.swap_attempts] == [6, 7]
    assert all(state.step == 7 for state in res.replica_states)
    assert all(state.time == pytest.approx(0.007, abs=1e-12) for state in res.replica_states)


@pytest.mark.parametrize(
    ("arg_index", "bad_value"),
    [
        (0, float("nan")),
        (0, float("inf")),
        (0, float("-inf")),
        (1, float("nan")),
        (1, float("inf")),
        (1, float("-inf")),
        (2, float("nan")),
        (2, float("-inf")),
        (3, float("nan")),
        (3, float("-inf")),
    ],
)
def test_metropolis_acceptance_probability_rejects_nonfinite_energies(arg_index, bad_value):
    args = [1.0, 2.0, 1.5, 1.2]
    args[arg_index] = bad_value
    with pytest.raises(ValueError, match="must be finite"):
        metropolis_acceptance_probability(*args, 0.8, 0.4)


@pytest.mark.parametrize(
    "cross_pair",
    [(float("inf"), 1.2), (1.5, float("inf")), (float("inf"), float("inf"))],
)
def test_metropolis_acceptance_probability_rejects_swap_on_pos_inf_cross_energy(cross_pair):
    prob, log_acc = metropolis_acceptance_probability(
        1.0,
        2.0,
        cross_pair[0],
        cross_pair[1],
        0.8,
        0.4,
    )
    assert prob == 0.0
    assert log_acc == float("-inf")


@pytest.mark.parametrize("bad_beta", [float("nan"), float("inf"), float("-inf"), 0.0, -0.5])
def test_metropolis_acceptance_probability_rejects_invalid_betas(bad_beta):
    with pytest.raises(ValueError, match="beta_left"):
        metropolis_acceptance_probability(1.0, 2.0, 1.5, 1.2, bad_beta, 0.4)
    with pytest.raises(ValueError, match="beta_right"):
        metropolis_acceptance_probability(1.0, 2.0, 1.5, 1.2, 0.8, bad_beta)


def test_metropolis_acceptance_probability_controls_and_overflow_rejection():
    prob_accept, log_accept = metropolis_acceptance_probability(3.0, 1.0, 1.0, 3.0, 0.8, 0.2)
    assert log_accept == pytest.approx(1.2)
    assert prob_accept == pytest.approx(1.0)

    prob_reject, log_reject = metropolis_acceptance_probability(1.0, 3.0, 3.0, 1.0, 0.8, 0.2)
    assert log_reject == pytest.approx(-1.2)
    assert prob_reject == pytest.approx(np.exp(-1.2))

    # Very negative finite log acceptance underflows cleanly to zero probability.
    prob_zero, log_zero = metropolis_acceptance_probability(0.0, 0.0, 1e4, 0.0, 1.0, 1.0)
    assert log_zero == pytest.approx(-1e4)
    assert prob_zero == 0.0

    # Overflowing log acceptance from extreme finite inputs is rejected.
    with pytest.raises(ValueError, match="log_acceptance must be finite"):
        metropolis_acceptance_probability(1e308, 0.0, -1e308, 0.0, 10.0, 1.0)

    with pytest.raises(ValueError, match="must be finite"):
        temperature_exchange_probability(float("nan"), 1.0, 0.8, 0.2)


def test_simulate_replica_exchange_rejects_nonfinite_initial_states():
    nan_pos = replace(_state(0.0), positions=mx.array([[float("nan"), 0.0, 0.0]], dtype=mx.float32))
    with pytest.raises(ValueError, match=r"replica 1.*initial setup.*positions"):
        simulate_replica_exchange(
            [_state(1.0), nan_pos],
            HarmonicWell(),
            temperatures=[1.0, 2.0],
            config=SimulationConfig(dt=0.001, steps=0),
        )

    inf_vel = replace(
        _state(0.0),
        velocities=mx.array([[float("inf"), 0.0, 0.0]], dtype=mx.float32),
    )
    with pytest.raises(ValueError, match=r"replica 0.*initial setup.*velocities"):
        simulate_replica_exchange(
            [inf_vel, _state(1.0)],
            HarmonicWell(),
            temperatures=[1.0, 2.0],
            config=SimulationConfig(dt=0.001, steps=2),
            swap_interval=1,
        )

    overflow_vel = replace(_state(0.0), velocities=mx.array([[1e25, 0.0, 0.0]], dtype=mx.float32))
    with pytest.raises(ValueError, match=r"replica 1.*initial setup.*kinetic_energy"):
        simulate_replica_exchange(
            [_state(1.0), overflow_vel],
            HarmonicWell(),
            temperatures=[1.0, 2.0],
            config=SimulationConfig(dt=0.001, steps=1),
            swap_interval=1,
        )

    nan_mass = replace(_state(0.0), masses=mx.array([float("nan")], dtype=mx.float32))
    with pytest.raises(ValueError, match=r"replica 1.*initial setup.*masses"):
        simulate_replica_exchange(
            [_state(1.0), nan_mass],
            HarmonicWell(),
            temperatures=[1.0, 2.0],
            config=SimulationConfig(dt=0.001, steps=0),
        )


def test_simulate_replica_exchange_fails_closed_on_diverged_replica_chunk():
    class DivergeOnStepTerm:
        name = "diverge_on_step"
        supports_virial = True

        def __init__(self) -> None:
            self.calls = 0

        def energy_forces(self, positions, cell=None, pairs=None):
            del cell, pairs
            self.calls += 1
            pos = mx.array(positions)
            if self.calls == 1:
                return 0.5 * mx.sum(pos * pos), -pos
            return mx.array(float("nan"), dtype=pos.dtype), mx.full(
                pos.shape, float("nan"), dtype=pos.dtype
            )

    class InfiniteEnergyAfterSetup:
        name = "inf_energy_after_setup"
        supports_virial = True

        def __init__(self) -> None:
            self.calls = 0

        def energy_forces(self, positions, cell=None, pairs=None):
            del cell, pairs
            self.calls += 1
            pos = mx.array(positions)
            if self.calls == 1:
                return mx.array(0.0, dtype=pos.dtype), mx.zeros_like(pos)
            return mx.array(float("inf"), dtype=pos.dtype), mx.zeros_like(pos)

    # Replica 1 diverges to NaN during chunk 1 and aborts before later rounds.
    diverging_term = DivergeOnStepTerm()
    with pytest.raises(ValueError, match=r"replica 1.*chunk 1"):
        simulate_replica_exchange(
            [_state(2.0), _state(1.0)],
            [(HarmonicWell(k=1.0),), (diverging_term,)],
            temperatures=[1.0, 2.0],
            config=SimulationConfig(dt=0.001, steps=6, compile_force_evaluator=False),
            swap_interval=2,
            thermostat_friction=0.0,
            seed=11,
        )
    # Only setup plus the first 2-step chunk ran on replica 1 before refusal.
    assert diverging_term.calls == 3

    # Non-finite potential energy alone also fails closed at the chunk boundary.
    with pytest.raises(ValueError, match=r"replica 1.*chunk 1.*potential_energy"):
        simulate_replica_exchange(
            [_state(2.0), _state(1.0)],
            [(HarmonicWell(k=1.0),), (InfiniteEnergyAfterSetup(),)],
            temperatures=[1.0, 2.0],
            config=SimulationConfig(dt=0.001, steps=4, compile_force_evaluator=False),
            swap_interval=2,
            thermostat_friction=0.0,
            seed=11,
        )

    # Exploding time step overflows positions/velocities and fails closed immediately.
    with pytest.raises(ValueError, match=r"replica 0.*chunk 1"):
        simulate_replica_exchange(
            [_state(2.0), _state(0.5)],
            HarmonicWell(k=10.0),
            temperatures=[1.0, 2.0],
            config=SimulationConfig(dt=1e12, steps=10, compile_force_evaluator=False),
            swap_interval=5,
            thermostat_friction=0.0,
            seed=11,
        )

    # Valid multi-replica control completes cleanly with finite energies and swaps.
    control = simulate_replica_exchange(
        [_state(2.0), _state(0.0), _state(-1.5)],
        HarmonicWell(k=1.0),
        temperatures=[1.0, 2.0, 3.0],
        config=SimulationConfig(dt=0.001, steps=4, compile_force_evaluator=False),
        swap_interval=2,
        thermostat_friction=0.5,
        seed=11,
    )
    assert len(control.swap_attempts) == 2
    assert np.isfinite(np.asarray(control.energy_history)).all()
    for state in control.replica_states:
        assert np.isfinite(np.asarray(state.positions)).all()
        assert np.isfinite(np.asarray(state.velocities)).all()
        assert np.isfinite(np.asarray(state.forces)).all()


def test_hamiltonian_exchange_rejects_swap_cleanly_on_pos_inf_cross_energy():
    """+inf cross energy (e.g. hard wall in neighbor Hamiltonian) yields prob=0 without aborting."""

    class HardWallOutsideOrigin:
        name = "hard_wall"
        supports_virial = True

        def energy_forces(self, positions, cell=None, pairs=None):
            del cell, pairs
            pos = mx.array(positions)
            x0 = float(np.asarray(pos[0, 0]))
            if abs(x0) > 1.0:
                return mx.array(float("inf"), dtype=pos.dtype), mx.full(
                    pos.shape, float("nan"), dtype=pos.dtype
                )
            return 0.5 * mx.sum(pos * pos), -pos

    class NegativeInfCrossEnergy:
        name = "neg_inf_cross"
        supports_virial = True

        def energy_forces(self, positions, cell=None, pairs=None):
            del cell, pairs
            pos = mx.array(positions)
            x0 = float(np.asarray(pos[0, 0]))
            if abs(x0) > 1.0:
                return mx.array(float("-inf"), dtype=pos.dtype), mx.zeros_like(pos)
            return 0.5 * mx.sum(pos * pos), -pos

    # Replica 0 stays inside the hard wall (|x| <= 1), while replica 1 moves outside on a soft
    # well. Cross-evaluation under replica 0's hard wall gives +inf, rejecting the swap cleanly.
    res = simulate_replica_exchange(
        [_state(0.2), _state(2.0)],
        [(HardWallOutsideOrigin(),), (HarmonicWell(k=1.0),)],
        temperatures=[1.0, 2.0],
        config=SimulationConfig(dt=0.001, steps=6, compile_force_evaluator=False),
        swap_interval=2,
        thermostat_friction=0.0,
        seed=7,
    )
    assert len(res.swap_attempts) == 2
    assert res.accepted_swaps == 0
    assert all(
        attempt.probability == 0.0
        and attempt.log_acceptance == float("-inf")
        and not attempt.accepted
        for attempt in res.swap_attempts
    )
    assert np.isfinite(np.asarray(res.energy_history)).all()

    # -inf on a cross-Hamiltonian energy must still fail closed.
    with pytest.raises(ValueError, match="non-finite cross-Hamiltonian"):
        simulate_replica_exchange(
            [_state(0.2), _state(2.0)],
            [(NegativeInfCrossEnergy(),), (HarmonicWell(k=1.0),)],
            temperatures=[1.0, 2.0],
            config=SimulationConfig(dt=0.001, steps=2, compile_force_evaluator=False),
            swap_interval=2,
            thermostat_friction=0.0,
            seed=7,
        )


def _periodic_lj_states() -> tuple[Cell, list[SimulationState]]:
    cell = Cell.cubic(10.0)
    base = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.15, 1.0, 1.0],
            [1.0, 2.25, 1.0],
            [5.0, 5.0, 5.0],
            [6.2, 5.1, 5.0],
            [5.1, 6.3, 5.0],
        ],
        dtype=np.float32,
    )
    # Replica 0 starts slightly compressed (higher energy) so cold-hot swaps accept.
    pos_0 = base.copy()
    pos_0[1, 0] = 2.02
    pos_0[4, 0] = 6.02
    vel_0 = np.array(
        [
            [0.2, -0.1, 0.05],
            [-0.2, 0.1, -0.05],
            [0.05, 0.15, -0.1],
            [-0.1, 0.05, 0.1],
            [0.1, -0.15, 0.0],
            [-0.05, 0.05, 0.0],
        ],
        dtype=np.float32,
    )
    pos_1 = base.copy()
    pos_1[1, 0] = 2.35
    pos_1[4, 0] = 6.35
    vel_1 = vel_0 * 1.4
    masses = np.ones((base.shape[0],), dtype=np.float32)
    return cell, [
        replica_exchange_initial_state(pos_0, vel_0, masses),
        replica_exchange_initial_state(pos_1, vel_1, masses),
    ]


def _max_velocity_constraint_residual(
    positions: mx.array,
    velocities: mx.array,
    pairs: mx.array,
    cell: Cell | None = None,
) -> float:
    pos_mx = mx.array(positions)
    vel_mx = mx.array(velocities)
    i = pairs[:, 0]
    j = pairs[:, 1]
    disp = pos_mx[i] - pos_mx[j]
    if cell is not None:
        disp = cell.minimum_image(disp)
    rel_vel = vel_mx[i] - vel_mx[j]
    dots = mx.abs(mx.sum(disp * rel_vel, axis=-1))
    mx.eval(dots)
    return float(np.max(np.asarray(dots))) if dots.size else 0.0


def test_periodic_neighbor_list_tremd_matches_all_pairs_and_isolates_managers(
    monkeypatch: pytest.MonkeyPatch,
):
    import mlx_atomistic.replica_exchange as remd_mod

    cell, states = _periodic_lj_states()
    term = LennardJonesPotential(epsilon=1.0, sigma=1.0, cutoff=2.5, shift=True)
    config = SimulationConfig(dt=0.002, steps=6, compile_force_evaluator=False)

    reference = simulate_replica_exchange(
        states,
        term,
        temperatures=[0.8, 2.0],
        cell=cell,
        config=config,
        neighbor_manager=None,
        swap_interval=2,
        thermostat_friction=0.5,
        seed=19,
    )
    assert reference.accepted_swaps >= 1

    caller_manager = NeighborListManager(
        cell,
        cutoff=2.5,
        skin=0.6,
        check_interval=1,
        sort_pairs=True,
        backend="periodic_cell_list",
    )

    observed_managers_by_round: list[list[NeighborListManager]] = []
    orig_sim_nvt = remd_mod._simulate_nvt

    def _spy_sim_nvt(*args, **kwargs):
        mgr = kwargs["neighbor_manager"]
        assert isinstance(mgr, NeighborListManager)
        assert mgr is not caller_manager
        assert mgr.cutoff == caller_manager.cutoff
        assert mgr.skin == caller_manager.skin
        assert mgr.sort_pairs is caller_manager.sort_pairs
        assert mgr.backend == caller_manager.backend
        step_round = kwargs["config"].initial_step // 2
        while len(observed_managers_by_round) <= step_round:
            observed_managers_by_round.append([])
        observed_managers_by_round[step_round].append(mgr)
        return orig_sim_nvt(*args, **kwargs)

    monkeypatch.setattr(remd_mod, "_simulate_nvt", _spy_sim_nvt)

    with_neighbors = simulate_replica_exchange(
        states,
        term,
        temperatures=[0.8, 2.0],
        cell=cell,
        config=config,
        neighbor_manager=caller_manager,
        swap_interval=2,
        thermostat_friction=0.5,
        seed=19,
    )

    # Caller's manager must remain completely untouched.
    assert caller_manager.neighbor_list is None
    assert caller_manager.reference_positions is None
    assert caller_manager.rebuild_count == 0
    assert caller_manager.updates_since_check == 0
    assert caller_manager.last_max_displacement == 0.0
    assert caller_manager.rebuild_wall_seconds == 0.0
    assert caller_manager.update_wall_seconds == 0.0

    # Per-replica managers are distinct and swap slots along with accepted states.
    assert len(observed_managers_by_round) == 3
    mgr_0, mgr_1 = observed_managers_by_round[0]
    assert mgr_0 is not mgr_1
    expected_pair = [mgr_0, mgr_1]
    for round_idx, attempt in enumerate(with_neighbors.swap_attempts[:-1]):
        if attempt.accepted:
            expected_pair = [expected_pair[1], expected_pair[0]]
        assert observed_managers_by_round[round_idx + 1] == expected_pair

    # Tight numerical agreement with all-pairs cutoff evaluation.
    assert with_neighbors.accepted_swaps == reference.accepted_swaps
    np.testing.assert_array_equal(
        np.asarray(with_neighbors.state_index_history),
        np.asarray(reference.state_index_history),
    )
    np.testing.assert_allclose(
        np.asarray(with_neighbors.energy_history),
        np.asarray(reference.energy_history),
        rtol=1e-5,
        atol=1e-5,
    )
    for left, right in zip(
        with_neighbors.replica_states,
        reference.replica_states,
        strict=True,
    ):
        np.testing.assert_allclose(
            np.asarray(left.positions),
            np.asarray(right.positions),
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            np.asarray(left.velocities),
            np.asarray(right.velocities),
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            np.asarray(left.forces),
            np.asarray(right.forces),
            rtol=1e-4,
            atol=1e-4,
        )


def test_neighbor_list_never_mutates_prebuilt_caller_manager_and_supports_blocks_and_interval():
    cell, states = _periodic_lj_states()
    term = LennardJonesPotential(epsilon=1.0, sigma=1.0, cutoff=2.5, shift=True)

    prebuilt = NeighborListManager(cell, cutoff=2.5, skin=0.6, check_interval=3)
    prebuilt.update(states[0].positions)
    orig_list = prebuilt.neighbor_list
    orig_ref = prebuilt.reference_positions
    orig_rebuilds = prebuilt.rebuild_count
    orig_updates = prebuilt.updates_since_check

    # Check check_interval > 1 and block_size > 1 both match all-pairs reference.
    config_interval = SimulationConfig(dt=0.002, steps=6, compile_force_evaluator=False)
    ref = simulate_replica_exchange(
        states,
        term,
        temperatures=[0.8, 2.0],
        cell=cell,
        config=config_interval,
        swap_interval=2,
        thermostat_friction=0.5,
        seed=23,
    )
    res_interval = simulate_replica_exchange(
        states,
        term,
        temperatures=[0.8, 2.0],
        cell=cell,
        config=config_interval,
        neighbor_manager=prebuilt,
        swap_interval=2,
        thermostat_friction=0.5,
        seed=23,
    )
    assert prebuilt.neighbor_list is orig_list
    assert prebuilt.reference_positions is orig_ref
    assert prebuilt.rebuild_count == orig_rebuilds
    assert prebuilt.updates_since_check == orig_updates
    np.testing.assert_allclose(
        np.asarray(res_interval.energy_history),
        np.asarray(ref.energy_history),
        rtol=1e-5,
        atol=1e-5,
    )

    config_batched = SimulationConfig(
        dt=0.002,
        steps=6,
        block_size=2,
        compile_force_evaluator=False,
    )
    res_batched = simulate_replica_exchange(
        states,
        term,
        temperatures=[0.8, 2.0],
        cell=cell,
        config=config_batched,
        neighbor_manager=NeighborListManager(cell, cutoff=2.5, skin=0.6),
        swap_interval=2,
        thermostat_friction=0.5,
        seed=23,
    )
    np.testing.assert_allclose(
        np.asarray(res_batched.energy_history),
        np.asarray(ref.energy_history),
        rtol=1e-5,
        atol=1e-5,
    )


def test_neighbor_list_hremd_softcore_lambda_and_per_replica_cutoffs_match_all_pairs():
    cell, states = _periodic_lj_states()
    n_atoms = len(states[0].positions)
    base_nb = NonbondedPotential(
        sigma=[1.0] * n_atoms,
        epsilon=[0.4] * n_atoms,
        charges=[0.2, -0.2, 0.2, -0.2, 0.2, -0.2],
        cutoff=3.0,
        lj_shift=True,
        coulomb_shift=True,
    )
    config = SimulationConfig(dt=0.002, steps=6, compile_force_evaluator=False)

    # Soft-core lambda H-REMD with NeighborListManager vs all-pairs.
    ref_lambda = simulate_replica_exchange(
        states,
        base_nb,
        temperatures=[1.0, 1.0],
        lambdas=[1.0, 0.6],
        cell=cell,
        config=config,
        neighbor_manager=None,
        swap_interval=2,
        thermostat_friction=0.5,
        seed=31,
    )
    nb_manager = NeighborListManager(cell, cutoff=3.0, skin=0.6)
    res_lambda = simulate_replica_exchange(
        states,
        base_nb,
        temperatures=[1.0, 1.0],
        lambdas=[1.0, 0.6],
        cell=cell,
        config=config,
        neighbor_manager=nb_manager,
        swap_interval=2,
        thermostat_friction=0.5,
        seed=31,
    )
    assert nb_manager.neighbor_list is None
    assert nb_manager.rebuild_count == 0
    assert res_lambda.accepted_swaps >= 1
    assert res_lambda.accepted_swaps == ref_lambda.accepted_swaps
    np.testing.assert_array_equal(
        np.asarray(res_lambda.state_index_history),
        np.asarray(ref_lambda.state_index_history),
    )
    np.testing.assert_allclose(
        np.asarray(res_lambda.energy_history),
        np.asarray(ref_lambda.energy_history),
        rtol=1e-5,
        atol=1e-5,
    )

    # Explicit per-replica LJ terms with distinct cutoffs and pair-list enforcement.
    class RequirePairsLJ:
        name = "require_pairs_lj"
        uses_neighbor_list = True

        def __init__(self, inner: LennardJonesPotential) -> None:
            self.inner = inner
            self.pair_calls = 0

        @property
        def required_neighbor_cutoff(self) -> float:
            return self.inner.required_neighbor_cutoff

        def energy_forces(self, positions, cell=None, pairs=None):
            assert pairs is not None, "neighbor list must be supplied on every evaluation"
            self.pair_calls += 1
            return self.inner.energy_forces(positions, cell=cell, pairs=pairs)

    lj_0 = LennardJonesPotential(epsilon=1.0, sigma=1.0, cutoff=2.5, shift=True)
    lj_1 = LennardJonesPotential(epsilon=0.7, sigma=1.0, cutoff=3.0, shift=True)
    ref_hremd = simulate_replica_exchange(
        states,
        [(lj_0,), (lj_1,)],
        temperatures=[1.0, 1.2],
        cell=cell,
        config=config,
        neighbor_manager=None,
        swap_interval=2,
        thermostat_friction=0.5,
        seed=37,
    )
    wrapped_0 = RequirePairsLJ(lj_0)
    wrapped_1 = RequirePairsLJ(lj_1)
    res_hremd = simulate_replica_exchange(
        states,
        [(wrapped_0,), (wrapped_1,)],
        temperatures=[1.0, 1.2],
        cell=cell,
        config=config,
        neighbor_manager=NeighborListManager(cell, cutoff=3.0, skin=0.6),
        swap_interval=2,
        thermostat_friction=0.5,
        seed=37,
    )
    assert wrapped_0.pair_calls > 0 and wrapped_1.pair_calls > 0
    assert res_hremd.accepted_swaps >= 1
    assert res_hremd.accepted_swaps == ref_hremd.accepted_swaps
    np.testing.assert_array_equal(
        np.asarray(res_hremd.state_index_history),
        np.asarray(ref_hremd.state_index_history),
    )
    np.testing.assert_allclose(
        np.asarray(res_hremd.energy_history),
        np.asarray(ref_hremd.energy_history),
        rtol=1e-5,
        atol=1e-5,
    )


def test_neighbor_list_alchemical_pme_hremd_matches_all_pairs():
    cell, states = _periodic_lj_states()
    n_atoms = len(states[0].positions)
    pme_cfg = PMEConfig(
        real_cutoff=3.0,
        alpha=0.5,
        mesh_shape=(8, 8, 8),
        assignment_order=4,
    )
    base_pme = NonbondedPotential(
        sigma=[1.0] * n_atoms,
        epsilon=[0.2] * n_atoms,
        charges=[0.3, -0.3, 0.2, -0.2, 0.1, -0.1],
        cutoff=3.0,
        lj_shift=True,
        electrostatics="pme",
        pme_config=pme_cfg,
    )
    terms_0 = build_alchemical_force_terms(
        base_pme,
        alchemical_atoms=[0, 1],
        state=AlchemicalState(lambda_electrostatics=1.0, lambda_lj=1.0),
    )
    terms_1 = build_alchemical_force_terms(
        base_pme,
        alchemical_atoms=[0, 1],
        state=AlchemicalState(lambda_electrostatics=0.7, lambda_lj=0.7),
    )
    config = SimulationConfig(dt=0.002, steps=4, compile_force_evaluator=False)
    ref = simulate_replica_exchange(
        states,
        [terms_0, terms_1],
        temperatures=[1.0, 1.0],
        cell=cell,
        config=config,
        neighbor_manager=None,
        swap_interval=2,
        thermostat_friction=0.5,
        seed=41,
    )
    res = simulate_replica_exchange(
        states,
        [terms_0, terms_1],
        temperatures=[1.0, 1.0],
        cell=cell,
        config=config,
        neighbor_manager=NeighborListManager(cell, cutoff=3.0, skin=0.6),
        swap_interval=2,
        thermostat_friction=0.5,
        seed=41,
    )
    np.testing.assert_allclose(
        np.asarray(res.energy_history),
        np.asarray(ref.energy_history),
        rtol=1e-4,
        atol=1e-4,
    )
    np.testing.assert_array_equal(
        np.asarray(res.state_index_history),
        np.asarray(ref.state_index_history),
    )


def test_constrained_rigid_bond_tremd_and_hremd_preserve_distances_velocities_and_dof(
    monkeypatch: pytest.MonkeyPatch,
):
    import mlx_atomistic.replica_exchange as remd_mod

    cell = Cell.cubic(10.0)
    # Start with slightly perturbed bond lengths (1.08 / 0.94 vs target 1.0) and
    # non-zero radial velocity along each bond so setup projection is exercised.
    pos_0 = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.08, 1.0, 1.0],
            [4.0, 4.0, 4.0],
            [4.0, 4.94, 4.0],
        ],
        dtype=np.float32,
    )
    vel_0 = np.array(
        [
            [0.4, 0.3, -0.2],
            [-0.5, 0.1, 0.2],
            [0.2, -0.6, 0.1],
            [-0.1, 0.4, -0.1],
        ],
        dtype=np.float32,
    )
    pos_1 = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.93, 1.0, 1.0],
            [4.5, 4.0, 4.0],
            [4.5, 5.06, 4.0],
        ],
        dtype=np.float32,
    )
    vel_1 = vel_0 * 1.5
    masses = np.array([1.0, 1.5, 1.0, 1.5], dtype=np.float32)
    states = [
        replica_exchange_initial_state(pos_0, vel_0, masses),
        replica_exchange_initial_state(pos_1, vel_1, masses),
    ]
    constraints = DistanceConstraints(
        pairs=[[0, 1], [2, 3]],
        distances=[1.0, 1.0],
        tolerance=1e-6,
        max_iterations=30,
    )
    term_a = LennardJonesPotential(epsilon=0.8, sigma=1.0, cutoff=2.5, shift=True)
    term_b = LennardJonesPotential(epsilon=0.5, sigma=1.0, cutoff=2.5, shift=True)

    # Zero-step run projects initial positions and velocities and uses constrained DOF.
    observed_initial_dofs: list[int] = []
    orig_dof = remd_mod._temperature_degrees_of_freedom

    def _spy_dof(positions, active_constraints, **kwargs):
        dof = orig_dof(positions, active_constraints, **kwargs)
        observed_initial_dofs.append(dof)
        return dof

    monkeypatch.setattr(remd_mod, "_temperature_degrees_of_freedom", _spy_dof)

    zero_step = simulate_replica_exchange(
        states,
        term_a,
        temperatures=[1.0, 2.5],
        cell=cell,
        config=SimulationConfig(dt=0.002, steps=0),
        constraints=constraints,
        seed=5,
    )
    # Translation is free. Only the two distance constraints remove modes.
    assert observed_initial_dofs == [10, 10]
    for state in zero_step.replica_states:
        err = float(np.asarray(constraints.max_error(state.positions, cell)))
        vel_res = _max_velocity_constraint_residual(
            state.positions,
            state.velocities,
            constraints.pairs,
            cell=cell,
        )
        assert err < 1e-5
        assert vel_res < 1e-5
        _, expected_forces = term_a.energy_forces(state.positions, cell=cell)
        np.testing.assert_allclose(
            np.asarray(state.forces),
            np.asarray(expected_forces),
            atol=1e-5,
        )

    # Multi-chunk T-REMD with accepted swaps preserves bond lengths, velocity
    # orthogonality, and constrained-DOF temperature diagnostics across chunks.
    observed_chunk_temperatures: list[tuple[float, float]] = []
    orig_sim_nvt = remd_mod._simulate_nvt

    def _spy_constrained_nvt(*args, **kwargs):
        assert kwargs["constraints"] is constraints
        res = orig_sim_nvt(*args, **kwargs)
        reported_temp = float(np.asarray(res.temperature[-1]))
        expected_temp = float(
            np.asarray(
                remd_mod.instantaneous_temperature(
                    res.final_state.velocities,
                    res.final_state.masses,
                    dof=10,
                    kinetic_energy_scale=kwargs["config"].kinetic_energy_scale,
                    boltzmann_constant=kwargs["config"].boltzmann_constant,
                )
            )
        )
        observed_chunk_temperatures.append((reported_temp, expected_temp))
        return res

    monkeypatch.setattr(remd_mod, "_simulate_nvt", _spy_constrained_nvt)

    tremd = simulate_replica_exchange(
        states,
        term_a,
        temperatures=[1.0, 2.5],
        cell=cell,
        config=SimulationConfig(dt=0.002, steps=8, compile_force_evaluator=False),
        constraints=constraints,
        swap_interval=2,
        thermostat_friction=0.5,
        seed=7,
    )
    assert tremd.accepted_swaps >= 1
    assert len(observed_chunk_temperatures) == 8
    for reported_temp, expected_temp in observed_chunk_temperatures:
        assert np.isfinite(reported_temp)
        assert reported_temp == pytest.approx(expected_temp, rel=1e-5, abs=1e-6)
    assert np.isfinite(np.asarray(tremd.energy_history)).all()
    for state in tremd.replica_states:
        err = float(np.asarray(constraints.max_error(state.positions, cell)))
        vel_res = _max_velocity_constraint_residual(
            state.positions,
            state.velocities,
            constraints.pairs,
            cell=cell,
        )
        assert err < 1e-5
        assert vel_res < 1e-5

    monkeypatch.setattr(remd_mod, "_simulate_nvt", orig_sim_nvt)

    # Combined H-REMD + NeighborListManager + DistanceConstraints with accepted swaps.
    hremd = simulate_replica_exchange(
        states,
        [(term_a,), (term_b,)],
        temperatures=[1.0, 2.0],
        cell=cell,
        config=SimulationConfig(dt=0.002, steps=8, compile_force_evaluator=False),
        neighbor_manager=NeighborListManager(cell, cutoff=2.5, skin=0.6),
        constraints=constraints,
        swap_interval=2,
        thermostat_friction=0.5,
        seed=7,
    )
    assert hremd.accepted_swaps >= 1
    assert np.isfinite(np.asarray(hremd.energy_history)).all()
    for state in hremd.replica_states:
        err = float(np.asarray(constraints.max_error(state.positions, cell)))
        vel_res = _max_velocity_constraint_residual(
            state.positions,
            state.velocities,
            constraints.pairs,
            cell=cell,
        )
        assert err < 1e-5
        assert vel_res < 1e-5


def test_simulate_replica_exchange_accepts_settle_and_composite_constraints():
    cell = Cell.cubic(10.0)
    # One water triplet (0, 1, 2) + one extra rigid dimer (3, 4).
    oh = 1.0
    hh = 1.6329932
    half_hh = 0.5 * hh
    height = float(np.sqrt(oh * oh - half_hh * half_hh))
    pos = np.array(
        [
            [2.0, 2.0, 2.0],
            [2.0 + half_hh, 2.0 + height, 2.0],
            [2.0 - half_hh, 2.0 + height, 2.0],
            [6.0, 6.0, 6.0],
            [7.05, 6.0, 6.0],
        ],
        dtype=np.float32,
    )
    vel = np.array(
        [
            [0.1, -0.1, 0.05],
            [-0.1, 0.2, -0.05],
            [0.05, -0.05, 0.1],
            [0.2, 0.0, 0.0],
            [-0.2, 0.1, 0.0],
        ],
        dtype=np.float32,
    )
    masses = np.array([16.0, 1.0, 1.0, 2.0, 2.0], dtype=np.float32)
    states = [
        replica_exchange_initial_state(pos, vel, masses),
        replica_exchange_initial_state(pos + 0.01, vel * 1.3, masses),
    ]
    settle = SettleWaterConstraints(waters=[[0, 1, 2]], oh_distance=oh, hh_distance=hh)
    dimer = DistanceConstraints(pairs=[[3, 4]], distances=[1.0], tolerance=1e-6)
    composite = CompositeConstraints((settle, dimer))
    term = LennardJonesPotential(epsilon=0.2, sigma=1.0, cutoff=2.5, shift=True)

    result = simulate_replica_exchange(
        states,
        term,
        temperatures=[1.0, 1.5],
        cell=cell,
        config=SimulationConfig(dt=0.002, steps=4, compile_force_evaluator=False),
        neighbor_manager=NeighborListManager(cell, cutoff=2.5, skin=0.5),
        constraints=composite,
        swap_interval=2,
        thermostat_friction=0.5,
        seed=13,
    )
    assert np.isfinite(np.asarray(result.energy_history)).all()
    for state in result.replica_states:
        err = float(np.asarray(composite.max_error(state.positions, cell)))
        vel_res = _max_velocity_constraint_residual(
            state.positions,
            state.velocities,
            composite.pairs,
            cell=cell,
        )
        assert err < 1e-4
        assert vel_res < 1e-4


def test_simulate_replica_exchange_validates_neighbor_manager_constraints_and_refusals():
    cell, states = _periodic_lj_states()
    other_cell = Cell.cubic(12.0)

    class NeverCalledTerm:
        name = "never_called"
        required_neighbor_cutoff = 3.5

        def energy_forces(self, positions, cell=None, pairs=None):
            pytest.fail("force term must not run when upfront validation fails")

    # Insufficient neighbor_manager.cutoff for one of the per-replica term sets.
    with pytest.raises(ValueError, match="cutoff >= 3.5"):
        simulate_replica_exchange(
            states,
            [(LennardJonesPotential(cutoff=2.5),), (NeverCalledTerm(),)],
            temperatures=[1.0, 2.0],
            cell=cell,
            config=SimulationConfig(dt=0.001, steps=2),
            neighbor_manager=NeighborListManager(cell, cutoff=3.0, skin=0.5),
        )

    # Insufficient neighbor_manager.cutoff for lambda-wrapped SoftCoreNonbondedPotential.
    n_atoms = len(states[0].positions)
    nb_3 = NonbondedPotential(
        sigma=[1.0] * n_atoms,
        epsilon=[0.2] * n_atoms,
        charges=[0.0] * n_atoms,
        cutoff=3.0,
    )
    with pytest.raises(ValueError, match="cutoff >= 3.0"):
        simulate_replica_exchange(
            states,
            nb_3,
            temperatures=[1.0, 1.0],
            lambdas=[1.0, 0.5],
            cell=cell,
            config=SimulationConfig(dt=0.001, steps=2),
            neighbor_manager=NeighborListManager(cell, cutoff=2.5, skin=0.5),
        )

    # Infinite cutoff nonbonded term with neighbor_manager is refused.
    nb_inf = NonbondedPotential(
        sigma=[1.0] * n_atoms,
        epsilon=[0.2] * n_atoms,
        charges=[0.0] * n_atoms,
        cutoff=None,
    )
    with pytest.raises(ValueError, match="no finite interaction cutoff"):
        simulate_replica_exchange(
            states,
            nb_inf,
            temperatures=[1.0, 1.0],
            lambdas=[1.0, 0.5],
            cell=cell,
            config=SimulationConfig(dt=0.001, steps=2),
            neighbor_manager=NeighborListManager(cell, cutoff=3.0, skin=0.5),
        )

    # Mismatched cell between neighbor_manager.cell and cell.
    with pytest.raises(ValueError, match="cell"):
        simulate_replica_exchange(
            states,
            HarmonicWell(),
            temperatures=[1.0, 2.0],
            cell=cell,
            config=SimulationConfig(dt=0.001, steps=1),
            neighbor_manager=NeighborListManager(other_cell, cutoff=3.0, skin=0.5),
        )

    # neighbor_manager with cell=None is refused.
    with pytest.raises(ValueError, match="periodic cell"):
        simulate_replica_exchange(
            states,
            HarmonicWell(),
            temperatures=[1.0, 2.0],
            cell=None,
            config=SimulationConfig(dt=0.001, steps=1),
            neighbor_manager=NeighborListManager(cell, cutoff=3.0, skin=0.5),
        )

    # reporters and virtual_sites remain refused.
    with pytest.raises(ValueError, match="reporters"):
        simulate_replica_exchange(
            states,
            HarmonicWell(),
            temperatures=[1.0, 2.0],
            config=SimulationConfig(dt=0.001, steps=1),
            reporters=lambda event: None,
        )
    with pytest.raises(ValueError, match="virtual_sites"):
        simulate_replica_exchange(
            states,
            HarmonicWell(),
            temperatures=[1.0, 2.0],
            config=SimulationConfig(dt=0.001, steps=1, virtual_sites=object()),  # type: ignore[arg-type]
        )

    # Invalid constraint object and out-of-range constraint indices are refused upfront.
    with pytest.raises(ValueError, match="constraints"):
        simulate_replica_exchange(
            states,
            HarmonicWell(),
            temperatures=[1.0, 2.0],
            config=SimulationConfig(dt=0.001, steps=1),
            constraints=object(),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="outside replica"):
        simulate_replica_exchange(
            states,
            HarmonicWell(),
            temperatures=[1.0, 2.0],
            config=SimulationConfig(dt=0.001, steps=1),
            constraints=DistanceConstraints(pairs=[[0, n_atoms]], distances=[1.0]),
        )

    # Non-finite initial positions with neighbor_manager still report replica setup divergence.
    bad_pos = mx.array(np.asarray(states[1].positions).copy())
    bad_pos = bad_pos.at[0, 0].add(float("nan"))
    bad_state = replace(states[1], positions=bad_pos)
    with pytest.raises(ValueError, match=r"replica 1.*initial setup.*positions"):
        simulate_replica_exchange(
            [states[0], bad_state],
            LennardJonesPotential(cutoff=2.5),
            temperatures=[1.0, 2.0],
            cell=cell,
            config=SimulationConfig(dt=0.001, steps=1),
            neighbor_manager=NeighborListManager(cell, cutoff=2.5, skin=0.5),
        )


def test_simulate_replica_exchange_admission_accounts_for_neighbors_and_constraints(
    monkeypatch: pytest.MonkeyPatch,
):
    cell, states = _periodic_lj_states()
    well = HarmonicWell(k=0.5)
    lj_term = LennardJonesPotential(cutoff=2.5, shift=True)
    constraints = DistanceConstraints(pairs=[[0, 1], [3, 4]], distances=[1.1, 1.1])
    mgr_small = NeighborListManager(cell, cutoff=2.5, skin=0.5)
    mgr_large = NeighborListManager(cell, cutoff=4.0, skin=0.8)

    recorded: list[int] = []

    def _record_admit(*, additional_bytes):
        recorded.append(additional_bytes)
        return additional_bytes

    monkeypatch.setattr(_admission, "admit", _record_admit)

    cfg = SimulationConfig(dt=0.001, steps=2, compile_force_evaluator=False)
    simulate_replica_exchange(states, well, temperatures=[1.0, 1.5], cell=cell, config=cfg)
    simulate_replica_exchange(
        states,
        well,
        temperatures=[1.0, 1.5],
        cell=cell,
        config=cfg,
        neighbor_manager=mgr_small,
    )
    simulate_replica_exchange(
        states,
        well,
        temperatures=[1.0, 1.5],
        cell=cell,
        config=cfg,
        neighbor_manager=mgr_large,
    )
    simulate_replica_exchange(
        states,
        well,
        temperatures=[1.0, 1.5],
        cell=cell,
        config=cfg,
        constraints=constraints,
    )
    simulate_replica_exchange(
        states,
        well,
        temperatures=[1.0, 1.5],
        cell=cell,
        config=cfg,
        neighbor_manager=mgr_small,
        constraints=constraints,
    )
    # Dense LJ admits once upfront and covers its workspace without a second admit call.
    simulate_replica_exchange(states, lj_term, temperatures=[1.0, 1.5], cell=cell, config=cfg)

    base, with_small_nb, with_large_nb, with_constraints, with_both, dense_lj = recorded
    assert with_small_nb > base
    assert with_large_nb > with_small_nb
    assert with_constraints > base
    assert with_both == base + (with_small_nb - base) + (with_constraints - base)
    assert dense_lj > base

    # Scaling to more replicas strictly increases neighbor and constraint admission.
    recorded.clear()
    three_states = [states[0], states[1], states[0]]
    simulate_replica_exchange(
        three_states,
        well,
        temperatures=[1.0, 1.5, 2.0],
        cell=cell,
        config=cfg,
        neighbor_manager=mgr_small,
        constraints=constraints,
    )
    assert len(recorded) == 1
    assert recorded[0] > with_both

    # Denial must happen before building neighbor lists or evaluating forces.
    def _deny_admit(*, additional_bytes):
        assert additional_bytes > 0
        raise MemoryError("budget denied")

    class ForbidForce:
        name = "forbid"
        required_neighbor_cutoff = 2.5

        def energy_forces(self, positions, cell=None, pairs=None):
            pytest.fail("force evaluation ran after admission denial")

    monkeypatch.setattr(_admission, "admit", _deny_admit)
    with pytest.raises(MemoryError, match="budget denied"):
        simulate_replica_exchange(
            states,
            ForbidForce(),
            temperatures=[1.0, 1.5],
            cell=cell,
            config=cfg,
            neighbor_manager=mgr_small,
            constraints=constraints,
        )
    assert mgr_small.neighbor_list is None
    assert mgr_small.rebuild_count == 0


def _periodic_dimer_remd_inputs() -> tuple[Cell, list[SimulationState], DistanceConstraints]:
    """Build a 12-atom periodic dimer ensemble with 3 replicas and 6 rigid bonds."""

    cell = Cell.cubic(10.0)
    centers = np.array(
        [
            [1.5, 1.5, 1.5],
            [4.2, 1.8, 1.5],
            [7.2, 1.6, 1.7],
            [1.7, 5.2, 5.0],
            [4.6, 5.0, 5.3],
            [7.5, 5.4, 5.1],
        ],
        dtype=np.float32,
    )
    directions = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    pairs = [[2 * k, 2 * k + 1] for k in range(6)]
    base_pos = np.zeros((12, 3), dtype=np.float32)
    for k in range(6):
        base_pos[2 * k] = centers[k]
        base_pos[2 * k + 1] = centers[k] + directions[k]

    rng = np.random.default_rng(123)
    base_vel = rng.normal(scale=0.35, size=(12, 3)).astype(np.float32)
    base_vel -= base_vel.mean(axis=0, keepdims=True)
    masses = np.tile(np.array([1.0, 1.5], dtype=np.float32), 6)

    # Slight bond and inter-dimer offsets exercise setup projection and swaps.
    pos_0 = base_pos.copy()
    pos_0[1] += np.array([0.04, 0.0, 0.0], dtype=np.float32)
    pos_0[2:4, 0] -= 0.45
    pos_0[6:8, 1] -= 0.35
    pos_1 = base_pos.copy()
    pos_1[3] += np.array([0.0, -0.03, 0.0], dtype=np.float32)
    pos_1[8:10, 0] += 0.25
    pos_2 = base_pos.copy()
    pos_2[5] += np.array([0.0, 0.0, 0.03], dtype=np.float32)
    pos_2[10:12, 1] += 0.35

    states = [
        replica_exchange_initial_state(pos_0, base_vel, masses),
        replica_exchange_initial_state(pos_1, base_vel * 1.25, masses),
        replica_exchange_initial_state(pos_2, base_vel * 1.55, masses),
    ]
    constraints = DistanceConstraints(
        pairs=pairs,
        distances=[1.0] * 6,
        tolerance=1e-6,
        max_iterations=30,
    )
    return cell, states, constraints


def _observe_remd_metal_routes(patch: pytest.MonkeyPatch) -> dict[str, object]:
    """Attach pass-through spies for the Metal neighbor, constraint, and drift kernels."""

    gpu = mx.Device(mx.gpu, 0)
    records: dict[str, object] = {
        "neighbor_builds": 0,
        "compaction_backends": [],
        "pair_counts": [],
        "constraint_pos_calls": 0,
        "constraint_vel_calls": 0,
        "langevin_drift_calls": 0,
    }

    orig_build = neighbors_mod._build_mlx_spatial_cell_pair_list

    def _spy_build(*args, **kwargs):
        assert mx.default_device() == gpu
        result = orig_build(*args, **kwargs)
        records["neighbor_builds"] = int(records["neighbor_builds"]) + 1
        records["compaction_backends"].append(result.compaction_backend)
        records["pair_counts"].append(int(result.pair_count))
        return result

    orig_pos = DistanceConstraints._small_cluster_position_displacement

    def _spy_pos(self, *args, **kwargs):
        assert mx.default_device() == gpu
        out = orig_pos(self, *args, **kwargs)
        assert out is not None, "DistanceConstraints fell back off the Metal position kernel"
        records["constraint_pos_calls"] = int(records["constraint_pos_calls"]) + 1
        return out

    orig_vel = DistanceConstraints._small_cluster_velocities

    def _spy_vel(self, *args, **kwargs):
        assert mx.default_device() == gpu
        out = orig_vel(self, *args, **kwargs)
        assert out is not None, "DistanceConstraints fell back off the Metal velocity kernel"
        records["constraint_vel_calls"] = int(records["constraint_vel_calls"]) + 1
        return out

    orig_drift = md_mod._fused_langevin_baoab_drift

    def _spy_drift(*args, **kwargs):
        assert mx.default_device() == gpu
        records["langevin_drift_calls"] = int(records["langevin_drift_calls"]) + 1
        return orig_drift(*args, **kwargs)

    patch.setattr(neighbors_mod, "_build_mlx_spatial_cell_pair_list", _spy_build)
    patch.setattr(DistanceConstraints, "_small_cluster_position_displacement", _spy_pos)
    patch.setattr(DistanceConstraints, "_small_cluster_velocities", _spy_vel)
    patch.setattr(md_mod, "_fused_langevin_baoab_drift", _spy_drift)
    return records


def _synchronize_remd_result(result) -> None:
    """Evaluate and synchronize all MLX arrays returned by replica exchange."""

    arrays = [result.energy_history, result.state_index_history]
    for state in result.replica_states:
        arrays.extend((state.positions, state.velocities, state.forces))
    mx.eval(*arrays)
    mx.synchronize()


def _assert_remd_metal_parity_and_constraints(
    cpu_result,
    gpu_result,
    *,
    cell: Cell,
    constraints: DistanceConstraints,
    expected_attempts: int,
) -> None:
    """Verify synchronized outputs, rigid-bond accuracy, and CPU/Metal parity."""

    assert len(gpu_result.swap_attempts) == expected_attempts
    assert gpu_result.accepted_swaps >= 1
    assert gpu_result.accepted_swaps == cpu_result.accepted_swaps

    gpu_state_hist = np.asarray(gpu_result.state_index_history)
    cpu_state_hist = np.asarray(cpu_result.state_index_history)
    np.testing.assert_array_equal(gpu_state_hist, cpu_state_hist)

    assert gpu_result.energy_history.dtype == mx.float32
    gpu_energies = np.asarray(gpu_result.energy_history, dtype=np.float64)
    cpu_energies = np.asarray(cpu_result.energy_history, dtype=np.float64)
    assert np.all(np.isfinite(gpu_energies))
    np.testing.assert_allclose(gpu_energies, cpu_energies, rtol=5e-4, atol=5e-4)

    box = np.asarray(cell.lengths, dtype=np.float64)
    for cpu_state, gpu_state in zip(
        cpu_result.replica_states,
        gpu_result.replica_states,
        strict=True,
    ):
        assert gpu_state.positions.dtype == mx.float32
        assert gpu_state.velocities.dtype == mx.float32
        assert gpu_state.forces.dtype == mx.float32

        gpu_pos = np.asarray(gpu_state.positions, dtype=np.float64)
        gpu_vel = np.asarray(gpu_state.velocities, dtype=np.float64)
        gpu_frc = np.asarray(gpu_state.forces, dtype=np.float64)
        assert np.all(np.isfinite(gpu_pos))
        assert np.all(np.isfinite(gpu_vel))
        assert np.all(np.isfinite(gpu_frc))

        bond_err = float(np.asarray(constraints.max_error(gpu_state.positions, cell)))
        vel_res = _max_velocity_constraint_residual(
            gpu_state.positions,
            gpu_state.velocities,
            constraints.pairs,
            cell=cell,
        )
        assert bond_err < 1e-5
        assert vel_res < 1e-5

        cpu_pos = np.asarray(cpu_state.positions, dtype=np.float64)
        cpu_vel = np.asarray(cpu_state.velocities, dtype=np.float64)
        cpu_frc = np.asarray(cpu_state.forces, dtype=np.float64)
        delta_pos = gpu_pos - cpu_pos
        delta_pos -= box * np.round(delta_pos / box)
        np.testing.assert_allclose(delta_pos, 0.0, rtol=0.0, atol=1e-3)
        np.testing.assert_allclose(gpu_vel, cpu_vel, rtol=5e-4, atol=1e-3)
        np.testing.assert_allclose(gpu_frc, cpu_frc, rtol=5e-4, atol=1e-3)


@pytest.mark.gpu
def test_periodic_constrained_tremd_metal_matches_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify periodic T-REMD executes Metal kernels and matches CPU with rigid bonds."""

    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")

    config = SimulationConfig(dt=0.002, steps=24, compile_force_evaluator=False)
    temperatures = [0.8, 1.4, 2.2]

    cpu_cell, cpu_states, cpu_constraints = _periodic_dimer_remd_inputs()
    cpu_term = LennardJonesPotential(epsilon=0.8, sigma=1.0, cutoff=2.5, shift=True)
    cpu_manager = NeighborListManager(
        cpu_cell,
        cutoff=2.5,
        skin=0.6,
        check_interval=1,
        sort_pairs=True,
        backend="mlx_cell_pairs",
    )
    cpu_result = simulate_replica_exchange(
        cpu_states,
        cpu_term,
        temperatures=temperatures,
        cell=cpu_cell,
        config=config,
        neighbor_manager=cpu_manager,
        constraints=cpu_constraints,
        swap_interval=4,
        thermostat_friction=0.5,
        seed=19,
    )
    _synchronize_remd_result(cpu_result)

    gpu = mx.Device(mx.gpu, 0)
    with metal_device(monkeypatch), monkeypatch.context() as patch:
        assert mx.default_device() == gpu
        routes = _observe_remd_metal_routes(patch)
        gpu_cell, gpu_states, gpu_constraints = _periodic_dimer_remd_inputs()
        gpu_term = LennardJonesPotential(epsilon=0.8, sigma=1.0, cutoff=2.5, shift=True)
        gpu_manager = NeighborListManager(
            gpu_cell,
            cutoff=2.5,
            skin=0.6,
            check_interval=1,
            sort_pairs=True,
            backend="mlx_cell_pairs",
        )
        assert gpu_manager.resolved_displacement_check_backend == "mlx_scalar"

        gpu_result = simulate_replica_exchange(
            gpu_states,
            gpu_term,
            temperatures=temperatures,
            cell=gpu_cell,
            config=config,
            neighbor_manager=gpu_manager,
            constraints=gpu_constraints,
            swap_interval=4,
            thermostat_friction=0.5,
            seed=19,
        )
        _synchronize_remd_result(gpu_result)
        assert mx.default_device() == gpu

        assert gpu_manager.neighbor_list is None
        assert gpu_manager.rebuild_count == 0
        assert int(routes["neighbor_builds"]) >= 3
        assert routes["compaction_backends"] == ["metal_spatial_prefix_scan"] * int(
            routes["neighbor_builds"]
        )
        assert all(count > 0 for count in routes["pair_counts"])
        assert int(routes["constraint_pos_calls"]) == 24 * 3
        assert int(routes["constraint_vel_calls"]) >= 24 * 3
        assert int(routes["langevin_drift_calls"]) == 24 * 3

        _assert_remd_metal_parity_and_constraints(
            cpu_result,
            gpu_result,
            cell=gpu_cell,
            constraints=gpu_constraints,
            expected_attempts=6,
        )


@pytest.mark.gpu
def test_periodic_constrained_softcore_hremd_metal_matches_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify periodic soft-core lambda H-REMD executes Metal kernels and matches CPU."""

    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")

    config = SimulationConfig(dt=0.002, steps=24, compile_force_evaluator=False)
    temperatures = [1.0, 1.0, 1.0]
    lambdas = [1.0, 0.6, 0.2]

    def _build_nonbonded() -> NonbondedPotential:
        return NonbondedPotential(
            sigma=[1.0] * 12,
            epsilon=[0.6] * 12,
            charges=[0.4, -0.4] * 6,
            cutoff=3.0,
            lj_shift=True,
            coulomb_shift=True,
        )

    cpu_cell, cpu_states, cpu_constraints = _periodic_dimer_remd_inputs()
    cpu_manager = NeighborListManager(
        cpu_cell,
        cutoff=3.0,
        skin=0.6,
        check_interval=1,
        sort_pairs=True,
        backend="mlx_cell_pairs",
    )
    cpu_result = simulate_replica_exchange(
        cpu_states,
        _build_nonbonded(),
        temperatures=temperatures,
        lambdas=lambdas,
        cell=cpu_cell,
        config=config,
        neighbor_manager=cpu_manager,
        constraints=cpu_constraints,
        swap_interval=4,
        thermostat_friction=0.5,
        seed=19,
    )
    _synchronize_remd_result(cpu_result)

    gpu = mx.Device(mx.gpu, 0)
    with metal_device(monkeypatch), monkeypatch.context() as patch:
        assert mx.default_device() == gpu
        routes = _observe_remd_metal_routes(patch)
        gpu_cell, gpu_states, gpu_constraints = _periodic_dimer_remd_inputs()
        gpu_manager = NeighborListManager(
            gpu_cell,
            cutoff=3.0,
            skin=0.6,
            check_interval=1,
            sort_pairs=True,
            backend="mlx_cell_pairs",
        )
        assert gpu_manager.resolved_displacement_check_backend == "mlx_scalar"

        gpu_result = simulate_replica_exchange(
            gpu_states,
            _build_nonbonded(),
            temperatures=temperatures,
            lambdas=lambdas,
            cell=gpu_cell,
            config=config,
            neighbor_manager=gpu_manager,
            constraints=gpu_constraints,
            swap_interval=4,
            thermostat_friction=0.5,
            seed=19,
        )
        _synchronize_remd_result(gpu_result)
        assert mx.default_device() == gpu

        assert gpu_result.lambdas == (1.0, 0.6, 0.2)
        assert gpu_manager.neighbor_list is None
        assert gpu_manager.rebuild_count == 0
        assert int(routes["neighbor_builds"]) >= 3
        assert routes["compaction_backends"] == ["metal_spatial_prefix_scan"] * int(
            routes["neighbor_builds"]
        )
        assert all(count > 0 for count in routes["pair_counts"])
        assert int(routes["constraint_pos_calls"]) == 24 * 3
        assert int(routes["constraint_vel_calls"]) >= 24 * 3
        assert int(routes["langevin_drift_calls"]) == 24 * 3

        _assert_remd_metal_parity_and_constraints(
            cpu_result,
            gpu_result,
            cell=gpu_cell,
            constraints=gpu_constraints,
            expected_attempts=6,
        )
