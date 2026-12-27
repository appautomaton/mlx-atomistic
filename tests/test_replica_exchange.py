from dataclasses import dataclass, replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.artifacts import MLXCompatibilityError, validate_mlx_compatibility
from mlx_atomistic.forcefields import NonbondedPotential
from mlx_atomistic.md import SimulationConfig, SimulationState
from mlx_atomistic.replica_exchange import (
    metropolis_acceptance_probability,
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
