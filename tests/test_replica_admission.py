"""CPU admission probes for the two replica loops that own their integration."""

from dataclasses import asdict, replace

import mlx.core as mx
import pytest

from mlx_atomistic import _admission, artifacts, replica_exchange
from mlx_atomistic.md import SimulationConfig
from mlx_atomistic.nonbonded import estimate_dense_nonbonded_bytes
from mlx_atomistic.prep import replicas as batched
from mlx_atomistic.prep.io import synthetic_prepared_system
from mlx_atomistic.units import MDUnitSystem


class _Well:
    def energy_forces(self, positions, cell=None, pairs=None):
        return 0.5 * mx.sum(positions * positions), -positions


def _exchange(steps, *, atoms=2, **settings):
    states = [
        replica_exchange.replica_exchange_initial_state(
            mx.full((atoms, 3), x), mx.zeros((atoms, 3)), mx.ones((atoms,))
        )
        for x in (0.25, 0.75)
    ]
    return replica_exchange.simulate_replica_exchange(
        states,
        _Well(),
        temperatures=(1.0, 1.5),
        swap_interval=2,
        seed=7,
        config=SimulationConfig(steps=steps, **settings),
    )


@pytest.fixture
def prepared(monkeypatch):
    base = synthetic_prepared_system()
    monkeypatch.setattr(
        batched, "validate_complete_solvated_ligand_receptor_system", lambda _: None
    )
    return replace(base, metadata=replace(base.metadata, units=asdict(MDUnitSystem())))


@pytest.fixture
def requests(monkeypatch):
    sizes = []

    def reserve(*, additional_bytes):
        sizes.append(additional_bytes)
        return additional_bytes

    monkeypatch.setattr(_admission, "admit", reserve)
    return sizes


def test_exchange_reserves_once_for_swap_rows_including_partial_round(requests):
    result = _exchange(5)
    assert result.energy_history.shape == result.state_index_history.shape == (4, 2)
    _exchange(6, retain_sampled_frames=False, retain_diagnostics=False)
    _exchange(4)
    _exchange(4, atoms=3)
    assert len(requests) == 4
    assert requests[0] == requests[1]
    assert requests[0] - requests[2] == 2 * (4 + 4 + 4)  # One row and conversion buffer.
    assert requests[3] > requests[2]


def test_rejection_precedes_rng_and_system_construction(monkeypatch, prepared):
    def deny(*, additional_bytes):
        assert additional_bytes > 0
        raise MemoryError("replica budget")

    def forbidden(*args, **kwargs):
        pytest.fail("numerical setup before admission")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(replica_exchange, "_initial_replica_carries", forbidden)
    monkeypatch.setattr(artifacts, "build_mlx_system_from_artifact", forbidden)
    with pytest.raises(MemoryError, match="replica budget"):
        _exchange(5)
    with pytest.raises(MemoryError, match="replica budget"):
        batched.run_ligand_receptor_replicas(prepared)


def test_batched_equilibration_and_production_share_one_request(prepared, requests):
    result = batched.run_ligand_receptor_replicas(
        prepared,
        replicas=3,
        steps=3,
        equilibration_steps=2,
        minimize_steps=0,
        sample_interval=1,
        diagnostic_interval=1,
    )
    assert result.metadata["frames"] == 0
    assert result.metadata["diagnostic_points"] == 1
    assert len(requests) == 1
    assert requests[0] >= 3 * estimate_dense_nonbonded_bytes(prepared.atom_count)


def test_batched_projection_follows_retention_and_ignores_unretained_steps(monkeypatch, prepared):
    sizes = []

    def stop(*, additional_bytes):
        sizes.append(additional_bytes)
        raise MemoryError("probe")

    monkeypatch.setattr(_admission, "admit", stop)

    def estimate(steps, **options):
        with pytest.raises(MemoryError, match="probe"):
            batched.run_ligand_receptor_replicas(
                prepared,
                replicas=3,
                selected_replica=1,
                steps=steps,
                sample_interval=2,
                diagnostic_interval=2,
                force=True,
                **options,
            )
        return sizes[-1]

    baseline = estimate(1)
    assert estimate(10_000_000) == baseline
    selected = estimate(101, out="selected.npz", retain_diagnostics=False)
    full = estimate(101, all_replicas_out="all.npz", retain_diagnostics=False)
    assert baseline < selected < full
    # 0, 2, ..., 100, 101. In this history-dominated case both source and
    # stacked coordinates and velocities coexist for the two extra replicas.
    assert full - selected == 2 * 52 * 2 * 2 * prepared.atom_count * 3 * 4
    assert estimate(101, retain_diagnostics=True) > baseline
    assert estimate(101, retain_sampled_frames=True) == full


def test_cache_hit_and_invalid_selection_never_reserve(monkeypatch, prepared, requests):
    monkeypatch.setattr(batched, "_matching_replica_metadata", lambda *a, **kw: {"frames": 3})
    cached = batched.run_ligand_receptor_replicas(prepared, out="cached.npz")
    assert not cached.generated_trajectory
    with pytest.raises(ValueError, match="selected_replica"):
        batched.run_ligand_receptor_replicas(prepared, replicas=2, selected_replica=2)
    assert not requests
