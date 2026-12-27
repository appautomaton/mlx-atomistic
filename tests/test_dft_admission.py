from __future__ import annotations

import mlx.core as mx
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.dft import (
    BandPath,
    GTHProjectorChannel,
    KPoint,
    KPointMesh,
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicFrozenDensity,
    PeriodicKohnShamOperator,
    PeriodicSCFConfig,
    PlaneWaveBasis,
    PseudopotentialData,
    PseudopotentialFormat,
    RealSpaceGrid,
    SCFConfig,
    atomic_radial,
    run_periodic_band_structure,
    run_periodic_scf,
    run_periodic_scf_checkpointed,
    run_scf,
    scf,
    solve_periodic_eigenproblem,
)
from mlx_atomistic.dft import _periodic_band as band
from mlx_atomistic.dft import _periodic_checkpoint_codec as codec
from mlx_atomistic.dft import _periodic_checkpoint_runner as checkpoint
from mlx_atomistic.dft import _periodic_davidson as davidson
from mlx_atomistic.dft import _periodic_scf_engine as engine
from mlx_atomistic.dft._compact import _CompactBatchPolicy
from mlx_atomistic.dft._memory import _compact_davidson_bytes
from mlx_atomistic.dft._periodic_davidson_context import _FixedHamiltonianToken
from mlx_atomistic.dft._periodic_davidson_scheduler import (
    _DavidsonApplicationTicket,
    _DavidsonScheduler,
)
from mlx_atomistic.dft._periodic_orthonormalization import _Complex64RankPolicy


def _unexpected(*_args, **_kwargs):
    pytest.fail("reached a numerical allocation after admission was denied")


@pytest.fixture
def periodic_problem():
    system = PeriodicDFTSystem(
        (6.0, 6.0, 6.0),
        (6, 6, 6),
        ((2.0, 3.0, 3.0), (4.0, 3.0, 3.0)),
        PseudopotentialData(
            element="H",
            format=PseudopotentialFormat.GTH,
            valence_charge=1.0,
            gth_rloc=0.25,
            gth_coefficients=(-1.0,),
            gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
        ),
    )
    return dict(
        system=system,
        cutoff_hartree=2.5,
        kpoint_mesh=KPointMesh([KPoint((0.0, 0.0, 0.0), coordinate_system="reduced")]),
        config=PeriodicSCFConfig(
            max_iterations=3,
            min_iterations=3,
            orbital_tolerance=1e-3,
            mixer="linear",
            davidson=PeriodicDavidsonConfig(tolerance=1e-3, max_subspace_size=12),
            max_batch_transient_bytes=1 << 30,
        ),
    )


@pytest.fixture
def budget(monkeypatch):
    class FakeBudget:
        limit = 0

        def __init__(self):
            self.requests = []

        def admit(self, planned_bytes=0, *, additional_bytes=0, refresh=False):
            requested = max(planned_bytes, additional_bytes)
            self.requests.append(requested)
            if requested > self.limit:
                raise MemoryError("test budget exhausted")
            return self.limit

    value = FakeBudget()
    monkeypatch.setattr(_admission, "admit", value.admit)
    return value


def test_periodic_admission_precedes_setup_and_skips_invalid_requests(
    monkeypatch, budget, periodic_problem
):
    monkeypatch.setattr(engine, "_get_or_build_fixed_cell_plan", _unexpected)
    with pytest.raises(ValueError, match="n_bands"):
        run_periodic_scf(**periodic_problem, n_bands=0)
    assert budget.requests == []
    with pytest.raises(MemoryError, match="test budget"):
        run_periodic_scf(**periodic_problem)
    assert len(budget.requests) == 1
    assert budget.requests[0] > periodic_problem["system"].grid.size * 16


def test_periodic_admission_occurs_at_setup_for_fresh_and_resumed_cpu_scf(
    monkeypatch, budget, periodic_problem
):
    assert mx.default_device().type == mx.DeviceType.cpu
    budget.limit = 1 << 20
    paused = run_periodic_scf(**periodic_problem, pause_after_iteration=1)
    assert paused.status == "paused"
    assert len(budget.requests) == 2
    assert all(0 < request < budget.limit for request in budget.requests)
    budget.requests.clear()
    resumed = run_periodic_scf(**periodic_problem, continue_from=paused.continuation)
    assert resumed.iterations == 3
    assert len(budget.requests) == 2

    budget.limit = budget.requests[0]
    monkeypatch.setattr(engine, "_periodic_nonlocal_operator", _unexpected)
    with pytest.raises(MemoryError, match="test budget"):
        run_periodic_scf(**periodic_problem, continue_from=paused.continuation)


def test_disk_resume_admission_precedes_checkpoint_array_decode(
    monkeypatch, budget, periodic_problem
):
    manifest = {
        "files": [
            {"path": "metadata.json", "byte_size": 20},
            {"path": "density.npy", "byte_size": 400},
            {"path": "coefficients.npy", "byte_size": 300},
        ]
    }
    monkeypatch.setattr(checkpoint, "_coerce_identity", lambda value: value)
    monkeypatch.setattr(checkpoint, "_validate_execution_calculation_binding", lambda *_: None)
    monkeypatch.setattr(
        checkpoint,
        "_validated_checkpoint_metadata",
        lambda *_args, **_kwargs: (None, manifest, {"completed_iteration": 1}),
    )
    monkeypatch.setattr(codec, "_read_npy", _unexpected)
    with pytest.raises(MemoryError, match="test budget"):
        run_periodic_scf_checkpointed(**periodic_problem, execution_context={}, resume_from="seed")
    assert budget.requests == [1100]

    monkeypatch.setattr(codec, "_coerce_identity", checkpoint._coerce_identity)
    monkeypatch.setattr(
        codec,
        "_validate_execution_calculation_binding",
        checkpoint._validate_execution_calculation_binding,
    )
    monkeypatch.setattr(
        codec, "_validated_checkpoint_metadata", checkpoint._validated_checkpoint_metadata
    )
    with pytest.raises(MemoryError, match="test budget"):
        codec.load_periodic_scf_checkpoint("seed", **periodic_problem, execution_context={})
    assert budget.requests == [1100, 1100]


def test_standalone_solves_check_the_budget_before_work(monkeypatch, budget, periodic_problem):
    system = periodic_problem["system"]
    grid = system.grid
    density = mx.full(grid.shape, 2.0 / grid.volume)
    source = PeriodicFrozenDensity(density=density, cutoff_hartree=2.5, electron_count=2.0)
    path = BandPath([KPoint((0.0, 0.0, 0.0), coordinate_system="reduced")])
    monkeypatch.setattr(band._PeriodicBandController, "_build_effective_potential", _unexpected)
    with pytest.raises(MemoryError, match="test budget"):
        run_periodic_band_structure(system, source, path, n_bands=1)

    operator = PeriodicKohnShamOperator(PlaneWaveBasis(grid, 2.5), mx.zeros(grid.shape))
    monkeypatch.setattr(davidson, "_initial_trial", _unexpected)
    with pytest.raises(MemoryError, match="test budget"):
        solve_periodic_eigenproblem(operator, n_bands=1)

    grid = RealSpaceGrid((4, 4, 4), (6.0, 6.0, 6.0))
    monkeypatch.setattr(scf, "_local_field", _unexpected)
    with pytest.raises(MemoryError, match="test budget"):
        run_scf(grid, mx.zeros(grid.shape), config=SCFConfig(solver="dense"))
    assert budget.requests[-1] >= 16 * grid.size**2

    monkeypatch.setattr(atomic_radial, "make_shifted_log_grid", _unexpected)
    with pytest.raises(MemoryError, match="test budget"):
        atomic_radial.solve_all_electron_atom(1, {(1, 0): 1.0}, n_grid=50)
    assert len(budget.requests) == 4


@pytest.mark.parametrize("shape_policy", ["stable", "finite-buckets"])
@pytest.mark.parametrize(
    ("owners", "batch_cap", "lanes"),
    [(5, 8, 8), (8, 8, 8), (9, 8, 8), (2, 8, 2), (5, 6, 6)],
    ids=["padded", "full", "split", "exact", "capped"],
)
def test_davidson_forecast_covers_the_scheduled_batch(owners, batch_cap, lanes, shape_policy):
    grid = RealSpaceGrid((5, 5, 5), (8.0, 8.0, 8.0))
    basis = PlaneWaveBasis(grid, 8.0)
    operator = PeriodicKohnShamOperator(basis, mx.zeros(grid.shape))
    config = PeriodicDavidsonConfig(max_subspace_size=2)
    rank_policy = _Complex64RankPolicy()
    token = _FixedHamiltonianToken.create(operator, config, 2, rank_policy)
    tickets = tuple(
        _DavidsonApplicationTicket(
            lane_id=f"lane-{index}",
            operator=operator,
            config=config,
            n_bands=2,
            rank_policy=rank_policy,
            token=token,
            vectors=davidson._initial_trial(basis, 2, None),
            observer=None,
        )
        for index in range(owners)
    )
    batches = []
    scheduler = _DavidsonScheduler(
        policy=_CompactBatchPolicy(batch_cap=batch_cap, shape_policy=shape_policy),
        submission_callback=lambda _status, _index, submission, batch, _failures: batches.append(
            (len(submission), batch)
        ),
    )
    scheduler.bind(tickets)
    assert not scheduler.apply(tickets).failures

    def forecast(count, max_transient_bytes=1 << 30):
        return _compact_davidson_bytes(
            grid.size,
            (basis.active_count,) * count,
            n_bands=2,
            max_subspace_size=2,
            batch_cap=batch_cap,
            max_transient_bytes=max_transient_bytes,
        )

    logical, batch = batches[0]
    assert (logical, batch.lane_capacity) == (min(owners, batch_cap), lanes)
    # A zero transient limit leaves only the solve states, one set per owner.
    states = forecast(owners, 0)
    assert states * lanes == forecast(lanes, 0) * owners
    transient = forecast(owners) - states
    assert transient == forecast(lanes) - forecast(lanes, 0)
    assert transient >= operator._estimated_batch_transient_bytes((operator,) * logical, batch)
