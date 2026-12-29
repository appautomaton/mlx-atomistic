"""Direct MD and minimization admission with small in-memory CPU workloads."""

from io import BytesIO

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission, forcefields, md, pme
from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import NonbondedPotential, SoftCoreNonbondedPotential
from mlx_atomistic.io import RuntimeTraceReporter, StreamingDCDReporter
from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.nonbonded import estimate_dense_nonbonded_bytes
from mlx_atomistic.prep import run_mlx, synthetic_prepared_system
from mlx_atomistic.topology import Topology

_POSITIONS = np.array([[1.0, 1.0, 1.0], [2.0, 1.0, 1.0]], dtype=np.float32)
_VELOCITIES = np.zeros_like(_POSITIONS)


class _HarmonicWell:
    def energy_forces(self, positions, cell=None, pairs=None):
        return 0.5 * mx.sum(positions * positions), -positions


class _UnexpectedForce:
    def energy_forces(self, positions, cell=None, pairs=None):
        pytest.fail("force evaluation ran before admission")


def _nonbonded(**options):
    settings = dict(sigma=[1.0, 1.0], epsilon=[0.5, 0.5], charges=[0.5, -0.5], cutoff=2.5)
    return NonbondedPotential(**(settings | options))


_PME = dict(
    electrostatics="pme",
    pme_config=pme.PMEConfig(mesh_shape=(8, 8, 8), alpha=0.4, real_cutoff=2.5),
)


@pytest.fixture
def grants(monkeypatch):
    issued = []
    monkeypatch.setattr(md, "monotonic", lambda: 0.0)

    def grant(*, additional_bytes):
        assert additional_bytes > 0
        issued.append(additional_bytes)
        return additional_bytes

    monkeypatch.setattr(_admission, "admit", grant)
    return issued


def _deny_refresh(monkeypatch, *times):
    clock = iter(times)
    monkeypatch.setattr(md, "monotonic", lambda: next(clock))
    original = _admission.admit

    def reserve(*args, **kwargs):
        if kwargs.get("refresh"):
            assert not args and kwargs == {"refresh": True}
            raise MemoryError("test pressure")
        return original(*args, **kwargs)

    monkeypatch.setattr(_admission, "admit", reserve)


@pytest.mark.parametrize("ensemble", ["nve", "nvt", "npt"])
def test_continuing_evaluations_only_use_absolute_steps(monkeypatch, grants, ensemble):
    events = []
    _deny_refresh(monkeypatch, 0.0, 0.6, 1.0)
    options = {}
    if ensemble == "npt":
        # Both checks fall inside the first barostat interval.
        options["barostat"] = md.MonteCarloBarostat(interval=10, seed=6)
    with pytest.raises(MemoryError, match=rf"{ensemble.upper()} .*step 6 .*0.600 s.*test pressure"):
        getattr(md, f"simulate_{ensemble}")(
            _POSITIONS, _VELOCITIES, cell=Cell.cubic(8), force_terms=_HarmonicWell(),
            config=md.SimulationConfig(
                initial_step=3, steps=5, evaluation_interval=2, sample_interval=1,
            ),
            reporters=events.append, **options,
        )
    assert len(grants) == 1
    assert [e.step for e in events if e.event_type == "sample"] == [3, 4, 5, 6]


def test_compiled_langevin_checks_completed_blocks_between_recordings(monkeypatch, grants):
    _deny_refresh(monkeypatch, 0.0, 1.2)
    cell = Cell.cubic(8)
    with pytest.raises(MemoryError, match="NVT .*step 2 .*test pressure"):
        md.simulate_nvt(
            _POSITIONS, _VELOCITIES, cell=cell,
            force_terms=md.LennardJonesPotential(cutoff=2.5),
            neighbor_manager=NeighborListManager(cell, cutoff=2.5, skin=0.6),
            config=md.SimulationConfig(
                steps=6, block_size=2, evaluation_interval=6, sample_interval=6,
                diagnostic_interval=6,
            ),
        )


def test_allowed_refresh_preserves_nvt_evaluations_and_state(monkeypatch, grants):
    options = dict(
        force_terms=_HarmonicWell(),
        thermostat=md.LangevinThermostat(seed=22),
        config=md.SimulationConfig(
            steps=10, evaluation_interval=2, sample_interval=10, diagnostic_interval=10,
        ),
    )
    evaluations = []
    evaluate = mx.eval

    def record(*values):
        evaluations.append(len(values))
        return evaluate(*values)

    monkeypatch.setattr(mx, "eval", record)
    reference = md._simulate_nvt(_POSITIONS, _VELOCITIES, **options)
    baseline = evaluations.copy()
    evaluations.clear()
    clock = iter([0.0, 1.0, 1.8, 2.0, 2.1])
    monkeypatch.setattr(md, "monotonic", lambda: next(clock))
    admit = _admission.admit
    refreshes = []

    def reserve(**kwargs):
        if kwargs == {"refresh": True}:
            refreshes.append(len(evaluations))
            return 2**30
        return admit(**kwargs)

    monkeypatch.setattr(_admission, "admit", reserve)
    result = md.simulate_nvt(_POSITIONS, _VELOCITIES, **options)
    assert len(grants) == 1 and len(refreshes) == 2
    assert 0 < refreshes[0] < refreshes[1] < len(evaluations)
    assert evaluations == baseline
    for name in ("positions", "velocities", "forces"):
        np.testing.assert_array_equal(
            getattr(result.final_state, name), getattr(reference.final_state, name)
        )


def test_npt_checks_after_barostat_events_and_before_next_segment(monkeypatch, grants):
    events = []
    _deny_refresh(monkeypatch, 0.0, 0.7, 1.1)
    with pytest.raises(MemoryError, match="NPT .*step 4 .*test pressure"):
        md.simulate_npt(
            _POSITIONS, _VELOCITIES, cell=Cell.cubic(8), force_terms=_HarmonicWell(),
            barostat=md.MonteCarloBarostat(interval=2, seed=6),
            config=md.SimulationConfig(steps=6, sample_interval=2, evaluation_interval=25),
            reporters=events.append,
        )
    assert [(e.event_type, e.step) for e in events if e.event_type != "diagnostic"] == [
        ("sample", 0), ("sample", 2), ("barostat", 2), ("sample", 4), ("barostat", 4),
    ]


@pytest.mark.parametrize("ensemble", ["nve", "nvt", "npt"])
@pytest.mark.parametrize("steps", [0, 1])
def test_no_continuation_check_after_final_step(monkeypatch, grants, ensemble, steps):
    _deny_refresh(monkeypatch, 0.0, 5.0)
    options = {}
    if ensemble == "npt":
        options["barostat"] = md.MonteCarloBarostat(interval=1, seed=6)
    result = getattr(md, f"simulate_{ensemble}")(
        _POSITIONS, _VELOCITIES, cell=Cell.cubic(8), force_terms=_HarmonicWell(),
        config=md.SimulationConfig(steps=steps, evaluation_interval=1), **options,
    )
    assert result.final_state.step == steps
    assert len(grants) == 1


@pytest.mark.parametrize(
    ("equilibrate", "times", "boundary"),
    [
        (0, (0.0, 1.1), "NVT stopped after evaluated step 25"),
        (2, (0.0, 1.1), "NVT equilibration stopped after evaluated step 2"),
        (2, (0.0, 0.6, 1.1), "NVT production stopped after evaluated step 25"),
    ],
)
def test_prepared_nvt_one_clock_across_phases(monkeypatch, equilibrate, times, boundary):
    _deny_refresh(monkeypatch, *times)
    outputs = {}
    with pytest.raises(MemoryError, match=boundary):
        run_mlx(
            synthetic_prepared_system(), steps=26, temperature=1.0, minimize_steps=0,
            equilibration_steps=equilibrate, _capture_outputs=outputs,
        )
    assert "checkpoint" not in outputs and "trajectory" not in outputs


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


@pytest.mark.parametrize("route", ["pairs", "switch", "soft_core", "pme"])
def test_all_pairs_nonbonded_work_is_admitted_once_per_run(grants, route):
    term = potential = {
        "pairs": lambda: _nonbonded(backend="mlx_pairs"),
        "switch": lambda: _nonbonded(switch_distance=2.0),
        "soft_core": _nonbonded,
        "pme": lambda: _nonbonded(**_PME),
    }[route]()
    if route == "soft_core":
        term = SoftCoreNonbondedPotential(potential, lambda_lj=0.5, lambda_electrostatics=0.5)
        potential = term.potential
    cell = Cell.cubic(8)
    config = md.SimulationConfig.production(steps=2, dt=0.001)
    for manager in (None, NeighborListManager(cell, cutoff=2.5)):
        md.simulate_nve(
            _POSITIONS, _VELOCITIES, cell=cell, config=config,
            force_terms=term, neighbor_manager=manager,
        )
    listed, neighbors = grants
    assert listed - neighbors == potential._all_pairs_workspace_bytes(2, cell) > 0


def test_lazy_and_supplied_pair_routes_need_no_full_workspace():
    cell = Cell.cubic(8)
    lazy = Topology(n_atoms=2, eager_nonbonded_pair_limit=0)
    for term, provided in (
        (_nonbonded(switch_distance=2.0, topology=lazy), False),
        (_nonbonded(switch_distance=2.0, memory_budget_bytes=1), True),
        (_nonbonded(memory_budget_bytes=1, **_PME), True),
    ):
        assert term._all_pairs_forecast_bytes(2, cell=cell, pairs_provided=provided) == 0


@pytest.mark.parametrize("with_topology", [False, True])
@pytest.mark.parametrize("route", ["switch", "pme"])
@pytest.mark.parametrize("limit", ["budget", "admission"])
def test_all_pairs_refusal_precedes_the_pair_list(monkeypatch, limit, route, with_topology):
    def deny(*, additional_bytes):
        raise MemoryError("test budget exhausted")

    options = _PME if route == "pme" else dict(switch_distance=2.0)
    term = _nonbonded(
        topology=Topology(n_atoms=2) if with_topology else None,
        memory_budget_bytes=1 if limit == "budget" else None,
        **options,
    )
    monkeypatch.setattr(_admission, "admit", deny)
    # The bare list is a comprehension over range. A topology supplies its own.
    built = "pair list built before the refusal"
    monkeypatch.setattr(forcefields, "range", lambda *_: pytest.fail(built), raising=False)
    monkeypatch.setattr(Topology, "nonbonded_pairs", lambda *_: pytest.fail(built))
    message = "exceeds memory budget" if limit == "budget" else "test budget exhausted"
    with pytest.raises(MemoryError, match=message):
        term.energy_forces(mx.array(_POSITIONS), cell=Cell.cubic(8))


def test_all_pairs_estimate_follows_pairs_box_and_electrostatics():
    atoms = 20_000
    skewed = Cell([[8.0, 0.0, 0.0], [2.0, 8.0, 0.0], [1.0, 2.0, 8.0]])
    switched = _nonbonded(switch_distance=2.0, memory_budget_bytes=None)
    free = switched._all_pairs_workspace_bytes(atoms, None)
    box = switched._all_pairs_workspace_bytes(atoms, Cell.cubic(8))
    assert 0 < free < box < switched._all_pairs_workspace_bytes(atoms, skewed)
    unlimited_pme = _nonbonded(memory_budget_bytes=None, **_PME)
    # One image shift at this size already exceeds the shared graph limit.
    assert unlimited_pme._all_pairs_workspace_bytes(atoms, Cell.cubic(8)) == (
        box + pme._DENSE_SHIFT_PAIR_BYTES * atoms**2 + 125 * pme._SHIFT_TABLE_BYTES
    )
    with pytest.raises(MemoryError, match="neighbor manager"):
        _nonbonded(switch_distance=2.0)._all_pairs_workspace_bytes(atoms, Cell.cubic(8))


def test_single_ion_still_needs_the_pme_image_sum(monkeypatch):
    term = NonbondedPotential(
        [1.0], [0.5], [0.0], cutoff=2.5, memory_budget_bytes=1, **_PME
    )
    cell = Cell.cubic(8)
    monkeypatch.setattr(pme, "_real_space_shifts", lambda *_: pytest.fail("built image table"))
    with pytest.raises(MemoryError, match="exceeds memory budget"):
        term._all_pairs_forecast_bytes(1, cell=cell, pairs_provided=False)
    with pytest.raises(MemoryError, match="exceeds memory budget"):
        term.energy_forces(mx.array(_POSITIONS[:1]), cell)


@pytest.mark.parametrize(("lambda_lj", "lambda_coulomb"), [(0.5, 0.5), (1.0, 1.0)])
def test_lambda_derivative_shares_one_all_pairs_pass_and_traces(
    monkeypatch, lambda_lj, lambda_coulomb
):
    pair_calls = []
    original_pairs = NonbondedPotential._pairs_and_scales

    def record_pairs(self, positions, pairs, *, cell=None):
        pair_calls.append(pairs is None)
        return original_pairs(self, positions, pairs, cell=cell)

    term = _nonbonded(lambda_lj=lambda_lj, lambda_electrostatics=lambda_coulomb)
    positions = mx.array(_POSITIONS)
    batch = mx.stack([positions, positions + mx.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]])])
    explicit = mx.array([[0, 1]], dtype=mx.int32)

    monkeypatch.setattr(NonbondedPotential, "_pairs_and_scales", record_pairs)
    with monkeypatch.context() as patch:
        patch.setattr(mx, "eval", lambda *_: pytest.fail("unexpected mx.eval inside dlambda"))
        energy, forces, derivatives = term.energy_forces_dlambda(positions)
    assert pair_calls == [True]
    pair_calls.clear()

    ref, force_ref, derivative_ref = term.energy_forces_dlambda(positions, pairs=explicit)
    assert pair_calls == [False]
    np.testing.assert_allclose(energy, ref)
    np.testing.assert_allclose(forces, force_ref)
    for name, value in derivatives.items():
        np.testing.assert_allclose(value, derivative_ref[name])

    compiled = mx.compile(term.energy_forces_dlambda)
    c_energy, c_forces, c_derivatives = compiled(positions)
    np.testing.assert_allclose(c_energy, ref)
    np.testing.assert_allclose(c_forces, force_ref)
    for name, value in c_derivatives.items():
        np.testing.assert_allclose(value, derivative_ref[name])

    vmapped = mx.compile(mx.vmap(term.energy_forces_dlambda))
    v_energy, v_forces, v_derivatives = vmapped(batch)
    np.testing.assert_allclose(v_energy[0], ref)
    np.testing.assert_allclose(v_forces[0], force_ref)
    for name, value in v_derivatives.items():
        np.testing.assert_allclose(value[0], derivative_ref[name])


@pytest.mark.parametrize("limit", ["budget", "admission"])
@pytest.mark.parametrize("lambda_lj", [0.5, 1.0])
def test_lambda_derivative_refusal_precedes_the_pair_list(monkeypatch, limit, lambda_lj):
    def deny(*, additional_bytes):
        raise MemoryError("test budget exhausted")

    term = _nonbonded(
        lambda_lj=lambda_lj,
        lambda_electrostatics=lambda_lj,
        memory_budget_bytes=1 if limit == "budget" else None,
    )
    monkeypatch.setattr(_admission, "admit", deny)
    built = "pair list built before the refusal"
    monkeypatch.setattr(forcefields, "range", lambda *_: pytest.fail(built), raising=False)
    message = "exceeds memory budget" if limit == "budget" else "test budget exhausted"
    with pytest.raises(MemoryError, match=message):
        term.energy_forces_dlambda(mx.array(_POSITIONS), cell=Cell.cubic(8))


@pytest.mark.parametrize("cutoff", [2.5, 8.0, 9.0, 30.0])
def test_shift_count_matches_the_table(cutoff):
    cell = Cell([[8.0, 0.0, 0.0], [2.0, 10.0, 0.0], [1.0, 2.0, 12.0]])
    heights = np.asarray(cell.perpendicular_heights, dtype=np.float64)
    shifts = pme._real_space_shifts(cell, heights, cutoff)
    assert len(shifts) == pme._real_space_shift_count(heights, cutoff)


@pytest.mark.parametrize("limit", ["budget", "admission", "direct"])
def test_long_pme_cutoff_is_refused_before_its_shift_table(monkeypatch, limit):
    cell = Cell.cubic(8)
    # This budget is exactly what the usual 125 shifts need.
    budget = _nonbonded(**_PME)._all_pairs_workspace_bytes(2, cell)
    # A cutoff of ten box lengths needs 23**3 shifts.
    config = pme.PMEConfig(mesh_shape=(8, 8, 8), alpha=0.4, real_cutoff=80.0)

    def grant(*, additional_bytes):
        if additional_bytes > budget:
            raise MemoryError("test budget exhausted")

    def build(*_):
        pytest.fail("shift table built before the refusal")

    monkeypatch.setattr(_admission, "admit", grant)
    monkeypatch.setattr(pme, "_real_space_shifts", build)
    positions = mx.array(_POSITIONS)
    message = "exceeds memory budget" if limit == "budget" else "test budget exhausted"
    with pytest.raises(MemoryError, match=message):
        if limit == "direct":
            pme.pme_coulomb_direct_space_energy_forces(
                positions, mx.array([0.5, -0.5]), cell, config=config
            )
        else:
            _nonbonded(
                electrostatics="pme", pme_config=config,
                memory_budget_bytes=budget if limit == "budget" else None,
            ).energy_forces(positions, cell=cell)


def test_grouped_dense_pme_shifts_match_a_single_graph(monkeypatch, grants):
    evaluations = []
    evaluate = mx.eval

    def count(*arrays):
        evaluations.append(len(arrays))
        evaluate(*arrays)

    def dense(**options):
        result = pme._real_space_energy_forces_virial_mx(
            mx.array(_POSITIONS), mx.array([0.5, -0.5]), Cell.cubic(8), np.full(3, 8.0),
            alpha=0.4, cutoff=2.5, coulomb_constant=1.0, **options,
        )
        return [np.asarray(value) for value in result]

    monkeypatch.setattr(mx, "eval", count)
    whole = dense()
    assert not evaluations
    monkeypatch.setattr(pme, "_DENSE_SHIFT_GROUP_BYTES", 1)
    grouped = dense()
    assert len(evaluations) == 124
    for expected, actual in zip(whole, grouped, strict=True):
        np.testing.assert_array_equal(actual, expected)
    energy, forces, _ = dense(include_virial=False)
    np.testing.assert_array_equal(energy, whole[0])
    np.testing.assert_array_equal(forces, whole[1])
    table = 125 * pme._SHIFT_TABLE_BYTES
    one_shift = pme._DENSE_SHIFT_PAIR_BYTES * 2**2
    assert grants == [table + 125 * one_shift, table + one_shift, table + one_shift]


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
