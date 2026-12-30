"""Admission at MD input and segment boundaries, without a live scheduler or files."""

import json
import os
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from weakref import WeakSet
from zipfile import ZipFile

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import (
    RetentionPolicy,
    Simulation,
    _admission,
    artifacts,
    compute_dihedrals,
    forcefields,
    md,
    simulation,
)
from mlx_atomistic._admission_host import HostMemory
from mlx_atomistic.core import Cell
from mlx_atomistic.nonbonded import estimate_dense_nonbonded_bytes
from mlx_atomistic.prep import _worker, _worker_input, synthetic_prepared_system

_LJ_BYTES = estimate_dense_nonbonded_bytes(2, components="lj")


@pytest.fixture
def grants(monkeypatch):
    calls = []
    monkeypatch.setattr(simulation, "monotonic", lambda: 0.0)

    def reserve(planned_bytes=0, *, additional_bytes=0, refresh=False, mlx_sample=None):
        calls.append((planned_bytes, additional_bytes, refresh))
        return 2**30

    monkeypatch.setattr(_worker, "admit", reserve)
    monkeypatch.setattr(simulation, "admit", reserve)
    monkeypatch.setattr(simulation, "_frame_stores", WeakSet())
    monkeypatch.setattr(mx, "get_active_memory", lambda: 120)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 70)
    return calls


def _session():
    positions = np.array([[0, 0, 0], [1.2, 0, 0]], dtype=np.float32)
    return Simulation(
        positions,
        np.zeros_like(positions),
        thermostat=md.LangevinThermostat(seed=12),
        evaluation_interval=2,
        sample_interval=1,
        retention=RetentionPolicy.ring(max_bytes=512),
    )


def test_one_process_request_per_segment_includes_other_live_frames(grants):
    a, b = _session(), _session()
    projected = a.frames.projected_bytes(1)
    with pytest.raises(MemoryError, match="step 0"):
        a.run(5, max_working_set_bytes=1)
    assert grants == []
    a.run(5, max_working_set_bytes=2**40)
    b.run(1)
    a.run(2)
    assert grants == [
        (190 + projected + _LJ_BYTES, projected + _LJ_BYTES, True),
        (190 + 2 * projected + _LJ_BYTES, projected + _LJ_BYTES, True),
        (190 + 2 * projected + _LJ_BYTES, _LJ_BYTES, True),
    ]


@pytest.mark.parametrize(
    ("swapouts", "pressure", "split", "must_stop"),
    [
        (0, False, False, False),
        (0, False, True, True),
        (0, True, False, True),
        (None, False, False, True),
    ],
    ids=["macos-phase", "macos-new-entry", "macos-pressure", "linux-phase"],
)
def test_phase_admission_after_host_headroom_falls(
    monkeypatch, grants, swapouts, pressure, split, must_stop
):
    reference = _session()
    reference.run(6)
    sim = _session()
    # Replay the available memory and unused part of an existing 2 GiB
    # reservation. No pages are allocated to manufacture host pressure.
    held = 2 << 30
    calls = []

    def reserve(planned, *, additional_bytes, refresh, mlx_sample):
        calls.append((sim.step, additional_bytes))
        host = HostMemory(
            128 << 30,
            3_715_973_120 if sim.step else 64 << 30,
            pressure and sim.step > 0,
            swapouts,
        )
        with monkeypatch.context() as mock:
            mock.setattr(_admission, "host_memory", lambda: host)
            mock.setattr(_admission, "process_usage", lambda pid: (42, 316_031_912))
            mock.setattr(_admission, "recent_swapout", lambda *a, **kw: False)
            result = _admission._decide(
                {os.getpid(): (42, held)}, planned, additional_bytes, sum(mlx_sample), mlx_sample[1]
            )
        return result["grant_bytes"]

    with monkeypatch.context() as phase:
        phase.setattr(simulation, "monotonic", lambda: float(sim.step))
        phase.setattr(simulation, "admit", reserve)
        if split:
            sim.run(2)
        if must_stop:
            with pytest.raises(MemoryError, match="compute admission denied"):
                sim.run(6 - sim.step)
            assert sim.step == 2 and not sim.advance_incomplete
        else:
            sim.run(6)
            assert sim.step == 6
    assert calls[0][0] == 0 and calls[0][1] > 0
    assert calls[1][0] == 2 and (calls[1][1] > 0) == split
    if must_stop:
        sim.run(6 - sim.step)
    else:
        assert all(extra == 0 for _, extra in calls[1:])
    actual, expected = sim.checkpoint(), reference.checkpoint()
    for name in ("positions", "velocities", "forces", "prng_key"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


def test_post_phase_dihedrals_match_periodic_samples(monkeypatch):
    xyz = np.array([[9.4, 1, 1], [0.6, 1, 1], [0.6, 2.2, 1], [0.6, 2.2, 2.2]], np.float32)
    quads = [[0, 1, 2, 3]]
    samples = []

    def observe(event):
        if event.event_type == "sample":
            angles = compute_dihedrals(event.state.positions, quads, cell=event.cell)
            samples.append((event.step, angles))

    sim = Simulation(
        xyz,
        np.zeros_like(xyz),
        cell=Cell.cubic(10),
        sample_interval=2,
        retention=RetentionPolicy.strict(max_bytes=4096),
        sinks=(observe,),
    )
    sim.run(8)
    assert [step for step, _ in samples] == [0, 2, 4, 6, 8]
    assert not np.allclose(samples[0][1], compute_dihedrals(xyz, quads))
    ((positions, _, cells, steps, _),) = sim.frames.iter_chunk_views()
    np.testing.assert_array_equal(steps, [step for step, _ in samples])
    requests = []
    admit = _admission.admit

    def record(**kwargs):
        requests.append(kwargs["additional_bytes"])
        return admit(**kwargs)

    monkeypatch.setattr(_admission, "admit", record)
    angles = compute_dihedrals(positions, quads, cell=cells)
    assert len(requests) == 1 and requests[0] >= angles.nbytes
    np.testing.assert_allclose(angles, [a for _, a in samples], atol=1e-12, rtol=0)


def test_pressure_recheck_stops_before_next_block_and_preserves_state(monkeypatch, grants):
    monkeypatch.setattr(md, "monotonic", lambda: pytest.fail("direct clock inside live advance"))
    sim = _session()
    times = iter([0.0, 0.5, 1.0])
    monkeypatch.setattr(simulation, "monotonic", lambda: next(times))

    def reserve(size, *, additional_bytes, refresh, mlx_sample):
        grants.append((sim.step, additional_bytes, refresh))
        if sim.step:
            raise MemoryError("recent swap-out")
        return 2**30

    with monkeypatch.context() as patch:
        patch.setattr(simulation, "admit", reserve)
        with pytest.raises(MemoryError, match="recent swap-out"):
            sim.run(6)
    assert len(grants) == 2 and grants[-1] == (4, 0, True)
    assert sim.step == 4 and not sim.advance_incomplete
    monkeypatch.setattr(simulation, "monotonic", lambda: 2.0)
    sim.run(2)
    assert sim.step == 6
    whole = _session()
    whole.run(6)
    actual, expected = sim.checkpoint(), whole.checkpoint()
    for name in ("positions", "velocities", "forces", "prng_key"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


@pytest.mark.parametrize("limit", ["budget", "admission"])
def test_all_pairs_refusal_leaves_the_session_ready(monkeypatch, grants, limit):
    positions = np.array([[1, 1, 1], [2.2, 1, 1]], dtype=np.float32)

    def session(budget):
        term = forcefields.NonbondedPotential(
            [1.0, 1.0], [0.5, 0.5], [0.5, -0.5],
            cutoff=2.5, switch_distance=2.0, memory_budget_bytes=budget,
        )
        return Simulation(
            positions, np.zeros_like(positions), cell=Cell.cubic(8), force_terms=term
        )

    def deny(*args, **kwargs):
        raise MemoryError("exceeds memory budget of the host")

    # The segment forecast covers every step, so no evaluation asks again.
    monkeypatch.setattr(_admission, "admit", lambda **_: pytest.fail("second admission"))
    sim = session(1 if limit == "budget" else None)
    with monkeypatch.context() as patch:
        built = "pair list built before the refusal"
        patch.setattr(forcefields, "range", lambda *_: pytest.fail(built), raising=False)
        if limit == "admission":
            patch.setattr(simulation, "admit", deny)
        with pytest.raises(MemoryError, match="exceeds memory budget"):
            sim.run(2)
    assert grants == [] and sim.step == 0 and not sim.advance_incomplete
    if limit == "admission":
        sim.run(2)
        assert sim.step == 2 and len(grants) == 1


@pytest.mark.parametrize("backend", ["auto", "mlx_tiled"])
@pytest.mark.parametrize("with_override", [False, True])
def test_dense_and_tiled_refusal_before_advance(monkeypatch, grants, backend, with_override):
    from mlx_atomistic.charmm_terms import CHARMMNBFIXPairOverridePotential

    positions = np.array([[1, 1, 1], [2.2, 1, 1]], dtype=np.float32)
    kwargs = dict(
        sigma=[1.0, 1.0], epsilon=[0.5, 0.5], charges=[0.5, -0.5],
        cutoff=2.5, backend=backend,
    )
    if with_override:
        term = CHARMMNBFIXPairOverridePotential(
            **kwargs, nbfix_pairs=[(0, 1)], nbfix_sigma=[1.1], nbfix_epsilon=[0.3]
        )
    else:
        term = forcefields.NonbondedPotential(**kwargs, tile_size=1)
    sim = Simulation(positions, np.zeros_like(positions), cell=Cell.cubic(8), force_terms=term)
    expected = estimate_dense_nonbonded_bytes(2, components="combined")
    if backend == "mlx_tiled" and not with_override:
        expected //= 2

    def deny_scratch(*args, additional_bytes=0, **kwargs):
        if additional_bytes >= expected:
            raise MemoryError("host scratch unavailable")
        return 2**30

    with monkeypatch.context() as patch:
        patch.setattr(simulation, "admit", deny_scratch)
        patch.setattr(_admission, "admit", deny_scratch)
        with pytest.raises(MemoryError, match="host scratch unavailable"):
            sim.run(1)
    assert sim.step == 0 and not sim.advance_incomplete
    assert sim.summary()["step"] == 0
    monkeypatch.setattr(_admission, "admit", lambda **_: pytest.fail("second admission"))
    sim.run(1)
    assert sim.step == 1 and grants[0][1] == expected


@pytest.mark.parametrize("limit", ["constructor_budget", "inner_budget", "admission"])
def test_charmm_nbfix_all_pairs_refusal_precedes_pairs_and_keeps_session_usable(
    monkeypatch, grants, limit
):
    from mlx_atomistic.charmm_terms import CHARMMNBFIXPairOverridePotential
    from mlx_atomistic.lj import _lj_workspace_bytes
    from mlx_atomistic.neighbors import NeighborListManager

    positions = np.array([[1, 1, 1], [2.2, 1, 1]], dtype=np.float32)
    cell = Cell.cubic(8.0)
    term = CHARMMNBFIXPairOverridePotential(
        sigma=[1.0, 1.0],
        epsilon=[0.5, 0.5],
        charges=[0.5, -0.5],
        nbfix_pairs=[(0, 1)],
        nbfix_sigma=[1.1],
        nbfix_epsilon=[0.3],
        cutoff=2.5,
        switch_distance=2.0,
        memory_budget_bytes=1 if limit == "constructor_budget" else None,
    )
    if limit == "inner_budget":
        object.__setattr__(term.potential, "memory_budget_bytes", 1)
    if limit == "admission":
        assert _lj_workspace_bytes(2, (term,), neighbor_manager=None, cell=cell) == (
            term.potential._all_pairs_workspace_bytes(2, cell)
        )

    sim = Simulation(
        positions,
        np.zeros_like(positions),
        cell=cell,
        force_terms=term,
    )
    monkeypatch.setattr(_admission, "admit", lambda **_: pytest.fail("second admission"))

    def deny(*args, **kwargs):
        raise MemoryError("host admission denied")

    with monkeypatch.context() as patch:
        built = "pair list built before the refusal"
        patch.setattr(forcefields, "range", lambda *_: pytest.fail(built), raising=False)
        if limit == "admission":
            patch.setattr(simulation, "admit", deny)
        with pytest.raises(MemoryError) as exc_info:
            sim.run(2)
    message = str(exc_info.value)
    if limit == "admission":
        assert "host admission denied" in message
    else:
        assert "exceeds memory budget" in message
        assert "estimated_bytes=" in message
        assert "memory_budget_bytes=1" in message
        assert "CHARMMNBFIXPairOverridePotential" in message
        assert "NonbondedPotential" in message
        assert (
            "Pass a neighbor manager or explicit pairs, or raise memory_budget_bytes."
            not in message
        )
    assert grants == [] and sim.step == 0 and not sim.advance_incomplete
    assert sim.summary()["step"] == 0
    assert sim.inspect().step == 0

    # Once budget or admission permits, the same Simulation session recovers cleanly.
    if limit != "admission":
        object.__setattr__(term.potential, "memory_budget_bytes", None)
    sim.run(2)
    assert sim.step == 2 and not sim.advance_incomplete and len(grants) == 1

    # Passing a neighbor manager also fails early before setting advance_incomplete.
    with_neighbors = Simulation(
        positions,
        np.zeros_like(positions),
        cell=cell,
        force_terms=term,
        neighbor_manager=NeighborListManager(cell, cutoff=2.5),
    )
    with pytest.raises(ValueError, match="require full-system nonbonded evaluation"):
        with_neighbors.run(2)
    assert with_neighbors.step == 0 and not with_neighbors.advance_incomplete


@pytest.mark.parametrize("limit", ["budget", "admission"])
@pytest.mark.parametrize("soft_core", [False, True])
def test_pair_restricted_preflight_forecasts_listed_pairs_and_keeps_session_usable(
    monkeypatch, grants, limit, soft_core
):
    from mlx_atomistic.forcefields import (
        PairRestrictedNonbondedPotential,
        SoftCoreNonbondedPotential,
        _listed_pair_workspace,
    )
    from mlx_atomistic.lj import _lj_workspace_bytes
    from mlx_atomistic.neighbors import NeighborListManager

    positions = np.array(
        [[1.0, 1.0, 1.0], [2.2, 1.0, 1.0], [1.0, 2.5, 1.0]],
        dtype=np.float32,
    )
    cell = Cell.cubic(8.0)
    base = forcefields.NonbondedPotential(
        sigma=[1.0, 1.0, 1.0],
        epsilon=[0.5, 0.5, 0.5],
        charges=[0.4, -0.4, 0.2],
        cutoff=2.5,
        exception_pairs=[(0, 1)],
        exception_charge_products=[-0.05],
        exception_sigma=[0.95],
        exception_epsilon=[0.2],
        nbfix_pairs=[(1, 2)],
        nbfix_sigma=[1.1],
        nbfix_epsilon=[0.3],
        memory_budget_bytes=1 if limit == "budget" else None,
    )
    inner = (
        SoftCoreNonbondedPotential(base, lambda_lj=0.5, lambda_electrostatics=0.5)
        if soft_core
        else base
    )
    term = PairRestrictedNonbondedPotential(inner, pairs=[(0, 2), (1, 2)])
    # Two listed pairs plus one explicit exception pair, with one NBFIX override.
    expected = sum(_listed_pair_workspace(3, cell, 1))
    if limit == "admission":
        assert _lj_workspace_bytes(3, (term,), neighbor_manager=None, cell=cell) == expected
        assert (
            _lj_workspace_bytes(
                3,
                (term,),
                neighbor_manager=NeighborListManager(cell, cutoff=2.5),
                cell=cell,
            )
            == expected
        )

    sim = Simulation(positions, np.zeros_like(positions), cell=cell, force_terms=term)
    monkeypatch.setattr(_admission, "admit", lambda **_: pytest.fail("second admission"))

    def deny(*args, **kwargs):
        raise MemoryError("host admission denied")

    with monkeypatch.context() as patch:
        if limit == "admission":
            patch.setattr(simulation, "admit", deny)
        with pytest.raises(MemoryError) as exc_info:
            sim.run(2)
    message = str(exc_info.value)
    if limit == "admission":
        assert "host admission denied" in message
    else:
        assert "exceeds memory budget" in message
        assert f"estimated_bytes={expected}" in message
        assert "memory_budget_bytes=1" in message
    assert grants == [] and sim.step == 0 and not sim.advance_incomplete
    assert sim.summary()["step"] == 0
    assert sim.inspect().step == 0

    if limit == "budget":
        target = term.potential.potential if soft_core else term.potential
        object.__setattr__(target, "memory_budget_bytes", None)
    sim.run(2)
    assert sim.step == 2 and not sim.advance_incomplete
    assert len(grants) == 1 and grants[0][1] == expected


@pytest.mark.parametrize("ceiling", [None, 2**40, 300])
def test_first_block_growth_obeys_the_caller_ceiling_not_the_initial_grant(
    monkeypatch, grants, ceiling
):
    sim = _session()
    frames = sim.frames.projected_bytes(1)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 120 if sim.step == 0 else 400)

    def reserve(size, *, additional_bytes, refresh, mlx_sample):
        assert sum(mlx_sample) == (190 if sim.step == 0 else 470)
        grants.append((size, additional_bytes, refresh))
        return size

    monkeypatch.setattr(simulation, "admit", reserve)
    expected = [(190 + frames + _LJ_BYTES, frames + _LJ_BYTES, True)]
    if ceiling == 300:
        with pytest.raises(MemoryError, match=f"step 2: .*max_working_set_bytes={300 + frames}"):
            sim.run(5, max_working_set_bytes=300 + frames)
        assert sim.step == 2 and not sim.advance_incomplete
    else:
        sim.run(5, max_working_set_bytes=ceiling)
        assert sim.step == 5
        expected.append((470 + frames + _LJ_BYTES, _LJ_BYTES, False))
    assert grants == expected


@pytest.mark.parametrize("failure", [MemoryError, RuntimeError])
def test_denied_worker_keeps_the_same_boundary_and_control_channel(monkeypatch, grants, failure):
    sim = _session()
    guard = SimpleNamespace(identity="source", check=lambda: None)
    owner = _worker._Owner(sim, guard, "cpu", None)
    before = sim.checkpoint().metadata["session_boundary_sha256"]
    command = dict(op="run", request_id="run", step=0, revision=0, identity="source", steps=3)
    monkeypatch.setattr(mx, "clear_cache", lambda: pytest.fail("only admission owns cache retry"))

    def deny(*args, **kwargs):
        grants.append((args, kwargs))
        raise failure("no grant")

    with monkeypatch.context() as patch:
        patch.setattr(simulation, "admit", deny)
        for change in (dict(step=2), dict(steps=0), dict(identity="wrong")):
            assert "error" in owner.dispatch(command | change)[0]
        assert not grants
        receipt, done = owner.dispatch(command)
        assert not done and "no grant" in receipt["error"]
        assert receipt["step"] == receipt["revision"] == sim.frames.allocated_bytes == 0
        assert sim.checkpoint().metadata["session_boundary_sha256"] == before
        assert owner.dispatch(command)[0] == receipt
        assert owner.dispatch({"op": "status"})[0]["state"] == "idle"
        assert len(grants) == 1
    accepted = command | dict(request_id="retry")
    assert owner.dispatch(accepted)[0]["step"] == 3
    assert owner.dispatch(accepted)[0]["step"] == 3
    assert len(grants) == 2
    monkeypatch.setattr(simulation, "admit", deny)
    assert owner.dispatch(dict(op="release", step=3, revision=1, request_id="release"))[1]
    assert len(grants) == 2


def test_retained_growth_denial_reports_committed_boundary_without_replay(monkeypatch, grants):
    sim = _session()
    guard = SimpleNamespace(identity="source", check=lambda: None)
    owner = _worker._Owner(sim, guard, "cpu", None)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 120 if sim.step == 0 else 400)

    def reserve(size, *, additional_bytes=0, refresh=False, mlx_sample=None):
        grants.append((size, refresh))
        if not refresh:
            raise MemoryError("new resident buffers")
        return size

    monkeypatch.setattr(simulation, "admit", reserve)
    command = dict(op="run", request_id="run", step=0, revision=0, identity="source", steps=3)
    receipt, _ = owner.dispatch(command)
    assert "new resident buffers" in receipt["error"]
    assert receipt["revision"] == 1 and receipt["step"] == 2
    assert not sim.advance_incomplete
    assert owner.dispatch(command)[0] == receipt
    assert grants == [
        (190 + sim.frames.allocated_bytes + _LJ_BYTES, True),
        (470 + sim.frames.allocated_bytes + _LJ_BYTES, False),
    ]


def _pipe(prepared):
    stream = BytesIO()
    _worker_input.write_prepared(stream, prepared)
    stream.seek(0)
    return stream


def test_pipe_reserves_before_array_body(monkeypatch, grants):
    source = synthetic_prepared_system()
    stream = _pipe(source)
    header_end = 4 + int.from_bytes(stream.getvalue()[:4])
    size = len(stream.getvalue()) - header_end

    def reject(planned_bytes, *, additional_bytes):
        assert planned_bytes == additional_bytes == size
        raise MemoryError("denied")

    monkeypatch.setattr(_worker, "admit", reject)
    with pytest.raises(MemoryError, match="denied"):
        _worker._prepare(stream, {}, 2**40)
    assert stream.tell() == header_end


def _archive(monkeypatch, *, compressed=True):
    source = synthetic_prepared_system()
    arrays = {name: getattr(source, name) for name in _worker_input._ARRAY_NAMES}
    arrays["extra"] = np.zeros(65536, dtype=np.float32)
    arrays["extension"] = np.zeros(2, dtype=[("label", "U3"), ("value", ">f8")])
    arrays["positions"] = np.asfortranarray(source.positions)
    del arrays["molecule_ids"]
    stream = BytesIO()
    save = np.savez_compressed if compressed else np.savez
    save(stream, **arrays)
    stream.seek(0)

    class PreparedPath(Path):
        def is_file(self):
            return self.suffix == ".json"

        def exists(self):
            return True

        def read_text(self):
            return json.dumps(source.metadata.to_json_dict())

    handles = []
    load = np.load

    def open_archive(path, **options):
        assert path == Path("prepared/prepared_system.npz")
        stream.seek(0)
        data = load(stream, **options)
        handles.append(data.zip)
        return data

    monkeypatch.setattr(artifacts, "Path", PreparedPath)
    monkeypatch.setattr(np, "load", open_archive)
    monkeypatch.setattr(artifacts._admission, "admit", _worker.admit)
    return stream, sum(a.nbytes for a in arrays.values()), handles


def _load_route(route, limit=None):
    from mlx_atomistic.prep import simulation_from_prepared

    if route == "worker":
        return _worker._prepare(_pipe("prepared"), {}, limit)
    if route == "simulation":
        return simulation_from_prepared("prepared")
    return artifacts.load_prepared_mlx_artifact("prepared/prepared_system.json")


@pytest.mark.parametrize("route", ["artifact", "simulation", "worker"])
@pytest.mark.parametrize("compressed", [True, False])
def test_archive_preflights_decoded_bytes_on_the_same_handle(
    monkeypatch, grants, route, compressed
):
    stream, size, handles = _archive(monkeypatch, compressed=compressed)
    if compressed:
        assert len(stream.getvalue()) < size
    original = np.lib.npyio.NpzFile.__getitem__
    preflight = artifacts._archive_array_bytes
    checked_handles = []

    def inspect(archive):
        assert archive.fp is stream and not grants
        checked_handles.append(archive)
        return preflight(archive)

    def checked(data, key):
        assert checked_handles == handles == [data.zip]
        assert data.zip.fp is stream and grants == [(size, size, False)]
        return original(data, key)

    monkeypatch.setattr(artifacts, "_archive_array_bytes", inspect)
    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", checked)
    restored = _load_route(route, size)
    assert len(handles) == 1 and handles[0].fp is None
    assert grants == [(size, size, False)]
    if route == "artifact":
        assert restored.atom_count == 2
        assert restored.arrays["positions"].flags.f_contiguous
        assert restored.arrays["extension"].dtype.names == ("label", "value")
    else:
        assert restored.summary()["n_atoms"] == 2 and restored.step == 0


def test_worker_ceiling_precedes_admission_and_does_not_affect_later_loads(monkeypatch, grants):
    _, size, handles = _archive(monkeypatch)
    with pytest.raises(MemoryError, match="max_bytes"):
        _load_route("worker", size - 1)
    assert not grants and handles[0].fp is None
    assert _load_route("artifact").atom_count == 2
    assert grants == [(size, size, False)]


@pytest.mark.parametrize("route", ["artifact", "simulation", "worker"])
def test_archive_refusal_precedes_first_payload(monkeypatch, grants, route):
    _, size, handles = _archive(monkeypatch)

    def deny(planned_bytes, *, additional_bytes):
        assert planned_bytes == additional_bytes == size
        raise MemoryError("archive refused")

    monkeypatch.setattr(artifacts._admission, "admit", deny)
    monkeypatch.setattr(
        np.lib.npyio.NpzFile, "__getitem__", lambda *_: pytest.fail("unexpected payload read")
    )
    with pytest.raises(MemoryError, match="archive refused"):
        _load_route(route)
    assert len(handles) == 1 and handles[0].fp is None


@pytest.mark.parametrize("route", ["artifact", "simulation", "worker"])
def test_forged_archive_shape_rejected_before_decoding(monkeypatch, grants, route):
    stream, _, handles = _archive(monkeypatch)
    header = BytesIO()
    np.lib.format.write_array_header_1_0(
        header,
        {"descr": "<f4", "shape": (2**34,), "fortran_order": False},
    )
    with ZipFile(stream, "a") as archive:
        archive.writestr("oversized.npy", header.getvalue())
    monkeypatch.setattr(
        np.lib.npyio.NpzFile, "__getitem__", lambda *_: pytest.fail("unexpected payload read")
    )
    with pytest.raises(ValueError, match="archive entry"):
        _load_route(route)
    assert not grants and handles[0].fp is None


def test_archive_ambiguous_member_cannot_redirect_a_validated_key(monkeypatch, grants):
    stream, _, handles = _archive(monkeypatch)
    with ZipFile(stream, "a") as archive:
        archive.writestr("positions.npy.npy", b"")
    with pytest.raises(ValueError, match="ambiguous"):
        _load_route("artifact")
    assert not grants and handles[0].fp is None
