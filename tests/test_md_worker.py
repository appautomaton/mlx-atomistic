"""Live, file-free MD control across independent Python clients."""

import inspect
import json
import secrets
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.prep import _worker_ipc as ipc
from mlx_atomistic.prep import service, simulation_from_prepared, synthetic_prepared_system
from mlx_atomistic.prep._worker import _HISTORY, _Owner
from mlx_atomistic.prep._worker_origin import worker_env


@pytest.fixture
def address(monkeypatch):
    # Never attach to or replace a developer's live worker, including under xdist.
    private = "test_" + secrets.token_hex(9)
    monkeypatch.setattr(ipc, "endpoint", lambda: private)
    try:
        yield private
    finally:
        try:
            session_id = service.current_session_id()
        except service.SessionLostError:
            return
        service.attach(session_id).release()


def _trace_child():
    """Instrument the real owner only in this test, leaving its transport unchanged."""
    import os
    import stat
    import sys

    def audit(evt, args):
        if evt == "open":
            path, _, flags = args
            if (
                path == os.devnull
                or isinstance(path, int)
                and stat.S_ISFIFO(os.fstat(path).st_mode)
            ):
                return
            if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
                raise RuntimeError(f"unexpected write to {path}")
        if evt in {"os.mkdir", "os.remove", "os.rename"}:
            raise RuntimeError(evt)

    sys.addaudithook(audit)
    import mlx.core as mx

    from mlx_atomistic.prep import _worker

    status = _worker._Owner.status

    def probe(owner):
        result = status(owner)
        assert mx.default_device() == (mx.cpu if owner.device == "cpu" else mx.gpu)
        assert owner.sim.state.positions.dtype == mx.float32
        if owner.sim.step == 13:
            checkpoint = owner.sim.checkpoint()
            result["boundary"] = checkpoint.metadata["session_boundary_sha256"]
        return result

    _worker._Owner.status = probe
    _worker.main()


def _first_client():
    import json
    import subprocess
    import sys

    from mlx_atomistic.prep import service, synthetic_prepared_system

    address, device, probe = sys.argv[1:]
    service.ipc.endpoint = lambda: address
    launch = subprocess.Popen

    def instrument(argv, **kwargs):
        assert argv[-2:] == ["-m", "mlx_atomistic.prep._worker"]
        return launch([*argv[:-2], "-c", probe], **kwargs)

    subprocess.Popen = instrument
    client = service.start(
        synthetic_prepared_system(),
        device=device,
        temperature=1.0,
        seed=17,
        sample_interval=5,
        diagnostic_interval=1,
    )
    first = client.run(7, request_id="first", expected_step=0, expected_revision=0)
    print(json.dumps([client.session_id, first]))


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_independent_clients_resume_same_owner_after_launcher_exits(address, device, monkeypatch):
    if device == "gpu" and not mx.metal.is_available():
        pytest.skip("requires Metal")
    probe = inspect.getsource(_trace_child) + "\n_trace_child()"
    launch = inspect.getsource(_first_client) + "\n_first_client()"
    result = subprocess.run(
        [sys.executable, "-B", "-P", "-c", launch, address, device, probe],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
        env=worker_env("cpu"),
    )
    session_id, first = json.loads(result.stdout)
    assert first["step"] == 7 and first["revision"] == 1
    assert service.current_session_id() == session_id
    client = service.attach(session_id)
    assert client.status()["step"] == 7
    # A different process retries a lost reply. Its fresh status must not rebase the request.
    retry = dict(request_id="first", expected_step=0, expected_revision=0)
    assert client.run(7, **retry) == first
    with pytest.raises(service.WorkerError, match="different parameters"):
        client.run(3, **retry)
    with pytest.raises(service.WorkerError, match="stale"):
        client.run(1, **{**retry, "request_id": "stale"})
    stale = service.attach(session_id)
    actual = client.run(6)
    assert actual["step"] == 13 and actual["revision"] == 2
    assert actual["memory"]["frame_bytes"] == 0
    with pytest.raises(service.WorkerError, match="stale"):
        stale.release()
    with pytest.raises(service.WorkerError, match="stale"):
        stale.run(2)
    client.release()
    with pytest.raises(service.SessionLostError):
        service.attach(session_id)

    monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", device)
    with mx.stream(mx.gpu if device == "gpu" else mx.cpu):
        sim = simulation_from_prepared(
            synthetic_prepared_system(),
            temperature=1.0,
            seed=17,
            sample_interval=5,
            diagnostic_interval=1,
        )
        sim.run(13)
        # Binds positions, velocities, forces, step, time, key and neighbor state.
        assert actual["boundary"] == sim.checkpoint().metadata["session_boundary_sha256"]
        assert actual["frames"] == sim.summary()["frames"]
        assert actual["diagnostics"] == sim.summary()["diagnostics"]


def test_one_owner_and_protected_generation(address):
    prepared = replace(synthetic_prepared_system(), cell_lengths=np.full(3, 24.0, dtype=np.float32))
    client = service.start(prepared, temperature=1.0, ensemble="npt", barostat_interval=3)
    with pytest.raises(service.WorkerBusyError):
        service.start(prepared)
    with pytest.raises(service.SessionLostError):
        service.attach("0" * 24)
    assert client.status()["step"] == 0
    with pytest.raises(service.WorkerError, match="MemoryError") as exc:
        client.run(2, max_working_set_bytes=1)
    assert exc.value.receipt["step"] == 0
    assert client.run(2)["step"] == 2
    recovered = service.attach(client.session_id)
    status = recovered.run(2)
    assert status["step"] == 4 and status["barostat_attempts"] == 1
    assert "barostat_metadata" not in status
    recovered.release()
    with pytest.raises(service.SessionLostError):
        service.current_session_id()


def _run_command(**overrides):
    return {
        "op": "run",
        "identity": "source",
        "request_id": "one",
        "revision": 0,
        "step": 0,
        "steps": 1,
        **overrides,
    }


def _controller():
    sim = simulation_from_prepared(synthetic_prepared_system(), temperature=1.0)
    guard = SimpleNamespace(identity="source", check=lambda: None)
    return _Owner(sim, guard, "cpu", None)


def test_bounded_replay_rejects_old_or_wrong_source_commands():
    owner = _controller()
    for fields in ({"identity": "other"}, {"steps": True}, {"revision": False}, {"step": 0.0}):
        assert "error" in owner.dispatch(_run_command(**fields))[0]
    assert owner.sim.step == 0
    first = owner.dispatch(_run_command())
    assert owner.dispatch(_run_command()) == first
    assert "error" in owner.dispatch(_run_command(steps=True))[0]
    for step in range(1, _HISTORY + 1):
        receipt, _ = owner.dispatch(_run_command(step=step, revision=step, request_id=str(step)))
        assert receipt["step"] == step + 1
    assert len(owner.history) == _HISTORY
    assert "stale" in owner.dispatch(_run_command())[0]["error"]
    assert owner.sim.step == _HISTORY + 1


@pytest.mark.parametrize("incomplete", [False, True])
def test_failures_do_not_repeat_work_and_preserve_only_committed_state(monkeypatch, incomplete):
    owner = _controller()
    original = owner.sim.run
    calls = []

    def fail(steps, **options):
        calls.append(steps)
        if incomplete:

            def broken_reporter(event):
                raise RuntimeError("reporter failed")

            original(steps, reporters=[broken_reporter])
        else:
            original(1)
            raise MemoryError("after committed step")

    monkeypatch.setattr(owner.sim, "run", fail)
    command = _run_command(steps=2)
    result, _ = owner.dispatch(command)
    assert owner.dispatch(command)[0] == result
    assert calls == [2]
    assert result["revision"] == 1 and "error" in result
    if incomplete:
        assert result["state"] == "incomplete" and "step" not in result
        assert "diagnostics" not in result
    else:
        assert result["step"] == 1 and result["state"] == "idle"


def test_worker_loss_never_starts_another_process(address, monkeypatch):
    launched = []
    popen = subprocess.Popen

    def observe(*args, **kwargs):
        child = popen(*args, **kwargs)
        launched.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", observe)
    client = service.start(synthetic_prepared_system(), temperature=1.0)
    (child,) = launched
    child.kill()
    child.wait(timeout=10)
    ipc.wait_for_release(address, client.session_id, 10.0)
    with pytest.raises(service.SessionLostError):
        service.attach(client.session_id)
    with pytest.raises(service.SessionLostError):
        client.run(1)
    assert launched == [child]


def test_orphaned_endpoint_stays_reserved_unlike_a_lost_worker():
    """Without its resource tracker a killed owner leaves names that no client removes."""
    import _multiprocessing
    import _posixshmem
    import os
    import signal

    private, generation = "test_" + secrets.token_hex(9), secrets.token_hex(12)
    source = (
        "import sys\n"
        "from mlx_atomistic.prep import _worker_ipc as ipc\n"
        "with ipc.listen(*sys.argv[1:]) as serve:\n"
        "    serve(lambda command: ({}, False), lambda: print('ready', flush=True))\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-B", "-c", source, private, generation],
        stdout=subprocess.PIPE, text=True, env=worker_env("cpu"), start_new_session=True,
    )
    wake = None
    try:
        assert child.stdout.readline().strip() == "ready"
        wake = ipc.discover(private)["wake"]
        # The group includes the tracker. Killing the worker alone is tested above.
        os.killpg(child.pid, signal.SIGKILL)
        child.wait(timeout=10)
        assert ipc.discover(private)["session_id"] == generation
        with pytest.raises(TimeoutError):
            ipc.exchange(private, generation, {"op": "status"}, 0.2)
        with pytest.raises(ipc.WorkerBusyError), ipc.listen(private, secrets.token_hex(12)):
            pass
        assert ipc.discover(private)["session_id"] == generation
    finally:
        orphaned = child.poll() is not None and wake is not None
        child.kill()
        child.wait(timeout=10)
        child.stdout.close()
        if orphaned:
            _posixshmem.shm_unlink("/" + private)
            _multiprocessing.sem_unlink(wake)


def test_failed_preparation_does_not_reserve_worker(address):
    with pytest.raises(service.WorkerError, match="budget|max_bytes"):
        service.start(synthetic_prepared_system(), max_working_set_bytes=1)
    with pytest.raises(service.SessionLostError):
        service.current_session_id()


def test_timed_out_client_cannot_leak_reply_into_next_mailbox(address):
    import threading

    ready, entered, resume = (threading.Event() for _ in range(3))
    generation = secrets.token_hex(12)
    calls = []

    def dispatch(command):
        calls.append(command)
        if command["id"] == 1:
            entered.set()
            assert resume.wait(10)
        return command, command["id"] == 2

    with ipc.listen(address, generation) as serve:
        thread = threading.Thread(target=serve, args=(dispatch, ready.set), daemon=True)
        thread.start()
        assert ready.wait(10)
        errors = []

        def send():
            try:
                ipc.exchange(address, generation, {"id": 1}, timeout=0.5)
            except TimeoutError as exc:
                errors.append(exc)

        first = threading.Thread(target=send)
        first.start()
        assert entered.wait(10)
        first.join(timeout=10)
        assert len(errors) == 1
        resume.set()
        assert ipc.exchange(address, generation, {"id": 2}, timeout=10) == {"id": 2}
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert calls == [{"id": 1}, {"id": 2}]


def test_mailbox_ignores_malformed_wakeup_and_bounds_frames(address):
    import threading

    generation = secrets.token_hex(12)
    ready = threading.Event()
    received = []

    def dispatch(command):
        received.append(command)
        return {"ok": True}, True

    with ipc.listen(address, generation) as serve:
        thread = threading.Thread(target=serve, args=(dispatch, ready.set), daemon=True)
        thread.start()
        assert ready.wait(10)
        with ipc._create(ipc._box(generation)) as box:
            with pytest.raises(ValueError, match="64 KiB"):
                ipc._put(box.buf, ipc._REQUEST, {"field": "x" * ipc._MAX})
            ipc._put(box.buf, ipc._REQUEST, {"session_id": generation, "command": []})
            box.buf[10] ^= 1
            with pytest.raises(ValueError, match="incomplete"):
                ipc._get(box.buf, ipc._REQUEST)
            ipc._semaphore(ipc.discover(address)["wake"]).release()
            with pytest.raises(service.WorkerBusyError):
                ipc.exchange(address, generation, {"id": 1}, 2)
        assert ipc.exchange(address, generation, {"id": 2}, 10) == {"ok": True}
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert received == [{"id": 2}]
