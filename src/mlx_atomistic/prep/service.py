"""Opt-in local MD sessions shared by trusted clients under one OS account.

Importing this module never starts a worker. The worker keeps the integrator
alive after the launching client exits. Use the returned session ID to attach
from another interpreter. Release the session explicitly when finished.
"""

from __future__ import annotations

import argparse
import json
import secrets
import subprocess
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from mlx_atomistic.prep import _worker_ipc as ipc
from mlx_atomistic.prep._worker_ipc import SessionLostError, WorkerBusyError
from mlx_atomistic.prep._worker_origin import SourceGuard, worker_env

if TYPE_CHECKING:
    from mlx_atomistic.prep.schema import PreparedSystem


__all__ = [
    "MDSession",
    "SessionLostError",
    "WorkerBusyError",
    "WorkerError",
    "attach",
    "current_session_id",
    "start",
]


class WorkerError(RuntimeError):
    """Rejected operation or failed advance, with the worker's bounded receipt."""

    def __init__(self, receipt: dict):
        super().__init__(receipt["error"])
        self.receipt = receipt


class MDSession:
    """Client handle with the last observed revision and step of one worker.

    Use one handle per client. Refresh status before acting on a change made
    by another client. Closing the client process does not release the worker.
    """

    def __init__(self, session_id: str, guard: SourceGuard, timeout: float):
        self.session_id = session_id
        self._guard = guard
        self._timeout = timeout
        self._revision = -1
        self._step: int | None = None
        self.last_request_id: str | None = None

    def _accept(self, response: dict) -> dict:
        if response.get("revision", -1) >= self._revision:
            self._revision = response.get("revision", -1)
            self._step = response.get("step")
        if "error" in response:
            raise WorkerError(response)
        return response

    def _call(self, command: dict) -> dict:
        return self._accept(ipc.exchange(ipc.endpoint(), self.session_id, command, self._timeout))

    def status(self) -> dict:
        """Refresh the committed step, diagnostics and memory counters without advancing."""
        return self._call({"op": "status"})

    def run(
        self,
        steps: int,
        *,
        request_id: str | None = None,
        expected_step: int | None = None,
        expected_revision: int | None = None,
        max_working_set_bytes: int | None = None,
    ) -> dict:
        """Advance from the last observed boundary and return a small receipt.

        For retries across clients, supply a unique request ID and the original
        step and revision. Reuse all three unchanged after losing a reply.
        A stale boundary cannot advance even after the receipt expires.

        Args:
            steps: Positive number of integration steps.
            request_id: Optional unique ID. Defaults to a fresh random ID.
            expected_step: Step before the request. Required with a request ID.
            expected_revision: Revision before the request. Required with a request ID.
            max_working_set_bytes: Optional stricter limit for this advance.
        """
        if request_id is None:
            if expected_step is not None or expected_revision is not None:
                raise ValueError("provide a request ID with an explicit boundary")
            expected_step, expected_revision = self._step, self._revision
        elif type(expected_step) is not int or type(expected_revision) is not int:
            raise ValueError("a request ID requires the original step and revision")
        self._guard.check()
        self.last_request_id = secrets.token_hex(16) if request_id is None else request_id
        return self._call(
            {
                "op": "run",
                "request_id": self.last_request_id,
                "step": expected_step,
                "revision": expected_revision,
                "steps": steps,
                "identity": self._guard.identity,
                "max_working_set_bytes": max_working_set_bytes,
            }
        )

    def release(self, *, expected_revision: int | None = None) -> None:
        """Discard the live state after checking that the observed revision is current.

        Args:
            expected_revision: Revision to release. Defaults to the last one observed.
        """
        if expected_revision is not None and (
            type(expected_revision) is not int or expected_revision != self._revision
        ):
            raise WorkerError({"error": "stale revision for release"})
        self._call(
            {
                "op": "release",
                "request_id": secrets.token_hex(16),
                "step": self._step,
                "revision": self._revision,
            }
        )
        ipc.wait_for_release(ipc.endpoint(), self.session_id, self._timeout)


def current_session_id() -> str:
    """Find the live worker for this user, including after a lost startup reply."""
    return ipc.discover(ipc.endpoint())["session_id"]


def attach(session_id: str, *, timeout: float = 30.0) -> MDSession:
    """Attach to an existing session without ever starting a replacement.

    Args:
        session_id: ID returned by start.
        timeout: Maximum wait in seconds for each reply.
    """
    handle = MDSession(session_id, SourceGuard(), timeout)
    handle.status()
    return handle


def _handshake(stream: BinaryIO) -> dict:
    line = stream.readline(65537)
    if not line.endswith(b"\n") or len(line) > 65536:
        raise SessionLostError("worker exited before completing startup")
    reply = json.loads(line)
    if reply.get("busy"):
        raise WorkerBusyError(reply["error"])
    if "error" in reply:
        raise WorkerError(reply)
    return reply


def start(
    prepared: PreparedSystem | str | Path,
    *,
    device: str = "cpu",
    max_working_set_bytes: int | None = None,
    timeout: float = 30.0,
    **options: Any,
) -> MDSession:
    """Start one explicitly managed NVT or Monte Carlo NPT session for this user.

    Args:
        prepared: In-memory prepared system or path to an existing artifact.
        device: Explicit MLX device, either cpu or gpu. No implicit fallback.
        max_working_set_bytes: Optional session limit at integration boundaries.
            This also bounds the decoded arrays from either an archive or a pipe.
            It does not reserve that many bytes in the process budget.
        timeout: Maximum wait in seconds for each subsequent control reply.
        **options: Scalar keyword arguments for simulation_from_prepared.
            No reporters, frame retention or implicit outputs are enabled.
    """
    from mlx_atomistic.prep._worker_input import write_prepared

    if device not in ("cpu", "gpu"):
        raise ValueError("device must be cpu or gpu")
    if type(timeout) not in (int, float) or not 0 < timeout < float("inf"):
        raise ValueError("timeout must be positive and finite")
    if {"sinks", "retention"} & options.keys() or any(
        type(v) not in (str, bool, int, float, type(None)) for v in options.values()
    ):
        raise ValueError("worker options must be scalar simulation settings")
    guard = SourceGuard()
    config = (
        json.dumps(
            {
                "address": ipc.endpoint(),
                "identity": guard.identity,
                "device": device,
                "limit": max_working_set_bytes,
                "options": options,
            },
            allow_nan=False,
        ).encode()
        + b"\n"
    )
    if len(config) > 65536:
        raise ValueError("worker options exceed 64 KiB")
    process = subprocess.Popen(
        [sys.executable, "-B", "-P", "-m", "mlx_atomistic.prep._worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        env=worker_env(device),
    )
    try:
        with process.stdout as replies, process.stdin as inputs:
            inputs.write(config)
            inputs.flush()
            _handshake(replies)
            try:
                write_prepared(inputs, prepared)
                inputs.flush()
            except BrokenPipeError:
                _handshake(replies)
                raise
            reply = _handshake(replies)
        handle = MDSession(reply["session_id"], guard, timeout)
        handle._accept(reply["status"])
    except BaseException:
        if process.poll() is None:
            process.kill()
        process.wait()
        raise
    # Reap a released child if its original client is still running. The
    # daemon thread never keeps the client alive or controls the worker.
    threading.Thread(target=process.wait, daemon=True).start()
    return handle


def main() -> None:
    """Run the optional local service CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    launch = commands.add_parser("start")
    launch.add_argument("prepared", type=Path)
    launch.add_argument("--ensemble", choices=("nvt", "npt"), default="nvt")
    launch.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    launch.add_argument("--max-working-set-bytes", type=int)
    launch.add_argument("--temperature", type=float, default=300.0)
    launch.add_argument("--seed", type=int, default=7)
    launch.add_argument("--require-production", action="store_true")
    for name in ("status", "run", "release"):
        sub = commands.add_parser(name)
        if name == "status":
            sub.add_argument("session_id", nargs="?")
        else:
            sub.add_argument("session_id")
        if name == "release":
            sub.add_argument("--expected-revision", type=int, required=True)
        if name == "run":
            sub.add_argument("steps", type=int)
            sub.add_argument("--request-id", required=True)
            sub.add_argument("--expected-step", type=int, required=True)
            sub.add_argument("--expected-revision", type=int, required=True)
    args = vars(parser.parse_args())
    action = args.pop("action")
    try:
        if action == "start":
            handle = start(**args)
            result = {"session_id": handle.session_id}
        else:
            handle = attach(args["session_id"] or current_session_id())
            if action == "release":
                handle.release(expected_revision=args["expected_revision"])
                result = {"state": "released"}
            elif action == "run":
                result = handle.run(
                    args["steps"],
                    request_id=args["request_id"],
                    expected_step=args["expected_step"],
                    expected_revision=args["expected_revision"],
                )
            else:
                result = {"session_id": handle.session_id, **handle.status()}
        print(json.dumps(result, allow_nan=False))
    except (RuntimeError, ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
