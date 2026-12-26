"""Own a single live Simulation. Only small commands enter the request loop."""

from __future__ import annotations

import json
import secrets
import sys
from collections import OrderedDict
from typing import Any

from mlx_atomistic._admission import admit
from mlx_atomistic.prep._worker_ipc import WorkerBusyError, listen
from mlx_atomistic.prep._worker_origin import SourceGuard, verify_origin

_HISTORY = 16


def _limit(value: int | None) -> int | None:
    if value is not None and (type(value) is not int or value <= 0):
        raise ValueError("max_working_set_bytes must be a positive integer")
    return value


class _Owner:
    """Serialize commands and retain only bounded receipts, never a second trajectory."""

    def __init__(self, sim, guard: SourceGuard, device: str, limit: int | None):
        self.sim = sim
        self.guard = guard
        self.device = device
        self.limit = limit
        self.revision = 0
        self.history: OrderedDict[str, tuple[dict, dict]] = OrderedDict()

    def status(self) -> dict:
        sim = self.sim
        # An interrupted advance may have mutated the live state. Do not publish
        # any of it until the client starts a new owner from a known good input.
        if sim.advance_incomplete:
            return {"state": "incomplete", "revision": self.revision}
        data = sim.summary()
        # Never return proposal history or RNG data through the control channel.
        data.pop("barostat_metadata", None)
        return {
            **data,
            "state": "idle",
            "revision": self.revision,
            "device": self.device,
            "memory": sim.memory_usage(),
            "max_working_set_bytes": self.limit,
        }

    def dispatch(self, command: dict) -> tuple[dict, bool]:
        op = command.get("op")
        if op == "status":
            return self.status(), False
        if op not in ("run", "release"):
            return {"error": "unknown command"}, False
        key = command.get("request_id")
        if not isinstance(key, str) or not 1 <= len(key) <= 128:
            return {"error": "invalid request ID"}, False
        if type(command.get("revision")) is not int or (
            command.get("step") is not None and type(command["step"]) is not int
        ):
            return {"error": "invalid revision or step"}, False
        if op == "run":
            steps = command.get("steps")
            if type(steps) is not int or steps <= 0:
                return {"error": "steps must be a positive integer"}, False
            try:
                limit = _limit(command.get("max_working_set_bytes"))
            except ValueError as exc:
                return {"error": str(exc)}, False
        if key in self.history:
            previous, receipt = self.history[key]
            if previous != command:
                return {"error": "request ID reused with different parameters"}, False
            return receipt, False
        if (command.get("revision"), command.get("step")) != (
            self.revision,
            None if self.sim.advance_incomplete else self.sim.step,
        ):
            return {"error": "stale revision or step. Refresh status before advancing."}, False
        if op == "release":
            return {"state": "released"}, True
        if self.sim.advance_incomplete:
            return {"error": "incomplete advance. Release the failed session."}, False
        if command.get("identity") != self.guard.identity:
            return {"error": "client and worker source identities differ"}, False
        try:
            self.guard.check()
        except RuntimeError as exc:
            return {"error": str(exc)}, False
        if self.limit is not None:
            limit = self.limit if limit is None else min(limit, self.limit)

        # Record failures too. A memory check may stop after a committed block,
        # whereas an exception inside the integrator invalidates the boundary.
        try:
            self.sim.run(steps, max_working_set_bytes=limit)
        except Exception as exc:
            # A refusal before the first advance leaves the current revision usable.
            if self.sim.advance_incomplete or self.sim.step != command["step"]:
                self.revision += 1
            response = self.status()
            response["error"] = f"{type(exc).__name__}: {str(exc)[:1024]}"
        else:
            self.revision += 1
            response = self.status()
        response["request_id"] = key
        self.history[key] = command, response
        if len(self.history) > _HISTORY:
            self.history.popitem(last=False)
        return response, False


def _signal(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, allow_nan=False, separators=(",", ":")), flush=True)


def _prepare(stream, options: dict, limit: int | None):
    """Reserve decoded input in the process that will own the simulation."""
    from mlx_atomistic.artifacts import _prepared_array_limit
    from mlx_atomistic.prep._worker_input import read_prepared
    from mlx_atomistic.prep.runner import simulation_from_prepared

    prepared = read_prepared(
        stream, max_bytes=limit, before_arrays=lambda size: admit(size, additional_bytes=size)
    )
    token = _prepared_array_limit.set(limit)
    try:
        return simulation_from_prepared(prepared, **options)
    finally:
        _prepared_array_limit.reset(token)


def main() -> None:
    """Read a private launch pipe, then accept commands until explicit release."""
    verify_origin()
    config = json.loads(sys.stdin.buffer.readline(65537))
    generation = secrets.token_hex(12)
    with listen(config["address"], generation) as serve:
        guard = SourceGuard()
        if guard.identity != config["identity"]:
            raise RuntimeError("worker and client source identities differ")
        device = config["device"]
        limit = _limit(config["limit"])
        # The detached worker outlives its launcher and must hold its own grant.
        admit()
        import mlx.core as mx

        if device == "gpu" and not mx.metal.is_available():
            raise ValueError("requested Metal device unavailable")
        mx.set_default_device(mx.gpu if device == "gpu" else mx.cpu)
        _signal({"ready": True})
        sim = _prepare(sys.stdin.buffer, config["options"], limit)
        owner = _Owner(sim, guard, device, limit)
        resident = sim.memory_usage()["total_bytes"]
        if limit is not None and resident > limit:
            raise MemoryError("initial MD working set exceeds its budget")
        admit(resident)
        guard.check()

        def ready():
            _signal({"session_id": generation, "status": owner.status()})
            sys.stdout.close()
            sys.stdin.close()

        serve(owner.dispatch, ready)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if not sys.stdout.closed:
            _signal({"error": str(exc)[:1024], "busy": isinstance(exc, WorkerBusyError)})
        raise SystemExit(1) from exc
