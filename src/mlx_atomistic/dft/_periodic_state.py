"""Internal continuation contracts for periodic DFT execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from os import getpid
from uuid import uuid4

import mlx.core as mx

from mlx_atomistic.dft.mixing import _MixerCheckpointState


@dataclass(frozen=True)
class _PeriodicSCFContinuationState:
    """Runtime state captured at an accepted periodic SCF boundary."""

    completed_iteration: int
    density: mx.array
    owned_coefficients: tuple[tuple[int, mx.array], ...]
    owned_lanes: tuple[dict[str, object], ...]
    previous_energy: float
    energy_by_term: dict[str, float]
    history: tuple[dict[str, float | int | str | None], ...]
    mixer_state: _MixerCheckpointState
    ownership: dict[str, object]
    lineage: tuple[str, ...] = ()
    spin_densities: tuple[mx.array, mx.array] | None = None
    down_owned_coefficients: tuple[tuple[int, mx.array], ...] = ()
    down_owned_lanes: tuple[dict[str, object], ...] = ()
    magnetization_mixer_state: _MixerCheckpointState | None = None
    started_with_density_and_orbitals: bool = False

    @property
    def coefficient_map(self) -> dict[int, mx.array]:
        """Return the owned coefficient snapshots keyed by explicit k-point index."""

        return dict(self.owned_coefficients)

    @property
    def down_coefficient_map(self) -> dict[int, mx.array]:
        """Return spin-down coefficient snapshots keyed by k-point index."""

        return dict(self.down_owned_coefficients)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class PeriodicSCFContinuation:
    """Opaque same-process handle from a paused or resource-stopped periodic SCF run.

    Pass this handle to ``run_periodic_scf(continue_from=...)`` with the same
    calculation inputs. The handle owns the next iteration's numerical state.
    Each resumed result includes ``provenance_id`` in its lineage.
    """

    calculation_fingerprint: str
    provenance_id: str
    _process_id: int = field(repr=False)
    _state: _PeriodicSCFContinuationState = field(repr=False)

    def __new__(cls) -> PeriodicSCFContinuation:
        msg = "periodic SCF continuation handles are returned by paused runs"
        raise TypeError(msg)

    @classmethod
    def _capture(
        cls,
        state: _PeriodicSCFContinuationState,
        calculation_fingerprint: str,
    ) -> PeriodicSCFContinuation:
        handle = object.__new__(cls)
        object.__setattr__(handle, "calculation_fingerprint", calculation_fingerprint)
        object.__setattr__(handle, "provenance_id", f"in-process:{uuid4().hex}")
        object.__setattr__(handle, "_process_id", getpid())
        object.__setattr__(handle, "_state", state)
        return handle

    def _require_same_process(self) -> None:
        if self._process_id != getpid():
            msg = "periodic SCF continuation must be used in its originating process"
            raise ValueError(msg)

    @property
    def completed_iteration(self) -> int:
        """Return the accepted iteration after which the run paused."""

        return self._state.completed_iteration

    def __reduce_ex__(self, _protocol: int) -> object:
        msg = "periodic SCF continuation handles are process-local"
        raise TypeError(msg)


class PeriodicSCFAdmissionError(MemoryError):
    """A host memory check stopped periodic SCF between two iterations.

    Attributes:
        completed_iteration: Last accepted iteration. The next one never started.
        continuation: Handle for ``run_periodic_scf(continue_from=...)`` with
            the same inputs, or ``None`` if this calculation cannot resume in
            memory. Custom functionals, transported plane-wave bases and
            inputs that changed during the run cannot.
    """

    completed_iteration: int = 0
    continuation: PeriodicSCFContinuation | None = None

    def __reduce__(self) -> tuple[object, ...]:
        # A worker process can report the refusal. Its handle stays behind.
        return type(self), self.args, {"completed_iteration": self.completed_iteration}
