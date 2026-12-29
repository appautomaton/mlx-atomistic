"""Density mixers for the DFT SCF loop."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mlx.core as mx
import numpy as np


@dataclass(frozen=True)
class _MixerCheckpointState:
    name: str
    beta: float
    history_size: int
    regularization: float
    densities: tuple[mx.array, ...] = ()
    residuals: tuple[mx.array, ...] = ()
    last_coefficients: tuple[float, ...] = ()


def _owned_float32(values: mx.array) -> mx.array:
    copied = (mx.array(values).astype(mx.float32) + mx.zeros_like(values)).astype(mx.float32)
    mx.eval(copied)
    return copied


@dataclass(frozen=True)
class LinearMixer:
    """Simple linear density mixing."""

    beta: float = 0.35
    name: str = "linear"

    def __post_init__(self) -> None:
        if not 0.0 < self.beta <= 1.0:
            msg = "linear mixing beta must be in the interval (0, 1]"
            raise ValueError(msg)

    def reset(self) -> None:
        """Reset mixer state."""

    def mix(self, current: mx.array, target: mx.array) -> mx.array:
        """Return a mixed density."""

        return (1.0 - self.beta) * current + self.beta * target

    def metadata(self) -> dict[str, float | int | str]:
        """Return JSON-safe mixer metadata."""

        return {"name": self.name, "beta": self.beta}

    def _checkpoint_state(self, *, copy: bool = True) -> _MixerCheckpointState:
        del copy  # Linear mixing stores no arrays.
        return _MixerCheckpointState(
            name=self.name,
            beta=self.beta,
            history_size=0,
            regularization=0.0,
        )

    def _restore_checkpoint_state(
        self,
        state: _MixerCheckpointState,
        *,
        expected_shape: tuple[int, ...],
    ) -> None:
        del expected_shape
        if state != self._checkpoint_state():
            msg = "linear mixer checkpoint state does not match the active mixer"
            raise ValueError(msg)


@dataclass
class PulayDIISMixer:
    """Pulay DIIS mixer for density residuals."""

    beta: float = 0.35
    history_size: int = 6
    regularization: float = 1e-10
    name: str = "pulay-diis"

    def __post_init__(self) -> None:
        if not 0.0 < self.beta <= 1.0:
            msg = "DIIS beta must be in the interval (0, 1]"
            raise ValueError(msg)
        if self.history_size < 2:
            msg = "DIIS history_size must be at least 2"
            raise ValueError(msg)
        if self.regularization < 0.0:
            msg = "DIIS regularization must be non-negative"
            raise ValueError(msg)
        self._densities: list[mx.array] = []
        self._residuals: list[mx.array] = []
        self._gram: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._last_coefficients: list[float] = []

    def reset(self) -> None:
        """Clear DIIS history."""

        self._densities.clear()
        self._residuals.clear()
        self._gram = np.empty((0, 0), dtype=np.float64)
        self._last_coefficients = []

    @staticmethod
    def _full_residual_gram(residuals: Sequence[mx.array]) -> np.ndarray:
        """Build the float64 residual Gram matrix from stored device residuals."""

        count = len(residuals)
        if count == 0:
            return np.empty((0, 0), dtype=np.float64)
        residual_stack = mx.stack(
            [mx.reshape(values, (-1,)) for values in residuals],
            axis=0,
        )
        gram = mx.stack(
            [
                mx.sum(residual_stack[idx : idx + 1] * residual_stack, axis=-1)
                for idx in range(count)
            ],
            axis=0,
        )
        mx.eval(gram)
        gram_np = np.asarray(gram, dtype=np.float64)
        return 0.5 * (gram_np + gram_np.T)

    def _restart_from_linear(
        self,
        candidate: mx.array,
        residual: mx.array,
        *,
        residual_norm_sq: float | None = None,
    ) -> mx.array:
        self._densities = [candidate]
        self._residuals = [residual]
        if residual_norm_sq is None:
            flat = mx.reshape(residual, (-1,))
            dot = mx.sum(flat * flat)
            mx.eval(dot)
            residual_norm_sq = float(dot)
        self._gram = np.array([[float(residual_norm_sq)]], dtype=np.float64)
        self._last_coefficients = [1.0]
        return candidate

    def mix(self, current: mx.array, target: mx.array) -> mx.array:
        """Return a DIIS-mixed density, falling back to linear mixing early on."""

        current_values = mx.array(current).astype(mx.float32)
        target_values = mx.array(target).astype(mx.float32)
        if current_values.shape != target_values.shape:
            msg = "DIIS current and target densities must have matching shapes"
            raise ValueError(msg)
        linear = ((1.0 - self.beta) * current_values + self.beta * target_values).astype(mx.float32)
        residual = (target_values - current_values).astype(mx.float32)
        candidate = mx.array(linear)
        finite = mx.all(mx.isfinite(candidate)) & mx.all(mx.isfinite(residual))
        new_flat = mx.reshape(residual, (-1,))

        prev_len = len(self._residuals)
        kept_count = min(prev_len, self.history_size - 1)
        incremental_ready = self._gram.shape == (prev_len, prev_len)
        if incremental_ready:
            prev_residuals = self._residuals[-kept_count:] if kept_count > 0 else []
            if prev_residuals:
                residual_stack = mx.stack(
                    [*(mx.reshape(values, (-1,)) for values in prev_residuals), new_flat],
                    axis=0,
                )
                new_dots = mx.sum(residual_stack * new_flat[None, :], axis=-1)
            else:
                new_dots = mx.reshape(mx.sum(new_flat * new_flat), (1,))
            # History is runtime-owned device state rather than a lazy alias of a
            # caller buffer. Only the tiny new Gram row crosses to NumPy/LAPACK.
            mx.eval(candidate, residual, finite, new_dots)
            if not bool(finite):
                msg = "DIIS densities and residuals must be finite"
                raise ValueError(msg)
            self._densities = (
                self._densities[-kept_count:] if kept_count > 0 else []
            )
            self._residuals = prev_residuals
            self._densities.append(candidate)
            self._residuals.append(residual)
            new_row = np.asarray(new_dots, dtype=np.float64)
            count = len(self._residuals)
            gram_np = np.empty((count, count), dtype=np.float64)
            if kept_count > 0:
                prev_gram = self._gram[-kept_count:, -kept_count:]
                gram_np[:kept_count, :kept_count] = prev_gram
            gram_np[count - 1, :] = new_row
            gram_np[:, count - 1] = new_row
            self._gram = gram_np
        else:
            mx.eval(candidate, residual, finite)
            if not bool(finite):
                msg = "DIIS densities and residuals must be finite"
                raise ValueError(msg)
            self._densities.append(candidate)
            self._residuals.append(residual)
            if len(self._densities) > self.history_size:
                self._densities.pop(0)
                self._residuals.pop(0)
            self._gram = self._full_residual_gram(self._residuals)

        if len(self._densities) < 2:
            self._last_coefficients = [1.0]
            return candidate

        count = len(self._residuals)
        diag = np.diag(self._gram)
        newest_norm_sq = float(diag[-1])
        min_prev_norm_sq = float(np.min(diag[:-1]))
        if newest_norm_sq > 0.0 and newest_norm_sq > 100.0 * min_prev_norm_sq:
            # Drop stale pre-tightening entries whose artificially tiny residual
            # would otherwise pin DIIS onto c_0 ~= 1 across the history window.
            threshold = 0.01 * newest_norm_sq
            keep = [
                index
                for index in range(count - 1)
                if float(diag[index]) >= threshold
            ]
            keep.append(count - 1)
            self._densities = [self._densities[index] for index in keep]
            self._residuals = [self._residuals[index] for index in keep]
            self._gram = np.ascontiguousarray(
                self._gram[np.ix_(keep, keep)],
                dtype=np.float64,
            )
            count = len(self._residuals)
            if count < 2:
                self._last_coefficients = [1.0]
                return candidate

        gram_np = self._gram
        mean_diag = float(np.mean(np.diag(gram_np)))
        matrix = np.empty((count + 1, count + 1), dtype=np.float64)
        if 0.0 < mean_diag < 1.0:
            # Rescale small residual Gram matrices so the fixed regularization
            # stays relative to diag(gram) rather than drowning out fine-grid
            # residuals near SCF convergence.
            gram_scale = max(mean_diag, 1.0e-30)
            matrix[:count, :count] = gram_np / gram_scale
            matrix[:count, :count] += self.regularization * np.eye(count)
        else:
            matrix[:count, :count] = gram_np
            matrix[:count, :count] += self.regularization * np.eye(count)
        matrix[:count, count] = -1.0
        matrix[count, :count] = -1.0
        matrix[count, count] = 0.0
        rhs = np.zeros(count + 1, dtype=np.float64)
        rhs[count] = -1.0
        try:
            solution = np.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError:
            return self._restart_from_linear(
                candidate,
                residual,
                residual_norm_sq=newest_norm_sq,
            )
        if not np.all(np.isfinite(solution)):
            return self._restart_from_linear(
                candidate,
                residual,
                residual_norm_sq=newest_norm_sq,
            )
        coefficients = solution[:count]
        if np.max(np.abs(coefficients), initial=0.0) > np.finfo(np.float32).max:
            return self._restart_from_linear(
                candidate,
                residual,
                residual_norm_sq=newest_norm_sq,
            )
        coefficient_shape = (count,) + (1,) * len(current_values.shape)
        device_coefficients = mx.reshape(
            mx.array(coefficients.astype(np.float32)),
            coefficient_shape,
        )
        mixed = mx.sum(
            device_coefficients * mx.stack(self._densities, axis=0),
            axis=0,
        ).astype(mx.float32)
        minimum = mx.min(mixed)
        positive_mass = mx.sum(mx.maximum(mixed, 0.0))
        valid = mx.all(mx.isfinite(mixed)) & mx.isfinite(minimum) & mx.isfinite(positive_mass)
        mx.eval(mixed, minimum, positive_mass, valid)
        if not bool(valid) or float(minimum) < 0.0 or float(positive_mass) <= 0.0:
            return self._restart_from_linear(
                candidate,
                residual,
                residual_norm_sq=newest_norm_sq,
            )
        self._last_coefficients = [float(value) for value in coefficients]
        return mixed

    def metadata(self) -> dict[str, float | int | str | Sequence[float]]:
        """Return JSON-safe mixer metadata."""

        return {
            "name": self.name,
            "beta": self.beta,
            "history_size": self.history_size,
            "stored": len(self._densities),
            "last_coefficients": list(self._last_coefficients),
        }

    def _checkpoint_state(self, *, copy: bool = True) -> _MixerCheckpointState:
        if len(self._densities) != len(self._residuals):
            msg = "DIIS density and residual histories are inconsistent"
            raise RuntimeError(msg)
        # The history is already evaluated float32. A finished mixer hands it over.
        histories = (self._densities, self._residuals)
        densities, residuals = (
            tuple(_owned_float32(values) for values in history) if copy else tuple(history)
            for history in histories
        )
        return _MixerCheckpointState(
            name=self.name,
            beta=self.beta,
            history_size=self.history_size,
            regularization=self.regularization,
            densities=densities,
            residuals=residuals,
            last_coefficients=tuple(self._last_coefficients),
        )

    def _checkpoint_array_bytes(self) -> int:
        return sum(values.nbytes for values in (*self._densities, *self._residuals))

    def _restore_checkpoint_state(
        self,
        state: _MixerCheckpointState,
        *,
        expected_shape: tuple[int, ...],
    ) -> None:
        if (
            state.name != self.name
            or state.beta != self.beta
            or state.history_size != self.history_size
            or state.regularization != self.regularization
        ):
            msg = "DIIS checkpoint settings do not match the active mixer"
            raise ValueError(msg)
        stored = len(state.densities)
        if stored != len(state.residuals) or stored > self.history_size:
            msg = "DIIS checkpoint history is inconsistent or exceeds its bound"
            raise ValueError(msg)
        allowed_coefficient_counts = {0} if stored == 0 else {1, stored}
        if len(state.last_coefficients) not in allowed_coefficient_counts or not np.all(
            np.isfinite(np.asarray(state.last_coefficients, dtype=np.float64))
        ):
            msg = "DIIS checkpoint coefficients are inconsistent or non-finite"
            raise ValueError(msg)

        restored_densities: list[mx.array] = []
        restored_residuals: list[mx.array] = []
        finite_checks: list[mx.array] = []
        for values in (*state.densities, *state.residuals):
            array = mx.array(values)
            if array.shape != expected_shape or array.dtype != mx.float32:
                msg = "DIIS checkpoint arrays have incompatible shape or dtype"
                raise ValueError(msg)
            copied = _owned_float32(array)
            finite_checks.append(mx.all(mx.isfinite(copied)))
            if len(restored_densities) < stored:
                restored_densities.append(copied)
            else:
                restored_residuals.append(copied)
        if finite_checks:
            mx.eval(*finite_checks)
            if not all(bool(finite) for finite in finite_checks):
                msg = "DIIS checkpoint arrays must be finite"
                raise ValueError(msg)
        self._densities = restored_densities
        self._residuals = restored_residuals
        self._gram = self._full_residual_gram(restored_residuals)
        self._last_coefficients = list(state.last_coefficients)
