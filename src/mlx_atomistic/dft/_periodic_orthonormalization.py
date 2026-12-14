"""Complex64 rank and orthonormalization policy for periodic Davidson solves."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from mlx_atomistic.dft._periodic_execution import _detached_failure

_NAX_COMPLEX_MATMUL_MIN_DIM = 64


def _all_finite(values: mx.array) -> bool:
    """Check a device array through one scalar synchronization."""

    return bool(mx.all(mx.isfinite(values)))


def _nax_tf32_matmul_eligible(a: mx.array, b: mx.array) -> bool:
    """Return whether real-split TF32 NAX matmul is roofline-admissible."""

    return (
        mx.default_device().type == mx.DeviceType.gpu
        and a.ndim >= 2
        and b.ndim >= 2
        and min(int(a.shape[0]), int(b.shape[-1])) >= _NAX_COMPLEX_MATMUL_MIN_DIM
    )


def _complex_matmul_nax_tf32(a: mx.array, b: mx.array) -> mx.array:
    """Multiply two complex64 matrices through four float32 matmuls."""

    a_real = mx.real(a)
    a_imag = mx.imag(a)
    b_real = mx.real(b)
    b_imag = mx.imag(b)
    out_real = (a_real @ b_real) - (a_imag @ b_imag)
    out_imag = (a_real @ b_imag) + (a_imag @ b_real)
    return (
        out_real.astype(mx.complex64)
        + mx.array(1j, dtype=mx.complex64) * out_imag.astype(mx.complex64)
    )


def _complex_matmul(
    a: mx.array,
    b: mx.array,
    *,
    allow_nax: bool = False,
    force_nax: bool = False,
) -> mx.array:
    """Multiply complex64 arrays with optional roofline-gated NAX dispatch."""

    if force_nax or (allow_nax and _nax_tf32_matmul_eligible(a, b)):
        return _complex_matmul_nax_tf32(a, b)
    return a @ b


def _solve_cholesky_from_gram(
    gram: mx.array,
    *,
    row_count: int,
) -> tuple[mx.array, np.ndarray] | None:
    """Compute the complex128 inverse Cholesky factor of an evaluated Gram matrix."""

    gram_np = np.asarray(gram, dtype=np.complex64).astype(np.complex128)
    if not np.all(np.isfinite(gram_np)):
        return None
    gram_np = 0.5 * (gram_np + np.conjugate(gram_np.T))
    try:
        lower = np.linalg.cholesky(gram_np)
        solve = np.linalg.solve(lower, np.eye(row_count, dtype=np.complex128))
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(solve)):
        return None
    return mx.array(solve.astype(np.complex64)), lower


def _cholesky_row_normalizer(
    values: mx.array,
    *,
    row_count: int,
    additional_validity: mx.array | None = None,
) -> tuple[mx.array, np.ndarray] | None:
    gram = values @ mx.conjugate(mx.transpose(values))
    if additional_validity is not None:
        # Materialize the norm guard with the Gram matrix. The common fast path
        # therefore crosses to the CPU once, not once for each check.
        mx.eval(gram, additional_validity)
        if not bool(additional_validity):
            return None
    return _solve_cholesky_from_gram(gram, row_count=row_count)


def _block_incremental_overlap_guard(
    candidate_values: mx.array,
    locked_values: mx.array | None,
) -> tuple[mx.array, mx.array]:
    """Return scalar max candidate-block overlap error and finiteness on device."""

    cand_count = int(candidate_values.shape[0])
    cand_gram = candidate_values @ mx.conjugate(mx.transpose(candidate_values))
    eye_cand = mx.eye(cand_count, dtype=mx.float32).astype(mx.complex64)
    error = mx.max(mx.abs(cand_gram - eye_cand))
    finite = mx.all(mx.isfinite(cand_gram))
    if locked_values is not None and int(locked_values.shape[0]) > 0:
        cross = candidate_values @ mx.conjugate(mx.transpose(locked_values))
        error = mx.maximum(error, mx.max(mx.abs(cross)))
        finite = finite & mx.all(mx.isfinite(cross))
    return error, finite


def _full_overlap_guard(
    result_values: mx.array,
    *,
    locked_count: int,
) -> tuple[mx.array, mx.array, mx.array]:
    """Return full and candidate-block overlap error scalars and finiteness."""

    retained_count = int(result_values.shape[0])
    overlap = result_values @ mx.conjugate(mx.transpose(result_values))
    eye_full = mx.eye(retained_count, dtype=mx.float32).astype(mx.complex64)
    residual = mx.abs(overlap - eye_full)
    full_error = mx.max(residual)
    candidate_error = mx.max(residual[locked_count:, :])
    finite = mx.all(mx.isfinite(overlap))
    return full_error, candidate_error, finite


@dataclass(frozen=True)
class _RankResult:
    """Rank-filtered vectors and their row transform from the input stack."""

    values: mx.array
    transform: mx.array
    deflated_count: int


@dataclass(frozen=True)
class _OrthonormalizationRequest:
    stack: mx.array
    input_count: int
    locked_count: int
    required_count: int
    limit: int
    candidate_norms: mx.array


def _validated_orthonormalization_request(
    values: mx.array,
    *,
    locked_count: int,
    required_count: int,
    max_count: int | None,
) -> _OrthonormalizationRequest:
    stack = mx.array(values).astype(mx.complex64)
    if len(stack.shape) != 2 or int(stack.shape[0]) == 0:
        msg = "Davidson rank input must be a non-empty matrix"
        raise ValueError(msg)
    input_count = int(stack.shape[0])
    if not 0 <= locked_count <= input_count:
        msg = "locked Davidson rank must lie within the input stack"
        raise ValueError(msg)
    limit = input_count if max_count is None else int(max_count)
    if limit < locked_count or limit <= 0:
        msg = "Davidson rank limit cannot discard locked vectors"
        raise ValueError(msg)
    if required_count < 0 or required_count > limit:
        msg = "required Davidson rank exceeds the rank limit"
        raise ValueError(msg)
    candidates = stack[locked_count:]
    candidate_norms = mx.sqrt(mx.real(mx.sum(mx.conjugate(candidates) * candidates, axis=1)))
    return _OrthonormalizationRequest(
        stack=stack,
        input_count=input_count,
        locked_count=locked_count,
        required_count=required_count,
        limit=limit,
        candidate_norms=candidate_norms,
    )


@dataclass(frozen=True)
class _Complex64RankPolicy:
    """One deterministic rank and orthogonality policy for Davidson state."""

    relative_tolerance: float = 32.0 * float(np.finfo(np.float32).eps)

    def orthonormality_tolerance(self, vector_count: int) -> float:
        eps = float(np.finfo(np.float32).eps)
        count = max(vector_count, 1)
        return min(64.0 * eps * count, max(64.0 * eps * 4.0, 16.0 * eps * count))

    def guard_tolerance(self, vector_count: int) -> float:
        return 8.0 * float(np.finfo(np.float32).eps) * max(vector_count, 1)

    def single_pass_tolerance(
        self,
        *,
        residual_tolerance: float,
        vector_count: int,
    ) -> float | None:
        """Return a safe CholeskyQR1 gate for a loose Davidson solve."""

        if not np.isfinite(residual_tolerance) or residual_tolerance <= 0.0:
            msg = "Davidson residual tolerance must be finite and positive"
            raise ValueError(msg)
        # CholeskyQR1 is useful while the eigensolver target is loose, but its
        # roundoff can impede the final complex64 residual. Reserve the second
        # pass once the target approaches the rank-deflation scale.
        if residual_tolerance <= 8.0 * self.relative_tolerance:
            return None
        return min(
            self.guard_tolerance(vector_count),
            0.05 * residual_tolerance,
        )

    def overlap_error_arrays(self, values: mx.array) -> tuple[mx.array, mx.array]:
        """Return lazy scalar max overlap error and finiteness on device."""

        count = int(values.shape[0])
        overlap = values @ mx.conjugate(mx.transpose(values))
        eye = mx.eye(count, dtype=mx.float32).astype(mx.complex64)
        return mx.max(mx.abs(overlap - eye)), mx.all(mx.isfinite(overlap))

    def overlap_error(self, values: mx.array) -> float:
        error_array, finite_array = self.overlap_error_arrays(values)
        mx.eval(error_array, finite_array)
        if not bool(finite_array):
            msg = "Davidson overlap matrix must be finite"
            raise ValueError(msg)
        return float(error_array)

    def validate(self, values: mx.array, *, required_count: int) -> float:
        stack = mx.array(values).astype(mx.complex64)
        if len(stack.shape) != 2 or int(stack.shape[0]) < required_count:
            msg = "Davidson state has insufficient rank"
            raise ValueError(msg)
        stack_finite = mx.all(mx.isfinite(stack))
        error_array, overlap_finite = self.overlap_error_arrays(stack)
        mx.eval(stack_finite, error_array, overlap_finite)
        if not bool(stack_finite):
            msg = "Davidson state must be finite"
            raise ValueError(msg)
        if not bool(overlap_finite):
            msg = "Davidson overlap matrix must be finite"
            raise ValueError(msg)
        error = float(error_array)
        if error > self.orthonormality_tolerance(int(stack.shape[0])):
            msg = "Davidson state violates the complex64 rank policy"
            raise ValueError(msg)
        return error

    def _try_batched_choleskyqr(
        self,
        stack: mx.array,
        *,
        candidate_norms: mx.array,
        locked_count: int,
        required_count: int,
        limit: int,
        single_pass_tolerance: float | None = None,
        locked_is_certified: bool = False,
        allow_nax_pass1: bool = False,
        force_nax_pass1: bool = False,
    ) -> _RankResult | None:
        """Admit a well-resolved row block through adaptive CholeskyQR1/2."""

        input_count = int(stack.shape[0])
        candidate_count = min(input_count - locked_count, limit - locked_count)
        retained_count = locked_count + candidate_count
        if (
            candidate_count <= 0
            or candidate_count != input_count - locked_count
            or retained_count < required_count
        ):
            return None

        identity = mx.eye(input_count, dtype=mx.float32).astype(mx.complex64)
        locked_values = stack[:locked_count]
        locked_transforms = identity[:locked_count]
        candidate_values = stack[locked_count:retained_count]
        candidate_transforms = identity[locked_count:retained_count]
        use_nax_cgs = (
            locked_count > 0
            and (
                force_nax_pass1
                or (
                    allow_nax_pass1
                    and _nax_tf32_matmul_eligible(
                        locked_values,
                        mx.transpose(candidate_values),
                    )
                )
            )
        )
        use_nax_gram = force_nax_pass1 or (
            allow_nax_pass1
            and _nax_tf32_matmul_eligible(
                candidate_values,
                mx.transpose(candidate_values),
            )
        )
        used_nax_pass1 = use_nax_cgs or use_nax_gram
        if locked_count > 0:
            for _ in range(2):
                overlaps = _complex_matmul(
                    mx.conjugate(locked_values),
                    mx.transpose(candidate_values),
                    allow_nax=allow_nax_pass1,
                    force_nax=force_nax_pass1,
                )
                candidate_values = candidate_values - _complex_matmul(
                    mx.transpose(overlaps),
                    locked_values,
                    allow_nax=allow_nax_pass1,
                    force_nax=force_nax_pass1,
                )
                candidate_transforms = (
                    candidate_transforms - mx.transpose(overlaps) @ locked_transforms
                )

        norms = mx.array(candidate_norms).astype(mx.float32)
        if norms.shape != (input_count - locked_count,):
            msg = "Davidson candidate norms must match the unlocked row count"
            raise ValueError(msg)
        norms = norms[:candidate_count]
        norms_valid = mx.all(mx.isfinite(norms)) & mx.all(norms > 0.0)
        scale = norms[:, None]
        candidate_values = candidate_values / scale
        candidate_transforms = candidate_transforms / scale

        if use_nax_gram:
            gram1 = _complex_matmul_nax_tf32(
                candidate_values,
                mx.conjugate(mx.transpose(candidate_values)),
            )
            mx.eval(candidate_values, gram1, norms_valid)
            if not bool(norms_valid):
                return None
            first = _solve_cholesky_from_gram(gram1, row_count=candidate_count)
        else:
            first = _cholesky_row_normalizer(
                candidate_values,
                row_count=candidate_count,
                additional_validity=norms_valid,
            )
        if first is None:
            return None
        first_solve, first_lower = first
        pivot_floor = 8.0 * float(np.sqrt(np.finfo(np.float32).eps))
        first_pivots = np.real(np.diag(first_lower))
        first_condition = np.linalg.cond(first_lower)
        if (
            np.any(first_pivots <= pivot_floor)
            or not np.isfinite(first_condition)
            or first_condition > 256.0
        ):
            return None
        candidate_values = _complex_matmul(
            first_solve,
            candidate_values,
            allow_nax=allow_nax_pass1,
            force_nax=force_nax_pass1,
        )
        candidate_transforms = first_solve @ candidate_transforms

        tolerance = self.orthonormality_tolerance(retained_count)
        if single_pass_tolerance is not None and not used_nax_pass1:
            result_values = mx.concatenate(
                [locked_values, candidate_values],
                axis=0,
            )
            result_transform = mx.concatenate(
                [locked_transforms, candidate_transforms],
                axis=0,
            )
            gate = min(tolerance, single_pass_tolerance)
            if locked_is_certified:
                err1, finite1 = _block_incremental_overlap_guard(
                    candidate_values,
                    locked_values if locked_count > 0 else None,
                )
                mx.eval(err1, finite1)
                if bool(finite1) and float(err1) <= gate:
                    return _RankResult(
                        values=result_values,
                        transform=result_transform,
                        deflated_count=input_count - retained_count,
                    )
            else:
                full_err1, _cand_err1, finite1 = _full_overlap_guard(
                    result_values,
                    locked_count=locked_count,
                )
                mx.eval(full_err1, finite1)
                if bool(finite1) and float(full_err1) <= gate:
                    return _RankResult(
                        values=result_values,
                        transform=result_transform,
                        deflated_count=input_count - retained_count,
                    )

        if locked_count > 0:
            # First-pass conditioning can amplify complex64 locked-subspace
            # roundoff. Re-project against locked vectors before Pass 2 so the
            # second Cholesky normalizer operates on a clean orthogonal complement.
            overlaps = mx.conjugate(locked_values) @ mx.transpose(candidate_values)
            candidate_values = candidate_values - mx.transpose(overlaps) @ locked_values
            candidate_transforms = (
                candidate_transforms - mx.transpose(overlaps) @ locked_transforms
            )

        second = _cholesky_row_normalizer(
            candidate_values,
            row_count=candidate_count,
        )
        if second is None:
            return None
        second_solve, _second_lower = second
        candidate_values = second_solve @ candidate_values
        candidate_transforms = second_solve @ candidate_transforms

        result_values = mx.concatenate(
            [locked_values, candidate_values],
            axis=0,
        )
        result_transform = mx.concatenate(
            [locked_transforms, candidate_transforms],
            axis=0,
        )
        full_tolerance = min(tolerance, self.guard_tolerance(retained_count))
        eps = float(np.finfo(np.float32).eps)
        candidate_tolerance = min(
            full_tolerance,
            32.0 * eps * float(np.sqrt(max(retained_count, 1))),
        )
        if locked_is_certified:
            cand_err2, finite2 = _block_incremental_overlap_guard(
                candidate_values,
                locked_values if locked_count > 0 else None,
            )
            mx.eval(cand_err2, finite2)
            if not bool(finite2) or float(cand_err2) > candidate_tolerance:
                return None
        else:
            full_err2, cand_err2, finite2 = _full_overlap_guard(
                result_values,
                locked_count=locked_count,
            )
            mx.eval(full_err2, cand_err2, finite2)
            if (
                not bool(finite2)
                or float(full_err2) > full_tolerance
                or float(cand_err2) > candidate_tolerance
            ):
                return None
        return _RankResult(
            values=result_values,
            transform=result_transform,
            deflated_count=input_count - retained_count,
        )

    @staticmethod
    def _project_candidate(
        vector: mx.array,
        transform: mx.array,
        *,
        accepted_values: mx.array,
        accepted_transforms: mx.array,
    ) -> tuple[mx.array, mx.array]:
        for _ in range(2):
            if int(accepted_values.shape[0]) == 0:
                break
            overlaps = mx.conjugate(accepted_values) @ mx.transpose(vector)
            vector = vector - mx.transpose(overlaps) @ accepted_values
            transform = transform - mx.transpose(overlaps) @ accepted_transforms
        return vector, transform

    def _incremental_cgs2(
        self,
        request: _OrthonormalizationRequest,
        *,
        original_norms: np.ndarray,
    ) -> _RankResult | None:
        stack = request.stack
        identity = mx.eye(request.input_count, dtype=mx.float32).astype(mx.complex64)
        accepted_values = stack[: request.locked_count]
        accepted_transforms = identity[: request.locked_count]
        deflated = 0
        for index in range(request.locked_count, request.input_count):
            if int(accepted_values.shape[0]) >= request.limit:
                deflated += request.input_count - index
                break
            original_norm = float(original_norms[index])
            if original_norm == 0.0:
                deflated += 1
                continue
            vector, transform = self._project_candidate(
                stack[index : index + 1],
                identity[index : index + 1],
                accepted_values=accepted_values,
                accepted_transforms=accepted_transforms,
            )
            norm = float(mx.sqrt(mx.real(mx.sum(mx.conjugate(vector) * vector))))
            if not np.isfinite(norm):
                msg = "Davidson rank norm must be finite"
                raise ValueError(msg)
            if norm <= self.relative_tolerance * original_norm:
                deflated += 1
                continue
            accepted_values = mx.concatenate(
                [accepted_values, vector / norm],
                axis=0,
            )
            accepted_transforms = mx.concatenate(
                [accepted_transforms, transform / norm],
                axis=0,
            )
        retained_count = int(accepted_values.shape[0])
        if retained_count < request.required_count:
            return None
        if not _all_finite(accepted_values):
            msg = "Davidson state must be finite"
            raise ValueError(msg)
        if self.overlap_error(accepted_values) > self.orthonormality_tolerance(retained_count):
            return None
        return _RankResult(
            values=accepted_values,
            transform=accepted_transforms,
            deflated_count=deflated,
        )

    def _sequential_mgs2(
        self,
        stack: mx.array,
        *,
        original_norms: np.ndarray,
        locked_count: int,
        required_count: int,
        limit: int,
    ) -> _RankResult:
        """Recover a rare unstable block projection with ordered MGS2."""

        input_count = int(stack.shape[0])
        identity = mx.eye(input_count, dtype=mx.float32).astype(mx.complex64)
        accepted = [stack[index] for index in range(locked_count)]
        transforms = [identity[index] for index in range(locked_count)]
        for index in range(locked_count, input_count):
            if len(accepted) >= limit:
                break
            original_norm = float(original_norms[index])
            if original_norm == 0.0:
                continue
            vector = stack[index]
            transform = identity[index]
            for _ in range(2):
                for accepted_vector, accepted_transform in zip(
                    accepted,
                    transforms,
                    strict=True,
                ):
                    overlap = mx.sum(mx.conjugate(accepted_vector) * vector)
                    vector = vector - overlap * accepted_vector
                    transform = transform - overlap * accepted_transform
            norm = float(mx.sqrt(mx.real(mx.sum(mx.conjugate(vector) * vector))))
            if not np.isfinite(norm):
                msg = "Davidson rank norm must be finite"
                raise ValueError(msg)
            if norm <= self.relative_tolerance * original_norm:
                continue
            accepted.append(vector / norm)
            transforms.append(transform / norm)

        retained_count = len(accepted)
        if retained_count < required_count:
            msg = (
                "Davidson rank policy retained "
                f"{retained_count} vectors but {required_count} are required"
            )
            raise ValueError(msg)
        result_values = mx.stack(accepted, axis=0)
        result_transform = mx.stack(transforms, axis=0)
        self.validate(result_values, required_count=required_count)
        return _RankResult(
            values=result_values,
            transform=result_transform,
            deflated_count=input_count - retained_count,
        )

    def _orthonormalize_fallback(
        self,
        request: _OrthonormalizationRequest,
    ) -> _RankResult:
        """Run incremental CGS2 and ordered MGS2 recovery for one lane."""

        candidate_norms_np = np.asarray(request.candidate_norms, dtype=np.float32)
        if not np.all(np.isfinite(candidate_norms_np)):
            msg = "Davidson rank input must be finite"
            raise ValueError(msg)
        original_norms = np.ones((request.input_count,), dtype=np.float32)
        original_norms[request.locked_count :] = candidate_norms_np
        incremental = self._incremental_cgs2(
            request,
            original_norms=original_norms,
        )
        if incremental is not None:
            return incremental
        return self._sequential_mgs2(
            request.stack,
            original_norms=original_norms,
            locked_count=request.locked_count,
            required_count=request.required_count,
            limit=request.limit,
        )

    def orthonormalize(
        self,
        values: mx.array,
        *,
        locked_count: int = 0,
        required_count: int = 0,
        max_count: int | None = None,
        single_pass_tolerance: float | None = None,
    ) -> _RankResult:
        """Orthonormalize in complex64 and deterministically deflate."""

        if single_pass_tolerance is not None and (
            not np.isfinite(single_pass_tolerance) or single_pass_tolerance <= 0.0
        ):
            msg = "single_pass_tolerance must be finite and positive"
            raise ValueError(msg)

        request = _validated_orthonormalization_request(
            values,
            locked_count=locked_count,
            required_count=required_count,
            max_count=max_count,
        )
        batched = self._try_batched_choleskyqr(
            request.stack,
            candidate_norms=request.candidate_norms,
            locked_count=request.locked_count,
            required_count=request.required_count,
            limit=request.limit,
            single_pass_tolerance=single_pass_tolerance,
        )
        if batched is not None:
            return batched
        return self._orthonormalize_fallback(request)


@dataclass(frozen=True)
class _WaveOrthonormalizeItem:
    """One active Davidson lane queued for collective wave orthonormalization."""

    lane_id: str
    locked_values: mx.array
    raw_candidates: mx.array
    limit: int
    single_pass_tolerance: float | None
    allow_nax_pass1: bool = False


@dataclass
class _WaveLaneState:
    """Mutable per-lane arrays carried across collective CholeskyQR stages."""

    item: _WaveOrthonormalizeItem
    locked_values: mx.array
    raw_cand: mx.array
    cand_norms: mx.array
    locked_count: int
    cand_count: int
    retained_count: int
    used_nax_pass1: bool
    cand_stage1: mx.array | None = None
    gram1: mx.array | None = None
    norms_valid: mx.array | None = None
    cand1: mx.array | None = None
    err1: mx.array | None = None
    finite1: mx.array | None = None
    cand_reproj: mx.array | None = None
    gram2: mx.array | None = None
    cand2: mx.array | None = None
    err2: mx.array | None = None
    finite2: mx.array | None = None


class _CompactOrthonormalizer:
    """Collective wave-synchronized unpadded 2D CholeskyQR orthonormalizer."""

    def __init__(self, policy: _Complex64RankPolicy) -> None:
        self.policy = policy

    @staticmethod
    def _reproject_against_locked(
        locked_values: mx.array,
        candidate_values: mx.array,
        *,
        passes: int,
        allow_nax: bool = False,
    ) -> mx.array:
        if int(locked_values.shape[0]) == 0:
            return candidate_values
        result = candidate_values
        for _ in range(passes):
            overlaps = _complex_matmul(
                mx.conjugate(locked_values),
                mx.transpose(result),
                allow_nax=allow_nax,
            )
            result = result - _complex_matmul(
                mx.transpose(overlaps),
                locked_values,
                allow_nax=allow_nax,
            )
        return result

    def _fallback_lane(
        self,
        lane: _WaveLaneState,
        accepted: dict[str, mx.array],
        failures: dict[str, Exception],
    ) -> None:
        try:
            stack = mx.concatenate([lane.locked_values, lane.raw_cand], axis=0)
            request = _OrthonormalizationRequest(
                stack=stack,
                input_count=lane.locked_count + lane.cand_count,
                locked_count=lane.locked_count,
                required_count=lane.locked_count,
                limit=lane.item.limit,
                candidate_norms=lane.cand_norms,
            )
            rank = self.policy._orthonormalize_fallback(request)
            accepted[lane.item.lane_id] = rank.values[lane.locked_count :]
        except Exception as error:
            failures[lane.item.lane_id] = _detached_failure(error)

    def orthonormalize_append_wave(
        self,
        items: Sequence[_WaveOrthonormalizeItem],
    ) -> tuple[dict[str, mx.array], dict[str, Exception]]:
        """Orthonormalize appended candidate blocks across all active lanes.

        Each lane keeps its exact unpadded 2D ``(m_i, N_pw_i)`` GEMMs while
        synchronizing across the entire wave in at most one collective device
        evaluation per CholeskyQR stage.
        """

        accepted: dict[str, mx.array] = {}
        failures: dict[str, Exception] = {}
        stage1: list[_WaveLaneState] = []
        fallback: list[_WaveLaneState] = []

        for item in items:
            try:
                if item.single_pass_tolerance is not None and (
                    not np.isfinite(item.single_pass_tolerance)
                    or item.single_pass_tolerance <= 0.0
                ):
                    msg = "single_pass_tolerance must be finite and positive"
                    raise ValueError(msg)
                locked = mx.array(item.locked_values).astype(mx.complex64)
                raw_cand = mx.array(item.raw_candidates).astype(mx.complex64)
                if len(locked.shape) != 2 or len(raw_cand.shape) != 2:
                    msg = "Davidson rank input must be a non-empty matrix"
                    raise ValueError(msg)
                locked_count = int(locked.shape[0])
                cand_count = int(raw_cand.shape[0])
                retained_count = locked_count + cand_count
                cand_norms = mx.sqrt(
                    mx.real(mx.sum(mx.conjugate(raw_cand) * raw_cand, axis=1))
                )
                use_nax_cgs = (
                    item.allow_nax_pass1
                    and locked_count > 0
                    and _nax_tf32_matmul_eligible(locked, mx.transpose(raw_cand))
                )
                use_nax_gram = item.allow_nax_pass1 and _nax_tf32_matmul_eligible(
                    raw_cand,
                    mx.transpose(raw_cand),
                )
                lane = _WaveLaneState(
                    item=item,
                    locked_values=locked,
                    raw_cand=raw_cand,
                    cand_norms=cand_norms,
                    locked_count=locked_count,
                    cand_count=cand_count,
                    retained_count=retained_count,
                    used_nax_pass1=use_nax_cgs or use_nax_gram,
                )
                if cand_count <= 0 or retained_count > item.limit:
                    fallback.append(lane)
                    continue
                cand = self._reproject_against_locked(
                    locked,
                    raw_cand,
                    passes=2,
                    allow_nax=item.allow_nax_pass1,
                )
                norms_valid = mx.all(mx.isfinite(cand_norms)) & mx.all(cand_norms > 0.0)
                cand = cand / cand_norms[:, None]
                gram1 = _complex_matmul(
                    cand,
                    mx.conjugate(mx.transpose(cand)),
                    allow_nax=item.allow_nax_pass1,
                )
                lane.cand_stage1 = cand
                lane.gram1 = gram1
                lane.norms_valid = norms_valid
                stage1.append(lane)
            except Exception as error:
                failures[item.lane_id] = _detached_failure(error)

        if stage1:
            try:
                mx.eval(
                    *(
                        array
                        for lane in stage1
                        for array in (
                            lane.cand_stage1,
                            lane.gram1,
                            lane.norms_valid,
                            lane.cand_norms,
                        )
                    )
                )
            except Exception:
                fallback.extend(stage1)
                stage1 = []

        pivot_floor = 8.0 * float(np.sqrt(np.finfo(np.float32).eps))
        pass1_check: list[_WaveLaneState] = []
        pass2_ready: list[_WaveLaneState] = []
        stage2_evals: list[mx.array] = []
        stage2_chunk: list[mx.array] = []
        stream_stage2 = len(stage1) >= 16

        for lane in stage1:
            if not bool(lane.norms_valid):
                fallback.append(lane)
                continue
            first = _solve_cholesky_from_gram(
                lane.gram1,
                row_count=lane.cand_count,
            )
            if first is None:
                fallback.append(lane)
                continue
            first_solve, first_lower = first
            first_pivots = np.real(np.diag(first_lower))
            first_condition = np.linalg.cond(first_lower)
            if (
                np.any(first_pivots <= pivot_floor)
                or not np.isfinite(first_condition)
                or first_condition > 256.0
            ):
                fallback.append(lane)
                continue
            cand1 = _complex_matmul(
                first_solve,
                lane.cand_stage1,
                allow_nax=lane.item.allow_nax_pass1,
            )
            lane.cand1 = cand1
            if lane.item.single_pass_tolerance is not None and not lane.used_nax_pass1:
                err1, finite1 = _block_incremental_overlap_guard(
                    cand1,
                    lane.locked_values if lane.locked_count > 0 else None,
                )
                lane.err1 = err1
                lane.finite1 = finite1
                pass1_check.append(lane)
                new_evals = (cand1, err1, finite1)
            else:
                cand_reproj = self._reproject_against_locked(
                    lane.locked_values,
                    cand1,
                    passes=1,
                    allow_nax=False,
                )
                gram2 = cand_reproj @ mx.conjugate(mx.transpose(cand_reproj))
                lane.cand_reproj = cand_reproj
                lane.gram2 = gram2
                pass2_ready.append(lane)
                new_evals = (cand_reproj, gram2)
            stage2_evals.extend(new_evals)
            if stream_stage2:
                stage2_chunk.extend(new_evals)
                if len(stage2_chunk) >= 24:
                    mx.async_eval(*stage2_chunk)
                    stage2_chunk.clear()

        if stage2_evals:
            try:
                mx.eval(*stage2_evals)
            except Exception:
                fallback.extend(pass1_check)
                fallback.extend(pass2_ready)
                pass1_check = []
                pass2_ready = []

        extra_pass2: list[_WaveLaneState] = []
        extra_pass2_evals: list[mx.array] = []
        for lane in pass1_check:
            tolerance = self.policy.orthonormality_tolerance(lane.retained_count)
            gate = min(tolerance, float(lane.item.single_pass_tolerance))
            if bool(lane.finite1) and float(lane.err1) <= gate:
                accepted[lane.item.lane_id] = lane.cand1
            else:
                cand_reproj = self._reproject_against_locked(
                    lane.locked_values,
                    lane.cand1,
                    passes=1,
                    allow_nax=False,
                )
                gram2 = cand_reproj @ mx.conjugate(mx.transpose(cand_reproj))
                lane.cand_reproj = cand_reproj
                lane.gram2 = gram2
                extra_pass2.append(lane)
                extra_pass2_evals.extend((cand_reproj, gram2))

        if extra_pass2_evals:
            try:
                mx.eval(*extra_pass2_evals)
            except Exception:
                fallback.extend(extra_pass2)
            else:
                pass2_ready.extend(extra_pass2)

        pass2_check: list[_WaveLaneState] = []
        stage3_evals: list[mx.array] = []
        stage3_chunk: list[mx.array] = []
        stream_stage3 = len(pass2_ready) >= 16
        for lane in pass2_ready:
            second = _solve_cholesky_from_gram(
                lane.gram2,
                row_count=lane.cand_count,
            )
            if second is None:
                fallback.append(lane)
                continue
            second_solve, _second_lower = second
            cand2 = second_solve @ lane.cand_reproj
            err2, finite2 = _block_incremental_overlap_guard(
                cand2,
                lane.locked_values if lane.locked_count > 0 else None,
            )
            lane.cand2 = cand2
            lane.err2 = err2
            lane.finite2 = finite2
            pass2_check.append(lane)
            new_evals = (cand2, err2, finite2)
            stage3_evals.extend(new_evals)
            if stream_stage3:
                stage3_chunk.extend(new_evals)
                if len(stage3_chunk) >= 24:
                    mx.async_eval(*stage3_chunk)
                    stage3_chunk.clear()

        if stage3_evals:
            try:
                mx.eval(*stage3_evals)
            except Exception:
                fallback.extend(pass2_check)
                pass2_check = []

        eps = float(np.finfo(np.float32).eps)
        for lane in pass2_check:
            tolerance = self.policy.orthonormality_tolerance(lane.retained_count)
            full_tolerance = min(
                tolerance,
                self.policy.guard_tolerance(lane.retained_count),
            )
            candidate_tolerance = min(
                full_tolerance,
                32.0 * eps * float(np.sqrt(max(lane.retained_count, 1))),
            )
            if bool(lane.finite2) and float(lane.err2) <= candidate_tolerance:
                accepted[lane.item.lane_id] = lane.cand2
            else:
                fallback.append(lane)

        for lane in fallback:
            self._fallback_lane(lane, accepted, failures)

        return accepted, failures


_DAVIDSON_RANK_POLICY = _Complex64RankPolicy()
