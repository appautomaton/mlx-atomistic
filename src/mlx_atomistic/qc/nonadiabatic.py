"""Time-derivative nonadiabatic couplings and Tully FSSH surface hopping.

The sign of every CIS state is arbitrary and changes between geometries. A run over
several steps must carry the chosen signs forward, or later couplings act on the
electronic amplitudes with the wrong sign. Each entry of ``solutions`` below holds
the ``(basis, rhf, cis)`` results of one geometry, and ``energies_ha`` holds the
matching state energies::

    signs = None
    for k, (previous, current) in enumerate(itertools.pairwise(solutions)):
        raw = compute_cis_wavefunction_overlaps(*previous, *current, phase_align=False)
        overlap, signs = align_overlap_signs(raw, signs)
        result = fssh_step(
            state,
            energies_prev_ha=energies_ha[k],
            energies_curr_ha=energies_ha[k + 1],
            td_nac_au=compute_time_derivative_nac(overlap, dt_au),
            velocities_au=velocities_au,
            masses_au=masses_au,
            dt_au=dt_au,
            rng=rng,
        )
        state = result.next_state
        velocities_au = result.velocities_au

When the nuclei respond, solve the next geometry inside the loop with the updated
velocities. To retry a failed step, first restore the signs from before that step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.linalg
from scipy.optimize import linear_sum_assignment

from mlx_atomistic.qc._reference_stability import require_stable_reference
from mlx_atomistic.qc._supplied_results import _AMPLITUDE_ORTHONORMALITY_TOL
from mlx_atomistic.qc._validation import validate_rhf_identity
from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.excited import _MATCH_TOL, CISResult
from mlx_atomistic.qc.rhf import RHFResult
from mlx_atomistic.qc.state_tracking import compute_cross_ao_overlap

__all__ = [
    "FSSHState",
    "FSSHStepResult",
    "align_overlap_signs",
    "compute_cis_wavefunction_overlaps",
    "compute_time_derivative_nac",
    "fssh_step",
]

_SQRT2: float = math.sqrt(2.0)
_TIEBREAK_EPS: float = 1e-12
_ROTATION_TIE_TOL: float = 1e-9
_IDENTITY_ROTATION_FASTPATH_BOUND: float = 0.5 * math.pi * math.pi
_NORM_TOL: float = 1e-8
_SKEW_TOL: float = 1e-10
_POP_ZERO_TOL: float = 1e-30


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        msg = f"{name} must be a bool, got {value!r}"
        raise ValueError(msg)
    return value


def _require_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be a nonnegative integer, got {value!r}"
        raise ValueError(msg)
    out = int(value)
    if out < 0:
        msg = f"{name} must be nonnegative, got {out}"
        raise ValueError(msg)
    return out


def _require_pos_int(value: object, name: str) -> int:
    out = _require_nonneg_int(value, name)
    if out < 1:
        msg = f"{name} must be at least 1, got {out}"
        raise ValueError(msg)
    return out


def _require_real_float(value: object, name: str) -> float:
    if isinstance(value, (complex, np.complexfloating)):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        msg = f"{name} must be a finite real number, got {value!r}"
        raise ValueError(msg)
    out = float(value)
    if not math.isfinite(out):
        msg = f"{name} must be finite, got {value!r}"
        raise ValueError(msg)
    return out


def _require_pos_float(value: object, name: str) -> float:
    out = _require_real_float(value, name)
    if out <= 0.0:
        msg = f"{name} must be positive and finite, got {out!r}"
        raise ValueError(msg)
    return out


def _require_nonneg_float(value: object, name: str) -> float:
    out = _require_real_float(value, name)
    if out < 0.0:
        msg = f"{name} must be nonnegative and finite, got {out!r}"
        raise ValueError(msg)
    return out


def _as_real_f64_array(value: object, name: str, *, copy: bool = False) -> np.ndarray:
    if isinstance(value, (str, bytes)):
        msg = f"{name} must be a numeric array, not str or bytes"
        raise ValueError(msg)
    if np.iscomplexobj(value):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        msg = f"{name} must contain real numeric values, got dtype {raw.dtype}"
        raise ValueError(msg)
    arr = (
        np.array(raw, dtype=np.float64, copy=True, order="C")
        if copy
        else np.ascontiguousarray(raw, dtype=np.float64)
    )
    if not np.all(np.isfinite(arr)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    return arr


def _as_complex128_array(value: object, name: str, *, copy: bool = False) -> np.ndarray:
    if isinstance(value, (str, bytes)):
        msg = f"{name} must be a numeric array, not str or bytes"
        raise ValueError(msg)
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        msg = f"{name} must contain numeric values, got dtype {raw.dtype}"
        raise ValueError(msg)
    arr = (
        np.array(raw, dtype=np.complex128, copy=True, order="C")
        if copy
        else np.ascontiguousarray(raw, dtype=np.complex128)
    )
    if not np.all(np.isfinite(arr)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    return arr


def _svd_det_and_adjugate(matrix: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute determinant and adjugate of a square matrix via SVD without division.

    Uses prefix and suffix products of the singular values so near-singular or
    singular overlap blocks never divide by zero.
    """

    n = int(matrix.shape[0])
    u_svd, s_svd, vt_svd = scipy.linalg.svd(matrix, full_matrices=True, check_finite=False)
    sign_u = 1.0 if float(np.linalg.det(u_svd)) >= 0.0 else -1.0
    sign_vt = 1.0 if float(np.linalg.det(vt_svd)) >= 0.0 else -1.0
    s_uv = sign_u * sign_vt

    prefix = np.ones(n, dtype=np.float64)
    for k in range(1, n):
        prefix[k] = prefix[k - 1] * float(s_svd[k - 1])
    suffix = np.ones(n, dtype=np.float64)
    for k in range(n - 2, -1, -1):
        suffix[k] = suffix[k + 1] * float(s_svd[k + 1])

    cofactor_svals = s_uv * prefix * suffix
    det_val = float(s_uv * prefix[-1] * float(s_svd[-1]))
    adj_mat = np.ascontiguousarray(
        (vt_svd.T * cofactor_svals[None, :]) @ u_svd.T,
        dtype=np.float64,
    )
    return det_val, adj_mat


def _validate_cis_step_inputs(
    basis: BasisSet,
    rhf: RHFResult,
    cis: CISResult,
    label: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(basis, BasisSet):
        msg = f"basis_{label} must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    if not isinstance(rhf, RHFResult):
        msg = f"rhf_{label} must be an RHFResult, got {type(rhf).__name__}"
        raise ValueError(msg)
    if not isinstance(cis, CISResult):
        msg = f"cis_{label} must be a CISResult, got {type(cis).__name__}"
        raise ValueError(msg)
    if cis.spin_state != "singlet":
        msg = (
            f"cis_{label}.spin_state must be 'singlet' for closed-shell CIS "
            f"wavefunction overlaps, got {cis.spin_state!r}"
        )
        raise ValueError(msg)
    if not rhf.converged:
        raise ValueError(f"rhf_{label} must be a converged RHFResult")
    if not cis.converged:
        raise ValueError(f"cis_{label} must be a converged CISResult")
    require_stable_reference(cis.excitation_energies, f"cis_{label}", "RHF", can_allow=False)
    # The basis carries the atom positions, so this also refuses the RHF state of another step.
    validate_rhf_identity(rhf, basis=basis, check_embedding=False, context=f"rhf_{label}")
    if not abs(float(cis.ground_energy) - float(rhf.total_energy)) <= _MATCH_TOL:
        msg = (
            f"cis_{label}.ground_energy does not match rhf_{label}.total_energy "
            f"({cis.ground_energy:.12f} vs {rhf.total_energy:.12f})"
        )
        raise ValueError(msg)

    mo = _as_real_f64_array(rhf.mo_coefficients, f"rhf_{label}.mo_coefficients")
    if mo.ndim != 2 or mo.shape != (basis.n_ao, rhf.n_mo):
        msg = (
            f"rhf_{label}.mo_coefficients shape {mo.shape} does not match "
            f"(basis_{label}.n_ao={basis.n_ao}, rhf_{label}.n_mo={rhf.n_mo})"
        )
        raise ValueError(msg)
    if rhf.n_occ < 1:
        msg = f"rhf_{label}.n_occ must be at least 1, got {rhf.n_occ}"
        raise ValueError(msg)
    if cis.n_frozen + cis.n_occ_active != rhf.n_occ:
        msg = (
            f"cis_{label} occupied counts (n_frozen={cis.n_frozen}, "
            f"n_occ_active={cis.n_occ_active}) do not sum to rhf_{label}.n_occ ({rhf.n_occ})"
        )
        raise ValueError(msg)
    n_virt = rhf.n_mo - rhf.n_occ
    if cis.n_virt != n_virt:
        msg = (
            f"cis_{label}.n_virt ({cis.n_virt}) does not match "
            f"rhf_{label}.n_mo - rhf_{label}.n_occ ({n_virt})"
        )
        raise ValueError(msg)

    amps = _as_real_f64_array(cis.amplitudes, f"cis_{label}.amplitudes")
    if amps.ndim != 3 or amps.shape[0] < 1 or amps.shape[1:] != (cis.n_occ_active, cis.n_virt):
        msg = (
            f"cis_{label}.amplitudes must have shape (n_roots, {cis.n_occ_active}, "
            f"{cis.n_virt}), got {amps.shape}"
        )
        raise ValueError(msg)
    vecs = amps.reshape(amps.shape[0], -1)
    ortho_err = float(np.max(np.abs(vecs @ vecs.T - np.eye(amps.shape[0]))))
    if not ortho_err <= _AMPLITUDE_ORTHONORMALITY_TOL:
        msg = f"cis_{label}.amplitudes must be orthonormal (max error {ortho_err:.3e})"
        raise ValueError(msg)

    c_occ = np.ascontiguousarray(mo[:, : rhf.n_occ], dtype=np.float64)
    c_vir = np.ascontiguousarray(mo[:, rhf.n_occ : rhf.n_mo], dtype=np.float64)
    if cis.n_frozen == 0:
        amps_full = amps
    else:
        amps_full = np.zeros((amps.shape[0], rhf.n_occ, cis.n_virt), dtype=np.float64)
        amps_full[:, cis.n_frozen :, :] = amps
    return c_occ, c_vir, amps_full


def _match_states(overlap: np.ndarray) -> list[int]:
    """Return the current column matched to each previous state by maximum overlap."""

    abs_u = np.abs(overlap)
    _, col_ind = linear_sum_assignment(-(abs_u * abs_u + _TIEBREAK_EPS * abs_u))
    return [int(col) for col in col_ind]


def _orient_state_cycles(overlap: np.ndarray, perm: list[int]) -> None:
    """Flip column signs in place so every cycle of the state matching is a rotation.

    A global determinant cannot see two simultaneous swaps because their
    reflections cancel. Each remaining reflection leaves an eigenvalue of -1, and
    the matrix logarithm then pairs them into couplings between unrelated states.
    """

    visited = [False] * len(perm)
    for start in range(len(perm)):
        cycle: list[int] = []
        cur = start
        while not visited[cur]:
            visited[cur] = True
            cycle.append(cur)
            cur = perm[cur]
        if not cycle:
            continue
        negative = sum(float(overlap[row, perm[row]]) < 0.0 for row in cycle)
        if (negative + len(cycle) - 1) % 2 == 1:
            flip_col = min(cycle, key=lambda col: (float(overlap[col, col]), col))
            overlap[:, flip_col] *= -1.0


def _phase_align_overlap_columns(u_raw: np.ndarray) -> np.ndarray:
    """Align excited-state column signs for tracked adiabatic continuity."""

    u_aligned = np.array(u_raw, dtype=np.float64, copy=True, order="C")
    if u_aligned.shape[0] <= 1:
        return u_aligned

    # The ground state always matches itself. Only excited states can swap.
    perm = [0, *(1 + col for col in _match_states(u_aligned[1:, 1:]))]
    for row, col in enumerate(perm[1:], start=1):
        if float(u_aligned[row, col]) < 0.0:
            u_aligned[:, col] *= -1.0
    _orient_state_cycles(u_aligned, perm)
    return u_aligned


def _standard_column_signs(u_mat: np.ndarray) -> np.ndarray:
    """Return the signs that make the largest entry of every column positive.

    With these signs an overlap looks the same whatever signs the solver chose, so
    everything computed from it is independent of the solver signs.
    """

    size = np.abs(u_mat)
    rows = np.argmax(size >= np.max(size, axis=0) - _ROTATION_TIE_TOL, axis=0)
    return np.where(u_mat[rows, np.arange(u_mat.shape[1])] < 0.0, -1.0, 1.0)


def _first_smallest(values: np.ndarray) -> int:
    """Return the first index that ties with the minimum, so rounding never decides."""

    return int(np.argmax(values <= np.min(values) + _ROTATION_TIE_TOL))


def _smallest_rotation_signs(u_orth: np.ndarray) -> np.ndarray:
    """Return column signs that turn an orthogonal overlap into its smallest rotation.

    Wavefunction signs are arbitrary, so every sign choice with ``det = +1`` is an
    equally valid overlap. The one with the smallest rotation angles is the
    continuous path over a short step. The search is not exhaustive. For many strongly
    mixed states it can stop at a rotation a few percent larger than the smallest one.

    Callers pass an overlap with `_standard_column_signs`. Two overlaps that differ
    only in column signs then give the same aligned overlap, also when several choices
    tie. This keeps `align_overlap_signs` and `compute_time_derivative_nac` in agreement.
    """

    n_states = int(u_orth.shape[0])

    def squared_angles(mats: np.ndarray) -> np.ndarray:
        return np.sum(np.angle(np.linalg.eigvals(mats)) ** 2, axis=-1)

    # Begin at the choice closest to the identity, then flip pairs of columns.
    diag = np.diag(u_orth)
    signs = np.where(diag < -_ROTATION_TIE_TOL, -1.0, 1.0)
    if float(np.linalg.det(u_orth * signs)) < 0.0:
        signs[_first_smallest(diag * signs)] *= -1.0
    if n_states <= 1:
        return signs
    size = float(squared_angles(u_orth * signs))
    # On SO(n) with bi-invariant geodesic distance d(I, Q) = sqrt(size), every
    # pair sign flip F has d(Q, Q F) = d(I, F) = sqrt(2) * pi. By the triangle
    # inequality, size <= pi^2 / 2 guarantees d(I, Q F) >= sqrt(size), so no
    # pair flip can beat size - _ROTATION_TIE_TOL.
    if size <= _IDENTITY_ROTATION_FASTPATH_BOUND:
        return signs

    first, second = np.triu_indices(n_states, 1)
    flips = np.ones((first.size, n_states), dtype=np.float64)
    rows = np.arange(first.size)
    flips[rows, first] = -1.0
    flips[rows, second] = -1.0
    while first.size:
        sizes = squared_angles((u_orth * signs)[None, :, :] * flips[:, None, :])
        best = _first_smallest(sizes)
        if float(sizes[best]) >= size - _ROTATION_TIE_TOL:
            break
        signs = signs * flips[best]
        size = float(sizes[best])
    return signs


def _real_orthogonal_logm(u_orth: np.ndarray) -> np.ndarray:
    """Compute a real skew-symmetric matrix logarithm of an SO(n) matrix via real Schur form."""

    n_states = int(u_orth.shape[0])
    t_schur, z_schur = scipy.linalg.schur(u_orth, output="real")
    log_schur = np.zeros((n_states, n_states), dtype=np.float64)
    neg_one_indices: list[int] = []

    idx = 0
    while idx < n_states:
        if idx + 1 < n_states and float(t_schur[idx + 1, idx]) != 0.0:
            t00 = float(t_schur[idx, idx])
            t01 = float(t_schur[idx, idx + 1])
            t10 = float(t_schur[idx + 1, idx])
            t11 = float(t_schur[idx + 1, idx + 1])
            det_blk = t00 * t11 - t01 * t10
            if not math.isfinite(det_blk) or det_blk <= 0.0:
                msg = (
                    "real Schur 2x2 block of orthogonal overlap matrix has "
                    f"nonpositive determinant ({det_blk:.3e})"
                )
                raise ValueError(msg)
            cos_theta = 0.5 * (t00 + t11)
            sin_theta = 0.5 * (t10 - t01)
            theta = math.atan2(sin_theta, cos_theta)
            log_schur[idx, idx + 1] = -theta
            log_schur[idx + 1, idx] = theta
            idx += 2
        else:
            if float(t_schur[idx, idx]) < 0.0:
                neg_one_indices.append(idx)
            idx += 1

    if len(neg_one_indices) % 2 != 0:
        msg = (
            "orthogonal overlap matrix retains an odd number of -1 eigenvalues "
            f"({len(neg_one_indices)}), preventing a real skew-symmetric logarithm"
        )
        raise ValueError(msg)

    for pair_start in range(0, len(neg_one_indices), 2):
        i0 = neg_one_indices[pair_start]
        i1 = neg_one_indices[pair_start + 1]
        log_schur[i0, i1] = -math.pi
        log_schur[i1, i0] = math.pi

    log_u = z_schur @ log_schur @ z_schur.T
    return np.ascontiguousarray(0.5 * (log_u - log_u.T), dtype=np.float64)


def compute_cis_wavefunction_overlaps(
    basis_prev: BasisSet,
    rhf_prev: RHFResult,
    cis_prev: CISResult,
    basis_curr: BasisSet,
    rhf_curr: RHFResult,
    cis_curr: CISResult,
    *,
    phase_align: bool = True,
) -> np.ndarray:
    """Compute the exact cross-geometry closed-shell singlet CIS overlap matrix.

    Evaluates the ``(1 + n_roots, 1 + n_roots)`` electronic wavefunction overlap
    matrix ``U[I, J] = <Psi_I(t) | Psi_J(t + dt)>`` spanning ``[S0, S1, ...,
    S_{n_roots}]`` between two consecutive nuclear geometries using exact
    Slater-determinant cofactor identities for closed-shell ground and
    spin-adapted singlet CIS wavefunctions. Uses SVD-based adjugate products so
    near-singular occupied MO overlap blocks never divide by zero.

    Each step needs its own matching basis, RHF result, and CIS result. A result
    of another geometry is refused. Pass the RHF result that the CIS calculation
    used. A repeated SCF run can return orbitals with other signs at the same
    energy, and this function has no integrals to detect that.

    Args:
        basis_prev: Orbital `BasisSet` at the previous nuclear geometry.
        rhf_prev: Closed-shell `RHFResult` at the previous geometry.
        cis_prev: Singlet `CISResult` at the previous geometry.
        basis_curr: Orbital `BasisSet` at the current nuclear geometry.
        rhf_curr: Closed-shell `RHFResult` at the current geometry.
        cis_curr: Singlet `CISResult` at the current geometry with matching
            root count and orbital space dimensions.
        phase_align: If ``True``, align excited-state column signs so tracked
            states retain positive continuity overlaps (``diag(U) > 0`` on
            non-swapped adiabatic steps). This is enough for a single step.
            Runs over several steps must set ``False`` and pass the raw signed
            overlaps to `align_overlap_signs`, which carries the signs forward.
            Defaults to ``True``.

    Returns:
        Contiguous float64 array of shape ``(1 + n_roots, 1 + n_roots)``
        containing ``<Psi_I(prev) | Psi_J(curr)>``.

    Raises:
        ValueError: If any input has an invalid type, mismatched basis or
            orbital dimensions, non-singlet spin state, or non-finite values, if a
            result is unconverged, or if the RHF and CIS results of a step do not
            belong together.
        UnstableReferenceError: If a CIS root is not above its RHF reference.
    """

    align_flag = _require_bool(phase_align, "phase_align")
    c_occ_prev, c_vir_prev, x_prev = _validate_cis_step_inputs(
        basis_prev, rhf_prev, cis_prev, "prev"
    )
    c_occ_curr, c_vir_curr, x_curr = _validate_cis_step_inputs(
        basis_curr, rhf_curr, cis_curr, "curr"
    )

    if basis_prev.spherical != basis_curr.spherical:
        msg = (
            "basis_prev and basis_curr must share the same spherical convention, "
            f"got {basis_prev.spherical} vs {basis_curr.spherical}"
        )
        raise ValueError(msg)
    if rhf_prev.n_occ != rhf_curr.n_occ:
        msg = (
            f"rhf_prev.n_occ ({rhf_prev.n_occ}) must match "
            f"rhf_curr.n_occ ({rhf_curr.n_occ})"
        )
        raise ValueError(msg)
    if x_prev.shape[0] != x_curr.shape[0]:
        msg = (
            f"cis_prev root count ({x_prev.shape[0]}) must match "
            f"cis_curr root count ({x_curr.shape[0]})"
        )
        raise ValueError(msg)

    s_ao = compute_cross_ao_overlap(basis_prev, basis_curr)

    s_occ_prev = c_occ_prev.T @ s_ao
    s_vir_prev = c_vir_prev.T @ s_ao
    m_oo = np.ascontiguousarray(s_occ_prev @ c_occ_curr, dtype=np.float64)
    m_ov = np.ascontiguousarray(s_occ_prev @ c_vir_curr, dtype=np.float64)
    m_vo = np.ascontiguousarray(s_vir_prev @ c_occ_curr, dtype=np.float64)
    m_vv = np.ascontiguousarray(s_vir_prev @ c_vir_curr, dtype=np.float64)

    det_0, adj_oo = _svd_det_and_adjugate(m_oo)

    # Exact closed-shell Slater determinant blocks using adj(M_oo) = det(M_oo) M_oo^{-1}.
    # Ground-ground: <Phi_0 | Phi_0'> = det(M_oo)^2.
    # Ground-excited: <Phi_0 | Psi_J'> = sqrt(2) * det_0 * Tr(Y_J^T adj(M_oo) M_ov).
    # Excited-ground: <Psi_I | Phi_0'> = sqrt(2) * det_0 * Tr(X_I M_vo adj(M_oo)).
    # Excited-excited: <Psi_I | Psi_J'> = Tr(X_I W_vv Y_J^T adj(M_oo)) + 2 * g_I * h_J
    # where W_vv = det_0 * M_vv - M_vo adj(M_oo) M_ov.
    r_ov = adj_oo @ m_ov
    r_vo = m_vo @ adj_oo
    w_vv = det_0 * m_vv - m_vo @ r_ov

    n_roots = int(x_prev.shape[0])
    g_vec = np.einsum("ria,ai->r", x_prev, r_vo)
    h_vec = np.einsum("rjb,jb->r", x_curr, r_ov)

    z_curr = np.matmul(np.matmul(adj_oo.T, x_curr), w_vv.T)
    u_exc = (
        x_prev.reshape(n_roots, -1) @ z_curr.reshape(n_roots, -1).T
        + 2.0 * np.outer(g_vec, h_vec)
    )

    u_mat = np.empty((1 + n_roots, 1 + n_roots), dtype=np.float64)
    u_mat[0, 0] = det_0 * det_0
    u_mat[0, 1:] = _SQRT2 * det_0 * h_vec
    u_mat[1:, 0] = _SQRT2 * det_0 * g_vec
    u_mat[1:, 1:] = u_exc

    if not np.all(np.isfinite(u_mat)):
        msg = "CIS wavefunction overlap matrix contains non-finite values"
        raise ValueError(msg)

    if align_flag:
        return _phase_align_overlap_columns(u_mat)
    return np.ascontiguousarray(u_mat, dtype=np.float64)


def align_overlap_signs(
    overlap_raw: np.ndarray,
    previous_signs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Align one step's overlap and return the state signs to pass to the next step.

    Surface hopping over several steps needs this function. Electronic amplitudes
    keep the state signs chosen at earlier steps, while each CIS solution arrives
    with new arbitrary signs. Pass raw overlaps from
    ``compute_cis_wavefunction_overlaps(..., phase_align=False)`` and feed the
    returned signs back in at the next step.

    Signs are chosen by the rule that `compute_time_derivative_nac` uses, so the
    coupling computed from the aligned overlap refers to the returned signs.

    Signs cannot repair a lost state. If a state leaves the computed set and another
    enters, the newcomer takes its column. As long as the smallest singular value of
    the overlap stays above the ``min_singular_value`` floor of
    `compute_time_derivative_nac` (``1e-3`` by default), no error is raised and the
    newcomer inherits the lost state's amplitude. Compute enough roots, and check the
    singular values when states may enter or leave.

    At an exact swap two sign choices are equally valid. For a coherent superposition
    with a finite energy gap they can give different populations from that step on.
    This function always takes the same one, so the solver signs at later geometries
    do not matter. The signs at the first geometry still can, because the electronic
    amplitudes are defined in them.

    Args:
        overlap_raw: Square overlap matrix ``<Psi_I(t) | Psi_J(t + dt)>`` in the
            solver's own signs.
        previous_signs: Signs returned for the previous step, or ``None`` at the
            first step.

    Returns:
        Tuple ``(overlap_aligned, signs)``, where ``overlap_aligned`` equals
        ``previous_signs[:, None] * overlap_raw * signs`` and ``signs`` holds
        ``+1.0`` or ``-1.0`` for each state at ``t + dt``.

    Raises:
        ValueError: If ``overlap_raw`` is not a nonempty square finite matrix, or
            ``previous_signs`` does not hold one ``+1`` or ``-1`` per state.
    """

    u_mat = _as_real_f64_array(overlap_raw, "overlap_raw")
    if u_mat.ndim != 2 or u_mat.shape[0] < 1 or u_mat.shape[0] != u_mat.shape[1]:
        msg = f"overlap_raw must be a nonempty square 2D array, got shape {u_mat.shape}"
        raise ValueError(msg)
    if previous_signs is not None:
        row_signs = _as_real_f64_array(previous_signs, "previous_signs")
        if row_signs.shape != (u_mat.shape[0],) or not np.all(np.abs(row_signs) == 1.0):
            msg = f"previous_signs must hold {u_mat.shape[0]} values of +1 or -1"
            raise ValueError(msg)
        u_mat = row_signs[:, None] * u_mat

    signs = _standard_column_signs(u_mat)
    u_svd, _, vt_svd = scipy.linalg.svd(u_mat * signs, check_finite=False)
    signs = signs * _smallest_rotation_signs(u_svd @ vt_svd)
    return np.ascontiguousarray(u_mat * signs), signs


def compute_time_derivative_nac(
    overlap_step: np.ndarray,
    dt_au: float,
    *,
    scheme: Literal["logm", "hst"] = "logm",
    min_singular_value: float = 1e-3,
) -> np.ndarray:
    """Compute the skew-symmetric time-derivative nonadiabatic coupling matrix.

    Evaluates ``T[I, J] = <Psi_I | d/dt | Psi_J>`` from a single-step
    wavefunction overlap matrix ``U[I, J] = <Psi_I(t) | Psi_J(t + dt)>`` using
    either the Meek-Levine / Granucci-Persico locally diabatic matrix logarithm
    (``scheme="logm"``) or the Hammes-Schiffer-Tully finite-difference formula
    (``scheme="hst"``). Fails closed when the smallest singular value of ``U``
    falls below ``min_singular_value``, signaling severe state-subspace
    truncation or intruder-state loss.

    The ``"logm"`` scheme treats column signs of ``overlap_step`` as arbitrary
    phases and searches for the choice that gives the smallest rotation, so
    ``expm(T * dt_au)`` can differ from the orthogonalized overlap by column
    signs. For many strongly mixed states the result can be a few percent above the
    minimum. An exact swap has two equally small rotations that differ
    only in the sign of the coupling. The ``"hst"`` scheme uses the signs as given
    and expects a phase-aligned overlap.

    Runs over several steps must take ``overlap_step`` from `align_overlap_signs`.
    Overlaps aligned one step at a time give couplings whose signs no longer match
    the electronic amplitudes. A weak overlap above ``min_singular_value`` raises no
    error, so a state that enters the computed set can inherit the amplitude of the
    state it replaces.

    Prefer ``"logm"`` when states swap almost completely within one step. The
    ``"hst"`` formula then gives a rotation of 1 rad instead of ``pi / 2``, and
    shorter steps may not remove the error.

    Args:
        overlap_step: Square float64 wavefunction overlap matrix of shape
            ``(n_states, n_states)``.
        dt_au: Positive nuclear time step in atomic units.
        scheme: Coupling extraction scheme, ``"logm"`` or ``"hst"``. Defaults
            to ``"logm"``.
        min_singular_value: Positive singular-value floor for Loewdin-polar
            orthogonalization. Defaults to ``1e-3``.

    Returns:
        Contiguous float64 skew-symmetric matrix ``T`` of shape
        ``(n_states, n_states)`` in inverse atomic time units.

    Raises:
        ValueError: If ``overlap_step`` is not a nonempty square finite matrix,
            ``dt_au`` or ``min_singular_value`` is nonpositive, ``scheme`` is
            unsupported, or ``min(singular_values(overlap_step))`` is below
            ``min_singular_value``.
    """

    u_mat = _as_real_f64_array(overlap_step, "overlap_step")
    if u_mat.ndim != 2 or u_mat.shape[0] < 1 or u_mat.shape[0] != u_mat.shape[1]:
        msg = f"overlap_step must be a nonempty square 2D array, got shape {u_mat.shape}"
        raise ValueError(msg)
    dt_val = _require_pos_float(dt_au, "dt_au")
    min_sv = _require_pos_float(min_singular_value, "min_singular_value")
    if not isinstance(scheme, str) or scheme not in ("logm", "hst"):
        msg = f"scheme must be 'logm' or 'hst', got {scheme!r}"
        raise ValueError(msg)

    n_states = int(u_mat.shape[0])
    u_svd, s_svd, vt_svd = scipy.linalg.svd(
        u_mat * _standard_column_signs(u_mat), full_matrices=True, check_finite=False
    )
    s_min = float(s_svd[-1])
    if not math.isfinite(s_min) or s_min < min_sv:
        msg = (
            f"overlap_step minimum singular value ({s_min:.3e}) is below "
            f"min_singular_value ({min_sv:.3e}), indicating severe basis or "
            "subspace truncation"
        )
        raise ValueError(msg)

    if n_states == 1:
        return np.zeros((1, 1), dtype=np.float64)

    if scheme == "hst":
        t_hst = 0.5 * (u_mat - u_mat.T) / dt_val
        t_hst = 0.5 * (t_hst - t_hst.T)
        if not np.all(np.isfinite(t_hst)):
            msg = "HST time-derivative coupling contains non-finite values"
            raise ValueError(msg)
        return np.ascontiguousarray(t_hst, dtype=np.float64)

    # Polar / Loewdin orthogonalization: U @ (U^T U)^{-1/2} = U_svd @ Vt_svd.
    u_orth = np.ascontiguousarray(u_svd @ vt_svd, dtype=np.float64)

    log_u = _real_orthogonal_logm(u_orth * _smallest_rotation_signs(u_orth))
    t_raw = log_u / dt_val
    t_mat = 0.5 * (t_raw - t_raw.T)
    if not np.all(np.isfinite(t_mat)):
        msg = "matrix logarithm time-derivative coupling contains non-finite values"
        raise ValueError(msg)
    return np.ascontiguousarray(t_mat, dtype=np.float64)


@dataclass(frozen=True)
class FSSHState:
    """Immutable electronic state for Tully fewest-switches surface hopping.

    Attributes:
        active_state: Zero-based index of the currently active adiabatic state.
        amplitudes: Read-only complex128 array of shape ``(n_states,)`` holding
            normalized electronic expansion coefficients with
            ``sum(|c_k|^2) == 1``.
        energies_ha: Read-only float64 array of shape ``(n_states,)`` holding
            adiabatic state energies in Hartree.
    """

    active_state: int
    amplitudes: np.ndarray
    energies_ha: np.ndarray

    def __post_init__(self) -> None:
        amps = _as_complex128_array(self.amplitudes, "amplitudes", copy=True)
        if amps.ndim != 1 or amps.shape[0] < 1:
            msg = f"amplitudes must be a nonempty 1D array, got shape {amps.shape}"
            raise ValueError(msg)
        n_states = int(amps.shape[0])

        energies = _as_real_f64_array(self.energies_ha, "energies_ha", copy=True)
        if energies.ndim != 1 or energies.shape[0] != n_states:
            msg = f"energies_ha must have shape ({n_states},), got {energies.shape}"
            raise ValueError(msg)

        active = _require_nonneg_int(self.active_state, "active_state")
        if active >= n_states:
            msg = f"active_state ({active}) out of range for {n_states} state(s)"
            raise ValueError(msg)

        norm_sq = float(np.sum(np.abs(amps) ** 2))
        if not math.isfinite(norm_sq) or abs(norm_sq - 1.0) > _NORM_TOL:
            msg = (
                f"amplitudes must be normalized with sum(|c|^2) == 1 within "
                f"{_NORM_TOL:.1e}, got {norm_sq:.12f}"
            )
            raise ValueError(msg)

        amps.setflags(write=False)
        energies.setflags(write=False)
        object.__setattr__(self, "active_state", active)
        object.__setattr__(self, "amplitudes", amps)
        object.__setattr__(self, "energies_ha", energies)

    @property
    def n_states(self) -> int:
        """Return the number of coupled electronic states."""

        return int(self.amplitudes.shape[0])

    def __eq__(self, other: object) -> bool:
        """Compare two `FSSHState` instances by exact value equality."""

        if not isinstance(other, FSSHState):
            return NotImplemented
        return (
            self.active_state == other.active_state
            and np.array_equal(self.amplitudes, other.amplitudes)
            and np.array_equal(self.energies_ha, other.energies_ha)
        )


@dataclass(frozen=True)
class FSSHStepResult:
    """Result of one electronic propagation and Tully surface-hopping step.

    Attributes:
        next_state: Updated immutable `FSSHState` at the end of the step.
        velocities_au: Read-only float64 nuclear velocity array of shape
            ``(n_atoms, 3)`` in atomic units after any hop rescaling or
            frustrated-hop reflection.
        hopped: ``True`` if an adiabatic surface hop succeeded on this step.
        attempted_target_state: Zero-based target state selected by the
            fewest-switches stochastic draw, or ``None`` if no hop was
            attempted.
        frustrated_hop: ``True`` if a hop was selected stochastically but
            rejected due to insufficient kinetic energy along the rescaling
            direction.
        hopping_probabilities: Read-only float64 array of shape ``(n_states,)``
            containing Tully switching probabilities ``P_{active -> j}`` (with
            ``0.0`` at the initial active state and total sum at most ``1.0``).
        total_energy_before_ha: Classical nuclear kinetic energy plus active
            adiabatic potential energy in Hartree immediately before the hop
            decision at the end of the step.
        total_energy_after_ha: Classical nuclear kinetic energy plus active
            adiabatic potential energy in Hartree immediately after the hop
            decision and velocity adjustment.
    """

    next_state: FSSHState
    velocities_au: np.ndarray
    hopped: bool
    attempted_target_state: int | None
    frustrated_hop: bool
    hopping_probabilities: np.ndarray
    total_energy_before_ha: float
    total_energy_after_ha: float

    def __eq__(self, other: object) -> bool:
        """Compare two `FSSHStepResult` instances by exact value equality."""

        if not isinstance(other, FSSHStepResult):
            return NotImplemented
        return (
            self.next_state == other.next_state
            and self.hopped == other.hopped
            and self.attempted_target_state == other.attempted_target_state
            and self.frustrated_hop == other.frustrated_hop
            and self.total_energy_before_ha == other.total_energy_before_ha
            and self.total_energy_after_ha == other.total_energy_after_ha
            and np.array_equal(self.velocities_au, other.velocities_au)
            and np.array_equal(self.hopping_probabilities, other.hopping_probabilities)
        )


def _kinetic_energy_au(velocities_au: np.ndarray, masses_au: np.ndarray) -> float:
    return 0.5 * float(np.sum(masses_au[:, None] * (velocities_au * velocities_au)))


def _validate_td_nac(td_nac_au: np.ndarray, n_states: int, name: str) -> np.ndarray:
    t_mat = _as_real_f64_array(td_nac_au, name)
    if t_mat.shape != (n_states, n_states):
        msg = f"{name} must have shape {(n_states, n_states)}, got {t_mat.shape}"
        raise ValueError(msg)
    scale = max(1.0, float(np.max(np.abs(t_mat))))
    skew_err = float(np.max(np.abs(t_mat + t_mat.T)))
    if skew_err > _SKEW_TOL * scale:
        msg = (
            f"{name} must be skew-symmetric within {_SKEW_TOL:.1e}, "
            f"got max |T + T.T| = {skew_err:.3e}"
        )
        raise ValueError(msg)
    return np.ascontiguousarray(0.5 * (t_mat - t_mat.T), dtype=np.float64)


def _apply_granucci_persico_decoherence(
    amplitudes: np.ndarray,
    active_state: int,
    energies_ha: np.ndarray,
    kinetic_energy_ha: float,
    dt_au: float,
    decoherence_c_ha: float,
) -> np.ndarray:
    """Apply Granucci-Persico energy-based decoherence while conserving norm and phase."""

    if decoherence_c_ha <= 0.0 or kinetic_energy_ha <= 0.0 or amplitudes.shape[0] <= 1:
        return amplitudes

    out = np.array(amplitudes, dtype=np.complex128, copy=True)
    e_act = float(energies_ha[active_state])
    prefac = 1.0 + decoherence_c_ha / kinetic_energy_ha

    other_pop = 0.0
    for j in range(int(out.shape[0])):
        if j == active_state:
            continue
        gap = abs(float(energies_ha[j]) - e_act)
        if gap > 0.0:
            tau_j = prefac / gap
            decay = math.exp(-dt_au / tau_j)
            out[j] *= decay
        other_pop += float(abs(out[j]) ** 2)

    target_act_pop = max(0.0, 1.0 - other_pop)
    act_amp = out[active_state]
    act_abs = abs(act_amp)
    if act_abs > 0.0:
        out[active_state] = act_amp * (math.sqrt(target_act_pop) / act_abs)
    else:
        out[active_state] = complex(math.sqrt(target_act_pop), 0.0)
    return out


def fssh_step(
    state: FSSHState,
    *,
    energies_prev_ha: np.ndarray,
    energies_curr_ha: np.ndarray,
    td_nac_au: np.ndarray,
    velocities_au: np.ndarray,
    masses_au: np.ndarray,
    dt_au: float,
    rng: np.random.Generator,
    substeps: int = 20,
    rescaling_direction: np.ndarray | None = None,
    frustrated_hop_policy: Literal["keep", "reverse"] = "keep",
    decoherence_c_ha: float = 0.1,
    td_nac_prev_au: np.ndarray | None = None,
    forces_active_au: np.ndarray | None = None,
    forces_target_au: np.ndarray | None = None,
) -> FSSHStepResult:
    """Propagate electronic amplitudes and execute one Tully FSSH hop decision.

    Integrates ``dc/dt = (-i diag(E(tau)) - T(tau)) c`` over ``substeps``
    uniform subintervals using exact anti-Hermitian matrix exponentials
    ``expm((-i diag(E_mid) - T_mid) * sub_dt)`` and Simpson integration of the
    Tully switching flux. Evaluates stochastic fewest-switches hops, performs
    energy-conserving minimum-impulse velocity rescaling along
    ``rescaling_direction`` (or the full velocity vector when omitted),
    handles frustrated hops according to ``frustrated_hop_policy``, and applies
    Granucci-Persico energy-based decoherence when ``decoherence_c_ha > 0``.

    Args:
        state: Current immutable `FSSHState` at the start of the step.
        energies_prev_ha: Adiabatic state energies at ``t`` in Hartree, shape
            ``(n_states,)``.
        energies_curr_ha: Adiabatic state energies at ``t + dt`` in Hartree,
            shape ``(n_states,)``.
        td_nac_au: Skew-symmetric time-derivative nonadiabatic coupling matrix
            ``T[I, J] = <Psi_I | d/dt | Psi_J>`` of shape
            ``(n_states, n_states)`` in inverse atomic time units. Its state
            signs must match ``state.amplitudes``. Over several steps, obtain
            them from `align_overlap_signs`.
        velocities_au: Nuclear velocities of shape ``(n_atoms, 3)`` in atomic
            units at the end of the nuclear step.
        masses_au: Strictly positive nuclear masses of shape ``(n_atoms,)`` in
            atomic units (electron masses).
        dt_au: Positive nuclear time step in atomic units.
        rng: NumPy random generator (`np.random.Generator`) used for the single
            uniform ``[0, 1)`` hopping draw.
        substeps: Number of electronic propagation substeps per nuclear step.
            Defaults to ``20``.
        rescaling_direction: Optional real array of shape ``(n_atoms, 3)``
            specifying the momentum-rescaling direction (typically the
            nonadiabatic coupling vector ``d_{kj}``). When ``None``, velocity
            magnitude is rescaled uniformly along ``velocities_au``.
        frustrated_hop_policy: Policy for classically forbidden hops, either
            ``"keep"`` (leave velocities unchanged) or ``"reverse"`` (reflect
            velocity component along the rescaling direction while conserving
            kinetic energy). Defaults to ``"keep"``.
        decoherence_c_ha: Granucci-Persico energy-based decoherence parameter
            ``C`` in Hartree. Set to ``0.0`` to disable decoherence. Defaults
            to ``0.1``.
        td_nac_prev_au: Optional skew-symmetric time-derivative coupling matrix
            at ``t`` for linear interpolation to ``td_nac_au`` across substeps.
            When ``None``, ``td_nac_au`` is held constant over the step.
        forces_active_au: Optional forces on the active surface of shape
            ``(n_atoms, 3)`` in Hartree/bohr. When both ``forces_active_au``
            and ``forces_target_au`` are provided under
            ``frustrated_hop_policy="reverse"``, velocity reflection is applied
            only when ``(F_active . n) * (F_target . n) < 0``.
        forces_target_au: Optional forces on the attempted target surface of
            shape ``(n_atoms, 3)`` in Hartree/bohr.

    Returns:
        Frozen `FSSHStepResult` containing the updated electronic state,
        adjusted nuclear velocities, hop outcome flags, switching
        probabilities, and total energies before and after the hop decision.

    Raises:
        ValueError: If any argument has an invalid type, incompatible shape,
            non-skew-symmetric coupling matrix, nonpositive mass or time step,
            or unsupported policy value.
    """

    if not isinstance(state, FSSHState):
        msg = f"state must be an FSSHState, got {type(state).__name__}"
        raise ValueError(msg)
    if not isinstance(rng, np.random.Generator):
        msg = f"rng must be a numpy.random.Generator, got {type(rng).__name__}"
        raise ValueError(msg)

    n_states = state.n_states
    e_prev = _as_real_f64_array(energies_prev_ha, "energies_prev_ha")
    e_curr = _as_real_f64_array(energies_curr_ha, "energies_curr_ha")
    if e_prev.shape != (n_states,):
        msg = f"energies_prev_ha must have shape ({n_states},), got {e_prev.shape}"
        raise ValueError(msg)
    if e_curr.shape != (n_states,):
        msg = f"energies_curr_ha must have shape ({n_states},), got {e_curr.shape}"
        raise ValueError(msg)

    t_curr = _validate_td_nac(td_nac_au, n_states, "td_nac_au")
    t_prev = (
        t_curr
        if td_nac_prev_au is None
        else _validate_td_nac(td_nac_prev_au, n_states, "td_nac_prev_au")
    )

    vel_in = _as_real_f64_array(velocities_au, "velocities_au", copy=True)
    if vel_in.ndim != 2 or vel_in.shape[0] < 1 or vel_in.shape[1] != 3:
        msg = f"velocities_au must have shape (n_atoms, 3), got {vel_in.shape}"
        raise ValueError(msg)
    n_atoms = int(vel_in.shape[0])

    masses = _as_real_f64_array(masses_au, "masses_au")
    if masses.shape != (n_atoms,) or bool(np.any(masses <= 0.0)):
        msg = (
            f"masses_au must have shape ({n_atoms},) with strictly positive "
            f"values, got shape {masses.shape}"
        )
        raise ValueError(msg)

    dt_val = _require_pos_float(dt_au, "dt_au")
    n_sub = _require_pos_int(substeps, "substeps")
    c_deco = _require_nonneg_float(decoherence_c_ha, "decoherence_c_ha")
    if not isinstance(frustrated_hop_policy, str) or frustrated_hop_policy not in (
        "keep",
        "reverse",
    ):
        msg = (
            "frustrated_hop_policy must be 'keep' or 'reverse', "
            f"got {frustrated_hop_policy!r}"
        )
        raise ValueError(msg)

    rescale_dir: np.ndarray | None = None
    if rescaling_direction is not None:
        rescale_dir = _as_real_f64_array(rescaling_direction, "rescaling_direction")
        if rescale_dir.shape != (n_atoms, 3):
            msg = (
                f"rescaling_direction must have shape {(n_atoms, 3)}, "
                f"got {rescale_dir.shape}"
            )
            raise ValueError(msg)

    f_act: np.ndarray | None = None
    f_tgt: np.ndarray | None = None
    if (forces_active_au is None) != (forces_target_au is None):
        msg = "forces_active_au and forces_target_au must either both be provided or both be None"
        raise ValueError(msg)
    if forces_active_au is not None and forces_target_au is not None:
        f_act = _as_real_f64_array(forces_active_au, "forces_active_au")
        f_tgt = _as_real_f64_array(forces_target_au, "forces_target_au")
        if f_act.shape != (n_atoms, 3) or f_tgt.shape != (n_atoms, 3):
            msg = (
                f"forces_active_au and forces_target_au must have shape {(n_atoms, 3)}, "
                f"got {f_act.shape} and {f_tgt.shape}"
            )
            raise ValueError(msg)

    active = state.active_state
    c_vec = np.array(state.amplitudes, dtype=np.complex128, copy=True)
    pop_active_init = float(abs(c_vec[active]) ** 2)

    sub_dt = dt_val / float(n_sub)
    flux_out = np.zeros(n_states, dtype=np.float64)

    for step_idx in range(n_sub):
        frac_mid = (step_idx + 0.5) / float(n_sub)
        e_mid = (1.0 - frac_mid) * e_prev + frac_mid * e_curr
        t_mid = (1.0 - frac_mid) * t_prev + frac_mid * t_curr

        # Anti-Hermitian generator M = -i diag(E_mid) - T_mid yields unitary expm.
        gen_half = (0.5 * sub_dt) * (-1j * np.diag(e_mid) - t_mid)
        u_half = scipy.linalg.expm(gen_half)

        c_mid = u_half @ c_vec
        c_next = u_half @ c_mid

        # Rate of population flow from active state k to state j:
        # d|c_k|^2/dt = -2 sum_{j != k} Re(c_k^* c_j T_{kj}), so outgoing flux
        # into j is +2 Re(c_k^* c_j T_{kj}) = -2 Re(c_j^* c_k T_{jk}).
        t_row = t_mid[active]
        r_start = 2.0 * np.real(np.conj(c_vec[active]) * c_vec * t_row)
        r_mid = 2.0 * np.real(np.conj(c_mid[active]) * c_mid * t_row)
        r_end = 2.0 * np.real(np.conj(c_next[active]) * c_next * t_row)
        flux_out += (sub_dt / 6.0) * (r_start + 4.0 * r_mid + r_end)
        c_vec = c_next

    # Renormalize strictly to guard against tiny accumulated rounding drift.
    c_norm = float(np.linalg.norm(c_vec))
    c_vec = c_vec / c_norm

    hop_probs = np.zeros(n_states, dtype=np.float64)
    if pop_active_init > _POP_ZERO_TOL and n_states > 1:
        raw_probs = np.maximum(0.0, flux_out / pop_active_init)
        raw_probs[active] = 0.0
        total_prob = float(np.sum(raw_probs))
        if total_prob > 1.0:
            raw_probs = raw_probs / total_prob
        hop_probs = np.ascontiguousarray(raw_probs, dtype=np.float64)

    e_kin_before = _kinetic_energy_au(vel_in, masses)
    total_energy_before = e_kin_before + float(e_curr[active])

    u_draw = float(rng.random())
    attempted_target: int | None = None
    cum_prob = 0.0
    for j in range(n_states):
        if j == active:
            continue
        p_j = float(hop_probs[j])
        if p_j <= 0.0:
            continue
        cum_prob += p_j
        if u_draw < cum_prob:
            attempted_target = j
            break

    vel_out = np.array(vel_in, dtype=np.float64, copy=True)
    next_active = active
    hopped = False
    frustrated = False

    if attempted_target is not None:
        delta_e = float(e_curr[attempted_target] - e_curr[active])
        n_vec = (
            masses[:, None] * vel_in
            if rescale_dir is None
            else rescale_dir
        )
        a_quad = 0.5 * float(np.sum((n_vec * n_vec) / masses[:, None]))
        b_quad = float(np.sum(vel_in * n_vec))

        if a_quad <= 0.0:
            if delta_e == 0.0:
                next_active = attempted_target
                hopped = True
            else:
                frustrated = True
        else:
            disc = b_quad * b_quad - 4.0 * a_quad * delta_e
            if disc < 0.0:
                frustrated = True
                if frustrated_hop_policy == "reverse":
                    do_reverse = True
                    if f_act is not None and f_tgt is not None:
                        proj_act = float(np.sum(f_act * n_vec))
                        proj_tgt = float(np.sum(f_tgt * n_vec))
                        do_reverse = (proj_act * proj_tgt) < 0.0
                    if do_reverse:
                        vel_out = vel_in - (b_quad / a_quad) * (n_vec / masses[:, None])
            else:
                sqrt_disc = math.sqrt(disc)
                if b_quad > 0.0:
                    gamma = (-2.0 * delta_e) / (b_quad + sqrt_disc)
                elif b_quad < 0.0:
                    gamma = (2.0 * delta_e) / (abs(b_quad) + sqrt_disc)
                else:
                    gamma = math.sqrt(max(0.0, -delta_e / a_quad))
                vel_out = vel_in + gamma * (n_vec / masses[:, None])
                next_active = attempted_target
                hopped = True

    e_kin_after = _kinetic_energy_au(vel_out, masses)
    total_energy_after = e_kin_after + float(e_curr[next_active])

    c_final = _apply_granucci_persico_decoherence(
        c_vec,
        next_active,
        e_curr,
        e_kin_after,
        dt_val,
        c_deco,
    )

    next_state = FSSHState(
        active_state=next_active,
        amplitudes=c_final,
        energies_ha=e_curr,
    )

    vel_out = np.ascontiguousarray(vel_out, dtype=np.float64)
    vel_out.setflags(write=False)
    hop_probs.setflags(write=False)

    return FSSHStepResult(
        next_state=next_state,
        velocities_au=vel_out,
        hopped=hopped,
        attempted_target_state=attempted_target,
        frustrated_hop=frustrated,
        hopping_probabilities=hop_probs,
        total_energy_before_ha=total_energy_before,
        total_energy_after_ha=total_energy_after,
    )
