"""Closed-shell RI-RHF self-consistent field solver in float64 and Metal FP32."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from mlx_atomistic.qc.scf_guess import SCFGuess

import mlx.core as mx
import numpy as np
import scipy.linalg

from mlx_atomistic._ozaki import GemmInfo
from mlx_atomistic._ozaki.policy import MAX_WORKSPACE, blas_provider
from mlx_atomistic.qc import _memory
from mlx_atomistic.qc._backend import (
    _half_transform_info,
    bounded_qc_allocator,
    ensure_ozaki_available,
    ozaki_effective_budget,
    qc_gemm,
)
from mlx_atomistic.qc._diis import PulayDIIS
from mlx_atomistic.qc._dispatch import (
    _density_exchange_block,
    _half_transform_block,
    plan_exchange,
)
from mlx_atomistic.qc._ump2_metal import (
    _gpu_coulomb_df,
    _gpu_gemm_fp32_nn,
    _gpu_gemm_fp32_nt,
    _gpu_syrk_df,
)
from mlx_atomistic.qc._validation import (
    _atomic_columns,
    _require_optional_eri_precision,
    _scf_overlap_mask,
    _validate_scf_guess,
    compute_core_hamiltonian_fingerprint,
    compute_electronic_embedding_fingerprint,
)
from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.integrals import RIIntegrals, _scf_eri_precision, build_ri_integrals
from mlx_atomistic.qc.molecule import MolecularSystem

RHFBackend = Literal["auto", "cpu", "ozaki", "mlx_fp32"]
RHFResolvedBackend = Literal["cpu", "ozaki", "mlx_fp32"]

_RHF_HOST_BUFFER_CAP_BYTES = 128 << 20
_RHF_GPU_FP32_SLAB_CAP_BYTES = 256 << 20
_RHF_GPU_FP32_RESIDENT_CAP_BYTES = 512 << 20

# A start density counts as one state if its occupations are 0 or 1 to this accuracy.
_START_OCCUPATION_TOL = 1e-6
# Electrons that change orbital between two states. A different state moves at least one.
_MOVED_ELECTRONS = 0.5


def _require_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be a nonnegative integer, got {value!r}"
        raise ValueError(msg)
    out = int(value)
    if out < 0:
        msg = f"{name} must be nonnegative, got {out}"
        raise ValueError(msg)
    return out


def _require_pos_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        msg = f"{name} must be a positive finite real number, got {value!r}"
        raise ValueError(msg)
    if isinstance(value, (complex, np.complexfloating)):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    out = float(value)
    if not np.isfinite(out) or out <= 0.0:
        msg = f"{name} must be positive and finite, got {out!r}"
        raise ValueError(msg)
    return out


@dataclass(frozen=True)
class RHFConfig:
    """Configuration for closed-shell RI-RHF SCF convergence and GEMM dispatch.

    Attributes:
        max_iterations: Maximum number of SCF iterations.
        energy_tol: Total-energy convergence threshold in Hartree.
        density_tol: RMS density-change convergence threshold.
        grad_tol: Max absolute orthogonalized commutator threshold.
        diis_space: Maximum number of Fock vectors retained by Pulay DIIS.
        diis_start: First iteration at which DIIS extrapolation is applied.
        lindep_ao: Overlap eigenvalue threshold for canonical orthogonalization.
        backend: Exchange and Fock backend. The default ``"auto"`` chooses
            ``"cpu"`` or ``"ozaki"`` using tolerance, block size, and available
            Metal memory. Explicit ``"cpu"`` uses float64 BLAS. Explicit
            ``"ozaki"`` uses exact float64 BLAS Coulomb and Ozaki-II exchange,
            rounding input rows to fit the requested modulus budget before
            computing each dot with a single binary64 rounding. Explicit
            ``"mlx_fp32"`` evaluates Coulomb and exchange on Metal GPU in exact
            IEEE-754 float32 with host float64 accumulation.
        ozaki_workspace_bytes: Metal workspace cap in bytes for Ozaki-II GEMMs.
        ozaki_target_prefix: CRT modulus prefix target, ``16`` or ``18``.
        ozaki_min_dim: Minimum matrix dimension for Ozaki-II dispatch.
        ozaki_min_ops: Minimum ``2*m*n*k`` flop count for Ozaki-II dispatch.
    """

    max_iterations: int = 100
    energy_tol: float = 1e-10
    density_tol: float = 1e-8
    grad_tol: float = 1e-8
    diis_space: int = 8
    diis_start: int = 1
    lindep_ao: float = 1e-10
    backend: RHFBackend = "auto"
    ozaki_workspace_bytes: int = MAX_WORKSPACE
    ozaki_target_prefix: Literal[16, 18] = 18
    ozaki_min_dim: int = 256
    ozaki_min_ops: int = 2**31

    def __post_init__(self) -> None:
        max_iter = _require_nonneg_int(self.max_iterations, "max_iterations")
        if max_iter < 1:
            msg = f"max_iterations must be at least 1, got {max_iter}"
            raise ValueError(msg)
        energy_tol = _require_pos_float(self.energy_tol, "energy_tol")
        density_tol = _require_pos_float(self.density_tol, "density_tol")
        grad_tol = _require_pos_float(self.grad_tol, "grad_tol")
        diis_space = _require_nonneg_int(self.diis_space, "diis_space")
        diis_start = _require_nonneg_int(self.diis_start, "diis_start")
        if isinstance(self.lindep_ao, bool) or not isinstance(
            self.lindep_ao, (int, float, np.number)
        ):
            msg = f"lindep_ao must be a nonnegative finite real number, got {self.lindep_ao!r}"
            raise ValueError(msg)
        if isinstance(self.lindep_ao, (complex, np.complexfloating)):
            msg = "lindep_ao must be real-valued"
            raise ValueError(msg)
        lindep_ao = float(self.lindep_ao)
        if not np.isfinite(lindep_ao) or lindep_ao < 0.0:
            msg = f"lindep_ao must be finite and nonnegative, got {lindep_ao!r}"
            raise ValueError(msg)
        if not isinstance(self.backend, str) or self.backend not in (
            "auto",
            "cpu",
            "ozaki",
            "mlx_fp32",
        ):
            msg = (
                "backend must be 'auto', 'cpu', 'ozaki', or 'mlx_fp32', "
                f"got {self.backend!r}"
            )
            raise ValueError(msg)
        if (
            isinstance(self.ozaki_target_prefix, bool)
            or not isinstance(self.ozaki_target_prefix, (int, np.integer))
            or self.ozaki_target_prefix not in (16, 18)
        ):
            msg = f"ozaki_target_prefix must be 16 or 18, got {self.ozaki_target_prefix!r}"
            raise ValueError(msg)
        workspace = _require_nonneg_int(self.ozaki_workspace_bytes, "ozaki_workspace_bytes")
        min_dim = _require_nonneg_int(self.ozaki_min_dim, "ozaki_min_dim")
        min_ops = _require_nonneg_int(self.ozaki_min_ops, "ozaki_min_ops")

        object.__setattr__(self, "max_iterations", max_iter)
        object.__setattr__(self, "energy_tol", energy_tol)
        object.__setattr__(self, "density_tol", density_tol)
        object.__setattr__(self, "grad_tol", grad_tol)
        object.__setattr__(self, "diis_space", diis_space)
        object.__setattr__(self, "diis_start", diis_start)
        object.__setattr__(self, "lindep_ao", lindep_ao)
        object.__setattr__(self, "ozaki_workspace_bytes", workspace)
        object.__setattr__(self, "ozaki_target_prefix", int(self.ozaki_target_prefix))
        object.__setattr__(self, "ozaki_min_dim", min_dim)
        object.__setattr__(self, "ozaki_min_ops", min_ops)


@dataclass(frozen=True)
class RHFResult:
    """Result container for a closed-shell RI-RHF SCF calculation.

    Attributes:
        converged: Whether all SCF convergence criteria were satisfied.
        iterations: Number of SCF iterations executed.
        total_energy: Total RHF energy including nuclear repulsion in Hartree.
        electronic_energy: Electronic RHF energy in Hartree.
        nuclear_repulsion_energy: Nuclear repulsion energy in Hartree.
        orbital_energies: MO eigenvalues of shape ``(n_mo,)``, with the occupied
            orbitals first. A converged state keeps its orbitals even if an
            occupied one lies above an empty one, as can happen for separated
            fragments. This raises a ``RuntimeWarning``. The state is
            stationary, but its stability is not tested.
        mo_coefficients: Canonical MO coefficient matrix ``(n_ao, n_mo)``.
        density_matrix: Closed-shell density matrix ``(n_ao, n_ao)`` with
            ``Tr(D S) == n_electrons``.
        overlap_matrix: AO overlap matrix ``(n_ao, n_ao)``.
        fock_matrix: Final unextrapolated AO Fock matrix ``(n_ao, n_ao)``.
        n_occ: Number of doubly occupied spatial orbitals.
        n_mo: Number of linearly independent molecular orbitals.
        backend_used: Resolved execution backend (``"cpu"``, ``"ozaki"``, or
            ``"mlx_fp32"``).
        gemm_info: Recorded GEMM routes from Fock builds, including BLAS
            fallbacks for exchange half-transforms on the Ozaki path.
        max_diis_error: Maximum absolute entry of the final orbital gradient.
        geometry_fingerprint: Optional SHA-256 fingerprint of the molecular
            geometry used for SCF.
        basis_fingerprint: Optional SHA-256 fingerprint of the orbital basis
            used for SCF.
        aux_basis_fingerprint: Optional SHA-256 fingerprint of the SCF
            auxiliary basis.
        geometry_basis_fingerprint: Optional SHA-256 fingerprint binding
            molecular geometry and orbital basis.
        electronic_embedding_fingerprint: Optional SHA-256 fingerprint
            capturing the electronic point-charge field independent of
            ``include_nuc_mm``.
        core_hamiltonian_fingerprint: Optional SHA-256 fingerprint binding the
            one-electron overlap, kinetic, and nuclear attraction matrices.
        eri_schwarz_tol: Optional applied Cauchy-Schwarz screening threshold
            propagated from the SCF `RIIntegrals` container.
        eri_precision: Effective three-center SCF integral precision, independent
            of the Fock backend. ``None`` means the precision is unknown.
        polarizable: Whether the Fock matrix includes induced-dipole response.
    """

    converged: bool
    iterations: int
    total_energy: float
    electronic_energy: float
    nuclear_repulsion_energy: float
    orbital_energies: np.ndarray
    mo_coefficients: np.ndarray
    density_matrix: np.ndarray
    overlap_matrix: np.ndarray
    fock_matrix: np.ndarray
    n_occ: int
    n_mo: int
    backend_used: RHFResolvedBackend
    gemm_info: tuple[GemmInfo, ...]
    max_diis_error: float
    geometry_fingerprint: str | None = None
    basis_fingerprint: str | None = None
    aux_basis_fingerprint: str | None = None
    geometry_basis_fingerprint: str | None = None
    electronic_embedding_fingerprint: str | None = None
    core_hamiltonian_fingerprint: str | None = None
    eri_schwarz_tol: float | None = None
    eri_precision: Literal["fp64", "fp32"] | None = None
    polarizable: bool = False

    def __post_init__(self) -> None:
        _require_optional_eri_precision(self.eri_precision)
        if not isinstance(self.polarizable, bool):
            raise ValueError("polarizable must be a bool")

    def __eq__(self, other: object) -> bool:
        """Compare arrays by value and retain all SCF provenance in equality."""
        if not isinstance(other, RHFResult):
            return NotImplemented
        for field in fields(self):
            left, right = getattr(self, field.name), getattr(other, field.name)
            if left is right:
                continue
            if isinstance(left, np.ndarray):
                if not np.array_equal(left, right):
                    return False
            elif left != right:
                return False
        return True


def _build_exchange_half(
    b_tensor: np.ndarray,
    c_occ: np.ndarray,
    *,
    p_blk: int,
    config: RHFConfig,
) -> tuple[np.ndarray, list[GemmInfo]]:
    n_aux, n_ao, _ = b_tensor.shape
    n_occ = c_occ.shape[1]
    # A standalone exchange build may receive an unresolved configuration.
    # Solver iterations already carry the plan selected before the SCF loop.
    if config.backend == "auto":
        backend, (limit,) = plan_exchange(config, n_ao, n_aux, (n_occ,))
        config = replace(config, backend=backend)
        p_blk = min(p_blk, limit)
    if config.backend not in ("cpu", "ozaki"):
        msg = f"_build_exchange_half requires backend 'cpu' or 'ozaki', got {config.backend!r}"
        raise ValueError(msg)
    gemm_backend: Literal["cpu", "ozaki"] = config.backend
    k_half = np.zeros((n_ao, n_ao), dtype=np.float64)
    infos: list[GemmInfo] = []
    c_occ_c = (
        np.ascontiguousarray(c_occ, dtype=np.float64)
        if gemm_backend == "ozaki"
        else c_occ
    )
    if gemm_backend == "ozaki":
        host = ensure_ozaki_available(workspace=config.ozaki_workspace_bytes)
        eff_budget = ozaki_effective_budget(
            config.ozaki_workspace_bytes,
            host.recommended_bytes,
        )
        ht_cap = max(
            1,
            _half_transform_block(
                n_ao,
                n_occ,
                n_aux,
                budget=eff_budget,
                prefix=config.ozaki_target_prefix,
                host_cap_bytes=_RHF_HOST_BUFFER_CAP_BYTES,
            ),
        )
    else:
        ht_cap = max(1, _RHF_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_ao))
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        if gemm_backend == "ozaki":
            if bp <= ht_cap:
                l_flat, info_ht = qc_gemm(
                    b_tensor[p0:p1].reshape(bp * n_ao, n_ao),
                    c_occ_c,
                    op_a="N",
                    op_b="N",
                    backend="ozaki",
                    workspace=config.ozaki_workspace_bytes,
                    target_prefix=config.ozaki_target_prefix,
                    min_dim=config.ozaki_min_dim,
                    min_ops=config.ozaki_min_ops,
                )
                infos.append(_half_transform_info(info_ht, "occupied"))
                l_pui = l_flat.reshape(bp, n_ao, n_occ)
                l_2d = np.ascontiguousarray(l_pui.transpose(1, 0, 2)).reshape(n_ao, bp * n_occ)
                del l_flat, l_pui
            else:
                l_pui = np.empty((bp, n_ao, n_occ), dtype=np.float64)
                for q0 in range(0, bp, ht_cap):
                    q1 = min(bp, q0 + ht_cap)
                    bq = q1 - q0
                    l_sub, info_ht = qc_gemm(
                        b_tensor[p0 + q0 : p0 + q1].reshape(bq * n_ao, n_ao),
                        c_occ_c,
                        op_a="N",
                        op_b="N",
                        backend="ozaki",
                        workspace=config.ozaki_workspace_bytes,
                        target_prefix=config.ozaki_target_prefix,
                        min_dim=config.ozaki_min_dim,
                        min_ops=config.ozaki_min_ops,
                    )
                    infos.append(_half_transform_info(info_ht, "occupied"))
                    l_pui[q0:q1] = l_sub.reshape(bq, n_ao, n_occ)
                    del l_sub
                l_2d = np.ascontiguousarray(l_pui.transpose(1, 0, 2)).reshape(n_ao, bp * n_occ)
                del l_pui
        else:
            l_pui = (b_tensor[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ).reshape(bp, n_ao, n_occ)
            l_2d = np.ascontiguousarray(l_pui.transpose(1, 0, 2)).reshape(n_ao, bp * n_occ)
            del l_pui
        k_blk, info = qc_gemm(
            l_2d,
            l_2d,
            op_a="N",
            op_b="T",
            backend=gemm_backend,
            workspace=config.ozaki_workspace_bytes,
            target_prefix=config.ozaki_target_prefix,
            min_dim=config.ozaki_min_dim,
            min_ops=config.ozaki_min_ops,
        )
        k_half += k_blk
        del l_2d, k_blk  # Release any exported MLX result before the next block.
        infos.append(info)
    return 0.5 * k_half + 0.5 * k_half.T, infos


def _build_exchange_half_from_density(
    b_tensor: np.ndarray,
    density: np.ndarray,
) -> np.ndarray:
    n_aux, n_ao, _ = b_tensor.shape
    p_blk = max(1, min(n_aux, _RHF_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_ao)))
    k_acc = np.zeros((n_ao, n_ao), dtype=np.float64)
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        b_blk = b_tensor[p0:p1]
        # Compute t[p] = D @ B[p] and contract sum_p B[p]^T @ t[p] via one DGEMM.
        t_blk = np.matmul(density, b_blk)
        k_acc += b_blk.reshape(bp * n_ao, n_ao).T @ t_blk.reshape(bp * n_ao, n_ao)
    return 0.25 * k_acc + 0.25 * k_acc.T


def _build_exchange_half_from_density_ozaki(
    b_tensor: np.ndarray,
    density: np.ndarray,
    *,
    config: RHFConfig,
) -> tuple[np.ndarray, list[GemmInfo]]:
    n_aux, n_ao, _ = b_tensor.shape
    if not np.any(density):
        return np.zeros((n_ao, n_ao), dtype=np.float64), []
    host = ensure_ozaki_available(workspace=config.ozaki_workspace_bytes)
    eff_budget = ozaki_effective_budget(
        config.ozaki_workspace_bytes,
        host.recommended_bytes,
    )
    p_blk = _density_exchange_block(
        n_ao,
        n_aux,
        budget=eff_budget,
        prefix=config.ozaki_target_prefix,
        host_cap_bytes=_RHF_HOST_BUFFER_CAP_BYTES,
    )
    if p_blk < 1:
        return (
            _build_exchange_half_from_density(b_tensor, density),
            [GemmInfo("blas", "exceeds ozaki workspace", blas=blas_provider())],
        )
    k_acc = np.zeros((n_ao, n_ao), dtype=np.float64)
    d_c = np.ascontiguousarray(density, dtype=np.float64)
    infos: list[GemmInfo] = []
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        b_2d = b_tensor[p0:p1].reshape(bp * n_ao, n_ao)
        t_2d, info1 = qc_gemm(
            b_2d,
            d_c,
            op_a="N",
            op_b="N",
            backend="ozaki",
            workspace=config.ozaki_workspace_bytes,
            target_prefix=config.ozaki_target_prefix,
            min_dim=config.ozaki_min_dim,
            min_ops=config.ozaki_min_ops,
        )
        infos.append(_half_transform_info(info1, "density"))
        w_2d = np.ascontiguousarray(
            t_2d.reshape(bp, n_ao, n_ao).transpose(0, 2, 1),
            dtype=np.float64,
        ).reshape(bp * n_ao, n_ao)
        del t_2d
        k_blk, info2 = qc_gemm(
            w_2d,
            b_2d,
            op_a="T",
            op_b="N",
            backend="ozaki",
            workspace=config.ozaki_workspace_bytes,
            target_prefix=config.ozaki_target_prefix,
            min_dim=config.ozaki_min_dim,
            min_ops=config.ozaki_min_ops,
        )
        infos.append(info2)
        k_acc += k_blk
        del w_2d, k_blk
    return 0.25 * k_acc + 0.25 * k_acc.T, infos


def _align_occupied_orbitals(
    c_new: np.ndarray,
    c_ref: np.ndarray,
    overlap: np.ndarray,
) -> np.ndarray:
    if c_new.shape[1] == 0:
        return c_new
    u_mat, _, vt_mat = scipy.linalg.svd(
        c_ref.T @ overlap @ c_new,
        full_matrices=False,
    )
    return np.ascontiguousarray(c_new @ (vt_mat.T @ u_mat.T), dtype=np.float64)


class _MetalFP32RHFFockBuilder:
    """Chunked exact-FP32 Metal Coulomb and exchange builder with host FP64 accumulation."""

    def __init__(self, b_tensor: np.ndarray, overlap: np.ndarray) -> None:
        self._b_tensor = b_tensor
        self._overlap = overlap
        self._n_aux, self._n_ao, _ = b_tensor.shape
        self._p_blk, resident = _memory.admit_fp32_fock(
            self._n_aux, self._n_ao,
            slab_cap=_RHF_GPU_FP32_SLAB_CAP_BYTES,
            resident_cap=_RHF_GPU_FP32_RESIDENT_CAP_BYTES,
        )
        self._b_gpu_full: mx.array | None = None
        self._b_full_bytes = 0
        self._b_full_reported = False
        if resident:
            with np.errstate(over="ignore", invalid="ignore"):
                arr = np.ascontiguousarray(b_tensor, dtype=np.float32)
            self._b_gpu_full = mx.array(arr, dtype=mx.float32)
            mx.eval(self._b_gpu_full)
            self._b_full_bytes = int(arr.nbytes)
        self._prev_density: np.ndarray | None = None
        self._anchor: dict[str, np.ndarray] | None = None
        self._anchor_stage = 0

    def close(self) -> None:
        self._b_gpu_full = None

    def _iter_slabs(self) -> Iterator[tuple[int, mx.array, int, bool]]:
        if self._b_gpu_full is not None:
            copy_bytes = 0 if self._b_full_reported else self._b_full_bytes
            self._b_full_reported = True
            if self._p_blk >= self._n_aux:
                yield self._n_aux, self._b_gpu_full, copy_bytes, False
                return
            for p0 in range(0, self._n_aux, self._p_blk):
                p1 = min(self._n_aux, p0 + self._p_blk)
                slab_copy = copy_bytes if p0 == 0 else 0
                yield p1 - p0, self._b_gpu_full[p0:p1], slab_copy, False
            return
        for p0 in range(0, self._n_aux, self._p_blk):
            p1 = min(self._n_aux, p0 + self._p_blk)
            bp = p1 - p0
            with np.errstate(over="ignore", invalid="ignore"):
                arr = np.ascontiguousarray(self._b_tensor[p0:p1], dtype=np.float32)
            yield bp, mx.array(arr, dtype=mx.float32), int(arr.nbytes), True

    @staticmethod
    def _upload_f32(arr: np.ndarray) -> tuple[mx.array, int]:
        with np.errstate(over="ignore", invalid="ignore"):
            raw = np.ascontiguousarray(arr, dtype=np.float32)
        return mx.array(raw, dtype=mx.float32), int(raw.nbytes)

    @staticmethod
    def _upload_df(arr: np.ndarray) -> tuple[mx.array, int]:
        with np.errstate(over="ignore", invalid="ignore"):
            raw = np.ascontiguousarray(arr, dtype=np.float64).ravel()
            hi = raw.astype(np.float32)
            lo = (raw - hi.astype(np.float64)).astype(np.float32)
            packed = np.ascontiguousarray(
                np.stack([hi, lo], axis=-1).reshape(-1),
                dtype=np.float32,
            )
        return mx.array(packed, dtype=mx.float32), int(packed.nbytes)

    def _build_j_k_full_gpu(
        self,
        density: np.ndarray,
        c_occ: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, list[GemmInfo]]:
        n_ao = self._n_ao
        coulomb = np.zeros((n_ao, n_ao), dtype=np.float64)
        k_half = np.zeros((n_ao, n_ao), dtype=np.float64)
        infos: list[GemmInfo] = []

        d_df, copy_in = self._upload_df(density)
        c_gpu: mx.array | None = None
        d_gpu: mx.array | None = None
        has_dens = c_occ is None and bool(np.any(density))
        n_occ = 0 if c_occ is None else int(c_occ.shape[1])

        if c_occ is not None and n_occ > 0:
            c_gpu, c_bytes = self._upload_f32(c_occ)
            copy_in += c_bytes
        elif has_dens:
            d_gpu, d_bytes = self._upload_f32(density)
            copy_in += d_bytes

        first_slab = True
        for bp, b_blk_gpu, slab_copy_bytes, owns_slab in self._iter_slabs():
            b_flat_gpu = mx.reshape(b_blk_gpu, (bp, n_ao * n_ao))
            j_blk, j_peak, j_out = _gpu_coulomb_df(b_flat_gpu, d_df, n_ao)
            coulomb += j_blk
            slab_peak = j_peak
            slab_copy = slab_copy_bytes + (copy_in if first_slab else 0) + j_out
            first_slab = False
            del b_flat_gpu

            b_2d = mx.reshape(b_blk_gpu, (bp * n_ao, n_ao))
            if c_gpu is not None:
                l_pui = mx.reshape(_gpu_gemm_fp32_nn(b_2d, c_gpu), (bp, n_ao, n_occ))
                l_2d = mx.reshape(mx.transpose(l_pui, (1, 0, 2)), (n_ao, bp * n_occ))
                k_blk, k_peak, k_out = _gpu_syrk_df(l_2d)
                k_half += k_blk
                slab_peak = max(
                    slab_peak,
                    int(b_blk_gpu.nbytes + l_pui.nbytes) + k_peak,
                )
                slab_copy += k_out
                del l_pui, l_2d
            elif d_gpu is not None:
                b_mat_dens = mx.reshape(
                    mx.transpose(b_blk_gpu, (1, 0, 2)),
                    (n_ao, bp * n_ao),
                )
                w_3d = mx.reshape(_gpu_gemm_fp32_nt(b_2d, d_gpu), (bp, n_ao, n_ao))
                w_mat = mx.reshape(mx.transpose(w_3d, (1, 0, 2)), (n_ao, bp * n_ao))
                k_full_blk = _gpu_gemm_fp32_nt(w_mat, b_mat_dens)
                mx.eval(k_full_blk)
                k_half += 0.5 * np.asarray(k_full_blk, dtype=np.float64)
                slab_peak = max(
                    slab_peak,
                    int(
                        b_blk_gpu.nbytes
                        + b_mat_dens.nbytes
                        + w_3d.nbytes
                        + w_mat.nbytes
                        + k_full_blk.nbytes
                    ),
                )
                slab_copy += int(k_full_blk.nbytes)
                del b_mat_dens, w_3d, w_mat, k_full_blk

            del b_2d
            if owns_slab:
                del b_blk_gpu
            infos.append(
                GemmInfo(
                    "gpu_fp32",
                    "mlx_fp32 metal",
                    tiles=1,
                    peak_bytes=slab_peak,
                    copy_bytes=slab_copy,
                )
            )

        del d_df, c_gpu, d_gpu
        return (
            0.5 * coulomb + 0.5 * coulomb.T,
            0.5 * k_half + 0.5 * k_half.T,
            infos,
        )

    def _build_j_k_delta_gpu(
        self,
        dd: np.ndarray,
        c_ref: np.ndarray,
        dc: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, list[GemmInfo]]:
        n_ao = self._n_ao
        dj = np.zeros((n_ao, n_ao), dtype=np.float64)
        dk = np.zeros((n_ao, n_ao), dtype=np.float64)
        infos: list[GemmInfo] = []

        dd_df, copy_in = self._upload_df(dd)
        n_occ = int(c_ref.shape[1])
        cr_gpu: mx.array | None = None
        dc_gpu: mx.array | None = None
        if n_occ > 0:
            cr_gpu, b1 = self._upload_f32(c_ref)
            dc_gpu, b2 = self._upload_f32(dc)
            copy_in += b1 + b2

        first_slab = True
        for bp, b_blk_gpu, slab_copy_bytes, owns_slab in self._iter_slabs():
            b_flat_gpu = mx.reshape(b_blk_gpu, (bp, n_ao * n_ao))
            dj_blk, j_peak, j_out = _gpu_coulomb_df(b_flat_gpu, dd_df, n_ao)
            dj += dj_blk
            slab_peak = j_peak
            slab_copy = slab_copy_bytes + (copy_in if first_slab else 0) + j_out
            first_slab = False
            del b_flat_gpu

            b_2d = mx.reshape(b_blk_gpu, (bp * n_ao, n_ao))
            if cr_gpu is not None and dc_gpu is not None:
                l_ref = mx.reshape(_gpu_gemm_fp32_nn(b_2d, cr_gpu), (bp, n_ao, n_occ))
                l_dc = mx.reshape(_gpu_gemm_fp32_nn(b_2d, dc_gpu), (bp, n_ao, n_occ))
                lr_2d = mx.reshape(mx.transpose(l_ref, (1, 0, 2)), (n_ao, bp * n_occ))
                ld_2d = mx.reshape(mx.transpose(l_dc, (1, 0, 2)), (n_ao, bp * n_occ))
                cross = _gpu_gemm_fp32_nt(lr_2d, ld_2d)
                quad = _gpu_gemm_fp32_nt(ld_2d, ld_2d)
                dk_blk = cross + mx.swapaxes(cross, 0, 1) + quad
                mx.eval(dk_blk)
                dk += np.asarray(dk_blk, dtype=np.float64)
                slab_peak = max(
                    slab_peak,
                    int(
                        b_blk_gpu.nbytes
                        + l_ref.nbytes
                        + l_dc.nbytes
                        + lr_2d.nbytes
                        + ld_2d.nbytes
                        + dk_blk.nbytes
                    ),
                )
                slab_copy += int(dk_blk.nbytes)
                del l_ref, l_dc, lr_2d, ld_2d, cross, quad, dk_blk

            del b_2d
            if owns_slab:
                del b_blk_gpu
            infos.append(
                GemmInfo(
                    "gpu_fp32",
                    "mlx_fp32 metal",
                    tiles=1,
                    peak_bytes=slab_peak,
                    copy_bytes=slab_copy,
                )
            )

        del dd_df, cr_gpu, dc_gpu
        return 0.5 * dj + 0.5 * dj.T, 0.5 * dk + 0.5 * dk.T, infos

    def build(
        self,
        h_core: np.ndarray,
        density: np.ndarray,
        c_occ: np.ndarray | None,
        e_nuc: float,
    ) -> tuple[np.ndarray, float, float, list[GemmInfo]]:
        n_ao = self._n_ao
        with np.errstate(over="ignore", invalid="ignore"):
            step_prev = (
                float(np.linalg.norm(density - self._prev_density)) / max(1, n_ao)
                if self._prev_density is not None
                else float("inf")
            )

            # Anchor the FP32 Fock build once SCF nears convergence so float32
            # rounding noise scales with the density step instead of stalling DIIS.
            use_anchor = False
            c_al = c_occ
            dd = density
            dc = c_occ
            if (
                self._anchor is not None
                and c_occ is not None
                and np.all(np.isfinite(density))
                and np.all(np.isfinite(c_occ))
            ):
                c_al = _align_occupied_orbitals(c_occ, self._anchor["c"], self._overlap)
                dc = c_al - self._anchor["c"]
                dd = density - self._anchor["d"]
                dist = max(
                    float(np.linalg.norm(dc)) / max(1, n_ao),
                    float(np.linalg.norm(dd)) / max(1, n_ao),
                )
                if np.isfinite(dist) and dist <= 0.05:
                    use_anchor = True
                else:
                    self._anchor = None
                    self._anchor_stage = 0

            if use_anchor:
                assert self._anchor is not None
                assert dc is not None and c_al is not None
                dj, dk, infos = self._build_j_k_delta_gpu(dd, self._anchor["c"], dc)
                coulomb = self._anchor["j"] + dj
                k_half = self._anchor["k"] + dk
                if (
                    self._anchor_stage == 1
                    and np.isfinite(step_prev)
                    and step_prev <= 1e-6
                    and np.all(np.isfinite(coulomb))
                    and np.all(np.isfinite(k_half))
                ):
                    self._anchor = {
                        "d": density.copy(),
                        "j": coulomb.copy(),
                        "c": c_al.copy(),
                        "k": k_half.copy(),
                    }
                    self._anchor_stage = 2
            else:
                coulomb, k_half, infos = self._build_j_k_full_gpu(density, c_occ)
                if (
                    c_occ is not None
                    and np.isfinite(step_prev)
                    and step_prev <= 1e-3
                    and np.all(np.isfinite(coulomb))
                    and np.all(np.isfinite(k_half))
                ):
                    self._anchor = {
                        "d": density.copy(),
                        "j": coulomb.copy(),
                        "c": c_occ.copy(),
                        "k": k_half.copy(),
                    }
                    self._anchor_stage = 1

            self._prev_density = density.copy()

            fock = np.ascontiguousarray(h_core + coulomb - k_half, dtype=np.float64)
            fock = 0.5 * fock + 0.5 * fock.T
            e_elec = 0.5 * float(np.sum(density * (h_core + fock)))
            e_tot = e_elec + e_nuc
        return fock, e_elec, e_tot, infos


def _diagonalize_fock(
    fock: np.ndarray,
    ortho: np.ndarray,
    n_occ: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    f_orth = ortho.T @ fock @ ortho
    f_orth = 0.5 * f_orth + 0.5 * f_orth.T
    eps, c_orth = scipy.linalg.eigh(f_orth, check_finite=False)
    mo_coeff = ortho @ c_orth
    c_occ = mo_coeff[:, :n_occ]
    density = 2.0 * (c_occ @ c_occ.T)
    density = 0.5 * density + 0.5 * density.T
    return eps, mo_coeff, c_occ, density


def _orbitals_of_final_state(
    name: str,
    fock: np.ndarray,
    ortho: np.ndarray,
    density: np.ndarray,
    converged_orbitals: np.ndarray | None,
    n_occ: int,
    config: RHFConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orbital energies, coefficients and density that belong to the final Fock matrix.

    The lowest orbitals of a converged Fock matrix can describe another state than the density
    that converged. Separated fragments can exchange a whole electron pair this way. The energy
    and the Fock matrix belong to the converged density, so that state is kept. Its orbitals are
    then rotated only within the occupied and within the virtual space.

    Args:
        name: Method name used in the warning.
        fock: Unextrapolated Fock matrix built from ``density``.
        ortho: Orthogonalizer of shape ``(n_ao, n_mo)``.
        density: Density of the last Fock build.
        converged_orbitals: Orbitals that define ``density``, occupied first. ``None`` selects
            the lowest orbitals, for a run that did not converge or an accepted start density.
        n_occ: Number of occupied orbitals.
        config: Thresholds of the run.
    """

    eps, mo_coeff, _, lowest = _diagonalize_fock(fock, ortho, n_occ)
    if (
        converged_orbitals is None
        or float(np.linalg.norm(lowest - density)) / density.shape[0] <= config.density_tol
    ):
        return eps, mo_coeff, lowest
    energies: list[np.ndarray] = []
    orbitals: list[np.ndarray] = []
    for space in (converged_orbitals[:, :n_occ], converged_orbitals[:, n_occ:]):
        if space.shape[1] > 0:
            f_space = space.T @ fock @ space
            values, rotation = scipy.linalg.eigh(
                0.5 * f_space + 0.5 * f_space.T, check_finite=False
            )
            energies.append(values)
            orbitals.append(space @ rotation)
    eps = np.concatenate(energies)
    if 0 < n_occ < eps.size and eps[n_occ - 1] > eps[n_occ] + config.grad_tol:
        msg = (
            f"{name} converged to a stationary state with an occupied orbital above an empty "
            "one, as can happen for separated fragments. Its stability is not tested, and a "
            "lower state may exist."
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=3)
    return eps, np.concatenate(orbitals, axis=1), density


def _stationary_start_moved(
    start: tuple[np.ndarray, ...],
    current: tuple[np.ndarray, ...],
    overlap: np.ndarray,
) -> float | None:
    """Return electrons moved from an idempotent ``start``, or ``None`` for a general guess."""

    moved = 0.0
    for p_start, p_current in zip(start, current, strict=True):
        ps_start = p_start @ overlap
        count = float(np.sum(p_current * overlap))
        for occupation_sum in (np.trace(ps_start), np.sum(ps_start * ps_start.T)):
            if abs(float(occupation_sum) - count) > _START_OCCUPATION_TOL:
                return None
        moved += count - float(np.sum(ps_start * (p_current @ overlap).T))
    return moved


def _warn_if_start_was_left(
    name: str,
    start: tuple[np.ndarray, ...],
    final: tuple[np.ndarray, ...],
    overlap: np.ndarray,
) -> None:
    """Warn if a stationary ``initial_density`` was replaced by another state.

    Both hold one density per spin with occupations of 0 or 1. A start with other occupations
    or electron counts, such as a zero matrix, is only a guess and gives no warning.
    """

    moved = _stationary_start_moved(start, final, overlap)
    if moved is not None and moved > _MOVED_ELECTRONS:
        msg = (
            f"{name} did not keep the stationary state given as initial_density, because one of "
            "its occupied orbitals lies above an empty one. It returns another state."
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=3)


def _validate_initial_density(initial_density: np.ndarray, n_ao: int) -> np.ndarray:
    if np.iscomplexobj(initial_density):
        msg = "initial_density must be real-valued"
        raise ValueError(msg)
    raw_density = np.asarray(initial_density)
    if raw_density.dtype == np.bool_ or not np.issubdtype(raw_density.dtype, np.number):
        msg = f"initial_density must contain real numeric values, got dtype {raw_density.dtype}"
        raise ValueError(msg)
    density = np.array(raw_density, dtype=np.float64, copy=True, order="C")
    if density.shape != (n_ao, n_ao):
        msg = f"initial_density must have shape {(n_ao, n_ao)}, got {density.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(density)):
        msg = "initial_density must contain only finite values"
        raise ValueError(msg)
    with np.errstate(over="ignore", invalid="ignore"):
        asym = float(np.max(np.abs(density - density.T)))
    if not np.isfinite(asym) or asym > 1e-10:
        msg = f"initial_density must be symmetric within 1.0e-10, got {asym:.3e}"
        raise ValueError(msg)
    return 0.5 * density + 0.5 * density.T


def run_rhf(
    integrals: RIIntegrals,
    *,
    config: RHFConfig | None = None,
    initial_density: np.ndarray | None = None,
    initial_guess: SCFGuess | None = None,
) -> RHFResult:
    """Run closed-shell resolution-of-the-identity RHF on CPU or Metal GPU.

    Args:
        integrals: Validated `RIIntegrals` container with an even electron count.
        config: Optional `RHFConfig`. Uses automatic dispatch when omitted.
        initial_guess: Guess from `project_scf_guess` or `minao_scf_guess` for
            these integrals. Mutually exclusive with `initial_density`.
        initial_density: Optional symmetric ``(n_ao, n_ao)`` initial density
            matrix. Uses the core Hamiltonian guess when omitted. A
            ``RuntimeWarning`` is raised if the run converges to another state
            than a stationary one given here.

    Returns:
        Converged energies, canonical orbitals, density matrix, unextrapolated
        Fock matrix, and GEMM routing metadata.

    Raises:
        ValueError: If the electron count is odd, the overlap matrix is not
            positive semidefinite, the orthogonal basis has fewer orbitals than
            ``n_occ``, or ``initial_density`` is invalid.
        RuntimeError: If ``backend="ozaki"`` or ``backend="mlx_fp32"`` is
            requested on an unsupported host.
    """

    cfg = RHFConfig() if config is None else config
    if integrals.n_electrons % 2 != 0:
        msg = f"closed-shell RI-RHF requires an even electron count, got {integrals.n_electrons}"
        raise ValueError(msg)
    n_occ = integrals.n_electrons // 2
    n_ao = integrals.n_ao
    n_aux = integrals.n_aux
    atomic_cols = _atomic_columns(initial_guess)
    _memory.admit_scf(
        integrals, channels=1, history=min(cfg.diis_space, cfg.max_iterations),
        exchange_columns=max((n_occ, *atomic_cols)) if initial_density is None else n_ao,
    )

    overlap = np.ascontiguousarray(0.5 * integrals.overlap + 0.5 * integrals.overlap.T)
    s_evals, s_evecs = scipy.linalg.eigh(overlap, check_finite=False)
    if (
        not np.all(np.isfinite(s_evals))
        or float(s_evals[0]) < -1e-10
        or float(s_evals[-1]) <= 0.0
    ):
        msg = (
            "overlap must be positive semidefinite with positive maximum eigenvalue, "
            f"got eigenvalue range [{float(s_evals[0]):.3e}, {float(s_evals[-1]):.3e}]"
        )
        raise ValueError(msg)
    keep = _scf_overlap_mask(s_evals, cfg.lindep_ao)
    n_mo = int(np.sum(keep))
    if n_mo < n_occ:
        msg = f"linearly independent orbital count ({n_mo}) is smaller than n_occ ({n_occ})"
        raise ValueError(msg)
    backend, p_blks = plan_exchange(
        cfg,
        n_ao,
        n_aux,
        (n_occ, *atomic_cols),
        extra_factors=integrals.b_tensor_mp2,
        has_initial_density=initial_density is not None,
    )
    automatic = cfg.backend == "auto"
    if automatic:
        cfg = replace(cfg, backend=backend)

    ortho = s_evecs[:, keep] * (1.0 / np.sqrt(s_evals[keep]))[None, :]
    h_raw = integrals.kinetic + integrals.nuclear
    h_core = 0.5 * h_raw + 0.5 * h_raw.T
    b_tensor = integrals.b_tensor
    b_flat = b_tensor.reshape(n_aux, n_ao * n_ao)
    e_nuc = integrals.nuclear_repulsion_energy

    c_occ: np.ndarray | None
    # All orbitals of the current density. c_occ is a view of the same array.
    mo_current: np.ndarray | None
    if initial_guess is not None:
        _validate_scf_guess(
            initial_guess, integrals, spin=0, lindep_ao=cfg.lindep_ao,
            channels=1, other_start=initial_density,
        )
        mo_current = None
        (density,), (c_occ,) = initial_guess._start(1)
        if not atomic_cols:
            initial_density = density
        # A sum of atomic densities is no state that the caller chose, so it
        # follows the rules of the default start below.
    elif initial_density is None:
        _, mo_current, c_occ, density = _diagonalize_fock(h_core, ortho, n_occ)
    else:
        mo_current = None
        density = _validate_initial_density(initial_density, n_ao)
        c_occ = None
    # A stationary initial_density of the caller that the SCF leaves. A guess may be left silently.
    start: np.ndarray | None = None

    diis = PulayDIIS(max_space=cfg.diis_space) if cfg.diis_space > 0 else None
    gemm_infos: list[GemmInfo] = []
    prev_e_tot: float | None = None
    prev_density: np.ndarray | None = None
    converged = False
    iterations = 0
    max_err = float("inf")
    fock = h_core
    e_elec = 0.0
    e_tot = e_nuc

    allocator_ctx = bounded_qc_allocator() if cfg.backend != "cpu" else nullcontext()
    stream_ctx = mx.stream(mx.gpu) if cfg.backend == "mlx_fp32" else nullcontext()
    with allocator_ctx, stream_ctx:
        fp32_builder = (
            _MetalFP32RHFFockBuilder(b_tensor, overlap)
            if cfg.backend == "mlx_fp32"
            else None
        )
        try:
            for it in range(1, cfg.max_iterations + 1):
                iterations = it
                if cfg.backend == "mlx_fp32":
                    assert fp32_builder is not None
                    fock, e_elec, e_tot, step_infos = fp32_builder.build(
                        h_core,
                        density,
                        c_occ,
                        e_nuc,
                    )
                    gemm_infos.extend(step_infos)
                else:
                    v_aux = b_flat @ density.ravel()
                    coulomb = (v_aux @ b_flat).reshape(n_ao, n_ao)
                    coulomb = 0.5 * coulomb + 0.5 * coulomb.T

                    if c_occ is not None:
                        k_half, step_infos = _build_exchange_half(
                            b_tensor,
                            c_occ,
                            # The factor of an atomic start has its own width.
                            p_blk=p_blks[-1 if it == 1 else 0],
                            config=cfg,
                        )
                        gemm_infos.extend(step_infos)
                    elif cfg.backend == "ozaki":
                        k_half, step_infos = _build_exchange_half_from_density_ozaki(
                            b_tensor,
                            density,
                            config=cfg,
                        )
                        gemm_infos.extend(step_infos)
                    else:
                        k_half = _build_exchange_half_from_density(b_tensor, density)

                    fock = h_core + coulomb - k_half
                    fock = 0.5 * fock + 0.5 * fock.T

                    e_elec = 0.5 * float(np.sum(density * (h_core + fock)))
                    e_tot = e_elec + e_nuc

                comm = fock @ density @ overlap - overlap @ density @ fock
                err_orth = ortho.T @ comm @ ortho
                max_err = float(np.max(np.abs(err_orth)))

                if it >= 2 and prev_e_tot is not None and prev_density is not None:
                    delta_e = abs(e_tot - prev_e_tot)
                    rms_d = float(np.linalg.norm(density - prev_density)) / n_ao
                    if (
                        delta_e <= cfg.energy_tol
                        and rms_d <= cfg.density_tol
                        and max_err <= cfg.grad_tol
                    ):
                        converged = True
                        break

                if it == cfg.max_iterations and not (initial_density is not None and it == 1):
                    break

                f_step = (
                    diis.update(fock, err_orth)
                    if diis is not None and it >= cfg.diis_start
                    else fock
                )
                _, mo_next, c_occ_next, density_next = _diagonalize_fock(f_step, ortho, n_occ)
                if initial_density is not None and it == 1:
                    rms_d1 = float(np.linalg.norm(density_next - density)) / n_ao
                    if max_err <= cfg.grad_tol and rms_d1 <= cfg.density_tol:
                        converged = True
                        break
                    if max_err <= cfg.grad_tol and initial_guess is None:
                        start = density

                prev_density = density
                density = density_next
                mo_current = mo_next
                c_occ = c_occ_next
                prev_e_tot = e_tot
        finally:
            if fp32_builder is not None:
                fp32_builder.close()

    # Keep e_elec and e_tot from the consistent (density, fock(density)) pair so
    # the returned energy stays variationally accurate to second order.
    eps, mo_coeff, density_final = _orbitals_of_final_state(
        "RI-RHF", fock, ortho, density, mo_current if converged else None, n_occ, cfg
    )
    if converged and start is not None:
        _warn_if_start_was_left("RI-RHF", (0.5 * start,) * 2, (0.5 * density_final,) * 2, overlap)
    geom_fp = getattr(integrals, "geometry_fingerprint", None)
    basis_fp = getattr(integrals, "basis_fingerprint", None)
    aux_fp = getattr(integrals, "aux_basis_fingerprint", None)
    geom_basis_fp = getattr(integrals, "geometry_basis_fingerprint", None)
    emb_fp = getattr(integrals, "electronic_embedding_fingerprint", None)
    if emb_fp is None:
        emb_fp = compute_electronic_embedding_fingerprint(
            getattr(integrals, "point_charges", None)
        )
    hcore_fp = getattr(integrals, "core_hamiltonian_fingerprint", None)
    if hcore_fp is None:
        hcore_fp = compute_core_hamiltonian_fingerprint(
            integrals.overlap,
            integrals.kinetic,
            integrals.nuclear,
        )
    eri_s_tol = getattr(integrals, "eri_schwarz_tol", None)
    return RHFResult(
        converged=converged,
        iterations=iterations,
        total_energy=e_tot,
        electronic_energy=e_elec,
        nuclear_repulsion_energy=e_nuc,
        orbital_energies=eps,
        mo_coefficients=mo_coeff,
        density_matrix=density_final,
        overlap_matrix=overlap.copy(),
        fock_matrix=fock,
        n_occ=n_occ,
        n_mo=n_mo,
        backend_used="cpu" if automatic and not gemm_infos else cfg.backend,
        gemm_info=tuple(gemm_infos),
        max_diis_error=max_err,
        geometry_fingerprint=geom_fp,
        basis_fingerprint=basis_fp,
        aux_basis_fingerprint=aux_fp,
        geometry_basis_fingerprint=geom_basis_fp,
        electronic_embedding_fingerprint=emb_fp,
        core_hamiltonian_fingerprint=hcore_fp,
        eri_schwarz_tol=eri_s_tol,
        eri_precision=_scf_eri_precision(integrals),
    )


def run_ri_rhf(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    aux_basis: str | BasisSet | None = None,
    config: RHFConfig | None = None,
    point_charges: PointChargeField | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float = 1e-12,
    eri_precision: Literal["fp64", "fp32"] = "fp64",
    eri_backend: Literal["auto", "cpu", "metal"] = "auto",
    initial_density: np.ndarray | None = None,
) -> RHFResult:
    """Build RI integrals and run closed-shell RI-RHF with optional MM embedding.

    Args:
        system: Closed-shell `MolecularSystem` in Bohr.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`. Defaults to
            the bundled ``jkfit`` pairing for ``basis`` when omitted.
        config: Optional `RHFConfig`. Uses automatic dispatch when omitted.
        point_charges: Optional classical `PointChargeField` for QM/MM
            electrostatic embedding.
        spherical: Optional spherical/Cartesian override when ``basis`` is a
            basis name string.
        lindep: Eigenvalue threshold for two-center RI metric factorization.
            Defaults to ``1e-12``.
        pair_screen_tol: Primitive-pair screening tolerance for three-center
            integrals. Defaults to ``1e-15``.
        schwarz_tol: Cauchy-Schwarz shell-triple screening threshold forwarded
            to `build_ri_integrals`. Defaults to ``1e-12``.
        eri_precision: Three-center ERI evaluation precision, ``"fp64"`` or
            ``"fp32"``. Defaults to ``"fp64"``.
        eri_backend: Execution backend for three-center ERIs and point-charge
            embedding integrals, ``"auto"``, ``"cpu"``, or ``"metal"``.
            Defaults to ``"auto"``. Follows `build_ri_integrals`: when
            ``eri_precision="fp32"`` and ``eri_backend="metal"``, three-center
            Metal ERIs require ``mx.default_device() == mx.gpu`` and fall back
            to float64 CPU otherwise, whereas point-charge embedding streams
            directly on ``mx.gpu`` and raises `RuntimeError` if Metal is
            unavailable.
        initial_density: Optional symmetric ``(n_ao, n_ao)`` initial density
            matrix.

    Returns:
        Frozen `RHFResult` containing converged energies, canonical orbitals,
        density matrix, and final unextrapolated Fock matrix.

    Raises:
        ValueError: If ``system`` is open-shell, any basis or embedding input
            is invalid, or SCF validation fails.
        RuntimeError: If a GPU backend is requested on an unsupported host.
    """

    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    if system.spin != 0 or system.n_electrons % 2 != 0:
        msg = (
            "closed-shell RI-RHF requires spin == 0 and an even electron count, "
            f"got spin={system.spin}, n_electrons={system.n_electrons}"
        )
        raise ValueError(msg)
    integrals = build_ri_integrals(
        system,
        basis,
        aux_basis=aux_basis,
        spherical=spherical,
        lindep=lindep,
        pair_screen_tol=pair_screen_tol,
        schwarz_tol=schwarz_tol,
        eri_precision=eri_precision,
        eri_backend=eri_backend,
        point_charges=point_charges,
    )
    return run_rhf(integrals, config=config, initial_density=initial_density)
