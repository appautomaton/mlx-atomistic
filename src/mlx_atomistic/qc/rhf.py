"""Closed-shell RI-RHF self-consistent field solver in float64."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.linalg

from mlx_atomistic._ozaki import GemmInfo
from mlx_atomistic._ozaki.policy import MAX_WORKSPACE, SLAB_K
from mlx_atomistic._ozaki.workspace import input_usage, tile_usage
from mlx_atomistic.qc._backend import (
    QCGemmBackend,
    bounded_qc_allocator,
    ensure_ozaki_available,
    qc_gemm,
)
from mlx_atomistic.qc._diis import PulayDIIS
from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.integrals import RIIntegrals, build_ri_integrals
from mlx_atomistic.qc.molecule import MolecularSystem

_RHF_HOST_BUFFER_CAP_BYTES = 128 << 20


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
        backend: GEMM backend for the exchange build, ``"cpu"`` or ``"ozaki"``.
            Ozaki-II can round input rows to fit the requested modulus budget
            before computing each dot with a single binary64 rounding.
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
    backend: QCGemmBackend = "cpu"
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
        if self.backend not in ("cpu", "ozaki"):
            msg = f"backend must be 'cpu' or 'ozaki', got {self.backend!r}"
            raise ValueError(msg)
        if self.ozaki_target_prefix not in (16, 18):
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
        orbital_energies: Canonical MO eigenvalues of shape ``(n_mo,)``.
        mo_coefficients: Canonical MO coefficient matrix ``(n_ao, n_mo)``.
        density_matrix: Closed-shell density matrix ``(n_ao, n_ao)`` with
            ``Tr(D S) == n_electrons``.
        overlap_matrix: AO overlap matrix ``(n_ao, n_ao)``.
        fock_matrix: Final unextrapolated AO Fock matrix ``(n_ao, n_ao)``.
        n_occ: Number of doubly occupied spatial orbitals.
        n_mo: Number of linearly independent molecular orbitals.
        backend_used: Requested GEMM backend (``"cpu"`` or ``"ozaki"``).
        gemm_info: Recorded GEMM routing metadata from the exchange builds.
        max_diis_error: Maximum absolute entry of the final orbital gradient.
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
    backend_used: QCGemmBackend
    gemm_info: tuple[GemmInfo, ...]
    max_diis_error: float


def _select_rhf_p_block(
    n_ao: int,
    n_occ: int,
    n_aux: int,
    *,
    backend: QCGemmBackend,
    workspace: int,
    target_prefix: Literal[16, 18],
    recommended_bytes: int | None,
) -> int:
    max_k_host = max(1, _RHF_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao))
    max_k = min(SLAB_K, max_k_host)
    upper = max(1, min(n_aux, max_k // max(1, n_occ)))
    if backend != "ozaki":
        return upper

    eff_budget = min(workspace, MAX_WORKSPACE)
    if recommended_bytes is not None:
        eff_budget = min(eff_budget, recommended_bytes // 10)

    def fits(p_blk: int) -> bool:
        k = p_blk * n_occ
        inp = input_usage(n_ao, n_ao, k, False, shared=True).peak_bytes
        tile = tile_usage(n_ao, n_ao, k, (target_prefix,)).peak_bytes
        return inp + tile <= eff_budget

    lo, hi = 1, upper
    best = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if fits(mid):
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _build_exchange_half(
    b_tensor: np.ndarray,
    c_occ: np.ndarray,
    *,
    p_blk: int,
    config: RHFConfig,
) -> tuple[np.ndarray, list[GemmInfo]]:
    n_aux, n_ao, _ = b_tensor.shape
    n_occ = c_occ.shape[1]
    k_half = np.zeros((n_ao, n_ao), dtype=np.float64)
    infos: list[GemmInfo] = []
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        l_pui = (b_tensor[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ).reshape(bp, n_ao, n_occ)
        l_2d = np.ascontiguousarray(l_pui.transpose(1, 0, 2)).reshape(n_ao, bp * n_occ)
        k_blk, info = qc_gemm(
            l_2d,
            l_2d,
            op_a="N",
            op_b="T",
            backend=config.backend,
            workspace=config.ozaki_workspace_bytes,
            target_prefix=config.ozaki_target_prefix,
            min_dim=config.ozaki_min_dim,
            min_ops=config.ozaki_min_ops,
        )
        k_half += k_blk
        del k_blk  # Release any exported MLX result before the next block.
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
) -> RHFResult:
    """Run closed-shell resolution-of-the-identity RHF in float64.

    Args:
        integrals: Validated `RIIntegrals` container with an even electron count.
        config: Optional `RHFConfig`. Uses default CPU settings when omitted.
        initial_density: Optional symmetric ``(n_ao, n_ao)`` initial density
            matrix. Uses the core Hamiltonian guess when omitted.

    Returns:
        Converged energies, canonical orbitals, density matrix,
            unextrapolated Fock matrix, and GEMM routing metadata.

    Raises:
        ValueError: If the electron count is odd, the overlap matrix is not
            positive semidefinite, the orthogonal basis has fewer orbitals than
            ``n_occ``, or ``initial_density`` is invalid.
        RuntimeError: If ``backend="ozaki"`` is requested on an unsupported host.
    """

    cfg = RHFConfig() if config is None else config
    if integrals.n_electrons % 2 != 0:
        msg = f"closed-shell RI-RHF requires an even electron count, got {integrals.n_electrons}"
        raise ValueError(msg)
    n_occ = integrals.n_electrons // 2
    n_ao = integrals.n_ao
    n_aux = integrals.n_aux

    host = (
        ensure_ozaki_available(workspace=cfg.ozaki_workspace_bytes)
        if cfg.backend == "ozaki"
        else None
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
    keep = s_evals > cfg.lindep_ao
    n_mo = int(np.sum(keep))
    if n_mo < n_occ:
        msg = f"linearly independent orbital count ({n_mo}) is smaller than n_occ ({n_occ})"
        raise ValueError(msg)
    ortho = s_evecs[:, keep] * (1.0 / np.sqrt(s_evals[keep]))[None, :]
    h_raw = integrals.kinetic + integrals.nuclear
    h_core = 0.5 * h_raw + 0.5 * h_raw.T
    b_tensor = integrals.b_tensor
    b_flat = b_tensor.reshape(n_aux, n_ao * n_ao)

    p_blk = _select_rhf_p_block(
        n_ao,
        n_occ,
        n_aux,
        backend=cfg.backend,
        workspace=cfg.ozaki_workspace_bytes,
        target_prefix=cfg.ozaki_target_prefix,
        recommended_bytes=None if host is None else host.recommended_bytes,
    )

    c_occ: np.ndarray | None
    if initial_density is None:
        _, _, c_occ, density = _diagonalize_fock(h_core, ortho, n_occ)
    else:
        density = _validate_initial_density(initial_density, n_ao)
        c_occ = None

    diis = PulayDIIS(max_space=cfg.diis_space) if cfg.diis_space > 0 else None
    gemm_infos: list[GemmInfo] = []
    prev_e_tot: float | None = None
    prev_density: np.ndarray | None = None
    converged = False
    iterations = 0
    max_err = float("inf")
    fock = h_core
    e_elec = 0.0
    e_tot = integrals.nuclear_repulsion_energy

    allocator_ctx = bounded_qc_allocator() if cfg.backend == "ozaki" else nullcontext()
    with allocator_ctx:
        for it in range(1, cfg.max_iterations + 1):
            iterations = it
            v_aux = b_flat @ density.ravel()
            coulomb = (v_aux @ b_flat).reshape(n_ao, n_ao)
            coulomb = 0.5 * coulomb + 0.5 * coulomb.T

            if c_occ is not None:
                k_half, step_infos = _build_exchange_half(
                    b_tensor,
                    c_occ,
                    p_blk=p_blk,
                    config=cfg,
                )
                gemm_infos.extend(step_infos)
            else:
                k_half = _build_exchange_half_from_density(b_tensor, density)

            fock = h_core + coulomb - k_half
            fock = 0.5 * fock + 0.5 * fock.T

            e_elec = 0.5 * float(np.sum(density * (h_core + fock)))
            e_tot = e_elec + integrals.nuclear_repulsion_energy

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
            _, _, c_occ_next, density_next = _diagonalize_fock(f_step, ortho, n_occ)
            if initial_density is not None and it == 1:
                rms_d1 = float(np.linalg.norm(density_next - density)) / n_ao
                if max_err <= cfg.grad_tol and rms_d1 <= cfg.density_tol:
                    converged = True
                    break

            prev_density = density
            density = density_next
            c_occ = c_occ_next
            prev_e_tot = e_tot

    # Keep e_elec and e_tot from the consistent (density, fock(density)) pair so
    # the returned energy stays variationally accurate to second order.
    eps, mo_coeff, _, density_final = _diagonalize_fock(fock, ortho, n_occ)
    return RHFResult(
        converged=converged,
        iterations=iterations,
        total_energy=e_tot,
        electronic_energy=e_elec,
        nuclear_repulsion_energy=integrals.nuclear_repulsion_energy,
        orbital_energies=eps,
        mo_coefficients=mo_coeff,
        density_matrix=density_final,
        overlap_matrix=overlap.copy(),
        fock_matrix=fock,
        n_occ=n_occ,
        n_mo=n_mo,
        backend_used=cfg.backend,
        gemm_info=tuple(gemm_infos),
        max_diis_error=max_err,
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
    initial_density: np.ndarray | None = None,
) -> RHFResult:
    """Build RI integrals and run closed-shell RI-RHF with optional MM embedding.

    Args:
        system: Closed-shell `MolecularSystem` in Bohr.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`. Defaults to
            the bundled ``jkfit`` pairing for ``basis`` when omitted.
        config: Optional `RHFConfig`. Uses default CPU settings when omitted.
        point_charges: Optional classical `PointChargeField` for QM/MM
            electrostatic embedding.
        spherical: Optional spherical/Cartesian override when ``basis`` is a
            basis name string.
        lindep: Eigenvalue threshold for two-center RI metric factorization.
            Defaults to ``1e-12``.
        pair_screen_tol: Primitive-pair screening tolerance for three-center
            integrals. Defaults to ``1e-15``.
        initial_density: Optional symmetric ``(n_ao, n_ao)`` initial density
            matrix.

    Returns:
        Frozen `RHFResult` containing converged energies, canonical orbitals,
        density matrix, and final unextrapolated Fock matrix.

    Raises:
        ValueError: If ``system`` is open-shell, any basis or embedding input
            is invalid, or SCF validation fails.
        RuntimeError: If ``config.backend="ozaki"`` is requested on an
            unsupported host.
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
        point_charges=point_charges,
    )
    return run_rhf(integrals, config=config, initial_density=initial_density)
