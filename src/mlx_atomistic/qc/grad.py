"""Analytical RI-RHF and RI-MP2 nuclear gradients and ForceTerm adapter."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import mlx.core as mx
import numpy as np
import scipy.linalg

from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.qc._gto_grad_kernels import (
    contract_1e_gradients,
    contract_eri_2c_gradient,
    contract_eri_3c_gradient,
    nuclear_repulsion_gradient,
)
from mlx_atomistic.qc._gto_kernels import (
    compute_eri_2c_matrix,
    compute_eri_3c_tensor,
    compute_kinetic_matrix,
    compute_nuclear_matrix,
    compute_overlap_matrix,
)
from mlx_atomistic.qc.basis import BasisSet, default_aux_basis, load_basis
from mlx_atomistic.qc.integrals import (
    RIIntegrals,
    _as_real_f64_contiguous,
    _check_matrix_finite_and_symmetric,
    _symmetrize_matrix,
    _validate_basis_matches_system,
    _validate_nonneg_real,
    _validate_one_electron_and_scalars,
)
from mlx_atomistic.qc.molecule import (
    _CHEMCORE_ORBITALS,
    BOHR_TO_ANGSTROM,
    MolecularSystem,
    _validate_real_numeric_positions,
)
from mlx_atomistic.qc.mp2 import RIMP2Config, _build_b_iap
from mlx_atomistic.qc.rhf import (
    RHFConfig,
    RHFResult,
    _build_exchange_half_from_density,
    _require_nonneg_int,
    _require_pos_float,
    run_rhf,
)

# CODATA 2018 / exact SI 2019 conversion constants matching mlx_atomistic.ase.
_HARTREE_TO_EV = 27.211386245988
_EV_TO_KJ_PER_MOL = 96.48533212331001
_HARTREE_TO_KJ_PER_MOL = _HARTREE_TO_EV * _EV_TO_KJ_PER_MOL

_GRAD_HOST_BUFFER_CAP_BYTES = 64 << 20
_DEFAULT_GRAD_RHF_CONFIG = RHFConfig(
    max_iterations=150,
    energy_tol=1e-12,
    density_tol=1e-10,
    grad_tol=1e-10,
)
_FROZEN_ACTIVE_GAP_TOL = 1e-12
_EIGH_GAP_TOL = 1e-14


def _require_finite_real_scalar(value: object, name: str) -> float:
    if isinstance(value, (complex, np.complexfloating)):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        msg = f"{name} must be a finite real number, got {value!r}"
        raise ValueError(msg)
    out = float(value)
    if not np.isfinite(out):
        msg = f"{name} must be finite, got {value!r}"
        raise ValueError(msg)
    return out


def _freeze_grad_array(arr: np.ndarray, n_atoms: int, name: str) -> np.ndarray:
    out = _as_real_f64_contiguous(arr, name, copy=True)
    if out.shape != (n_atoms, 3) or not np.all(np.isfinite(out)):
        msg = f"{name} must be a finite float64 array of shape {(n_atoms, 3)}, got {out.shape}"
        raise ValueError(msg)
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class RHFGradientResult:
    """Analytical nuclear gradient result for closed-shell RI-RHF.

    All gradient and force arrays are read-only float64 arrays in atomic units
    (Hartree/bohr).

    Attributes:
        gradient: Total analytical nuclear gradient ``dE/dR`` of shape
            ``(n_atoms, 3)`` in Hartree/bohr.
        forces: Analytical nuclear forces ``-dE/dR`` of shape ``(n_atoms, 3)``
            in Hartree/bohr.
        nuclear_gradient: Nuclear-nuclear repulsion gradient ``(n_atoms, 3)``.
        one_electron_gradient: Combined core-Hamiltonian and Pulay overlap
            gradient ``(n_atoms, 3)``.
        two_electron_gradient: Resolution-of-the-identity two-electron gradient
            ``(n_atoms, 3)``.
        total_energy: Total RI-RHF energy in Hartree.
    """

    gradient: np.ndarray
    forces: np.ndarray
    nuclear_gradient: np.ndarray
    one_electron_gradient: np.ndarray
    two_electron_gradient: np.ndarray
    total_energy: float

    def __post_init__(self) -> None:
        grad_raw = _as_real_f64_contiguous(self.gradient, "gradient", copy=True)
        if grad_raw.ndim != 2 or grad_raw.shape[1] != 3 or grad_raw.shape[0] < 1:
            msg = f"gradient must have shape (n_atoms, 3), got {grad_raw.shape}"
            raise ValueError(msg)
        n_atoms = grad_raw.shape[0]
        gradient = _freeze_grad_array(grad_raw, n_atoms, "gradient")
        forces = _freeze_grad_array(self.forces, n_atoms, "forces")
        nuc_grad = _freeze_grad_array(self.nuclear_gradient, n_atoms, "nuclear_gradient")
        one_grad = _freeze_grad_array(
            self.one_electron_gradient,
            n_atoms,
            "one_electron_gradient",
        )
        two_grad = _freeze_grad_array(
            self.two_electron_gradient,
            n_atoms,
            "two_electron_gradient",
        )
        e_tot = _require_finite_real_scalar(self.total_energy, "total_energy")

        object.__setattr__(self, "gradient", gradient)
        object.__setattr__(self, "forces", forces)
        object.__setattr__(self, "nuclear_gradient", nuc_grad)
        object.__setattr__(self, "one_electron_gradient", one_grad)
        object.__setattr__(self, "two_electron_gradient", two_grad)
        object.__setattr__(self, "total_energy", e_tot)

    def __eq__(self, other: object) -> bool:
        """Compare two `RHFGradientResult` instances by exact value equality."""

        if not isinstance(other, RHFGradientResult):
            return NotImplemented
        return (
            self.total_energy == other.total_energy
            and np.array_equal(self.gradient, other.gradient)
            and np.array_equal(self.forces, other.forces)
            and np.array_equal(self.nuclear_gradient, other.nuclear_gradient)
            and np.array_equal(self.one_electron_gradient, other.one_electron_gradient)
            and np.array_equal(self.two_electron_gradient, other.two_electron_gradient)
        )


@dataclass(frozen=True)
class RIMP2GradientConfig:
    """Configuration for the CPHF / Z-vector linear solver in RI-MP2 gradients.

    Attributes:
        cphf_tol: Convergence tolerance on the maximum absolute residual of the
            CPHF Z-vector equation. Defaults to ``1e-11``.
        cphf_max_iter: Maximum number of preconditioned conjugate gradient
            iterations. Defaults to ``100``.
    """

    cphf_tol: float = 1e-11
    cphf_max_iter: int = 100

    def __post_init__(self) -> None:
        tol = _require_pos_float(self.cphf_tol, "cphf_tol")
        max_iter = _require_nonneg_int(self.cphf_max_iter, "cphf_max_iter")
        if max_iter < 1:
            msg = f"cphf_max_iter must be at least 1, got {max_iter}"
            raise ValueError(msg)
        object.__setattr__(self, "cphf_tol", tol)
        object.__setattr__(self, "cphf_max_iter", max_iter)


@dataclass(frozen=True)
class RIMP2GradientResult:
    """Analytical nuclear gradient result for closed-shell RI-MP2.

    All gradient and force arrays are read-only float64 arrays in atomic units
    (Hartree/bohr).

    Attributes:
        gradient: Total analytical RI-MP2 nuclear gradient ``d(E_RHF + E_MP2)/dR``
            of shape ``(n_atoms, 3)`` in Hartree/bohr.
        forces: Total analytical nuclear forces ``-gradient`` of shape
            ``(n_atoms, 3)`` in Hartree/bohr.
        rhf_gradient: RI-RHF component of the nuclear gradient ``(n_atoms, 3)``.
        mp2_correlation_gradient: RI-MP2 correlation contribution
            ``gradient - rhf_gradient`` of shape ``(n_atoms, 3)``.
        total_energy: Total RI-MP2 energy ``rhf_energy + correlation_energy`` in
            Hartree.
        rhf_energy: Underlying RI-RHF total energy in Hartree.
        correlation_energy: RI-MP2 correlation energy in Hartree.
        n_frozen: Number of frozen core spatial orbitals.
        cphf_converged: Whether the CPHF Z-vector solver met ``cphf_tol``.
        cphf_iterations: Number of preconditioned CG iterations performed.
        cphf_residual: Final maximum absolute CPHF residual norm.
    """

    gradient: np.ndarray
    forces: np.ndarray
    rhf_gradient: np.ndarray
    mp2_correlation_gradient: np.ndarray
    total_energy: float
    rhf_energy: float
    correlation_energy: float
    n_frozen: int
    cphf_converged: bool
    cphf_iterations: int
    cphf_residual: float

    def __post_init__(self) -> None:
        grad_raw = _as_real_f64_contiguous(self.gradient, "gradient", copy=True)
        if grad_raw.ndim != 2 or grad_raw.shape[1] != 3 or grad_raw.shape[0] < 1:
            msg = f"gradient must have shape (n_atoms, 3), got {grad_raw.shape}"
            raise ValueError(msg)
        n_atoms = grad_raw.shape[0]
        gradient = _freeze_grad_array(grad_raw, n_atoms, "gradient")
        forces = _freeze_grad_array(self.forces, n_atoms, "forces")
        rhf_grad = _freeze_grad_array(self.rhf_gradient, n_atoms, "rhf_gradient")
        mp2_grad = _freeze_grad_array(
            self.mp2_correlation_gradient,
            n_atoms,
            "mp2_correlation_gradient",
        )
        e_tot = _require_finite_real_scalar(self.total_energy, "total_energy")
        e_rhf = _require_finite_real_scalar(self.rhf_energy, "rhf_energy")
        e_corr = _require_finite_real_scalar(self.correlation_energy, "correlation_energy")
        cphf_res = _require_finite_real_scalar(self.cphf_residual, "cphf_residual")
        n_frozen = _require_nonneg_int(self.n_frozen, "n_frozen")
        cphf_iter = _require_nonneg_int(self.cphf_iterations, "cphf_iterations")
        if not isinstance(self.cphf_converged, bool):
            msg = f"cphf_converged must be a bool, got {self.cphf_converged!r}"
            raise ValueError(msg)

        object.__setattr__(self, "gradient", gradient)
        object.__setattr__(self, "forces", forces)
        object.__setattr__(self, "rhf_gradient", rhf_grad)
        object.__setattr__(self, "mp2_correlation_gradient", mp2_grad)
        object.__setattr__(self, "total_energy", e_tot)
        object.__setattr__(self, "rhf_energy", e_rhf)
        object.__setattr__(self, "correlation_energy", e_corr)
        object.__setattr__(self, "n_frozen", n_frozen)
        object.__setattr__(self, "cphf_iterations", cphf_iter)
        object.__setattr__(self, "cphf_residual", cphf_res)

    def __eq__(self, other: object) -> bool:
        """Compare two `RIMP2GradientResult` instances by exact value equality."""

        if not isinstance(other, RIMP2GradientResult):
            return NotImplemented
        return (
            self.total_energy == other.total_energy
            and self.rhf_energy == other.rhf_energy
            and self.correlation_energy == other.correlation_energy
            and self.n_frozen == other.n_frozen
            and self.cphf_converged == other.cphf_converged
            and self.cphf_iterations == other.cphf_iterations
            and self.cphf_residual == other.cphf_residual
            and np.array_equal(self.gradient, other.gradient)
            and np.array_equal(self.forces, other.forces)
            and np.array_equal(self.rhf_gradient, other.rhf_gradient)
            and np.array_equal(self.mp2_correlation_gradient, other.mp2_correlation_gradient)
        )


@dataclass(frozen=True)
class _MetricFactor:
    """Factorization of two-center RI metric ``J`` matching `build_ri_b_tensor`."""

    mode: Literal["cholesky", "eigh"]
    n_aux: int
    n_eff: int
    chol: np.ndarray | None
    evals_keep: np.ndarray | None
    evecs_keep: np.ndarray | None
    evals_drop: np.ndarray | None
    evecs_drop: np.ndarray | None

    @property
    def has_dropped(self) -> bool:
        return self.evals_drop is not None and self.evals_drop.size > 0

    def apply_inv_sqrt(self, raw_2d: np.ndarray) -> np.ndarray:
        """Map raw ``(n_aux, m)`` integrals to RI factor ``B`` of shape ``(n_eff, m)``."""

        if self.mode == "cholesky":
            assert self.chol is not None
            return scipy.linalg.solve_triangular(
                self.chol,
                raw_2d,
                lower=True,
                check_finite=False,
            )
        assert self.evals_keep is not None and self.evecs_keep is not None
        inv_sqrt = 1.0 / np.sqrt(self.evals_keep)
        return (inv_sqrt[:, None] * self.evecs_keep.T) @ raw_2d

    def apply_inv_sqrt_t(self, b_2d: np.ndarray) -> np.ndarray:
        """Map ``B`` ``(n_eff, m)`` to inverse-metric coefficients ``J^+ raw`` ``(n_aux, m)``."""

        if self.mode == "cholesky":
            assert self.chol is not None
            return scipy.linalg.solve_triangular(
                self.chol,
                b_2d,
                lower=True,
                trans="T",
                check_finite=False,
            )
        assert self.evals_keep is not None and self.evecs_keep is not None
        inv_sqrt = 1.0 / np.sqrt(self.evals_keep)
        return self.evecs_keep @ (inv_sqrt[:, None] * b_2d)

    def dropped_2c_correction(
        self,
        v_raw: np.ndarray,
        w_raw: np.ndarray,
        *,
        coeff: float,
    ) -> np.ndarray:
        """Return exact projector-derivative correction to ``gamma_2c`` for dropped modes.

        For a bilinear energy contribution ``coeff * sum_r v_r^T J^+ w_r``,
        whose negative trace against ``dJ`` yields the metric derivative, this
        returns the symmetric correction matrix ``-coeff * (U_+ A U_0^T + U_0 A^T U_+^T)``.
        """

        if not self.has_dropped:
            return np.zeros((self.n_aux, self.n_aux), dtype=np.float64)
        assert (
            self.evals_keep is not None
            and self.evecs_keep is not None
            and self.evals_drop is not None
            and self.evecs_drop is not None
        )
        v2 = v_raw.reshape(self.n_aux, -1)
        w2 = w_raw.reshape(self.n_aux, -1)
        c_v = (self.evecs_keep.T @ v2) / self.evals_keep[:, None]
        q_w = self.evecs_drop.T @ w2
        if v_raw is w_raw:
            num = c_v @ q_w.T
        else:
            c_w = (self.evecs_keep.T @ w2) / self.evals_keep[:, None]
            q_v = self.evecs_drop.T @ v2
            num = 0.5 * (c_v @ q_w.T + c_w @ q_v.T)
        gap = self.evals_keep[:, None] - self.evals_drop[None, :]
        a_mat = np.where(gap > _EIGH_GAP_TOL, num / np.where(gap > _EIGH_GAP_TOL, gap, 1.0), 0.0)
        cross = self.evecs_keep @ a_mat @ self.evecs_drop.T
        return -coeff * (cross + cross.T)


def _factorize_metric_2c_eigh(j2c_sym: np.ndarray, *, lindep: float) -> _MetricFactor:
    """Factorize symmetric ``J_2c`` unconditionally via symmetric eigendecomposition."""

    n_aux = j2c_sym.shape[0]
    with np.errstate(over="ignore", invalid="ignore"):
        evals, evecs = scipy.linalg.eigh(j2c_sym, check_finite=False)
    if not np.all(np.isfinite(evals)):
        msg = "metric_2c eigendecomposition produced non-finite eigenvalues"
        raise ValueError(msg)
    keep = evals > lindep
    if not np.any(keep):
        msg = f"all metric_2c eigenvalues fall at or below lindep={lindep:.3e}"
        raise ValueError(msg)
    return _MetricFactor(
        mode="eigh",
        n_aux=n_aux,
        n_eff=int(np.sum(keep)),
        chol=None,
        evals_keep=evals[keep],
        evecs_keep=evecs[:, keep],
        evals_drop=evals[~keep],
        evecs_drop=evecs[:, ~keep],
    )


def _factorize_metric_2c(metric_2c: np.ndarray, *, lindep: float) -> _MetricFactor:
    """Factorize symmetric ``J_2c`` matching the Cholesky / eigh policy of `build_ri_b_tensor`."""

    j2c = _as_real_f64_contiguous(metric_2c, "metric_2c")
    _check_matrix_finite_and_symmetric(j2c, "metric_2c")
    j2c_sym = _symmetrize_matrix(j2c)
    n_aux = j2c_sym.shape[0]

    with np.errstate(over="ignore", invalid="ignore"):
        anorm = float(np.max(np.sum(np.abs(j2c_sym), axis=0)))
    use_eigh = (
        not np.isfinite(anorm)
        or anorm <= 0.0
        or bool(np.any(np.diag(j2c_sym) <= 0.0))
    )
    if not use_eigh:
        try:
            chol = scipy.linalg.cholesky(j2c_sym, lower=True, check_finite=False)
        except scipy.linalg.LinAlgError:
            use_eigh = True
        else:
            rcond, info = scipy.linalg.lapack.dpocon(chol, anorm, uplo="L")
            diag_chol = np.diag(chol)
            if (
                info != 0
                or not np.isfinite(rcond)
                or rcond <= 1e-13
                or (
                    lindep > 0.0
                    and (
                        rcond * anorm <= 10.0 * lindep
                        or bool(np.any(diag_chol <= np.sqrt(lindep)))
                    )
                )
            ):
                use_eigh = True
            else:
                return _MetricFactor(
                    mode="cholesky",
                    n_aux=n_aux,
                    n_eff=n_aux,
                    chol=chol,
                    evals_keep=None,
                    evecs_keep=None,
                    evals_drop=None,
                    evecs_drop=None,
                )

    return _factorize_metric_2c_eigh(j2c_sym, lindep=lindep)


def _build_b_from_factor(
    j2c_sym: np.ndarray,
    factor: _MetricFactor,
    eri_3c: np.ndarray,
    *,
    lindep: float,
) -> tuple[_MetricFactor, np.ndarray]:
    """Build ``B`` from ``factor`` and fall back to ``eigh`` if Cholesky solve overflows."""

    n_aux, n_ao, _ = eri_3c.shape
    eri_2d = eri_3c.reshape(n_aux, n_ao * n_ao)
    active_factor = factor
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        b_2d = active_factor.apply_inv_sqrt(eri_2d)
        if active_factor.mode == "cholesky" and not np.all(np.isfinite(b_2d)):
            active_factor = _factorize_metric_2c_eigh(j2c_sym, lindep=lindep)
            b_2d = active_factor.apply_inv_sqrt(eri_2d)
    b_tensor = np.ascontiguousarray(b_2d.reshape(-1, n_ao, n_ao), dtype=np.float64)
    if not np.all(np.isfinite(b_tensor)):
        msg = "RI metric factorization produced non-finite B tensor"
        raise ValueError(msg)
    for p0 in range(0, b_tensor.shape[0], 64):
        blk = b_tensor[p0 : p0 + 64]
        b_tensor[p0 : p0 + 64] = 0.5 * blk + 0.5 * blk.transpose(0, 2, 1)
    return active_factor, b_tensor


def _verify_or_align_b_gauge(
    b_tensor: np.ndarray,
    orb_basis: BasisSet,
    aux_basis: BasisSet,
    j2c_sym: np.ndarray,
    factor: _MetricFactor,
    *,
    lindep: float,
    screen_tol: float,
    name: str,
) -> _MetricFactor:
    """Verify caller-supplied ``B`` matches ``(orb_basis, aux_basis, factor)`` gauge."""

    if b_tensor.shape[0] != factor.n_eff:
        msg = (
            f"integrals.{name} auxiliary dimension ({b_tensor.shape[0]}) does not match "
            f"aux_basis effective dimension ({factor.n_eff})"
        )
        raise ValueError(msg)

    # Probe the first and last orbital shells (<= 2 shells) to verify exact auxiliary gauge.
    sh0 = orb_basis.shells[0]
    probe_shells = [sh0]
    idx_list = list(range(sh0.n_functions))
    if len(orb_basis.shells) > 1:
        sh_last = orb_basis.shells[-1]
        probe_shells.append(sh_last)
        idx_list.extend(range(orb_basis.n_ao - sh_last.n_functions, orb_basis.n_ao))
    probe_orb = BasisSet(
        name="gauge-probe",
        role="orbital",
        spherical=orb_basis.spherical,
        shells=tuple(probe_shells),
        n_ao=len(idx_list),
        max_l=max(sh.angular_momentum for sh in probe_shells),
    )
    e3_probe = compute_eri_3c_tensor(probe_orb, aux_basis, pair_screen_tol=screen_tol)
    e3_probe_2d = e3_probe.reshape(aux_basis.n_ao, -1)
    idx_arr = np.asarray(idx_list, dtype=np.intp)
    b_in_probe = b_tensor[:, idx_arr][:, :, idx_arr].reshape(b_tensor.shape[0], -1)

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        b_exp = factor.apply_inv_sqrt(e3_probe_2d)
    scale = max(1.0, float(np.max(np.abs(b_in_probe))))
    tol = 1e-7 * scale
    if np.all(np.isfinite(b_exp)) and float(np.max(np.abs(b_exp - b_in_probe))) <= tol:
        return factor

    if factor.mode == "cholesky":
        factor_eigh = _factorize_metric_2c_eigh(j2c_sym, lindep=lindep)
        if factor_eigh.n_eff == b_tensor.shape[0]:
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                b_eigh = factor_eigh.apply_inv_sqrt(e3_probe_2d)
            if np.all(np.isfinite(b_eigh)) and float(np.max(np.abs(b_eigh - b_in_probe))) <= tol:
                return factor_eigh

    msg = (
        f"integrals.{name} does not match the auxiliary basis, geometry, lindep, or "
        "Cholesky/eigh metric gauge expected by the analytical gradient solver"
    )
    raise ValueError(msg)


@dataclass(frozen=True)
class _DroppedAOSubspace:
    """Overlap eigenspace split for canonical-orthogonalization Pulay terms when ``n_mo < n_ao``."""

    u_drop: np.ndarray
    u_keep: np.ndarray
    safe_inv_gap: np.ndarray

    def rhf_delta_w(self, fock: np.ndarray, d_hf: np.ndarray) -> np.ndarray:
        proj = (self.u_drop.T @ (fock @ d_hf) @ self.u_keep) * self.safe_inv_gap
        cross = self.u_drop @ proj @ self.u_keep.T
        return -(cross + cross.T)

    def mp2_delta_w(
        self,
        fock: np.ndarray,
        p_rel_ao: np.ndarray,
        g_p_rel_ao: np.ndarray,
        d_hf: np.ndarray,
        x_ao_act: np.ndarray,
        c_act: np.ndarray,
        y_ao_vir: np.ndarray,
        c_vir: np.ndarray,
    ) -> np.ndarray:
        m_mp2 = (
            2.0 * (fock @ p_rel_ao)
            + 2.0 * (g_p_rel_ao @ d_hf)
            + (x_ao_act @ c_act.T)
            + (y_ao_vir @ c_vir.T)
        )
        proj = (self.u_drop.T @ m_mp2 @ self.u_keep) * (0.5 * self.safe_inv_gap)
        cross = self.u_drop @ proj @ self.u_keep.T
        return -(cross + cross.T)


def _build_dropped_ao_subspace(
    overlap: np.ndarray,
    c_mo: np.ndarray,
) -> _DroppedAOSubspace | None:
    """Return dropped-AO overlap subspace when ``n_mo < n_ao``, or ``None`` if full rank."""

    n_ao, n_mo = c_mo.shape
    if n_mo >= n_ao:
        return None
    s_sym = _symmetrize_matrix(overlap)
    s_evals, s_evecs = scipy.linalg.eigh(s_sym, check_finite=False)
    n_drop = n_ao - n_mo
    s_drop = s_evals[:n_drop]
    u_drop = s_evecs[:, :n_drop]
    s_keep = s_evals[n_drop:]
    u_keep = s_evecs[:, n_drop:]
    proj_err = float(np.max(np.abs(u_drop.T @ c_mo)))
    if not np.isfinite(proj_err) or proj_err > 1e-7:
        msg = (
            "rhf_result.mo_coefficients does not lie in the canonical orthogonalized "
            f"subspace of overlap (max |U_drop^T C| = {proj_err:.3e})"
        )
        raise ValueError(msg)
    gap = s_keep[None, :] - s_drop[:, None]
    safe_inv_gap = np.where(
        gap > _EIGH_GAP_TOL,
        1.0 / np.where(gap > _EIGH_GAP_TOL, gap, 1.0),
        0.0,
    )
    return _DroppedAOSubspace(u_drop=u_drop, u_keep=u_keep, safe_inv_gap=safe_inv_gap)


def _resolve_bases_for_gradient(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    aux_basis: str | BasisSet | None,
    aux_basis_mp2: str | BasisSet | None,
    spherical: bool | None,
) -> tuple[BasisSet, BasisSet, BasisSet | None]:
    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    if system.spin != 0 or system.n_electrons % 2 != 0:
        msg = (
            "closed-shell analytical gradients require spin == 0 and an even electron count, "
            f"got spin={system.spin}, n_electrons={system.n_electrons}"
        )
        raise ValueError(msg)
    if spherical is not None and not isinstance(spherical, bool):
        msg = f"spherical must be a bool or None, got {spherical!r}"
        raise ValueError(msg)

    if isinstance(basis, str):
        orb_basis = load_basis(system, basis, spherical=spherical)
    elif isinstance(basis, BasisSet):
        if spherical is not None and basis.spherical != spherical:
            msg = (
                f"spherical={spherical} conflicts with pre-built basis.spherical="
                f"{basis.spherical}"
            )
            raise ValueError(msg)
        _validate_basis_matches_system(system, basis, "basis")
        orb_basis = basis
    else:
        msg = f"basis must be a basis name string or BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)

    if aux_basis is None:
        try:
            aux_name = default_aux_basis(orb_basis.name, role="jkfit")
        except ValueError as exc:
            msg = (
                f"cannot determine default auxiliary basis for {orb_basis.name!r}, "
                "pass aux_basis explicitly"
            )
            raise ValueError(msg) from exc
        scf_aux = load_basis(system, aux_name)
    elif isinstance(aux_basis, str):
        scf_aux = load_basis(system, aux_basis)
    elif isinstance(aux_basis, BasisSet):
        _validate_basis_matches_system(system, aux_basis, "aux_basis")
        scf_aux = aux_basis
    else:
        msg = (
            "aux_basis must be a basis name string, BasisSet, or None, "
            f"got {type(aux_basis).__name__}"
        )
        raise ValueError(msg)

    mp2_aux: BasisSet | None
    if aux_basis_mp2 is None:
        mp2_aux = None
    elif isinstance(aux_basis_mp2, str):
        mp2_aux = load_basis(system, aux_basis_mp2)
    elif isinstance(aux_basis_mp2, BasisSet):
        _validate_basis_matches_system(system, aux_basis_mp2, "aux_basis_mp2")
        mp2_aux = aux_basis_mp2
    else:
        msg = (
            "aux_basis_mp2 must be a basis name string, BasisSet, or None, "
            f"got {type(aux_basis_mp2).__name__}"
        )
        raise ValueError(msg)

    return orb_basis, scf_aux, mp2_aux


def _validate_rhf_result_for_gradient(
    rhf_result: RHFResult,
    system: MolecularSystem,
    orb_basis: BasisSet,
    overlap_ref: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(rhf_result, RHFResult):
        msg = f"rhf_result must be an RHFResult, got {type(rhf_result).__name__}"
        raise ValueError(msg)
    if not isinstance(rhf_result.converged, bool) or not rhf_result.converged:
        msg = "analytical gradient requires a converged RHFResult"
        raise ValueError(msg)
    n_ao = orb_basis.n_ao
    n_occ = _require_nonneg_int(rhf_result.n_occ, "rhf_result.n_occ")
    n_mo = _require_nonneg_int(rhf_result.n_mo, "rhf_result.n_mo")
    if n_occ < 1 or n_occ > n_mo or n_mo > n_ao:
        msg = (
            f"invalid orbital counts in rhf_result: n_occ={n_occ}, n_mo={n_mo}, n_ao={n_ao}"
        )
        raise ValueError(msg)
    if 2 * n_occ != system.n_electrons:
        msg = (
            f"2 * rhf_result.n_occ ({2 * n_occ}) does not match "
            f"system.n_electrons ({system.n_electrons})"
        )
        raise ValueError(msg)

    _require_finite_real_scalar(rhf_result.total_energy, "rhf_result.total_energy")
    e_nuc_rhf = _require_finite_real_scalar(
        rhf_result.nuclear_repulsion_energy,
        "rhf_result.nuclear_repulsion_energy",
    )
    if abs(e_nuc_rhf - system.nuclear_repulsion_energy) > 1e-10:
        msg = (
            f"rhf_result.nuclear_repulsion_energy ({e_nuc_rhf:.12f}) does not match "
            f"system.nuclear_repulsion_energy ({system.nuclear_repulsion_energy:.12f})"
        )
        raise ValueError(msg)

    mo_coeff = _as_real_f64_contiguous(rhf_result.mo_coefficients, "rhf_result.mo_coefficients")
    eps_mo = _as_real_f64_contiguous(rhf_result.orbital_energies, "rhf_result.orbital_energies")
    ovlp_rhf = _as_real_f64_contiguous(rhf_result.overlap_matrix, "rhf_result.overlap_matrix")
    fock_rhf = _as_real_f64_contiguous(rhf_result.fock_matrix, "rhf_result.fock_matrix")

    if mo_coeff.shape != (n_ao, n_mo):
        msg = (
            f"rhf_result.mo_coefficients shape {mo_coeff.shape} "
            f"does not match (n_ao={n_ao}, n_mo={n_mo})"
        )
        raise ValueError(msg)
    if eps_mo.shape != (n_mo,):
        msg = (
            f"rhf_result.orbital_energies shape {eps_mo.shape} "
            f"does not match (n_mo={n_mo},)"
        )
        raise ValueError(msg)
    if ovlp_rhf.shape != (n_ao, n_ao) or fock_rhf.shape != (n_ao, n_ao):
        msg = (
            f"rhf_result overlap_matrix and fock_matrix must have shape {(n_ao, n_ao)}"
        )
        raise ValueError(msg)
    if not (np.all(np.isfinite(mo_coeff)) and np.all(np.isfinite(eps_mo))):
        msg = "rhf_result contains non-finite orbital values"
        raise ValueError(msg)
    _check_matrix_finite_and_symmetric(ovlp_rhf, "rhf_result.overlap_matrix")
    _check_matrix_finite_and_symmetric(fock_rhf, "rhf_result.fock_matrix")

    s_diff = float(np.max(np.abs(ovlp_rhf - overlap_ref)))
    if not np.isfinite(s_diff) or s_diff > 1e-10:
        msg = (
            f"rhf_result.overlap_matrix disagrees with system/basis overlap by {s_diff:.3e}"
        )
        raise ValueError(msg)
    ortho_err = float(np.max(np.abs(mo_coeff.T @ overlap_ref @ mo_coeff - np.eye(n_mo))))
    if not np.isfinite(ortho_err) or ortho_err > 1e-6:
        msg = f"rhf_result.mo_coefficients are not S-orthonormal (max error {ortho_err:.3e})"
        raise ValueError(msg)
    return mo_coeff, eps_mo, _symmetrize_matrix(fock_rhf)


def _ri_jk_response(b_tensor: np.ndarray, matrix_ao: np.ndarray) -> np.ndarray:
    """Compute ``G(M) = J(M) - K_half(M)`` in AO basis for any symmetric ``M``."""

    n_aux, n_ao, _ = b_tensor.shape
    m_sym = np.ascontiguousarray(0.5 * matrix_ao + 0.5 * matrix_ao.T, dtype=np.float64)
    b_flat = b_tensor.reshape(n_aux, n_ao * n_ao)
    v_aux = b_flat @ m_sym.ravel()
    j_ao = (v_aux @ b_flat).reshape(n_ao, n_ao)
    j_ao = 0.5 * j_ao + 0.5 * j_ao.T
    k_half = _build_exchange_half_from_density(b_tensor, m_sym)
    g_ao = j_ao - k_half
    return 0.5 * g_ao + 0.5 * g_ao.T


def _solve_cphf_zvector(
    b_scf: np.ndarray,
    c_occ: np.ndarray,
    c_vir: np.ndarray,
    eps_occ: np.ndarray,
    eps_vir: np.ndarray,
    lagrangian_vo: np.ndarray,
    *,
    tol: float,
    max_iter: int,
) -> tuple[np.ndarray, bool, int, float]:
    """Solve ``H_CPHF Z = -L`` via Jacobi-preconditioned conjugate gradient."""

    eps_diff = eps_vir[:, None] - eps_occ[None, :]
    if float(np.min(eps_diff)) <= _FROZEN_ACTIVE_GAP_TOL:
        msg = "CPHF Z-vector requires strictly positive virtual-occupied orbital energy gaps"
        raise ValueError(msg)
    rhs = -np.ascontiguousarray(lagrangian_vo, dtype=np.float64)
    rhs_norm = float(np.max(np.abs(rhs)))
    if rhs_norm <= tol:
        return np.zeros_like(rhs), True, 0, rhs_norm

    inv_diag = 1.0 / eps_diff

    def matvec(z_mat: np.ndarray) -> np.ndarray:
        half_m = c_vir @ z_mat @ c_occ.T
        m_ao = half_m + half_m.T
        g_ao = _ri_jk_response(b_scf, m_ao)
        return eps_diff * z_mat + 2.0 * (c_vir.T @ g_ao @ c_occ)

    x = inv_diag * rhs
    r = rhs - matvec(x)
    res_max = float(np.max(np.abs(r)))
    if res_max <= tol:
        return x, True, 1, res_max

    z_pre = inv_diag * r
    p = z_pre.copy()
    rz_old = float(np.sum(r * z_pre))
    if not np.isfinite(rz_old) or rz_old <= 0.0:
        return x, res_max <= tol, 1, res_max
    converged = False
    iters = 0
    res_true = res_max

    for it in range(1, max_iter + 1):
        iters = it
        ap = matvec(p)
        p_ap = float(np.sum(p * ap))
        if not np.isfinite(p_ap) or p_ap <= 0.0:
            msg = f"CPHF orbital Hessian is not positive definite (p^T H p = {p_ap:.3e})"
            raise ValueError(msg)
        alpha = rz_old / p_ap
        x = x + alpha * p
        r = r - alpha * ap
        res_max = float(np.max(np.abs(r)))
        if res_max <= tol:
            r_true = rhs - matvec(x)
            res_true = float(np.max(np.abs(r_true)))
            if res_true <= tol:
                converged = True
                break
            # Residual drifted below tolerance while true residual did not: reset and continue.
            r = r_true
            z_pre = inv_diag * r
            p = z_pre.copy()
            rz_old = float(np.sum(r * z_pre))
            if not np.isfinite(rz_old) or rz_old <= 0.0:
                break
            continue
        z_pre = inv_diag * r
        rz_new = float(np.sum(r * z_pre))
        if not np.isfinite(rz_new) or rz_new <= 0.0:
            break
        p = z_pre + (rz_new / rz_old) * p
        rz_old = rz_new

    if not converged:
        r_true = rhs - matvec(x)
        res_true = float(np.max(np.abs(r_true)))
        converged = res_true <= tol
    return x, converged, iters, res_true


def _build_rhf_2e_densities(
    b_scf: np.ndarray,
    factor_scf: _MetricFactor,
    c_occ: np.ndarray,
    d_hf: np.ndarray,
    *,
    eri_3c_scf_raw: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build RHF 3-center and 2-center auxiliary densities ``(gamma_3c, gamma_2c)``."""

    n_eff, n_ao, _ = b_scf.shape
    n_aux = factor_scf.n_aux
    n_occ = c_occ.shape[1]

    # Coulomb auxiliary vector: c_P = J^+ (P | D_hf).
    b_d = b_scf.reshape(n_eff, n_ao * n_ao) @ d_hf.ravel()
    c_hf = factor_scf.apply_inv_sqrt_t(b_d[:, None]).ravel()  # (n_aux,)

    # Occupied-occupied B_{Q, ij} and inverse-metric tilde_c_{P, ij} = J^+ (P | ij).
    b_pij = np.empty((n_eff, n_occ, n_occ), dtype=np.float64)
    p_blk = max(1, min(n_eff, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_occ)))
    for p0 in range(0, n_eff, p_blk):
        p1 = min(n_eff, p0 + p_blk)
        bp = p1 - p0
        tmp = (b_scf[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ).reshape(bp, n_ao, n_occ)
        b_pij[p0:p1] = np.einsum("ui,puj->pij", c_occ, tmp)
    tilde_c_2d = factor_scf.apply_inv_sqrt_t(b_pij.reshape(n_eff, n_occ * n_occ))
    tilde_c = tilde_c_2d.reshape(n_aux, n_occ, n_occ)

    # 3-center: gamma_3c[P, u, v] = c_hf[P] * D[u, v] - 2 * C_occ @ tilde_c[P] @ C_occ.T.
    gamma_3c = c_hf[:, None, None] * d_hf[None, :, :]
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        tc_c = (tilde_c[p0:p1].reshape(bp * n_occ, n_occ) @ c_occ.T).reshape(bp, n_occ, n_ao)
        exch_blk = np.einsum("ui,piv->puv", c_occ, tc_c)
        gamma_3c[p0:p1] -= exch_blk + exch_blk.transpose(0, 2, 1)

    # 2-center: gamma_2c[P, Q] = 0.5 * c_hf[P] * c_hf[Q] - sum_{ij} tilde_c[P,ij] tilde_c[Q,ij].
    gamma_2c = 0.5 * np.outer(c_hf, c_hf) - (tilde_c_2d @ tilde_c_2d.T)

    if factor_scf.has_dropped:
        assert eri_3c_scf_raw is not None
        e_d_raw = eri_3c_scf_raw.reshape(n_aux, n_ao * n_ao) @ d_hf.ravel()
        gamma_2c += factor_scf.dropped_2c_correction(e_d_raw, e_d_raw, coeff=0.5)
        e_ij_raw = np.empty((n_aux, n_occ, n_occ), dtype=np.float64)
        for p0 in range(0, n_aux, p_blk):
            p1 = min(n_aux, p0 + p_blk)
            bp = p1 - p0
            tmp = (eri_3c_scf_raw[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ).reshape(
                bp, n_ao, n_occ
            )
            e_ij_raw[p0:p1] = np.einsum("ui,puj->pij", c_occ, tmp)
        gamma_2c += factor_scf.dropped_2c_correction(e_ij_raw, e_ij_raw, coeff=-1.0)

    gamma_2c = 0.5 * gamma_2c + 0.5 * gamma_2c.T
    return gamma_3c, gamma_2c


def _build_mp2_separable_scf_densities(
    b_scf: np.ndarray,
    factor_scf: _MetricFactor,
    c_occ: np.ndarray,
    d_hf: np.ndarray,
    p_rel_ao: np.ndarray,
    *,
    eri_3c_scf_raw: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build separable RI-JK response densities on ``scf_aux`` for ``Tr(P_rel G^{(R)}(D_hf))``."""

    n_eff, n_ao, _ = b_scf.shape
    n_aux = factor_scf.n_aux
    n_occ = c_occ.shape[1]

    b_flat = b_scf.reshape(n_eff, n_ao * n_ao)
    c_hf = factor_scf.apply_inv_sqrt_t((b_flat @ d_hf.ravel())[:, None]).ravel()
    c_p2 = factor_scf.apply_inv_sqrt_t((b_flat @ p_rel_ao.ravel())[:, None]).ravel()

    # Half-transformed b_pum = B_p @ C_occ -> tilde_e_pum = J^+ (P | mu m).
    b_pum = np.empty((n_eff, n_ao, n_occ), dtype=np.float64)
    p_blk = max(1, min(n_eff, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_occ)))
    for p0 in range(0, n_eff, p_blk):
        p1 = min(n_eff, p0 + p_blk)
        bp = p1 - p0
        b_pum[p0:p1] = (b_scf[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ).reshape(bp, n_ao, n_occ)
    tilde_e = factor_scf.apply_inv_sqrt_t(b_pum.reshape(n_eff, n_ao * n_occ)).reshape(
        n_aux, n_ao, n_occ
    )

    # m_pum = P_rel @ tilde_e_p, shape (n_aux, n_ao, n_occ).
    m_pum = np.empty((n_aux, n_ao, n_occ), dtype=np.float64)
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        m_pum[p0:p1] = np.matmul(p_rel_ao, tilde_e[p0:p1])

    # 3-center: c_hf * P_rel + c_p2 * D_hf - (C_occ @ M_P^T + M_P @ C_occ^T).
    gamma_3c = c_hf[:, None, None] * p_rel_ao[None, :, :] + c_p2[:, None, None] * d_hf[None, :, :]
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        exch_blk = np.einsum("ui,pvi->puv", c_occ, m_pum[p0:p1])
        gamma_3c[p0:p1] -= exch_blk + exch_blk.transpose(0, 2, 1)

    # 2-center: 0.5 * (c_hf c_p2^T + c_p2 c_hf^T) - sum_{u,m} tilde_e[P,u,m] m_pum[Q,u,m].
    te_2d = tilde_e.reshape(n_aux, n_ao * n_occ)
    m_2d = m_pum.reshape(n_aux, n_ao * n_occ)
    exch_2c = te_2d @ m_2d.T
    gamma_2c = 0.5 * (np.outer(c_hf, c_p2) + np.outer(c_p2, c_hf)) - 0.5 * (
        exch_2c + exch_2c.T
    )

    if factor_scf.has_dropped:
        assert eri_3c_scf_raw is not None
        e_raw_flat = eri_3c_scf_raw.reshape(n_aux, n_ao * n_ao)
        e_d_raw = e_raw_flat @ d_hf.ravel()
        e_p_raw = e_raw_flat @ p_rel_ao.ravel()
        gamma_2c += factor_scf.dropped_2c_correction(e_d_raw, e_p_raw, coeff=1.0)
        e_pum_raw = np.empty((n_aux, n_ao, n_occ), dtype=np.float64)
        pe_pum_raw = np.empty((n_aux, n_ao, n_occ), dtype=np.float64)
        for p0 in range(0, n_aux, p_blk):
            p1 = min(n_aux, p0 + p_blk)
            bp = p1 - p0
            e_pum_raw[p0:p1] = (
                eri_3c_scf_raw[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ
            ).reshape(bp, n_ao, n_occ)
            pe_pum_raw[p0:p1] = np.matmul(p_rel_ao, e_pum_raw[p0:p1])
        gamma_2c += factor_scf.dropped_2c_correction(e_pum_raw, pe_pum_raw, coeff=-1.0)

    gamma_2c = 0.5 * gamma_2c + 0.5 * gamma_2c.T
    return gamma_3c, gamma_2c


def run_rhf_gradient(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    aux_basis: str | BasisSet | None = None,
    rhf_result: RHFResult | None = None,
    integrals: RIIntegrals | None = None,
    rhf_config: RHFConfig | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
) -> RHFGradientResult:
    """Compute the analytical float64 nuclear gradient for closed-shell RI-RHF.

    Args:
        system: Closed-shell `MolecularSystem` in Bohr.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`. Defaults to
            ``default_aux_basis(basis.name, role="jkfit")`` when omitted.
        rhf_result: Optional converged `RHFResult` computed with the matching
            basis and auxiliary basis. Runs RI-RHF tightly when omitted.
        integrals: Optional `RIIntegrals` matching ``system``, ``basis``, and
            ``aux_basis``. Built autonomously when omitted.
        rhf_config: Optional `RHFConfig` used when ``rhf_result`` is omitted.
            Defaults to tight convergence (``energy_tol=1e-12``,
            ``density_tol=1e-10``, ``grad_tol=1e-10``) so Pulay stationarity
            holds cleanly.
        spherical: Optional spherical/Cartesian override when ``basis`` is a
            basis name string.
        lindep: Eigenvalue threshold for two-center RI metric factorization.
            Defaults to ``1e-12``.
        pair_screen_tol: Primitive-pair screening tolerance for three-center
            integrals and derivatives. Defaults to ``1e-15``.

    Returns:
        Frozen `RHFGradientResult` with total gradient, forces, energy, and
        nuclear/1e/2e decomposition in atomic units (Hartree/bohr).

    Raises:
        ValueError: If inputs are invalid, ``system`` is open-shell,
            ``rhf_result`` is unconverged or mismatched, or SCF fails to
            converge.
    """

    lindep_val = _validate_nonneg_real(lindep, "lindep")
    screen_tol = _validate_nonneg_real(pair_screen_tol, "pair_screen_tol")
    if rhf_config is not None and not isinstance(rhf_config, RHFConfig):
        msg = f"rhf_config must be an RHFConfig or None, got {type(rhf_config).__name__}"
        raise ValueError(msg)

    orb_basis, scf_aux, _ = _resolve_bases_for_gradient(
        system,
        basis,
        aux_basis=aux_basis,
        aux_basis_mp2=None,
        spherical=spherical,
    )
    overlap_exact = compute_overlap_matrix(orb_basis)
    if integrals is not None:
        if not isinstance(integrals, RIIntegrals):
            msg = f"integrals must be an RIIntegrals or None, got {type(integrals).__name__}"
            raise ValueError(msg)
        if integrals.n_ao != orb_basis.n_ao or integrals.n_electrons != system.n_electrons:
            msg = "integrals dimensions do not match system and basis"
            raise ValueError(msg)
        if abs(integrals.nuclear_repulsion_energy - system.nuclear_repulsion_energy) > 1e-10:
            msg = "integrals.nuclear_repulsion_energy does not match system"
            raise ValueError(msg)
        ovlp_diff = float(np.max(np.abs(integrals.overlap - overlap_exact)))
        if not np.isfinite(ovlp_diff) or ovlp_diff > 1e-10:
            msg = f"integrals.overlap disagrees with system/basis overlap by {ovlp_diff:.3e}"
            raise ValueError(msg)

    j2c_scf = compute_eri_2c_matrix(scf_aux)
    j2c_scf_sym = _symmetrize_matrix(j2c_scf)
    factor_scf = _factorize_metric_2c(j2c_scf_sym, lindep=lindep_val)
    eri_3c_scf_raw: np.ndarray | None = None

    if integrals is None:
        eri_3c_scf_raw = compute_eri_3c_tensor(orb_basis, scf_aux, pair_screen_tol=screen_tol)
        factor_scf, b_scf = _build_b_from_factor(
            j2c_scf_sym,
            factor_scf,
            eri_3c_scf_raw,
            lindep=lindep_val,
        )
        if rhf_result is None:
            kinetic = compute_kinetic_matrix(orb_basis)
            nuclear = compute_nuclear_matrix(
                system.atomic_numbers, system.positions_bohr, orb_basis
            )
            ovlp, kin, nuc, e_nuc, n_elec = _validate_one_electron_and_scalars(
                overlap_exact,
                kinetic,
                nuclear,
                system.nuclear_repulsion_energy,
                system.n_electrons,
            )
            b_ro = b_scf.copy()
            b_ro.setflags(write=False)
            ints_local = object.__new__(RIIntegrals)
            object.__setattr__(ints_local, "overlap", ovlp)
            object.__setattr__(ints_local, "kinetic", kin)
            object.__setattr__(ints_local, "nuclear", nuc)
            object.__setattr__(ints_local, "b_tensor", b_ro)
            object.__setattr__(ints_local, "nuclear_repulsion_energy", e_nuc)
            object.__setattr__(ints_local, "n_electrons", n_elec)
            object.__setattr__(ints_local, "b_tensor_mp2", None)
            cfg = _DEFAULT_GRAD_RHF_CONFIG if rhf_config is None else rhf_config
            rhf = run_rhf(ints_local, config=cfg)
            if not rhf.converged:
                msg = (
                    f"RI-RHF failed to converge in {rhf.iterations} iterations "
                    f"(max_diis_error={rhf.max_diis_error:.3e})"
                )
                raise ValueError(msg)
        else:
            rhf = rhf_result
    else:
        factor_scf = _verify_or_align_b_gauge(
            integrals.b_tensor,
            orb_basis,
            scf_aux,
            j2c_scf_sym,
            factor_scf,
            lindep=lindep_val,
            screen_tol=screen_tol,
            name="b_tensor",
        )
        b_scf = integrals.b_tensor
        if factor_scf.has_dropped:
            eri_3c_scf_raw = compute_eri_3c_tensor(
                orb_basis, scf_aux, pair_screen_tol=screen_tol
            )
        if rhf_result is None:
            cfg = _DEFAULT_GRAD_RHF_CONFIG if rhf_config is None else rhf_config
            rhf = run_rhf(integrals, config=cfg)
            if not rhf.converged:
                msg = (
                    f"RI-RHF failed to converge in {rhf.iterations} iterations "
                    f"(max_diis_error={rhf.max_diis_error:.3e})"
                )
                raise ValueError(msg)
        else:
            rhf = rhf_result

    c_mo, eps_mo, fock_ao = _validate_rhf_result_for_gradient(
        rhf, system, orb_basis, overlap_exact
    )
    dropped_ao = _build_dropped_ao_subspace(overlap_exact, c_mo)

    n_occ = rhf.n_occ
    c_occ = np.ascontiguousarray(c_mo[:, :n_occ], dtype=np.float64)
    eps_occ = eps_mo[:n_occ]
    d_hf = 2.0 * (c_occ @ c_occ.T)
    d_hf = 0.5 * d_hf + 0.5 * d_hf.T
    w_hf = 2.0 * ((c_occ * eps_occ[None, :]) @ c_occ.T)
    w_hf = 0.5 * w_hf + 0.5 * w_hf.T
    if dropped_ao is not None:
        w_hf = w_hf + dropped_ao.rhf_delta_w(fock_ao, d_hf)
        w_hf = 0.5 * w_hf + 0.5 * w_hf.T

    gamma_3c, gamma_2c = _build_rhf_2e_densities(
        b_scf,
        factor_scf,
        c_occ,
        d_hf,
        eri_3c_scf_raw=eri_3c_scf_raw,
    )

    g_nuc = nuclear_repulsion_gradient(system)
    g_1e = contract_1e_gradients(system, orb_basis, d_hf, w_hf)
    g_2e = contract_eri_3c_gradient(
        orb_basis,
        scf_aux,
        gamma_3c,
        pair_screen_tol=screen_tol,
        n_atoms=system.n_atoms,
    ) - contract_eri_2c_gradient(scf_aux, gamma_2c, n_atoms=system.n_atoms)
    total_grad = g_nuc + g_1e + g_2e

    return RHFGradientResult(
        gradient=total_grad,
        forces=-total_grad,
        nuclear_gradient=g_nuc,
        one_electron_gradient=g_1e,
        two_electron_gradient=g_2e,
        total_energy=float(rhf.total_energy),
    )


def run_rimp2_gradient(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    aux_basis: str | BasisSet | None = None,
    aux_basis_mp2: str | BasisSet | None = None,
    rhf_result: RHFResult | None = None,
    integrals: RIIntegrals | None = None,
    rhf_config: RHFConfig | None = None,
    mp2_config: RIMP2Config | None = None,
    grad_config: RIMP2GradientConfig | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
) -> RIMP2GradientResult:
    """Compute the analytical float64 nuclear gradient for closed-shell RI-MP2.

    Supports all-electron and frozen-core correlations, single-auxiliary and
    split-auxiliary (``jkfit`` for SCF plus ``ri`` for MP2) basis pairs, and
    both spherical and Cartesian shells.

    Args:
        system: Closed-shell `MolecularSystem` in Bohr.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`. Defaults to
            ``default_aux_basis(basis.name, role="jkfit")`` when omitted.
        aux_basis_mp2: Optional MP2 auxiliary basis name or `BasisSet`. Reuses
            ``aux_basis`` when omitted or identical to ``aux_basis``.
        rhf_result: Optional converged `RHFResult`. Runs tight RI-RHF when
            omitted.
        integrals: Optional `RIIntegrals` matching the requested bases. Built
            autonomously when omitted.
        rhf_config: Optional `RHFConfig` used when ``rhf_result`` is omitted.
        mp2_config: Optional `RIMP2Config` supplying ``frozen_core`` or
            ``n_frozen``.
        grad_config: Optional `RIMP2GradientConfig` controlling the CPHF
            Z-vector tolerance and iteration limit.
        spherical: Optional spherical/Cartesian override when ``basis`` is a
            basis name string.
        lindep: Eigenvalue threshold for two-center RI metric factorization.
            Defaults to ``1e-12``.
        pair_screen_tol: Primitive-pair screening tolerance for three-center
            integrals and derivatives. Defaults to ``1e-15``.

    Returns:
        Frozen `RIMP2GradientResult` with total gradient, forces, RHF and MP2
        correlation gradient components, energies, and CPHF diagnostics.

    Raises:
        ValueError: If inputs are invalid, ``system`` is open-shell, frozen-core
            configuration is invalid, orbitals are degenerate across the
            frozen/active or HOMO/LUMO gap, or SCF fails to converge.
    """

    lindep_val = _validate_nonneg_real(lindep, "lindep")
    screen_tol = _validate_nonneg_real(pair_screen_tol, "pair_screen_tol")
    if rhf_config is not None and not isinstance(rhf_config, RHFConfig):
        msg = f"rhf_config must be an RHFConfig or None, got {type(rhf_config).__name__}"
        raise ValueError(msg)
    if mp2_config is not None and not isinstance(mp2_config, RIMP2Config):
        msg = f"mp2_config must be an RIMP2Config or None, got {type(mp2_config).__name__}"
        raise ValueError(msg)
    if grad_config is not None and not isinstance(grad_config, RIMP2GradientConfig):
        msg = (
            "grad_config must be an RIMP2GradientConfig or None, "
            f"got {type(grad_config).__name__}"
        )
        raise ValueError(msg)

    m_cfg = RIMP2Config() if mp2_config is None else mp2_config
    g_cfg = RIMP2GradientConfig() if grad_config is None else grad_config

    orb_basis, scf_aux, mp2_aux_opt = _resolve_bases_for_gradient(
        system,
        basis,
        aux_basis=aux_basis,
        aux_basis_mp2=aux_basis_mp2,
        spherical=spherical,
    )
    if integrals is not None and integrals.b_tensor_mp2 is not None and aux_basis_mp2 is None:
        msg = (
            "integrals contains a separate b_tensor_mp2 for split-aux MP2, "
            "pass matching aux_basis_mp2 explicitly"
        )
        raise ValueError(msg)
    split_aux = mp2_aux_opt is not None and mp2_aux_opt.shells != scf_aux.shells
    mp2_aux = mp2_aux_opt if split_aux and mp2_aux_opt is not None else scf_aux

    overlap_exact = compute_overlap_matrix(orb_basis)
    if integrals is not None:
        if not isinstance(integrals, RIIntegrals):
            msg = f"integrals must be an RIIntegrals or None, got {type(integrals).__name__}"
            raise ValueError(msg)
        if integrals.n_ao != orb_basis.n_ao or integrals.n_electrons != system.n_electrons:
            msg = "integrals dimensions do not match system and basis"
            raise ValueError(msg)
        if abs(integrals.nuclear_repulsion_energy - system.nuclear_repulsion_energy) > 1e-10:
            msg = "integrals.nuclear_repulsion_energy does not match system"
            raise ValueError(msg)
        ovlp_diff = float(np.max(np.abs(integrals.overlap - overlap_exact)))
        if not np.isfinite(ovlp_diff) or ovlp_diff > 1e-10:
            msg = f"integrals.overlap disagrees with system/basis overlap by {ovlp_diff:.3e}"
            raise ValueError(msg)

    # Factorize SCF aux metric and build B_scf.
    j2c_scf = compute_eri_2c_matrix(scf_aux)
    j2c_scf_sym = _symmetrize_matrix(j2c_scf)
    factor_scf = _factorize_metric_2c(j2c_scf_sym, lindep=lindep_val)
    eri_3c_scf_raw: np.ndarray | None = None

    if integrals is None:
        eri_3c_scf_raw = compute_eri_3c_tensor(orb_basis, scf_aux, pair_screen_tol=screen_tol)
        factor_scf, b_scf = _build_b_from_factor(
            j2c_scf_sym,
            factor_scf,
            eri_3c_scf_raw,
            lindep=lindep_val,
        )
        if rhf_result is None:
            kinetic = compute_kinetic_matrix(orb_basis)
            nuclear = compute_nuclear_matrix(
                system.atomic_numbers, system.positions_bohr, orb_basis
            )
            ovlp, kin, nuc, e_nuc, n_elec = _validate_one_electron_and_scalars(
                overlap_exact,
                kinetic,
                nuclear,
                system.nuclear_repulsion_energy,
                system.n_electrons,
            )
            b_ro = b_scf.copy()
            b_ro.setflags(write=False)
            ints_local = object.__new__(RIIntegrals)
            object.__setattr__(ints_local, "overlap", ovlp)
            object.__setattr__(ints_local, "kinetic", kin)
            object.__setattr__(ints_local, "nuclear", nuc)
            object.__setattr__(ints_local, "b_tensor", b_ro)
            object.__setattr__(ints_local, "nuclear_repulsion_energy", e_nuc)
            object.__setattr__(ints_local, "n_electrons", n_elec)
            object.__setattr__(ints_local, "b_tensor_mp2", None)
            cfg = _DEFAULT_GRAD_RHF_CONFIG if rhf_config is None else rhf_config
            rhf = run_rhf(ints_local, config=cfg)
            if not rhf.converged:
                msg = (
                    f"RI-RHF failed to converge in {rhf.iterations} iterations "
                    f"(max_diis_error={rhf.max_diis_error:.3e})"
                )
                raise ValueError(msg)
        else:
            rhf = rhf_result
    else:
        factor_scf = _verify_or_align_b_gauge(
            integrals.b_tensor,
            orb_basis,
            scf_aux,
            j2c_scf_sym,
            factor_scf,
            lindep=lindep_val,
            screen_tol=screen_tol,
            name="b_tensor",
        )
        b_scf = integrals.b_tensor
        if factor_scf.has_dropped:
            eri_3c_scf_raw = compute_eri_3c_tensor(
                orb_basis, scf_aux, pair_screen_tol=screen_tol
            )
        if rhf_result is None:
            cfg = _DEFAULT_GRAD_RHF_CONFIG if rhf_config is None else rhf_config
            rhf = run_rhf(integrals, config=cfg)
            if not rhf.converged:
                msg = (
                    f"RI-RHF failed to converge in {rhf.iterations} iterations "
                    f"(max_diis_error={rhf.max_diis_error:.3e})"
                )
                raise ValueError(msg)
        else:
            rhf = rhf_result

    c_mo, eps_mo, fock_ao = _validate_rhf_result_for_gradient(
        rhf, system, orb_basis, overlap_exact
    )
    dropped_ao = _build_dropped_ao_subspace(overlap_exact, c_mo)

    # Resolve frozen core orbital count.
    n_occ = rhf.n_occ
    n_mo = rhf.n_mo
    n_ao = orb_basis.n_ao
    if m_cfg.frozen_core:
        n_frozen = sum(_CHEMCORE_ORBITALS[z] for z in system.atomic_numbers)
    else:
        n_frozen = m_cfg.n_frozen
    if n_frozen < 0 or n_frozen > n_occ:
        msg = f"n_frozen ({n_frozen}) must lie in [0, rhf.n_occ ({n_occ})]"
        raise ValueError(msg)
    n_occ_act = n_occ - n_frozen
    n_virt = n_mo - n_occ

    # Build RHF gradient component first.
    c_occ = c_mo[:, :n_occ]
    eps_occ = eps_mo[:n_occ]
    d_hf = 2.0 * (c_occ @ c_occ.T)
    d_hf = 0.5 * d_hf + 0.5 * d_hf.T
    w_hf = 2.0 * ((c_occ * eps_occ[None, :]) @ c_occ.T)
    w_hf = 0.5 * w_hf + 0.5 * w_hf.T
    if dropped_ao is not None:
        w_hf = w_hf + dropped_ao.rhf_delta_w(fock_ao, d_hf)
        w_hf = 0.5 * w_hf + 0.5 * w_hf.T

    gamma_3c_rhf, gamma_2c_rhf = _build_rhf_2e_densities(
        b_scf,
        factor_scf,
        c_occ,
        d_hf,
        eri_3c_scf_raw=eri_3c_scf_raw,
    )
    g_nuc = nuclear_repulsion_gradient(system)
    g_1e_rhf = contract_1e_gradients(system, orb_basis, d_hf, w_hf)
    g_2e_rhf = contract_eri_3c_gradient(
        orb_basis,
        scf_aux,
        gamma_3c_rhf,
        pair_screen_tol=screen_tol,
        n_atoms=system.n_atoms,
    ) - contract_eri_2c_gradient(scf_aux, gamma_2c_rhf, n_atoms=system.n_atoms)
    del gamma_3c_rhf, gamma_2c_rhf
    rhf_grad = g_nuc + g_1e_rhf + g_2e_rhf

    if n_occ_act == 0 or n_virt == 0:
        zero_corr = np.zeros((system.n_atoms, 3), dtype=np.float64)
        return RIMP2GradientResult(
            gradient=rhf_grad,
            forces=-rhf_grad,
            rhf_gradient=rhf_grad,
            mp2_correlation_gradient=zero_corr,
            total_energy=float(rhf.total_energy),
            rhf_energy=float(rhf.total_energy),
            correlation_energy=0.0,
            n_frozen=n_frozen,
            cphf_converged=True,
            cphf_iterations=0,
            cphf_residual=0.0,
        )

    eps_frz = eps_mo[:n_frozen]
    eps_act = eps_mo[n_frozen:n_occ]
    eps_vir = eps_mo[n_occ:n_mo]
    if float(np.min(eps_vir)) - float(np.max(eps_occ)) <= _FROZEN_ACTIVE_GAP_TOL:
        msg = "RI-MP2 gradient requires strictly positive virtual-occupied energy denominators"
        raise ValueError(msg)
    if n_frozen > 0:
        min_fa_gap = float(np.min(np.abs(eps_act[None, :] - eps_frz[:, None])))
        if min_fa_gap < _FROZEN_ACTIVE_GAP_TOL:
            msg = (
                "frozen and active occupied orbitals are nearly degenerate "
                f"(min |eps_act - eps_frz| = {min_fa_gap:.3e} Ha)"
            )
            raise ValueError(msg)

    # Factorize MP2 auxiliary metric and obtain B_mp2.
    if split_aux:
        j2c_mp2 = compute_eri_2c_matrix(mp2_aux)
        j2c_mp2_sym = _symmetrize_matrix(j2c_mp2)
        factor_mp2 = _factorize_metric_2c(j2c_mp2_sym, lindep=lindep_val)
        eri_3c_mp2_raw: np.ndarray | None = None
        if integrals is not None and integrals.b_tensor_mp2 is not None:
            factor_mp2 = _verify_or_align_b_gauge(
                integrals.b_tensor_mp2,
                orb_basis,
                mp2_aux,
                j2c_mp2_sym,
                factor_mp2,
                lindep=lindep_val,
                screen_tol=screen_tol,
                name="b_tensor_mp2",
            )
            b_mp2 = integrals.b_tensor_mp2
            if factor_mp2.has_dropped:
                eri_3c_mp2_raw = compute_eri_3c_tensor(
                    orb_basis, mp2_aux, pair_screen_tol=screen_tol
                )
        else:
            eri_3c_mp2_raw = compute_eri_3c_tensor(
                orb_basis, mp2_aux, pair_screen_tol=screen_tol
            )
            factor_mp2, b_mp2 = _build_b_from_factor(
                j2c_mp2_sym,
                factor_mp2,
                eri_3c_mp2_raw,
                lindep=lindep_val,
            )
    else:
        factor_mp2 = factor_scf
        b_mp2 = b_scf
        eri_3c_mp2_raw = eri_3c_scf_raw

    c_act = np.ascontiguousarray(c_mo[:, n_frozen:n_occ], dtype=np.float64)
    c_vir = np.ascontiguousarray(c_mo[:, n_occ:n_mo], dtype=np.float64)
    n_eff_mp2 = factor_mp2.n_eff
    n_aux_mp2 = factor_mp2.n_aux

    # Build b_iap (n_occ_act, n_virt, n_eff_mp2) and accumulate P^(2)_act, P^(2)_vir, Gamma_{ia,P}.
    b_iap = _build_b_iap(b_mp2, c_act, c_vir)
    b_iap_2d = b_iap.reshape(n_occ_act * n_virt, n_eff_mp2)

    p2_act = np.zeros((n_occ_act, n_occ_act), dtype=np.float64)
    p2_vir = np.zeros((n_virt, n_virt), dtype=np.float64)
    gamma_iap = np.zeros((n_occ_act, n_virt, n_eff_mp2), dtype=np.float64)
    e_os = 0.0
    e_ss = 0.0

    q_v_drop: np.ndarray | None = None
    q_w_drop: np.ndarray | None = None
    if factor_mp2.has_dropped:
        assert eri_3c_mp2_raw is not None and factor_mp2.evecs_drop is not None
        # Project raw (P | i a) onto dropped modes for exact eigh-truncated derivative.
        n_drop = factor_mp2.evecs_drop.shape[1]
        e_iap_raw = _build_b_iap(eri_3c_mp2_raw, c_act, c_vir)  # (n_occ_act, n_virt, n_aux_mp2)
        q_v_drop = (e_iap_raw.reshape(-1, n_aux_mp2) @ factor_mp2.evecs_drop).reshape(
            n_occ_act * n_virt, n_drop
        )
        q_w_drop = np.zeros((n_occ_act, n_virt, n_drop), dtype=np.float64)

    for i in range(n_occ_act):
        # i_slice[j, a, b] = (i a | j b)_mp2
        i_flat = b_iap[i] @ b_iap_2d.T  # (n_virt, n_occ_act * n_virt)
        i_slice = i_flat.reshape(n_virt, n_occ_act, n_virt).transpose(1, 0, 2)
        denom = (
            eps_act[i]
            + eps_act[:, None, None]
            - eps_vir[None, :, None]
            - eps_vir[None, None, :]
        )
        t_i = i_slice / denom
        tt_i = 2.0 * t_i - t_i.transpose(0, 2, 1)

        e_os += float(np.sum(i_slice * t_i))
        e_ss += float(np.sum((i_slice - i_slice.transpose(0, 2, 1)) * t_i))

        tt_act_2d = tt_i.reshape(n_occ_act, n_virt * n_virt)
        t_act_2d = t_i.reshape(n_occ_act, n_virt * n_virt)
        p2_act -= 2.0 * (tt_act_2d @ t_act_2d.T)

        tt_vir_2d = tt_i.transpose(1, 0, 2).reshape(n_virt, n_occ_act * n_virt)
        t_vir_2d = t_i.transpose(1, 0, 2).reshape(n_virt, n_occ_act * n_virt)
        p2_vir += 2.0 * (tt_vir_2d @ t_vir_2d.T)

        gamma_iap[i] = 2.0 * (tt_vir_2d @ b_iap_2d)
        if q_v_drop is not None and q_w_drop is not None:
            q_w_drop[i] = 2.0 * (tt_vir_2d @ q_v_drop)

    p2_act = 0.5 * p2_act + 0.5 * p2_act.T
    p2_vir = 0.5 * p2_vir + 0.5 * p2_vir.T
    e_corr = e_os + e_ss

    # Build MP2 AO-MO Lagrangian intermediates X_{u, i} and Y_{u, a} in bounded P-chunks.
    gamma_pia = np.ascontiguousarray(gamma_iap.transpose(2, 0, 1))  # (n_eff_mp2, n_occ_act, n_virt)
    x_ao_act = np.zeros((n_ao, n_occ_act), dtype=np.float64)
    y_ao_vir = np.zeros((n_ao, n_virt), dtype=np.float64)
    p_blk = max(1, min(n_eff_mp2, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_mo)))
    for p0 in range(0, n_eff_mp2, p_blk):
        p1 = min(n_eff_mp2, p0 + p_blk)
        bp = p1 - p0
        b_blk_2d = b_mp2[p0:p1].reshape(bp * n_ao, n_ao)
        g_blk = gamma_pia[p0:p1]
        b_pua = (b_blk_2d @ c_vir).reshape(bp, n_ao, n_virt)
        b_pui = (b_blk_2d @ c_act).reshape(bp, n_ao, n_occ_act)
        x_ao_act += 2.0 * np.einsum("pua,pia->ui", b_pua, g_blk)
        y_ao_vir += 2.0 * np.einsum("pui,pia->ua", b_pui, g_blk)

    x_mo_act = c_mo.T @ x_ao_act
    y_mo_vir = c_mo.T @ y_ao_vir

    # Assemble unrelaxed MO 1-RDM P^(2)_unrel (act-act, vir-vir, and frz-act when n_frozen > 0).
    p2_mo = np.zeros((n_mo, n_mo), dtype=np.float64)
    p2_mo[n_frozen:n_occ, n_frozen:n_occ] = p2_act
    p2_mo[n_occ:n_mo, n_occ:n_mo] = p2_vir
    if n_frozen > 0:
        x_frz_act = x_mo_act[:n_frozen, :]  # (n_frozen, n_occ_act)
        p2_frz_act = x_frz_act / (2.0 * (eps_act[None, :] - eps_frz[:, None]))
        p2_mo[:n_frozen, n_frozen:n_occ] = p2_frz_act
        p2_mo[n_frozen:n_occ, :n_frozen] = p2_frz_act.T

    p2_unrel_ao = c_mo @ p2_mo @ c_mo.T
    p2_unrel_ao = 0.5 * p2_unrel_ao + 0.5 * p2_unrel_ao.T

    # Build virtual-occupied Lagrangian L_{a, m} for m in all_occ = frz U act.
    g_p2_unrel_ao = _ri_jk_response(b_scf, p2_unrel_ao)
    lag_vo = 4.0 * (c_vir.T @ g_p2_unrel_ao @ c_occ) - y_mo_vir[:n_occ, :].T
    lag_vo[:, n_frozen:n_occ] += x_mo_act[n_occ:n_mo, :]

    # Solve CPHF / Z-vector equation H_CPHF Z = -L_vo.
    z_vo, cphf_converged, cphf_iters, cphf_res = _solve_cphf_zvector(
        b_scf,
        c_occ,
        c_vir,
        eps_occ,
        eps_vir,
        lag_vo,
        tol=g_cfg.cphf_tol,
        max_iter=g_cfg.cphf_max_iter,
    )

    # Complete relaxed MO 1-RDM P^(2, rel): add P_{a, m} = P_{m, a} = +0.5 * Z_{a, m}.
    p2_mo[n_occ:n_mo, :n_occ] = 0.5 * z_vo
    p2_mo[:n_occ, n_occ:n_mo] = 0.5 * z_vo.T
    p_rel_ao = c_mo @ p2_mo @ c_mo.T
    p_rel_ao = 0.5 * p_rel_ao + 0.5 * p_rel_ao.T

    # Build MP2 energy-weighted density matrix W^(2) in MO basis.
    w2_mo = np.zeros((n_mo, n_mo), dtype=np.float64)
    # 1. act-act block: P_{ij} * eps_i + 0.5 * X_{ij} (symmetrized).
    w_act = p2_act * eps_act[:, None] + 0.5 * x_mo_act[n_frozen:n_occ, :]
    w2_mo[n_frozen:n_occ, n_frozen:n_occ] = 0.5 * w_act + 0.5 * w_act.T
    # 2. frz-act block: P_{ci} * eps_i (active eigenvalue).
    if n_frozen > 0:
        w_fa = p2_mo[:n_frozen, n_frozen:n_occ] * eps_act[None, :]
        w2_mo[:n_frozen, n_frozen:n_occ] = w_fa
        w2_mo[n_frozen:n_occ, :n_frozen] = w_fa.T
    # 3. vir-vir block: P_{ab} * eps_a + 0.5 * Y_{ab} (symmetrized).
    w_vir = p2_vir * eps_vir[:, None] + 0.5 * y_mo_vir[n_occ:n_mo, :]
    w2_mo[n_occ:n_mo, n_occ:n_mo] = 0.5 * w_vir + 0.5 * w_vir.T
    # 4. vir-occ block: 0.5 * (Z_{am} * eps_m + Y_{ma}).
    w_vo = 0.5 * (z_vo * eps_occ[None, :] + y_mo_vir[:n_occ, :].T)
    w2_mo[n_occ:n_mo, :n_occ] = w_vo
    w2_mo[:n_occ, n_occ:n_mo] = w_vo.T
    # 5. Full occ-occ (including frz-frz, frz-act, act-act) Fock-response term.
    g_p_rel_ao = _ri_jk_response(b_scf, p_rel_ao)
    w_oo_resp = 2.0 * (c_occ.T @ g_p_rel_ao @ c_occ)
    w2_mo[:n_occ, :n_occ] += 0.5 * w_oo_resp + 0.5 * w_oo_resp.T

    w2_ao = c_mo @ w2_mo @ c_mo.T
    if dropped_ao is not None:
        w2_ao = w2_ao + dropped_ao.mp2_delta_w(
            fock_ao,
            p_rel_ao,
            g_p_rel_ao,
            d_hf,
            x_ao_act,
            c_act,
            y_ao_vir,
            c_vir,
        )
    w2_ao = 0.5 * w2_ao + 0.5 * w2_ao.T

    # Non-separable MP2 3-center and 2-center auxiliary densities on mp2_aux.
    tilde_gamma_2d = factor_mp2.apply_inv_sqrt_t(gamma_pia.reshape(n_eff_mp2, n_occ_act * n_virt))
    tilde_gamma = tilde_gamma_2d.reshape(n_aux_mp2, n_occ_act, n_virt)
    b_pia_2d = np.ascontiguousarray(b_iap.transpose(2, 0, 1)).reshape(
        n_eff_mp2, n_occ_act * n_virt
    )
    tilde_b_2d = factor_mp2.apply_inv_sqrt_t(b_pia_2d)

    gamma_3c_mp2 = np.empty((n_aux_mp2, n_ao, n_ao), dtype=np.float64)
    p_blk_mp2 = max(1, min(n_aux_mp2, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_occ_act)))
    for p0 in range(0, n_aux_mp2, p_blk_mp2):
        p1 = min(n_aux_mp2, p0 + p_blk_mp2)
        bp = p1 - p0
        tg_v = (tilde_gamma[p0:p1].reshape(bp * n_occ_act, n_virt) @ c_vir.T).reshape(
            bp, n_occ_act, n_ao
        )
        blk_uv = np.einsum("ui,piv->puv", c_act, tg_v)
        gamma_3c_mp2[p0:p1] = blk_uv + blk_uv.transpose(0, 2, 1)

    gb_2c = tilde_gamma_2d @ tilde_b_2d.T
    gamma_2c_mp2 = 0.5 * gb_2c + 0.5 * gb_2c.T
    if factor_mp2.has_dropped:
        assert (
            factor_mp2.evals_keep is not None
            and factor_mp2.evecs_keep is not None
            and factor_mp2.evals_drop is not None
            and factor_mp2.evecs_drop is not None
            and q_v_drop is not None
            and q_w_drop is not None
        )
        c_v_keep = b_pia_2d / np.sqrt(factor_mp2.evals_keep)[:, None]
        c_w_keep = gamma_pia.reshape(n_eff_mp2, -1) / np.sqrt(factor_mp2.evals_keep)[:, None]
        qw_2d = q_w_drop.reshape(n_occ_act * n_virt, -1)
        num = 0.5 * (c_v_keep @ qw_2d + c_w_keep @ q_v_drop)
        gap = factor_mp2.evals_keep[:, None] - factor_mp2.evals_drop[None, :]
        a_mat = np.where(
            gap > _EIGH_GAP_TOL,
            num / np.where(gap > _EIGH_GAP_TOL, gap, 1.0),
            0.0,
        )
        cross = factor_mp2.evecs_keep @ a_mat @ factor_mp2.evecs_drop.T
        gamma_2c_mp2 -= cross + cross.T
        gamma_2c_mp2 = 0.5 * gamma_2c_mp2 + 0.5 * gamma_2c_mp2.T

    # Separable RI-JK response densities on scf_aux for P_rel_ao.
    gamma_3c_scf_mp2, gamma_2c_scf_mp2 = _build_mp2_separable_scf_densities(
        b_scf,
        factor_scf,
        c_occ,
        d_hf,
        p_rel_ao,
        eri_3c_scf_raw=eri_3c_scf_raw,
    )

    # Contract MP2 correlation gradient components.
    g_1e_mp2 = contract_1e_gradients(system, orb_basis, p_rel_ao, w2_ao)
    if split_aux:
        g_2e_mp2 = (
            contract_eri_3c_gradient(
                orb_basis,
                scf_aux,
                gamma_3c_scf_mp2,
                pair_screen_tol=screen_tol,
                n_atoms=system.n_atoms,
            )
            - contract_eri_2c_gradient(scf_aux, gamma_2c_scf_mp2, n_atoms=system.n_atoms)
            + contract_eri_3c_gradient(
                orb_basis,
                mp2_aux,
                gamma_3c_mp2,
                pair_screen_tol=screen_tol,
                n_atoms=system.n_atoms,
            )
            - contract_eri_2c_gradient(mp2_aux, gamma_2c_mp2, n_atoms=system.n_atoms)
        )
    else:
        gamma_3c_scf_mp2 += gamma_3c_mp2
        gamma_2c_scf_mp2 += gamma_2c_mp2
        del gamma_3c_mp2, gamma_2c_mp2
        g_2e_mp2 = contract_eri_3c_gradient(
            orb_basis,
            scf_aux,
            gamma_3c_scf_mp2,
            pair_screen_tol=screen_tol,
            n_atoms=system.n_atoms,
        ) - contract_eri_2c_gradient(
            scf_aux,
            gamma_2c_scf_mp2,
            n_atoms=system.n_atoms,
        )

    mp2_corr_grad = g_1e_mp2 + g_2e_mp2
    total_grad = rhf_grad + mp2_corr_grad

    return RIMP2GradientResult(
        gradient=total_grad,
        forces=-total_grad,
        rhf_gradient=rhf_grad,
        mp2_correlation_gradient=mp2_corr_grad,
        total_energy=float(rhf.total_energy) + e_corr,
        rhf_energy=float(rhf.total_energy),
        correlation_energy=e_corr,
        n_frozen=n_frozen,
        cphf_converged=cphf_converged,
        cphf_iterations=cphf_iters,
        cphf_residual=cphf_res,
    )


def _energy_scale_from_hartree(energy_unit: str) -> tuple[str, float]:
    if not isinstance(energy_unit, str):
        msg = f"energy_unit must be 'kJ/mol', 'hartree', or 'eV', got {energy_unit!r}"
        raise ValueError(msg)
    key = energy_unit.strip().lower().replace(" ", "")
    if key in ("kj/mol", "kilojoule_per_mole", "kilojoules_per_mole"):
        return "kJ/mol", _HARTREE_TO_KJ_PER_MOL
    if key in ("hartree", "ha", "eh"):
        return "hartree", 1.0
    if key == "ev":
        return "eV", _HARTREE_TO_EV
    msg = f"unsupported energy_unit {energy_unit!r}, expected 'kJ/mol', 'hartree', or 'eV'"
    raise ValueError(msg)


class QCForceTerm:
    """`ForceTerm` adapter exposing RI-RHF and RI-MP2 energies and forces to MLX optimizers.

    Evaluates analytical closed-shell RI-RHF or RI-MP2 energies and forces for
    an isolated (non-periodic) molecule and returns MLX arrays in the selected
    length and energy unit convention. Defaults to ``unit="angstrom"`` and
    ``energy_unit="kJ/mol"`` matching `mlx_atomistic` production MD units.
    """

    uses_neighbor_list = False
    supports_virial = False
    supports_npt = False
    supports_compile = False

    def __init__(
        self,
        symbols_or_numbers: Sequence[str | int | np.integer],
        basis: str,
        *,
        method: Literal["rhf", "rimp2"] = "rhf",
        aux_basis: str | None = None,
        aux_basis_mp2: str | None = None,
        charge: int = 0,
        spin: int = 0,
        spherical: bool | None = None,
        unit: Literal["angstrom", "bohr"] = "angstrom",
        energy_unit: Literal["kJ/mol", "hartree", "eV"] = "kJ/mol",
        rhf_config: RHFConfig | None = None,
        mp2_config: RIMP2Config | None = None,
        grad_config: RIMP2GradientConfig | None = None,
        lindep: float = 1e-12,
        pair_screen_tol: float = 1e-15,
        name: str = "qc",
    ) -> None:
        """Configure a quantum chemistry `ForceTerm` for isolated molecules.

        Args:
            symbols_or_numbers: Sequence of element symbols or atomic numbers.
            basis: Bundled orbital basis set name (for example ``"sto-3g"`` or
                ``"def2-svp"``).
            method: Electronic structure method, ``"rhf"`` or ``"rimp2"``.
                Defaults to ``"rhf"``.
            aux_basis: Optional SCF auxiliary basis name. Uses the bundled
                default ``jkfit`` basis when omitted.
            aux_basis_mp2: Optional MP2 auxiliary basis name (only used when
                ``method="rimp2"``).
            charge: Net molecular charge. Defaults to ``0``.
            spin: Spin excess ``N_alpha - N_beta`` (must be ``0``).
            spherical: Optional spherical/Cartesian override for the orbital
                basis.
            unit: Coordinate unit of input ``positions``, ``"angstrom"`` or
                ``"bohr"``. Defaults to ``"angstrom"``.
            energy_unit: Output energy unit, ``"kJ/mol"``, ``"hartree"``, or
                ``"eV"``. Defaults to ``"kJ/mol"``.
            rhf_config: Optional `RHFConfig` overriding tight gradient defaults.
            mp2_config: Optional `RIMP2Config` (for ``frozen_core`` / ``n_frozen``).
            grad_config: Optional `RIMP2GradientConfig` for the CPHF solver.
            lindep: Auxiliary metric eigenvalue threshold. Defaults to ``1e-12``.
            pair_screen_tol: Three-center pair screening threshold. Defaults to
                ``1e-15``.
            name: Force-term label for diagnostics. Defaults to ``"qc"``.

        Raises:
            ValueError: If any chemical, basis, unit, or solver parameter is
                invalid.
        """

        if not isinstance(basis, str):
            msg = f"basis must be a bundled basis name string, got {type(basis).__name__}"
            raise ValueError(msg)
        if aux_basis is not None and not isinstance(aux_basis, str):
            msg = f"aux_basis must be a basis name string or None, got {type(aux_basis).__name__}"
            raise ValueError(msg)
        if aux_basis_mp2 is not None and not isinstance(aux_basis_mp2, str):
            msg = (
                "aux_basis_mp2 must be a basis name string or None, "
                f"got {type(aux_basis_mp2).__name__}"
            )
            raise ValueError(msg)
        if not isinstance(method, str) or method.strip().lower() not in ("rhf", "rimp2"):
            msg = f"method must be 'rhf' or 'rimp2', got {method!r}"
            raise ValueError(msg)
        if not isinstance(unit, str) or unit.strip().lower() not in ("angstrom", "bohr"):
            msg = f"unit must be 'angstrom' or 'bohr', got {unit!r}"
            raise ValueError(msg)
        if spherical is not None and not isinstance(spherical, bool):
            msg = f"spherical must be a bool or None, got {spherical!r}"
            raise ValueError(msg)
        if rhf_config is not None and not isinstance(rhf_config, RHFConfig):
            msg = f"rhf_config must be an RHFConfig or None, got {type(rhf_config).__name__}"
            raise ValueError(msg)
        if mp2_config is not None and not isinstance(mp2_config, RIMP2Config):
            msg = f"mp2_config must be an RIMP2Config or None, got {type(mp2_config).__name__}"
            raise ValueError(msg)
        if grad_config is not None and not isinstance(grad_config, RIMP2GradientConfig):
            msg = (
                "grad_config must be an RIMP2GradientConfig or None, "
                f"got {type(grad_config).__name__}"
            )
            raise ValueError(msg)
        if not isinstance(name, str) or not name.strip():
            msg = f"name must be a nonempty string, got {name!r}"
            raise ValueError(msg)

        lindep_val = _validate_nonneg_real(lindep, "lindep")
        screen_tol = _validate_nonneg_real(pair_screen_tol, "pair_screen_tol")
        energy_unit_norm, energy_scale = _energy_scale_from_hartree(energy_unit)
        unit_norm = unit.strip().lower()
        method_norm = method.strip().lower()
        if method_norm == "rhf" and aux_basis_mp2 is not None:
            msg = "aux_basis_mp2 cannot be specified when method='rhf'"
            raise ValueError(msg)

        # Validate elements, charge, spin, and basis coverage upfront on a dummy line geometry.
        if isinstance(symbols_or_numbers, (str, bytes)):
            msg = "symbols_or_numbers must be a sequence of element identifiers, not str or bytes"
            raise ValueError(msg)
        raw_items = list(symbols_or_numbers)
        if not raw_items:
            msg = "QCForceTerm requires at least one atom"
            raise ValueError(msg)
        dummy_coords = np.zeros((len(raw_items), 3), dtype=np.float64)
        dummy_coords[:, 0] = np.arange(len(raw_items), dtype=np.float64) * 2.0
        probe_sys = MolecularSystem.from_positions(
            raw_items,
            dummy_coords,
            charge=charge,
            spin=spin,
            unit="bohr",
        )
        if probe_sys.spin != 0 or probe_sys.n_electrons % 2 != 0:
            msg = (
                "QCForceTerm requires a closed-shell molecule (spin == 0, even electrons), "
                f"got spin={probe_sys.spin}, n_electrons={probe_sys.n_electrons}"
            )
            raise ValueError(msg)
        # Validate basis and auxiliary names against the element composition immediately.
        _resolve_bases_for_gradient(
            probe_sys,
            basis,
            aux_basis=aux_basis,
            aux_basis_mp2=aux_basis_mp2 if method_norm == "rimp2" else None,
            spherical=spherical,
        )

        self.name = name.strip()
        self.symbols = probe_sys.symbols
        self.atomic_numbers = probe_sys.atomic_numbers
        self.n_atoms = probe_sys.n_atoms
        self.basis = basis
        self.method: Literal["rhf", "rimp2"] = "rimp2" if method_norm == "rimp2" else "rhf"
        self.aux_basis = aux_basis
        self.aux_basis_mp2 = aux_basis_mp2
        self.charge = probe_sys.charge
        self.spin = probe_sys.spin
        self.spherical = spherical
        self.unit: Literal["angstrom", "bohr"] = "bohr" if unit_norm == "bohr" else "angstrom"
        self.energy_unit = energy_unit_norm
        self.rhf_config = rhf_config
        self.mp2_config = mp2_config
        self.grad_config = grad_config
        self.lindep = lindep_val
        self.pair_screen_tol = screen_tol
        self._energy_scale = energy_scale
        self._force_scale = energy_scale * (1.0 if unit_norm == "bohr" else 1.0 / BOHR_TO_ANGSTROM)

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Compute potential energy and analytical forces for ``positions``.

        Args:
            positions: Nuclear coordinates of shape ``(n_atoms, 3)`` in
                ``self.unit``.
            cell: Must be ``None``. Periodic boundary conditions are not
                supported for molecular GTO quantum chemistry.
            pairs: Ignored (``uses_neighbor_list = False``).

        Returns:
            Tuple ``(energy, forces)`` as MLX arrays in ``self.energy_unit``
            and ``self.energy_unit / self.unit``.

        Raises:
            ValueError: If ``cell is not None``, ``positions`` shape or values
                are invalid, or SCF fails to converge.
            RuntimeError: If RI-MP2 CPHF fails to converge.
        """

        _ = pairs
        if cell is not None:
            msg = "QCForceTerm only supports isolated non-periodic molecules (cell must be None)"
            raise ValueError(msg)
        raw_pos = _validate_real_numeric_positions(positions, "positions")
        pos_np = np.asarray(raw_pos, dtype=np.float64)
        if pos_np.shape != (self.n_atoms, 3) or not np.all(np.isfinite(pos_np)):
            msg = f"positions must be finite with shape {(self.n_atoms, 3)}, got {pos_np.shape}"
            raise ValueError(msg)

        system = MolecularSystem.from_positions(
            self.symbols,
            pos_np,
            charge=self.charge,
            spin=self.spin,
            unit=self.unit,
        )
        if self.method == "rhf":
            res_rhf = run_rhf_gradient(
                system,
                self.basis,
                aux_basis=self.aux_basis,
                rhf_config=self.rhf_config,
                spherical=self.spherical,
                lindep=self.lindep,
                pair_screen_tol=self.pair_screen_tol,
            )
            energy_out = res_rhf.total_energy * self._energy_scale
            forces_out = res_rhf.forces * self._force_scale
        else:
            res_mp2 = run_rimp2_gradient(
                system,
                self.basis,
                aux_basis=self.aux_basis,
                aux_basis_mp2=self.aux_basis_mp2,
                rhf_config=self.rhf_config,
                mp2_config=self.mp2_config,
                grad_config=self.grad_config,
                spherical=self.spherical,
                lindep=self.lindep,
                pair_screen_tol=self.pair_screen_tol,
            )
            if not res_mp2.cphf_converged:
                msg = (
                    f"RI-MP2 CPHF Z-vector did not converge in {res_mp2.cphf_iterations} "
                    f"iterations (residual={res_mp2.cphf_residual:.3e})"
                )
                raise RuntimeError(msg)
            energy_out = res_mp2.total_energy * self._energy_scale
            forces_out = res_mp2.forces * self._force_scale

        # Preserve full float64 precision on CPU so L-BFGS line searches never stall
        # on total-energy float32 ULP quantization, while staying Metal-safe on GPU.
        out_dtype = mx.float64 if mx.default_device() == mx.cpu else mx.float32
        return (
            as_mx_array(np.asarray(energy_out, dtype=np.float64), dtype=out_dtype),
            as_mx_array(forces_out, dtype=out_dtype),
        )
