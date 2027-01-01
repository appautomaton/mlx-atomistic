"""Common, array-free diagnostics for molecular self-consistent field results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from mlx_atomistic.qc._ks_identity import KSModel, recorded_ks_model
from mlx_atomistic.qc.integrals import RIIntegrals
from mlx_atomistic.qc.mol_ks import RKSResult, UKSResult
from mlx_atomistic.qc.rhf import RHFResult
from mlx_atomistic.qc.rohf import ROHFResult
from mlx_atomistic.qc.stability import (
    StabilityChannel,
    analyze_rhf_stability,
    analyze_rohf_stability,
    analyze_uhf_stability,
)
from mlx_atomistic.qc.uhf import UHFResult

__all__ = ["SCFSummary", "summarize_scf"]

_Result = RHFResult | UHFResult | ROHFResult | RKSResult | UKSResult
_METHODS = {
    RHFResult: "rhf",
    UHFResult: "uhf",
    ROHFResult: "rohf",
    RKSResult: "rks",
    UKSResult: "uks",
}
_Verdict = Literal["not_checked", "inconclusive", "unstable", "no_instability_found"]


@dataclass(frozen=True, slots=True)
class SCFSummary:
    """Convergence, occupation counts and provenance for one molecular calculation.

    Energy is in Hartree. The orbital residual is the solver's own maximum
    gradient or commutator error. The conventions differ between methods.
    Channel verdicts apply only to the tested real orbital rotations. The
    ROHF screen is a short search and a full analysis uses Davidson.

    The summary retains no orbital, density, or quadrature arrays. It describes
    the state but cannot authorize reuse or prove global ground-state identity.
    """

    method: str
    converged: bool
    iterations: int
    total_energy: float
    max_diis_error: float
    n_alpha: int
    n_beta: int
    s_squared: float | None
    backend_used: str
    eri_precision: Literal["fp32", "fp64"] | None
    eri_schwarz_tol: float | None
    geometry_fingerprint: str | None
    basis_fingerprint: str | None
    aux_basis_fingerprint: str | None
    core_hamiltonian_fingerprint: str | None
    electronic_embedding_fingerprint: str | None
    functional: str | None
    ks_model: KSModel | None
    grid_backend_used: str | None
    stability_check: Literal["none", "screen", "davidson"]
    channels: tuple[tuple[StabilityChannel, _Verdict], ...]

    @property
    def stability(self) -> _Verdict:
        """Summarize checked channels, giving priority to any negative witness."""
        if not self.channels or not self.converged:
            return "not_checked"
        outcomes = {status for _, status in self.channels}
        if outcomes == {"not_checked"}:
            return "not_checked"
        if "unstable" in outcomes:
            return "unstable"
        if outcomes != {"no_instability_found"}:
            return "inconclusive"
        return "no_instability_found"


def summarize_scf(
    result: _Result,
    *,
    check_stability_with: RIIntegrals | None = None,
) -> SCFSummary:
    """Read a molecular SCF result, optionally checking Hartree-Fock stability.

    Args:
        result: Result from RHF, UHF, ROHF, RKS or UKS.
        check_stability_with: Matching integrals for an explicit Hessian
            search on a converged HF result. Omit to read only diagnostics
            already recorded by the solver. Kohn-Sham states also need their
            molecule and basis, so call `analyze_rks_stability` or
            `analyze_uks_stability` for them.

    Returns:
        A compact summary independent of the lifetime of the numerical arrays.

    Raises:
        TypeError: If the result is not a supported molecular SCF result.
        ValueError: For unsupported stability requests or inconsistent inputs.
    """
    method = _METHODS.get(type(result))
    if method is None:
        raise TypeError("expected a molecular RHF, UHF, ROHF, RKS or UKS result")
    if isinstance(result, RHFResult) and result.polarizable:
        method = "polarizable_rhf"
    if isinstance(result, (RHFResult, RKSResult)):
        n_alpha = n_beta = result.n_occ
    else:
        n_alpha, n_beta = result.n_alpha, result.n_beta

    check = "none"
    channels = ()
    if check_stability_with is not None:
        if isinstance(result, RHFResult) and not result.polarizable:
            measurements = tuple(analyze_rhf_stability(result, check_stability_with).values())
        elif isinstance(result, ROHFResult):
            measurements = (analyze_rohf_stability(result, check_stability_with),)
        elif isinstance(result, UHFResult):
            measurements = (analyze_uhf_stability(result, check_stability_with),)
        else:
            hint = f". Use analyze_{method}_stability" if method in ("rks", "uks") else ""
            raise ValueError(f"orbital stability analysis is not available for {method}{hint}")
        check = "davidson"
        channels = tuple(
            (m.stability_channel, "no_instability_found" if m.status == "stable" else m.status)
            for m in measurements
        )
    elif (
        isinstance(result, (ROHFResult, UHFResult))
        and result.converged
        and result.stability != "not_checked"
    ):
        check = "screen"
        outcome = "inconclusive" if result.stability == "marginal" else result.stability
        channels = ((f"{method}_internal", outcome),)

    ks = result if isinstance(result, (RKSResult, UKSResult)) else None
    model = None if ks is None else recorded_ks_model(ks, "result")
    return SCFSummary(
        method=method,
        converged=result.converged,
        iterations=result.iterations,
        total_energy=result.total_energy,
        max_diis_error=result.max_diis_error,
        n_alpha=n_alpha,
        n_beta=n_beta,
        s_squared=getattr(result, "s_squared", None),
        backend_used=result.backend_used,
        eri_precision=result.eri_precision,
        eri_schwarz_tol=result.eri_schwarz_tol,
        geometry_fingerprint=result.geometry_fingerprint,
        basis_fingerprint=result.basis_fingerprint,
        aux_basis_fingerprint=result.aux_basis_fingerprint,
        core_hamiltonian_fingerprint=result.core_hamiltonian_fingerprint,
        electronic_embedding_fingerprint=result.electronic_embedding_fingerprint,
        functional=None if ks is None else ks.functional,
        ks_model=None if model is None else model.without_grid(),
        grid_backend_used=None if ks is None else ks.grid_backend_used,
        stability_check=check,
        channels=channels,
    )
