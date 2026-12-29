"""Independent CPU residuals for existing closed-shell RI-ADC(2) roots."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .excited import (
    _MATCH_TOL,
    ADC2Result,
    _ClosedShellADC2Context,
    _require_finite_real_scalar,
    _require_pos_int,
    _resolve_closed_shell_inputs,
    _validate_closed_shell_active_space,
)
from .integrals import RIIntegrals, _scf_eri_precision
from .rhf import RHFResult

__all__ = ["ADC2Residual", "evaluate_adc2_residuals"]


@dataclass(frozen=True)
class ADC2Residual:
    """Independent CPU measurements at one supplied ADC(2) energy.

    Attributes:
        state_index: One-based index in the supplied result.
        residual_norm: Folded residual norm per unit singles norm in Hartree.
        rayleigh_defect: Signed projected energy minus the supplied energy
            in Hartree, using unit singles amplitudes.
        doubles_norm_sq: Squared doubles weight reconstructed on the CPU.
        normalization_error: Absolute departure of the combined squared
            singles and doubles norms from one.
        doubles_pole_min: Lowest active doubles pole in Hartree.
    """

    state_index: int
    residual_norm: float
    rayleigh_defect: float
    doubles_norm_sq: float
    normalization_error: float
    doubles_pole_min: float


def evaluate_adc2_residuals(
    rhf: RHFResult,
    integrals: RIIntegrals,
    result: ADC2Result,
    *,
    state_indices: Sequence[int] | np.ndarray | None = None,
) -> tuple[ADC2Residual, ...]:
    """Reapply closed-shell ADC(2) in CPU float64 without a new eigensolve.

    Supply the original RHF orbitals and fitted integrals, including any
    separate correlation factors. The check rebuilds orbital blocks once
    and applies the operator once per requested state. It cannot recover
    precision lost when building the supplied factors or test state identity.
    Source metadata cannot verify the exact correlation tensor. Keep the
    original factors or compare fingerprints before calling this function.
    Unconverged results can be inspected without changing their status.

    Args:
        rhf: Converged reference used for the excited states.
        integrals: Fitted AO integrals for that reference.
        result: Closed-shell result to inspect.
        state_indices: Distinct one-based state indices in the desired order.
            The default checks every state.

    Returns:
        One CPU measurement per selected state in the requested order.

    Raises:
        ValueError: For inconsistent inputs, invalid selections, zero singles
            vectors or energies outside the solver's below-pole interval.
        MemoryError: If the shared budget refuses the CPU workspace.
        FloatingPointError: If the reapplication produces nonfinite values.
    """
    if not isinstance(rhf, RHFResult) or not isinstance(integrals, RIIntegrals):
        raise ValueError("supply the original RHFResult and RIIntegrals")
    if not isinstance(result, ADC2Result):
        raise ValueError("result must be a closed-shell ADC2Result")
    n_mo = _require_pos_int(rhf.n_mo, "rhf.n_mo")
    if not _require_pos_int(rhf.n_occ, "rhf.n_occ") < n_mo <= integrals.n_ao:
        raise ValueError("inconsistent occupied, molecular and atomic orbital counts")
    energy = _require_finite_real_scalar(rhf.total_energy, "rhf.total_energy")
    for name, shape in (
        ("mo_coefficients", (integrals.n_ao, n_mo)),
        ("orbital_energies", (n_mo,)),
    ):
        arr = getattr(rhf, name)
        if (
            not isinstance(arr, np.ndarray)
            or arr.shape != shape
            or arr.dtype.kind not in "fiu"
            or not np.isfinite(arr).all()
        ):
            raise ValueError(f"rhf.{name} must be a finite real array of shape {shape}")
    for label, actual, expected in (
        ("RHF", rhf.eri_precision, _scf_eri_precision(integrals)),
        ("ADC(2)", result.eri_precision, integrals.eri_precision),
    ):
        if actual is not None and expected is not None and actual != expected:
            raise ValueError(f"{label} integral precision does not match supplied factors")
    _resolve_closed_shell_inputs(
        rhf,
        integrals,
        system=None,
        basis=None,
        aux_basis=None,
        point_charges=None,
        rhf_config=None,
        spherical=None,
        lindep=0.0,
        pair_screen_tol=0.0,
    )
    if abs(energy - result.rhf_energy) > _MATCH_TOL:
        raise ValueError("result.rhf_energy does not match the supplied reference")
    active = _validate_closed_shell_active_space(rhf, result.n_frozen, require_positive_gap=True)
    energies = result.excitation_energies
    n = energies.size
    if (
        energies.shape != (n,)
        or not 0 < n <= math.prod(active)
        or (result.n_occ_active, result.n_virt) != active
        or result.amplitudes.shape != (n, *active)
        or result.singles_norm_sq.shape != (n,)
    ):
        raise ValueError("inconsistent ADC(2) root or active orbital dimensions")
    if state_indices is None:
        indices = tuple(range(1, n + 1))
    else:
        if (
            not isinstance(state_indices, (Sequence, np.ndarray))
            or (isinstance(state_indices, np.ndarray) and state_indices.ndim != 1)
            or not 0 < len(state_indices) <= n
        ):
            raise ValueError("state_indices must be a nonempty sequence of available states")
        indices = tuple(_require_pos_int(i, "state_indices") for i in state_indices)
        if max(indices) > n or len(set(indices)) != len(indices):
            raise ValueError("state_indices must be distinct and in range")
    for index in indices:
        x = result.amplitudes[index - 1].ravel()
        weight = float(x @ x)
        declared = result.singles_norm_sq[index - 1]
        if not 0 < declared <= 1 + _MATCH_TOL or not math.isclose(
            weight, declared, rel_tol=_MATCH_TOL
        ):
            raise ValueError("invalid singles vector or inconsistent singles_norm_sq")

    checks = []
    with _ClosedShellADC2Context(
        rhf, integrals, n_frozen=result.n_frozen, spin_state=result.spin_state, backend="cpu"
    ) as ctx:
        if any(not 0 < energies[i - 1] <= ctx.d2_min - 1e-4 for i in indices):
            raise ValueError("selected ADC(2) energy outside the safe doubles pole interval")
        for index in indices:
            omega = float(energies[index - 1])
            x = result.amplitudes[index - 1].ravel()
            weight = float(x @ x)
            unit = x / math.sqrt(weight)
            sigma, unit_doubles = ctx.m_eff_matvec(unit, omega)
            doubles = weight * unit_doubles
            error = sigma - omega * unit
            residual = float(np.linalg.norm(error))
            projected = float(unit @ error)
            if not all(math.isfinite(v) for v in (residual, projected, doubles)):
                raise FloatingPointError("nonfinite CPU ADC(2) check")
            checks.append(
                ADC2Residual(
                    state_index=index,
                    residual_norm=residual,
                    rayleigh_defect=projected,
                    doubles_norm_sq=float(doubles),
                    normalization_error=abs(weight + float(doubles) - 1),
                    doubles_pole_min=float(ctx.d2_min),
                )
            )
    return tuple(checks)
