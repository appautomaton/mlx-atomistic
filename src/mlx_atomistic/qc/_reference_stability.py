"""Refusal of excited states that lie at or below their own SCF reference."""

from __future__ import annotations

from typing import Literal

import numpy as np

# The gradients call two excited states closer than this degenerate. A root this close to zero is
# degenerate with the reference, and its computed sign is only rounding.
_ZERO_ROOT_TOL_HA: float = 1e-6

_CLOSED_SHELL_CAUSE = (
    "The SCF can have stopped at a saddle point, or one closed-shell determinant does not "
    "describe this geometry, as in a stretched bond or a diradical"
)
_OPEN_SHELL_CAUSE = (
    "The SCF can have stopped at a saddle point or at an intentionally excited determinant, or "
    "the open shell is spatially degenerate"
)
_ADVICE = {
    "RHF": f"{_CLOSED_SHELL_CAUSE}. Test the reference with analyze_rhf_stability, and compare "
    "RHF energies from other starting densities",
    "RKS": f"{_CLOSED_SHELL_CAUSE}. Test the reference with analyze_rks_stability, and compare "
    "RKS energies from other starting densities",
    "UHF": f"{_OPEN_SHELL_CAUSE}. Test the reference with analyze_uhf_stability, and compare UHF "
    "energies started with mix_homo_lumo=True and from ROHF orbitals",
    "UKS": f"{_OPEN_SHELL_CAUSE}. Test the reference with analyze_uks_stability, and compare UKS "
    "energies started with mix_homo_lumo=True and from other densities",
    "ROHF": f"{_OPEN_SHELL_CAUSE}. Test the reference with analyze_rohf_stability, or run the "
    "ROHF with stability='follow'",
}


def is_reference_stable(excitation_energies: np.ndarray) -> bool:
    """Return whether every excitation energy is positive beyond the zero-root tolerance."""

    return bool(np.all(np.asarray(excitation_energies) > _ZERO_ROOT_TOL_HA))


def require_stable_reference(
    excitation_energies: np.ndarray,
    solver: str,
    reference: Literal["RHF", "RKS", "UHF", "UKS", "ROHF"],
    *,
    can_allow: bool = True,
) -> None:
    """Raise ``ValueError`` if a state of single excitations is not above the reference.

    An unconverged solve is refused as well. A Ritz value is an upper bound of the lowest root,
    so a negative one already proves that a negative root exists.

    Args:
        excitation_energies: Solved roots in Hartree.
        solver: Method label that starts the message.
        reference: Kind of SCF reference.
        can_allow: Whether the caller accepts ``allow_unstable_reference=True``.
    """

    if is_reference_stable(excitation_energies):
        return
    lowest = float(np.min(excitation_energies))
    msg = (
        f"{solver} found a state at or below the {reference} reference: the lowest root is "
        f"{lowest:.6g} Ha. {_ADVICE[reference]}"
    )
    if can_allow:
        msg += ". To inspect the roots anyway, pass allow_unstable_reference=True"
    raise ValueError(msg)
