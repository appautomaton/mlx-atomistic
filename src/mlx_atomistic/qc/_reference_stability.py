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


class UnstableReferenceError(ValueError):
    """An excited state lies at or below the state it is an excitation from.

    `minimize_energy` rejects a trial geometry with this error and tries a shorter step. It
    still raises the error for the starting geometry.

    Attributes:
        rejects_trial_geometry: Marker that `minimize_energy` looks for.
    """

    rejects_trial_geometry = True


def is_reference_stable(excitation_energies: np.ndarray) -> bool:
    """Return whether there are roots and all are positive beyond the zero-root tolerance."""

    roots = np.asarray(excitation_energies)
    return bool(roots.size > 0 and np.all(roots > _ZERO_ROOT_TOL_HA))


def require_stable_reference(
    excitation_energies: np.ndarray,
    solver: str,
    reference: Literal["RHF", "RKS", "UHF", "UKS", "ROHF"],
    *,
    can_allow: bool = True,
) -> None:
    """Raise `UnstableReferenceError` if a state of single excitations is not above the reference.

    An unconverged solve is refused as well. A Ritz value is an upper bound of the lowest root,
    so a negative one already proves that a negative root exists.

    Args:
        excitation_energies: Solved roots in Hartree.
        solver: Method label that starts the message.
        reference: Kind of SCF reference.
        can_allow: Whether the caller accepts ``allow_unstable_reference=True``.

    Raises:
        UnstableReferenceError: If a root is not above the reference.
        ValueError: If there is no root to judge the reference by.
    """

    if is_reference_stable(excitation_energies):
        return
    if np.size(excitation_energies) == 0:
        raise ValueError(f"{solver} has no excitation energy to check the {reference} reference")
    lowest = float(np.min(excitation_energies))
    msg = (
        f"{solver} found a state at or below the {reference} reference: the lowest root is "
        f"{lowest:.6g} Ha. {_ADVICE[reference]}"
    )
    if can_allow:
        msg += ". To inspect the roots anyway, pass allow_unstable_reference=True"
    raise UnstableReferenceError(msg)


def require_roots_above_mp2(excitation_energies: np.ndarray, solver: str, ground: str) -> None:
    """Raise `UnstableReferenceError` if a second-order root is not above its MP2 ground state.

    Args:
        excitation_energies: Solved ADC(2) roots in Hartree, relative to the MP2 ground state.
        solver: Method label that starts the message.
        ground: Label of the ground-state method.

    Raises:
        UnstableReferenceError: If a root is not above the ground state.
        ValueError: If there is no root.
    """

    if is_reference_stable(excitation_energies):
        return
    if np.size(excitation_energies) == 0:
        raise ValueError(f"{solver} has no excitation energy to compare with {ground}")
    msg = (
        f"{solver} found a state at or below the {ground} ground state: the lowest root is "
        f"{float(np.min(excitation_energies)):.6g} Ha, although all states of single excitations "
        "lie above the SCF reference. Second-order perturbation theory does not describe this "
        "geometry"
    )
    raise UnstableReferenceError(msg)
