"""Matched inputs for a two-atom silicon ONCV PBE comparison.

These cases define one primitive diamond cell for the native periodic solver
and for an external plane-wave reference. They prepare inputs only. The cutoff,
FFT grid and k-point mesh are starting values, and their convergence has not
been established.

The workload is separate from the eight-atom GTH silicon workload in
`dft_silicon`. The two use different cells and pseudopotentials, so their
energies, forces and stresses must never be compared with each other.

All lengths and strains are binary fractions. The float32 native cell, the
float64 positions and the decimal reference input therefore hold identical
values.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mlx_atomistic.benchmarks._reference_inputs import (
    resolve_reference_input,
    verify_file_against_asset,
)
from mlx_atomistic.benchmarks.dft_silicon_bands import silicon_primitive_cell
from mlx_atomistic.dft import MonkhorstPackGrid, PeriodicDFTSystem, PseudopotentialData

TARGET_ID = "silicon-primitive-diamond-oncv-pbe"
UPF_ASSET_ID = "qe/7.5/Si_ONCV_PBE-1.1.upf"
UPF_MD5 = "8e512d7f7d6072c32a95e3e61f844fc4"

LATTICE_BOHR = 10.25
FRACTIONAL_POSITIONS = ((0.0, 0.0, 0.0), (0.25, 0.25, 0.25))
SECOND_ATOM_DISPLACEMENT_BOHR = (1.0 / 16.0, -1.0 / 32.0, 1.0 / 64.0)
SYMMETRIC_STRAIN = (
    (3.0 / 512.0, 1.0 / 512.0, -2.0 / 512.0),
    (1.0 / 512.0, -1.0 / 512.0, 2.0 / 512.0),
    (-2.0 / 512.0, 2.0 / 512.0, 1.0 / 512.0),
)

CUTOFF_HARTREE = 20.0
FFT_SHAPE = (32, 32, 32)
KPOINT_MESH = (4, 4, 4)
ELECTRON_COUNT = 8
OCCUPIED_BAND_COUNT = 4

CASE_IDS = ("reference", "displaced", "strained")


@dataclass(frozen=True)
class SiliconOncvCase:
    """Hold one matched two-atom geometry in bohr.

    Args:
        case_id: One value from `CASE_IDS`.
        cell_bohr: Direct lattice vectors as rows.
        positions_bohr: Cartesian positions with one row per atom.
    """

    case_id: str
    cell_bohr: np.ndarray
    positions_bohr: np.ndarray


def silicon_oncv_case(case_id: str) -> SiliconOncvCase:
    """Build one matched silicon geometry.

    Args:
        case_id: ``"reference"`` for the ideal crystal, ``"displaced"`` to move
            the second atom, or ``"strained"`` to apply a symmetric strain at
            fixed fractional coordinates.

    Returns:
        Cell rows and Cartesian positions in bohr.

    Raises:
        ValueError: If ``case_id`` is unknown.
    """

    if case_id not in CASE_IDS:
        msg = f"unknown silicon ONCV case {case_id!r}. Choose one of {', '.join(CASE_IDS)}"
        raise ValueError(msg)
    cell = silicon_primitive_cell(LATTICE_BOHR)
    if case_id == "strained":
        cell = cell @ (np.eye(3) + np.asarray(SYMMETRIC_STRAIN))
    positions = np.asarray(FRACTIONAL_POSITIONS) @ cell
    if case_id == "displaced":
        positions[1] += SECOND_ATOM_DISPLACEMENT_BOHR
    return SiliconOncvCase(case_id, cell, positions)


def silicon_oncv_kpoint_mesh() -> MonkhorstPackGrid:
    """Return the explicit full mesh shared by both programs.

    Returns:
        Reduced k points with equal weights and no symmetry reduction.
    """

    return MonkhorstPackGrid(KPOINT_MESH)


def silicon_oncv_upf_path(path: str | Path | None = None) -> Path:
    """Return the pinned UPF after checking its size and SHA-256.

    Args:
        path: Explicit file to check. Defaults to the materialized reference
            input.

    Returns:
        Path to the verified file.

    Raises:
        ReferenceInputMissingError: If the file does not exist.
        ReferenceInputIntegrityError: If the bytes differ from the pinned file.
    """

    if path is None:
        return resolve_reference_input(UPF_ASSET_ID)
    return verify_file_against_asset(path, UPF_ASSET_ID)


def silicon_oncv_system(
    case: SiliconOncvCase,
    pseudopotential: PseudopotentialData,
) -> PeriodicDFTSystem:
    """Build the native periodic system for one matched case.

    Args:
        case: Geometry from `silicon_oncv_case`.
        pseudopotential: Data read from the file that `silicon_oncv_upf_path`
            verified.

    Returns:
        Native system with the shared cell, positions, FFT grid and electrons.

    Raises:
        ValueError: If the pseudopotential is not a scalar norm-conserving PBE
            silicon UPF with four valence electrons and no core correction.
    """

    metadata = pseudopotential.metadata or {}
    if not (
        pseudopotential.periodic_upf_compatible
        and pseudopotential.element.strip() == "Si"
        and pseudopotential.valence_charge * len(case.positions_bohr) == ELECTRON_COUNT
        and str(metadata.get("functional", "")).strip().upper() == "PBE"
    ):
        msg = (
            "silicon ONCV cases need a scalar norm-conserving PBE silicon UPF with "
            "four valence electrons and no core correction"
        )
        raise ValueError(msg)
    return PeriodicDFTSystem(
        case.cell_bohr,
        FFT_SHAPE,
        case.positions_bohr,
        pseudopotential,
        electron_count=ELECTRON_COUNT,
    )
