"""Core trajectory analysis, periodic imaging, and local electric-field Stark probes.

Shortest periodic images do not depend on which vectors describe the lattice. Vectors that are
too skewed to find them in float64 raise a ``ValueError``.

With three frames, an all-positive right-handed 3×3 matrix is ambiguous.
Pass a `Cell` for a static box or three `Cell` objects for changing lengths.

Alignment, RMSD, RMSF and radius of gyration use float64 on the CPU.
They validate all coordinates and gather selected NumPy coordinates in
bounded frame blocks. Only `kabsch_align` returns a full aligned trajectory.
"""

from __future__ import annotations

import warnings
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, sqrt
from pathlib import Path
from typing import Any, Literal

import mlx.core as mx
import numpy as np
from scipy.special import erfc

from mlx_atomistic import _admission
from mlx_atomistic._nearest_image import (
    _ROWS_PER_TABLE,
    IMAGE_OFFSETS,
    compact_cells,
    shortest_images,
)
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.units import COULOMB_CONSTANT_KJ_MOL_ANGSTROM

# Exact SI 2019 / CODATA 2018 conversion:
# 1 eV = N_A * e / 1000 = 96.48533212331002 kJ/mol, and 1 eV / (A * e) = 100 MV/cm.
_FARADAY_KJ_PER_MOL_EV: float = 96.48533212331002
KJ_MOL_ANGSTROM_E_TO_MV_CM: float = 100.0 / _FARADAY_KJ_PER_MOL_EV

_SUPPORTED_FIELD_MODES = ("minimum_image", "ewald", "pme")
_SUPPORTED_HBOND_MODES = ("donor_acceptor", "hydrogen_acceptor")
_HBOND_SCRATCH_CAP_BYTES = 16 << 20
_EWALD_SCRATCH_CAP_BYTES = 16 << 20
_GEOMETRY_SCRATCH_CAP_BYTES = 2 << 20
_GEOMETRY_FINITE_BLOCK_ELEMS = 32_768
_GEOMETRY_STAGE_ROWS = 1024
_HBOND_DIST_REFINE_MARGIN = 1e-3
_HBOND_ANGLE_REFINE_MARGIN_DEG = 5e-2
_GEOMETRY_BOND_REL_TOL = 64.0 * float(np.finfo(np.float64).eps)
_DIHEDRAL_COLLINEAR_SIN_TOL = 1.0e-12


@dataclass(frozen=True)
class DCDTrajectoryData:
    """Loaded native binary DCD trajectory with orthorhombic and triclinic cells.

    Attributes:
        positions: Atomic coordinates in Angstrom with shape
            ``(n_frames, n_atoms, 3)`` and dtype ``float32``.
        unit_cell_lengths: Optional per-frame box vector lengths ``(a, b, c)``
            in Angstrom with shape ``(n_frames, 3)`` and dtype ``float64``.
        unit_cell_angles: Optional per-frame box angles
            ``(alpha, beta, gamma)`` in degrees with shape ``(n_frames, 3)``
            and dtype ``float64``.
        cell_matrices: Optional per-frame lower-triangular row-vector cell
            matrices in Angstrom with shape ``(n_frames, 3, 3)`` and dtype
            ``float64``.
        is_orthorhombic: ``True`` when every frame has orthogonal cell vectors
            within ``1e-6`` degrees of 90 degrees, ``False`` when any frame is
            triclinic, or ``None`` when no unit-cell block is present.
        n_frames: Number of coordinate frames in the trajectory.
        n_atoms: Number of atoms per frame.
        istart: Starting simulation step stored in the DCD header.
        nsavc: Coordinate save stride stored in the DCD header.
        nstep: Final step count stored in the DCD header.
        dt: Timestep stored in the DCD header.
        titles: Title strings extracted from the DCD title block.
    """

    positions: np.ndarray
    unit_cell_lengths: np.ndarray | None
    unit_cell_angles: np.ndarray | None
    cell_matrices: np.ndarray | None
    is_orthorhombic: bool | None
    n_frames: int
    n_atoms: int
    istart: int
    nsavc: int
    nstep: int
    dt: float
    titles: tuple[str, ...] = ()

    def cell_for_frame(self, frame: int) -> Cell | None:
        """Build a `Cell` object for a single trajectory frame.

        Args:
            frame: Zero-based frame index (negative indices are supported).

        Returns:
            An orthorhombic or triclinic `Cell` for ``frame``, or ``None`` if
            the DCD file contains no unit-cell records.
        """

        if self.cell_matrices is None or self.unit_cell_lengths is None:
            return None
        if self.is_orthorhombic:
            return Cell.orthorhombic(self.unit_cell_lengths[frame])
        return Cell.triclinic(self.cell_matrices[frame])


@dataclass(frozen=True)
class HBondAnalysisResult:
    """Hydrogen-bond geometry detection result across trajectory frames.

    Attributes:
        contacts: Boolean contact matrix with shape ``(n_frames, n_candidates)``
            where ``True`` marks an active hydrogen bond in that frame.
        triplets: Candidate atom index triplets ``(donor, hydrogen, acceptor)``
            with shape ``(n_candidates, 3)`` and dtype ``int64``.
        occupancy: Fraction of frames in which each candidate triplet is active,
            with shape ``(n_candidates,)`` and dtype ``float64``.
        counts_per_frame: Total number of active hydrogen bonds in each frame,
            with shape ``(n_frames,)`` and dtype ``int64``.
        distance_cutoff: Distance threshold in Angstrom used for detection.
        angle_cutoff_deg: Minimum ``D-H...A`` angle in degrees used for
            detection.
        distance_mode: Distance convention used, either ``"donor_acceptor"`` or
            ``"hydrogen_acceptor"``.
    """

    contacts: np.ndarray
    triplets: np.ndarray
    occupancy: np.ndarray
    counts_per_frame: np.ndarray
    distance_cutoff: float
    angle_cutoff_deg: float
    distance_mode: str


@dataclass(frozen=True)
class ElectricFieldResult:
    """Local electrostatic field evaluated at one or more probe coordinates.

    Attributes:
        field_kj_mol_a_e: Electric field vectors in ``kJ / (mol * A * e)`` with
            shape ``(n_probes, 3)`` for single-frame inputs or
            ``(n_frames, n_probes, 3)`` for multi-frame inputs.
        field_mv_cm: Electric field vectors in ``MV / cm`` with the same shape
            as ``field_kj_mol_a_e``.
        magnitude_mv_cm: Euclidean magnitude of ``field_mv_cm`` with shape
            ``(n_probes,)`` or ``(n_frames, n_probes)``.
        projected_mv_cm: Optional signed axial projection ``E . u_hat`` in
            ``MV / cm`` when ``projection_axes`` is supplied, with shape
            ``(n_probes,)`` or ``(n_frames, n_probes)``. ``None`` otherwise.
        mode: Electrostatics evaluation mode used (``"minimum_image"``,
            ``"ewald"``, or ``"pme"``).
        probe_points: Probe coordinates in Angstrom used for the evaluation,
            with shape ``(n_probes, 3)`` or ``(n_frames, n_probes, 3)``.
    """

    field_kj_mol_a_e: np.ndarray
    field_mv_cm: np.ndarray
    magnitude_mv_cm: np.ndarray
    projected_mv_cm: np.ndarray | None
    mode: str
    probe_points: np.ndarray


def _cell_matrices_from_lengths_angles(
    lengths: np.ndarray,
    angles_deg: np.ndarray,
) -> np.ndarray:
    """Convert ``(T, 3)`` cell lengths and degree angles to lower-triangular matrices."""

    n_frames = int(lengths.shape[0])
    matrices = np.zeros((n_frames, 3, 3), dtype=np.float64)
    for frame_idx in range(n_frames):
        len_a, len_b, len_c = (
            float(lengths[frame_idx, 0]),
            float(lengths[frame_idx, 1]),
            float(lengths[frame_idx, 2]),
        )
        if not (
            np.isfinite(len_a)
            and np.isfinite(len_b)
            and np.isfinite(len_c)
            and len_a > 0.0
            and len_b > 0.0
            and len_c > 0.0
        ):
            msg = "DCD unit-cell lengths must be finite and positive"
            raise ValueError(msg)
        alpha_deg, beta_deg, gamma_deg = (
            float(angles_deg[frame_idx, 0]),
            float(angles_deg[frame_idx, 1]),
            float(angles_deg[frame_idx, 2]),
        )
        if not (
            np.isfinite(alpha_deg)
            and np.isfinite(beta_deg)
            and np.isfinite(gamma_deg)
            and 0.0 < alpha_deg < 180.0
            and 0.0 < beta_deg < 180.0
            and 0.0 < gamma_deg < 180.0
        ):
            msg = "DCD unit-cell angles must be finite and lie strictly in (0, 180) degrees"
            raise ValueError(msg)
        cos_alpha = 0.0 if abs(alpha_deg - 90.0) < 1e-12 else float(np.cos(np.radians(alpha_deg)))
        cos_beta = 0.0 if abs(beta_deg - 90.0) < 1e-12 else float(np.cos(np.radians(beta_deg)))
        if abs(gamma_deg - 90.0) < 1e-12:
            cos_gamma = 0.0
            sin_gamma = 1.0
        else:
            gamma_rad = float(np.radians(gamma_deg))
            cos_gamma = float(np.cos(gamma_rad))
            sin_gamma = float(np.sin(gamma_rad))
        if sin_gamma <= 0.0:
            msg = "DCD unit-cell gamma angle must lie strictly in (0, 180) degrees"
            raise ValueError(msg)
        cx = len_c * cos_beta
        cy = len_c * (cos_alpha - cos_beta * cos_gamma) / sin_gamma
        cz_sq = len_c * len_c - cx * cx - cy * cy
        if not np.isfinite(cz_sq) or cz_sq <= 0.0:
            msg = "DCD unit-cell angles do not define a positive-volume box"
            raise ValueError(msg)
        matrices[frame_idx, 0, 0] = len_a
        matrices[frame_idx, 1, 0] = len_b * cos_gamma
        matrices[frame_idx, 1, 1] = len_b * sin_gamma
        matrices[frame_idx, 2, 0] = cx
        matrices[frame_idx, 2, 1] = cy
        matrices[frame_idx, 2, 2] = sqrt(cz_sq)
    return matrices


def read_dcd_trajectory(path: str | Path) -> DCDTrajectoryData:
    """Read a native binary CHARMM/NAMD/OpenMM DCD trajectory file.

    Supports trajectories with no unit cell, orthorhombic unit cells, and
    triclinic unit cells stored in either CHARMM cosine form
    ``[A, cos(gamma), B, cos(beta), cos(alpha), C]`` or degree-angle form
    ``[A, gamma_deg, B, beta_deg, alpha_deg, C]``.

    Args:
        path: Filesystem path to the ``.dcd`` trajectory file.

    Returns:
        A `DCDTrajectoryData` record containing ``(n_frames, n_atoms, 3)``
        coordinates, parsed header metadata, and optional ``(n_frames, 3)``
        cell lengths, ``(n_frames, 3)`` angles, and ``(n_frames, 3, 3)``
        lower-triangular row-vector cell matrices.

    Raises:
        ValueError: If the binary DCD header, records, or unit-cell parameters
            are malformed or define a non-positive volume.
    """

    from mlx_atomistic.io import read_dcd_frames

    raw = read_dcd_frames(path)
    if raw.unit_cell_lengths is None or raw.unit_cell_angles is None:
        cell_matrices = None
        is_orthorhombic: bool | None = None
    else:
        cell_matrices = _cell_matrices_from_lengths_angles(
            raw.unit_cell_lengths,
            raw.unit_cell_angles,
        )
        is_orthorhombic = bool(
            raw.unit_cell_angles.size == 0
            or np.allclose(raw.unit_cell_angles, 90.0, atol=1e-6)
        )
    return DCDTrajectoryData(
        positions=raw.positions,
        unit_cell_lengths=raw.unit_cell_lengths,
        unit_cell_angles=raw.unit_cell_angles,
        cell_matrices=cell_matrices,
        is_orthorhombic=is_orthorhombic,
        n_frames=raw.n_frames,
        n_atoms=raw.n_atoms,
        istart=raw.istart,
        nsavc=raw.nsavc,
        nstep=raw.nstep,
        dt=raw.dt,
        titles=raw.titles,
    )


def _normalize_positions(positions: Any) -> tuple[np.ndarray, bool]:
    """Return ``(positions_3d, is_single_frame)`` with dtype float64."""

    arr = np.asarray(positions, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape[1] != 3:
            msg = "single-frame positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        if not np.all(np.isfinite(arr)):
            msg = "positions must be finite"
            raise ValueError(msg)
        return arr[None, :, :], True
    if arr.ndim == 3:
        if arr.shape[2] != 3:
            msg = "multi-frame positions must have shape (n_frames, n_atoms, 3)"
            raise ValueError(msg)
        if not np.all(np.isfinite(arr)):
            msg = "positions must be finite"
            raise ValueError(msg)
        return arr, False
    msg = "positions must have shape (n_atoms, 3) or (n_frames, n_atoms, 3)"
    raise ValueError(msg)


def _validate_cell_matrix(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Validate one ``(3, 3)`` row-vector cell matrix and precompute its inverse."""

    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        msg = "cell matrix must be finite with shape (3, 3)"
        raise ValueError(msg)
    det = float(np.linalg.det(matrix))
    if not np.isfinite(det) or det <= 0.0:
        msg = "cell matrix must have a positive non-singular determinant"
        raise ValueError(msg)
    off_diag = matrix - np.diag(np.diag(matrix))
    is_ortho = bool(np.allclose(off_diag, 0.0, atol=1e-7) and np.all(np.diag(matrix) > 0.0))
    inv_matrix = np.diag(1.0 / np.diag(matrix)) if is_ortho else np.linalg.inv(matrix)
    return matrix, inv_matrix, is_ortho


def _normalize_cells(
    cell: Any,
    n_frames: int,
    *,
    is_single_frame: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Normalize static or per-frame cell input to ``(T, 3, 3)`` arrays."""

    if cell is None:
        return None

    if isinstance(cell, Cell):
        mat, inv_mat, is_ortho = _validate_cell_matrix(np.asarray(cell.matrix, dtype=np.float64))
        matrices = np.broadcast_to(mat, (n_frames, 3, 3)).copy()
        inv_matrices = np.broadcast_to(inv_mat, (n_frames, 3, 3)).copy()
        ortho_flags = np.full((n_frames,), is_ortho, dtype=bool)
        return matrices, inv_matrices, ortho_flags

    if isinstance(cell, Sequence) and len(cell) > 0 and isinstance(cell[0], Cell):
        if len(cell) != n_frames:
            msg = f"sequence of Cell objects has length {len(cell)}, expected {n_frames}"
            raise ValueError(msg)
        matrices = np.empty((n_frames, 3, 3), dtype=np.float64)
        inv_matrices = np.empty((n_frames, 3, 3), dtype=np.float64)
        ortho_flags = np.empty((n_frames,), dtype=bool)
        for frame_idx, item in enumerate(cell):
            if not isinstance(item, Cell):
                msg = "all items in a Cell sequence must be Cell instances"
                raise TypeError(msg)
            mat, inv_mat, is_ortho = _validate_cell_matrix(
                np.asarray(item.matrix, dtype=np.float64)
            )
            matrices[frame_idx] = mat
            inv_matrices[frame_idx] = inv_mat
            ortho_flags[frame_idx] = is_ortho
        return matrices, inv_matrices, ortho_flags

    arr = np.asarray(cell, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape != (3,) or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
            msg = "orthorhombic cell lengths must be finite positive values with shape (3,)"
            raise ValueError(msg)
        mat = np.diag(arr)
        inv_mat = np.diag(1.0 / arr)
        return (
            np.broadcast_to(mat, (n_frames, 3, 3)).copy(),
            np.broadcast_to(inv_mat, (n_frames, 3, 3)).copy(),
            np.ones((n_frames,), dtype=bool),
        )

    if arr.ndim == 2:
        if arr.shape[1] != 3:
            msg = "2D cell input must have shape (3, 3) or (n_frames, 3)"
            raise ValueError(msg)
        treat_as_per_frame_lengths = False
        if arr.shape[0] == 3:
            if not is_single_frame and n_frames == 3 and np.all(arr > 0.0):
                if not np.isfinite(arr).all():
                    raise ValueError("cell entries must be finite")
                # Only a positive determinant permits both readings. Compute its
                # sign exactly here so roundoff cannot turn singular lengths into a cell.
                a, b, c, d, e, f, g, h, i = map(Fraction, arr.flat)
                det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
                if det <= 0:
                    treat_as_per_frame_lengths = True
                else:
                    msg = (
                        "ambiguous all-positive (3, 3) cell array for a 3-frame trajectory. "
                        "Pass Cell.triclinic(matrix) or shape (3, 3, 3) for a triclinic cell, "
                        "or a sequence of Cell objects for per-frame orthorhombic lengths."
                    )
                    raise ValueError(msg)
        else:
            if is_single_frame:
                msg = (
                    "single-frame 2D cell input must have shape (3, 3), "
                    f"got {arr.shape}. Pass a 1D (3,) length vector for orthorhombic lengths."
                )
                raise ValueError(msg)
            if arr.shape[0] != n_frames:
                msg = f"per-frame cell lengths must have shape ({n_frames}, 3), got {arr.shape}"
                raise ValueError(msg)
            treat_as_per_frame_lengths = True

        if treat_as_per_frame_lengths:
            if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
                msg = "per-frame orthorhombic cell lengths must be finite and positive"
                raise ValueError(msg)
            matrices = np.zeros((n_frames, 3, 3), dtype=np.float64)
            inv_matrices = np.zeros((n_frames, 3, 3), dtype=np.float64)
            for axis in range(3):
                matrices[:, axis, axis] = arr[:, axis]
                inv_matrices[:, axis, axis] = 1.0 / arr[:, axis]
            return matrices, inv_matrices, np.ones((n_frames,), dtype=bool)

        mat, inv_mat, is_ortho = _validate_cell_matrix(arr)
        return (
            np.broadcast_to(mat, (n_frames, 3, 3)).copy(),
            np.broadcast_to(inv_mat, (n_frames, 3, 3)).copy(),
            np.full((n_frames,), is_ortho, dtype=bool),
        )

    if arr.ndim == 3:
        if arr.shape != (n_frames, 3, 3):
            msg = f"per-frame cell matrices must have shape ({n_frames}, 3, 3), got {arr.shape}"
            raise ValueError(msg)
        matrices = np.empty((n_frames, 3, 3), dtype=np.float64)
        inv_matrices = np.empty((n_frames, 3, 3), dtype=np.float64)
        ortho_flags = np.empty((n_frames,), dtype=bool)
        for frame_idx in range(n_frames):
            mat, inv_mat, is_ortho = _validate_cell_matrix(arr[frame_idx])
            matrices[frame_idx] = mat
            inv_matrices[frame_idx] = inv_mat
            ortho_flags[frame_idx] = is_ortho
        return matrices, inv_matrices, ortho_flags

    msg = "cell must be a Cell, (3,), (3, 3), (n_frames, 3), or (n_frames, 3, 3)"
    raise ValueError(msg)


def _image_cells(
    cells: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return normalized cells with vectors in which the shortest image is easy to find.

    They span the same lattice. Use them only for displacements between images, never to wrap
    positions into the cell that the caller declared.
    """

    if cells is None or np.all(cells[2]):
        return cells
    return *compact_cells(*cells), cells[2]


def _minimum_image_single(
    displacement: np.ndarray,
    matrix: np.ndarray,
    inv_matrix: np.ndarray,
    is_orthorhombic: bool,
) -> np.ndarray:
    """Return the shortest images of ``(..., 3)`` vectors in a cell from `_image_cells`."""

    if displacement.size == 0:
        return displacement
    if is_orthorhombic:
        lengths = np.diag(matrix)
        return displacement - np.round(displacement / lengths) * lengths
    return shortest_images(displacement, matrix, inv_matrix)


def _minimum_image_frames(
    displacements: np.ndarray,
    cells: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    """Return the shortest images of ``(T, ..., 3)`` vectors in cells from `_image_cells`."""

    if cells is None or displacements.size == 0:
        return displacements
    matrices, inv_matrices, ortho_flags = cells
    out = np.empty_like(displacements, dtype=np.float64)
    for frame_idx in range(displacements.shape[0]):
        out[frame_idx] = _minimum_image_single(
            displacements[frame_idx],
            matrices[frame_idx],
            inv_matrices[frame_idx],
            bool(ortho_flags[frame_idx]),
        )
    return out


def _normalize_bonds(bonds: Any, n_atoms: int) -> np.ndarray:
    """Validate covalent bond pairs and return ``(M, 2)`` int64 array."""

    if bonds is None:
        return np.empty((0, 2), dtype=np.int64)
    arr = np.asarray(bonds, dtype=np.int64)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        msg = "bonds must have shape (n_bonds, 2)"
        raise ValueError(msg)
    if np.any(arr < 0) or np.any(arr >= n_atoms):
        msg = f"bond atom indices must lie in [0, {n_atoms})"
        raise ValueError(msg)
    return arr


def _normalize_molecule_ids(molecule_ids: Any, n_atoms: int) -> np.ndarray | None:
    """Validate optional per-atom molecule IDs with shape ``(n_atoms,)``."""

    if molecule_ids is None:
        return None
    arr = np.asarray(molecule_ids, dtype=np.int64)
    if arr.shape != (n_atoms,):
        msg = f"molecule_ids must have shape ({n_atoms},), got {arr.shape}"
        raise ValueError(msg)
    return arr


def _build_molecule_spanning_levels(
    n_atoms: int,
    bonds_arr: np.ndarray,
    mol_ids: np.ndarray | None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[np.ndarray]]:
    """Build BFS spanning-forest edge levels and molecule index lists."""

    adjacency: list[list[int]] = [[] for _ in range(n_atoms)]
    for atom_a, atom_b in bonds_arr:
        u = int(atom_a)
        v = int(atom_b)
        if u == v:
            continue
        if mol_ids is not None and mol_ids[u] != mol_ids[v]:
            msg = f"bond ({u}, {v}) connects atoms with different molecule_ids"
            raise ValueError(msg)
        adjacency[u].append(v)
        adjacency[v].append(u)

    visited = np.zeros(n_atoms, dtype=bool)
    level_parents: list[list[int]] = []
    level_children: list[list[int]] = []
    components: list[np.ndarray] = []

    def _run_bfs_from(root: int, *, start_depth: int = 0) -> list[int]:
        visited[root] = True
        queue: deque[tuple[int, int]] = deque([(root, start_depth)])
        member_atoms = [root]
        while queue:
            u, depth = queue.popleft()
            for v in adjacency[u]:
                if not visited[v]:
                    visited[v] = True
                    member_atoms.append(v)
                    while len(level_parents) <= depth:
                        level_parents.append([])
                        level_children.append([])
                    level_parents[depth].append(u)
                    level_children[depth].append(v)
                    queue.append((v, depth + 1))
        return member_atoms

    if mol_ids is None:
        for atom_idx in range(n_atoms):
            if not visited[atom_idx]:
                members = _run_bfs_from(atom_idx)
                components.append(np.asarray(members, dtype=np.int64))
    else:
        ordered_mol_ids: list[int] = []
        mol_groups: dict[int, list[int]] = {}
        for atom_idx in range(n_atoms):
            mid = int(mol_ids[atom_idx])
            if mid not in mol_groups:
                ordered_mol_ids.append(mid)
                mol_groups[mid] = []
            mol_groups[mid].append(atom_idx)
        for mid in ordered_mol_ids:
            atoms_in_mol = mol_groups[mid]
            anchor = atoms_in_mol[0]
            _run_bfs_from(anchor)
            for atom_idx in atoms_in_mol:
                if not visited[atom_idx]:
                    if not level_parents:
                        level_parents.append([])
                        level_children.append([])
                    level_parents[0].append(anchor)
                    level_children[0].append(atom_idx)
                    _run_bfs_from(atom_idx, start_depth=1)
            components.append(np.asarray(atoms_in_mol, dtype=np.int64))

    levels = [
        (np.asarray(parents, dtype=np.int64), np.asarray(children, dtype=np.int64))
        for parents, children in zip(level_parents, level_children, strict=True)
    ]
    return levels, components


def unwrap_molecules(
    positions: Any,
    bonds: Any,
    cell: Any = None,
    *,
    molecule_ids: Any = None,
) -> np.ndarray:
    """Unwrap covalently bonded molecules across periodic boundaries.

    Builds a breadth-first spanning forest over the covalent bond graph and
    reconstructs each connected component using exact minimum-image bond
    displacements. Supports orthorhombic and triclinic cells in static or
    per-frame form.

    Args:
        positions: Atomic coordinates with shape ``(n_atoms, 3)`` or
            ``(n_frames, n_atoms, 3)``.
        bonds: Covalent bond index pairs with shape ``(n_bonds, 2)``. May be
            empty when ``molecule_ids`` groups atoms directly.
        cell: Optional periodic cell as a `Cell`, sequence of `Cell`, ``(3,)``
            lengths, ``(3, 3)`` matrix, ``(n_frames, 3)`` lengths, or
            ``(n_frames, 3, 3)`` matrices. Defaults to ``None`` (no periodic
            wrapping is undone).
        molecule_ids: Optional 1D integer array of length ``n_atoms`` assigning
            each atom to a molecule. Defaults to ``None``.

    Returns:
        Unwrapped coordinates as a ``float64`` array with the same shape as
        ``positions``.

    Raises:
        ValueError: If coordinate, bond, cell, or ``molecule_ids`` inputs are
            malformed or if a bond crosses distinct ``molecule_ids``.
    """

    pos_3d, is_single = _normalize_positions(positions)
    n_frames, n_atoms, _ = pos_3d.shape
    bonds_arr = _normalize_bonds(bonds, n_atoms)
    mol_ids = _normalize_molecule_ids(molecule_ids, n_atoms)
    cells = _image_cells(_normalize_cells(cell, n_frames, is_single_frame=is_single))

    levels, _ = _build_molecule_spanning_levels(n_atoms, bonds_arr, mol_ids)
    unwrapped = pos_3d.copy()
    if cells is None:
        return unwrapped[0] if is_single else unwrapped

    for parents, children in levels:
        raw_disp = pos_3d[:, children, :] - pos_3d[:, parents, :]
        mic_disp = _minimum_image_frames(raw_disp, cells)
        unwrapped[:, children, :] = unwrapped[:, parents, :] + mic_disp
    return unwrapped[0] if is_single else unwrapped


def wrap_molecules_to_box(
    positions: Any,
    bonds: Any = None,
    cell: Any = None,
    *,
    molecule_ids: Any = None,
    center: Any = None,
) -> np.ndarray:
    """Wrap whole molecules into the primary periodic box without breaking bonds.

    Each molecule is first made whole via `unwrap_molecules`, then translated by
    an integer lattice vector so its geometric center lies inside the target
    periodic box. All intramolecular bond lengths remain invariant.

    Args:
        positions: Atomic coordinates with shape ``(n_atoms, 3)`` or
            ``(n_frames, n_atoms, 3)``.
        bonds: Optional covalent bond index pairs with shape ``(n_bonds, 2)``.
            Defaults to ``None``.
        cell: Periodic cell as a `Cell`, sequence of `Cell`, ``(3,)`` lengths,
            ``(3, 3)`` matrix, ``(n_frames, 3)`` lengths, or
            ``(n_frames, 3, 3)`` matrices. Required.
        molecule_ids: Optional 1D integer array of length ``n_atoms`` assigning
            each atom to a molecule. Defaults to ``None``.
        center: Optional target Cartesian box center with shape ``(3,)`` or
            ``(n_frames, 3)``. When ``None``, molecules are wrapped so their
            geometric centers lie in fractional ``[0, 1)^3``. When provided,
            molecule centers are wrapped into fractional ``[-0.5, 0.5)^3``
            around ``center``. Defaults to ``None``.

    Returns:
        Imaged coordinates as a ``float64`` array with the same shape as
        ``positions``.

    Raises:
        ValueError: If ``cell`` is ``None`` or any input shape is invalid.
    """

    if cell is None:
        msg = "cell is required to wrap molecules into the periodic box"
        raise ValueError(msg)
    pos_3d, is_single = _normalize_positions(positions)
    n_frames, n_atoms, _ = pos_3d.shape
    bonds_arr = _normalize_bonds(bonds, n_atoms)
    mol_ids = _normalize_molecule_ids(molecule_ids, n_atoms)
    cells = _normalize_cells(cell, n_frames, is_single_frame=is_single)
    assert cells is not None
    matrices, inv_matrices, _ = cells

    center_frames: np.ndarray | None = None
    if center is not None:
        center_arr = np.asarray(center, dtype=np.float64)
        if not np.all(np.isfinite(center_arr)):
            msg = "center must contain finite coordinates"
            raise ValueError(msg)
        if center_arr.shape == (3,):
            center_frames = np.broadcast_to(center_arr, (n_frames, 3))
        elif not is_single and center_arr.shape == (n_frames, 3):
            center_frames = center_arr
        else:
            msg = f"center must have shape (3,) or ({n_frames}, 3), got {center_arr.shape}"
            raise ValueError(msg)

    levels, components = _build_molecule_spanning_levels(n_atoms, bonds_arr, mol_ids)
    image_cells = _image_cells(cells)
    wrapped = pos_3d.copy()
    for parents, children in levels:
        raw_disp = pos_3d[:, children, :] - pos_3d[:, parents, :]
        mic_disp = _minimum_image_frames(raw_disp, image_cells)
        wrapped[:, children, :] = wrapped[:, parents, :] + mic_disp

    if n_atoms == 0:
        return wrapped[0] if is_single else wrapped

    # Fast path when every atom is an independent 1-atom molecule.
    if len(components) == n_atoms:
        for frame_idx in range(n_frames):
            mat = matrices[frame_idx]
            inv_mat = inv_matrices[frame_idx]
            coords = wrapped[frame_idx]
            if center_frames is None:
                shift_int = np.floor(coords @ inv_mat)
            else:
                shift_int = np.floor((coords - center_frames[frame_idx]) @ inv_mat + 0.5)
            wrapped[frame_idx] = coords - shift_int @ mat
        return wrapped[0] if is_single else wrapped

    n_mols = len(components)
    atom_to_mol = np.empty(n_atoms, dtype=np.int64)
    mol_sizes = np.empty(n_mols, dtype=np.float64)
    for mol_idx, atom_indices in enumerate(components):
        atom_to_mol[atom_indices] = mol_idx
        mol_sizes[mol_idx] = float(len(atom_indices))

    for frame_idx in range(n_frames):
        mat = matrices[frame_idx]
        inv_mat = inv_matrices[frame_idx]
        coords = wrapped[frame_idx]
        mol_centers = np.zeros((n_mols, 3), dtype=np.float64)
        np.add.at(mol_centers, atom_to_mol, coords)
        mol_centers /= mol_sizes[:, None]
        if center_frames is None:
            shift_int = np.floor(mol_centers @ inv_mat)
        else:
            shift_int = np.floor((mol_centers - center_frames[frame_idx]) @ inv_mat + 0.5)
        mol_shifts = shift_int @ mat
        wrapped[frame_idx] = coords - mol_shifts[atom_to_mol]

    return wrapped[0] if is_single else wrapped


def _resolve_atom_indices(atom_indices: Any, n_atoms: int) -> np.ndarray:
    if atom_indices is None:
        return np.arange(n_atoms, dtype=np.int64)
    return _normalize_atom_selectors(
        atom_indices,
        width=1,
        n_atoms=n_atoms,
        name="atom_indices",
        shape_label="n_selected",
        item_label="selected",
    )[:, 0]


def _resolve_weights(weights: Any, *, n_atoms: int, selected_indices: np.ndarray) -> np.ndarray:
    """Normalize in the selected order without overflowing a sum of large masses."""
    if weights is None:
        return np.full(selected_indices.size, 1.0 / selected_indices.size)
    if _is_plain_sequence(weights):
        arr = np.empty(len(weights), dtype=np.float64)
        for i in range(len(weights)):
            value = weights[i]
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise ValueError("weights must be real numbers")
            try:
                arr[i] = value
            except OverflowError:
                raise ValueError("weights must fit in float64") from None
    else:
        if isinstance(weights, mx.array) and weights.dtype == mx.bfloat16:
            weights = weights.astype(mx.float32)
        arr = np.asarray(weights)
    if arr.dtype.kind not in "iuf":
        raise ValueError("weights must be real numbers")
    for start in range(0, len(arr), _GEOMETRY_FINITE_BLOCK_ELEMS):
        piece = arr[start : start + _GEOMETRY_FINITE_BLOCK_ELEMS]
        if not np.isfinite(piece).all() or np.any(piece < 0):
            raise ValueError("weights must be finite and non-negative")
    selected = arr[selected_indices] if arr.size == n_atoms else arr
    values = np.array(selected, dtype=np.float64, copy=True)
    largest = float(np.max(values))
    if not 0.0 < largest < np.inf:
        raise ValueError("weights must have a strictly positive sum and fit in float64")
    values /= largest
    values /= values.sum()
    return values


@dataclass(frozen=True, slots=True)
class _StructureInputs:
    positions: np.ndarray
    indices: np.ndarray
    weights: np.ndarray
    reference: np.ndarray | None
    single: bool
    block_size: int

    def blocks(self) -> Iterator[tuple[slice, np.ndarray]]:
        for start in range(0, len(self.positions), self.block_size):
            span = slice(start, start + self.block_size)
            yield span, np.asarray(self.positions[span, self.indices], dtype=np.float64)


def _prepare_structures(
    positions: Any,
    atom_indices: Any,
    *,
    operation: Literal["kabsch", "rmsd", "rmsf", "rg"],
    align: bool,
    reference: Any = None,
    weights: Any = None,
) -> _StructureInputs:
    """Inspect shapes and admit all retained arrays and one block of working storage."""
    frames, atoms, single, staging, integer = _inspect_geometry_positions(positions)
    if not atoms:
        raise ValueError("positions must contain at least one atom")
    if operation == "rmsf" and (single or not frames):
        raise ValueError("compute_rmsf requires nonempty positions of shape (n_frames, n_atoms, 3)")
    count = atoms
    if atom_indices is not None:
        count = _peek_selector_count(
            atom_indices, width=1, name="atom_indices", shape_label="n_selected"
        )
    if not count:
        raise ValueError("atom_indices must be non-empty")
    staging += _geometry_validation_bytes(frames, atoms, integer, None)
    if reference is None and operation in ("kabsch", "rmsd"):
        raise ValueError("reference must be a 2D array of coordinates")
    if reference is not None:
        _, n_ref, ref_single, ref_bytes, ref_integer = _inspect_geometry_positions(reference)
        if not ref_single or n_ref not in (atoms, count):
            raise ValueError("reference must have one row per atom or per selected atom")
        staging += ref_bytes + _geometry_validation_bytes(1, n_ref, ref_integer, None)
    if weights is not None:
        if isinstance(weights, (np.ndarray, mx.array)):
            shape = weights.shape
        elif _is_plain_sequence(weights):
            shape = (len(weights),)
        else:
            raise ValueError("weights must be a 1D array or sequence")
        if shape not in ((atoms,), (count,)):
            raise ValueError(f"weights must be a 1D array of length {count} or {atoms}")
        if not isinstance(weights, np.ndarray):
            staging += 8 * shape[0]

    # Retain indices, weights, selected reference and RMSF means. Frame scratch
    # includes selected coordinates, centered copies, residuals and batched 3x3 SVD.
    retained = (192 if operation == "rmsf" else 96) * count
    per_frame = 144 * count + 1024 if align else 96 * count + 128
    outputs = 8 * (count if operation == "rmsf" else frames)
    if operation == "kabsch":
        outputs += frames * (24 * atoms + 96)
        per_frame += 24 * atoms
    block_size = max(1, min(frames, _GEOMETRY_SCRATCH_CAP_BYTES // per_frame))
    # Allow fixed space for NumPy's strided buffers and LAPACK scratch.
    scratch = min(frames, block_size) * per_frame + (128 << 10)
    _admission.admit(additional_bytes=staging + retained + outputs + scratch)

    raw, _ = _materialize_geometry_positions(
        positions, n_frames=frames, n_atoms=atoms, is_single=single
    )
    _validate_positions_finite_bounded(raw)
    idx = _resolve_atom_indices(atom_indices, atoms)
    norm_w = _resolve_weights(weights, n_atoms=atoms, selected_indices=idx)
    target = None
    if reference is not None:
        ref, _ = _materialize_geometry_positions(
            reference, n_frames=1, n_atoms=n_ref, is_single=True
        )
        _validate_positions_finite_bounded(ref)
        target = np.asarray(ref[0, idx] if n_ref == atoms else ref[0], dtype=np.float64)
    # Zero-weight sites must not set the scale of either centered structure.
    if weights is not None and np.any(norm_w == 0):
        keep = norm_w > 0
        idx, norm_w = idx[keep], norm_w[keep]
        if target is not None:
            target = target[keep]
    return _StructureInputs(raw, idx, norm_w, target, single, block_size)


def _centered(
    points: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep the centroid as a site and a small offset to preserve local differences."""
    origin = points[..., np.argmax(weights), :]
    local = points - origin[..., None, :]
    offset = np.einsum("...ki,k->...i", local, weights)
    local -= offset[..., None, :]
    return local, origin, offset


def _unit_extent(points: np.ndarray) -> np.ndarray:
    scale = np.max(np.abs(points), axis=(-2, -1), keepdims=True)
    return points / np.where(scale > 0.0, scale, 1.0)


def _kabsch_rotation(
    mobile: np.ndarray, reference: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    """Fit centered coordinates in float64 using the caller's admitted workspace."""
    target = _unit_extent(reference)
    if weights is not None:
        target *= weights[:, None]
    cov = _unit_extent(mobile).swapaxes(-1, -2) @ target
    u, _, vt = np.linalg.svd(cov)
    v = vt.swapaxes(-1, -2)
    ut = u.swapaxes(-1, -2)
    signs = np.where(np.linalg.det(v @ ut) < 0, -1.0, 1.0)
    v[..., :, 2] *= signs[..., None]
    rotation = v @ ut
    # A single effective site or a constant structure supplies no orientation.
    rotation[np.all(cov == 0.0, axis=(-2, -1))] = np.eye(3)
    return rotation


def _weighted_rms(vectors: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Combine lengths without squaring quantities in the original units."""
    lengths = np.hypot.reduce(vectors, axis=-1)
    return np.hypot.reduce(lengths * np.sqrt(weights), axis=-1)


def _fit_block(
    points: np.ndarray, target: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return centered residuals and the transform onto a centered target."""
    centered, origin, offset = _centered(points, weights)
    rotation = _kabsch_rotation(centered, target, weights)
    residual = centered @ rotation.swapaxes(-1, -2)
    residual -= target
    return residual, rotation, origin, offset


def _residual_blocks(
    inputs: _StructureInputs, target: np.ndarray, align: bool
) -> Iterator[tuple[slice, np.ndarray]]:
    for span, points in inputs.blocks():
        residuals = _fit_block(points, target, inputs.weights)[0] if align else points - target
        yield span, residuals


def kabsch_align(
    mobile: Any,
    reference: Any,
    *,
    weights: Any = None,
    atom_indices: Any = None,
) -> tuple[np.ndarray, float | np.ndarray, np.ndarray, np.ndarray]:
    """Superpose mobile coordinates onto a reference structure via Kabsch SVD.

    Computes the optimal proper rotation ``rotation`` with ``det(rotation) = +1``
    and translation ``translation`` such that
    ``aligned = mobile @ rotation.T + translation`` minimizes the weighted RMSD
    over ``atom_indices``. Equivalent to ``rotation @ p + translation`` for
    column vectors ``p``.

    The fit and RMSD use centered float64 coordinates. At large absolute
    origins, rounding the returned coordinates and translations can lose
    detail that remains present in the centered residuals.

    Args:
        mobile: Mobile coordinates with shape ``(n_atoms, 3)`` or
            ``(n_frames, n_atoms, 3)``.
        reference: Reference coordinates with shape ``(n_atoms, 3)``, or
            ``(len(atom_indices), 3)`` when ``atom_indices`` is provided.
        weights: Optional non-negative alignment weights with length
            ``len(atom_indices)`` or ``n_atoms``. Defaults to uniform weights.
        atom_indices: Optional nonempty 1D sequence of integer indices used to fit the
            rigid-body transform and evaluate the RMSD. The fitted transform is
            still applied to all ``n_atoms`` atoms in ``mobile``. Defaults to
            ``None`` (all atoms).

    Returns:
        Tuple ``(aligned, rmsd, rotation, translation)`` where:
        ``aligned`` has the same shape as ``mobile``,
        ``rmsd`` is a scalar ``float`` for single-frame input or a ``(n_frames,)``
        array for multi-frame input,
        ``rotation`` has shape ``(3, 3)`` or ``(n_frames, 3, 3)`` with
        ``det == +1``, and
        ``translation`` has shape ``(3,)`` or ``(n_frames, 3)``.

    Raises:
        ValueError: If coordinate shapes, indices, or weights are invalid.
        MemoryError: If the shared budget refuses the output or fit workspace.
    """

    data = _prepare_structures(
        mobile, atom_indices, operation="kabsch", align=True, reference=reference, weights=weights
    )
    assert data.reference is not None
    target, ref_origin, ref_offset = _centered(data.reference, data.weights)
    n_frames = len(data.positions)
    aligned = np.empty(data.positions.shape, dtype=np.float64)
    rmsds = np.empty(n_frames)
    rotations = np.empty((n_frames, 3, 3))
    translations = np.empty((n_frames, 3))
    for span, selected in data.blocks():
        residual, rotation, origin, offset = _fit_block(selected, target, data.weights)
        rmsds[span] = _weighted_rms(residual, data.weights)
        rotations[span] = rotation
        translations[span] = ref_origin - np.einsum("ti,tji->tj", origin, rotation)
        translations[span] += ref_offset - np.einsum("ti,tji->tj", offset, rotation)
        local = np.array(data.positions[span], dtype=np.float64, copy=True)
        local -= origin[:, None, :]
        local -= offset[:, None, :]
        np.matmul(local, rotation.swapaxes(-1, -2), out=aligned[span])
        aligned[span] += ref_offset
        aligned[span] += ref_origin
        del local
    if data.single:
        return aligned[0], float(rmsds[0]), rotations[0], translations[0]
    return aligned, rmsds, rotations, translations


def compute_rmsd(
    positions: Any,
    reference: Any,
    *,
    atom_indices: Any = None,
    align: bool = True,
    weights: Any = None,
) -> float | np.ndarray:
    """Compute root-mean-square deviation against a reference structure.

    Args:
        positions: Coordinates with shape ``(n_atoms, 3)`` or
            ``(n_frames, n_atoms, 3)``.
        reference: Reference coordinates with shape ``(n_atoms, 3)``, or
            ``(len(atom_indices), 3)`` when ``atom_indices`` is provided.
        atom_indices: Optional nonempty 1D sequence of integer indices. Defaults to ``None``.
        align: When ``True``, perform optimal Kabsch rigid-body alignment before
            computing RMSD. When ``False``, compute RMSD directly without
            superposition. Defaults to ``True``.
        weights: Optional non-negative weights with length
            ``len(atom_indices)`` or ``n_atoms``. Defaults to uniform weights.

    Returns:
        Scalar ``float`` RMSD for single-frame input, or a ``(n_frames,)``
        ``float64`` array for multi-frame input.

    Raises:
        ValueError: If coordinate shapes, indices, or weights are invalid.
        MemoryError: If the shared budget refuses the output or fit workspace.
    """

    data = _prepare_structures(
        positions, atom_indices, operation="rmsd", align=align, reference=reference, weights=weights
    )
    assert data.reference is not None
    target = _centered(data.reference, data.weights)[0] if align else data.reference
    rmsds = np.empty(len(data.positions))
    for span, diff in _residual_blocks(data, target, align):
        rmsds[span] = _weighted_rms(diff, data.weights)
    return float(rmsds[0]) if data.single else rmsds


def compute_rmsf(
    positions: Any,
    *,
    reference: Any = None,
    atom_indices: Any = None,
    align: bool = True,
) -> np.ndarray:
    """Compute per-atom root-mean-square fluctuation across a trajectory.

    When ``reference`` is ``None``, fluctuations are measured relative to the
    time-averaged coordinates across all frames (after aligning frames to frame
    0 and refining onto the mean structure when ``align=True``). When
    ``reference`` is provided, fluctuations are measured relative to
    ``reference`` (after Kabsch alignment to ``reference`` when ``align=True``).

    Args:
        positions: Multi-frame coordinates with shape ``(n_frames, n_atoms, 3)``.
        reference: Optional reference coordinates with shape ``(n_atoms, 3)`` or
            ``(len(atom_indices), 3)``. Defaults to ``None``.
        atom_indices: Optional nonempty 1D sequence of integer indices. Defaults to ``None``.
        align: When ``True``, Kabsch-align frames before computing fluctuations.
            Defaults to ``True``.

    Returns:
        Per-atom RMSF array with shape ``(n_selected,)`` and dtype ``float64``.

    Raises:
        ValueError: If the trajectory is empty or the coordinates or selection are invalid.
        MemoryError: If the shared budget refuses the output or fit workspace.
    """

    data = _prepare_structures(
        positions, atom_indices, operation="rmsf", align=align, reference=reference
    )
    n_frames = len(data.positions)
    target = data.reference
    if target is None:
        if n_frames == 1:
            return np.zeros(data.indices.size)
        target = np.asarray(data.positions[0, data.indices], dtype=np.float64)
    if align:
        target = _centered(target, data.weights)[0]
        if reference is None:
            # First fit to frame zero. Refine against the mean in that local frame.
            shift = np.zeros_like(target)
            for _, residual in _residual_blocks(data, target, True):
                shift += residual.sum(axis=0)
            target = _centered(target + shift / n_frames, data.weights)[0]

    # Combine within-block and between-block sums of squares about the running
    # mean. Keep their square roots to avoid overflow when the length unit changes.
    lengths = np.zeros(data.indices.size)
    mean = np.zeros_like(target)
    seen = 0
    for _, residual in _residual_blocks(data, target, align):
        if reference is None:
            count = len(residual)
            block_mean = residual.mean(axis=0)
            residual -= block_mean
            delta = block_mean - mean
            mean += delta * (count / (seen + count))
            between = np.hypot.reduce(delta, axis=1) * sqrt(seen * count / (seen + count))
            np.hypot(lengths, between, out=lengths)
            seen += count
        within = np.hypot.reduce(np.hypot.reduce(residual, axis=-1), axis=0)
        np.hypot(lengths, within, out=lengths)
    return lengths / sqrt(n_frames)


def compute_rg(
    positions: Any,
    *,
    masses: Any = None,
    atom_indices: Any = None,
) -> float | np.ndarray:
    """Compute the mass-weighted or unweighted radius of gyration.

    Args:
        positions: Coordinates with shape ``(n_atoms, 3)`` or
            ``(n_frames, n_atoms, 3)``.
        masses: Optional non-negative atomic masses with length
            ``len(atom_indices)`` or ``n_atoms``. Defaults to equal weights.
        atom_indices: Optional nonempty 1D sequence of integer indices. Defaults to ``None``.

    Returns:
        Scalar ``float`` radius of gyration for single-frame input, or a
        ``(n_frames,)`` ``float64`` array for multi-frame input.

    Raises:
        ValueError: If coordinate shapes, indices, or masses are invalid.
        MemoryError: If the shared budget refuses the output or centering workspace.
    """

    data = _prepare_structures(positions, atom_indices, operation="rg", align=False, weights=masses)
    rg = np.empty(len(data.positions))
    for span, selected in data.blocks():
        centered = _centered(selected, data.weights)[0]
        rg[span] = _weighted_rms(centered, data.weights)
    return float(rg[0]) if data.single else rg


def _validate_int_selector_array(
    arr: np.ndarray,
    *,
    ndim: int,
    width: int,
    n_atoms: int,
    name: str,
    shape_label: str,
    item_label: str,
) -> np.ndarray:
    """Validate dtype, shape, and bounds of an integer NumPy selector array."""

    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must contain integer atom indices")
    if arr.ndim != ndim or arr.shape[-1] != width:
        raise ValueError(f"{name} must have shape ({shape_label}, {width})")
    if (np.issubdtype(arr.dtype, np.signedinteger) and np.any(arr < 0)) or np.any(arr >= n_atoms):
        raise ValueError(f"{item_label} atom indices must lie in [0, {n_atoms})")
    return arr.astype(np.int64, copy=False)


def _normalize_atom_selectors(
    selectors: Any,
    *,
    width: int,
    n_atoms: int,
    name: str,
    shape_label: str,
    item_label: str,
) -> np.ndarray:
    """Validate integer atom selectors without silent truncation or bool coercion."""

    if isinstance(selectors, (str, bytes, bytearray)):
        raise ValueError(f"{name} must contain integer atom indices")

    if isinstance(selectors, (np.ndarray, mx.array)):
        arr = np.asarray(selectors)
        if width == 1:
            if arr.ndim != 1:
                raise ValueError(f"{name} must be a 1D sequence of atom indices")
            arr = arr[:, None]
        if arr.size == 0:
            if arr.dtype == np.bool_ or arr.dtype.kind not in {"i", "u", "f"}:
                raise ValueError(f"{name} must contain integer atom indices")
            if arr.shape != (0,) and not (arr.ndim == 2 and arr.shape == (0, width)):
                raise ValueError(f"{name} must have shape ({shape_label}, {width})")
            return np.empty((0, width), dtype=np.int64)
        return _validate_int_selector_array(
            arr,
            ndim=2,
            width=width,
            n_atoms=n_atoms,
            name=name,
            shape_label=shape_label,
            item_label=item_label,
        )

    if not isinstance(selectors, Sequence):
        raise ValueError(
            f"{name} must be an integer sequence or array with shape ({shape_label}, {width})"
        )
    if len(selectors) == 0:
        return np.empty((0, width), dtype=np.int64)

    normalized = np.empty((len(selectors), width), dtype=np.int64)
    for row_idx, row in enumerate(selectors):
        if width == 1:
            row = (row,)
        if isinstance(row, (str, bytes, bytearray)):
            raise ValueError(f"{name} must contain integer atom indices")
        if isinstance(row, (np.ndarray, mx.array)):
            normalized[row_idx] = _validate_int_selector_array(
                np.asarray(row),
                ndim=1,
                width=width,
                n_atoms=n_atoms,
                name=name,
                shape_label=shape_label,
                item_label=item_label,
            )
            continue
        if not isinstance(row, Sequence) or len(row) != width:
            raise ValueError(f"{name} must have shape ({shape_label}, {width})")
        for col_idx, item in enumerate(row):
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
                raise ValueError(f"{name} must contain integer atom indices")
            val = int(item)
            if val < 0 or val >= n_atoms:
                raise ValueError(f"{item_label} atom indices must lie in [0, {n_atoms})")
            normalized[row_idx, col_idx] = val
    return normalized


def _collapsed_bond_mask(
    raw_disp: np.ndarray,
    mic_disp: np.ndarray,
    mic_norm: np.ndarray,
    *,
    periodic: bool,
) -> np.ndarray:
    """Identify zero or image-collapsed bonds using translation-invariant wrap scale."""

    if not periodic:
        return mic_norm == 0.0
    wrap_norm = np.linalg.norm(raw_disp - mic_disp, axis=-1)
    return mic_norm <= _GEOMETRY_BOND_REL_TOL * wrap_norm


def _is_plain_sequence(obj: Any) -> bool:
    return isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray))


def _array_shape_2d_or_3d(shape: tuple[int, ...]) -> tuple[int, int, bool]:
    if len(shape) == 2:
        if shape[1] != 3:
            msg = "single-frame positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        return 1, int(shape[0]), True
    if len(shape) == 3:
        if shape[2] != 3:
            msg = "multi-frame positions must have shape (n_frames, n_atoms, 3)"
            raise ValueError(msg)
        return int(shape[0]), int(shape[1]), False
    msg = "positions must have shape (n_atoms, 3) or (n_frames, n_atoms, 3)"
    raise ValueError(msg)


def _inspect_geometry_positions(
    positions: Any,
) -> tuple[int, int, bool, int, bool]:
    """Validate position dimensions upfront without promoting a NumPy trajectory to float64.

    Returns ``(n_frames, n_atoms, is_single, staged_bytes, is_integer)``.
    Non-array Python sequences are staged in bounded row pieces into a float64
    NumPy array and report both target storage and piece-conversion temporaries
    upfront. Inputs with unknowable shapes (such as arbitrary ``__array__``
    wrappers or generators) are rejected before materialization.
    """

    if isinstance(positions, np.ndarray):
        if np.iscomplexobj(positions):
            msg = "positions must be real-valued"
            raise ValueError(msg)
        n_frames, n_atoms, is_single = _array_shape_2d_or_3d(tuple(positions.shape))
        is_numeric = positions.dtype != np.bool_ and (
            np.issubdtype(positions.dtype, np.floating)
            or np.issubdtype(positions.dtype, np.integer)
        )
        is_integer = bool(
            positions.dtype != np.bool_ and np.issubdtype(positions.dtype, np.integer)
        )
        staged_bytes = 0 if is_numeric else 3 * n_frames * n_atoms * 24
        return n_frames, n_atoms, is_single, staged_bytes, is_integer

    if isinstance(positions, mx.array):
        if mx.issubdtype(positions.dtype, mx.complexfloating):
            msg = "positions must be real-valued"
            raise ValueError(msg)
        n_frames, n_atoms, is_single = _array_shape_2d_or_3d(tuple(positions.shape))
        is_integer = bool(
            positions.dtype != mx.bool_ and mx.issubdtype(positions.dtype, mx.integer)
        )
        staged_bytes = (
            n_frames * n_atoms * 12
            if positions.dtype == mx.bfloat16
            else int(positions.nbytes)
        )
        if positions.dtype == mx.bool_:
            staged_bytes += n_frames * n_atoms * 24
        return n_frames, n_atoms, is_single, staged_bytes, is_integer

    if not _is_plain_sequence(positions):
        msg = "positions must be a NumPy array, MLX array, or 2D/3D sequence of coordinates"
        raise ValueError(msg)

    outer = len(positions)
    if outer == 0:
        msg = "positions must have shape (n_atoms, 3) or (n_frames, n_atoms, 3)"
        raise ValueError(msg)
    first = positions[0]
    if isinstance(first, (np.ndarray, mx.array)):
        if first.ndim == 2 and first.shape[1] == 3:
            n_frames, n_atoms, is_single = outer, int(first.shape[0]), False
        elif first.ndim == 1 and first.shape == (3,):
            n_frames, n_atoms, is_single = 1, outer, True
        else:
            msg = "positions must have shape (n_atoms, 3) or (n_frames, n_atoms, 3)"
            raise ValueError(msg)
    elif _is_plain_sequence(first):
        inner = len(first)
        if inner == 0:
            msg = "positions must have shape (n_atoms, 3) or (n_frames, n_atoms, 3)"
            raise ValueError(msg)
        elem = first[0]
        if isinstance(elem, (np.ndarray, mx.array)):
            if elem.ndim == 1 and elem.shape == (3,):
                n_frames, n_atoms, is_single = outer, inner, False
            else:
                msg = "positions must have shape (n_atoms, 3) or (n_frames, n_atoms, 3)"
                raise ValueError(msg)
        elif _is_plain_sequence(elem):
            if len(elem) == 3 and not (
                isinstance(elem[0], (np.ndarray, mx.array)) or _is_plain_sequence(elem[0])
            ):
                n_frames, n_atoms, is_single = outer, inner, False
            else:
                msg = "positions must have shape (n_atoms, 3) or (n_frames, n_atoms, 3)"
                raise ValueError(msg)
        elif inner == 3:
            n_frames, n_atoms, is_single = 1, outer, True
        else:
            msg = "single-frame positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
    else:
        msg = "positions must have shape (n_atoms, 3) or (n_frames, n_atoms, 3)"
        raise ValueError(msg)

    piece_rows = min(n_atoms, _GEOMETRY_STAGE_ROWS)
    # Target float64 array plus bounded per-piece NumPy staging temporaries.
    staged_bytes = n_frames * n_atoms * 24 + 4 * piece_rows * 24 + 32_768
    return n_frames, n_atoms, is_single, staged_bytes, False


def _fill_coord_rows(dest: np.ndarray, rows_seq: Any) -> None:
    """Copy one 2D ``(n_atoms, 3)`` array or sequence of coordinate rows in bounded pieces."""

    expected_rows = dest.shape[0]
    if isinstance(rows_seq, (np.ndarray, mx.array)):
        if isinstance(rows_seq, mx.array):
            if mx.issubdtype(rows_seq.dtype, mx.complexfloating):
                msg = "positions must be real-valued"
                raise ValueError(msg)
            src = np.asarray(
                rows_seq.astype(mx.float32) if rows_seq.dtype == mx.bfloat16 else rows_seq
            )
        else:
            src = rows_seq
        if np.iscomplexobj(src):
            msg = "positions must be real-valued"
            raise ValueError(msg)
        if src.shape != (expected_rows, 3):
            msg = "positions must have consistent shape (n_atoms, 3) across frames"
            raise ValueError(msg)
        dest[:] = src
        return

    if not _is_plain_sequence(rows_seq) or len(rows_seq) != expected_rows:
        msg = "positions must have consistent shape (n_atoms, 3) across frames"
        raise ValueError(msg)
    for r0 in range(0, expected_rows, _GEOMETRY_STAGE_ROWS):
        r1 = min(expected_rows, r0 + _GEOMETRY_STAGE_ROWS)
        raw_chunk = np.asarray(rows_seq[r0:r1])
        if np.iscomplexobj(raw_chunk):
            msg = "positions must be real-valued"
            raise ValueError(msg)
        if raw_chunk.shape != (r1 - r0, 3):
            msg = "positions must have shape (n_atoms, 3) or (n_frames, n_atoms, 3)"
            raise ValueError(msg)
        dest[r0:r1] = raw_chunk


def _materialize_geometry_positions(
    positions: Any,
    *,
    n_frames: int,
    n_atoms: int,
    is_single: bool,
) -> tuple[np.ndarray, bool]:
    """Return ``(positions_3d, is_single_frame)`` without copying real numeric NumPy arrays."""

    if isinstance(positions, np.ndarray):
        is_numeric = positions.dtype != np.bool_ and (
            np.issubdtype(positions.dtype, np.floating)
            or np.issubdtype(positions.dtype, np.integer)
        )
        arr = positions if is_numeric else np.asarray(positions, dtype=np.float64)
        return (arr[None, :, :] if is_single else arr), is_single

    if isinstance(positions, mx.array):
        src = positions.astype(mx.float32) if positions.dtype == mx.bfloat16 else positions
        arr = np.asarray(src)
        if arr.dtype == np.bool_ or not (
            np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
        ):
            arr = np.asarray(arr, dtype=np.float64)
        return (arr[None, :, :] if is_single else arr), is_single

    # Non-array Python sequences are staged piece-by-piece into the pre-admitted float64 buffer.
    out = np.empty((n_frames, n_atoms, 3), dtype=np.float64)
    if is_single:
        _fill_coord_rows(out[0], positions)
    else:
        for frame_idx, frame in enumerate(positions):
            _fill_coord_rows(out[frame_idx], frame)
    return out, is_single


class _NonFinitePositionsError(ValueError):
    """Distinguish a nonfinite MD sample from invalid analysis selectors."""


def _validate_positions_finite_bounded(raw_3d: np.ndarray) -> None:
    """Validate finiteness across all atoms and frames in bounded boolean chunks."""

    if np.issubdtype(raw_3d.dtype, np.integer):
        return
    n_frames, n_atoms, _ = raw_3d.shape
    if n_frames == 0 or n_atoms == 0:
        return
    atoms_per_chunk = max(1, _GEOMETRY_FINITE_BLOCK_ELEMS // 3)
    if n_atoms <= atoms_per_chunk:
        frames_per_chunk = max(1, atoms_per_chunk // n_atoms)
        for f0 in range(0, n_frames, frames_per_chunk):
            if not np.all(np.isfinite(raw_3d[f0 : f0 + frames_per_chunk])):
                msg = "positions must be finite"
                raise _NonFinitePositionsError(msg)
        return
    for f_idx in range(n_frames):
        frame = raw_3d[f_idx]
        for a0 in range(0, n_atoms, atoms_per_chunk):
            if not np.all(np.isfinite(frame[a0 : a0 + atoms_per_chunk])):
                msg = "positions must be finite"
                raise _NonFinitePositionsError(msg)


def _peek_selector_count(
    selectors: Any,
    *,
    width: int,
    name: str,
    shape_label: str,
) -> int:
    """Validate coarse selector container type and return its row count in O(1)."""

    if isinstance(selectors, (str, bytes, bytearray)):
        raise ValueError(f"{name} must contain integer atom indices")
    if isinstance(selectors, (np.ndarray, mx.array)):
        if selectors.size == 0:
            return 0
        if isinstance(selectors, np.ndarray):
            if not np.issubdtype(selectors.dtype, np.integer):
                raise ValueError(f"{name} must contain integer atom indices")
        elif selectors.dtype == mx.bool_ or not mx.issubdtype(selectors.dtype, mx.integer):
            raise ValueError(f"{name} must contain integer atom indices")
        if width == 1:
            if selectors.ndim != 1:
                raise ValueError(f"{name} must be a 1D sequence of atom indices")
        elif selectors.ndim != 2 or selectors.shape[1] != width:
            raise ValueError(f"{name} must have shape ({shape_label}, {width})")
        return int(selectors.shape[0])
    if not isinstance(selectors, Sequence):
        raise ValueError(
            f"{name} must be an integer sequence or array with shape ({shape_label}, {width})"
        )
    return len(selectors)


def _geometry_block_plan(
    *,
    n_frames: int,
    n_sel: int,
    width: int,
    periodic: bool,
) -> tuple[int, int, int]:
    """Return ``(frame_block, sel_block, scratch_bytes)`` preserving row-major error order."""

    if n_frames == 0 or n_sel == 0:
        return 1, 1, 0
    per_item_bytes = {2: 128, 3: 384, 4: 544}[width]
    periodic_row_bytes = 960 if periodic else 0
    cap = max(per_item_bytes + periodic_row_bytes, int(_GEOMETRY_SCRATCH_CAP_BYTES))

    full_periodic_bytes = min(n_sel, _ROWS_PER_TABLE) * periodic_row_bytes
    full_frame_bytes = n_sel * per_item_bytes + full_periodic_bytes
    if full_frame_bytes <= cap:
        sel_block = n_sel
        avail_for_frames = max(n_sel * per_item_bytes, cap - full_periodic_bytes)
        frame_block = max(1, min(n_frames, avail_for_frames // (n_sel * per_item_bytes)))
        scratch_bytes = frame_block * sel_block * per_item_bytes + full_periodic_bytes
        return frame_block, sel_block, scratch_bytes

    frame_block = 1
    row_cost = per_item_bytes + periodic_row_bytes
    sel_block = max(1, min(n_sel, cap // row_cost))
    periodic_bytes = min(sel_block, _ROWS_PER_TABLE) * periodic_row_bytes
    while sel_block > 1 and sel_block * per_item_bytes + periodic_bytes > cap:
        sel_block = max(1, sel_block // 2)
        periodic_bytes = min(sel_block, _ROWS_PER_TABLE) * periodic_row_bytes
    scratch_bytes = sel_block * per_item_bytes + periodic_bytes
    return frame_block, sel_block, scratch_bytes


def _geometry_validation_bytes(n_frames: int, n_atoms: int, is_integer: bool, cell: Any) -> int:
    """Budget bounded finiteness checks and normalized periodic image geometry."""
    size = 0 if is_integer else min(n_frames * n_atoms * 3, _GEOMETRY_FINITE_BLOCK_ELEMS)
    if cell is not None:
        raw_cell_bytes = int(cell.nbytes) if isinstance(cell, (np.ndarray, mx.array)) else 0
        size += 320 * max(1, n_frames) + 1024 + raw_cell_bytes
    return size


def _prepare_geometry_operation(
    positions: Any,
    selectors: Any,
    *,
    cell: Any,
    width: int,
    name: str,
    shape_label: str,
    item_label: str,
) -> tuple[
    np.ndarray,
    bool,
    np.ndarray,
    tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    int,
    int,
]:
    """Preflight, validate, and plan bounded block geometry over selected atoms."""

    n_frames, n_atoms, is_single, staged_pos_bytes, is_integer = _inspect_geometry_positions(
        positions
    )
    n_sel = _peek_selector_count(
        selectors,
        width=width,
        name=name,
        shape_label=shape_label,
    )
    periodic = cell is not None
    frame_block, sel_block, scratch_bytes = _geometry_block_plan(
        n_frames=n_frames,
        n_sel=n_sel,
        width=width,
        periodic=periodic,
    )
    index_bytes = n_sel * width * 8
    output_bytes = n_frames * n_sel * 8
    validation_bytes = _geometry_validation_bytes(
        n_frames, n_atoms, is_integer, cell if n_sel else None
    )
    workspace = staged_pos_bytes + index_bytes + validation_bytes + output_bytes + scratch_bytes
    _admission.admit(additional_bytes=workspace)

    pos_3d, is_single = _materialize_geometry_positions(
        positions,
        n_frames=n_frames,
        n_atoms=n_atoms,
        is_single=is_single,
    )
    _validate_positions_finite_bounded(pos_3d)
    sel_arr = _normalize_atom_selectors(
        selectors,
        width=width,
        n_atoms=n_atoms,
        name=name,
        shape_label=shape_label,
        item_label=item_label,
    )
    if sel_arr.shape[0] == 0:
        return pos_3d, is_single, sel_arr, None, 1, 1
    cells = _image_cells(_normalize_cells(cell, n_frames, is_single_frame=is_single))
    return pos_3d, is_single, sel_arr, cells, frame_block, sel_block


def _slice_cells(
    cells: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    start: int,
    stop: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if cells is None:
        return None
    return cells[0][start:stop], cells[1][start:stop], cells[2][start:stop]


def _raise_undefined_geometry(
    bad_mask: np.ndarray,
    selectors: np.ndarray,
    *,
    is_single: bool,
    kind: str,
    reason: str,
    frame_offset: int = 0,
    selector_offset: int = 0,
) -> None:
    """Raise ValueError locating the first undefined angle or dihedral."""

    flat_idx = int(np.flatnonzero(bad_mask)[0])
    local_frame, local_item = divmod(flat_idx, bad_mask.shape[1])
    frame_idx = frame_offset + local_frame
    item_idx = selector_offset + local_item
    atoms = tuple(int(value) for value in selectors[item_idx])
    if is_single:
        msg = f"{kind} at index {item_idx} (atoms {atoms}) is undefined due to {reason}"
    else:
        msg = (
            f"{kind} at frame {frame_idx}, index {item_idx} "
            f"(atoms {atoms}) is undefined due to {reason}"
        )
    raise ValueError(msg)


def compute_distances(
    positions: Any,
    pairs: Any,
    *,
    cell: Any = None,
) -> np.ndarray:
    """Compute pairwise atomic distances with optional periodic minimum image.

    NumPy and MLX array trajectories are scanned for finiteness in bounded
    blocks and only selected atom coordinates are gathered and promoted to
    ``float64`` before displacement arithmetic. Non-array Python sequences are
    staged to a ``float64`` NumPy array before indexed gathers.

    Args:
        positions: Coordinates with shape ``(n_atoms, 3)`` or
            ``(n_frames, n_atoms, 3)``.
        pairs: Integer atom index pairs with shape ``(n_pairs, 2)``.
        cell: Optional periodic cell (orthorhombic or triclinic, static or
            per-frame). Defaults to ``None``.

    Returns:
        Distances as a ``float64`` array with shape ``(n_pairs,)`` for
        single-frame input or ``(n_frames, n_pairs)`` for multi-frame input.

    Raises:
        ValueError: If coordinate, pair, or cell shapes or indices are invalid.
    """

    pos_3d, is_single, pairs_arr, cells, frame_block, sel_block = _prepare_geometry_operation(
        positions,
        pairs,
        cell=cell,
        width=2,
        name="pairs",
        shape_label="n_pairs",
        item_label="pair",
    )
    n_frames = pos_3d.shape[0]
    n_pairs = pairs_arr.shape[0]
    if n_pairs == 0:
        empty = np.empty((n_frames, 0), dtype=np.float64)
        return empty[0] if is_single else empty

    out = np.empty((n_frames, n_pairs), dtype=np.float64)
    for f0 in range(0, n_frames, frame_block):
        f1 = min(n_frames, f0 + frame_block)
        frame_slice = pos_3d[f0:f1]
        cells_block = _slice_cells(cells, f0, f1)
        for s0 in range(0, n_pairs, sel_block):
            s1 = min(n_pairs, s0 + sel_block)
            sel = pairs_arr[s0:s1]
            p0 = np.asarray(frame_slice[:, sel[:, 0], :], dtype=np.float64)
            p1 = np.asarray(frame_slice[:, sel[:, 1], :], dtype=np.float64)
            disp = _minimum_image_frames(p1 - p0, cells_block)
            out[f0:f1, s0:s1] = np.linalg.norm(disp, axis=-1)
    return out[0] if is_single else out


def compute_angles(
    positions: Any,
    triplets: Any,
    *,
    cell: Any = None,
    degrees: bool = False,
) -> np.ndarray:
    """Compute bond angles ``(i, j, k)`` with vertex at ``j``.

    NumPy and MLX array trajectories are scanned for finiteness in bounded
    blocks and only selected atom coordinates are gathered and promoted to
    ``float64`` before displacement arithmetic. Non-array Python sequences are
    staged to a ``float64`` NumPy array before indexed gathers.

    Args:
        positions: Coordinates with shape ``(n_atoms, 3)`` or
            ``(n_frames, n_atoms, 3)``.
        triplets: Integer atom index triplets ``(i, j, k)`` with shape
            ``(n_angles, 3)``.
        cell: Optional periodic cell (orthorhombic or triclinic, static or
            per-frame). Defaults to ``None``.
        degrees: Return angles in degrees when ``True``, or radians when
            ``False``. Defaults to ``False``.

    Returns:
        Angles in ``[0, pi]`` (or ``[0, 180]`` in degrees) as a ``float64``
        array with shape ``(n_angles,)`` for single-frame input or
        ``(n_frames, n_angles)`` for multi-frame input.

    Raises:
        ValueError: If coordinates, triplets, cells, or bond lengths are invalid
            or leave an angle undefined.
    """

    pos_3d, is_single, triplets_arr, cells, frame_block, sel_block = _prepare_geometry_operation(
        positions,
        triplets,
        cell=cell,
        width=3,
        name="triplets",
        shape_label="n_angles",
        item_label="triplet",
    )
    n_frames = pos_3d.shape[0]
    n_angles = triplets_arr.shape[0]
    if n_angles == 0:
        empty = np.empty((n_frames, 0), dtype=np.float64)
        return empty[0] if is_single else empty

    periodic = cells is not None
    out = np.empty((n_frames, n_angles), dtype=np.float64)
    for f0 in range(0, n_frames, frame_block):
        f1 = min(n_frames, f0 + frame_block)
        frame_slice = pos_3d[f0:f1]
        cells_block = _slice_cells(cells, f0, f1)
        for s0 in range(0, n_angles, sel_block):
            s1 = min(n_angles, s0 + sel_block)
            sel = triplets_arr[s0:s1]
            p0 = np.asarray(frame_slice[:, sel[:, 0], :], dtype=np.float64)
            p1 = np.asarray(frame_slice[:, sel[:, 1], :], dtype=np.float64)
            p2 = np.asarray(frame_slice[:, sel[:, 2], :], dtype=np.float64)
            raw_ji = p0 - p1
            raw_jk = p2 - p1
            vec_ji = _minimum_image_frames(raw_ji, cells_block)
            vec_jk = _minimum_image_frames(raw_jk, cells_block)
            norm_ji = np.linalg.norm(vec_ji, axis=-1)
            norm_jk = np.linalg.norm(vec_jk, axis=-1)
            bad_bond = _collapsed_bond_mask(
                raw_ji, vec_ji, norm_ji, periodic=periodic
            ) | _collapsed_bond_mask(raw_jk, vec_jk, norm_jk, periodic=periodic)
            if np.any(bad_bond):
                _raise_undefined_geometry(
                    bad_bond,
                    triplets_arr,
                    is_single=is_single,
                    kind="bond angle",
                    reason="a zero-length bond",
                    frame_offset=f0,
                    selector_offset=s0,
                )
            unit_ji = vec_ji / norm_ji[..., None]
            unit_jk = vec_jk / norm_jk[..., None]
            cross_norm = np.linalg.norm(np.cross(unit_ji, unit_jk), axis=-1)
            dot_val = np.sum(unit_ji * unit_jk, axis=-1)
            block_angles = np.arctan2(cross_norm, dot_val)
            if degrees:
                block_angles = np.degrees(block_angles)
            out[f0:f1, s0:s1] = block_angles
    return out[0] if is_single else out


def compute_dihedrals(
    positions: Any,
    quadruplets: Any,
    *,
    cell: Any = None,
    degrees: bool = False,
) -> np.ndarray:
    """Compute signed dihedral angles following the IUPAC and OpenMM convention.

    For four atoms ``(i, j, k, l)``, looking down the ``j -> k`` bond, a
    clockwise rotation of the rear ``k -> l`` bond relative to the front
    ``j -> i`` bond gives a positive angle. Results lie strictly in
    ``(-pi, pi]`` (or ``(-180, 180]`` in degrees). NumPy and MLX array
    trajectories are scanned for finiteness in bounded blocks and only selected
    atom coordinates are gathered and promoted to ``float64`` before
    displacement arithmetic. Non-array Python sequences are staged to a
    ``float64`` NumPy array before indexed gathers.

    Args:
        positions: Coordinates with shape ``(n_atoms, 3)`` or
            ``(n_frames, n_atoms, 3)``.
        quadruplets: Integer atom index quadruplets ``(i, j, k, l)`` with shape
            ``(n_dihedrals, 4)``.
        cell: Optional periodic cell (orthorhombic or triclinic, static or
            per-frame). Defaults to ``None``.
        degrees: Return angles in degrees when ``True``, or radians when
            ``False``. Defaults to ``False``.

    Returns:
        Signed dihedral angles as a ``float64`` array with shape
        ``(n_dihedrals,)`` for single-frame input or
        ``(n_frames, n_dihedrals)`` for multi-frame input.

    Raises:
        ValueError: If coordinates, quadruplets, cells, or bond vectors are
            invalid or leave a torsion undefined.
    """

    pos_3d, is_single, quads_arr, cells, frame_block, sel_block = _prepare_geometry_operation(
        positions,
        quadruplets,
        cell=cell,
        width=4,
        name="quadruplets",
        shape_label="n_dihedrals",
        item_label="quadruplet",
    )
    n_frames = pos_3d.shape[0]
    n_dihedrals = quads_arr.shape[0]
    if n_dihedrals == 0:
        empty = np.empty((n_frames, 0), dtype=np.float64)
        return empty[0] if is_single else empty

    periodic = cells is not None
    out = np.empty((n_frames, n_dihedrals), dtype=np.float64)
    for f0 in range(0, n_frames, frame_block):
        f1 = min(n_frames, f0 + frame_block)
        frame_slice = pos_3d[f0:f1]
        cells_block = _slice_cells(cells, f0, f1)
        for s0 in range(0, n_dihedrals, sel_block):
            s1 = min(n_dihedrals, s0 + sel_block)
            sel = quads_arr[s0:s1]
            p0 = np.asarray(frame_slice[:, sel[:, 0], :], dtype=np.float64)
            p1 = np.asarray(frame_slice[:, sel[:, 1], :], dtype=np.float64)
            p2 = np.asarray(frame_slice[:, sel[:, 2], :], dtype=np.float64)
            p3 = np.asarray(frame_slice[:, sel[:, 3], :], dtype=np.float64)
            raw_b1 = p1 - p0
            raw_b2 = p2 - p1
            raw_b3 = p3 - p2
            b1 = _minimum_image_frames(raw_b1, cells_block)
            b2 = _minimum_image_frames(raw_b2, cells_block)
            b3 = _minimum_image_frames(raw_b3, cells_block)
            norm_b1 = np.linalg.norm(b1, axis=-1)
            norm_b2 = np.linalg.norm(b2, axis=-1)
            norm_b3 = np.linalg.norm(b3, axis=-1)
            bad_bond = (
                _collapsed_bond_mask(raw_b1, b1, norm_b1, periodic=periodic)
                | _collapsed_bond_mask(raw_b2, b2, norm_b2, periodic=periodic)
                | _collapsed_bond_mask(raw_b3, b3, norm_b3, periodic=periodic)
            )
            if np.any(bad_bond):
                _raise_undefined_geometry(
                    bad_bond,
                    quads_arr,
                    is_single=is_single,
                    kind="dihedral angle",
                    reason="a zero-length bond",
                    frame_offset=f0,
                    selector_offset=s0,
                )
            u1 = b1 / norm_b1[..., None]
            u2 = b2 / norm_b2[..., None]
            u3 = b3 / norm_b3[..., None]
            c1 = np.cross(u1, u2)
            c2 = np.cross(u2, u3)
            bad_collinear = (np.linalg.norm(c1, axis=-1) <= _DIHEDRAL_COLLINEAR_SIN_TOL) | (
                np.linalg.norm(c2, axis=-1) <= _DIHEDRAL_COLLINEAR_SIN_TOL
            )
            if np.any(bad_collinear):
                _raise_undefined_geometry(
                    bad_collinear,
                    quads_arr,
                    is_single=is_single,
                    kind="dihedral angle",
                    reason="collinear bond vectors",
                    frame_offset=f0,
                    selector_offset=s0,
                )
            sin_term = np.sum(u1 * c2, axis=-1)
            cos_term = np.sum(c1 * c2, axis=-1)
            # Normalize -0.0 to +0.0 so planar trans geometries consistently map to +pi.
            sin_term = np.where(sin_term == 0.0, 0.0, sin_term)
            block_angles = np.arctan2(sin_term, cos_term)
            block_angles = np.where(block_angles <= -np.pi, np.pi, block_angles)
            if degrees:
                block_angles = np.degrees(block_angles)
                block_angles = np.where(block_angles <= -180.0, 180.0, block_angles)
            out[f0:f1, s0:s1] = block_angles
    return out[0] if is_single else out


def _hbond_triplets(
    pairs: np.ndarray, acceptors: np.ndarray, chunk: int
) -> tuple[np.ndarray, np.ndarray]:
    """Index only participating atoms and fill the Cartesian product in bounded blocks."""
    sites, local = np.unique(np.concatenate((pairs.ravel(), acceptors)), return_inverse=True)
    local_pairs = local[: pairs.size].reshape(-1, 2)
    local_acc = local[pairs.size :]
    capacity = len(pairs) * len(acceptors)
    triplets = np.empty((capacity, 3), dtype=np.int64)
    used = 0
    for start in range(0, capacity, chunk):
        indices = np.arange(start, min(start + chunk, capacity))
        dh = local_pairs[indices // len(acceptors)]
        a = local_acc[indices % len(acceptors)]
        keep = (a != dh[:, 0]) & (a != dh[:, 1])
        end = used + np.count_nonzero(keep)
        triplets[used:end, :2] = dh[keep]
        triplets[used:end, 2] = a[keep]
        used = end
    triplets.resize((used, 3))
    return sites, triplets


def _eval_hbonds_fp64(
    frame_pos_f64: np.ndarray,
    sub_trip: np.ndarray,
    mat_f64: np.ndarray | None,
    inv_f64: np.ndarray | None,
    is_ortho: bool,
    *,
    donor_mode: bool,
    dist_cut: float,
    ang_cut: float,
) -> np.ndarray:
    """Test one block of triples using a single consistent periodic triangle."""
    origin = sub_trip[:, 0 if donor_mode else 1]
    b_raw_dist = frame_pos_f64[sub_trip[:, 2]] - frame_pos_f64[origin]
    raw_hd = frame_pos_f64[sub_trip[:, 0]] - frame_pos_f64[sub_trip[:, 1]]
    raw_ha = frame_pos_f64[sub_trip[:, 2]] - frame_pos_f64[sub_trip[:, 1]]
    periodic = mat_f64 is not None and inv_f64 is not None
    if periodic:
        b_raw_dist = _minimum_image_single(b_raw_dist, mat_f64, inv_f64, is_ortho)
        b_raw_hd = _minimum_image_single(raw_hd, mat_f64, inv_f64, is_ortho)
        b_raw_ha = b_raw_hd + b_raw_dist if donor_mode else b_raw_dist
    else:
        b_raw_hd, b_raw_ha = raw_hd, raw_ha
    # A zero-length leg can acquire a tiny residual after a lattice shift.
    # Ignore undefined angles without imposing a physical lower distance.
    collapsed = _collapsed_bond_mask(
        raw_hd, b_raw_hd, np.linalg.norm(b_raw_hd, axis=-1), periodic=periodic
    ) | _collapsed_bond_mask(
        raw_ha, b_raw_ha, np.linalg.norm(b_raw_ha, axis=-1), periodic=periodic
    )
    b_dist = np.linalg.norm(b_raw_dist, axis=-1)
    b_ang = np.degrees(
        np.arctan2(
            np.linalg.norm(np.cross(b_raw_hd, b_raw_ha), axis=-1),
            np.sum(b_raw_hd * b_raw_ha, axis=-1),
        )
    )
    return ~collapsed & (b_dist <= dist_cut) & (b_ang >= ang_cut)


def compute_hbonds(
    positions: Any,
    donor_hydrogen_pairs: Any,
    acceptors: Any,
    *,
    cell: Any = None,
    distance_cutoff: float = 3.5,
    angle_cutoff_deg: float = 120.0,
    distance_mode: Literal["donor_acceptor", "hydrogen_acceptor"] = "donor_acceptor",
) -> HBondAnalysisResult:
    """Detect geometric hydrogen bonds across one or more trajectory frames.

    Evaluates all non-self candidate triplets ``(D, H, A)`` formed from
    ``donor_hydrogen_pairs`` and ``acceptors``. A candidate is active in a frame
    when the selected distance is at most ``distance_cutoff`` and the
    ``D-H...A`` angle (vertex at ``H``) is at least ``angle_cutoff_deg``.

    In a periodic cell, use the shortest D-H bond and the acceptor image
    closest to D in donor mode or H in hydrogen mode. Both the distance and
    the angle use that same acceptor image. A collapsed D-H or H-A leg
    has no defined angle and cannot form a contact.

    Args:
        positions: Coordinates with shape ``(n_atoms, 3)`` or
            ``(n_frames, n_atoms, 3)``.
        donor_hydrogen_pairs: Covalent ``(donor, hydrogen)`` integer atom index pairs
            with shape ``(n_dh, 2)``.
        acceptors: 1D sequence of integer acceptor atom indices.
        cell: Optional periodic cell (orthorhombic or triclinic, static or
            per-frame). Defaults to ``None``.
        distance_cutoff: Maximum heavy-atom or hydrogen-acceptor distance in
            Angstrom. Defaults to ``3.5``.
        angle_cutoff_deg: Minimum ``D-H...A`` angle in degrees (180 degrees is
            collinear). Defaults to ``120.0``.
        distance_mode: Distance criterion, either ``"donor_acceptor"`` or
            ``"hydrogen_acceptor"``. Defaults to ``"donor_acceptor"``.

    Returns:
        An `HBondAnalysisResult` containing the ``(n_frames, n_candidates)``
        boolean contact matrix, candidate triplets, per-triplet occupancy
        fractions, and per-frame counts.

    Raises:
        ValueError: If ``distance_mode``, cutoffs, or atom indices are invalid.
        MemoryError: If the shared budget refuses the candidate table, contacts
            or scratch space.
    """

    if distance_mode not in _SUPPORTED_HBOND_MODES:
        choices = ", ".join(_SUPPORTED_HBOND_MODES)
        msg = f"distance_mode must be one of: {choices}"
        raise ValueError(msg)
    if not np.isfinite(distance_cutoff) or distance_cutoff <= 0.0:
        msg = "distance_cutoff must be finite and positive"
        raise ValueError(msg)
    if not np.isfinite(angle_cutoff_deg) or not (0.0 <= angle_cutoff_deg <= 180.0):
        msg = "angle_cutoff_deg must lie in [0, 180]"
        raise ValueError(msg)

    n_frames, n_atoms, is_single, staged_bytes, is_integer = _inspect_geometry_positions(positions)
    n_dh = _peek_selector_count(
        donor_hydrogen_pairs, width=2, name="donor_hydrogen_pairs", shape_label="n_dh"
    )
    n_acc = _peek_selector_count(acceptors, width=1, name="acceptors", shape_label="n_acceptors")
    # Budget before excluding self-contacts. Each candidate has three int64
    # indices, one float64 occupancy and one boolean per frame.
    capacity = n_dh * n_acc
    outputs = capacity * (32 + n_frames) + 8 * n_frames
    # Selection normalization, unique inverse indices and a single selected
    # frame with its float64 wrapping temporaries and float32 device copy.
    n_indices = 2 * n_dh + n_acc
    selection = 80 * n_indices + 160 * min(n_atoms, n_indices)
    # Include a full borderline refinement block and the 27 periodic images.
    per_candidate = 2048 if cell is not None else 512
    cand_chunk = max(1, min(65536, capacity, _HBOND_SCRATCH_CAP_BYTES // per_candidate))
    scratch = min(capacity, cand_chunk) * per_candidate + (128 << 10)
    validation = _geometry_validation_bytes(n_frames, n_atoms, is_integer, cell)
    _admission.admit(additional_bytes=staged_bytes + validation + selection + outputs + scratch)

    pos_3d, _ = _materialize_geometry_positions(
        positions, n_frames=n_frames, n_atoms=n_atoms, is_single=is_single
    )
    _validate_positions_finite_bounded(pos_3d)

    dh_arr = _normalize_atom_selectors(
        donor_hydrogen_pairs,
        width=2,
        n_atoms=n_atoms,
        name="donor_hydrogen_pairs",
        shape_label="n_dh",
        item_label="donor or hydrogen",
    )
    if np.any(dh_arr[:, 0] == dh_arr[:, 1]):
        msg = "donor_hydrogen_pairs cannot contain self-pairs where donor equals hydrogen"
        raise ValueError(msg)

    acc_arr = _normalize_atom_selectors(
        acceptors,
        width=1,
        n_atoms=n_atoms,
        name="acceptors",
        shape_label="n_acceptors",
        item_label="acceptor",
    )[:, 0]

    # Validate cell early even when no candidates exist.
    cells = _image_cells(_normalize_cells(cell, n_frames, is_single_frame=is_single))

    sites, triplets = _hbond_triplets(dh_arr, acc_arr, cand_chunk)

    n_cand = int(triplets.shape[0])
    if n_cand == 0:
        contacts = np.zeros((n_frames, 0), dtype=bool)
        occupancy = np.zeros((0,), dtype=np.float64)
        counts = np.zeros((n_frames,), dtype=np.int64)
        return HBondAnalysisResult(
            contacts=contacts,
            triplets=triplets,
            occupancy=occupancy,
            counts_per_frame=counts,
            distance_cutoff=float(distance_cutoff),
            angle_cutoff_deg=float(angle_cutoff_deg),
            distance_mode=distance_mode,
        )

    contacts = np.zeros((n_frames, n_cand), dtype=bool)
    dist_cut = float(distance_cutoff)
    ang_cut = float(angle_cutoff_deg)
    donor_mode = distance_mode == "donor_acceptor"
    triclinic_offsets_mx = as_mx_array(IMAGE_OFFSETS, dtype=mx.float32)

    def _min_image_frame_mx(
        disp_mx: mx.array,
        mat_mx: mx.array,
        inv_mat_mx: mx.array,
        is_ortho: bool,
    ) -> mx.array:
        if is_ortho:
            lengths = mx.diag(mat_mx)
            return disp_mx - mx.round(disp_mx / lengths) * lengths
        frac = mx.matmul(disp_mx, inv_mat_mx)
        base = disp_mx - mx.matmul(mx.round(frac), mat_mx)
        shifts = mx.matmul(triclinic_offsets_mx, mat_mx)
        candidates = base[:, None, :] + shifts[None, :, :]
        dist2 = mx.sum(candidates * candidates, axis=-1)
        best = mx.argmin(dist2, axis=-1)
        return base + shifts[best]

    for fi in range(n_frames):
        frame_pos_f64 = np.asarray(pos_3d[fi, sites], dtype=np.float64)
        use_fp64_frame = False
        if cells is not None:
            matrices, inv_matrices, ortho_flags = cells
            mat_f64 = matrices[fi]
            inv_f64 = inv_matrices[fi]
            is_ortho = bool(ortho_flags[fi])
            half_height = 0.5 * float(np.min(_cell_perpendicular_heights(inv_f64)))
            safe_radius = max(0.0, half_height - _HBOND_DIST_REFINE_MARGIN)
            if is_ortho:
                lengths_f64 = np.diag(mat_f64)
                wrapped_f64 = (
                    frame_pos_f64
                    - np.floor(frame_pos_f64 / lengths_f64[None, :]) * lengths_f64[None, :]
                )
            else:
                frac_p = frame_pos_f64 @ inv_f64
                wrapped_f64 = (frac_p - np.floor(frac_p)) @ mat_f64
            frame_pos_mx = as_mx_array(wrapped_f64, dtype=mx.float32)
            mat_mx = as_mx_array(mat_f64, dtype=mx.float32)
            inv_mx = as_mx_array(inv_f64, dtype=mx.float32)
        else:
            mat_f64 = inv_f64 = None
            is_ortho = True
            mat_mx = inv_mx = None
            centered_f64 = frame_pos_f64 - np.mean(frame_pos_f64, axis=0, keepdims=True)
            # Fall back to chunked FP64 when non-periodic coordinate span risks FP32 ULP drift.
            if float(np.max(np.abs(centered_f64))) > 1.0e3:
                use_fp64_frame = True
                frame_pos_mx = None
            else:
                frame_pos_mx = as_mx_array(centered_f64, dtype=mx.float32)

        for c0 in range(0, n_cand, cand_chunk):
            c1 = min(n_cand, c0 + cand_chunk)
            sub_trip = triplets[c0:c1]
            if use_fp64_frame:
                contacts[fi, c0:c1] = _eval_hbonds_fp64(
                    frame_pos_f64, sub_trip, mat_f64, inv_f64, is_ortho,
                    donor_mode=donor_mode, dist_cut=dist_cut, ang_cut=ang_cut,
                )
                continue

            assert frame_pos_mx is not None
            d_idx = as_mx_array(sub_trip[:, 0], dtype=mx.int32)
            h_idx = as_mx_array(sub_trip[:, 1], dtype=mx.int32)
            a_idx = as_mx_array(sub_trip[:, 2], dtype=mx.int32)
            pos_d = frame_pos_mx[d_idx]
            pos_h = frame_pos_mx[h_idx]
            pos_a = frame_pos_mx[a_idx]

            raw_dist = pos_a - (pos_d if donor_mode else pos_h)
            raw_hd = pos_d - pos_h
            if cells is not None:
                assert mat_mx is not None and inv_mx is not None
                disp_dist = _min_image_frame_mx(raw_dist, mat_mx, inv_mx, is_ortho)
                vec_hd = _min_image_frame_mx(raw_hd, mat_mx, inv_mx, is_ortho)
                vec_ha = vec_hd + disp_dist if donor_mode else disp_dist
            else:
                disp_dist, vec_hd, vec_ha = raw_dist, raw_hd, pos_a - pos_h

            dist_mx = mx.sqrt(mx.sum(disp_dist * disp_dist, axis=-1))
            hd_r2_mx = mx.sum(vec_hd * vec_hd, axis=-1)
            ha_r2_mx = mx.sum(vec_ha * vec_ha, axis=-1)
            cross_x = vec_hd[:, 1] * vec_ha[:, 2] - vec_hd[:, 2] * vec_ha[:, 1]
            cross_y = vec_hd[:, 2] * vec_ha[:, 0] - vec_hd[:, 0] * vec_ha[:, 2]
            cross_z = vec_hd[:, 0] * vec_ha[:, 1] - vec_hd[:, 1] * vec_ha[:, 0]
            cross_norm = mx.sqrt(cross_x * cross_x + cross_y * cross_y + cross_z * cross_z)
            dot_val = mx.sum(vec_hd * vec_ha, axis=-1)
            ang_deg_mx = mx.arctan2(cross_norm, dot_val) * (180.0 / float(np.pi))
            chunk_contacts_mx = (dist_mx <= dist_cut) & (ang_deg_mx >= ang_cut)
            borderline_mx = (
                (mx.abs(dist_mx - dist_cut) <= _HBOND_DIST_REFINE_MARGIN)
                | (mx.abs(ang_deg_mx - ang_cut) <= _HBOND_ANGLE_REFINE_MARGIN_DEG)
                | (hd_r2_mx < 1e-4)
                | (ha_r2_mx < 1e-4)
                | (~mx.isfinite(dist_mx))
                | (~mx.isfinite(ang_deg_mx))
            )
            if cells is not None:
                # Near an image boundary FP32 can reverse a vector without
                # changing its length. Either imaged leg can change the angle.
                image_risk = hd_r2_mx >= safe_radius * safe_radius
                if dist_cut >= safe_radius:
                    image_risk = image_risk | (dist_mx >= safe_radius)
                borderline_mx = borderline_mx | ((dist_mx <= dist_cut) & image_risk)
            any_borderline_mx = mx.any(borderline_mx)
            mx.eval(chunk_contacts_mx, any_borderline_mx)

            chunk_contacts = np.asarray(chunk_contacts_mx, dtype=bool).copy()
            if bool(any_borderline_mx.item()):
                b_idx = np.flatnonzero(np.asarray(borderline_mx, dtype=bool))
                chunk_contacts[b_idx] = _eval_hbonds_fp64(
                    frame_pos_f64, sub_trip[b_idx], mat_f64, inv_f64, is_ortho,
                    donor_mode=donor_mode, dist_cut=dist_cut, ang_cut=ang_cut,
                )

            contacts[fi, c0:c1] = chunk_contacts

    # Restore caller indices without retaining a second triplet table.
    for c0 in range(0, n_cand, cand_chunk):
        block = triplets[c0 : c0 + cand_chunk]
        block[:] = sites[block]
    occupancy = (
        np.mean(contacts, axis=0, dtype=np.float64)
        if n_frames > 0
        else np.zeros((n_cand,), dtype=np.float64)
    )
    counts = np.sum(contacts, axis=1, dtype=np.int64)
    return HBondAnalysisResult(
        contacts=contacts,
        triplets=triplets,
        occupancy=occupancy,
        counts_per_frame=counts,
        distance_cutoff=dist_cut,
        angle_cutoff_deg=ang_cut,
        distance_mode=distance_mode,
    )


def _normalize_probe_points(
    probe_points: Any,
    *,
    n_frames: int,
    is_single_frame: bool,
) -> np.ndarray:
    """Normalize probe coordinates to ``(n_frames, n_probes, 3)`` float64."""

    arr = np.asarray(probe_points, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        msg = "probe_points must contain finite coordinates"
        raise ValueError(msg)
    if arr.ndim == 1:
        if arr.shape != (3,):
            msg = "1D probe_points must have shape (3,)"
            raise ValueError(msg)
        return np.broadcast_to(arr[None, None, :], (n_frames, 1, 3)).copy()
    if arr.ndim == 2:
        if arr.shape[1] != 3:
            msg = "2D probe_points must have shape (n_probes, 3)"
            raise ValueError(msg)
        return np.broadcast_to(arr[None, :, :], (n_frames, arr.shape[0], 3)).copy()
    if arr.ndim == 3:
        if is_single_frame:
            msg = "3D probe_points requires multi-frame positions with shape (n_frames, n_atoms, 3)"
            raise ValueError(msg)
        if arr.shape[0] != n_frames or arr.shape[2] != 3:
            msg = f"3D probe_points must have shape ({n_frames}, n_probes, 3), got {arr.shape}"
            raise ValueError(msg)
        return arr.copy()
    msg = "probe_points must have shape (3,), (n_probes, 3), or (n_frames, n_probes, 3)"
    raise ValueError(msg)


def _normalize_projection_axes(
    projection_axes: Any,
    *,
    n_frames: int,
    n_probes: int,
    is_single_frame: bool,
) -> np.ndarray | None:
    """Normalize optional projection axes to unit vectors ``(n_frames, n_probes, 3)``."""

    if projection_axes is None:
        return None
    arr = np.asarray(projection_axes, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        msg = "projection_axes must contain finite values"
        raise ValueError(msg)
    if arr.ndim == 1:
        if arr.shape != (3,):
            msg = "1D projection_axes must have shape (3,)"
            raise ValueError(msg)
        expanded = np.broadcast_to(arr[None, None, :], (n_frames, n_probes, 3)).copy()
    elif arr.ndim == 2:
        if arr.shape != (n_probes, 3):
            msg = f"2D projection_axes must have shape ({n_probes}, 3), got {arr.shape}"
            raise ValueError(msg)
        expanded = np.broadcast_to(arr[None, :, :], (n_frames, n_probes, 3)).copy()
    elif arr.ndim == 3:
        if is_single_frame or arr.shape != (n_frames, n_probes, 3):
            msg = (
                f"3D projection_axes must have shape ({n_frames}, {n_probes}, 3), "
                f"got {arr.shape}"
            )
            raise ValueError(msg)
        expanded = arr.copy()
    else:
        msg = "projection_axes must have shape (3,), (n_probes, 3), or (n_frames, n_probes, 3)"
        raise ValueError(msg)

    norms = np.linalg.norm(expanded, axis=-1, keepdims=True)
    if np.any(norms <= 1e-12):
        msg = "projection_axes vectors must have non-zero length"
        raise ValueError(msg)
    return expanded / norms


def _normalize_exclude_indices(
    exclude_indices: Any,
    *,
    n_atoms: int,
    n_probes: int,
) -> list[frozenset[int]]:
    """Parse shared or per-probe exclusion indices into one frozenset per probe."""

    if exclude_indices is None:
        return [frozenset() for _ in range(n_probes)]

    def _validate_one_set(items: Any) -> frozenset[int]:
        if isinstance(items, (set, frozenset)):
            items = list(items)
        raw = np.asarray(items)
        if raw.size == 0:
            return frozenset()
        if raw.ndim != 1:
            msg = "each exclusion entry must be a 1D sequence of atom indices"
            raise ValueError(msg)
        if raw.dtype == bool or not np.issubdtype(raw.dtype, np.integer):
            msg = "exclude_indices must contain integer atom indices, not booleans or floats"
            raise ValueError(msg)
        if isinstance(items, (list, tuple)) and any(
            isinstance(v, (bool, np.bool_)) for v in items
        ):
            msg = "exclude_indices must contain integer atom indices, not booleans"
            raise ValueError(msg)
        arr = raw.astype(np.int64, copy=False)
        if np.any(arr < 0) or np.any(arr >= n_atoms):
            msg = f"exclude_indices values must lie in [0, {n_atoms})"
            raise ValueError(msg)
        return frozenset(int(val) for val in arr)

    if isinstance(exclude_indices, np.ndarray):
        if exclude_indices.ndim == 1:
            shared = _validate_one_set(exclude_indices)
            return [shared for _ in range(n_probes)]
        if exclude_indices.ndim == 2:
            if exclude_indices.shape[0] != n_probes:
                msg = (
                    f"2D exclude_indices must have length n_probes={n_probes}, "
                    f"got {exclude_indices.shape[0]}"
                )
                raise ValueError(msg)
            return [_validate_one_set(row) for row in exclude_indices]
        msg = "exclude_indices must be a 1D sequence or per-probe sequence of sequences"
        raise ValueError(msg)

    seq = list(exclude_indices)
    if len(seq) == 0:
        return [frozenset() for _ in range(n_probes)]

    first = seq[0]
    if not isinstance(first, (list, tuple, set, frozenset, np.ndarray, range)):
        shared = _validate_one_set(seq)
        return [shared for _ in range(n_probes)]

    if len(seq) != n_probes:
        msg = f"per-probe exclude_indices must have length n_probes={n_probes}, got {len(seq)}"
        raise ValueError(msg)
    return [_validate_one_set(entry) for entry in seq]


def _cell_perpendicular_heights(inv_matrix: np.ndarray) -> np.ndarray:
    """Return the three perpendicular box face heights ``1 / ||col_i(H^-1)||``."""

    col_norms = np.linalg.norm(inv_matrix, axis=0)
    return 1.0 / col_norms


def _real_space_image_shifts(
    matrix: np.ndarray,
    inv_matrix: np.ndarray,
    cutoff: float,
) -> np.ndarray:
    """Enumerate all integer lattice shifts ``n @ H`` reachable within ``cutoff``."""

    heights = _cell_perpendicular_heights(inv_matrix)
    n_max = [int(ceil(cutoff / float(h) + 0.5)) for h in heights]
    ranges = [range(-m, m + 1) for m in n_max]
    int_shifts = np.asarray(
        [(i, j, k) for i in ranges[0] for j in ranges[1] for k in ranges[2]],
        dtype=np.float64,
    )
    return int_shifts @ matrix


def _resolve_ewald_parameters(
    matrix: np.ndarray,
    inv_matrix: np.ndarray,
    *,
    mode: str,
    alpha: float | None,
    cutoff: float | None,
    kmax: int,
    pme_mesh_shape: tuple[int, int, int] = (32, 32, 32),
) -> tuple[float, float]:
    """Choose balanced Ewald splitting ``alpha`` and real-space ``cutoff``."""

    heights = _cell_perpendicular_heights(inv_matrix)
    h_min = float(np.min(heights))
    row_norms = np.linalg.norm(matrix, axis=1)
    # Shortest perpendicular distance from origin to the reciprocal parallelepiped faces.
    b_perp_min = 2.0 * np.pi / float(np.max(row_norms))

    if mode == "ewald":
        if alpha is None:
            if cutoff is None:
                resolved_alpha = max(1e-3, (float(kmax) * b_perp_min) / 9.0)
                resolved_cutoff = 5.0 / resolved_alpha
            else:
                resolved_cutoff = float(cutoff)
                resolved_alpha = 3.5 / resolved_cutoff
        else:
            resolved_alpha = float(alpha)
            resolved_cutoff = 5.0 / resolved_alpha if cutoff is None else float(cutoff)
        return resolved_alpha, resolved_cutoff

    # Mode "pme": bound alpha by both real-space cutoff and the reciprocal Nyquist face height.
    mesh_nyq = np.asarray([n // 2 for n in pme_mesh_shape], dtype=np.float64)
    k_nyq_min = float(np.min(2.0 * np.pi * mesh_nyq / row_norms))
    if alpha is None:
        base_cutoff = 0.5 * h_min if cutoff is None else float(cutoff)
        resolved_alpha = max(1e-3, min(3.2 / base_cutoff, k_nyq_min / 6.0))
        resolved_cutoff = (
            max(0.5 * h_min, 5.0 / resolved_alpha) if cutoff is None else float(cutoff)
        )
    else:
        resolved_alpha = float(alpha)
        resolved_cutoff = (
            max(0.5 * h_min, 5.0 / resolved_alpha) if cutoff is None else float(cutoff)
        )
    return resolved_alpha, resolved_cutoff


def _ewald_direct_field_frame(
    positions: np.ndarray,
    charges: np.ndarray,
    probes: np.ndarray,
    active_mask: np.ndarray,
    *,
    matrix: np.ndarray,
    inv_matrix: np.ndarray,
    alpha: float,
    cutoff: float,
    coulomb_constant: float,
) -> np.ndarray:
    """Compute Ewald real-space electric field at ``probes`` for one frame."""

    n_probes = probes.shape[0]
    active_idx = np.flatnonzero(active_mask)
    if active_idx.size == 0 or n_probes == 0:
        return np.zeros((n_probes, 3), dtype=np.float64)

    active_pos = positions[active_idx]
    active_q = charges[active_idx]
    shifts = _real_space_image_shifts(matrix, inv_matrix, cutoff)

    # Reduce base displacements into fractional [-0.5, 0.5]^3 before adding shifts.
    raw_disp = probes[:, None, :] - active_pos[None, :, :]
    frac = raw_disp @ inv_matrix
    base_disp = raw_disp - np.round(frac) @ matrix

    cutoff_sq = cutoff * cutoff
    two_alpha_over_sqrt_pi = 2.0 * alpha / sqrt(np.pi)
    alpha_sq = alpha * alpha
    field = np.zeros((n_probes, 3), dtype=np.float64)

    for shift in shifts:
        disp = base_disp + shift[None, None, :]
        r2 = np.sum(disp * disp, axis=-1)
        if np.any(r2 < 1e-24):
            msg = "probe point coincides with a non-excluded charge"
            raise ValueError(msg)
        within = r2 < cutoff_sq
        if not np.any(within):
            continue
        safe_r2 = np.where(within, r2, 1.0)
        dist = np.sqrt(safe_r2)
        prefactor = (
            erfc(alpha * dist) / (safe_r2 * dist)
            + two_alpha_over_sqrt_pi * np.exp(-alpha_sq * safe_r2) / safe_r2
        )
        prefactor = np.where(within, prefactor, 0.0) * active_q[None, :]
        field += np.sum(prefactor[:, :, None] * disp, axis=1)

    return coulomb_constant * field


def _pme_direct_field_frame_mx(
    positions: np.ndarray,
    charges: np.ndarray,
    probes: np.ndarray,
    active_mask: np.ndarray,
    *,
    matrix: np.ndarray,
    inv_matrix: np.ndarray,
    alpha: float,
    cutoff: float,
    coulomb_constant: float,
) -> np.ndarray:
    """Compute PME real-space electric field at ``probes`` in bounded MLX chunks."""

    n_probes = probes.shape[0]
    active_idx = np.flatnonzero(active_mask)
    if active_idx.size == 0 or n_probes == 0:
        return np.zeros((n_probes, 3), dtype=np.float64)

    active_pos = positions[active_idx]
    active_q = charges[active_idx]
    shifts = _real_space_image_shifts(matrix, inv_matrix, cutoff)
    shifts_mx = as_mx_array(shifts, dtype=mx.float32)

    cutoff_sq = float(cutoff * cutoff)
    two_alpha_over_sqrt_pi = float(2.0 * alpha / sqrt(np.pi))
    alpha_f32 = float(alpha)
    alpha_sq = float(alpha * alpha)

    # Bound combined FP64 + MLX scratch to <= 16 MiB.
    active_chunk = max(1, _EWALD_SCRATCH_CAP_BYTES // max(1, n_probes * 128))
    field_total = np.zeros((n_probes, 3), dtype=np.float64)

    for a0 in range(0, active_idx.size, active_chunk):
        a1 = min(active_idx.size, a0 + active_chunk)
        # Reduce base displacements in FP64 into [-0.5, 0.5]^3 before casting to FP32.
        raw_disp = probes[:, None, :] - active_pos[None, a0:a1, :]
        frac = raw_disp @ inv_matrix
        base_disp_f64 = raw_disp - np.round(frac) @ matrix
        base_disp_mx = as_mx_array(base_disp_f64, dtype=mx.float32)
        q_mx = as_mx_array(active_q[a0:a1], dtype=mx.float32)

        chunk_field_mx = mx.zeros((n_probes, 3), dtype=mx.float32)
        coincident_mx = mx.array(False)
        for s_idx in range(shifts.shape[0]):
            disp = base_disp_mx + shifts_mx[s_idx][None, None, :]
            r2 = mx.sum(disp * disp, axis=-1)
            coincident_mx = coincident_mx | mx.any(r2 < 1e-12)
            within = r2 < cutoff_sq
            safe_r2 = mx.where(within, mx.maximum(r2, 1e-12), 1.0)
            dist = mx.sqrt(safe_r2)
            erfc_val = 1.0 - mx.erf(alpha_f32 * dist)
            prefactor = (
                erfc_val / (safe_r2 * dist)
                + two_alpha_over_sqrt_pi * mx.exp(-alpha_sq * safe_r2) / safe_r2
            )
            prefactor = mx.where(within, prefactor, 0.0) * q_mx[None, :]
            chunk_field_mx = chunk_field_mx + mx.sum(prefactor[:, :, None] * disp, axis=1)
            if (s_idx + 1) % 8 == 0:
                mx.eval(coincident_mx, chunk_field_mx)

        mx.eval(coincident_mx, chunk_field_mx)
        if bool(coincident_mx.item()):
            # Evaluate close pairs (r2 < 1e-12) in exact FP64 so r2 in [1e-24, 1e-12)
            # is never clamped and r2 < 1e-24 raises ValueError.
            chunk_mask = np.zeros(positions.shape[0], dtype=bool)
            chunk_mask[active_idx[a0:a1]] = True
            field_total += (
                _ewald_direct_field_frame(
                    positions,
                    charges,
                    probes,
                    chunk_mask,
                    matrix=matrix,
                    inv_matrix=inv_matrix,
                    alpha=alpha,
                    cutoff=cutoff,
                    coulomb_constant=1.0,
                )
            )
        else:
            field_total += np.asarray(chunk_field_mx, dtype=np.float64)

    return coulomb_constant * field_total


def _ewald_reciprocal_field_frame(
    positions: np.ndarray,
    charges: np.ndarray,
    probes: np.ndarray,
    active_mask: np.ndarray,
    *,
    matrix: np.ndarray,
    inv_matrix: np.ndarray,
    alpha: float,
    kmax: int,
    coulomb_constant: float,
) -> np.ndarray:
    """Compute exact periodic Ewald reciprocal-space field with bounded tiled phases."""

    n_probes = probes.shape[0]
    active_idx = np.flatnonzero(active_mask)
    if active_idx.size == 0 or n_probes == 0:
        return np.zeros((n_probes, 3), dtype=np.float64)

    active_pos = positions[active_idx]
    active_q = charges[active_idx]
    volume = float(np.linalg.det(matrix))
    recip_basis = 2.0 * np.pi * inv_matrix.T

    # Use half-space lattice vectors (k > 0 lexicographically) and double the sum.
    half_indices: list[tuple[int, int, int]] = []
    for m0 in range(-kmax, kmax + 1):
        for m1 in range(-kmax, kmax + 1):
            for m2 in range(-kmax, kmax + 1):
                if (m0, m1, m2) > (0, 0, 0):
                    half_indices.append((m0, m1, m2))
    if not half_indices:
        return np.zeros((n_probes, 3), dtype=np.float64)

    m_grid = np.asarray(half_indices, dtype=np.float64)
    k_vecs = m_grid @ recip_basis
    k2 = np.sum(k_vecs * k_vecs, axis=-1)
    weights = (
        2.0
        * coulomb_constant
        * (4.0 * np.pi / volume)
        * np.exp(-k2 / (4.0 * alpha * alpha))
        / k2
    )

    n_k = k_vecs.shape[0]
    n_active = active_idx.size
    # Tile wavevectors so k_chunk x (n_active + n_probes) stays within 16 MiB.
    k_chunk = max(1, _EWALD_SCRATCH_CAP_BYTES // max(1, 24 * (n_active + n_probes)))
    field = np.zeros((n_probes, 3), dtype=np.float64)
    for k0 in range(0, n_k, k_chunk):
        k1 = min(n_k, k0 + k_chunk)
        k_sub = k_vecs[k0:k1]
        w_sub = weights[k0:k1]
        k_dot_r = k_sub @ active_pos.T
        cos_sum = np.cos(k_dot_r) @ active_q
        sin_sum = np.sin(k_dot_r) @ active_q
        k_dot_p = probes @ k_sub.T
        # sum_j q_j sin(k . (r_p - r_j)) = sin(k . r_p) * cos_sum - cos(k . r_p) * sin_sum
        phase = np.sin(k_dot_p) * cos_sum[None, :] - np.cos(k_dot_p) * sin_sum[None, :]
        field += (phase * w_sub[None, :]) @ k_sub
    return field


def _load_pme_helpers() -> tuple[Any, Any, Any]:
    """Import PME reciprocal helpers on demand without masking import errors."""

    from mlx_atomistic.pme import (
        _assign_charges_bspline_mx,
        _influence_function_mx,
        _interpolate_bspline_mx,
    )

    return (
        _assign_charges_bspline_mx,
        _influence_function_mx,
        _interpolate_bspline_mx,
    )


def _pme_reciprocal_field_orthorhombic(
    positions: np.ndarray,
    charges: np.ndarray,
    probes: np.ndarray,
    active_mask: np.ndarray,
    *,
    cell_lengths: np.ndarray,
    alpha: float,
    mesh_shape: tuple[int, int, int],
    pme_order: int,
    coulomb_constant: float,
    pme_helpers: tuple[Any, Any, Any] | None = None,
) -> np.ndarray:
    """Compute PME reciprocal electric field via `mlx_atomistic.pme` on an orthorhombic cell."""

    n_probes = probes.shape[0]
    active_idx = np.flatnonzero(active_mask)
    if active_idx.size == 0 or n_probes == 0:
        return np.zeros((n_probes, 3), dtype=np.float64)

    assign_charges_bspline_mx, influence_function_mx, interpolate_bspline_mx = (
        _load_pme_helpers() if pme_helpers is None else pme_helpers
    )
    active_pos = positions[active_idx]
    active_q = charges[active_idx]
    # Wrap in FP64 before casting to FP32 so drifted trajectories keep sub-Angstrom accuracy.
    wrapped_active_pos = (
        active_pos - np.floor(active_pos / cell_lengths[None, :]) * cell_lengths[None, :]
    )
    wrapped_probes = probes - np.floor(probes / cell_lengths[None, :]) * cell_lengths[None, :]
    lengths_mx = as_mx_array(cell_lengths, dtype=mx.float32)
    charge_grid = assign_charges_bspline_mx(
        as_mx_array(wrapped_active_pos, dtype=mx.float32),
        as_mx_array(active_q, dtype=mx.float32),
        lengths_mx,
        mesh_shape,
        assignment_order=pme_order,
    )
    influence_k, wavevectors, _ = influence_function_mx(
        cell_lengths,
        mesh_shape,
        alpha=alpha,
        coulomb_constant=coulomb_constant,
        deconvolve_assignment=True,
        assignment_order=pme_order,
    )
    phi_hat = influence_k * mx.fft.fftn(charge_grid)
    kx, ky, kz = wavevectors
    field_hat = mx.stack(
        (
            (-1j * kx) * phi_hat,
            (-1j * ky) * phi_hat,
            (-1j * kz) * phi_hat,
        ),
        axis=0,
    )
    grid_size = float(np.prod(mesh_shape, dtype=np.int64))
    field_grid = (
        mx.moveaxis(
            mx.real(mx.fft.ifftn(field_hat, axes=(-3, -2, -1))),
            0,
            -1,
        )
        * grid_size
    )
    probes_mx = as_mx_array(wrapped_probes, dtype=mx.float32)
    field_at_probes = interpolate_bspline_mx(
        probes_mx,
        field_grid,
        lengths_mx,
        assignment_order=pme_order,
    )
    mx.eval(field_at_probes)
    return np.asarray(field_at_probes, dtype=np.float64)


def _pme_reciprocal_field_triclinic(
    positions: np.ndarray,
    charges: np.ndarray,
    probes: np.ndarray,
    active_mask: np.ndarray,
    *,
    matrix: np.ndarray,
    inv_matrix: np.ndarray,
    alpha: float,
    mesh_shape: tuple[int, int, int],
    pme_order: int,
    coulomb_constant: float,
    pme_helpers: tuple[Any, Any, Any] | None = None,
) -> np.ndarray:
    """Compute PME reciprocal electric field via MLX fractional B-splines and FFT."""

    n_probes = probes.shape[0]
    active_idx = np.flatnonzero(active_mask)
    if active_idx.size == 0 or n_probes == 0:
        return np.zeros((n_probes, 3), dtype=np.float64)

    assign_charges_bspline_mx, influence_function_mx, interpolate_bspline_mx = (
        _load_pme_helpers() if pme_helpers is None else pme_helpers
    )
    active_pos = positions[active_idx]
    active_q = charges[active_idx]
    # Wrap in FP64 before casting to FP32 so drifted trajectories keep sub-Angstrom accuracy.
    frac_atoms = active_pos @ inv_matrix
    wrapped_active_pos = (frac_atoms - np.floor(frac_atoms)) @ matrix
    frac_probes = probes @ inv_matrix
    wrapped_probes = (frac_probes - np.floor(frac_probes)) @ matrix

    cell_lengths_mx = as_mx_array(np.linalg.norm(matrix, axis=1), dtype=mx.float32)
    inv_matrix_mx = as_mx_array(inv_matrix, dtype=mx.float32)
    charge_grid = assign_charges_bspline_mx(
        as_mx_array(wrapped_active_pos, dtype=mx.float32),
        as_mx_array(active_q, dtype=mx.float32),
        cell_lengths_mx,
        mesh_shape,
        assignment_order=pme_order,
        inv_cell_matrix=inv_matrix_mx,
    )
    influence_k, wavevectors, _ = influence_function_mx(
        matrix,
        mesh_shape,
        alpha=alpha,
        coulomb_constant=coulomb_constant,
        deconvolve_assignment=True,
        assignment_order=pme_order,
    )
    phi_hat = influence_k * mx.fft.fftn(charge_grid)
    kx, ky, kz = wavevectors
    field_hat = mx.stack(
        (
            (-1j * kx) * phi_hat,
            (-1j * ky) * phi_hat,
            (-1j * kz) * phi_hat,
        ),
        axis=0,
    )
    grid_size = float(np.prod(mesh_shape, dtype=np.int64))
    field_grid = (
        mx.moveaxis(
            mx.real(mx.fft.ifftn(field_hat, axes=(-3, -2, -1))),
            0,
            -1,
        )
        * grid_size
    )
    probes_mx = as_mx_array(wrapped_probes, dtype=mx.float32)
    field_at_probes = interpolate_bspline_mx(
        probes_mx,
        field_grid,
        cell_lengths_mx,
        assignment_order=pme_order,
        inv_cell_matrix=inv_matrix_mx,
    )
    mx.eval(field_at_probes)
    return np.asarray(field_at_probes, dtype=np.float64)


def compute_local_electric_field(
    positions: Any,
    charges: Any,
    probe_points: Any,
    *,
    exclude_indices: Any = None,
    cell: Any = None,
    mode: Literal["minimum_image", "ewald", "pme"] = "minimum_image",
    cutoff: float | None = None,
    alpha: float | None = None,
    kmax: int = 6,
    pme_mesh_shape: tuple[int, int, int] = (32, 32, 32),
    pme_order: int = 5,
    coulomb_constant: float = COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
    projection_axes: Any = None,
) -> ElectricFieldResult:
    """Compute the local electrostatic field at probe coordinates.

    Evaluates ``E(r_p) = -grad_p phi(r_p)`` in both ``kJ / (mol * A * e)`` and
    ``MV / cm`` using bare minimum-image Coulomb summation, exact periodic Ewald
    summation, or particle-mesh Ewald (PME) reciprocal interpolation. Periodic
    ``"ewald"`` and ``"pme"`` modes use tinfoil (conducting) boundary conditions
    with the ``k = 0`` mode omitted, corresponding physically to a uniform
    neutralizing background whenever the included charge sum is nonzero. Atoms
    in ``exclude_indices`` are omitted from generating field at their associated
    probe points.

    Args:
        positions: Atomic coordinates in Angstrom with shape ``(n_atoms, 3)`` or
            ``(n_frames, n_atoms, 3)``.
        charges: Partial atomic charges in elementary charge ``e`` with shape
            ``(n_atoms,)``.
        probe_points: Probe coordinates in Angstrom with shape ``(3,)``,
            ``(n_probes, 3)``, or ``(n_frames, n_probes, 3)``. A 1D ``(3,)``
            probe is promoted to ``n_probes = 1``. A 2D ``(n_probes, 3)`` array
            is broadcast across all frames for multi-frame ``positions``.
        exclude_indices: Optional atom indices excluded from generating field at
            the probe points (for example, chromophore atoms). Accepts a 1D
            sequence shared across all probes or a per-probe sequence of
            sequences of length ``n_probes``. Defaults to ``None``.
        cell: Optional periodic cell (orthorhombic or triclinic, static or
            per-frame). Required when ``mode`` is ``"ewald"`` or ``"pme"``.
            Defaults to ``None``.
        mode: Electrostatics mode, one of ``"minimum_image"``, ``"ewald"``, or
            ``"pme"``. Defaults to ``"minimum_image"``.
        cutoff: Optional real-space cutoff in Angstrom. Defaults to ``None``.
        alpha: Optional Ewald splitting parameter in ``A^-1``. Defaults to
            ``None`` (selected automatically from the cell and ``kmax`` or
            ``cutoff``).
        kmax: Maximum integer reciprocal wavevector index per axis for
            ``mode="ewald"``. Defaults to ``6``. When ``cutoff`` or ``alpha``
            is supplied explicitly and ``kmax * b_perp_min / (2 * alpha) < 3.0``
            (the existing reciprocal Gaussian tail factor ``exp(-eta^2) > exp(-9)``),
            emits one conservative ``UserWarning`` per call recommending
            explicit ``kmax`` convergence checks or ``mode="pme"`` without
            changing numerical results or ``kmax``.
        pme_mesh_shape: Three-dimensional FFT mesh dimensions for
            ``mode="pme"``. Defaults to ``(32, 32, 32)``.
        pme_order: Cardinal B-spline assignment order for ``mode="pme"``
            (2, 4, or 5). Defaults to ``5``.
        coulomb_constant: Coulomb prefactor in ``kJ * A / (mol * e^2)``.
            Defaults to `COULOMB_CONSTANT_KJ_MOL_ANGSTROM`.
        projection_axes: Optional axis vectors with shape ``(3,)``,
            ``(n_probes, 3)``, or ``(n_frames, n_probes, 3)`` normalized
            internally to project ``E . u_hat`` in ``MV / cm``. Defaults to
            ``None``.

    Returns:
        An `ElectricFieldResult` containing field vectors in
        ``kJ / (mol * A * e)`` and ``MV / cm``, magnitudes in ``MV / cm``, and
        optional signed projections in ``MV / cm``.

    Raises:
        ValueError: If inputs, mode, cell requirements, cutoffs, or probe
            singularities are invalid.
    """

    if mode not in _SUPPORTED_FIELD_MODES:
        choices = ", ".join(_SUPPORTED_FIELD_MODES)
        msg = f"mode must be one of: {choices}"
        raise ValueError(msg)
    if cutoff is not None and (not np.isfinite(cutoff) or float(cutoff) <= 0.0):
        msg = "cutoff must be finite and positive when provided"
        raise ValueError(msg)
    if alpha is not None and (not np.isfinite(alpha) or float(alpha) <= 0.0):
        msg = "alpha must be finite and positive when provided"
        raise ValueError(msg)
    if isinstance(kmax, (bool, np.bool_)) or int(kmax) != kmax or kmax < 1:
        msg = "kmax must be a positive integer"
        raise ValueError(msg)
    if not np.isfinite(coulomb_constant):
        msg = "coulomb_constant must be finite"
        raise ValueError(msg)
    if mode == "pme":
        if len(pme_mesh_shape) != 3 or any(int(n) != n or n < 4 for n in pme_mesh_shape):
            msg = "pme_mesh_shape must contain three integers >= 4"
            raise ValueError(msg)
        if pme_order not in (2, 4, 5):
            msg = "pme_order must be one of 2, 4, or 5"
            raise ValueError(msg)

    pos_3d, is_single = _normalize_positions(positions)
    n_frames, n_atoms, _ = pos_3d.shape
    charges_arr = np.asarray(charges, dtype=np.float64)
    if charges_arr.shape != (n_atoms,) or not np.all(np.isfinite(charges_arr)):
        msg = f"charges must be finite with shape ({n_atoms},), got {charges_arr.shape}"
        raise ValueError(msg)

    probes_3d = _normalize_probe_points(
        probe_points,
        n_frames=n_frames,
        is_single_frame=is_single,
    )
    n_probes = probes_3d.shape[1]
    axes_3d = _normalize_projection_axes(
        projection_axes,
        n_frames=n_frames,
        n_probes=n_probes,
        is_single_frame=is_single,
    )
    excl_sets = _normalize_exclude_indices(
        exclude_indices,
        n_atoms=n_atoms,
        n_probes=n_probes,
    )
    cells = _normalize_cells(cell, n_frames, is_single_frame=is_single)
    if mode in {"ewald", "pme"} and cells is None:
        msg = f"periodic cell is required for mode={mode!r}"
        raise ValueError(msg)

    if mode == "minimum_image":
        cells = _image_cells(cells)

    # Group probes sharing the same exclusion set to avoid redundant reciprocal work.
    excl_groups: dict[frozenset[int], list[int]] = {}
    for probe_idx, excl_set in enumerate(excl_sets):
        excl_groups.setdefault(excl_set, []).append(probe_idx)

    field_kj = np.zeros((n_frames, n_probes, 3), dtype=np.float64)
    coulomb_val = float(coulomb_constant)
    pme_helpers = _load_pme_helpers() if mode == "pme" else None
    explicit_ewald_split = mode == "ewald" and (cutoff is not None or alpha is not None)
    worst_ewald_underres: tuple[float, float, float, int] | None = None

    for frame_idx in range(n_frames):
        frame_pos = pos_3d[frame_idx]
        frame_probes = probes_3d[frame_idx]

        if mode == "minimum_image":
            for excl_set, probe_indices in excl_groups.items():
                active_mask = np.ones(n_atoms, dtype=bool)
                if excl_set:
                    active_mask[list(excl_set)] = False
                active_idx = np.flatnonzero(active_mask)
                if active_idx.size == 0:
                    continue
                p_idx = np.asarray(probe_indices, dtype=np.int64)
                disp = frame_probes[p_idx, None, :] - frame_pos[None, active_idx, :]
                if cells is not None:
                    matrices, inv_matrices, ortho_flags = cells
                    disp = _minimum_image_single(
                        disp,
                        matrices[frame_idx],
                        inv_matrices[frame_idx],
                        bool(ortho_flags[frame_idx]),
                    )
                r2 = np.sum(disp * disp, axis=-1)
                if np.any(r2 < 1e-24):
                    msg = "probe point coincides with a non-excluded charge"
                    raise ValueError(msg)
                if cutoff is not None:
                    within = r2 < (float(cutoff) * float(cutoff))
                    safe_r2 = np.where(within, r2, 1.0)
                    inv_r3 = np.where(within, 1.0 / (safe_r2 * np.sqrt(safe_r2)), 0.0)
                else:
                    inv_r3 = 1.0 / (r2 * np.sqrt(r2))
                q_active = charges_arr[active_idx]
                field_kj[frame_idx, p_idx, :] = coulomb_val * np.sum(
                    (q_active[None, :] * inv_r3)[:, :, None] * disp,
                    axis=1,
                )
            continue

        assert cells is not None
        matrices, inv_matrices, ortho_flags = cells
        mat = matrices[frame_idx]
        inv_mat = inv_matrices[frame_idx]
        is_ortho = bool(ortho_flags[frame_idx])
        resolved_alpha, resolved_cutoff = _resolve_ewald_parameters(
            mat,
            inv_mat,
            mode=mode,
            alpha=alpha,
            cutoff=cutoff,
            kmax=int(kmax),
            pme_mesh_shape=tuple(int(n) for n in pme_mesh_shape),
        )

        if mode == "ewald":
            if explicit_ewald_split:
                row_norms = np.linalg.norm(mat, axis=1)
                b_perp_min = 2.0 * np.pi / float(np.max(row_norms))
                eta_k = (float(int(kmax)) * b_perp_min) / (2.0 * resolved_alpha)
                if eta_k < 3.0 and (
                    worst_ewald_underres is None or eta_k < worst_ewald_underres[0]
                ):
                    suggested_kmax = max(
                        int(kmax) + 1,
                        ceil(9.0 * resolved_alpha / b_perp_min),
                    )
                    worst_ewald_underres = (
                        eta_k,
                        resolved_alpha,
                        b_perp_min,
                        suggested_kmax,
                    )
            for excl_set, probe_indices in excl_groups.items():
                active_mask = np.ones(n_atoms, dtype=bool)
                if excl_set:
                    active_mask[list(excl_set)] = False
                p_idx = np.asarray(probe_indices, dtype=np.int64)
                p_coords = frame_probes[p_idx]
                direct = _ewald_direct_field_frame(
                    frame_pos,
                    charges_arr,
                    p_coords,
                    active_mask,
                    matrix=mat,
                    inv_matrix=inv_mat,
                    alpha=resolved_alpha,
                    cutoff=resolved_cutoff,
                    coulomb_constant=coulomb_val,
                )
                recip = _ewald_reciprocal_field_frame(
                    frame_pos,
                    charges_arr,
                    p_coords,
                    active_mask,
                    matrix=mat,
                    inv_matrix=inv_mat,
                    alpha=resolved_alpha,
                    kmax=int(kmax),
                    coulomb_constant=coulomb_val,
                )
                field_kj[frame_idx, p_idx, :] = direct + recip
            continue

        # Mode "pme": reuse one reciprocal mesh per unique exclusion set.
        mesh_tuple = (
            int(pme_mesh_shape[0]),
            int(pme_mesh_shape[1]),
            int(pme_mesh_shape[2]),
        )
        for excl_set, probe_indices in excl_groups.items():
            active_mask = np.ones(n_atoms, dtype=bool)
            if excl_set:
                active_mask[list(excl_set)] = False
            p_idx = np.asarray(probe_indices, dtype=np.int64)
            p_coords = frame_probes[p_idx]
            direct = _pme_direct_field_frame_mx(
                frame_pos,
                charges_arr,
                p_coords,
                active_mask,
                matrix=mat,
                inv_matrix=inv_mat,
                alpha=resolved_alpha,
                cutoff=resolved_cutoff,
                coulomb_constant=coulomb_val,
            )
            if is_ortho:
                recip = _pme_reciprocal_field_orthorhombic(
                    frame_pos,
                    charges_arr,
                    p_coords,
                    active_mask,
                    cell_lengths=np.diag(mat),
                    alpha=resolved_alpha,
                    mesh_shape=mesh_tuple,
                    pme_order=int(pme_order),
                    coulomb_constant=coulomb_val,
                    pme_helpers=pme_helpers,
                )
            else:
                recip = _pme_reciprocal_field_triclinic(
                    frame_pos,
                    charges_arr,
                    p_coords,
                    active_mask,
                    matrix=mat,
                    inv_matrix=inv_mat,
                    alpha=resolved_alpha,
                    mesh_shape=mesh_tuple,
                    pme_order=int(pme_order),
                    coulomb_constant=coulomb_val,
                    pme_helpers=pme_helpers,
                )
            field_kj[frame_idx, p_idx, :] = direct + recip

    if worst_ewald_underres is not None:
        eta_k, warn_alpha, warn_b_perp, suggested_kmax = worst_ewald_underres
        tail_bound = float(np.exp(-(eta_k * eta_k)))
        warnings.warn(
            f"mode='ewald' reciprocal cutoff kmax={int(kmax)} may under-resolve the "
            f"explicit Ewald split (k_face / (2 * alpha) = {eta_k:.3g} < 3.0, "
            f"Gaussian tail factor exp(-eta^2) = {tail_bound:.2e} for "
            f"alpha={warn_alpha:.4g} A^-1 and shortest reciprocal face spacing "
            f"{warn_b_perp:.4g} A^-1). This is a conservative reciprocal-truncation "
            "warning rather than a proven error. Verify convergence with a larger "
            f"kmax (at least {suggested_kmax} matches the automatic 4.5 split factor) "
            "or switch to mode='pme' for large cells.",
            UserWarning,
            stacklevel=2,
        )

    field_mv = field_kj * KJ_MOL_ANGSTROM_E_TO_MV_CM
    magnitude_mv = np.linalg.norm(field_mv, axis=-1)
    projected_mv = (
        None if axes_3d is None else np.sum(field_mv * axes_3d, axis=-1)
    )

    if is_single:
        return ElectricFieldResult(
            field_kj_mol_a_e=field_kj[0],
            field_mv_cm=field_mv[0],
            magnitude_mv_cm=magnitude_mv[0],
            projected_mv_cm=None if projected_mv is None else projected_mv[0],
            mode=mode,
            probe_points=probes_3d[0],
        )
    return ElectricFieldResult(
        field_kj_mol_a_e=field_kj,
        field_mv_cm=field_mv,
        magnitude_mv_cm=magnitude_mv,
        projected_mv_cm=projected_mv,
        mode=mode,
        probe_points=probes_3d,
    )


def stark_shift_from_field(
    delta_field_mv_cm: float | np.ndarray,
    stark_tuning_rate_cm_inv_per_mv_cm: float,
    *,
    reference_wavelength_nm: float | None = None,
) -> float | np.ndarray | tuple[float | np.ndarray, float | np.ndarray]:
    """Convert a projected electric-field change to a linear Stark spectral shift.

    Applies the linear vibrational or electronic Stark relation
    ``h * c * Delta_nu = -Delta_mu . Delta_F``, written in wavenumber units as
    ``delta_nu_cm_inv = -delta_field_mv_cm * stark_tuning_rate_cm_inv_per_mv_cm``.
    Here ``stark_tuning_rate_cm_inv_per_mv_cm = |Delta_mu| / (h * c)`` is the
    signed or positive Stark tuning rate in ``cm^-1 / (MV / cm)``, and
    ``delta_field_mv_cm`` is the field change projected along the difference
    dipole axis ``Delta_mu / |Delta_mu|``. A positive field change aligned with
    a positive difference dipole stabilizes the excited state and produces a
    red shift (negative ``delta_nu_cm_inv`` and longer wavelength).

    When ``reference_wavelength_nm`` is supplied, the shifted transition
    wavelength in nanometers is also computed as
    ``1e7 / (1e7 / reference_wavelength_nm + delta_nu_cm_inv)``.

    Args:
        delta_field_mv_cm: Projected electric-field change in ``MV / cm``,
            either a scalar float or a NumPy array.
        stark_tuning_rate_cm_inv_per_mv_cm: Stark tuning rate
            ``|Delta_mu| / (h * c)`` in ``cm^-1 / (MV / cm)``.
        reference_wavelength_nm: Optional reference transition wavelength in
            nanometers (must be strictly positive). Defaults to ``None``.

    Returns:
        When ``reference_wavelength_nm`` is ``None``, returns
        ``delta_nu_cm_inv`` (a ``float`` for scalar input or ``float64`` array
        for array input). When ``reference_wavelength_nm`` is provided, returns
        the tuple ``(delta_nu_cm_inv, shifted_wavelength_nm)``.

    Raises:
        ValueError: If inputs are non-finite, ``reference_wavelength_nm`` is
            non-positive, or the shifted transition wavenumber is non-positive.
    """

    rate = float(stark_tuning_rate_cm_inv_per_mv_cm)
    if not np.isfinite(rate):
        msg = "stark_tuning_rate_cm_inv_per_mv_cm must be finite"
        raise ValueError(msg)

    is_scalar = np.ndim(delta_field_mv_cm) == 0
    delta_f = np.asarray(delta_field_mv_cm, dtype=np.float64)
    if not np.all(np.isfinite(delta_f)):
        msg = "delta_field_mv_cm must contain finite values"
        raise ValueError(msg)

    delta_nu = -delta_f * rate
    if reference_wavelength_nm is None:
        return float(delta_nu) if is_scalar else delta_nu

    lam0 = float(reference_wavelength_nm)
    if not np.isfinite(lam0) or lam0 <= 0.0:
        msg = "reference_wavelength_nm must be finite and positive"
        raise ValueError(msg)
    shifted_nu = (1.0e7 / lam0) + delta_nu
    if np.any(shifted_nu <= 0.0):
        msg = "shifted transition wavenumber must remain strictly positive"
        raise ValueError(msg)
    shifted_wavelength = 1.0e7 / shifted_nu
    if is_scalar:
        return float(delta_nu), float(shifted_wavelength)
    return delta_nu, shifted_wavelength


__all__ = [
    "DCDTrajectoryData",
    "ElectricFieldResult",
    "HBondAnalysisResult",
    "KJ_MOL_ANGSTROM_E_TO_MV_CM",
    "compute_angles",
    "compute_dihedrals",
    "compute_distances",
    "compute_hbonds",
    "compute_local_electric_field",
    "compute_rg",
    "compute_rmsd",
    "compute_rmsf",
    "kabsch_align",
    "read_dcd_trajectory",
    "stark_shift_from_field",
    "unwrap_molecules",
    "wrap_molecules_to_box",
]
