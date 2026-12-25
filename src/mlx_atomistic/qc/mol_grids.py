"""Atom-centered Becke-Lebedev molecular quadrature grids and AO grid evaluation."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

import numpy as np
import scipy.special

from mlx_atomistic.qc._spherical import cart_exponents, cart_to_sph_matrix, common_fac_sp
from mlx_atomistic.qc.basis import BasisSet, BasisShell
from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM, MolecularSystem

GridLevel = Literal["coarse", "medium", "fine"]

__all__ = [
    "GridAOCache",
    "GridLevel",
    "MolecularGrid",
    "bragg_slater_radius_bohr",
    "build_molecular_grid",
    "eval_ao_on_grid",
    "prepare_grid_ao_cache",
    "spherical_quadrature_rule",
    "treutler_ahlrichs_radial_grid",
]

_DEFAULT_GRID_CHUNK_SIZE = 2048
_GRID_SCRATCH_CAP_BYTES = 32 << 20
_AO_CACHE_BUDGET_BYTES = 64 << 20
_AO_SCREEN_TOL = 1e-15
_AO_SUBSET_MIN_POINTS = 64
# Allowed difference per coordinate is this constant plus twice the FP32 rounding of the
# coordinate. It covers unit conversion and FP32 positions, and stays below 2.5e-5 bohr up to
# 200 bohr from the origin. For water on a coarse grid, a shift of one hydrogen changed forces
# by about 0.4 Hartree/bohr per bohr.
_GRID_ATOM_POSITION_TOL_BOHR = 1e-6
_GRID_ATOM_POSITION_REL_TOL = 2.0**-23

# Bragg-Slater atomic radii in Angstrom (Slater 1964, with Becke 1988 H radius
# and noble-gas values for Z = 1..36).
_BRAGG_SLATER_ANGSTROM: dict[int, float] = {
    1: 0.35,
    2: 0.35,
    3: 1.45,
    4: 1.05,
    5: 0.85,
    6: 0.70,
    7: 0.65,
    8: 0.60,
    9: 0.50,
    10: 0.45,
    11: 1.80,
    12: 1.50,
    13: 1.25,
    14: 1.10,
    15: 1.00,
    16: 1.00,
    17: 1.00,
    18: 0.95,
    19: 2.20,
    20: 1.80,
    21: 1.60,
    22: 1.40,
    23: 1.35,
    24: 1.40,
    25: 1.40,
    26: 1.40,
    27: 1.35,
    28: 1.35,
    29: 1.35,
    30: 1.35,
    31: 1.30,
    32: 1.25,
    33: 1.15,
    34: 1.15,
    35: 1.15,
    36: 1.10,
}
_DEFAULT_BRAGG_SLATER_ANGSTROM = 1.40

# Treutler-Ahlrichs M4 radial scale factors xi in Bohr (JCP 102, 346 (1995)).
_TA_XI_BOHR: dict[int, float] = {
    1: 0.8,
    2: 0.9,
    3: 1.8,
    4: 1.4,
    5: 1.3,
    6: 1.1,
    7: 0.9,
    8: 1.1,
    9: 0.9,
    10: 0.9,
    11: 1.4,
    12: 1.3,
    13: 1.3,
    14: 1.2,
    15: 1.1,
    16: 1.0,
    17: 1.0,
    18: 1.0,
    19: 1.5,
    20: 1.4,
    21: 1.3,
    22: 1.2,
    23: 1.2,
    24: 1.2,
    25: 1.2,
    26: 1.2,
    27: 1.2,
    28: 1.1,
    29: 1.1,
    30: 1.1,
    31: 1.1,
    32: 1.0,
    33: 0.9,
    34: 0.9,
    35: 0.9,
    36: 0.9,
}

# Preset (n_radial, max_angular_degree) pairs tuned for sub-1e-5 electron count
# accuracy on medium grids and sub-1e-7 electron count / sub-1e-6 overlap
# accuracy on fine grids.
_GRID_PRESETS: dict[GridLevel, tuple[int, int]] = {
    "coarse": (35, 17),
    "medium": (50, 35),
    "fine": (75, 41),
}


def _require_pos_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be a positive integer, got {value!r}"
        raise ValueError(msg)
    out = int(value)
    if out < 1:
        msg = f"{name} must be at least 1, got {out}"
        raise ValueError(msg)
    return out


def _require_nonneg_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        msg = f"{name} must be a finite nonnegative real number, got {value!r}"
        raise ValueError(msg)
    if isinstance(value, (complex, np.complexfloating)):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        msg = f"{name} must be finite and nonnegative, got {value!r}"
        raise ValueError(msg)
    return out


def bragg_slater_radius_bohr(atomic_number: int) -> float:
    """Return the Bragg-Slater atomic radius in Bohr for an element.

    Covers hydrogen through krypton (``Z = 1..36``) explicitly and returns a
    sensible default radius for heavier elements.

    Args:
        atomic_number: Positive integer nuclear charge ``Z >= 1``.

    Returns:
        Atomic Bragg-Slater radius in Bohr.

    Raises:
        ValueError: If ``atomic_number`` is not a positive integer.
    """

    z = _require_pos_int(atomic_number, "atomic_number")
    angstrom = _BRAGG_SLATER_ANGSTROM.get(z, _DEFAULT_BRAGG_SLATER_ANGSTROM)
    return angstrom / BOHR_TO_ANGSTROM


def _radial_scale_bohr(atomic_number: int) -> float:
    z = _require_pos_int(atomic_number, "atomic_number")
    xi = _TA_XI_BOHR.get(z)
    if xi is not None:
        return xi
    return min(1.8, max(0.8, 0.5 * bragg_slater_radius_bohr(z)))


@lru_cache(maxsize=64)
def _spherical_rule_cached(n_theta: int) -> tuple[np.ndarray, np.ndarray]:
    """Build a Gauss-Legendre-Chebyshev spherical product rule for ``n_theta`` rings."""

    mu, w_mu = scipy.special.roots_legendre(n_theta)
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))
    n_phi = 2 * n_theta
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False, dtype=np.float64)
    w_phi = (2.0 * math.pi) / float(n_phi)

    x = (sin_theta[:, None] * np.cos(phi)[None, :]).ravel()
    y = (sin_theta[:, None] * np.sin(phi)[None, :]).ravel()
    z = np.broadcast_to(mu[:, None], (n_theta, n_phi)).ravel()
    unit_xyz = np.ascontiguousarray(np.column_stack((x, y, z)), dtype=np.float64)
    weights = np.ascontiguousarray(
        np.broadcast_to(w_mu[:, None] * w_phi, (n_theta, n_phi)).ravel(),
        dtype=np.float64,
    )
    unit_xyz.setflags(write=False)
    weights.setflags(write=False)
    return unit_xyz, weights


def spherical_quadrature_rule(degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a degree-certified spherical quadrature rule on the unit sphere.

    Constructs an exact Gauss-Legendre polar and uniform azimuthal product rule
    with ``n_theta = degree // 2 + 1`` polar nodes and ``n_phi = 2 * n_theta``
    azimuthal nodes. All spherical harmonics and Cartesian monomials
    ``x^a y^b z^c`` of total degree ``a + b + c <= 2 * n_theta - 1`` integrate
    exactly to machine precision with strictly positive weights summing to
    ``4 * pi``.

    Args:
        degree: Minimum exact spherical polynomial integration degree ``>= 1``.

    Returns:
        Tuple ``(unit_coords, weights)`` of read-only float64 arrays with shapes
        ``(n_ang, 3)`` and ``(n_ang,)``.

    Raises:
        ValueError: If ``degree`` is not a positive integer.
    """

    deg = _require_pos_int(degree, "degree")
    n_theta = (deg // 2) + 1
    return _spherical_rule_cached(n_theta)


def treutler_ahlrichs_radial_grid(
    n_radial: int,
    scale_bohr: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a Treutler-Ahlrichs M4 radial quadrature grid on ``(0, inf)``.

    Maps Gauss-Chebyshev type-II nodes ``x_i = cos(i * pi / (n_radial + 1))``
    to ``r_i = (scale_bohr / ln 2) * (1 + x_i)^0.6 * ln(2 / (1 - x_i))`` and
    includes the spherical volume Jacobian ``r^2 dr`` directly in the returned
    weights.

    Args:
        n_radial: Number of radial shells ``>= 1``.
        scale_bohr: Positive radial scaling factor in Bohr.

    Returns:
        Tuple ``(radii_bohr, radial_weights)`` of contiguous float64 arrays
        with shape ``(n_radial,)``.

    Raises:
        ValueError: If ``n_radial`` is not a positive integer or ``scale_bohr``
            is not a finite positive real number.
    """

    n_rad = _require_pos_int(n_radial, "n_radial")
    xi = _require_nonneg_float(scale_bohr, "scale_bohr")
    if xi <= 0.0:
        msg = f"scale_bohr must be strictly positive, got {scale_bohr!r}"
        raise ValueError(msg)

    idx = np.arange(1, n_rad + 1, dtype=np.float64)
    theta = idx * (math.pi / float(n_rad + 1))
    x = np.cos(theta)
    one_plus_x = 1.0 + x
    one_minus_x = 1.0 - x
    ln2 = math.log(2.0)
    alpha = 0.6

    log_term = np.log(2.0 / one_minus_x)
    pow_term = np.power(one_plus_x, alpha)
    pref = xi / ln2
    radii = pref * pow_term * log_term
    dr_dx = pref * pow_term * ((alpha / one_plus_x) * log_term + 1.0 / one_minus_x)
    weights = (math.pi / float(n_rad + 1)) * np.sin(theta) * dr_dx * radii * radii
    return (
        np.ascontiguousarray(radii, dtype=np.float64),
        np.ascontiguousarray(weights, dtype=np.float64),
    )


@dataclass(frozen=True)
class MolecularGrid:
    """Immutable atom-centered Becke molecular quadrature grid in Bohr.

    All arrays are defensively copied, C-contiguous, and marked read-only so
    grid coordinates and weights can be reused safely across SCF iterations.

    Attributes:
        coords_bohr: Read-only float64 coordinates of shape ``(n_grid, 3)`` in
            Bohr.
        weights: Read-only nonnegative float64 quadrature weights of shape
            ``(n_grid,)`` including Becke atomic partitioning and spherical
            volume elements.
        atom_indices: Read-only int64 parent atom index for each grid point of
            shape ``(n_grid,)``.
        level: Quadrature quality preset, one of ``"coarse"``, ``"medium"``,
            or ``"fine"``.
        atom_positions_bohr: Optional read-only float64 nuclear positions of
            shape ``(n_atoms, 3)`` in Bohr that the grid was built for.
        atomic_numbers: Optional read-only int64 atomic numbers of shape
            ``(n_atoms,)`` that the grid was built for. They set the Becke cell
            boundaries. Pass them together with ``atom_positions_bohr``.

    `build_molecular_grid` always sets both. Functions that take a grid with a
    molecule or basis then reject other positions, and nuclear gradients also
    reject other elements. The labels of a hand-built grid are trusted. It may omit
    both for energies and response calculations, but gradients that move the grid
    with the atoms require them.
    """

    coords_bohr: np.ndarray
    weights: np.ndarray
    atom_indices: np.ndarray
    level: GridLevel
    atom_positions_bohr: np.ndarray | None = None
    atomic_numbers: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.level, str) or self.level not in ("coarse", "medium", "fine"):
            msg = f"level must be 'coarse', 'medium', or 'fine', got {self.level!r}"
            raise ValueError(msg)

        if np.iscomplexobj(self.coords_bohr) or np.iscomplexobj(self.weights):
            msg = "grid coordinates and weights must be real-valued"
            raise ValueError(msg)
        raw_coords = np.asarray(self.coords_bohr)
        raw_weights = np.asarray(self.weights)
        raw_atoms = np.asarray(self.atom_indices)
        if (
            raw_coords.dtype == np.bool_
            or not np.issubdtype(raw_coords.dtype, np.number)
            or raw_weights.dtype == np.bool_
            or not np.issubdtype(raw_weights.dtype, np.number)
        ):
            msg = "coords_bohr and weights must contain real numeric values"
            raise ValueError(msg)
        if raw_atoms.dtype == np.bool_ or not np.issubdtype(raw_atoms.dtype, np.integer):
            msg = f"atom_indices must contain integers, got dtype {raw_atoms.dtype}"
            raise ValueError(msg)

        coords = np.array(raw_coords, dtype=np.float64, copy=True, order="C")
        weights = np.array(raw_weights, dtype=np.float64, copy=True, order="C")
        atoms = np.array(raw_atoms, dtype=np.int64, copy=True, order="C")

        if coords.ndim != 2 or coords.shape[1] != 3:
            msg = f"coords_bohr must have shape (n_grid, 3), got {coords.shape}"
            raise ValueError(msg)
        n_pts = int(coords.shape[0])
        if weights.shape != (n_pts,):
            msg = f"weights must have shape ({n_pts},), got {weights.shape}"
            raise ValueError(msg)
        if atoms.shape != (n_pts,):
            msg = f"atom_indices must have shape ({n_pts},), got {atoms.shape}"
            raise ValueError(msg)
        if not np.all(np.isfinite(coords)) or not np.all(np.isfinite(weights)):
            msg = "coords_bohr and weights must contain only finite values"
            raise ValueError(msg)
        if n_pts > 0 and bool(np.any(weights < 0.0)):
            msg = "grid weights must be nonnegative"
            raise ValueError(msg)
        if n_pts > 0 and bool(np.any(atoms < 0)):
            msg = "atom_indices must be nonnegative"
            raise ValueError(msg)
        if (self.atom_positions_bohr is None) != (self.atomic_numbers is None):
            msg = "pass atom_positions_bohr and atomic_numbers together, or neither"
            raise ValueError(msg)
        if self.atom_positions_bohr is not None:
            if np.iscomplexobj(self.atom_positions_bohr):
                msg = "atom_positions_bohr must be real-valued"
                raise ValueError(msg)
            centers = np.array(self.atom_positions_bohr, dtype=np.float64, copy=True, order="C")
            if centers.ndim != 2 or centers.shape[1] != 3 or not np.all(np.isfinite(centers)):
                msg = (
                    "atom_positions_bohr must be finite with shape (n_atoms, 3), "
                    f"got {centers.shape}"
                )
                raise ValueError(msg)
            if n_pts > 0 and int(np.max(atoms)) >= centers.shape[0]:
                msg = (
                    f"atom_indices must be below the {centers.shape[0]} atom_positions_bohr rows. "
                    "Pass the position of every atom that owns grid points"
                )
                raise ValueError(msg)
            raw_numbers = np.asarray(self.atomic_numbers)
            if (
                raw_numbers.shape != (centers.shape[0],)
                or not np.issubdtype(raw_numbers.dtype, np.integer)
                or bool(np.any(raw_numbers < 1))
            ):
                msg = (
                    f"atomic_numbers must hold {centers.shape[0]} positive integers, one per "
                    f"atom_positions_bohr row, got shape {raw_numbers.shape}"
                )
                raise ValueError(msg)
            numbers = np.array(raw_numbers, dtype=np.int64, copy=True)
            centers.setflags(write=False)
            numbers.setflags(write=False)
            object.__setattr__(self, "atom_positions_bohr", centers)
            object.__setattr__(self, "atomic_numbers", numbers)

        coords.setflags(write=False)
        weights.setflags(write=False)
        atoms.setflags(write=False)
        object.__setattr__(self, "coords_bohr", coords)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "atom_indices", atoms)

    def __eq__(self, other: object) -> bool:
        """Compare two `MolecularGrid` instances by exact value equality."""

        if not isinstance(other, MolecularGrid):
            return NotImplemented
        return (
            self.level == other.level
            and np.array_equal(self.coords_bohr, other.coords_bohr)
            and np.array_equal(self.weights, other.weights)
            and np.array_equal(self.atom_indices, other.atom_indices)
            and (self.atom_positions_bohr is None) == (other.atom_positions_bohr is None)
            and (
                self.atom_positions_bohr is None
                or (
                    np.array_equal(self.atom_positions_bohr, other.atom_positions_bohr)
                    and np.array_equal(self.atomic_numbers, other.atomic_numbers)
                )
            )
        )

    @property
    def n_grid(self) -> int:
        """Return the total number of quadrature points."""

        return int(self.weights.shape[0])


def _becke_heteroatom_matrix(radii_bohr: np.ndarray) -> np.ndarray:
    """Return the antisymmetric Becke 1988 Bragg-Slater shift matrix ``a_ij``."""

    chi = radii_bohr[:, None] / radii_bohr[None, :]
    u = (chi - 1.0) / (chi + 1.0)
    a_ij = np.clip(u / (u * u - 1.0), -0.5, 0.5)
    np.fill_diagonal(a_ij, 0.0)
    return np.ascontiguousarray(a_ij, dtype=np.float64)


def _becke_chunk_plan(
    n_atoms: int,
    *,
    scratch_cap_bytes: int = _GRID_SCRATCH_CAP_BYTES,
) -> tuple[int, int]:
    """Return ``(point_chunk_size, atom_slice_size)`` bounded by ``scratch_cap_bytes``."""

    if n_atoms <= 1:
        return _DEFAULT_GRID_CHUNK_SIZE, 1
    # Reserve space for NumPy's 64 KiB buffered broadcast ufunc scratch plus overhead.
    if scratch_cap_bytes > (128 << 10):
        effective_cap = max(1, min((3 * scratch_cap_bytes) // 4, scratch_cap_bytes - (88 << 10)))
    else:
        effective_cap = max(1, scratch_cap_bytes // 2)
    # Resident base buffers per point: dists (8*n_atoms), cell_p (8*n_atoms), and 1D buffers.
    base_bytes_per_pt = 16 * n_atoms + 128
    chunk_size = max(
        1,
        min(_DEFAULT_GRID_CHUNK_SIZE, ((2 * effective_cap) // 3) // base_bytes_per_pt),
    )
    rem_bytes = max(16 * chunk_size, effective_cap - chunk_size * base_bytes_per_pt)
    j_chunk = max(1, min(n_atoms - 1, rem_bytes // (16 * chunk_size)))
    return chunk_size, j_chunk


def _becke_partition_weights_chunked(
    coords: np.ndarray,
    parent_atom: int,
    atom_positions: np.ndarray,
    pair_distances: np.ndarray,
    a_ij: np.ndarray,
    *,
    _scratch_cap_bytes: int = _GRID_SCRATCH_CAP_BYTES,
) -> np.ndarray:
    """Compute Becke 1988 (k = 3) atomic partition weights in bounded scratch chunks."""

    n_pts = int(coords.shape[0])
    n_atoms = int(atom_positions.shape[0])
    if n_pts == 0:
        return np.empty(0, dtype=np.float64)
    if n_atoms == 1:
        return np.ones(n_pts, dtype=np.float64)

    out = np.empty(n_pts, dtype=np.float64)
    chunk_size, j_chunk = _becke_chunk_plan(n_atoms, scratch_cap_bytes=_scratch_cap_bytes)
    max_blk = min(n_pts, chunk_size)
    max_j = min(j_chunk, n_atoms - 1)

    # Preallocate flat pools once before the chunk loop so multi-chunk runs never
    # overlap old and new chunk buffers and partial tail chunks stay C-contiguous.
    dists_pool = np.empty(n_atoms * max_blk, dtype=np.float64)
    cell_p_pool = np.empty(n_atoms * max_blk, dtype=np.float64)
    mu_pool = np.empty(max_j * max_blk, dtype=np.float64)
    nu_pool = np.empty(max_j * max_blk, dtype=np.float64)
    prod_pool = np.empty(max_blk, dtype=np.float64)
    denom_pool = np.empty(max_blk, dtype=np.float64)
    coord_pool = np.empty(max_blk, dtype=np.float64)

    ax = np.ascontiguousarray(atom_positions[:, 0], dtype=np.float64)
    ay = np.ascontiguousarray(atom_positions[:, 1], dtype=np.float64)
    az = np.ascontiguousarray(atom_positions[:, 2], dtype=np.float64)

    for g0 in range(0, n_pts, chunk_size):
        g1 = min(n_pts, g0 + chunk_size)
        blk = coords[g0:g1]
        n_blk = g1 - g0

        dists = dists_pool[: n_atoms * n_blk].reshape(n_atoms, n_blk)
        cell_p = cell_p_pool[: n_atoms * n_blk].reshape(n_atoms, n_blk)
        prod_buf = prod_pool[:n_blk]
        denom = denom_pool[:n_blk]
        coord_buf = coord_pool[:n_blk]

        # Reuse cell_p as temporary displacement scratch before initializing it to 1.0.
        # Copying the 1D coordinate row before in-place subtraction caps ufunc broadcast
        # scratch to a single 64 KiB buffer.
        np.copyto(coord_buf, blk[:, 0])
        cell_p[:] = coord_buf[None, :]
        cell_p -= ax[:, None]
        np.multiply(cell_p, cell_p, out=dists)

        np.copyto(coord_buf, blk[:, 1])
        cell_p[:] = coord_buf[None, :]
        cell_p -= ay[:, None]
        np.multiply(cell_p, cell_p, out=cell_p)
        dists += cell_p

        np.copyto(coord_buf, blk[:, 2])
        cell_p[:] = coord_buf[None, :]
        cell_p -= az[:, None]
        np.multiply(cell_p, cell_p, out=cell_p)
        dists += cell_p
        np.sqrt(dists, out=dists)

        cell_p.fill(1.0)

        for i in range(n_atoms - 1):
            di = dists[i : i + 1, :]
            for j0 in range(i + 1, n_atoms, j_chunk):
                j1 = min(n_atoms, j0 + j_chunk)
                j_blk = j1 - j0
                mu = mu_pool[: j_blk * n_blk].reshape(j_blk, n_blk)
                nu = nu_pool[: j_blk * n_blk].reshape(j_blk, n_blk)

                mu[:] = di
                mu -= dists[j0:j1, :]
                mu /= pair_distances[i, j0:j1, None]
                np.clip(mu, -1.0, 1.0, out=mu)

                np.multiply(mu, mu, out=nu)
                np.subtract(1.0, nu, out=nu)
                nu *= a_ij[i, j0:j1, None]
                nu += mu

                # Three Becke polynomial iterations p(x) = 1.5 x - 0.5 x^3.
                for _ in range(3):
                    np.multiply(nu, nu, out=mu)
                    mu *= -0.5
                    mu += 1.5
                    nu *= mu

                np.subtract(1.0, nu, out=nu)
                nu *= 0.5
                np.prod(nu, axis=0, out=prod_buf)
                cell_p[i, :] *= prod_buf
                np.subtract(1.0, nu, out=nu)
                cell_p[j0:j1, :] *= nu

        np.sum(cell_p, axis=0, out=denom)
        out_blk = out[g0:g1]
        out_blk.fill(0.0)
        np.divide(cell_p[parent_atom, :], denom, out=out_blk, where=(denom > 0.0))
    return out


def build_molecular_grid(
    system: MolecularSystem,
    *,
    level: GridLevel = "medium",
    n_radial: int | None = None,
    angular_degree: int | None = None,
    prune: bool = True,
    weight_cutoff: float = 1e-18,
) -> MolecularGrid:
    """Build a deterministic atom-centered Becke molecular quadrature grid.

    Combines Treutler-Ahlrichs M4 radial quadrature, exact spherical
    Gauss-Legendre-Chebyshev angular rules, radial-zone core/tail angular
    pruning, and Becke 1988 (``k = 3``) fuzzy Voronoi partitioning with
    Bragg-Slater heteroatom boundary adjustments.

    Args:
        system: Target `MolecularSystem` in Bohr.
        level: Quadrature quality preset (``"coarse"``, ``"medium"``, or
            ``"fine"``). Defaults to ``"medium"``.
        n_radial: Optional override for the number of radial shells per atom.
        angular_degree: Optional override for the maximum exact spherical
            integration degree.
        prune: Whether to reduce angular degree in the deep core and far tail
            shells where atomic integrands have low angular complexity.
            Defaults to ``True``.
        weight_cutoff: Minimum total quadrature weight retained after Becke
            partitioning. Points with smaller weights are pruned. Defaults to
            ``1e-18``.

    Returns:
        Frozen `MolecularGrid` with read-only coordinates, weights, and parent
        atom indices.

    Raises:
        ValueError: If ``system``, ``level``, ``n_radial``, ``angular_degree``,
            ``prune``, or ``weight_cutoff`` is invalid.
    """

    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    if not isinstance(level, str) or level not in _GRID_PRESETS:
        msg = f"level must be 'coarse', 'medium', or 'fine', got {level!r}"
        raise ValueError(msg)
    if not isinstance(prune, bool):
        msg = f"prune must be a bool, got {prune!r}"
        raise ValueError(msg)

    default_n_rad, default_ang_deg = _GRID_PRESETS[level]
    n_rad = default_n_rad if n_radial is None else _require_pos_int(n_radial, "n_radial")
    max_deg = (
        default_ang_deg
        if angular_degree is None
        else _require_pos_int(angular_degree, "angular_degree")
    )
    cutoff = _require_nonneg_float(weight_cutoff, "weight_cutoff")

    positions = system.positions_bohr
    n_atoms = system.n_atoms
    radii_bs = np.array(
        [bragg_slater_radius_bohr(z) for z in system.atomic_numbers],
        dtype=np.float64,
    )
    pair_dist = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2)
    a_ij = _becke_heteroatom_matrix(radii_bs)

    max_nt = (max_deg // 2) + 1
    coords_parts: list[np.ndarray] = []
    weights_parts: list[np.ndarray] = []
    atom_parts: list[np.ndarray] = []

    for atom_idx in range(n_atoms):
        z = system.atomic_numbers[atom_idx]
        center = positions[atom_idx]
        ra = float(radii_bs[atom_idx])
        r_nodes, w_rad = treutler_ahlrichs_radial_grid(n_rad, _radial_scale_bohr(z))

        atom_coords_list: list[np.ndarray] = []
        atom_weights_list: list[np.ndarray] = []
        for ir in range(n_rad):
            rr = float(r_nodes[ir])
            if prune and max_nt > 6:
                if rr < 0.25 * ra:
                    nt = min(6, max_nt)
                elif rr < 0.50 * ra:
                    nt = min(max(9, max_nt // 2), max_nt)
                elif rr > 6.0 * ra:
                    nt = min(max(10, (2 * max_nt) // 3), max_nt)
                else:
                    nt = max_nt
            else:
                nt = max_nt
            ang_xyz, ang_w = _spherical_rule_cached(nt)
            atom_coords_list.append(center[None, :] + rr * ang_xyz)
            atom_weights_list.append(float(w_rad[ir]) * ang_w)

        atom_coords = np.vstack(atom_coords_list)
        atom_w = np.concatenate(atom_weights_list)
        becke_w = _becke_partition_weights_chunked(
            atom_coords,
            atom_idx,
            positions,
            pair_dist,
            a_ij,
        )
        total_w = atom_w * becke_w
        if cutoff > 0.0:
            keep = total_w >= cutoff
            atom_coords = atom_coords[keep]
            total_w = total_w[keep]
        if total_w.size > 0:
            coords_parts.append(atom_coords)
            weights_parts.append(total_w)
            atom_parts.append(np.full(total_w.size, atom_idx, dtype=np.int64))

    if not coords_parts:
        empty_c = np.empty((0, 3), dtype=np.float64)
        empty_w = np.empty(0, dtype=np.float64)
        empty_a = np.empty(0, dtype=np.int64)
        return MolecularGrid(
            coords_bohr=empty_c,
            weights=empty_w,
            atom_indices=empty_a,
            level=level,
            atom_positions_bohr=positions,
            atomic_numbers=np.asarray(system.atomic_numbers, dtype=np.int64),
        )

    return MolecularGrid(
        coords_bohr=np.vstack(coords_parts),
        weights=np.concatenate(weights_parts),
        atom_indices=np.concatenate(atom_parts),
        level=level,
        atom_positions_bohr=positions,
        atomic_numbers=np.asarray(system.atomic_numbers, dtype=np.int64),
    )


def _validate_grid_geometry(
    grid: MolecularGrid,
    owner: MolecularSystem | BasisSet,
    *,
    require_atom_positions: bool = False,
) -> None:
    """Require ``grid`` to be built for the geometry of ``owner``.

    Elements are compared only when ``owner`` is a molecule, because a basis does not
    store them. They change the Becke weights and their derivatives, but any such
    weights still integrate an energy. A grid without
    `MolecularGrid.atom_positions_bohr` passes unless
    ``require_atom_positions`` is set. Any quadrature can integrate an energy, but
    a gradient that moves grid points with their atoms has to know the atoms.
    """

    built_for = grid.atom_positions_bohr
    if isinstance(owner, MolecularSystem):
        n_atoms = owner.n_atoms
        if bool(np.any(grid.atom_indices >= n_atoms)):
            msg = f"grid.atom_indices contains index >= system.n_atoms ({n_atoms})"
            raise ValueError(msg)
        atom_ids = np.arange(n_atoms)
        centers = owner.positions_bohr
        matches = built_for is None or built_for.shape[0] == n_atoms
    else:
        # A fragment basis may use the grid of a larger molecule, which integrates it too.
        atom_ids = np.array([shell.atom_index for shell in owner.shells], dtype=np.int64)
        centers = np.array([shell.center_bohr for shell in owner.shells]).reshape(-1, 3)
        n_atoms = int(np.max(atom_ids, initial=-1)) + 1
        matches = built_for is None or built_for.shape[0] >= n_atoms
    if built_for is None:
        if require_atom_positions:
            msg = (
                "grid has no atom_positions_bohr and atomic_numbers, which a moving-grid "
                "gradient requires. Use build_molecular_grid or pass both to MolecularGrid"
            )
            raise ValueError(msg)
        return
    if not matches:
        msg = (
            f"grid was built for {built_for.shape[0]} atom(s), but {n_atoms} were given. "
            "Rebuild it with build_molecular_grid"
        )
        raise ValueError(msg)
    shift = np.abs(centers - built_for[atom_ids])
    allowed = _GRID_ATOM_POSITION_TOL_BOHR + _GRID_ATOM_POSITION_REL_TOL * np.abs(centers)
    if bool(np.any(shift > allowed)):
        msg = (
            "grid was built for a different geometry (largest atom coordinate difference "
            f"{float(np.max(shift)):.3e} bohr). Rebuild it with build_molecular_grid"
        )
        raise ValueError(msg)
    if isinstance(owner, MolecularSystem) and not np.array_equal(
        grid.atomic_numbers, owner.atomic_numbers
    ):
        msg = (
            f"grid was built for atomic numbers {grid.atomic_numbers.tolist()}, but the system "
            f"has {list(map(int, owner.atomic_numbers))}. Rebuild it with build_molecular_grid"
        )
        raise ValueError(msg)


@lru_cache(maxsize=32)
def _spherical_row_l1_max(ang: int) -> float:
    """Return the maximum L1 row norm of ``cart_to_sph_matrix(ang)`` for ``ang >= 2``."""

    if ang < 2:
        return 1.0
    return float(np.max(np.sum(np.abs(cart_to_sph_matrix(ang)), axis=1)))


@lru_cache(maxsize=512)
def _shell_cutoff_radius_cached(
    ang: int,
    spherical: bool,
    exps_bytes: bytes,
    coeffs_bytes: bytes,
    n_contr: int,
    deriv: int,
    tol: float,
) -> float:
    """Compute a conservative cutoff radius in Bohr where the shell envelope is <= tol."""

    if not math.isfinite(tol) or tol <= 0.0:
        return math.inf

    exps = np.frombuffer(exps_bytes, dtype=np.float64)
    coeffs = np.frombuffer(coeffs_bytes, dtype=np.float64).reshape(exps.shape[0], n_contr)
    if not np.all(np.isfinite(exps)) or bool(np.any(exps <= 0.0)):
        return math.inf
    if not np.all(np.isfinite(coeffs)):
        return math.inf

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        eff_c = coeffs * common_fac_sp(ang)
        gamma_sph = _spherical_row_l1_max(ang) if (spherical and ang >= 2) else 1.0
        c_p = np.max(np.abs(eff_c), axis=1) * gamma_sph
    if not np.all(np.isfinite(c_p)):
        return math.inf

    pos = c_p > 0.0
    if not np.any(pos):
        return 0.0

    active_exps = tuple(float(a) for a in exps[pos])
    active_log_c = tuple(math.log(float(c)) for c in c_p[pos])
    alpha_min = min(active_exps)
    denom = 2.0 * alpha_min
    if not math.isfinite(denom) or denom <= 0.0:
        return math.inf
    # Beyond r_peak, every positive term in U(r) is strictly decreasing.
    r_peak_sq = (ang + 2.0) / denom
    if not math.isfinite(r_peak_sq) or r_peak_sq <= 0.0:
        return math.inf
    r_peak = math.sqrt(r_peak_sq)
    if not math.isfinite(r_peak) or r_peak <= 0.0:
        return math.inf

    # Solve against a 1% tighter threshold to absorb log/exp and direction ULP rounding.
    target_tol = 0.99 * tol

    def _envelope(r: float) -> float:
        if not math.isfinite(r) or r <= 0.0:
            return math.inf
        r2 = r * r
        if not math.isfinite(r2) or r2 <= 0.0:
            return math.inf
        log_r = math.log(r)
        l_log_r = ang * log_r if ang > 0 else 0.0
        lm1_log_r = (ang - 1) * log_r if ang > 1 else 0.0
        total = 0.0
        for alpha, log_c in zip(active_exps, active_log_c, strict=True):
            ar2 = alpha * r2
            if not math.isfinite(ar2):
                return math.inf
            log_val = l_log_r - ar2
            if deriv == 0:
                log_m = log_val
            elif ang == 0:
                two_a_r = 2.0 * alpha * r
                if not math.isfinite(two_a_r) or two_a_r <= 0.0:
                    return math.inf
                log_grad = math.log(two_a_r) - ar2
                log_m = log_val if log_val >= log_grad else log_grad
            else:
                two_ar2 = 2.0 * ar2
                if not math.isfinite(two_ar2):
                    return math.inf
                log_grad = lm1_log_r + math.log(ang + two_ar2) - ar2
                log_m = log_val if log_val >= log_grad else log_grad
            exponent = log_c + log_m
            if not math.isfinite(exponent) or exponent > 700.0:
                return math.inf
            if exponent > -745.0:
                total += math.exp(exponent)
                if not math.isfinite(total):
                    return math.inf
        return total

    if _envelope(r_peak) <= target_tol:
        return r_peak

    r_lo = r_peak
    r_hi = max(2.0 * r_peak, r_peak + 1.0)
    if not math.isfinite(r_hi) or not math.isfinite(r_hi * r_hi):
        return math.inf
    while _envelope(r_hi) > target_tol:
        r_lo = r_hi
        r_hi *= 2.0
        if not math.isfinite(r_hi) or not math.isfinite(r_hi * r_hi):
            return math.inf

    for _ in range(44):
        mid = 0.5 * (r_lo + r_hi)
        if _envelope(mid) > target_tol:
            r_lo = mid
        else:
            r_hi = mid
    if not math.isfinite(r_hi) or not math.isfinite(r_hi * r_hi):
        return math.inf
    return r_hi


def _shell_cutoff_radius(
    shell: BasisShell,
    *,
    deriv: int = 1,
    tol: float = _AO_SCREEN_TOL,
) -> float:
    """Return the conservative spatial screening cutoff radius in Bohr for ``shell``."""

    return _shell_cutoff_radius_cached(
        shell.angular_momentum,
        shell.spherical,
        shell.exponents.tobytes(),
        shell.coefficients.tobytes(),
        shell.n_contractions,
        deriv,
        tol,
    )


def _basis_shell_cutoffs_sq(
    basis: BasisSet,
    *,
    deriv: int = 1,
    tol: float = _AO_SCREEN_TOL,
) -> tuple[float, ...]:
    """Return squared screening cutoffs in Bohr^2 for every shell in ``basis``."""

    out: list[float] = []
    for sh in basis.shells:
        r_cut = _shell_cutoff_radius(sh, deriv=deriv, tol=tol)
        if not math.isfinite(r_cut):
            out.append(math.inf)
        elif r_cut == 0.0:
            out.append(-1.0)
        else:
            r_sq = r_cut * r_cut
            out.append(r_sq if math.isfinite(r_sq) else math.inf)
    return tuple(out)


@dataclass
class _AOScreeningStats:
    """Counters recording chunk-level and point-level shell screening decisions."""

    total_shell_chunks: int = 0
    skipped_aabb_shell_chunks: int = 0
    skipped_empty_shell_chunks: int = 0
    subset_shell_chunks: int = 0
    full_shell_chunks: int = 0
    total_point_shells: int = 0
    evaluated_point_shells: int = 0

    @property
    def skipped_point_shells(self) -> int:
        """Return total point-shell evaluations skipped by screening."""

        return self.total_point_shells - self.evaluated_point_shells

    @property
    def skipped_point_shell_fraction(self) -> float:
        """Return fraction of point-shell evaluations skipped by screening."""

        if self.total_point_shells == 0:
            return 0.0
        return self.skipped_point_shells / float(self.total_point_shells)

    @property
    def skipped_shell_chunk_fraction(self) -> float:
        """Return fraction of shell-chunk evaluations skipped entirely."""

        if self.total_shell_chunks == 0:
            return 0.0
        skipped = self.skipped_aabb_shell_chunks + self.skipped_empty_shell_chunks
        return skipped / float(self.total_shell_chunks)


def _eval_radial_contractions(
    r2: np.ndarray,
    exps: np.ndarray,
    eff_c: np.ndarray,
    *,
    need_grad: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate contracted radial Gaussian values and optional ``-2 * alpha`` derivatives.

    Summing over primitives explicitly avoids allocating an ``(n_pts, n_prim)``
    exponential matrix and keeps per-point accumulation order invariant to
    chunk size and active-subset cardinality.
    """

    n_prim, n_contr = eff_c.shape
    if n_contr == 1:
        a0 = float(exps[0])
        c0 = float(eff_c[0, 0])
        with np.errstate(under="ignore", over="ignore"):
            e0 = np.exp(-a0 * r2)
            rad_1d = c0 * e0
            rad_g_1d = (-2.0 * a0 * c0) * e0 if need_grad else None
            for p in range(1, n_prim):
                ap = float(exps[p])
                cp = float(eff_c[p, 0])
                ep = np.exp(-ap * r2)
                rad_1d += cp * ep
                if need_grad:
                    assert rad_g_1d is not None
                    rad_g_1d += (-2.0 * ap * cp) * ep
        return rad_1d[:, None], (rad_g_1d[:, None] if rad_g_1d is not None else None)

    with np.errstate(under="ignore", over="ignore"):
        rad = np.zeros((r2.shape[0], n_contr), dtype=np.float64)
        rad_g = np.zeros((r2.shape[0], n_contr), dtype=np.float64) if need_grad else None
        for p in range(n_prim):
            ap = float(exps[p])
            ep = np.exp(-ap * r2)
            term = ep[:, None] * eff_c[p : p + 1, :]
            rad += term
            if need_grad:
                assert rad_g is not None
                rad_g += (-2.0 * ap) * term
    return rad, rad_g


def _eval_ao_on_grid_impl(
    basis: BasisSet,
    coords_bohr: np.ndarray,
    *,
    deriv: int = 1,
    screen: bool = True,
    shell_r_cut_sq: tuple[float, ...] | None = None,
    stats: _AOScreeningStats | None = None,
    validate: bool = True,
) -> np.ndarray:
    """Evaluate contracted GTO basis functions on a grid with optional spatial screening."""

    if validate:
        if not isinstance(basis, BasisSet):
            msg = f"basis must be a BasisSet, got {type(basis).__name__}"
            raise ValueError(msg)
        if (
            isinstance(deriv, bool)
            or not isinstance(deriv, (int, np.integer))
            or int(deriv) not in (0, 1)
        ):
            msg = f"deriv must be 0 or 1, got {deriv!r}"
            raise ValueError(msg)
        deriv_order = int(deriv)

        if np.iscomplexobj(coords_bohr):
            msg = "coords_bohr must be real-valued"
            raise ValueError(msg)
        raw = np.asarray(coords_bohr)
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
            msg = f"coords_bohr must contain real numeric values, got dtype {raw.dtype}"
            raise ValueError(msg)
        coords = np.ascontiguousarray(raw, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 3:
            msg = f"coords_bohr must have shape (n_pts, 3), got {coords.shape}"
            raise ValueError(msg)
        if not np.all(np.isfinite(coords)):
            msg = "coords_bohr must contain only finite values"
            raise ValueError(msg)
    else:
        deriv_order = int(deriv)
        coords = coords_bohr

    n_pts = int(coords.shape[0])
    n_ao = basis.n_ao
    if n_pts == 0:
        if deriv_order == 0:
            return np.empty((0, n_ao), dtype=np.float64)
        return np.empty((4, 0, n_ao), dtype=np.float64)

    if deriv_order == 1:
        # Views into the returned array avoid holding a second full copy.
        out = np.zeros((4, n_pts, n_ao), dtype=np.float64)
        out_val, out_dx, out_dy, out_dz = out
    else:
        out = out_val = np.zeros((n_pts, n_ao), dtype=np.float64)

    cutoffs_sq: tuple[float, ...] | None = None
    bmin0 = bmin1 = bmin2 = 0.0
    bmax0 = bmax1 = bmax2 = 0.0
    if screen:
        # Use the deriv=1 upper-bound cutoff for both deriv=0 and deriv=1 so that
        # eval_ao_on_grid(..., deriv=1)[0] stays bitwise equal to deriv=0 while
        # bounding every returned value and gradient component below 1e-15.
        cutoffs_sq = (
            shell_r_cut_sq
            if shell_r_cut_sq is not None
            else _basis_shell_cutoffs_sq(basis, deriv=1)
        )
        bbox_min = np.min(coords, axis=0)
        bbox_max = np.max(coords, axis=0)
        bmin0, bmin1, bmin2 = float(bbox_min[0]), float(bbox_min[1]), float(bbox_min[2])
        bmax0, bmax1, bmax2 = float(bbox_max[0]), float(bbox_max[1]), float(bbox_max[2])

    coords_x = coords[:, 0]
    coords_y = coords[:, 1]
    coords_z = coords[:, 2]
    last_center: tuple[float, float, float] | None = None
    dx_all = dy_all = dz_all = r2_all = np.empty(0, dtype=np.float64)
    subset_cap = (3 * n_pts) // 4

    col0 = 0
    for sh_idx, sh in enumerate(basis.shells):
        n_sh_ao = sh.n_functions
        if stats is not None:
            stats.total_shell_chunks += 1
            stats.total_point_shells += n_pts

        center = sh.center_bohr
        cx, cy, cz = float(center[0]), float(center[1]), float(center[2])

        if screen:
            assert cutoffs_sq is not None
            r_cut_sq = cutoffs_sq[sh_idx]
            ddx = bmin0 - cx if cx < bmin0 else (cx - bmax0 if cx > bmax0 else 0.0)
            ddy = bmin1 - cy if cy < bmin1 else (cy - bmax1 if cy > bmax1 else 0.0)
            ddz = bmin2 - cz if cz < bmin2 else (cz - bmax2 if cz > bmax2 else 0.0)
            if ddx * ddx + ddy * ddy + ddz * ddz > r_cut_sq:
                if stats is not None:
                    stats.skipped_aabb_shell_chunks += 1
                col0 += n_sh_ao
                continue

        center_key = (cx, cy, cz)
        if last_center != center_key:
            dx_all = coords_x - cx
            dy_all = coords_y - cy
            dz_all = coords_z - cz
            r2_all = dx_all * dx_all + dy_all * dy_all + dz_all * dz_all
            last_center = center_key

        use_subset = False
        idx: np.ndarray | None = None
        if screen:
            assert cutoffs_sq is not None
            mask = r2_all <= cutoffs_sq[sh_idx]
            active_count = int(np.count_nonzero(mask))
            if active_count == 0:
                if stats is not None:
                    stats.skipped_empty_shell_chunks += 1
                col0 += n_sh_ao
                continue
            if n_pts >= _AO_SUBSET_MIN_POINTS and active_count < subset_cap:
                use_subset = True
                idx = np.flatnonzero(mask)
                dx = dx_all[idx]
                dy = dy_all[idx]
                dz = dz_all[idx]
                r2 = r2_all[idx]
                n_act = active_count
                if stats is not None:
                    stats.subset_shell_chunks += 1
                    stats.evaluated_point_shells += n_act
            else:
                dx = dx_all
                dy = dy_all
                dz = dz_all
                r2 = r2_all
                n_act = n_pts
                if stats is not None:
                    stats.full_shell_chunks += 1
                    stats.evaluated_point_shells += n_pts
        else:
            dx = dx_all
            dy = dy_all
            dz = dz_all
            r2 = r2_all
            n_act = n_pts
            if stats is not None:
                stats.full_shell_chunks += 1
                stats.evaluated_point_shells += n_pts

        ang = sh.angular_momentum
        n_contr = sh.n_contractions
        sp_fac = common_fac_sp(ang)
        exps = sh.exponents
        eff_c = sh.coefficients * sp_fac

        rad, rad_g = _eval_radial_contractions(r2, exps, eff_c, need_grad=(deriv_order == 1))

        if ang == 0:
            if use_subset:
                assert idx is not None
                for k in range(n_contr):
                    rk = rad[:, k]
                    out_val[idx, col0] = rk
                    if deriv_order == 1:
                        assert rad_g is not None
                        gk = rad_g[:, k]
                        out_dx[idx, col0] = gk * dx
                        out_dy[idx, col0] = gk * dy
                        out_dz[idx, col0] = gk * dz
                    col0 += 1
            else:
                for k in range(n_contr):
                    rk = rad[:, k]
                    out_val[:, col0] = rk
                    if deriv_order == 1:
                        assert rad_g is not None
                        gk = rad_g[:, k]
                        out_dx[:, col0] = gk * dx
                        out_dy[:, col0] = gk * dy
                        out_dz[:, col0] = gk * dz
                    col0 += 1
            continue

        # Precompute powers of dx, dy, dz up to ang for value and gradient assembly.
        px = np.ones((ang + 1, n_act), dtype=np.float64)
        py = np.ones((ang + 1, n_act), dtype=np.float64)
        pz = np.ones((ang + 1, n_act), dtype=np.float64)
        for p in range(1, ang + 1):
            px[p] = px[p - 1] * dx
            py[p] = py[p - 1] * dy
            pz[p] = pz[p - 1] * dz

        cart_exps = cart_exponents(ang)
        n_c = len(cart_exps)
        use_sph = sh.spherical and ang >= 2
        c2s_t = cart_to_sph_matrix(ang).T if use_sph else None
        n_func = sh.n_functions_per_contraction

        ang_cart = np.empty((n_act, n_c), dtype=np.float64)
        for ic, (lx, ly, lz) in enumerate(cart_exps):
            ang_cart[:, ic] = px[lx] * py[ly] * pz[lz]

        if deriv_order == 0:
            ang_eff = ang_cart @ c2s_t if c2s_t is not None else ang_cart
            if use_subset:
                assert idx is not None
                for k in range(n_contr):
                    out_val[idx, col0 : col0 + n_func] = rad[:, k : k + 1] * ang_eff
                    col0 += n_func
            else:
                for k in range(n_contr):
                    out_val[:, col0 : col0 + n_func] = rad[:, k : k + 1] * ang_eff
                    col0 += n_func
            continue

        assert rad_g is not None
        ang_eff = ang_cart @ c2s_t if c2s_t is not None else ang_cart
        # Precompute polynomial derivatives d/dx_c (dx^lx dy^ly dz^lz) so each
        # contraction costs only vector products.
        d_poly_x = np.zeros((n_act, n_c), dtype=np.float64)
        d_poly_y = np.zeros((n_act, n_c), dtype=np.float64)
        d_poly_z = np.zeros((n_act, n_c), dtype=np.float64)
        for ic, (lx, ly, lz) in enumerate(cart_exps):
            if lx > 0:
                d_poly_x[:, ic] = float(lx) * px[lx - 1] * py[ly] * pz[lz]
            if ly > 0:
                d_poly_y[:, ic] = float(ly) * px[lx] * py[ly - 1] * pz[lz]
            if lz > 0:
                d_poly_z[:, ic] = float(lz) * px[lx] * py[ly] * pz[lz - 1]

        if c2s_t is not None:
            d_poly_x_eff = d_poly_x @ c2s_t
            d_poly_y_eff = d_poly_y @ c2s_t
            d_poly_z_eff = d_poly_z @ c2s_t
        else:
            d_poly_x_eff = d_poly_x
            d_poly_y_eff = d_poly_y
            d_poly_z_eff = d_poly_z

        dx_col = dx[:, None]
        dy_col = dy[:, None]
        dz_col = dz[:, None]
        if use_subset:
            assert idx is not None
            for k in range(n_contr):
                rk = rad[:, k : k + 1]
                gk = rad_g[:, k : k + 1]
                out_val[idx, col0 : col0 + n_func] = rk * ang_eff
                out_dx[idx, col0 : col0 + n_func] = rk * d_poly_x_eff + (gk * dx_col) * ang_eff
                out_dy[idx, col0 : col0 + n_func] = rk * d_poly_y_eff + (gk * dy_col) * ang_eff
                out_dz[idx, col0 : col0 + n_func] = rk * d_poly_z_eff + (gk * dz_col) * ang_eff
                col0 += n_func
        else:
            for k in range(n_contr):
                rk = rad[:, k : k + 1]
                gk = rad_g[:, k : k + 1]
                out_val[:, col0 : col0 + n_func] = rk * ang_eff
                out_dx[:, col0 : col0 + n_func] = rk * d_poly_x_eff + (gk * dx_col) * ang_eff
                out_dy[:, col0 : col0 + n_func] = rk * d_poly_y_eff + (gk * dy_col) * ang_eff
                out_dz[:, col0 : col0 + n_func] = rk * d_poly_z_eff + (gk * dz_col) * ang_eff
                col0 += n_func

    return out


def eval_ao_on_grid(
    basis: BasisSet,
    coords_bohr: np.ndarray,
    *,
    deriv: int = 1,
) -> np.ndarray:
    """Evaluate contracted GTO basis functions and optional gradients on grid points.

    Matches the exact AO ordering, radial normalization, ``common_fac_sp``
    angular factors, and real solid harmonic transforms (``cart_to_sph_matrix``)
    used by ``mlx_atomistic.qc._gto_kernels``. Shells whose conservative
    upper-bound cutoff envelope falls below ``1e-15`` are screened at both the
    chunk bounding-box and point levels.

    Args:
        basis: Validated orbital `BasisSet` instance.
        coords_bohr: Real finite grid coordinates of shape ``(n_pts, 3)`` in
            Bohr.
        deriv: Derivative order to evaluate. ``0`` returns AO values with shape
            ``(n_pts, n_ao)``. ``1`` returns AO values and Cartesian gradients
            with shape ``(4, n_pts, n_ao)`` ordered ``[chi, d_x chi, d_y chi,
            d_z chi]``. Defaults to ``1``.

    Returns:
        Contiguous float64 array of shape ``(n_pts, n_ao)`` for ``deriv == 0``
        or ``(4, n_pts, n_ao)`` for ``deriv == 1``.

    Raises:
        ValueError: If ``basis`` is not a `BasisSet`, ``deriv`` is not ``0`` or
            ``1``, or ``coords_bohr`` has invalid shape, dtype, or non-finite
            values.
    """

    return _eval_ao_on_grid_impl(basis, coords_bohr, deriv=deriv, screen=True)


def _chunk_size_for_ao(n_ao: int, *, deriv: int, max_chunk: int = _DEFAULT_GRID_CHUNK_SIZE) -> int:
    """Return a batch size keeping one AO evaluation within ``_GRID_SCRATCH_CAP_BYTES``."""

    n_comp = 4 if deriv == 1 else 1
    # Reserve space for AO evaluation, weighted AO panel, and gradient buffers.
    bytes_per_pt = max(1, 8 * (n_comp + 2) * max(1, n_ao) + 64)
    return max(1, min(max_chunk, _GRID_SCRATCH_CAP_BYTES // bytes_per_pt))


@dataclass(frozen=True)
class GridAOCache:
    """Bounded in-memory cache or streaming descriptor for AO grid batches.

    When the evaluated AO tensor fits within ``cache_budget_bytes`` (default
    ``64 MiB``), chunked read-only AO arrays are materialized once and reused
    across SCF iterations. Larger grids stream chunks on demand, sized so that
    evaluating one AO batch stays within a ``32 MiB`` scratch cap. The cap does
    not cover the caller's own work arrays, and a caller that still holds the
    previous batch, as a plain ``for`` loop does, adds it to the peak.

    Attributes:
        basis: Orbital `BasisSet` evaluated on the grid.
        grid: Read-only `MolecularGrid` providing coordinates and weights.
        deriv: Derivative order (``0`` for LDA, ``1`` for GGA).
        chunk_size: Maximum number of grid points processed per batch.
        cached_chunks: Tuple of precomputed ``(weights, ao_batch)`` read-only
            batches when cached, or ``None`` when streaming on demand.
    """

    basis: BasisSet
    grid: MolecularGrid
    deriv: int
    chunk_size: int
    cached_chunks: tuple[tuple[np.ndarray, np.ndarray], ...] | None
    _shell_r_cut_sq: tuple[float, ...] | None = field(default=None, repr=False, compare=False)

    @property
    def is_cached(self) -> bool:
        """Return whether AO batches are cached in memory."""

        return self.cached_chunks is not None

    def iter_batches(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield ``(weights_chunk, ao_chunk)`` pairs across the full grid.

        Yields:
            Tuple ``(weights_chunk, ao_chunk)`` where ``weights_chunk`` has
            shape ``(n_blk,)`` and ``ao_chunk`` has shape ``(n_blk, n_ao)`` for
            ``deriv == 0`` or ``(4, n_blk, n_ao)`` for ``deriv == 1``.

        Raises:
            ValueError: If streaming validation detects an invalid ``basis``,
                ``grid``, ``deriv``, or ``chunk_size``.
        """

        if self.cached_chunks is not None:
            yield from self.cached_chunks
            return
        if not isinstance(self.basis, BasisSet):
            msg = f"basis must be a BasisSet, got {type(self.basis).__name__}"
            raise ValueError(msg)
        if not isinstance(self.grid, MolecularGrid):
            msg = f"grid must be a MolecularGrid, got {type(self.grid).__name__}"
            raise ValueError(msg)
        if (
            isinstance(self.deriv, bool)
            or not isinstance(self.deriv, (int, np.integer))
            or int(self.deriv) not in (0, 1)
        ):
            msg = f"deriv must be 0 or 1, got {self.deriv!r}"
            raise ValueError(msg)
        deriv_order = int(self.deriv)
        step = _require_pos_int(self.chunk_size, "chunk_size")
        n_pts = self.grid.n_grid
        coords = self.grid.coords_bohr
        weights = self.grid.weights
        cutoffs_sq = (
            self._shell_r_cut_sq
            if (
                self._shell_r_cut_sq is not None
                and len(self._shell_r_cut_sq) == len(self.basis.shells)
            )
            else _basis_shell_cutoffs_sq(self.basis, deriv=1)
        )
        for g0 in range(0, n_pts, step):
            g1 = min(n_pts, g0 + step)
            # Yield without a local name so a released batch is freed before the next one.
            yield (
                weights[g0:g1],
                _eval_ao_on_grid_impl(
                    self.basis,
                    coords[g0:g1],
                    deriv=deriv_order,
                    screen=True,
                    shell_r_cut_sq=cutoffs_sq,
                    validate=False,
                ),
            )


def prepare_grid_ao_cache(
    basis: BasisSet,
    grid: MolecularGrid,
    *,
    deriv: int = 1,
    chunk_size: int = _DEFAULT_GRID_CHUNK_SIZE,
    cache_budget_bytes: int = _AO_CACHE_BUDGET_BYTES,
) -> GridAOCache:
    """Prepare a bounded AO cache or streaming plan for repeated XC integration.

    Args:
        basis: Validated orbital `BasisSet`.
        grid: Validated `MolecularGrid`.
        deriv: Derivative order (``0`` for LDA or ``1`` for GGA). Defaults to
            ``1``.
        chunk_size: Preferred maximum points per chunk. Defaults to ``2048``.
        cache_budget_bytes: Maximum memory budget in bytes for caching AO
            batches across SCF iterations. Defaults to ``64 MiB``.

    Returns:
        Frozen `GridAOCache` ready for iteration across SCF steps.

    Raises:
        ValueError: If arguments have invalid types or out-of-range values, or
            ``grid`` was built for a different geometry than ``basis``.
    """

    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    if not isinstance(grid, MolecularGrid):
        msg = f"grid must be a MolecularGrid, got {type(grid).__name__}"
        raise ValueError(msg)
    _validate_grid_geometry(grid, basis)
    if (
        isinstance(deriv, bool)
        or not isinstance(deriv, (int, np.integer))
        or int(deriv)
        not in (
            0,
            1,
        )
    ):
        msg = f"deriv must be 0 or 1, got {deriv!r}"
        raise ValueError(msg)
    deriv_order = int(deriv)
    req_chunk = _require_pos_int(chunk_size, "chunk_size")
    if (
        isinstance(cache_budget_bytes, bool)
        or not isinstance(cache_budget_bytes, (int, np.integer))
        or int(cache_budget_bytes) < 0
    ):
        msg = f"cache_budget_bytes must be a nonnegative integer, got {cache_budget_bytes!r}"
        raise ValueError(msg)
    budget = int(cache_budget_bytes)

    eff_chunk = _chunk_size_for_ao(basis.n_ao, deriv=deriv_order, max_chunk=req_chunk)
    n_comp = 4 if deriv_order == 1 else 1
    total_ao_bytes = n_comp * grid.n_grid * basis.n_ao * 8
    cutoffs_sq = _basis_shell_cutoffs_sq(basis, deriv=1)

    if total_ao_bytes <= budget:
        chunks: list[tuple[np.ndarray, np.ndarray]] = []
        coords = grid.coords_bohr
        weights = grid.weights
        for g0 in range(0, grid.n_grid, eff_chunk):
            g1 = min(grid.n_grid, g0 + eff_chunk)
            ao_blk = _eval_ao_on_grid_impl(
                basis,
                coords[g0:g1],
                deriv=deriv_order,
                screen=True,
                shell_r_cut_sq=cutoffs_sq,
                validate=False,
            )
            ao_blk.setflags(write=False)
            chunks.append((weights[g0:g1], ao_blk))
        return GridAOCache(
            basis=basis,
            grid=grid,
            deriv=deriv_order,
            chunk_size=eff_chunk,
            cached_chunks=tuple(chunks),
            _shell_r_cut_sq=cutoffs_sq,
        )

    return GridAOCache(
        basis=basis,
        grid=grid,
        deriv=deriv_order,
        chunk_size=eff_chunk,
        cached_chunks=None,
        _shell_r_cut_sq=cutoffs_sq,
    )
