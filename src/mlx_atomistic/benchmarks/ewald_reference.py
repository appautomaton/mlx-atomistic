"""Benchmark the scalable Ewald-vs-PME periodic electrostatics backends."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from math import ceil, pi, sqrt
from pathlib import Path
from time import perf_counter
from typing import Literal, cast

import mlx.core as mx
import numpy as np

from mlx_atomistic.core import Cell
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.nonbonded import EwaldReferenceConfig
from mlx_atomistic.pme import (
    PMEConfig,
    PMEExecutionPlan,
    pme_coulomb_direct_space_energy_forces,
    pme_coulomb_energy_forces,
)
from mlx_atomistic.runtime import get_runtime_info

SCOPE_NOTE = (
    "Ewald reference is a small-system correctness backend. PME comparison rows "
    "exercise the standalone mesh backend but are not GPCRmd-scale PME."
)

EwaldScalingMode = Literal["fixed_cutoff", "optimal_split"]
EWALD_SCALING_MODES: tuple[EwaldScalingMode, ...] = ("fixed_cutoff", "optimal_split")
_MAX_CHUNK_ELEMENTS = 262_144


@dataclass(frozen=True)
class EwaldScalingParameters:
    """Resolved periodic box, Ewald, and PME parameters for one benchmark case."""

    cell_length: float
    alpha: float
    real_cutoff: float
    reciprocal_cutoff: int
    pme_alpha: float
    pme_real_cutoff: float
    pme_mesh_shape: tuple[int, int, int]


@dataclass(frozen=True)
class EwaldReferenceBenchmarkResult:
    """One Ewald-vs-PME benchmark row."""

    case: str
    atoms: int
    evaluations: int
    cell_length: float
    alpha: float
    real_cutoff: float
    reciprocal_cutoff: int
    k_vector_count: int
    real_shift_count: int
    wall_s: float
    ms_per_eval: float
    evals_per_s: float
    energy: float
    coulomb_real: float
    coulomb_reciprocal: float
    coulomb_self: float
    max_force_norm: float
    net_force_norm: float
    finite: bool
    pme_mesh_shape: str
    pme_energy: float
    pme_energy_abs_error: float
    pme_force_max_abs_error: float
    pme_force_rms_error: float
    pme_ms_per_eval: float
    pme_finite: bool
    constant_density: float | None = None
    ewald_scaling: str = "fixed_cutoff"
    pme_alpha: float | None = None
    pme_real_cutoff: float | None = None

    def to_dict(self) -> dict:
        """Return a JSON- and CSV-safe row."""

        return asdict(self)


def _validate_positive_finite_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        msg = f"{name} must be finite and positive"
        raise ValueError(msg)
    parsed = float(value)
    if not np.isfinite(parsed) or parsed <= 0.0:
        msg = f"{name} must be finite and positive"
        raise ValueError(msg)
    return parsed


def _validate_finite_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        msg = f"{name} must be finite"
        raise ValueError(msg)
    parsed = float(value)
    if not np.isfinite(parsed):
        msg = f"{name} must be finite"
        raise ValueError(msg)
    return parsed


def _validate_nonnegative_finite_float(value: object, name: str) -> float:
    parsed = _validate_finite_float(value, name)
    if parsed < 0.0:
        msg = f"{name} must be finite and non-negative"
        raise ValueError(msg)
    return parsed


def _validate_int_bound(value: object, name: str, *, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be an integer >= {minimum}"
        raise ValueError(msg)
    parsed = int(value)
    if parsed < minimum:
        msg = f"{name} must be an integer >= {minimum}"
        raise ValueError(msg)
    return parsed


def _validate_mesh_shape(value: object, name: str) -> tuple[int, int, int]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        msg = f"{name} must contain three integers >= 4"
        raise ValueError(msg)
    parsed: list[int] = []
    for entry in value:
        if isinstance(entry, (bool, np.bool_)) or not isinstance(entry, (int, np.integer)):
            msg = f"{name} must contain three integers >= 4"
            raise ValueError(msg)
        size = int(entry)
        if size < 4:
            msg = f"{name} must contain three integers >= 4"
            raise ValueError(msg)
        parsed.append(size)
    return (parsed[0], parsed[1], parsed[2])


def _validate_ewald_scaling(value: str) -> EwaldScalingMode:
    if not isinstance(value, str):
        msg = "ewald_scaling must be a string"
        raise TypeError(msg)
    normalized = value.strip().lower().replace("-", "_")
    if normalized not in EWALD_SCALING_MODES:
        choices = ", ".join(EWALD_SCALING_MODES)
        msg = f"ewald_scaling must be one of: {choices}"
        raise ValueError(msg)
    return cast(EwaldScalingMode, normalized)


def _parse_atom_counts(value: str) -> tuple[int, ...]:
    atom_counts = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not atom_counts or any(count <= 1 for count in atom_counts):
        msg = "--atoms must contain integers greater than 1"
        raise ValueError(msg)
    return atom_counts


def _parse_mesh_shape(value: str) -> tuple[int, int, int]:
    mesh_shape = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if len(mesh_shape) != 3 or any(size < 4 for size in mesh_shape):
        msg = "--pme-mesh must contain three integers >= 4"
        raise ValueError(msg)
    return mesh_shape  # type: ignore[return-value]


def _neutral_charges(atom_count: int) -> np.ndarray:
    charges = np.where(np.arange(atom_count) % 2 == 0, 0.35, -0.35).astype(np.float32)
    charges[-1] -= np.sum(charges, dtype=np.float64).astype(np.float32)
    return charges


def _deterministic_positions(atom_count: int, cell_length: float, *, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + atom_count)
    low = 0.15 * cell_length
    high = 0.85 * cell_length
    return rng.uniform(low, high, size=(atom_count, 3)).astype(np.float32)


def _constant_density_positions(
    atom_count: int,
    cell_length: float,
    *,
    seed: int,
) -> np.ndarray:
    """Place atoms on a jittered simple-cubic lattice filling the periodic box."""

    rng = np.random.default_rng(seed + atom_count)
    side = int(ceil(atom_count ** (1.0 / 3.0)))
    spacing = float(cell_length) / float(side)
    grid = np.mgrid[0:side, 0:side, 0:side].reshape(3, -1).T[:atom_count]
    base = (grid.astype(np.float64) + 0.5) * spacing
    jitter = rng.uniform(-0.2 * spacing, 0.2 * spacing, size=base.shape)
    wrapped = np.mod(base + jitter, float(cell_length))
    return wrapped.astype(np.float32)


def _real_shift_count(cell_length: float, real_cutoff: float) -> int:
    radius = int(np.ceil(real_cutoff / cell_length)) + 1
    width = 2 * radius + 1
    return width * width * width


def _k_vector_count(reciprocal_cutoff: int) -> int:
    if reciprocal_cutoff == 0:
        return 0
    width = 2 * reciprocal_cutoff + 1
    return width * width * width - 1


def resolve_constant_density_parameters(
    *,
    atom_count: int,
    atoms_per_angstrom3: float,
    base_alpha: float,
    base_real_cutoff: float,
    base_pme_mesh_shape: tuple[int, int, int],
    ewald_scaling: EwaldScalingMode = "fixed_cutoff",
    reference_atoms: int | None = None,
) -> EwaldScalingParameters:
    """Compute constant-density box length and Ewald/PME scaling parameters.

    At constant number density ``rho = N / V``, the cubic box length scales as
    ``L = (N / rho)**(1/3)``. Holding the Ewald accuracy parameter
    ``p = alpha * r_cut = k_max / (2 * alpha)`` fixed gives two regimes:

    - ``fixed_cutoff``: ``alpha`` and ``r_cut`` stay constant while ``k_max``
      is fixed in inverse Angstrom, so integer ``n_k ~ L ~ N**(1/3)`` and the
      reciprocal sum scales as ``O(N**2)``.
    - ``optimal_split``: balancing real-space work ``~ N * rho * r_cut**3``
      against reciprocal-space work ``~ N * V * k_max**3`` yields
      ``alpha ~ N**(-1/6)``, ``r_cut ~ N**(1/6)``, and ``n_k ~ N**(1/6)``, so
      total Ewald work scales as ``O(N**(3/2))``.

    In both regimes, PME keeps ``base_alpha`` and ``base_real_cutoff`` constant
    while scaling the mesh linearly with ``L`` at fixed grid spacing.
    """

    if isinstance(atom_count, (bool, np.bool_)) or not isinstance(atom_count, (int, np.integer)):
        msg = "atom_count must be an integer greater than 1"
        raise ValueError(msg)
    if int(atom_count) <= 1:
        msg = "atom_count must be greater than 1"
        raise ValueError(msg)
    rho = _validate_positive_finite_float(atoms_per_angstrom3, "atoms_per_angstrom3")
    alpha0 = _validate_positive_finite_float(base_alpha, "base_alpha")
    rcut0 = _validate_positive_finite_float(base_real_cutoff, "base_real_cutoff")
    validated_mesh = _validate_mesh_shape(base_pme_mesh_shape, "base_pme_mesh_shape")
    scaling = _validate_ewald_scaling(ewald_scaling)

    if reference_atoms is not None and (
        isinstance(reference_atoms, (bool, np.bool_))
        or not isinstance(reference_atoms, (int, np.integer))
    ):
        msg = "reference_atoms must be an integer greater than 1"
        raise ValueError(msg)
    n_ref = int(atom_count) if reference_atoms is None else int(reference_atoms)
    if n_ref <= 1:
        msg = "reference_atoms must be greater than 1"
        raise ValueError(msg)

    cell_length = float((float(atom_count) / rho) ** (1.0 / 3.0))
    ref_cell_length = float((float(n_ref) / rho) ** (1.0 / 3.0))
    accuracy_p = alpha0 * rcut0

    if scaling == "fixed_cutoff":
        case_alpha = alpha0
        case_real_cutoff = rcut0
    else:
        scale = (float(atom_count) / float(n_ref)) ** (1.0 / 6.0)
        case_alpha = alpha0 / scale
        case_real_cutoff = rcut0 * scale

    k_max = 2.0 * accuracy_p * case_alpha
    reciprocal_cutoff = max(1, int(ceil(k_max * cell_length / (2.0 * pi))))

    mesh_scale = cell_length / ref_cell_length
    pme_mesh_shape = tuple(
        max(4, int(ceil(float(size) * mesh_scale - 1e-12)))
        for size in validated_mesh
    )
    return EwaldScalingParameters(
        cell_length=cell_length,
        alpha=case_alpha,
        real_cutoff=case_real_cutoff,
        reciprocal_cutoff=reciprocal_cutoff,
        pme_alpha=alpha0,
        pme_real_cutoff=rcut0,
        pme_mesh_shape=cast(tuple[int, int, int], pme_mesh_shape),
    )


def _iter_positive_halfspace_k_chunks(
    cell_lengths: np.ndarray,
    reciprocal_cutoff: int,
    chunk_size: int,
) -> Iterator[np.ndarray]:
    """Yield positive half-space reciprocal vectors in bounded memory chunks."""

    if reciprocal_cutoff <= 0:
        return
    two_pi_over_l = 2.0 * pi / np.asarray(cell_lengths, dtype=np.float64)
    limit = int(reciprocal_cutoff)
    buffer = np.empty((chunk_size, 3), dtype=np.float32)
    count = 0
    for nx in range(0, limit + 1):
        kx = float(nx * two_pi_over_l[0])
        ny_start = 0 if nx == 0 else -limit
        for ny in range(ny_start, limit + 1):
            ky = float(ny * two_pi_over_l[1])
            nz_start = 1 if (nx == 0 and ny == 0) else -limit
            nz_values = np.arange(nz_start, limit + 1, dtype=np.float64)
            n_items = int(nz_values.size)
            offset = 0
            while offset < n_items:
                take = min(chunk_size - count, n_items - offset)
                stop = count + take
                buffer[count:stop, 0] = kx
                buffer[count:stop, 1] = ky
                buffer[count:stop, 2] = (
                    nz_values[offset : offset + take] * two_pi_over_l[2]
                ).astype(np.float32)
                count = stop
                offset += take
                if count == chunk_size:
                    yield buffer.copy()
                    count = 0
    if count > 0:
        yield buffer[:count].copy()


def ewald_reciprocal_chunked_energy_forces(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    *,
    alpha: float,
    reciprocal_cutoff: int,
    coulomb_constant: float = 1.0,
    k_chunk_size: int = 512,
) -> tuple[mx.array, mx.array]:
    """Evaluate exact reciprocal Ewald energy and forces in bounded k chunks.

    Uses inversion symmetry over the positive half-space of
    ``[-reciprocal_cutoff, reciprocal_cutoff]**3 \\ {(0, 0, 0)}`` and exact
    FP32 elementwise contractions so peak memory stays bounded and Metal GPU
    execution avoids TF32 operand rounding.
    """

    resolved_alpha = _validate_positive_finite_float(alpha, "alpha")
    resolved_coulomb = _validate_finite_float(coulomb_constant, "coulomb_constant")
    resolved_k_cut = _validate_int_bound(
        reciprocal_cutoff,
        "reciprocal_cutoff",
        minimum=0,
    )
    resolved_chunk = _validate_int_bound(k_chunk_size, "k_chunk_size", minimum=1)
    if not isinstance(cell, Cell) or not cell.is_orthorhombic:
        msg = "chunked Ewald reciprocal sum requires an orthorhombic Cell"
        raise ValueError(msg)
    positions_mx = mx.array(positions, dtype=mx.float32)
    charges_mx = mx.array(charges, dtype=mx.float32)
    if positions_mx.ndim != 2 or positions_mx.shape[1] != 3:
        msg = "positions must have shape (n_atoms, 3)"
        raise ValueError(msg)
    if charges_mx.shape != (positions_mx.shape[0],):
        msg = "charges must have shape (n_atoms,)"
        raise ValueError(msg)
    if positions_mx.size > 0 and not bool(mx.all(mx.isfinite(positions_mx)).item()):
        msg = "positions must contain only finite values"
        raise ValueError(msg)
    if charges_mx.size > 0 and not bool(mx.all(mx.isfinite(charges_mx)).item()):
        msg = "charges must contain only finite values"
        raise ValueError(msg)

    cell_lengths = np.asarray(cell.lengths, dtype=np.float64)
    if (
        cell_lengths.shape != (3,)
        or not np.all(np.isfinite(cell_lengths))
        or np.any(cell_lengths <= 0.0)
    ):
        msg = "chunked Ewald requires positive orthorhombic cell lengths"
        raise ValueError(msg)
    n_atoms = int(positions_mx.shape[0])
    if resolved_k_cut == 0 or n_atoms == 0:
        return mx.array(0.0, dtype=mx.float32), mx.zeros_like(positions_mx)

    volume = float(np.prod(cell_lengths, dtype=np.float64))
    prefactor = resolved_coulomb * 4.0 * pi / volume
    inv_four_alpha2 = 1.0 / (4.0 * resolved_alpha * resolved_alpha)
    effective_chunk = max(
        1,
        min(resolved_chunk, _MAX_CHUNK_ELEMENTS // max(1, 3 * n_atoms)),
    )

    total_energy = mx.array(0.0, dtype=mx.float32)
    total_forces = mx.zeros_like(positions_mx)
    charges_col = charges_mx[:, None]
    for chunk_np in _iter_positive_halfspace_k_chunks(
        cell_lengths,
        resolved_k_cut,
        effective_chunk,
    ):
        k_chunk = mx.array(chunk_np, dtype=mx.float32)
        k_dot_r = mx.sum(positions_mx[:, None, :] * k_chunk[None, :, :], axis=-1)
        cos_phase = mx.cos(k_dot_r)
        sin_phase = mx.sin(k_dot_r)
        structure_cos = mx.sum(charges_col * cos_phase, axis=0)
        structure_sin = mx.sum(charges_col * sin_phase, axis=0)
        structure2 = structure_cos * structure_cos + structure_sin * structure_sin
        k2 = mx.sum(k_chunk * k_chunk, axis=-1)
        coeff = prefactor * mx.exp(-k2 * inv_four_alpha2) / k2
        total_energy = total_energy + mx.sum(coeff * structure2)
        force_scale = (
            2.0
            * coeff[None, :]
            * charges_col
            * (structure_cos[None, :] * sin_phase - structure_sin[None, :] * cos_phase)
        )
        total_forces = total_forces + mx.sum(
            force_scale[:, :, None] * k_chunk[None, :, :],
            axis=1,
        )
        mx.eval(total_energy, total_forces)
    return total_energy.astype(mx.float32), total_forces.astype(mx.float32)


def scalable_ewald_coulomb_energy_forces(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    *,
    coulomb_constant: float = 1.0,
    config: EwaldReferenceConfig | None = None,
    neighbor_manager: NeighborListManager | None = None,
    pairs: mx.array | None = None,
    direct_plan: PMEExecutionPlan | None = None,
    k_chunk_size: int = 512,
) -> tuple[mx.array, mx.array, dict[str, mx.array]]:
    """Evaluate exact neutral Ewald Coulomb energy and forces without dense OOM.

    Direct space reuses `pme_coulomb_direct_space_energy_forces` backed by
    `NeighborListManager` compact pairs whenever ``real_cutoff <= 0.5 * min(L)``,
    and reciprocal space evaluates chunked structure factors via
    `ewald_reciprocal_chunked_energy_forces`.
    """

    if config is not None and not isinstance(config, EwaldReferenceConfig):
        msg = "config must be an EwaldReferenceConfig or None"
        raise TypeError(msg)
    resolved = EwaldReferenceConfig() if config is None else config
    resolved_alpha = _validate_positive_finite_float(resolved.alpha, "alpha")
    resolved_coulomb = _validate_finite_float(coulomb_constant, "coulomb_constant")
    resolved_k_cut = _validate_int_bound(
        resolved.reciprocal_cutoff,
        "reciprocal_cutoff",
        minimum=0,
    )
    resolved_charge_tol = _validate_nonnegative_finite_float(
        resolved.charge_tolerance,
        "charge_tolerance",
    )
    resolved_chunk = _validate_int_bound(k_chunk_size, "k_chunk_size", minimum=1)
    positions_mx = mx.array(positions, dtype=mx.float32)
    charges_mx = mx.array(charges, dtype=mx.float32)
    if positions_mx.ndim != 2 or positions_mx.shape[1] != 3:
        msg = "positions must have shape (n_atoms, 3)"
        raise ValueError(msg)
    if charges_mx.shape != (positions_mx.shape[0],):
        msg = "charges must have shape (n_atoms,)"
        raise ValueError(msg)
    if positions_mx.size > 0 and not bool(mx.all(mx.isfinite(positions_mx)).item()):
        msg = "positions must contain only finite values"
        raise ValueError(msg)
    if charges_mx.size > 0 and not bool(mx.all(mx.isfinite(charges_mx)).item()):
        msg = "charges must contain only finite values"
        raise ValueError(msg)
    if not isinstance(cell, Cell) or not cell.is_orthorhombic:
        msg = "scalable Ewald requires an orthorhombic Cell"
        raise ValueError(msg)
    cell_lengths = np.asarray(cell.lengths, dtype=np.float64)
    if (
        cell_lengths.shape != (3,)
        or not np.all(np.isfinite(cell_lengths))
        or np.any(cell_lengths <= 0.0)
    ):
        msg = "scalable Ewald requires positive orthorhombic cell lengths"
        raise ValueError(msg)
    net_charge = float(np.asarray(mx.sum(charges_mx)))
    if abs(net_charge) > resolved_charge_tol:
        msg = f"scalable Ewald requires a neutral system: net_charge={net_charge:g}"
        raise ValueError(msg)

    real_cutoff = (
        0.5 * float(np.min(cell_lengths))
        if resolved.real_cutoff is None
        else _validate_positive_finite_float(resolved.real_cutoff, "real_cutoff")
    )
    minimum_image_safe = real_cutoff <= 0.5 * float(np.min(cell_lengths)) + 1e-7
    resolved_pairs = pairs
    if resolved_pairs is None and minimum_image_safe:
        manager = (
            NeighborListManager(cell, cutoff=real_cutoff, skin=0.0)
            if neighbor_manager is None
            else neighbor_manager
        )
        resolved_pairs = manager.update(positions_mx).pairs

    direct_config = PMEConfig(
        mesh_shape=(4, 4, 4),
        alpha=resolved_alpha,
        real_cutoff=real_cutoff,
        charge_tolerance=resolved_charge_tol,
    )
    real_energy, real_forces = pme_coulomb_direct_space_energy_forces(
        positions_mx,
        charges_mx,
        cell,
        coulomb_constant=resolved_coulomb,
        config=direct_config,
        pairs=resolved_pairs if minimum_image_safe else None,
        plan=direct_plan,
    )
    reciprocal_energy, reciprocal_forces = ewald_reciprocal_chunked_energy_forces(
        positions_mx,
        charges_mx,
        cell,
        alpha=resolved_alpha,
        reciprocal_cutoff=resolved_k_cut,
        coulomb_constant=resolved_coulomb,
        k_chunk_size=resolved_chunk,
    )
    self_energy = (
        -resolved_coulomb
        * resolved_alpha
        / sqrt(pi)
        * mx.sum(charges_mx * charges_mx)
    ).astype(mx.float32)
    total_energy = (real_energy + reciprocal_energy + self_energy).astype(mx.float32)
    total_forces = (real_forces + reciprocal_forces).astype(mx.float32)
    return (
        total_energy,
        total_forces,
        {
            "coulomb_real": real_energy,
            "coulomb_reciprocal": reciprocal_energy,
            "coulomb_self": self_energy,
        },
    )


def run_case(
    *,
    atom_count: int,
    evaluations: int,
    cell_length: float,
    alpha: float,
    real_cutoff: float,
    reciprocal_cutoff: int,
    pme_mesh_shape: tuple[int, int, int] = (32, 32, 32),
    seed: int = 17,
    constant_density: float | None = None,
    ewald_scaling: EwaldScalingMode = "fixed_cutoff",
    reference_atoms: int | None = None,
    k_chunk_size: int = 512,
) -> EwaldReferenceBenchmarkResult:
    """Run one deterministic neutral Ewald-vs-PME benchmark case."""

    if evaluations <= 0:
        msg = "evaluations must be positive"
        raise ValueError(msg)
    scaling_mode = _validate_ewald_scaling(ewald_scaling)

    if constant_density is not None:
        scaled = resolve_constant_density_parameters(
            atom_count=atom_count,
            atoms_per_angstrom3=constant_density,
            base_alpha=alpha,
            base_real_cutoff=real_cutoff,
            base_pme_mesh_shape=pme_mesh_shape,
            ewald_scaling=scaling_mode,
            reference_atoms=reference_atoms,
        )
        case_cell_length = scaled.cell_length
        case_alpha = scaled.alpha
        case_real_cutoff = scaled.real_cutoff
        case_reciprocal_cutoff = scaled.reciprocal_cutoff
        pme_alpha = scaled.pme_alpha
        pme_real_cutoff = scaled.pme_real_cutoff
        case_pme_mesh = scaled.pme_mesh_shape
        positions_np = _constant_density_positions(atom_count, case_cell_length, seed=seed)
        case_name = f"ewald_constant_density_{scaling_mode}"
    else:
        case_cell_length = float(cell_length)
        case_alpha = float(alpha)
        case_real_cutoff = float(real_cutoff)
        case_reciprocal_cutoff = int(reciprocal_cutoff)
        pme_alpha = case_alpha
        pme_real_cutoff = case_real_cutoff
        case_pme_mesh = pme_mesh_shape
        positions_np = _deterministic_positions(atom_count, case_cell_length, seed=seed)
        case_name = "ewald_reference_neutral_periodic"

    positions = mx.array(positions_np)
    charges = mx.array(_neutral_charges(atom_count))
    cell = Cell.cubic(case_cell_length)
    config = EwaldReferenceConfig(
        alpha=case_alpha,
        real_cutoff=case_real_cutoff,
        reciprocal_cutoff=case_reciprocal_cutoff,
    )

    ewald_min_image = case_real_cutoff <= 0.5 * case_cell_length + 1e-7
    ewald_pairs = (
        NeighborListManager(cell, cutoff=case_real_cutoff, skin=0.0)
        .update(positions)
        .pairs
        if ewald_min_image
        else None
    )
    direct_plan = PMEExecutionPlan(
        cell,
        config=PMEConfig(
            mesh_shape=(4, 4, 4),
            alpha=case_alpha,
            real_cutoff=case_real_cutoff,
            charge_tolerance=config.charge_tolerance,
        ),
    )

    energy, forces, components = scalable_ewald_coulomb_energy_forces(
        positions,
        charges,
        cell,
        config=config,
        pairs=ewald_pairs,
        direct_plan=direct_plan,
        k_chunk_size=k_chunk_size,
    )
    mx.eval(energy, forces, *components.values())

    start = perf_counter()
    for _ in range(evaluations):
        energy, forces, components = scalable_ewald_coulomb_energy_forces(
            positions,
            charges,
            cell,
            config=config,
            pairs=ewald_pairs,
            direct_plan=direct_plan,
            k_chunk_size=k_chunk_size,
        )
        mx.eval(energy, forces, *components.values())
    wall_s = perf_counter() - start

    pme_config = PMEConfig(
        mesh_shape=case_pme_mesh,
        alpha=pme_alpha,
        real_cutoff=pme_real_cutoff,
    )
    pme_plan = PMEExecutionPlan(cell, config=pme_config)
    pme_min_image = pme_real_cutoff <= 0.5 * case_cell_length + 1e-7
    if pme_min_image:
        if ewald_min_image and abs(pme_real_cutoff - case_real_cutoff) <= 1e-12:
            pme_pairs = ewald_pairs
        else:
            pme_pairs = (
                NeighborListManager(cell, cutoff=pme_real_cutoff, skin=0.0)
                .update(positions)
                .pairs
            )
    else:
        pme_pairs = None

    pme_energy, pme_forces, pme_components = pme_coulomb_energy_forces(
        positions,
        charges,
        cell,
        config=pme_config,
        direct_space_pairs=pme_pairs,
        plan=pme_plan,
    )
    mx.eval(
        pme_energy,
        pme_forces,
        *(value for value in pme_components.values() if isinstance(value, mx.array)),
    )

    pme_start = perf_counter()
    for _ in range(evaluations):
        pme_energy, pme_forces, pme_components = pme_coulomb_energy_forces(
            positions,
            charges,
            cell,
            config=pme_config,
            direct_space_pairs=pme_pairs,
            plan=pme_plan,
        )
        mx.eval(
            pme_energy,
            pme_forces,
            *(value for value in pme_components.values() if isinstance(value, mx.array)),
        )
    pme_wall_s = perf_counter() - pme_start

    force_array = np.asarray(forces, dtype=np.float64)
    pme_force_array = np.asarray(pme_forces, dtype=np.float64)
    force_delta = pme_force_array - force_array
    component_values = {
        name: float(np.asarray(value, dtype=np.float64)) for name, value in components.items()
    }
    finite = bool(
        np.isfinite(float(energy))
        and np.all(np.isfinite(force_array))
        and all(np.isfinite(value) for value in component_values.values())
    )
    pme_finite = bool(
        np.isfinite(float(pme_energy))
        and np.all(np.isfinite(pme_force_array))
        and np.all(np.isfinite(force_delta))
    )
    force_norms = np.linalg.norm(force_array, axis=1)
    return EwaldReferenceBenchmarkResult(
        case=case_name,
        atoms=atom_count,
        evaluations=evaluations,
        cell_length=case_cell_length,
        alpha=case_alpha,
        real_cutoff=case_real_cutoff,
        reciprocal_cutoff=case_reciprocal_cutoff,
        k_vector_count=_k_vector_count(case_reciprocal_cutoff),
        real_shift_count=_real_shift_count(case_cell_length, case_real_cutoff),
        wall_s=wall_s,
        ms_per_eval=1000.0 * wall_s / evaluations,
        evals_per_s=evaluations / wall_s if wall_s > 0.0 else 0.0,
        energy=float(energy),
        coulomb_real=component_values["coulomb_real"],
        coulomb_reciprocal=component_values["coulomb_reciprocal"],
        coulomb_self=component_values["coulomb_self"],
        max_force_norm=float(np.max(force_norms)),
        net_force_norm=float(np.linalg.norm(np.sum(force_array, axis=0))),
        finite=finite,
        pme_mesh_shape="x".join(str(size) for size in case_pme_mesh),
        pme_energy=float(pme_energy),
        pme_energy_abs_error=abs(float(pme_energy) - float(energy)),
        pme_force_max_abs_error=float(np.max(np.abs(force_delta))),
        pme_force_rms_error=float(np.sqrt(np.mean(force_delta * force_delta))),
        pme_ms_per_eval=1000.0 * pme_wall_s / evaluations,
        pme_finite=pme_finite,
        constant_density=constant_density,
        ewald_scaling=scaling_mode,
        pme_alpha=pme_alpha,
        pme_real_cutoff=pme_real_cutoff,
    )


def run_benchmark(
    *,
    atom_counts: tuple[int, ...] = (4, 8, 16),
    evaluations: int = 3,
    cell_length: float = 12.0,
    alpha: float = 0.35,
    real_cutoff: float = 5.0,
    reciprocal_cutoff: int = 4,
    pme_mesh_shape: tuple[int, int, int] = (32, 32, 32),
    seed: int = 17,
    constant_density: float | None = None,
    ewald_scaling: EwaldScalingMode = "fixed_cutoff",
    k_chunk_size: int = 512,
) -> list[EwaldReferenceBenchmarkResult]:
    """Run the Ewald-vs-PME benchmark matrix."""

    ref_atoms = min(atom_counts) if atom_counts else None
    return [
        run_case(
            atom_count=atom_count,
            evaluations=evaluations,
            cell_length=cell_length,
            alpha=alpha,
            real_cutoff=real_cutoff,
            reciprocal_cutoff=reciprocal_cutoff,
            pme_mesh_shape=pme_mesh_shape,
            seed=seed,
            constant_density=constant_density,
            ewald_scaling=ewald_scaling,
            reference_atoms=ref_atoms,
            k_chunk_size=k_chunk_size,
        )
        for atom_count in atom_counts
    ]


def build_payload(
    *,
    atom_counts: tuple[int, ...] = (4, 8, 16),
    evaluations: int = 3,
    cell_length: float = 12.0,
    alpha: float = 0.35,
    real_cutoff: float = 5.0,
    reciprocal_cutoff: int = 4,
    pme_mesh_shape: tuple[int, int, int] = (32, 32, 32),
    seed: int = 17,
    constant_density: float | None = None,
    ewald_scaling: EwaldScalingMode = "fixed_cutoff",
    k_chunk_size: int = 512,
) -> dict:
    """Build the JSON payload for the benchmark CLI."""

    scaling_mode = _validate_ewald_scaling(ewald_scaling)
    results = run_benchmark(
        atom_counts=atom_counts,
        evaluations=evaluations,
        cell_length=cell_length,
        alpha=alpha,
        real_cutoff=real_cutoff,
        reciprocal_cutoff=reciprocal_cutoff,
        pme_mesh_shape=pme_mesh_shape,
        seed=seed,
        constant_density=constant_density,
        ewald_scaling=scaling_mode,
        k_chunk_size=k_chunk_size,
    )
    rows = [result.to_dict() for result in results]
    return {
        "runtime": asdict(get_runtime_info()),
        "scope_note": SCOPE_NOTE,
        "atom_counts": list(atom_counts),
        "evaluations": evaluations,
        "cell_length": cell_length,
        "alpha": alpha,
        "real_cutoff": real_cutoff,
        "reciprocal_cutoff": reciprocal_cutoff,
        "pme_mesh_shape": list(pme_mesh_shape),
        "constant_density": constant_density,
        "ewald_scaling": scaling_mode,
        "case_count": len(rows),
        "cases": rows,
    }


def _write_csv(path: str | Path, rows: list[dict]) -> None:
    if not rows:
        return
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atoms", default="4,8,16")
    parser.add_argument("--evaluations", type=int, default=3)
    parser.add_argument("--cell-length", type=float, default=12.0)
    parser.add_argument("--alpha", type=float, default=0.35)
    parser.add_argument("--real-cutoff", type=float, default=5.0)
    parser.add_argument("--reciprocal-cutoff", type=int, default=4)
    parser.add_argument("--pme-mesh", default="32,32,32")
    parser.add_argument("--constant-density", type=float, default=None)
    parser.add_argument(
        "--ewald-scaling",
        choices=EWALD_SCALING_MODES,
        default="fixed_cutoff",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--csv", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.evaluations <= 0:
        msg = "--evaluations must be positive"
        raise ValueError(msg)
    if args.cell_length <= 0.0:
        msg = "--cell-length must be positive"
        raise ValueError(msg)
    if args.real_cutoff <= 0.0:
        msg = "--real-cutoff must be positive"
        raise ValueError(msg)
    if args.constant_density is not None and (
        not np.isfinite(args.constant_density) or args.constant_density <= 0.0
    ):
        msg = "--constant-density must be finite and positive"
        raise ValueError(msg)

    payload = build_payload(
        atom_counts=_parse_atom_counts(args.atoms),
        evaluations=args.evaluations,
        cell_length=args.cell_length,
        alpha=args.alpha,
        real_cutoff=args.real_cutoff,
        reciprocal_cutoff=args.reciprocal_cutoff,
        pme_mesh_shape=_parse_mesh_shape(args.pme_mesh),
        seed=args.seed,
        constant_density=args.constant_density,
        ewald_scaling=args.ewald_scaling,
    )
    if args.csv is not None:
        _write_csv(args.csv, payload["cases"])
    if args.json:
        print(json.dumps(payload, indent=2))
        return
    print(
        "ewald_reference "
        f"cases={payload['case_count']} "
        f"note={payload['scope_note']}"
    )


if __name__ == "__main__":
    main()
