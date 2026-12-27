"""Non-periodic electrostatic QM/MM force term and its matching classical terms."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic.core import as_mx_array
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.mol_ks_grad import _ks_energy_scale_from_hartree
from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM, _validate_real_numeric_positions

if TYPE_CHECKING:
    from mlx_atomistic.core import Cell
    from mlx_atomistic.forcefields import CoulombPotential, NonbondedPotential

__all__ = ["ElectrostaticQMMMForceTerm", "prepare_cluster_qmmm_classical_terms"]

# Wide enough for the rounded constants of common force fields, and far below any unit error.
_COULOMB_CONSTANT_REL_TOL: float = 1e-3
# The classical terms keep their charges in FP32.
_CHARGE_TOL: float = 1e-6


def _atom_indices(value: object, name: str, atom_count: int) -> np.ndarray:
    """Return validated unique atom indices in the given order."""

    # NumPy turns a list of mixed bools and integers into integers, so look at the entries first.
    if isinstance(value, Sequence) and any(isinstance(v, (bool, np.bool_)) for v in value):
        msg = f"{name} must contain integers, not bools"
        raise ValueError(msg)
    raw = np.asarray(value)
    if raw.ndim != 1 or raw.size == 0 or not np.issubdtype(raw.dtype, np.integer):
        msg = (
            f"{name} must be a nonempty 1D sequence of integers, "
            f"got shape {raw.shape} and dtype {raw.dtype}"
        )
        raise ValueError(msg)
    if int(raw.min()) < 0 or int(raw.max()) >= atom_count:
        msg = f"{name} must lie in [0, atom_count={atom_count}), got {raw.min()} to {raw.max()}"
        raise ValueError(msg)
    if np.unique(raw).size != raw.size:
        msg = f"{name} must not repeat an atom"
        raise ValueError(msg)
    out = np.array(raw, dtype=np.int64)
    out.setflags(write=False)
    return out


class ElectrostaticQMMMForceTerm:
    """`ForceTerm` for a QM molecule embedded in the point charges of an MM cluster.

    Evaluates ``qm_term.energy_forces_with_mm`` at every step with the current MM
    coordinates and returns forces on the QM atoms and on the MM charges. The energy
    contains the internal QM energy and the Coulomb interaction of the MM charges
    with the QM electrons and nuclei. QM-MM Lennard-Jones and all MM-MM
    interactions remain classical. `prepare_cluster_qmmm_classical_terms` derives
    them from a full force field without counting any interaction twice.

    The cluster or droplet is not periodic. The QM region must consist of complete
    molecules, because no link atoms are added. All atoms in neither index set
    receive zero force from this term.

    Combine the terms as ``(qmmm_term, *classical_terms)`` for `minimize_energy`,
    `simulate_nve` or `simulate_nvt`. Forces are exact derivatives of the energy, so
    the net force and torque on the whole cluster vanish within the SCF tolerance.
    """

    uses_neighbor_list = False
    supports_virial = False
    supports_npt = False
    supports_compile = False
    _neighbor_tile_diagnostic_policy = "ignore"

    def __init__(
        self,
        qm_term: Any,
        qm_indices: Sequence[int] | np.ndarray,
        mm_indices: Sequence[int] | np.ndarray,
        mm_charges: Sequence[float] | np.ndarray,
        *,
        atom_count: int,
        name: str = "qmmm",
    ) -> None:
        """Bind a QM term and MM charges to the atoms of a combined system.

        Args:
            qm_term: Term with an ``energy_forces_with_mm`` method, such as
                `QCForceTerm`, `KSForceTerm`, `CISForceTerm` or `TDAForceTerm`. It
                must have no ``point_charges`` of its own. Its ``unit`` and
                ``energy_unit`` are the units of this term, and the coordinates of
                the whole system must use the same length unit.
            qm_indices: Global indices of the QM atoms in the atom order of
                ``qm_term``.
            mm_indices: Global indices of at least one atom or virtual site that
                carries an MM charge. None of them may be a QM atom.
            mm_charges: Charges of ``mm_indices`` in elementary charge units.
            atom_count: Number of particles in the combined system.
            name: Force-term label for diagnostics. Defaults to ``"qmmm"``.

        Raises:
            ValueError: If ``qm_term`` lacks the required interface or already has
                point charges, if an index is a bool, repeated, out of range or in
                both sets, or if counts or charges are invalid.
        """

        if not callable(getattr(qm_term, "energy_forces_with_mm", None)):
            msg = (
                "qm_term must provide energy_forces_with_mm, "
                f"but {type(qm_term).__name__} does not"
            )
            raise ValueError(msg)
        unit = getattr(qm_term, "unit", None)
        if unit not in ("angstrom", "bohr"):
            msg = f"qm_term.unit must be 'angstrom' or 'bohr', got {unit!r}"
            raise ValueError(msg)
        energy_unit, energy_scale = _ks_energy_scale_from_hartree(
            getattr(qm_term, "energy_unit", None)
        )
        if getattr(qm_term, "point_charges", None) is not None:
            msg = (
                "qm_term already has point_charges. They would stay fixed or be ignored while the "
                "MM atoms move. Build qm_term without them and pass every charge as an MM atom"
            )
            raise ValueError(msg)
        if (
            isinstance(atom_count, (bool, np.bool_))
            or not isinstance(atom_count, (int, np.integer))
            or atom_count < 2
        ):
            msg = f"atom_count must be an integer of at least 2, got {atom_count!r}"
            raise ValueError(msg)
        if not isinstance(name, str) or not name.strip():
            msg = f"name must be a nonempty string, got {name!r}"
            raise ValueError(msg)

        n_atoms = int(atom_count)
        qm_idx = _atom_indices(qm_indices, "qm_indices", n_atoms)
        mm_idx = _atom_indices(mm_indices, "mm_indices", n_atoms)
        shared = np.intersect1d(qm_idx, mm_idx)
        if shared.size:
            msg = f"atoms {shared.tolist()} are in both qm_indices and mm_indices"
            raise ValueError(msg)
        n_expected = getattr(qm_term, "n_atoms", None)
        if n_expected is not None and int(n_expected) != qm_idx.size:
            msg = f"qm_term has {n_expected} atoms, but qm_indices has {qm_idx.size}"
            raise ValueError(msg)
        charges = np.array(
            _validate_real_numeric_positions(mm_charges, "mm_charges"), dtype=np.float64
        )
        if charges.shape != mm_idx.shape or not np.all(np.isfinite(charges)):
            msg = f"mm_charges must be finite with shape {mm_idx.shape}, got {charges.shape}"
            raise ValueError(msg)
        charges.setflags(write=False)

        self.name = name.strip()
        self.qm_term = qm_term
        self.qm_indices = qm_idx
        self.mm_indices = mm_idx
        self.mm_charges = charges
        self.atom_count = n_atoms
        self.unit: Literal["angstrom", "bohr"] = unit
        self.energy_unit = energy_unit
        length_scale = BOHR_TO_ANGSTROM if unit == "angstrom" else 1.0
        self._coulomb_constant = energy_scale * length_scale

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Compute the embedded QM energy and the forces on all particles.

        Args:
            positions: Coordinates of shape ``(atom_count, 3)`` in ``self.unit``.
            cell: Must be ``None``. Periodic QM/MM needs an Ewald embedding.
            pairs: Ignored (``uses_neighbor_list = False``).

        Returns:
            Tuple ``(energy, forces)`` in ``self.energy_unit`` and
            ``self.energy_unit / self.unit``. The forces have shape
            ``(atom_count, 3)``. As for `QCForceTerm`, both are float64 on the CPU
            and float32 on another default device, whatever the dtype of
            ``positions``.

        Raises:
            ValueError: If ``cell is not None``, ``positions`` has a wrong shape or a
                non-finite value, an MM charge coincides with a QM nucleus, or
                ``qm_term`` cannot solve the QM state or returns no MM forces.
            RuntimeError: If the response solver of ``qm_term`` does not converge.
        """

        _ = pairs
        if cell is not None:
            msg = (
                "ElectrostaticQMMMForceTerm supports only non-periodic clusters (cell must be "
                "None). Periodic QM/MM needs an Ewald embedding"
            )
            raise ValueError(msg)
        coords = np.asarray(
            _validate_real_numeric_positions(positions, "positions"), dtype=np.float64
        )
        if coords.shape != (self.atom_count, 3) or not np.all(np.isfinite(coords)):
            msg = (
                f"positions must be finite with shape {(self.atom_count, 3)}, got {coords.shape}"
            )
            raise ValueError(msg)

        energy, qm_forces, mm_forces = self.qm_term.energy_forces_with_mm(
            mx.array(coords[self.qm_indices], dtype=mx.float64),
            point_charges=PointChargeField.from_positions(
                coords[self.mm_indices], self.mm_charges, unit=self.unit
            ),
            cell=None,
        )
        if mm_forces is None:
            msg = f"{type(self.qm_term).__name__}.energy_forces_with_mm returned no MM forces"
            raise ValueError(msg)
        forces = np.zeros((self.atom_count, 3), dtype=np.float64)
        forces[self.qm_indices] = np.asarray(qm_forces)
        forces[self.mm_indices] = np.asarray(mm_forces)
        # Total QM energies are so large that float32 would hide the energy change of a step.
        dtype = mx.float64 if mx.default_device() == mx.cpu else mx.float32
        return as_mx_array(np.asarray(energy), dtype=dtype), as_mx_array(forces, dtype=dtype)

    def potential_energy(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> mx.array:
        """Compute the embedded QM energy.

        This costs as much as `energy_forces`, which also advances the state tracking
        of an excited-state ``qm_term``.

        Args:
            positions: Coordinates of shape ``(atom_count, 3)`` in ``self.unit``.
            cell: Must be ``None``.
            pairs: Ignored (``uses_neighbor_list = False``).

        Returns:
            Scalar energy in ``self.energy_unit``.

        Raises:
            ValueError: As for `energy_forces`.
            RuntimeError: As for `energy_forces`.
        """

        return self.energy_forces(positions, cell, pairs)[0]


def _environment_rows(rows: object, is_qm: np.ndarray, label: str) -> np.ndarray:
    """Return the mask of rows without QM atoms, and refuse rows with only some."""

    atoms = np.asarray(rows, dtype=np.int64)
    outside = atoms[(atoms < 0) | (atoms >= is_qm.size)]
    if outside.size:
        msg = f"{label} refers to atom {outside[0]}, but the system has {is_qm.size} atoms"
        raise ValueError(msg)
    n_qm = np.count_nonzero(is_qm[atoms], axis=1)
    mixed = (n_qm > 0) & (n_qm < atoms.shape[1])
    if np.any(mixed):
        msg = (
            f"{label} joins QM and MM atoms {atoms[mixed][0].tolist()}. The QM region must consist "
            "of complete molecules, because this term adds no link atoms"
        )
        raise ValueError(msg)
    return n_qm == 0


def _environment_charges(
    qmmm_term: ElectrostaticQMMMForceTerm,
    term: NonbondedPotential | CoulombPotential,
    is_qm: np.ndarray,
) -> np.ndarray:
    """Return the classical charges with zeros on the QM atoms after checking the others."""

    charges = np.array(term.charges, dtype=np.float64)
    if charges.shape != is_qm.shape:
        msg = f"{term.name} has {charges.size} charges, but the system has {is_qm.size} atoms"
        raise ValueError(msg)
    expected = qmmm_term._coulomb_constant
    if abs(float(term.coulomb_constant) - expected) > _COULOMB_CONSTANT_REL_TOL * expected:
        msg = (
            f"{term.name}.coulomb_constant is {term.coulomb_constant:g}, but the units of the QM "
            f"term ({qmmm_term.energy_unit}, {qmmm_term.unit}) need {expected:.6g}"
        )
        raise ValueError(msg)
    environment = np.zeros_like(charges)
    environment[qmmm_term.mm_indices] = qmmm_term.mm_charges
    wrong = np.flatnonzero((np.abs(charges - environment) > _CHARGE_TOL) & ~is_qm)
    if wrong.size:
        atom = int(wrong[0])
        msg = (
            f"{term.name} gives atom {atom} the charge {charges[atom]:g}, but the QM region sees "
            f"{environment[atom]:g}. List every charged environment atom in mm_indices with the "
            "charge of the force field"
        )
        raise ValueError(msg)
    charges[is_qm] = 0.0
    if term.topology is not None:
        if term.topology.n_atoms != is_qm.size:
            msg = (
                f"{term.name}.topology has {term.topology.n_atoms} atoms, but the system has "
                f"{is_qm.size}"
            )
            raise ValueError(msg)
        for label in ("bonds", "exclusions", "one_four_pairs"):
            _environment_rows(
                getattr(term.topology, label), is_qm, f"{term.name}.topology.{label}"
            )
    return charges


def _environment_nonbonded(
    qmmm_term: ElectrostaticQMMMForceTerm, term: NonbondedPotential, is_qm: np.ndarray
) -> NonbondedPotential:
    if term.electrostatics != "cutoff":
        msg = (
            f"{term.name}.electrostatics is {term.electrostatics!r}, but a non-periodic cluster "
            "needs 'cutoff' (with cutoff=None for no truncation)"
        )
        raise ValueError(msg)
    if term.has_soft_core:
        msg = (
            f"{term.name} scales interactions with lambda, but the QM-MM electrostatics cannot "
            "follow. Use lambda_lj=1 and lambda_electrostatics=1"
        )
        raise ValueError(msg)
    charges = _environment_charges(qmmm_term, term, is_qm)
    pairs = np.asarray(term.exception_pairs, dtype=np.int32)
    keep = _environment_rows(pairs, is_qm, f"{term.name}.exception_pairs")
    qm = np.sort(qmmm_term.qm_indices)
    left, right = np.triu_indices(qm.size, k=1)
    # An exception replaces a pair completely, so one without parameters removes it.
    qm_pairs = np.stack((qm[left], qm[right]), axis=1).astype(np.int32)
    zeros = np.zeros(qm_pairs.shape[0], dtype=np.float32)

    def with_zeros(values: object) -> np.ndarray:
        return np.concatenate((np.asarray(values, dtype=np.float32)[keep], zeros))

    return replace(
        term,
        charges=charges,
        exception_pairs=np.concatenate((pairs[keep], qm_pairs)),
        exception_charge_products=with_zeros(term.exception_charge_products),
        exception_sigma=with_zeros(term.exception_sigma),
        exception_epsilon=with_zeros(term.exception_epsilon),
    )


def prepare_cluster_qmmm_classical_terms(
    qmmm_term: ElectrostaticQMMMForceTerm,
    force_terms: Sequence[Any],
) -> tuple[Any, ...]:
    """Return the classical terms that complete an electrostatic QM/MM energy.

    Starts from a force field for the whole cluster and removes what
    ``qmmm_term`` already contains:

    - Bonds, angles and dihedrals within the QM region are dropped.
    - Every QM-QM pair is excluded from the nonbonded term.
    - Classical charges of the QM atoms become zero, which removes the QM-MM
      Coulomb interaction.

    QM-MM Lennard-Jones and all MM-MM terms stay unchanged. Evaluate the result
    together with the QM/MM term as ``(qmmm_term, *classical_terms)``.

    Args:
        qmmm_term: QM/MM term of the same system.
        force_terms: Classical terms in the units of ``qmmm_term``. Supported types
            are `HarmonicBondPotential`, `HarmonicAnglePotential`,
            `PeriodicDihedralPotential`, `ImproperDihedralPotential`,
            `RBDihedralPotential`, `CoulombPotential` and `NonbondedPotential` with
            ``electrostatics="cutoff"``. Add restraints and biases to the result
            yourself.

    Returns:
        New terms in the given order. A bonded term without MM rows is left out.
        The input terms do not change.

    Raises:
        ValueError: If a term has another type, joins QM and MM atoms, has another
            atom count or unit system, uses soft-core scaling, or gives an
            environment atom a charge that differs from the one in ``qmmm_term``.
    """

    from mlx_atomistic.forcefields import (
        CoulombPotential,
        HarmonicAnglePotential,
        HarmonicBondPotential,
        ImproperDihedralPotential,
        NonbondedPotential,
        PeriodicDihedralPotential,
        RBDihedralPotential,
    )

    bonded = {
        HarmonicBondPotential: ("bonds", "k", "length"),
        HarmonicAnglePotential: ("angles", "k", "angle"),
        PeriodicDihedralPotential: ("dihedrals", "k", "periodicity", "phase"),
        ImproperDihedralPotential: ("dihedrals", "k", "periodicity", "phase"),
        RBDihedralPotential: ("dihedrals", "c0", "c1", "c2", "c3", "c4", "c5"),
    }
    if not isinstance(qmmm_term, ElectrostaticQMMMForceTerm):
        msg = f"qmmm_term must be an ElectrostaticQMMMForceTerm, got {type(qmmm_term).__name__}"
        raise ValueError(msg)
    if not isinstance(force_terms, (list, tuple)):
        msg = f"force_terms must be a list or tuple, got {type(force_terms).__name__}"
        raise ValueError(msg)

    is_qm = np.zeros(qmmm_term.atom_count, dtype=bool)
    is_qm[qmmm_term.qm_indices] = True
    out: list[Any] = []
    for term in force_terms:
        kind = type(term)
        if kind in bonded:
            fields = bonded[kind]
            keep = _environment_rows(getattr(term, fields[0]), is_qm, f"{term.name}.{fields[0]}")
            if np.any(keep):
                rows = {field: np.asarray(getattr(term, field))[keep] for field in fields}
                out.append(replace(term, **rows))
        elif kind is NonbondedPotential:
            out.append(_environment_nonbonded(qmmm_term, term, is_qm))
        elif kind is CoulombPotential:
            out.append(replace(term, charges=_environment_charges(qmmm_term, term, is_qm)))
        else:
            msg = (
                f"cannot remove the QM part of a {kind.__name__}. Pass only the supported "
                "force-field terms, and add restraints or biases to the result"
            )
            raise ValueError(msg)
    return tuple(out)
