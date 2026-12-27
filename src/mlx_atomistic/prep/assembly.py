"""PDB REMARK 350 biological-assembly parser and rigid-transform expander."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.prep._parsing import parse_pdb_int_hybrid36

__all__ = [
    "AssemblyAtom",
    "AssemblyResidueKey",
    "BiologicalAssembly",
    "BiologicalAssemblySpec",
    "BiomtOperator",
    "expand_biological_assembly",
    "expand_biological_assembly_from_file",
    "expand_biological_assembly_from_text",
    "parse_remark_350",
]

# Tolerance for crystallographic BIOMT 3x3 proper orthogonality checks.
# Standard 6-decimal PDB matrices (such as 0.866025) have rounding error near 1e-6,
# and 5-decimal matrices stay below 1e-4 while scaled, sheared, singular, and
# improper reflection matrices fail cleanly.
_BIOMT_ORTHO_ATOL = 1e-4
_BIOMT_TAG_RE = re.compile(r"BIOMT\d+")
_CHAIN_DELIM_RE = re.compile(r"[,;]")

_VALID_RECORD_TYPES = frozenset({"ATOM", "HETATM"})

_PDB_RECORD_PREFIXES = (
    "ATOM  ",
    "HETATM",
    "REMARK",
    "HEADER",
    "TITLE ",
    "COMPND",
    "MODEL ",
    "ENDMDL",
    "END ",
)

# Unambiguous two-letter heterogen elements for fallback inference when columns 77-78
# are blank. Symbols that collide with common protein/ligand atom names (such as CA,
# CD, CE, HG, HE, ND, NE, NH, OD, OE) are handled only when left-aligned or matching
# the residue name.
_UNAMBIGUOUS_HETATM_TWO_LETTER_ELEMENTS = frozenset(
    {
        "AG",
        "AL",
        "AU",
        "BA",
        "BR",
        "CL",
        "CU",
        "FE",
        "LI",
        "MG",
        "MN",
        "NA",
        "NI",
        "PB",
        "PT",
        "SE",
        "SI",
        "SR",
        "ZN",
    }
)

_AMBIGUOUS_ION_TWO_LETTER_ELEMENTS = frozenset(
    {
        "CA",
        "CD",
        "CO",
        "CS",
        "HG",
        "RB",
    }
)


class AssemblyResidueKey(NamedTuple):
    """Canonical residue identifier inside an expanded biological assembly.

    Because this is a `NamedTuple`, it is hashable, sortable, usable directly
    as a group identifier in `mlx_atomistic.coordination.nearest_group_contacts`,
    and compares equal to the 5-tuple
    ``(operator_index, chain_id, residue_name, residue_number, insertion_code)``.

    Attributes:
        operator_index: One-based BIOMT operator number from REMARK 350.
        chain_id: Stripped PDB chain identifier.
        residue_name: Stripped residue name.
        residue_number: Residue sequence number.
        insertion_code: Stripped insertion code, or an empty string when blank.
    """

    operator_index: int
    chain_id: str
    residue_name: str
    residue_number: int
    insertion_code: str


def _validate_int_scalar(value: Any, *, name: str, minimum: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {result}")
    return result


def _validate_real_array(
    value: Any,
    *,
    name: str,
    shape: tuple[int, ...],
    reuse_immutable_float64: bool = False,
) -> np.ndarray:
    if (
        reuse_immutable_float64
        and isinstance(value, np.ndarray)
        and value.dtype == np.float64
        and value.base is None
        and not value.flags.writeable
    ):
        arr = value
    else:
        raw = np.asarray(value)
        if raw.dtype == np.bool_ or raw.dtype.kind not in "iuf":
            raise TypeError(f"{name} must contain real numbers")
        arr = np.array(raw, dtype=np.float64, copy=True)
    if arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain finite values")
    return arr


@dataclass(frozen=True)
class BiomtOperator:
    """One rigid-body BIOMT transformation from a PDB REMARK 350 block.

    Applies ``x' = x @ rotation.T + translation`` in Angstrom to coordinates of
    atoms belonging to ``chains``.

    Attributes:
        operator_index: One-based integer operator number from BIOMT1/2/3.
        chains: Ordered tuple of unique chain identifiers this operator targets.
        rotation: Read-only float64 ``(3, 3)`` proper orthogonal rotation matrix
            satisfying ``R @ R.T ~= I`` and ``det(R) ~= +1``.
        translation: Read-only float64 ``(3,)`` translation vector in Angstrom.
    """

    operator_index: int
    chains: tuple[str, ...]
    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self) -> None:
        op_index = _validate_int_scalar(self.operator_index, name="operator_index", minimum=1)
        if isinstance(self.chains, (str, bytes, bytearray)) or not isinstance(
            self.chains, Sequence
        ):
            raise TypeError("chains must be a sequence of chain identifier strings")
        normalized_chains: list[str] = []
        seen_chains: set[str] = set()
        for entry in self.chains:
            if not isinstance(entry, str):
                raise TypeError("chains entries must be strings")
            chain = entry.strip()
            if not chain:
                raise ValueError("chains entries must be non-empty strings")
            if chain in seen_chains:
                raise ValueError(f"duplicate chain identifier {chain!r} in BiomtOperator")
            seen_chains.add(chain)
            normalized_chains.append(chain)
        if not normalized_chains:
            raise ValueError("BiomtOperator must apply to at least one chain")

        rot = _validate_real_array(self.rotation, name="rotation", shape=(3, 3))
        gram = rot @ rot.T
        ortho_err = float(np.max(np.abs(gram - np.eye(3, dtype=np.float64))))
        det = float(np.linalg.det(rot))
        if ortho_err > _BIOMT_ORTHO_ATOL:
            raise ValueError(
                f"BIOMT operator {op_index} rotation matrix is not orthogonal "
                f"(max |R @ R.T - I| = {ortho_err:.3e} > {_BIOMT_ORTHO_ATOL:g})"
            )
        if det < 0.0:
            raise ValueError(
                f"BIOMT operator {op_index} rotation matrix is an improper reflection "
                f"(det = {det:.6f}), expected a proper rotation with det ~= +1"
            )
        if abs(det - 1.0) > _BIOMT_ORTHO_ATOL:
            raise ValueError(
                f"BIOMT operator {op_index} rotation matrix does not have unit determinant "
                f"(det = {det:.6f})"
            )

        trans = _validate_real_array(self.translation, name="translation", shape=(3,))
        rot.setflags(write=False)
        trans.setflags(write=False)

        object.__setattr__(self, "operator_index", op_index)
        object.__setattr__(self, "chains", tuple(normalized_chains))
        object.__setattr__(self, "rotation", rot)
        object.__setattr__(self, "translation", trans)

    def apply(self, coordinates: Any) -> np.ndarray:
        """Apply this rigid transform to ``(n_atoms, 3)`` coordinates in float64.

        Args:
            coordinates: Input Cartesian coordinates with shape ``(n_atoms, 3)``
                in Angstrom.

        Returns:
            Transformed float64 coordinate array with shape ``(n_atoms, 3)``.

        Raises:
            TypeError: If ``coordinates`` does not contain real numbers.
            ValueError: If ``coordinates`` does not have shape ``(n_atoms, 3)``
                or contains non-finite entries.
        """

        raw = np.asarray(coordinates)
        if raw.dtype == np.bool_ or raw.dtype.kind not in "iuf":
            raise TypeError("coordinates must contain real numbers")
        coords = np.asarray(raw, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError(f"coordinates must have shape (n_atoms, 3), got {coords.shape}")
        if not np.isfinite(coords).all():
            raise ValueError("coordinates must contain finite values")
        return coords @ self.rotation.T + self.translation

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BiomtOperator):
            return NotImplemented
        return (
            self.operator_index == other.operator_index
            and self.chains == other.chains
            and bool(np.array_equal(self.rotation, other.rotation))
            and bool(np.array_equal(self.translation, other.translation))
        )


@dataclass(frozen=True)
class BiologicalAssemblySpec:
    """Parsed REMARK 350 specification for one BIOMOLECULE entry.

    Attributes:
        biomolecule_id: Stripped biomolecule identifier (for example ``"1"``).
        operators: Ordered tuple of `BiomtOperator` rigid transforms making up
            this biological assembly.
    """

    biomolecule_id: str
    operators: tuple[BiomtOperator, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.biomolecule_id, str):
            raise TypeError("biomolecule_id must be a string")
        biomol_id = self.biomolecule_id.strip()
        if not biomol_id:
            raise ValueError("biomolecule_id must be non-empty")
        if isinstance(self.operators, (str, bytes, bytearray)) or not isinstance(
            self.operators, Sequence
        ):
            raise TypeError("operators must be a sequence of BiomtOperator instances")
        ops = tuple(self.operators)
        if not ops:
            raise ValueError("BiologicalAssemblySpec must contain at least one operator")
        for op in ops:
            if not isinstance(op, BiomtOperator):
                raise TypeError("operators entries must be BiomtOperator instances")
        object.__setattr__(self, "biomolecule_id", biomol_id)
        object.__setattr__(self, "operators", ops)


@dataclass(frozen=True, slots=True)
class AssemblyAtom:
    """Metadata for a single atom inside an expanded biological assembly.

    Attributes:
        operator_index: One-based BIOMT operator number that generated this atom.
        serial: Original PDB atom serial number.
        record_type: PDB record type, either ``"ATOM"`` or ``"HETATM"``.
        atom_name: Stripped PDB atom name.
        altloc: Stripped alternate location indicator, or ``""`` when blank.
        residue_name: Stripped residue name.
        chain_id: Stripped chain identifier.
        residue_number: Residue sequence number.
        insertion_code: Stripped insertion code, or ``""`` when blank.
        element: Uppercased stripped element symbol.
        is_hydrogen: ``True`` when ``element`` is ``"H"`` or ``"D"``.
    """

    operator_index: int
    serial: int
    record_type: str
    atom_name: str
    altloc: str
    residue_name: str
    chain_id: str
    residue_number: int
    insertion_code: str
    element: str
    is_hydrogen: bool

    def __post_init__(self) -> None:
        if isinstance(self.operator_index, (bool, np.bool_)) or not isinstance(
            self.operator_index, (int, np.integer)
        ):
            raise TypeError("operator_index must be an integer")
        if self.operator_index < 1:
            raise ValueError(f"operator_index must be at least 1, got {self.operator_index}")
        if self.record_type not in _VALID_RECORD_TYPES:
            raise ValueError(
                f"record_type must be 'ATOM' or 'HETATM', got {self.record_type!r}"
            )

    @property
    def residue_key(self) -> AssemblyResidueKey:
        """Return the canonical `AssemblyResidueKey` for this atom."""

        return AssemblyResidueKey(
            self.operator_index,
            self.chain_id,
            self.residue_name,
            self.residue_number,
            self.insertion_code,
        )


def _normalize_string_filter(
    values: Collection[str] | None,
    *,
    name: str,
    uppercase: bool = False,
) -> frozenset[str] | None:
    if values is None:
        return None
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Collection):
        raise TypeError(f"{name} must be a collection of strings, not a bare string")
    normalized: set[str] = set()
    for item in values:
        if not isinstance(item, str):
            raise TypeError(f"{name} entries must be strings")
        token = item.strip()
        if uppercase:
            token = token.upper()
        normalized.add(token)
    return frozenset(normalized)


def _normalize_int_filter(
    values: Collection[int] | np.ndarray | None,
    *,
    name: str,
) -> frozenset[int] | None:
    if values is None:
        return None
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"{name} array must be 1D, got shape {values.shape}")
        if values.dtype == np.bool_ or not np.issubdtype(values.dtype, np.integer):
            raise TypeError(f"{name} must contain integers")
        return frozenset(int(item) for item in values.tolist())
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Collection):
        raise TypeError(f"{name} must be a collection of integers")
    normalized: set[int] = set()
    for item in values:
        normalized.add(_validate_int_scalar(item, name=f"{name} entries"))
    return frozenset(normalized)


@dataclass(frozen=True)
class BiologicalAssembly:
    """Expanded biological assembly coordinates and atom metadata.

    Attributes:
        biomolecule_id: Stripped biomolecule identifier from REMARK 350.
        operators: Ordered tuple of `BiomtOperator` transforms applied during
            expansion.
        atoms: Tuple of `AssemblyAtom` records in expanded order.
        coordinates: Read-only float64 Cartesian coordinates in Angstrom with
            shape ``(len(atoms), 3)``.
        residue_keys: Tuple of `AssemblyResidueKey` entries aligned with
            ``atoms`` so ``residue_keys[i] == atoms[i].residue_key``.
    """

    biomolecule_id: str
    operators: tuple[BiomtOperator, ...]
    atoms: tuple[AssemblyAtom, ...]
    coordinates: np.ndarray
    residue_keys: tuple[AssemblyResidueKey, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.biomolecule_id, str):
            raise TypeError("biomolecule_id must be a string")
        biomol_id = self.biomolecule_id.strip()
        if not biomol_id:
            raise ValueError("biomolecule_id must be non-empty")
        if isinstance(self.operators, (str, bytes, bytearray)) or not isinstance(
            self.operators, Sequence
        ):
            raise TypeError("operators must be a sequence of BiomtOperator instances")
        if isinstance(self.atoms, (str, bytes, bytearray)) or not isinstance(
            self.atoms, Sequence
        ):
            raise TypeError("atoms must be a sequence of AssemblyAtom instances")
        if isinstance(self.residue_keys, (str, bytes, bytearray)) or not isinstance(
            self.residue_keys, Sequence
        ):
            raise TypeError("residue_keys must be a sequence of AssemblyResidueKey instances")
        operators = tuple(self.operators)
        atoms = tuple(self.atoms)
        residue_keys = tuple(self.residue_keys)
        if any(not isinstance(op, BiomtOperator) for op in operators):
            raise TypeError("operators entries must be BiomtOperator instances")
        if any(not isinstance(atom, AssemblyAtom) for atom in atoms):
            raise TypeError("atoms entries must be AssemblyAtom instances")
        if any(not isinstance(key, AssemblyResidueKey) for key in residue_keys):
            raise TypeError("residue_keys entries must be AssemblyResidueKey instances")
        n_atoms = len(atoms)
        if len(residue_keys) != n_atoms:
            raise ValueError(
                f"residue_keys length {len(residue_keys)} does not match "
                f"atoms length {n_atoms}"
            )
        coords = _validate_real_array(
            self.coordinates,
            name="coordinates",
            shape=(n_atoms, 3),
            reuse_immutable_float64=True,
        )
        if coords.flags.writeable:
            coords.setflags(write=False)
        object.__setattr__(self, "biomolecule_id", biomol_id)
        object.__setattr__(self, "operators", operators)
        object.__setattr__(self, "atoms", atoms)
        object.__setattr__(self, "coordinates", coords)
        object.__setattr__(self, "residue_keys", residue_keys)

    def select_indices(
        self,
        *,
        record_types: Collection[str] | None = None,
        heavy_only: bool = False,
        operator_indices: Collection[int] | np.ndarray | None = None,
        chains: Collection[str] | None = None,
        residue_names: Collection[str] | None = None,
        residue_numbers: Collection[int] | np.ndarray | None = None,
        atom_names: Collection[str] | None = None,
    ) -> np.ndarray:
        """Select 1D int64 atom indices matching all specified filters.

        All provided criteria are combined with logical AND. Passing ``None``
        leaves a criterion unconstrained.

        Args:
            record_types: Optional collection of record types (``"ATOM"`` and
                or ``"HETATM"``).
            heavy_only: When ``True``, exclude hydrogen and deuterium atoms.
            operator_indices: Optional collection of 1-based BIOMT operator
                numbers to keep.
            chains: Optional collection of chain identifiers to keep.
            residue_names: Optional collection of stripped residue names to keep.
            residue_numbers: Optional collection of residue sequence numbers to
                keep.
            atom_names: Optional collection of stripped atom names to keep.

        Returns:
            One-dimensional ``int64`` NumPy array of matching indices into
            ``self.atoms`` and ``self.coordinates``.

        Raises:
            TypeError: If any filter has an invalid container or element type.
            ValueError: If ``record_types`` contains an unknown record type or
                an integer array filter is not one-dimensional.
        """

        if not isinstance(heavy_only, bool):
            raise TypeError("heavy_only must be a bool")

        allowed_records = _normalize_string_filter(
            record_types,
            name="record_types",
            uppercase=True,
        )
        if allowed_records is not None:
            unknown = sorted(allowed_records - _VALID_RECORD_TYPES)
            if unknown:
                raise ValueError(
                    f"unsupported record_types {unknown!r}, expected 'ATOM' or 'HETATM'"
                )

        allowed_ops = _normalize_int_filter(operator_indices, name="operator_indices")
        allowed_chains = _normalize_string_filter(chains, name="chains")
        allowed_resnames = _normalize_string_filter(residue_names, name="residue_names")
        allowed_resnums = _normalize_int_filter(residue_numbers, name="residue_numbers")
        allowed_atom_names = _normalize_string_filter(atom_names, name="atom_names")

        if (
            allowed_records is None
            and not heavy_only
            and allowed_ops is None
            and allowed_chains is None
            and allowed_resnames is None
            and allowed_resnums is None
            and allowed_atom_names is None
        ):
            return np.arange(len(self.atoms), dtype=np.int64)

        selected: list[int] = []
        for idx, atom in enumerate(self.atoms):
            if heavy_only and atom.is_hydrogen:
                continue
            if allowed_records is not None and atom.record_type not in allowed_records:
                continue
            if allowed_ops is not None and atom.operator_index not in allowed_ops:
                continue
            if allowed_chains is not None and atom.chain_id not in allowed_chains:
                continue
            if allowed_resnames is not None and atom.residue_name not in allowed_resnames:
                continue
            if allowed_resnums is not None and atom.residue_number not in allowed_resnums:
                continue
            if allowed_atom_names is not None and atom.atom_name not in allowed_atom_names:
                continue
            selected.append(idx)
        return np.asarray(selected, dtype=np.int64)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BiologicalAssembly):
            return NotImplemented
        return (
            self.biomolecule_id == other.biomolecule_id
            and self.operators == other.operators
            and self.atoms == other.atoms
            and self.residue_keys == other.residue_keys
            and bool(np.array_equal(self.coordinates, other.coordinates))
        )


def _parse_chain_list(raw_chains: str, *, line_number: int) -> list[str]:
    text = raw_chains.strip()
    if text and text[-1] in (",", ";"):
        text = text[:-1].rstrip()
    if not text:
        raise ValueError(f"REMARK 350 line {line_number} specifies no chain identifiers")
    chains: list[str] = []
    for raw_part in _CHAIN_DELIM_RE.split(text):
        chain = raw_part.strip()
        if not chain:
            raise ValueError(
                f"REMARK 350 line {line_number} contains an empty chain entry in {raw_chains!r}"
            )
        if any(ch.isspace() for ch in chain):
            raise ValueError(
                f"REMARK 350 line {line_number} chain entry {chain!r} must be "
                "separated by commas or semicolons"
            )
        chains.append(chain)
    return chains


def _parse_biomt_line(
    raw_line: str,
    body: str,
    *,
    line_number: int,
) -> tuple[int, int, tuple[float, float, float], float]:
    tokens = body.split()
    tag = tokens[0]
    if tag not in {"BIOMT1", "BIOMT2", "BIOMT3"}:
        raise ValueError(f"REMARK 350 line {line_number} has unrecognized BIOMT tag {tag!r}")
    row_num = int(tag[5])

    if len(tokens) == 6:
        op_token = tokens[1]
        num_tokens = tokens[2:6]
    elif len(tokens) < 6 and len(raw_line) >= 54:
        # Fallback to strict PDB v3.30 columns when full-width translations touch
        # the preceding rotation entry.
        trailing = raw_line[68:].strip() if len(raw_line) > 68 else ""
        if trailing:
            raise ValueError(
                f"REMARK 350 line {line_number} has unexpected trailing text {trailing!r}"
            )
        op_token = raw_line[19:23].strip()
        num_tokens = [
            raw_line[23:33].strip(),
            raw_line[33:43].strip(),
            raw_line[43:53].strip(),
            raw_line[53:68].strip(),
        ]
        if not op_token or any(not tok or any(ch.isspace() for ch in tok) for tok in num_tokens):
            raise ValueError(
                f"REMARK 350 line {line_number} has malformed fixed-width {tag} fields"
            )
    else:
        raise ValueError(
            f"REMARK 350 line {line_number} expected 6 tokens for {tag}, got {len(tokens)}"
        )

    try:
        op_index = int(op_token)
    except ValueError as exc:
        raise ValueError(
            f"REMARK 350 line {line_number} has non-integer {tag} operator index {op_token!r}"
        ) from exc
    if op_index < 1:
        raise ValueError(
            f"REMARK 350 line {line_number} has non-positive {tag} operator index {op_index}"
        )

    parsed_floats: list[float] = []
    for tok in num_tokens:
        try:
            val = float(tok)
        except ValueError as exc:
            raise ValueError(
                f"REMARK 350 line {line_number} has non-numeric value {tok!r} in {tag}"
            ) from exc
        if not math.isfinite(val):
            raise ValueError(
                f"REMARK 350 line {line_number} has non-finite value {tok!r} in {tag}"
            )
        parsed_floats.append(val)

    rot_row = (parsed_floats[0], parsed_floats[1], parsed_floats[2])
    return row_num, op_index, rot_row, parsed_floats[3]


def parse_remark_350(pdb_text: str) -> tuple[BiologicalAssemblySpec, ...]:
    """Parse all REMARK 350 biological assembly specifications from PDB text.

    Supports multiple ``BIOMOLECULE`` entries, multiple
    ``APPLY THE FOLLOWING TO CHAINS:`` blocks within a biomolecule, and
    ``AND CHAINS:`` continuation lines.

    Args:
        pdb_text: Raw PDB file contents as text.

    Returns:
        Tuple of `BiologicalAssemblySpec` objects in document order. Returns an
        empty tuple when the text contains no ``BIOMOLECULE`` entries in
        ``REMARK 350``.

    Raises:
        TypeError: If ``pdb_text`` is not a string.
        ValueError: If a ``REMARK 350`` block is malformed, incomplete, has
            mismatched or duplicate ``BIOMT`` rows or operators, contains
            non-numeric or non-finite values, or defines a non-orthogonal,
            singular, scaled, or improper rotation matrix.
    """

    if not isinstance(pdb_text, str):
        raise TypeError("pdb_text must be a string")

    specs: list[BiologicalAssemblySpec] = []
    seen_biomols: set[str] = set()

    current_biomol_id: str | None = None
    current_operators: list[BiomtOperator] = []
    current_chains: list[str] | None = None
    block_has_operators = False
    block_seen_ops: set[int] = set()
    biomol_seen_op_chains: set[tuple[int, str]] = set()
    accepting_and_chains = False
    pending_op_index: int | None = None
    pending_rows: dict[int, tuple[tuple[float, float, float], float]] = {}

    def _require_no_incomplete_triplet(context: str) -> None:
        if pending_op_index is not None:
            missing = [f"BIOMT{row}" for row in (1, 2, 3) if row not in pending_rows]
            raise ValueError(
                f"incomplete BIOMT triplet for operator {pending_op_index} "
                f"(missing {', '.join(missing)}) {context}"
            )

    def _finish_chain_block(context: str) -> None:
        nonlocal current_chains, block_has_operators, accepting_and_chains
        _require_no_incomplete_triplet(context)
        if current_chains is not None and not block_has_operators:
            raise ValueError(
                f"REMARK 350 BIOMOLECULE {current_biomol_id!r} has an "
                f"APPLY THE FOLLOWING TO CHAINS block with no BIOMT operators ({context})"
            )
        current_chains = None
        block_has_operators = False
        block_seen_ops.clear()
        accepting_and_chains = False

    def _finish_biomolecule(context: str) -> None:
        nonlocal current_biomol_id
        if current_biomol_id is None:
            return
        _finish_chain_block(context)
        if not current_operators:
            raise ValueError(
                f"REMARK 350 BIOMOLECULE {current_biomol_id!r} defines no BIOMT operators"
            )
        specs.append(
            BiologicalAssemblySpec(
                biomolecule_id=current_biomol_id,
                operators=tuple(current_operators),
            )
        )
        current_biomol_id = None
        current_operators.clear()
        biomol_seen_op_chains.clear()

    for line_number, raw_line in enumerate(pdb_text.splitlines(), start=1):
        if not raw_line.startswith("REMARK 350"):
            continue
        if len(raw_line) > 10 and not raw_line[10].isspace():
            continue
        body = raw_line[10:].strip()
        if not body:
            continue

        if body.startswith("BIOMOLECULE:"):
            _finish_biomolecule(f"before line {line_number}")
            biomol_id = body.split(":", 1)[1].strip()
            if not biomol_id:
                raise ValueError(f"REMARK 350 line {line_number} is missing a BIOMOLECULE id")
            if biomol_id in seen_biomols:
                raise ValueError(
                    f"REMARK 350 line {line_number} duplicates BIOMOLECULE {biomol_id!r}"
                )
            seen_biomols.add(biomol_id)
            current_biomol_id = biomol_id
            continue

        if body.startswith("APPLY THE FOLLOWING TO CHAINS:"):
            if current_biomol_id is None:
                raise ValueError(
                    f"REMARK 350 line {line_number} has APPLY THE FOLLOWING TO CHAINS "
                    "outside a BIOMOLECULE block"
                )
            _finish_chain_block(f"before line {line_number}")
            parsed_chains = _parse_chain_list(body.split(":", 1)[1], line_number=line_number)
            if len(set(parsed_chains)) != len(parsed_chains):
                raise ValueError(
                    f"REMARK 350 line {line_number} lists duplicate chains in {parsed_chains!r}"
                )
            current_chains = parsed_chains
            accepting_and_chains = True
            continue

        if body.startswith("AND CHAINS:"):
            if current_biomol_id is None or current_chains is None or not accepting_and_chains:
                raise ValueError(
                    f"REMARK 350 line {line_number} has AND CHAINS without an active "
                    "APPLY THE FOLLOWING TO CHAINS header"
                )
            extra_chains = _parse_chain_list(body.split(":", 1)[1], line_number=line_number)
            existing = set(current_chains)
            for chain in extra_chains:
                if chain in existing:
                    raise ValueError(
                        f"REMARK 350 line {line_number} duplicates chain {chain!r} in AND CHAINS"
                    )
                existing.add(chain)
                current_chains.append(chain)
            continue

        first_token = body.split()[0]
        if _BIOMT_TAG_RE.fullmatch(first_token):
            if current_biomol_id is None:
                raise ValueError(
                    f"REMARK 350 line {line_number} has {first_token} outside a BIOMOLECULE block"
                )
            if current_chains is None:
                raise ValueError(
                    f"REMARK 350 line {line_number} has {first_token} without a preceding "
                    "APPLY THE FOLLOWING TO CHAINS block"
                )
            accepting_and_chains = False
            row_num, op_index, rot_row, trans_val = _parse_biomt_line(
                raw_line,
                body,
                line_number=line_number,
            )

            if pending_op_index is None:
                if op_index in block_seen_ops:
                    raise ValueError(
                        f"REMARK 350 line {line_number} duplicates BIOMT operator {op_index} "
                        "within the same chain block"
                    )
                pending_op_index = op_index
                pending_rows = {row_num: (rot_row, trans_val)}
            else:
                if op_index != pending_op_index:
                    if row_num == 1:
                        _require_no_incomplete_triplet(f"before operator {op_index}")
                    raise ValueError(
                        f"REMARK 350 line {line_number} has mismatched operator index in "
                        f"BIOMT{row_num}: expected {pending_op_index}, got {op_index}"
                    )
                if row_num in pending_rows:
                    raise ValueError(
                        f"REMARK 350 line {line_number} duplicates BIOMT{row_num} "
                        f"for operator {op_index}"
                    )
                pending_rows[row_num] = (rot_row, trans_val)

            if len(pending_rows) == 3:
                rotation = np.asarray(
                    [pending_rows[1][0], pending_rows[2][0], pending_rows[3][0]],
                    dtype=np.float64,
                )
                translation = np.asarray(
                    [pending_rows[1][1], pending_rows[2][1], pending_rows[3][1]],
                    dtype=np.float64,
                )
                for chain in current_chains:
                    if (op_index, chain) in biomol_seen_op_chains:
                        raise ValueError(
                            f"REMARK 350 BIOMOLECULE {current_biomol_id!r} applies operator "
                            f"{op_index} to chain {chain!r} more than once"
                        )
                operator = BiomtOperator(
                    operator_index=op_index,
                    chains=tuple(current_chains),
                    rotation=rotation,
                    translation=translation,
                )
                current_operators.append(operator)
                block_seen_ops.add(op_index)
                for chain in current_chains:
                    biomol_seen_op_chains.add((op_index, chain))
                block_has_operators = True
                pending_op_index = None
                pending_rows = {}

    _finish_biomolecule("at end of PDB text")
    return tuple(specs)


def _infer_element(
    raw_element: str,
    raw_atom_name: str,
    *,
    record_type: str,
    residue_name: str,
) -> str:
    elem = raw_element.strip().upper()
    if elem and elem.isalpha():
        return elem

    stripped = raw_atom_name.strip().upper()
    alpha_lead = stripped.lstrip("0123456789")
    if not alpha_lead:
        return ""

    if record_type == "ATOM":
        if residue_name.upper() == "MSE" and alpha_lead.startswith("SE"):
            return "SE"
        return alpha_lead[0]

    # HETATM fallback inference when columns 77-78 are blank.
    if len(alpha_lead) >= 2:
        pair = alpha_lead[:2]
        if pair in _UNAMBIGUOUS_HETATM_TWO_LETTER_ELEMENTS:
            return pair
        if pair in _AMBIGUOUS_ION_TWO_LETTER_ELEMENTS:
            if residue_name.upper() == pair:
                return pair
            if (
                len(raw_atom_name) >= 2
                and raw_atom_name[0] != " "
                and not raw_atom_name[0].isdigit()
                and stripped == pair
            ):
                return pair
    return alpha_lead[0]


def _normalize_biomolecule_id(biomolecule_id: str | int) -> str:
    if isinstance(biomolecule_id, (bool, np.bool_)):
        raise TypeError("biomolecule_id must be a string or integer, not a bool")
    if isinstance(biomolecule_id, (int, np.integer)):
        return str(int(biomolecule_id))
    if isinstance(biomolecule_id, str):
        cleaned = biomolecule_id.strip()
        if not cleaned:
            raise ValueError("biomolecule_id must be non-empty")
        return cleaned
    raise TypeError("biomolecule_id must be a string or integer")


def _normalize_accepted_altlocs(accepted_altlocs: Sequence[str]) -> frozenset[str]:
    if isinstance(accepted_altlocs, (str, bytes, bytearray)) or not isinstance(
        accepted_altlocs, Sequence
    ):
        raise TypeError("accepted_altlocs must be a sequence of single-character strings")
    normalized: set[str] = set()
    for item in accepted_altlocs:
        if not isinstance(item, str):
            raise TypeError("accepted_altlocs entries must be strings")
        if len(item) > 1:
            raise ValueError(
                f"accepted_altlocs entries must be empty or single characters, got {item!r}"
            )
        normalized.add(item.strip())
    return frozenset(normalized)


def _normalize_record_types(record_types: Sequence[str]) -> frozenset[str]:
    if isinstance(record_types, (str, bytes, bytearray)) or not isinstance(record_types, Sequence):
        raise TypeError("record_types must be a sequence of PDB record names")
    normalized: set[str] = set()
    for item in record_types:
        if not isinstance(item, str):
            raise TypeError("record_types entries must be strings")
        token = item.strip().upper()
        if token not in _VALID_RECORD_TYPES:
            raise ValueError(f"unsupported record_type {item!r}, expected 'ATOM' or 'HETATM'")
        normalized.add(token)
    if not normalized:
        raise ValueError("record_types must contain at least one record type")
    return frozenset(normalized)


def _iter_model_atom_lines(
    lines: list[str],
    *,
    model_index: int,
) -> tuple[list[tuple[int, str, str]], bool]:
    """Return ``(line_number, record_type, line)`` for atoms in ``model_index``."""

    has_explicit_model = False
    current_model = 0
    in_model = False
    implicit_model_closed = False
    found_target_model = False
    selected_lines: list[tuple[int, str, str]] = []

    for line_number, line in enumerate(lines, start=1):
        record = line[:6].strip()
        if record == "MODEL":
            has_explicit_model = True
            serial_text = line[6:].strip()
            if serial_text:
                try:
                    int(serial_text)
                except ValueError as exc:
                    raise ValueError(
                        f"PDB MODEL record on line {line_number} has non-integer serial "
                        f"{serial_text!r}"
                    ) from exc
            current_model += 1
            in_model = True
            if current_model == model_index:
                found_target_model = True
            continue

        if record == "ENDMDL":
            if has_explicit_model:
                in_model = False
                if current_model == model_index:
                    break
            else:
                implicit_model_closed = True
                if model_index == 1:
                    break
            continue

        if record == "END":
            break

        if record not in _VALID_RECORD_TYPES:
            continue

        if has_explicit_model:
            if not in_model or current_model != model_index:
                continue
        else:
            if implicit_model_closed or model_index != 1:
                continue
            found_target_model = True

        selected_lines.append((line_number, record, line))

    if not has_explicit_model and model_index == 1:
        found_target_model = True

    return selected_lines, found_target_model


def expand_biological_assembly_from_text(
    pdb_text: str,
    *,
    biomolecule_id: str | int = "1",
    accepted_altlocs: Sequence[str] = ("", " ", "A", "1"),
    record_types: Sequence[str] = ("ATOM", "HETATM"),
    heavy_only: bool = False,
    model_index: int = 1,
) -> BiologicalAssembly:
    """Expand a biological assembly directly from PDB text.

    Parses ``REMARK 350``, counts matching atoms in the selected model, checks
    shared compute admission upfront before allocating coordinates or atom
    metadata, and applies each `BiomtOperator` in float64.

    Args:
        pdb_text: Raw PDB text containing ``REMARK 350`` and coordinate records.
        biomolecule_id: Biomolecule identifier to expand (default ``"1"``).
        accepted_altlocs: Sequence of accepted alternate location codes. Both
            ``""`` and ``" "`` normalize to blank altloc ``""``.
        record_types: Sequence of PDB coordinate record types to include
            (``"ATOM"`` and or ``"HETATM"``).
        heavy_only: When ``True``, omit hydrogen and deuterium atoms.
        model_index: One-based model number to expand from multi-model PDB
            files (default ``1``).

    Returns:
        `BiologicalAssembly` with read-only float64 coordinates and full
        operator and residue provenance.

    Raises:
        TypeError: If any argument has an invalid type.
        ValueError: If ``REMARK 350`` is malformed, ``biomolecule_id`` or
            ``model_index`` is not found, a coordinate line is malformed, or no
            atoms match the selection.
        MemoryError: If shared compute admission refuses the expansion budget.
    """

    if not isinstance(pdb_text, str):
        raise TypeError("pdb_text must be a string")
    target_biomol = _normalize_biomolecule_id(biomolecule_id)
    allowed_altlocs = _normalize_accepted_altlocs(accepted_altlocs)
    allowed_records = _normalize_record_types(record_types)
    if not isinstance(heavy_only, bool):
        raise TypeError("heavy_only must be a bool")
    target_model = _validate_int_scalar(model_index, name="model_index", minimum=1)

    specs = parse_remark_350(pdb_text)
    spec = next((item for item in specs if item.biomolecule_id == target_biomol), None)
    if spec is None:
        available = [item.biomolecule_id for item in specs]
        raise ValueError(
            f"biomolecule {target_biomol!r} not found in REMARK 350 "
            f"(available: {available!r})"
        )

    lines = pdb_text.splitlines()
    model_lines, found_model = _iter_model_atom_lines(lines, model_index=target_model)
    if not found_model:
        raise ValueError(f"model {target_model} not found in PDB input")

    needed_chains = frozenset(chain for op in spec.operators for chain in op.chains)

    # Pass 1: count qualifying atoms per chain without allocating coordinates
    # or AssemblyAtom objects, so compute admission runs before allocation.
    qualifying_lines: list[tuple[int, str, str, str, str, str, str, str]] = []
    chain_counts: dict[str, int] = {}
    for line_number, record_type, line in model_lines:
        if record_type not in allowed_records:
            continue
        if len(line) < 54:
            raise ValueError(
                f"PDB {record_type} record on line {line_number} is shorter than 54 columns"
            )
        altloc = line[16:17].strip()
        if altloc not in allowed_altlocs:
            continue
        chain_id = line[21:22].strip()
        if chain_id not in needed_chains:
            continue
        raw_atom_name = line[12:16]
        atom_name = raw_atom_name.strip()
        if not atom_name:
            raise ValueError(f"PDB {record_type} record on line {line_number} has blank atom name")
        residue_name = line[17:20].strip()
        if not residue_name:
            raise ValueError(
                f"PDB {record_type} record on line {line_number} has blank residue name"
            )
        raw_element = line[76:78] if len(line) >= 77 else ""
        element = _infer_element(
            raw_element,
            raw_atom_name,
            record_type=record_type,
            residue_name=residue_name,
        )
        if heavy_only and element in ("H", "D"):
            continue
        chain_counts[chain_id] = chain_counts.get(chain_id, 0) + 1
        qualifying_lines.append(
            (line_number, record_type, line, altloc, chain_id, atom_name, residue_name, element)
        )

    n_source = len(qualifying_lines)
    n_expanded = sum(
        chain_counts.get(chain, 0) for op in spec.operators for chain in op.chains
    )
    if n_expanded == 0:
        raise ValueError(
            f"no atoms matched biomolecule {target_biomol!r} chains "
            f"{sorted(needed_chains)!r} under the requested filters"
        )

    # Reserve expanded coordinates, per-operator scratch, and atom metadata upfront.
    estimated_bytes = 264 * n_expanded + 48 * n_source + 65_536
    _admission.admit(additional_bytes=estimated_bytes)

    # Pass 2: parse source coordinates and metadata in float64.
    src_coords = np.empty((n_source, 3), dtype=np.float64)
    src_meta: list[tuple[int, str, str, str, str, str, int, str, str, bool]] = []
    for idx, (
        line_number,
        record_type,
        line,
        altloc,
        chain_id,
        atom_name,
        residue_name,
        element,
    ) in enumerate(qualifying_lines):
        try:
            serial = parse_pdb_int_hybrid36(line[6:11])
            residue_number = parse_pdb_int_hybrid36(line[22:26])
        except ValueError as exc:
            raise ValueError(
                f"PDB {record_type} record on line {line_number} has invalid integer field"
            ) from exc
        insertion_code = line[26:27].strip()
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError as exc:
            raise ValueError(
                f"PDB {record_type} record on line {line_number} has non-numeric coordinates"
            ) from exc
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise ValueError(
                f"PDB {record_type} record on line {line_number} has non-finite coordinates"
            )
        src_coords[idx, 0] = x
        src_coords[idx, 1] = y
        src_coords[idx, 2] = z
        src_meta.append(
            (
                serial,
                record_type,
                atom_name,
                altloc,
                residue_name,
                chain_id,
                residue_number,
                insertion_code,
                element,
                element in ("H", "D"),
            )
        )

    out_coords = np.empty((n_expanded, 3), dtype=np.float64)
    out_atoms: list[AssemblyAtom] = []
    out_keys: list[AssemblyResidueKey] = []
    cursor = 0

    for op in spec.operators:
        op_chain_set = frozenset(op.chains)
        matching_idx = [
            idx for idx, meta in enumerate(src_meta) if meta[5] in op_chain_set
        ]
        if not matching_idx:
            continue
        op_count = len(matching_idx)
        op_src = src_coords[matching_idx]
        out_coords[cursor : cursor + op_count] = op_src @ op.rotation.T + op.translation
        cursor += op_count

        op_index = op.operator_index
        key_cache: dict[tuple[str, str, int, str], AssemblyResidueKey] = {}
        for idx in matching_idx:
            (
                serial,
                record_type,
                atom_name,
                altloc,
                residue_name,
                chain_id,
                residue_number,
                insertion_code,
                element,
                is_hydrogen,
            ) = src_meta[idx]
            atom = AssemblyAtom(
                operator_index=op_index,
                serial=serial,
                record_type=record_type,
                atom_name=atom_name,
                altloc=altloc,
                residue_name=residue_name,
                chain_id=chain_id,
                residue_number=residue_number,
                insertion_code=insertion_code,
                element=element,
                is_hydrogen=is_hydrogen,
            )
            cache_key = (chain_id, residue_name, residue_number, insertion_code)
            res_key = key_cache.get(cache_key)
            if res_key is None:
                res_key = AssemblyResidueKey(
                    op_index,
                    chain_id,
                    residue_name,
                    residue_number,
                    insertion_code,
                )
                key_cache[cache_key] = res_key
            out_atoms.append(atom)
            out_keys.append(res_key)

    out_coords.setflags(write=False)
    return BiologicalAssembly(
        biomolecule_id=spec.biomolecule_id,
        operators=spec.operators,
        atoms=tuple(out_atoms),
        coordinates=out_coords,
        residue_keys=tuple(out_keys),
    )


def expand_biological_assembly_from_file(
    pdb_path: str | Path,
    *,
    biomolecule_id: str | int = "1",
    accepted_altlocs: Sequence[str] = ("", " ", "A", "1"),
    record_types: Sequence[str] = ("ATOM", "HETATM"),
    heavy_only: bool = False,
    model_index: int = 1,
) -> BiologicalAssembly:
    """Read a PDB file and expand one biological assembly from REMARK 350.

    Args:
        pdb_path: Path to a PDB file on disk.
        biomolecule_id: Biomolecule identifier to expand (default ``"1"``).
        accepted_altlocs: Sequence of accepted alternate location codes.
        record_types: Sequence of PDB coordinate record types to include.
        heavy_only: When ``True``, omit hydrogen and deuterium atoms.
        model_index: One-based model number to expand from multi-model PDB
            files (default ``1``).

    Returns:
        `BiologicalAssembly` with read-only float64 coordinates and full
        operator and residue provenance.

    Raises:
        TypeError: If ``pdb_path`` is not a path or string, or another argument
            has an invalid type.
        FileNotFoundError: If ``pdb_path`` does not exist.
        ValueError: If the PDB file has malformed REMARK 350 or atom records,
            or the requested biomolecule or model is missing.
        MemoryError: If shared compute admission refuses the expansion budget.
    """

    if not isinstance(pdb_path, (str, os.PathLike)):
        raise TypeError("pdb_path must be a string or Path")
    pdb_text = Path(pdb_path).read_text(encoding="utf-8", errors="replace")
    return expand_biological_assembly_from_text(
        pdb_text,
        biomolecule_id=biomolecule_id,
        accepted_altlocs=accepted_altlocs,
        record_types=record_types,
        heavy_only=heavy_only,
        model_index=model_index,
    )


def expand_biological_assembly(
    pdb_source: str | Path,
    *,
    biomolecule_id: str | int = "1",
    accepted_altlocs: Sequence[str] = ("", " ", "A", "1"),
    record_types: Sequence[str] = ("ATOM", "HETATM"),
    heavy_only: bool = False,
    model_index: int = 1,
) -> BiologicalAssembly:
    """Expand a PDB biological assembly from either raw PDB text or a file path.

    A `Path` (or `os.PathLike`) is always read as a file. A ``str`` containing a
    line break is always parsed as raw PDB text. A single-line ``str`` is read
    as a file when it refers to an existing file or does not begin with a
    standard PDB record keyword.

    Args:
        pdb_source: Raw PDB text or path to a PDB file.
        biomolecule_id: Biomolecule identifier to expand (default ``"1"``).
        accepted_altlocs: Sequence of accepted alternate location codes.
        record_types: Sequence of PDB coordinate record types to include.
        heavy_only: When ``True``, omit hydrogen and deuterium atoms.
        model_index: One-based model number to expand from multi-model PDB
            files (default ``1``).

    Returns:
        `BiologicalAssembly` with read-only float64 coordinates and full
        operator and residue provenance.

    Raises:
        TypeError: If ``pdb_source`` is not a string or path, or another
            argument has an invalid type.
        FileNotFoundError: If ``pdb_source`` is a path that does not exist.
        ValueError: If ``REMARK 350`` is malformed, ``biomolecule_id`` or
            ``model_index`` is missing, or no atoms match.
        MemoryError: If shared compute admission refuses the expansion budget.
    """

    if isinstance(pdb_source, os.PathLike):
        return expand_biological_assembly_from_file(
            pdb_source,
            biomolecule_id=biomolecule_id,
            accepted_altlocs=accepted_altlocs,
            record_types=record_types,
            heavy_only=heavy_only,
            model_index=model_index,
        )
    if not isinstance(pdb_source, str):
        raise TypeError("pdb_source must be PDB text or a file path")

    if "\n" in pdb_source or "\r" in pdb_source or not pdb_source.strip():
        return expand_biological_assembly_from_text(
            pdb_source,
            biomolecule_id=biomolecule_id,
            accepted_altlocs=accepted_altlocs,
            record_types=record_types,
            heavy_only=heavy_only,
            model_index=model_index,
        )

    if "\x00" not in pdb_source:
        candidate = Path(pdb_source)
        try:
            is_existing_file = candidate.is_file()
        except OSError:
            is_existing_file = False
        if is_existing_file:
            return expand_biological_assembly_from_file(
                candidate,
                biomolecule_id=biomolecule_id,
                accepted_altlocs=accepted_altlocs,
                record_types=record_types,
                heavy_only=heavy_only,
                model_index=model_index,
            )

    if pdb_source == "END" or pdb_source.startswith(_PDB_RECORD_PREFIXES):
        return expand_biological_assembly_from_text(
            pdb_source,
            biomolecule_id=biomolecule_id,
            accepted_altlocs=accepted_altlocs,
            record_types=record_types,
            heavy_only=heavy_only,
            model_index=model_index,
        )

    raise FileNotFoundError(f"PDB file not found: {pdb_source}")
