"""Paired chromophore-protein variants, rotamers, protonation, and nested QM regions."""

from __future__ import annotations

import copy
import itertools
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from operator import index
from types import MappingProxyType
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree

from mlx_atomistic.prep.builder._chemistry import (
    CANONICAL_AMINO_ACIDS,
    CANONICAL_HEAVY_ATOMS,
    CAP_RESIDUES,
    HEAVY_BONDS_BY_RESIDUE,
    HEAVY_INTERNAL_COORDS,
    RESIDUE_FORMAL_CHARGES,
    canonical_amino_acid,
    covalent_radius_from_symbol,
    dihedral_iupac_deg,
    is_ion_residue,
    is_protein_residue,
    is_water_residue,
    nerf_place,
    normalize_element,
)
from mlx_atomistic.prep.builder._protonation import VARIANT_ALIASES
from mlx_atomistic.prep.builder._structure import AtomRecord, Chain, Residue, ResidueKey, Structure
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.embedding_selection import EmbeddingShell, select_embedding_shell
from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM, MolecularSystem

__all__ = [
    "LINK_HYDROGEN_BOND_LENGTHS_ANGSTROM",
    "MVENUS_7PNN_CHAIN_A_MAP",
    "ActiveChargeContact",
    "ChromophoreLinkageReport",
    "CovalentCutBond",
    "ExtractedQMRegion",
    "NearestActiveCharges",
    "NestedQMRegionSpec",
    "PairedVariantBundle",
    "PocketProtonationCandidate",
    "PointMutationSpec",
    "ResidueNumberMap",
    "RotamerProposal",
    "audit_chromophore_linkages",
    "build_paired_point_variant",
    "enumerate_pocket_protonation_states",
    "extract_nested_qm_regions",
    "parse_point_mutation",
]

# Conventional GFP residue numbers mapped to RCSB 7PNN chain A author numbers.
MVENUS_7PNN_CHAIN_A_MAP: dict[int, int] = {
    96: 95,
    148: 147,
    203: 202,
    205: 204,
    222: 221,
}

# Standard covalent link-hydrogen bond lengths in Angstrom by QM boundary element.
LINK_HYDROGEN_BOND_LENGTHS_ANGSTROM: dict[str, float] = {
    "C": 1.09,
    "N": 1.01,
    "O": 0.96,
    "S": 1.34,
}

_ONE_TO_THREE: dict[str, str] = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "Q": "GLN",
    "E": "GLU",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
}
_THREE_TO_ONE: dict[str, str] = {three: one for one, three in _ONE_TO_THREE.items()}

_MUTATION_ONE_LETTER_RE = re.compile(
    r"^(?:(?P<chain>[A-Za-z0-9_]+):)?(?P<wt>[A-Za-z])(?P<resid>-?\d+)(?P<target>[A-Za-z])$"
)
_MUTATION_THREE_LETTER_RE = re.compile(
    r"^(?:(?P<chain>[A-Za-z0-9_]+):)?(?P<wt>[A-Za-z]{3})(?P<resid>-?\d+)(?P<target>[A-Za-z]{3})$"
)

_BACKBONE_HEAVY_NAMES: tuple[str, ...] = ("N", "CA", "C", "O", "OXT", "OT1", "OT2")
_BACKBONE_AMIDE_H_NAMES: tuple[str, ...] = ("H", "HN", "H1", "H2", "H3")
_BACKBONE_ALPHA_H_NAMES: tuple[str, ...] = ("HA",)
_POLAR_ELEMENTS: frozenset[str] = frozenset({"O", "N"})
_HBOND_MIN_ANGSTROM: float = 2.5
_HBOND_MAX_ANGSTROM: float = 3.3
_POLAR_CLASH_CUTOFF_ANGSTROM: float = 2.40
_COVALENT_CLASH_SCALE: float = 1.95
_MIN_PEPTIDE_BOND_ANGSTROM: float = 0.8
_CHARGE_CONSERVATION_TOL: float = 1.0e-12
_DEFAULT_CUTOFF_BOHR: float = 16.0 / BOHR_TO_ANGSTROM
# MM rows per distance block. Scratch stays below 0.5 MB at any field or region size.
_CONTACT_BLOCK_ROWS: int = 4096


@dataclass(frozen=True)
class _RotamerTorsionSpec:
    """Internal definition of rotatable chi1 and chi2 torsions for a residue."""

    chi1_atoms: tuple[str, str, str, str] | None = None
    chi1_moving: tuple[str, ...] = ()
    chi2_atoms: tuple[str, str, str, str] | None = None
    chi2_moving: tuple[str, ...] = ()
    default_chi2_deg: tuple[float, ...] = ()


_ROTAMER_TORSION_SPECS: dict[str, _RotamerTorsionSpec] = {
    "GLY": _RotamerTorsionSpec(),
    "ALA": _RotamerTorsionSpec(),
    "PRO": _RotamerTorsionSpec(),
    "SER": _RotamerTorsionSpec(
        chi1_atoms=("N", "CA", "CB", "OG"),
        chi1_moving=("OG",),
    ),
    "CYS": _RotamerTorsionSpec(
        chi1_atoms=("N", "CA", "CB", "SG"),
        chi1_moving=("SG",),
    ),
    "THR": _RotamerTorsionSpec(
        chi1_atoms=("N", "CA", "CB", "OG1"),
        chi1_moving=("OG1", "CG2"),
    ),
    "VAL": _RotamerTorsionSpec(
        chi1_atoms=("N", "CA", "CB", "CG1"),
        chi1_moving=("CG1", "CG2"),
    ),
    "ILE": _RotamerTorsionSpec(
        chi1_atoms=("N", "CA", "CB", "CG1"),
        chi1_moving=("CG1", "CG2", "CD1"),
        chi2_atoms=("CA", "CB", "CG1", "CD1"),
        chi2_moving=("CD1",),
        default_chi2_deg=(-60.0, 60.0, 180.0),
    ),
    "LEU": _RotamerTorsionSpec(
        chi1_atoms=("N", "CA", "CB", "CG"),
        chi1_moving=("CG", "CD1", "CD2"),
        chi2_atoms=("CA", "CB", "CG", "CD1"),
        chi2_moving=("CD1", "CD2"),
        default_chi2_deg=(-60.0, 60.0, 180.0),
    ),
    "MET": _RotamerTorsionSpec(
        chi1_atoms=("N", "CA", "CB", "CG"),
        chi1_moving=("CG", "SD", "CE"),
        chi2_atoms=("CA", "CB", "CG", "SD"),
        chi2_moving=("SD", "CE"),
        default_chi2_deg=(-60.0, 60.0, 180.0),
    ),
    "ASP": _RotamerTorsionSpec(
        chi1_atoms=("N", "CA", "CB", "CG"),
        chi1_moving=("CG", "OD1", "OD2"),
        chi2_atoms=("CA", "CB", "CG", "OD1"),
        chi2_moving=("OD1", "OD2"),
        default_chi2_deg=(-30.0, 0.0, 30.0),
    ),
    "ASN": _RotamerTorsionSpec(
        chi1_atoms=("N", "CA", "CB", "CG"),
        chi1_moving=("CG", "OD1", "ND2"),
        chi2_atoms=("CA", "CB", "CG", "OD1"),
        chi2_moving=("OD1", "ND2"),
        default_chi2_deg=(-60.0, 0.0, 60.0, 180.0),
    ),
    "GLU": _RotamerTorsionSpec(
        chi1_atoms=("N", "CA", "CB", "CG"),
        chi1_moving=("CG", "CD", "OE1", "OE2"),
        chi2_atoms=("CA", "CB", "CG", "CD"),
        chi2_moving=("CD", "OE1", "OE2"),
        default_chi2_deg=(-60.0, 60.0, 180.0),
    ),
    "GLN": _RotamerTorsionSpec(
        chi1_atoms=("N", "CA", "CB", "CG"),
        chi1_moving=("CG", "CD", "OE1", "NE2"),
        chi2_atoms=("CA", "CB", "CG", "CD"),
        chi2_moving=("CD", "OE1", "NE2"),
        default_chi2_deg=(-60.0, 60.0, 180.0),
    ),
    "LYS": _RotamerTorsionSpec(
        chi1_atoms=("N", "CA", "CB", "CG"),
        chi1_moving=("CG", "CD", "CE", "NZ"),
        chi2_atoms=("CA", "CB", "CG", "CD"),
        chi2_moving=("CD", "CE", "NZ"),
        default_chi2_deg=(-60.0, 60.0, 180.0),
    ),
    "ARG": _RotamerTorsionSpec(
        chi1_atoms=("N", "CA", "CB", "CG"),
        chi1_moving=("CG", "CD", "NE", "CZ", "NH1", "NH2"),
        chi2_atoms=("CA", "CB", "CG", "CD"),
        chi2_moving=("CD", "NE", "CZ", "NH1", "NH2"),
        default_chi2_deg=(-60.0, 60.0, 180.0),
    ),
    "HIS": _RotamerTorsionSpec(
        chi1_atoms=("N", "CA", "CB", "CG"),
        chi1_moving=("CG", "ND1", "CD2", "CE1", "NE2"),
        chi2_atoms=("CA", "CB", "CG", "ND1"),
        chi2_moving=("ND1", "CD2", "CE1", "NE2"),
        default_chi2_deg=(-75.0, 80.0),
    ),
    "PHE": _RotamerTorsionSpec(
        chi1_atoms=("N", "CA", "CB", "CG"),
        chi1_moving=("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
        chi2_atoms=("CA", "CB", "CG", "CD1"),
        chi2_moving=("CD1", "CD2", "CE1", "CE2", "CZ"),
        default_chi2_deg=(90.0, 0.0),
    ),
    "TYR": _RotamerTorsionSpec(
        chi1_atoms=("N", "CA", "CB", "CG"),
        chi1_moving=("CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"),
        chi2_atoms=("CA", "CB", "CG", "CD1"),
        chi2_moving=("CD1", "CD2", "CE1", "CE2", "CZ", "OH"),
        default_chi2_deg=(90.0, 0.0),
    ),
    "TRP": _RotamerTorsionSpec(
        chi1_atoms=("N", "CA", "CB", "CG"),
        chi1_moving=("CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
        chi2_atoms=("CA", "CB", "CG", "CD1"),
        chi2_moving=("CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
        default_chi2_deg=(-90.0, 90.0),
    ),
}


def _require_int(value: object, name: str) -> int:
    """Validate that a value is a non-boolean integer and return Python int."""

    if isinstance(value, (bool, np.bool_)):
        msg = f"{name} must be an integer, got {value!r}"
        raise ValueError(msg)
    try:
        return int(index(value))
    except TypeError as exc:
        msg = f"{name} must be an integer, got {value!r}"
        raise ValueError(msg) from exc


def _require_finite_float(value: object, name: str) -> float:
    """Validate that a value is a finite real scalar and return float."""

    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        msg = f"{name} must be a finite real number, got {value!r}"
        raise ValueError(msg)
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(out):
        msg = f"{name} must be finite, got {value!r}"
        raise ValueError(msg)
    return out


def _normalize_residue_key(key: tuple[str, int] | tuple[str, int, str]) -> ResidueKey:
    """Normalize a 2-tuple or 3-tuple residue identifier to (chain, resid, icode)."""

    if not isinstance(key, tuple) or len(key) not in {2, 3}:
        msg = f"residue key must be a (chain_id, resid) or (chain_id, resid, icode) tuple: {key!r}"
        raise ValueError(msg)
    chain_id = key[0]
    if not isinstance(chain_id, str) or not chain_id.strip():
        msg = f"residue key chain_id must be a nonblank string, got {chain_id!r}"
        raise ValueError(msg)
    resid = _require_int(key[1], "resid")
    icode = ""
    if len(key) == 3:
        if not isinstance(key[2], str):
            msg = f"residue key insertion_code must be a string, got {key[2]!r}"
            raise ValueError(msg)
        icode = key[2].strip()
    return (chain_id.strip(), resid, icode)


def _find_residue_on_chain(
    structure: Structure,
    key: ResidueKey,
    *,
    prefer_non_water: bool = True,
) -> Residue | None:
    """Find a unique residue matching key, preferring non-water residues."""

    chain_id, resid, icode = key
    matches: list[Residue] = []
    for chain in structure.chains:
        if chain.chain_id != chain_id:
            continue
        for residue in chain.residues:
            if (
                int(residue.resid) == resid
                and residue.insertion_code.strip() == icode
                and (not prefer_non_water or not is_water_residue(residue.name))
            ):
                matches.append(residue)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        msg = f"multiple residues match key {key!r}"
        raise ValueError(msg)
    if prefer_non_water:
        return _find_residue_on_chain(structure, key, prefer_non_water=False)
    return None


@dataclass(frozen=True)
class PointMutationSpec:
    """Parsed single-site amino acid substitution specification.

    Attributes:
        wt_aa3: Canonical three-letter wild-type amino acid code.
        conventional_resid: Conventional construct residue number.
        target_aa3: Canonical three-letter target amino acid code.
        chain_id: Optional chain identifier parsed from ``CHAIN:MUT`` syntax.
        wt_aa1: Single-letter wild-type amino acid code.
        target_aa1: Single-letter target amino acid code.
        raw_spec: Normalized mutation string.
    """

    wt_aa3: str
    conventional_resid: int
    target_aa3: str
    chain_id: str | None = None
    wt_aa1: str = ""
    target_aa1: str = ""
    raw_spec: str = ""

    def __post_init__(self) -> None:
        wt = self.wt_aa3.strip().upper()
        target = self.target_aa3.strip().upper()
        if wt not in CANONICAL_AMINO_ACIDS:
            msg = f"unsupported wild-type amino acid {self.wt_aa3!r}"
            raise ValueError(msg)
        if target not in CANONICAL_AMINO_ACIDS:
            msg = f"unsupported target amino acid {self.target_aa3!r}"
            raise ValueError(msg)
        resid = _require_int(self.conventional_resid, "conventional_resid")
        chain: str | None = None
        if self.chain_id is not None:
            if not isinstance(self.chain_id, str) or not self.chain_id.strip():
                msg = f"chain_id must be a nonblank string or None, got {self.chain_id!r}"
                raise ValueError(msg)
            chain = self.chain_id.strip()

        wt1 = _THREE_TO_ONE[wt]
        target1 = _THREE_TO_ONE[target]
        if self.wt_aa1 and self.wt_aa1.strip().upper() != wt1:
            msg = f"wt_aa1 {self.wt_aa1!r} does not match wt_aa3 {wt!r}"
            raise ValueError(msg)
        if self.target_aa1 and self.target_aa1.strip().upper() != target1:
            msg = f"target_aa1 {self.target_aa1!r} does not match target_aa3 {target!r}"
            raise ValueError(msg)

        default_raw = f"{chain}:{wt1}{resid}{target1}" if chain else f"{wt1}{resid}{target1}"
        raw = self.raw_spec.strip() if self.raw_spec else default_raw

        object.__setattr__(self, "wt_aa3", wt)
        object.__setattr__(self, "conventional_resid", resid)
        object.__setattr__(self, "target_aa3", target)
        object.__setattr__(self, "chain_id", chain)
        object.__setattr__(self, "wt_aa1", wt1)
        object.__setattr__(self, "target_aa1", target1)
        object.__setattr__(self, "raw_spec", raw)


def parse_point_mutation(spec: str) -> PointMutationSpec:
    """Parse a point-mutation string into canonical three-letter amino acid codes.

    Supports one-letter notation such as ``"H148S"``, ``"A:H148S"``, and
    ``"T203Y"`` as well as three-letter notation such as ``"HIS148SER"`` and
    ``"A:HIS148SER"``.

    Args:
        spec: Mutation string in ``[CHAIN:]<WT><RESID><TARGET>`` format.

    Returns:
        Validated `PointMutationSpec` instance.

    Raises:
        ValueError: If ``spec`` is malformed or names a non-canonical amino acid.
    """

    if not isinstance(spec, str) or not spec.strip():
        msg = f"mutation spec must be a nonblank string, got {spec!r}"
        raise ValueError(msg)
    cleaned = spec.strip()

    match_one = _MUTATION_ONE_LETTER_RE.match(cleaned)
    if match_one is not None:
        wt_code = match_one.group("wt").upper()
        target_code = match_one.group("target").upper()
        if wt_code not in _ONE_TO_THREE:
            msg = f"unsupported wild-type one-letter amino acid {wt_code!r} in {spec!r}"
            raise ValueError(msg)
        if target_code not in _ONE_TO_THREE:
            msg = f"unsupported target one-letter amino acid {target_code!r} in {spec!r}"
            raise ValueError(msg)
        return PointMutationSpec(
            wt_aa3=_ONE_TO_THREE[wt_code],
            conventional_resid=int(match_one.group("resid")),
            target_aa3=_ONE_TO_THREE[target_code],
            chain_id=match_one.group("chain"),
            raw_spec=cleaned,
        )

    match_three = _MUTATION_THREE_LETTER_RE.match(cleaned)
    if match_three is not None:
        wt_three = match_three.group("wt").upper()
        target_three = match_three.group("target").upper()
        if wt_three not in CANONICAL_AMINO_ACIDS:
            msg = f"unsupported wild-type amino acid {wt_three!r} in {spec!r}"
            raise ValueError(msg)
        if target_three not in CANONICAL_AMINO_ACIDS:
            msg = f"unsupported target amino acid {target_three!r} in {spec!r}"
            raise ValueError(msg)
        return PointMutationSpec(
            wt_aa3=wt_three,
            conventional_resid=int(match_three.group("resid")),
            target_aa3=target_three,
            chain_id=match_three.group("chain"),
            raw_spec=cleaned,
        )

    msg = (
        f"invalid point mutation specification {spec!r}, expected format like "
        "'H148S', 'A:H148S', or 'HIS148SER'"
    )
    raise ValueError(msg)


@dataclass(frozen=True)
class ResidueNumberMap:
    """Construct-aware mapping from conventional numbers to author residue numbers.

    Explicit entries in ``overrides`` take precedence over the fixed ``offset``
    rule. When resolving a point mutation against a `Structure`, wild-type
    amino acid identity is verified strictly and fails closed on mismatch.

    Attributes:
        overrides: Immutable mapping from conventional residue number to author
            residue number.
        offset: Fixed integer shift added to conventional numbers not present in
            ``overrides`` when ``conventional_resid >= offset_start_resid`` (or
            for all numbers when ``offset_start_resid`` is ``None``).
        offset_start_resid: Optional inclusive lower bound on conventional
            residue numbers that receive ``offset``.
        strict: If ``True``, raise ``ValueError`` when a conventional residue
            number is missing from ``overrides``.
        chain_id: Default chain identifier for residue resolution.
        description: Optional human-readable provenance note for the numbering.
    """

    overrides: Mapping[int, int] = MappingProxyType({})
    offset: int = 0
    offset_start_resid: int | None = None
    strict: bool = False
    chain_id: str = "A"
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.overrides, Mapping):
            msg = f"overrides must be a mapping of int to int, got {type(self.overrides).__name__}"
            raise ValueError(msg)
        clean_overrides: dict[int, int] = {}
        for conv_k, auth_v in self.overrides.items():
            clean_overrides[_require_int(conv_k, "override key")] = _require_int(
                auth_v, "override value"
            )
        offset_val = _require_int(self.offset, "offset")
        start_val = (
            None
            if self.offset_start_resid is None
            else _require_int(self.offset_start_resid, "offset_start_resid")
        )
        if not isinstance(self.strict, bool):
            msg = f"strict must be a bool, got {self.strict!r}"
            raise ValueError(msg)
        if not isinstance(self.chain_id, str) or not self.chain_id.strip():
            msg = f"chain_id must be a nonblank string, got {self.chain_id!r}"
            raise ValueError(msg)

        object.__setattr__(self, "overrides", MappingProxyType(clean_overrides))
        object.__setattr__(self, "offset", offset_val)
        object.__setattr__(self, "offset_start_resid", start_val)
        object.__setattr__(self, "chain_id", self.chain_id.strip())

    def to_author_resid(self, conventional_resid: int) -> int:
        """Map a conventional residue number to its author residue number.

        Args:
            conventional_resid: Conventional construct residue number.

        Returns:
            Resolved author residue number.

        Raises:
            ValueError: If ``conventional_resid`` is not an integer or is
                missing from ``overrides`` when ``strict=True``.
        """

        conv = _require_int(conventional_resid, "conventional_resid")
        if conv in self.overrides:
            return self.overrides[conv]
        if self.strict:
            msg = f"conventional residue number {conv} is absent from strict ResidueNumberMap"
            raise ValueError(msg)
        if self.offset_start_resid is None or conv >= self.offset_start_resid:
            return conv + self.offset
        return conv

    def resolve_residue(
        self,
        structure: Structure,
        mutation: str | PointMutationSpec,
        *,
        chain_id: str | None = None,
        chromophore_resname: str | None = None,
    ) -> Residue:
        """Resolve and validate the target wild-type residue in a structure.

        Args:
            structure: Biomolecular `Structure` to query.
            mutation: Point mutation string or `PointMutationSpec`.
            chain_id: Optional chain identifier overriding ``self.chain_id``
                when ``mutation`` does not include a chain prefix.
            chromophore_resname: Optional three-letter chromophore residue name
                that cannot be targeted by point mutations.

        Returns:
            The resolved `Residue` from ``structure``.

        Raises:
            ValueError: If the mapped residue is absent, targets the
                chromophore, or does not match the expected wild-type amino acid.
        """

        spec = parse_point_mutation(mutation) if isinstance(mutation, str) else mutation
        if not isinstance(spec, PointMutationSpec):
            msg = f"mutation must be str or PointMutationSpec, got {type(mutation).__name__}"
            raise ValueError(msg)
        target_chain = (
            spec.chain_id
            if spec.chain_id is not None
            else (chain_id.strip() if chain_id is not None else self.chain_id)
        )
        author_resid = self.to_author_resid(spec.conventional_resid)
        target_key: ResidueKey = (target_chain, author_resid, "")
        residue = _find_residue_on_chain(structure, target_key)
        if residue is None:
            msg = (
                f"residue {target_key} (mapped from conventional {spec.conventional_resid}) "
                f"was not found in structure for mutation {spec.raw_spec!r}"
            )
            raise ValueError(msg)

        res_upper = residue.name.strip().upper()
        if chromophore_resname is not None and res_upper == chromophore_resname.strip().upper():
            msg = (
                f"mutation {spec.raw_spec!r} targets chromophore residue "
                f"{res_upper} at {target_key}, which is forbidden"
            )
            raise ValueError(msg)

        actual_canon = canonical_amino_acid(res_upper)
        if actual_canon != spec.wt_aa3:
            msg = (
                f"wild-type mismatch for {spec.raw_spec!r} at {target_key}: "
                f"expected {spec.wt_aa3}, found {residue.name!r} "
                f"(canonical {actual_canon!r})"
            )
            raise ValueError(msg)
        return residue


def _coerce_residue_map(
    residue_map: ResidueNumberMap | Mapping[int, int] | None,
    *,
    chain_id: str,
) -> ResidueNumberMap:
    """Normalize a mapping or None into a validated ResidueNumberMap."""

    if residue_map is None:
        return ResidueNumberMap(chain_id=chain_id)
    if isinstance(residue_map, ResidueNumberMap):
        return residue_map
    if isinstance(residue_map, Mapping):
        return ResidueNumberMap(overrides=residue_map, offset=0, chain_id=chain_id)
    msg = (
        f"residue_map must be ResidueNumberMap, Mapping[int, int], or None, "
        f"got {type(residue_map).__name__}"
    )
    raise ValueError(msg)


@dataclass(frozen=True)
class ChromophoreLinkageReport:
    """Audit report for a covalently embedded chromophore in a protein chain.

    Attributes:
        chain_id: Audited chain identifier.
        chromophore_resname: Normalized three-letter chromophore residue name.
        chromophore_key: Unique ``(chain_id, resid, insertion_code)`` key.
        upstream_residue_key: Flanking N-terminal residue key bonded to the
            chromophore.
        downstream_residue_key: Flanking C-terminal residue key bonded to the
            chromophore.
        upstream_link_atoms: Pair ``(upstream_atom, chromophore_atom)`` for the
            upstream covalent peptide bond.
        downstream_link_atoms: Pair ``(chromophore_atom, downstream_atom)`` for
            the downstream covalent peptide bond.
        upstream_bond_length_angstrom: Measured upstream peptide bond length in
            Angstrom.
        downstream_bond_length_angstrom: Measured downstream peptide bond length
            in Angstrom.
        n_terminal_cap: N-terminal cap residue name on ``chain_id``, or ``None``.
        c_terminal_cap: C-terminal cap or carboxylate marker on ``chain_id``, or
            ``None``.
        terminal_cap_keys: Residue keys of explicit cap residues on ``chain_id``.
        missing_heavy_atoms: Immutable mapping from residue key to missing
            canonical heavy-atom names on ``chain_id``.
        linkages_intact: ``True`` when both covalent peptide linkages satisfy
            the bond-length cutoff.
    """

    chain_id: str
    chromophore_resname: str
    chromophore_key: ResidueKey
    upstream_residue_key: ResidueKey
    downstream_residue_key: ResidueKey
    upstream_link_atoms: tuple[str, str]
    downstream_link_atoms: tuple[str, str]
    upstream_bond_length_angstrom: float
    downstream_bond_length_angstrom: float
    n_terminal_cap: str | None
    c_terminal_cap: str | None
    terminal_cap_keys: tuple[ResidueKey, ...]
    missing_heavy_atoms: Mapping[ResidueKey, tuple[str, ...]]
    linkages_intact: bool


def _pick_chromophore_link_atom(
    chrom_res: Residue,
    candidate_names: tuple[str, ...],
) -> AtomRecord | None:
    """Select the first available covalent linkage atom on a chromophore."""

    for name in candidate_names:
        atom = chrom_res.get_atom(name)
        if atom is not None:
            return atom
    return None


def audit_chromophore_linkages(
    structure: Structure,
    *,
    chromophore_resname: str = "CR2",
    chain_id: str = "A",
    max_peptide_bond_angstrom: float = 1.85,
) -> ChromophoreLinkageReport:
    """Verify uniqueness and both covalent peptide linkages of a mature chromophore.

    Checks that ``chromophore_resname`` occurs uniquely on ``chain_id``, that
    both upstream (flanking ``C`` to chromophore ``N1`` or ``N``) and downstream
    (chromophore ``C3`` or ``C`` to flanking ``N``) covalent peptide bonds lie
    within ``max_peptide_bond_angstrom``, and audits terminal caps and missing
    canonical heavy atoms on ``chain_id``.

    Args:
        structure: Input `Structure` containing the chromophore-bearing chain.
        chromophore_resname: Three-letter residue code of the mature chromophore
            (for example ``"CR2"``, ``"CRO"``, or ``"GYG"``).
        chain_id: Chain identifier holding the chromophore.
        max_peptide_bond_angstrom: Maximum allowed peptide bond length in
            Angstrom for both covalent linkages.

    Returns:
        Validated `ChromophoreLinkageReport` recording bond lengths, terminal
        caps, and missing heavy atoms.

    Raises:
        ValueError: If ``chain_id`` is absent, ``chromophore_resname`` is
            missing or duplicated, flanking residues or linkage atoms are
            missing, or either covalent peptide bond is broken.
    """

    if not isinstance(structure, Structure):
        msg = f"structure must be a Structure, got {type(structure).__name__}"
        raise ValueError(msg)
    if not isinstance(chromophore_resname, str) or not chromophore_resname.strip():
        msg = f"chromophore_resname must be a nonblank string, got {chromophore_resname!r}"
        raise ValueError(msg)
    if not isinstance(chain_id, str) or not chain_id.strip():
        msg = f"chain_id must be a nonblank string, got {chain_id!r}"
        raise ValueError(msg)
    max_bond = _require_finite_float(max_peptide_bond_angstrom, "max_peptide_bond_angstrom")
    if max_bond <= _MIN_PEPTIDE_BOND_ANGSTROM:
        msg = (
            f"max_peptide_bond_angstrom must exceed {_MIN_PEPTIDE_BOND_ANGSTROM}, "
            f"got {max_bond}"
        )
        raise ValueError(msg)

    target_chain = chain_id.strip()
    chrom_name = chromophore_resname.strip().upper()
    matching_chains = [c for c in structure.chains if c.chain_id == target_chain]
    if not matching_chains:
        msg = f"chain {target_chain!r} was not found in structure"
        raise ValueError(msg)

    chain_residues = [res for chain in matching_chains for res in chain.residues]
    chrom_matches = [res for res in chain_residues if res.name.strip().upper() == chrom_name]
    if len(chrom_matches) != 1:
        msg = (
            f"expected exactly 1 {chrom_name!r} chromophore residue on chain "
            f"{target_chain!r}, found {len(chrom_matches)}"
        )
        raise ValueError(msg)
    chrom_res = chrom_matches[0]

    polymer_residues = [
        res
        for res in chain_residues
        if not is_water_residue(res.name)
        and not is_ion_residue(res.name)
        and (is_protein_residue(res.name) or res is chrom_res)
    ]
    chrom_idx = next(i for i, res in enumerate(polymer_residues) if res is chrom_res)
    if chrom_idx == 0:
        msg = (
            f"chromophore {chrom_name} at {chrom_res.key} has no upstream flanking "
            f"residue on chain {target_chain!r}"
        )
        raise ValueError(msg)
    if chrom_idx == len(polymer_residues) - 1:
        msg = (
            f"chromophore {chrom_name} at {chrom_res.key} has no downstream flanking "
            f"residue on chain {target_chain!r}"
        )
        raise ValueError(msg)

    upstream_res = polymer_residues[chrom_idx - 1]
    downstream_res = polymer_residues[chrom_idx + 1]

    up_c = upstream_res.get_atom("C")
    chrom_n = _pick_chromophore_link_atom(chrom_res, ("N1", "N"))
    if up_c is None or chrom_n is None:
        msg = (
            f"upstream chromophore linkage atoms missing between {upstream_res.key}:C "
            f"and {chrom_res.key}:N1/N"
        )
        raise ValueError(msg)

    chrom_c = _pick_chromophore_link_atom(chrom_res, ("C3", "C"))
    down_n = downstream_res.get_atom("N")
    if chrom_c is None or down_n is None:
        msg = (
            f"downstream chromophore linkage atoms missing between {chrom_res.key}:C3/C "
            f"and {downstream_res.key}:N"
        )
        raise ValueError(msg)

    up_dist = float(np.linalg.norm(up_c.position - chrom_n.position))
    down_dist = float(np.linalg.norm(chrom_c.position - down_n.position))
    if not math.isfinite(up_dist) or not (_MIN_PEPTIDE_BOND_ANGSTROM <= up_dist <= max_bond):
        msg = (
            f"broken upstream chromophore peptide bond between {upstream_res.key}:C and "
            f"{chrom_res.key}:{chrom_n.name}: distance {up_dist:.3f} A outside "
            f"[{_MIN_PEPTIDE_BOND_ANGSTROM:.2f}, {max_bond:.2f}] A"
        )
        raise ValueError(msg)
    if not math.isfinite(down_dist) or not (_MIN_PEPTIDE_BOND_ANGSTROM <= down_dist <= max_bond):
        msg = (
            f"broken downstream chromophore peptide bond between {chrom_res.key}:{chrom_c.name} "
            f"and {downstream_res.key}:N: distance {down_dist:.3f} A outside "
            f"[{_MIN_PEPTIDE_BOND_ANGSTROM:.2f}, {max_bond:.2f}] A"
        )
        raise ValueError(msg)

    first_res = polymer_residues[0]
    last_res = polymer_residues[-1]
    first_upper = first_res.name.strip().upper()
    last_upper = last_res.name.strip().upper()
    n_cap = first_upper if first_upper in CAP_RESIDUES else None
    if last_upper in CAP_RESIDUES:
        c_cap: str | None = last_upper
    elif last_res.get_atom("OXT") is not None or last_res.get_atom("OT2") is not None:
        c_cap = "OXT"
    else:
        c_cap = None
    cap_keys = tuple(
        res.key for res in polymer_residues if res.name.strip().upper() in CAP_RESIDUES
    )

    missing_heavy: dict[ResidueKey, tuple[str, ...]] = {}
    for res in polymer_residues:
        if res is chrom_res:
            continue
        res_upper = res.name.strip().upper()
        if res_upper in CAP_RESIDUES:
            expected = CANONICAL_HEAVY_ATOMS.get(res_upper, ())
        else:
            canon = canonical_amino_acid(res_upper)
            if canon is None:
                continue
            expected = CANONICAL_HEAVY_ATOMS.get(canon, ())
        present = {atom.name for atom in res.atoms}
        has_cterm_o = "OT1" in present and "OT2" in present
        missing = tuple(
            name
            for name in expected
            if name not in present and not (name == "O" and has_cterm_o)
        )
        if missing:
            missing_heavy[res.key] = missing

    return ChromophoreLinkageReport(
        chain_id=target_chain,
        chromophore_resname=chrom_name,
        chromophore_key=chrom_res.key,
        upstream_residue_key=upstream_res.key,
        downstream_residue_key=downstream_res.key,
        upstream_link_atoms=(up_c.name, chrom_n.name),
        downstream_link_atoms=(chrom_c.name, down_n.name),
        upstream_bond_length_angstrom=up_dist,
        downstream_bond_length_angstrom=down_dist,
        n_terminal_cap=n_cap,
        c_terminal_cap=c_cap,
        terminal_cap_keys=cap_keys,
        missing_heavy_atoms=MappingProxyType(missing_heavy),
        linkages_intact=True,
    )


def _rodrigues_rotate(
    point: np.ndarray,
    origin: np.ndarray,
    axis_unit: np.ndarray,
    angle_deg: float,
) -> np.ndarray:
    """Rotate a 3D point around a ray defined by origin and unit axis."""

    theta = math.radians(angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    vec = point - origin
    rotated = (
        vec * cos_t
        + np.cross(axis_unit, vec) * sin_t
        + axis_unit * float(np.dot(axis_unit, vec)) * (1.0 - cos_t)
    )
    return origin + rotated


def _rotate_atoms_around_bond(
    coords: dict[str, np.ndarray],
    origin_name: str,
    end_name: str,
    moving_names: Sequence[str],
    delta_deg: float,
) -> None:
    """Rotate selected atom coordinates in place around bond origin_name -> end_name."""

    origin = coords[origin_name]
    axis = coords[end_name] - origin
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-12:
        msg = f"degenerate torsion axis between {origin_name} and {end_name}"
        raise ValueError(msg)
    axis_unit = axis / axis_norm
    for atom_name in moving_names:
        if atom_name in coords:
            coords[atom_name] = _rodrigues_rotate(coords[atom_name], origin, axis_unit, delta_deg)


def _build_sidechain_coords(
    backbone_coords: Mapping[str, np.ndarray],
    target_aa3: str,
    chi_angles_deg: tuple[float, ...],
) -> list[tuple[str, str, np.ndarray]]:
    """Build deterministic heavy-atom side-chain coordinates for target_aa3."""

    coords: dict[str, np.ndarray] = {k: v.copy() for k, v in backbone_coords.items()}
    elements: dict[str, str] = {}
    built_order: list[str] = []

    for atom_name, elem, p1, p2, p3, bond_len, angle_deg, dihedral_deg in HEAVY_INTERNAL_COORDS[
        target_aa3
    ]:
        if p1 not in coords or p2 not in coords or p3 not in coords:
            msg = (
                f"cannot rebuild {target_aa3} side-chain atom {atom_name}: "
                f"missing reference atoms ({p1}, {p2}, {p3})"
            )
            raise ValueError(msg)
        coords[atom_name] = nerf_place(
            coords[p1],
            coords[p2],
            coords[p3],
            bond_len,
            angle_deg,
            dihedral_deg,
        )
        elements[atom_name] = elem
        built_order.append(atom_name)

    torsion_spec = _ROTAMER_TORSION_SPECS[target_aa3]
    if torsion_spec.chi1_atoms is not None and len(chi_angles_deg) >= 1:
        a0, a1, a2, a3 = torsion_spec.chi1_atoms
        current_chi1 = dihedral_iupac_deg(coords[a0], coords[a1], coords[a2], coords[a3])
        _rotate_atoms_around_bond(
            coords,
            a1,
            a2,
            torsion_spec.chi1_moving,
            chi_angles_deg[0] - current_chi1,
        )
    if torsion_spec.chi2_atoms is not None and len(chi_angles_deg) >= 2:
        b0, b1, b2, b3 = torsion_spec.chi2_atoms
        current_chi2 = dihedral_iupac_deg(coords[b0], coords[b1], coords[b2], coords[b3])
        _rotate_atoms_around_bond(
            coords,
            b1,
            b2,
            torsion_spec.chi2_moving,
            chi_angles_deg[1] - current_chi2,
        )

    return [(name, elements[name], coords[name]) for name in built_order]


@lru_cache(maxsize=32)
def _intra_residue_nonbonded_backbone_pairs(target_aa3: str) -> Mapping[str, tuple[str, ...]]:
    """Return backbone heavy atoms at graph distance >= 4 from each side-chain atom."""

    heavy_names = set(CANONICAL_HEAVY_ATOMS[target_aa3])
    adj: dict[str, set[str]] = {name: set() for name in heavy_names}
    for a1, a2 in HEAVY_BONDS_BY_RESIDUE[target_aa3]:
        if a1 in adj and a2 in adj:
            adj[a1].add(a2)
            adj[a2].add(a1)

    backbone_set = {"N", "CA", "C", "O"}
    result: dict[str, tuple[str, ...]] = {}
    for atom_name in heavy_names - backbone_set:
        dist_map: dict[str, int] = {atom_name: 0}
        frontier = [atom_name]
        while frontier:
            curr = frontier.pop(0)
            curr_d = dist_map[curr]
            if curr_d >= 3:
                continue
            for nbr in adj[curr]:
                if nbr not in dist_map:
                    dist_map[nbr] = curr_d + 1
                    frontier.append(nbr)
        far_backbone = tuple(
            sorted(b for b in backbone_set if b in heavy_names and b not in dist_map)
        )
        if far_backbone:
            result[atom_name] = far_backbone
    return MappingProxyType(result)


def _clone_structure_fast(
    template: Structure,
    *,
    mutated_loc: tuple[int, int] | None = None,
    sidechain_offset: int = 0,
    sidechain_positions: Sequence[np.ndarray] | None = None,
) -> Structure:
    """Clone a validated Structure with independent mutable objects and coordinate arrays."""

    new_chains: list[Chain] = []
    for chain_idx, chain in enumerate(template.chains):
        new_residues: list[Residue] = []
        for res_idx, residue in enumerate(chain.residues):
            is_mutated = (
                mutated_loc is not None
                and sidechain_positions is not None
                and chain_idx == mutated_loc[0]
                and res_idx == mutated_loc[1]
            )
            new_atoms: list[AtomRecord] = []
            for atom_idx, atom in enumerate(residue.atoms):
                cloned_atom = object.__new__(AtomRecord)
                cloned_atom.name = atom.name
                cloned_atom.element = atom.element
                if is_mutated and atom_idx >= sidechain_offset:
                    assert sidechain_positions is not None
                    cloned_atom.position = sidechain_positions[atom_idx - sidechain_offset].copy()
                else:
                    cloned_atom.position = atom.position.copy()
                cloned_atom.serial = atom.serial
                cloned_atom.altloc = atom.altloc
                cloned_atom.occupancy = atom.occupancy
                cloned_atom.b_factor = atom.b_factor
                cloned_atom.is_hetatm = atom.is_hetatm
                cloned_atom.formal_charge = atom.formal_charge
                new_atoms.append(cloned_atom)
            cloned_res = object.__new__(Residue)
            cloned_res.name = residue.name
            cloned_res.resid = residue.resid
            cloned_res.insertion_code = residue.insertion_code
            cloned_res.chain_id = residue.chain_id
            cloned_res.atoms = new_atoms
            cloned_res.is_hetatm = residue.is_hetatm
            cloned_res.variant = residue.variant
            new_residues.append(cloned_res)
        new_chains.append(Chain(chain_id=chain.chain_id, residues=new_residues))
    return Structure(
        chains=new_chains,
        box_lengths=None if template.box_lengths is None else template.box_lengths.copy(),
        box_matrix=None if template.box_matrix is None else template.box_matrix.copy(),
        cross_links=list(template.cross_links),
        bonds=list(template.bonds),
        source_path=template.source_path,
        metadata=copy.deepcopy(template.metadata) if template.metadata else {},
    )


def _mutated_residue_h_bonds(
    atoms: Sequence[AtomRecord],
) -> tuple[tuple[int, int], ...]:
    """Return local (h_idx, nearest_heavy_idx) pairs within 1.55 A for a canonical residue."""

    heavy = [(idx, atom) for idx, atom in enumerate(atoms) if atom.element != "H"]
    hyds = [(idx, atom) for idx, atom in enumerate(atoms) if atom.element == "H"]
    if not heavy or not hyds:
        return ()
    heavy_xyz = np.asarray([atom.position for _, atom in heavy], dtype=np.float64)
    pairs: list[tuple[int, int]] = []
    for h_idx, h_atom in hyds:
        dists = np.linalg.norm(heavy_xyz - h_atom.position, axis=1)
        nearest = int(np.argmin(dists))
        if float(dists[nearest]) <= 1.55:
            pairs.append((h_idx, heavy[nearest][0]))
    return tuple(pairs)


def _clash_cutoff_angstrom(elem_a: str, elem_b: str) -> float:
    """Return the minimum non-clashing heavy-atom distance in Angstrom."""

    if elem_a in _POLAR_ELEMENTS and elem_b in _POLAR_ELEMENTS:
        return _POLAR_CLASH_CUTOFF_ANGSTROM
    return _COVALENT_CLASH_SCALE * (
        covalent_radius_from_symbol(elem_a) + covalent_radius_from_symbol(elem_b)
    )


def _score_rotamer_geometry(
    sidechain_atoms: Sequence[tuple[str, str, np.ndarray]],
    backbone_atoms: Mapping[str, AtomRecord],
    target_aa3: str,
    env_tree: cKDTree | None,
    env_coords: np.ndarray,
    env_elements: Sequence[str],
) -> tuple[float, float, int]:
    """Score steric clash, minimum clearance, and pocket H-bond geometry via cKDTree."""

    if not sidechain_atoms:
        return (float("inf"), 0.0, 0)

    min_dist = float("inf")
    clash_score = 0.0
    hbond_count = 0
    max_query_radius = max(_HBOND_MAX_ANGSTROM, 4.2)

    if env_tree is not None and env_coords.shape[0] > 0:
        sc_coords = np.asarray([pos for _, _, pos in sidechain_atoms], dtype=np.float64)
        nearest_dists, _ = env_tree.query(sc_coords, k=1)
        min_dist = min(min_dist, float(np.min(nearest_dists)))

        for _, elem, pos in sidechain_atoms:
            neighbor_indices = env_tree.query_ball_point(pos, r=max_query_radius)
            for idx in neighbor_indices:
                env_elem = env_elements[idx]
                dist = float(np.linalg.norm(env_coords[idx] - pos))
                if dist < min_dist:
                    min_dist = dist
                cutoff = _clash_cutoff_angstrom(elem, env_elem)
                if dist < cutoff:
                    overlap = cutoff - dist
                    clash_score += overlap * overlap
                if (
                    elem in _POLAR_ELEMENTS
                    and env_elem in _POLAR_ELEMENTS
                    and _HBOND_MIN_ANGSTROM <= dist <= _HBOND_MAX_ANGSTROM
                ):
                    hbond_count += 1

    # Check intra-residue non-bonded pairs (graph distance >= 4) against own backbone.
    far_backbone_map = _intra_residue_nonbonded_backbone_pairs(target_aa3)
    for name, elem, pos in sidechain_atoms:
        for bb_name in far_backbone_map.get(name, ()):
            bb_atom = backbone_atoms.get(bb_name)
            if bb_atom is None:
                continue
            dist = float(np.linalg.norm(bb_atom.position - pos))
            if dist < min_dist:
                min_dist = dist
            cutoff = _clash_cutoff_angstrom(elem, bb_atom.element)
            if dist < cutoff:
                overlap = cutoff - dist
                clash_score += overlap * overlap

    return (min_dist, clash_score, hbond_count)


@dataclass(frozen=True)
class RotamerProposal:
    """Single clash-scored side-chain rotamer proposal for a point mutation.

    Attributes:
        chi_angles_deg: Assigned side-chain dihedral angles in degrees.
        structure: Complete variant `Structure` in this rotamer conformation.
        min_nonbonded_distance_angstrom: Minimum heavy-atom distance in
            Angstrom from rebuilt side-chain atoms to non-bonded atoms.
        steric_clash_score: Nonnegative sum of squared steric overlaps in
            Angstrom squared (``0.0`` when clash-free).
        hbond_candidate_count: Count of pocket oxygen or nitrogen atoms within
            ``2.5`` to ``3.3`` Angstrom of polar side-chain heavy atoms.
    """

    chi_angles_deg: tuple[float, ...]
    structure: Structure
    min_nonbonded_distance_angstrom: float
    steric_clash_score: float
    hbond_candidate_count: int


@dataclass(frozen=True)
class PairedVariantBundle:
    """Matched parent and point-variant structures built on an identical backbone.

    Attributes:
        mutation: Parsed point mutation specification.
        resolved_residue_key: Author ``(chain_id, resid, insertion_code)`` key
            of the mutated residue.
        parent: Deep copy of the unmutated parent structure.
        variant: Primary variant structure using the lowest-clash rotamer.
        selected_rotamer: Top-ranked `RotamerProposal` matching ``variant``.
        rotamer_proposals: All evaluated rotamer proposals ranked from best to
            worst.
        preserved_backbone_atoms: Names of backbone atoms preserved at
            identical coordinates between ``parent`` and ``variant``.
        parent_chromophore_audit: Chromophore audit report for ``parent``, or
            ``None`` when ``chromophore_resname`` is ``None``.
        variant_chromophore_audit: Chromophore audit report for ``variant``, or
            ``None`` when ``chromophore_resname`` is ``None``.
    """

    mutation: PointMutationSpec
    resolved_residue_key: ResidueKey
    parent: Structure
    variant: Structure
    selected_rotamer: RotamerProposal
    rotamer_proposals: tuple[RotamerProposal, ...]
    preserved_backbone_atoms: tuple[str, ...]
    parent_chromophore_audit: ChromophoreLinkageReport | None = None
    variant_chromophore_audit: ChromophoreLinkageReport | None = None


def _validate_angle_sequence(values: Sequence[float], name: str) -> tuple[float, ...]:
    """Validate a non-empty sequence of finite dihedral angles in degrees."""

    if isinstance(values, (str, bytes)):
        msg = f"{name} must be a sequence of angles in degrees, not str or bytes"
        raise ValueError(msg)
    out = tuple(_require_finite_float(angle, name) for angle in values)
    if not out:
        msg = f"{name} must contain at least one angle"
        raise ValueError(msg)
    return out


def build_paired_point_variant(
    parent: Structure,
    mutation: str | PointMutationSpec,
    *,
    residue_map: ResidueNumberMap | Mapping[int, int] | None = None,
    chain_id: str = "A",
    chromophore_resname: str | None = "CR2",
    candidate_chi1_deg: Sequence[float] = (-60.0, 60.0, 180.0),
    candidate_chi2_deg: Sequence[float] | None = None,
) -> PairedVariantBundle:
    """Build a paired parent/variant structure with clash-scored side-chain rotamers.

    Preserves ``parent`` unmodified, keeps the mutated residue's backbone atoms
    (``N``, ``CA``, ``C``, ``O``, and backbone ``H``/``HA`` when present) at
    identical coordinates, deterministically rebuilds the target canonical
    side-chain heavy atoms across candidate ``chi1`` (and ``chi2`` when
    applicable) rotamers, ranks proposals via ``cKDTree`` clash and pocket
    hydrogen-bond scoring, and audits covalent chromophore linkages on both
    ``parent`` and ``variant``.

    Args:
        parent: Input unmutated parent `Structure`.
        mutation: Point mutation string (such as ``"H148S"`` or ``"A:H148S"``)
            or `PointMutationSpec`.
        residue_map: Optional `ResidueNumberMap` or conventional-to-author
            residue-number mapping (such as `MVENUS_7PNN_CHAIN_A_MAP`).
        chain_id: Default chain identifier when ``mutation`` omits a chain
            prefix. Defaults to ``"A"``.
        chromophore_resname: Optional three-letter chromophore residue name to
            protect and audit on both parent and variant. Set to ``None`` to
            skip chromophore auditing.
        candidate_chi1_deg: Candidate ``chi1`` dihedral angles in degrees for
            residues with a rotatable ``CA-CB`` bond.
        candidate_chi2_deg: Optional candidate ``chi2`` dihedral angles in
            degrees for residues with a rotatable ``CB-CG`` bond. When ``None``,
            canonical residue-specific ``chi2`` values are used.

    Returns:
        `PairedVariantBundle` holding the unmutated parent copy, primary
        selected variant, ranked `RotamerProposal` tuple, and chromophore
        linkage audit reports.

    Raises:
        ValueError: If the mutation is invalid, targets the chromophore,
            mismatches the wild-type residue, lacks required backbone atoms, or
            either chromophore covalent linkage fails audit.
    """

    if not isinstance(parent, Structure):
        msg = f"parent must be a Structure, got {type(parent).__name__}"
        raise ValueError(msg)
    spec = parse_point_mutation(mutation) if isinstance(mutation, str) else mutation
    if not isinstance(spec, PointMutationSpec):
        msg = f"mutation must be str or PointMutationSpec, got {type(mutation).__name__}"
        raise ValueError(msg)
    if not isinstance(chain_id, str) or not chain_id.strip():
        msg = f"chain_id must be a nonblank string, got {chain_id!r}"
        raise ValueError(msg)

    target_chain = spec.chain_id if spec.chain_id is not None else chain_id.strip()
    number_map = _coerce_residue_map(residue_map, chain_id=target_chain)

    parent_copy = parent.copy()
    parent_audit: ChromophoreLinkageReport | None = None
    if chromophore_resname is not None:
        parent_audit = audit_chromophore_linkages(
            parent_copy,
            chromophore_resname=chromophore_resname,
            chain_id=target_chain,
        )

    target_res = number_map.resolve_residue(
        parent_copy,
        spec,
        chain_id=target_chain,
        chromophore_resname=chromophore_resname,
    )
    resolved_key = target_res.key

    amap = target_res.atom_map()
    missing_bb = [name for name in ("N", "CA", "C") if name not in amap]
    if missing_bb:
        msg = (
            f"target residue {resolved_key} is missing backbone atoms required for "
            f"side-chain reconstruction: {missing_bb}"
        )
        raise ValueError(msg)

    preserved_atoms: list[AtomRecord] = []
    preserved_names: list[str] = []
    for bb_name in _BACKBONE_HEAVY_NAMES:
        atom = amap.get(bb_name)
        if atom is not None:
            preserved_atoms.append(atom)
            preserved_names.append(bb_name)
    if spec.target_aa3 != "PRO":
        for h_name in _BACKBONE_AMIDE_H_NAMES:
            atom = amap.get(h_name)
            if atom is not None:
                preserved_atoms.append(atom)
                preserved_names.append(h_name)
    for ha_name in _BACKBONE_ALPHA_H_NAMES:
        atom = amap.get(ha_name)
        if atom is not None:
            preserved_atoms.append(atom)
            preserved_names.append(ha_name)

    backbone_heavy_coords = {
        name: amap[name].position.copy() for name in ("N", "CA", "C")
    }
    if "O" in amap:
        backbone_heavy_coords["O"] = amap["O"].position.copy()
    backbone_heavy_records = {
        atom.name: atom for atom in preserved_atoms if atom.element != "H"
    }

    # Build a single O(N) cKDTree over all environment heavy atoms outside the mutated residue.
    env_coords_list: list[np.ndarray] = []
    env_elements: list[str] = []
    for chain in parent_copy.chains:
        for res in chain.residues:
            if res is target_res:
                continue
            for atom in res.atoms:
                if atom.element != "H":
                    env_coords_list.append(atom.position)
                    env_elements.append(atom.element)
    env_coords = (
        np.asarray(env_coords_list, dtype=np.float64)
        if env_coords_list
        else np.empty((0, 3), dtype=np.float64)
    )
    env_tree = cKDTree(env_coords) if env_coords.shape[0] > 0 else None

    torsion_spec = _ROTAMER_TORSION_SPECS[spec.target_aa3]
    chi_tuples: list[tuple[float, ...]]
    if torsion_spec.chi1_atoms is None:
        chi_tuples = [()]
    else:
        chi1_vals = _validate_angle_sequence(candidate_chi1_deg, "candidate_chi1_deg")
        if torsion_spec.chi2_atoms is None:
            chi_tuples = [(chi1,) for chi1 in chi1_vals]
        else:
            chi2_vals = (
                torsion_spec.default_chi2_deg
                if candidate_chi2_deg is None
                else _validate_angle_sequence(candidate_chi2_deg, "candidate_chi2_deg")
            )
            chi_tuples = [(chi1, chi2) for chi1 in chi1_vals for chi2 in chi2_vals]

    # Build the mutated template structure once (including renumber_serials and infer_bonds).
    first_sidechain = _build_sidechain_coords(
        backbone_heavy_coords,
        spec.target_aa3,
        chi_tuples[0],
    )
    template_struct = _clone_structure_fast(parent_copy)
    mut_res = _find_residue_on_chain(template_struct, resolved_key)
    if mut_res is None:
        msg = f"internal error: mutated residue {resolved_key} disappeared during copy"
        raise ValueError(msg)

    mut_loc: tuple[int, int] | None = None
    for chain_idx, chain in enumerate(template_struct.chains):
        for res_idx, residue in enumerate(chain.residues):
            if residue is mut_res:
                mut_loc = (chain_idx, res_idx)
                break
        if mut_loc is not None:
            break
    if mut_loc is None:
        msg = f"internal error: mutated residue {resolved_key} location was not found"
        raise ValueError(msg)

    template_atoms: list[AtomRecord] = []
    for bb_atom in preserved_atoms:
        template_atoms.append(
            AtomRecord(
                name=bb_atom.name,
                element=bb_atom.element,
                position=bb_atom.position.copy(),
                serial=bb_atom.serial,
                altloc="",
                occupancy=bb_atom.occupancy,
                b_factor=bb_atom.b_factor,
                is_hetatm=bb_atom.is_hetatm,
                formal_charge=bb_atom.formal_charge,
            )
        )
    sidechain_offset = len(template_atoms)
    for sc_name, sc_elem, sc_pos in first_sidechain:
        template_atoms.append(
            AtomRecord(
                name=sc_name,
                element=sc_elem,
                position=sc_pos.copy(),
                serial=0,
                altloc="",
                occupancy=1.0,
                b_factor=amap["CA"].b_factor,
                is_hetatm=mut_res.is_hetatm,
                formal_charge=0,
            )
        )

    mut_res.name = spec.target_aa3
    mut_res.variant = None
    mut_res.atoms = template_atoms

    # Drop any cross-link referencing a side-chain atom removed by mutation.
    valid_mut_names = {a.name for a in template_atoms}
    template_struct.cross_links = [
        link
        for link in template_struct.cross_links
        if (link.atom1[:3] != resolved_key or link.atom1[3] in valid_mut_names)
        and (link.atom2[:3] != resolved_key or link.atom2[3] in valid_mut_names)
    ]
    template_struct.renumber_serials()
    template_struct.bonds = []
    template_struct.infer_bonds()
    template_h_bonds = _mutated_residue_h_bonds(mut_res.atoms)
    has_preserved_h = any(atom.element == "H" for atom in preserved_atoms)

    scored_proposals: list[tuple[tuple[float, int, float, int], RotamerProposal]] = []
    for order_idx, chi_angles in enumerate(chi_tuples):
        sidechain_built = (
            first_sidechain
            if order_idx == 0
            else _build_sidechain_coords(
                backbone_heavy_coords,
                spec.target_aa3,
                chi_angles,
            )
        )
        min_dist, clash_score, hbond_count = _score_rotamer_geometry(
            sidechain_built,
            backbone_heavy_records,
            spec.target_aa3,
            env_tree,
            env_coords,
            env_elements,
        )

        if order_idx == 0:
            variant_struct = template_struct
        else:
            sc_positions = [sc_pos for _, _, sc_pos in sidechain_built]
            variant_struct = _clone_structure_fast(
                template_struct,
                mutated_loc=mut_loc,
                sidechain_offset=sidechain_offset,
                sidechain_positions=sc_positions,
            )
            if has_preserved_h:
                cand_mut_res = variant_struct.chains[mut_loc[0]].residues[mut_loc[1]]
                if _mutated_residue_h_bonds(cand_mut_res.atoms) != template_h_bonds:
                    variant_struct.bonds = []
                    variant_struct.infer_bonds()

        proposal = RotamerProposal(
            chi_angles_deg=chi_angles,
            structure=variant_struct,
            min_nonbonded_distance_angstrom=min_dist,
            steric_clash_score=clash_score,
            hbond_candidate_count=hbond_count,
        )
        # Rank by lowest clash score first, then most H-bond candidates, then clearance.
        rank_key = (
            round(clash_score, 12),
            -hbond_count,
            -min_dist if math.isfinite(min_dist) else float("-inf"),
            order_idx,
        )
        scored_proposals.append((rank_key, proposal))

    scored_proposals.sort(key=lambda item: item[0])
    ranked_proposals = tuple(proposal for _, proposal in scored_proposals)
    selected = ranked_proposals[0]

    variant_audit: ChromophoreLinkageReport | None = None
    if chromophore_resname is not None:
        variant_audit = audit_chromophore_linkages(
            selected.structure,
            chromophore_resname=chromophore_resname,
            chain_id=target_chain,
        )

    return PairedVariantBundle(
        mutation=spec,
        resolved_residue_key=resolved_key,
        parent=parent_copy,
        variant=selected.structure,
        selected_rotamer=selected,
        rotamer_proposals=ranked_proposals,
        preserved_backbone_atoms=tuple(preserved_names),
        parent_chromophore_audit=parent_audit,
        variant_chromophore_audit=variant_audit,
    )


@dataclass(frozen=True)
class PocketProtonationCandidate:
    """Explicit combination of pocket residue protonation and tautomer assignments.

    Attributes:
        assignments: Immutable mapping from ``(chain_id, resid, insertion_code)``
            to normalized protonation variant name (for example ``"HID"`` or
            ``"GLH"``).
        baseline_states: Immutable mapping from residue key to normalized state
            name observed in the input structure.
        net_formal_charge_delta: Integer change in total formal charge relative
            to the input structure's pocket residue states.
        pocket_formal_charge: Total integer formal charge of the assigned pocket
            residues.
        provenance_tag: Deterministic string tag naming the tautomer and
            protonation assignment hypothesis.
    """

    assignments: Mapping[ResidueKey, str]
    baseline_states: Mapping[ResidueKey, str]
    net_formal_charge_delta: int
    pocket_formal_charge: int
    provenance_tag: str

    def apply_to_structure(self, structure: Structure) -> Structure:
        """Return a deep copy of ``structure`` labeled with this candidate's states.

        Args:
            structure: Input `Structure` whose pocket residues will be relabeled.

        Returns:
            New `Structure` copy with ``residue.name`` and ``residue.variant``
            updated for each assigned pocket residue.

        Raises:
            ValueError: If any assigned residue key is absent from ``structure``.
        """

        work = structure.copy()
        for key, state in self.assignments.items():
            residue = _find_residue_on_chain(work, key)
            if residue is None:
                msg = f"pocket residue {key} not found in structure"
                raise ValueError(msg)
            residue.name = state
            residue.variant = state
        return work


def _format_residue_tag(key: ResidueKey, state: str) -> str:
    """Format a single residue protonation assignment for provenance tags."""

    chain_id, resid, icode = key
    return f"{chain_id}:{resid}{icode}={state}"


def enumerate_pocket_protonation_states(
    structure: Structure,
    pocket_residues: Mapping[tuple[str, int] | tuple[str, int, str], Sequence[str]],
) -> tuple[PocketProtonationCandidate, ...]:
    """Enumerate explicit combinations of pocket protonation and tautomer states.

    Validates each residue against ``structure``, normalizes CHARMM/AMBER state
    aliases via `VARIANT_ALIASES`, checks chemical compatibility with the
    underlying canonical amino acid, and returns all Cartesian combinations with
    exact formal charge deltas and deterministic provenance tags.

    Args:
        structure: Biomolecular `Structure` containing the pocket residues.
        pocket_residues: Mapping from ``(chain_id, resid)`` or
            ``(chain_id, resid, insertion_code)`` to candidate protonation or
            tautomer names (for example ``{("A", 147): ("HID", "HIE", "HIP"),
            ("A", 221): ("GLU", "GLH")}``).

    Returns:
        Tuple of `PocketProtonationCandidate` instances in deterministic sorted
        residue-key order.

    Raises:
        ValueError: If ``pocket_residues`` is empty, any residue is absent, or
            any candidate state is unrecognized, duplicated, or incompatible
            with the residue's canonical amino acid.
    """

    if not isinstance(structure, Structure):
        msg = f"structure must be a Structure, got {type(structure).__name__}"
        raise ValueError(msg)
    if not isinstance(pocket_residues, Mapping) or not pocket_residues:
        msg = "pocket_residues must be a non-empty mapping"
        raise ValueError(msg)

    normalized_specs: list[tuple[ResidueKey, str, int, tuple[str, ...]]] = []
    seen_keys: set[ResidueKey] = set()

    for raw_key, raw_states in pocket_residues.items():
        res_key = _normalize_residue_key(raw_key)
        if res_key in seen_keys:
            msg = f"duplicate pocket residue key {res_key!r}"
            raise ValueError(msg)
        seen_keys.add(res_key)

        residue = _find_residue_on_chain(structure, res_key)
        if residue is None:
            msg = f"pocket residue {res_key} was not found in structure"
            raise ValueError(msg)

        base_upper = residue.name.strip().upper()
        base_state = VARIANT_ALIASES.get(base_upper, base_upper)
        base_canon = canonical_amino_acid(base_state)
        if base_canon is None or base_state not in RESIDUE_FORMAL_CHARGES:
            msg = (
                f"pocket residue {res_key} has unsupported baseline state "
                f"{residue.name!r} for protonation enumeration"
            )
            raise ValueError(msg)
        base_charge = int(round(RESIDUE_FORMAL_CHARGES[base_state]))

        if isinstance(raw_states, (str, bytes)):
            msg = (
                f"candidate states for {res_key} must be a sequence of state names, "
                f"not a bare string {raw_states!r}"
            )
            raise ValueError(msg)
        states_list: list[str] = []
        seen_states: set[str] = set()
        for raw_state in raw_states:
            if not isinstance(raw_state, str) or not raw_state.strip():
                msg = f"candidate state for {res_key} must be a nonblank string, got {raw_state!r}"
                raise ValueError(msg)
            norm_state = VARIANT_ALIASES.get(raw_state.strip().upper(), raw_state.strip().upper())
            if norm_state not in RESIDUE_FORMAL_CHARGES:
                msg = f"unsupported protonation state {raw_state!r} for residue {res_key}"
                raise ValueError(msg)
            state_canon = canonical_amino_acid(norm_state)
            if state_canon != base_canon:
                msg = (
                    f"protonation state {norm_state!r} (canonical {state_canon!r}) is "
                    f"incompatible with residue {res_key} ({base_state}, canonical {base_canon!r})"
                )
                raise ValueError(msg)
            if norm_state in seen_states:
                msg = f"duplicate normalized protonation state {norm_state!r} for {res_key}"
                raise ValueError(msg)
            seen_states.add(norm_state)
            states_list.append(norm_state)

        if not states_list:
            msg = f"candidate states for {res_key} must be non-empty"
            raise ValueError(msg)
        normalized_specs.append((res_key, base_state, base_charge, tuple(states_list)))

    normalized_specs.sort(key=lambda item: item[0])
    ordered_keys = [item[0] for item in normalized_specs]
    baseline_map = MappingProxyType({item[0]: item[1] for item in normalized_specs})
    baseline_total_charge = sum(item[2] for item in normalized_specs)
    state_axes = [item[3] for item in normalized_specs]

    candidates: list[PocketProtonationCandidate] = []
    for combo in itertools.product(*state_axes):
        assignment_dict = dict(zip(ordered_keys, combo, strict=True))
        pocket_charge = sum(int(round(RESIDUE_FORMAL_CHARGES[state])) for state in combo)
        delta_charge = pocket_charge - baseline_total_charge
        tag = ",".join(
            _format_residue_tag(key, state)
            for key, state in zip(ordered_keys, combo, strict=True)
        )
        candidates.append(
            PocketProtonationCandidate(
                assignments=MappingProxyType(assignment_dict),
                baseline_states=baseline_map,
                net_formal_charge_delta=delta_charge,
                pocket_formal_charge=pocket_charge,
                provenance_tag=tag,
            )
        )
    return tuple(candidates)


@dataclass(frozen=True)
class NestedQMRegionSpec:
    """Specification for one level of an identical-frame nested QM partition.

    Attributes:
        name: Unique nonblank label for this QM region (for example ``"Q0"``).
        atom_indices: Canonical sorted tuple of zero-based frame atom indices
            included in the QM region.
        charge: Optional integer net QM charge in elementary charge units. When
            ``None``, inferred from the rounded sum of MM charges on
            ``atom_indices`` within ``charge_tolerance``.
        spin: Nonnegative integer spin excess ``N_alpha - N_beta``.
        required_groups: Optional MM group IDs required in the embedding shell
            for this region regardless of cutoff distance.
        description: Optional human-readable description of this QM shell.
    """

    name: str
    atom_indices: tuple[int, ...]
    charge: int | None = None
    spin: int = 0
    required_groups: tuple[int, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            msg = f"region name must be a nonblank string, got {self.name!r}"
            raise ValueError(msg)
        if isinstance(self.atom_indices, (str, bytes)):
            msg = "atom_indices must be a sequence of integers, not str or bytes"
            raise ValueError(msg)
        raw_indices = [_require_int(i, "atom_index") for i in self.atom_indices]
        if not raw_indices:
            msg = f"region {self.name!r} must include at least one atom index"
            raise ValueError(msg)
        if any(i < 0 for i in raw_indices):
            msg = f"region {self.name!r} contains negative atom indices"
            raise ValueError(msg)
        unique_sorted = tuple(sorted(set(raw_indices)))
        if len(unique_sorted) != len(raw_indices):
            msg = f"region {self.name!r} contains duplicate atom indices"
            raise ValueError(msg)

        charge_val = None if self.charge is None else _require_int(self.charge, "charge")
        spin_val = _require_int(self.spin, "spin")
        if spin_val < 0:
            msg = f"spin must be nonnegative, got {spin_val}"
            raise ValueError(msg)

        if isinstance(self.required_groups, (str, bytes)):
            msg = "required_groups must be a sequence of integer group IDs"
            raise ValueError(msg)
        req_groups = tuple(
            dict.fromkeys(_require_int(g, "required_group") for g in self.required_groups)
        )

        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "atom_indices", unique_sorted)
        object.__setattr__(self, "charge", charge_val)
        object.__setattr__(self, "spin", spin_val)
        object.__setattr__(self, "required_groups", req_groups)


@dataclass(frozen=True)
class CovalentCutBond:
    """One covalent bond crossing a QM/MM boundary and its capping link atom.

    Attributes:
        qm_atom_index: Zero-based frame index of the QM boundary atom.
        mm_host_index: Zero-based frame index of the bonded MM host atom.
        qm_element: Canonical element symbol of the QM boundary atom.
        mm_host_element: Canonical element symbol of the MM host atom.
        link_element: Element symbol of the capping link atom (``"H"``).
        link_distance_angstrom: Placement distance from ``qm_atom_index`` in
            Angstrom.
        link_position_angstrom: Read-only ``(3,)`` float64 coordinate of the
            link atom in Angstrom.
        original_mm_host_charge: Original MM partial charge on
            ``mm_host_index`` prior to neutralization or shifting.
        redistributed_mm_indices: Zero-based frame indices of remaining MM group
            atoms that received shifted charge under ``charge_scheme="shift"``.
    """

    qm_atom_index: int
    mm_host_index: int
    qm_element: str
    mm_host_element: str
    link_element: str
    link_distance_angstrom: float
    link_position_angstrom: np.ndarray
    original_mm_host_charge: float
    redistributed_mm_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        pos = np.array(self.link_position_angstrom, dtype=np.float64, copy=True, order="C")
        if pos.shape != (3,) or not np.all(np.isfinite(pos)):
            msg = f"link_position_angstrom must be finite shape (3,), got {pos.shape}"
            raise ValueError(msg)
        pos.setflags(write=False)
        object.__setattr__(self, "link_position_angstrom", pos)


def _charge_sum(values: Iterable[float]) -> float:
    """Sum charges in float64 and reject overflow even for finite inputs."""
    try:
        total = math.fsum(values)
    except OverflowError as exc:
        raise ValueError("charge sum must be finite") from exc
    if not math.isfinite(total):
        raise ValueError("charge sum must be finite")
    return total


def _full_model_charge_delta(qm_charge: int, mm_pool: float, frame: float) -> float:
    """Preserve a small change when rounding QM plus MM first would erase it."""
    return _charge_sum((qm_charge, mm_pool, -frame))


@dataclass(frozen=True)
class ActiveChargeContact:
    """The closest nonzero MM charge to one kind of QM site.

    Exactly one of ``qm_atom_index`` and ``cut_bond`` is set.

    Attributes:
        distance_angstrom: Distance in Angstrom. Zero means coincident sites.
        charge: Signed MM charge in e after boundary treatment.
        mm_frame_index: Zero-based frame index of the MM atom.
        qm_atom_index: Zero-based frame index of a real QM atom, or ``None`` for
            a link hydrogen.
        cut_bond: ``(qm_atom_index, mm_host_index)`` pair capped by a link
            hydrogen, or ``None`` for a real QM atom.
    """

    distance_angstrom: float
    charge: float
    mm_frame_index: int
    qm_atom_index: int | None
    cut_bond: tuple[int, int] | None


@dataclass(frozen=True)
class NearestActiveCharges:
    """Closest nonzero MM charges to the real and link atoms of a QM region.

    Attributes:
        qm_atom: Closest contact of any real QM atom, or ``None`` when the
            selected field has no nonzero charge.
        link_atom: Closest contact of any link hydrogen, or ``None`` when the
            region has no cut bond or the selected field has no nonzero
            charge.
    """

    qm_atom: ActiveChargeContact | None
    link_atom: ActiveChargeContact | None


@dataclass(frozen=True)
class ExtractedQMRegion:
    """Ready-to-run QM/MM partition and finite embedding shell on a single frame.

    Attributes:
        name: Region label (for example ``"Q0"``, ``"Q1"``, or ``"Q2"``).
        qm_atom_indices: Canonical sorted zero-based frame indices of QM atoms.
        cut_bonds: Sorted ``(qm_atom_index, mm_host_index)`` pairs crossing the
            QM/MM boundary.
        cut_bond_details: Detailed `CovalentCutBond` records aligned with
            ``cut_bonds``.
        link_atom_positions_angstrom: Read-only float64 array of shape
            ``(n_links, 3)`` in Angstrom aligned with ``cut_bonds``.
        qm_system: Validated `MolecularSystem` in Bohr containing QM atoms
            followed by capping link hydrogens.
        point_charge_field: Selected finite `PointChargeField` in Bohr
            (identical to ``embedding_shell.field``).
        embedding_shell: Finite whole-group `EmbeddingShell` returned by
            `select_embedding_shell`.
        mm_pool_frame_indices: Zero-based frame indices corresponding to each
            row of the pre-cutoff MM point-charge pool (strictly disjoint from
            ``qm_atom_indices``).
        selected_mm_frame_indices: Zero-based frame indices corresponding to
            each row selected into ``embedding_shell``.
        charge_scheme: Boundary MM host charge treatment (``"shift"`` or
            ``"zero_host"``).
        excluded_qm_charge_sum: Float64 sum of supplied MM charges on
            excluded QM atoms.
        zeroed_host_charge_sum: Float64 sum of unique MM host charges dropped
            without redistribution (``0.0`` under ``"shift"``).
        total_mm_pool_charge: Float64 sum of all post-treatment MM pool
            charges prior to cutoff selection.
        total_frame_charge: Float64 sum of the MM charges supplied by the caller,
            including any edits made before extraction.
        mm_shell_net_charge: Float64 net charge of ``embedding_shell``.
        charge_conservation_residual: Classical MM accounting residual in e.
            Add the excluded and discarded charges back to the MM pool and
            subtract the input frame charge. Its magnitude is at most 1e-12 e
            on extraction. This check is independent of the QM charge.
        cutoff_bohr: Inclusive whole-group selection cutoff in Bohr.
        imaging_convention: Provenance tag naming the frame imaging convention.
    """

    name: str
    qm_atom_indices: tuple[int, ...]
    cut_bonds: tuple[tuple[int, int], ...]
    cut_bond_details: tuple[CovalentCutBond, ...]
    link_atom_positions_angstrom: np.ndarray
    qm_system: MolecularSystem
    point_charge_field: PointChargeField
    embedding_shell: EmbeddingShell
    mm_pool_frame_indices: tuple[int, ...]
    selected_mm_frame_indices: tuple[int, ...]
    charge_scheme: Literal["shift", "zero_host"]
    excluded_qm_charge_sum: float
    zeroed_host_charge_sum: float
    total_mm_pool_charge: float
    total_frame_charge: float
    mm_shell_net_charge: float
    charge_conservation_residual: float
    cutoff_bohr: float
    imaging_convention: str

    def __post_init__(self) -> None:
        links = np.array(
            self.link_atom_positions_angstrom,
            dtype=np.float64,
            copy=True,
            order="C",
        )
        if links.ndim != 2 or links.shape != (len(self.cut_bonds), 3):
            msg = (
                f"link_atom_positions_angstrom must have shape {(len(self.cut_bonds), 3)}, "
                f"got {links.shape}"
            )
            raise ValueError(msg)
        if not np.all(np.isfinite(links)):
            msg = "link_atom_positions_angstrom must contain only finite values"
            raise ValueError(msg)
        links.setflags(write=False)
        object.__setattr__(self, "link_atom_positions_angstrom", links)
        if not all(
            math.isfinite(value)
            for value in (
                self.full_model_charge_delta,
                self.qm_charge_delta,
                self.full_model_charge,
                self.selected_model_charge,
                self.selection_charge_delta,
            )
        ):
            raise ValueError(f"model charges for region {self.name!r} must be finite")

    @property
    def qm_charge_delta(self) -> float:
        """Return the integer QM charge minus the removed MM partial charges, in e."""
        return self.qm_system.charge - self.excluded_qm_charge_sum

    @property
    def full_model_charge(self) -> float:
        """Return the QM charge plus the entire treated MM pool before cutoff, in e."""
        return self.qm_system.charge + self.total_mm_pool_charge

    @property
    def full_model_charge_delta(self) -> float:
        """Return the pre-cutoff model charge minus the supplied frame charge, in e.

        Discarding host charges under ``zero_host`` can offset the QM replacement.
        """
        return _full_model_charge_delta(
            self.qm_system.charge, self.total_mm_pool_charge, self.total_frame_charge
        )

    @property
    def selected_model_charge(self) -> float:
        """Return the QM charge plus the selected finite MM shell charge, in e."""
        return self.qm_system.charge + self.mm_shell_net_charge

    @property
    def selection_charge_delta(self) -> float:
        """Return the selected MM charge minus the entire treated MM pool charge, in e."""
        return self.mm_shell_net_charge - self.total_mm_pool_charge

    def as_qc_inputs(self) -> tuple[MolecularSystem, PointChargeField, EmbeddingShell]:
        """Return the ready-to-run ``(MolecularSystem, PointChargeField, EmbeddingShell)`` tuple."""

        return (self.qm_system, self.point_charge_field, self.embedding_shell)

    def nearest_active_charges(self) -> NearestActiveCharges:
        """Find the closest nonzero selected MM charge to the real and link atoms.

        Searches ``point_charge_field`` as it stands, after boundary treatment
        and group selection. Zeroed hosts and other exact zeros are skipped.
        Every other charge counts, however small, so inspect ``charge`` when a
        redistribution nearly cancels. Omitted groups and periodic images are
        not searched. The result is a distance report and sets no safety limit.

        Distances are CPU float64 from the stored Bohr coordinates. Exactly
        equal values choose the smaller MM frame index, then the earlier QM atom
        or cut bond. Unit conversion can round two equal Angstrom distances
        apart, which leaves the smaller stored value first.

        Returns:
            Separate contacts for real QM atoms and link hydrogens.

        Raises:
            ValueError: If the field or molecule no longer matches the recorded
                atom indices, or if every distance in a category overflows float64.
        """

        field = self.point_charge_field
        sites = self.qm_system.positions_bohr
        n_real = len(self.qm_atom_indices)
        n_sites = n_real + len(self.cut_bonds)
        if field.n_charges != len(self.selected_mm_frame_indices) or len(sites) != n_sites:
            msg = f"region {self.name!r} field or molecule does not match its atom indices"
            raise ValueError(msg)

        # Each entry is (distance in Bohr, field row, QM site). Selected rows follow
        # frame order, so comparing tuples also settles ties.
        best: list[tuple[float, int, int] | None] = [None, None]
        with np.errstate(over="ignore"):
            for start in range(0, field.n_charges, _CONTACT_BLOCK_ROWS):
                block = slice(start, start + _CONTACT_BLOCK_ROWS)
                active = np.flatnonzero(field.charges[block])
                if not active.size:
                    continue
                coords = field.coords_bohr[block][active]
                for site, position in enumerate(sites):
                    # Squaring could turn a tiny separation into zero. Scaled norms do not.
                    distances = np.hypot.reduce(coords - position, axis=1)
                    row = int(np.argmin(distances))
                    found = (float(distances[row]), start + int(active[row]), site)
                    kind = int(site >= n_real)
                    previous = best[kind]
                    if previous is None or found < previous:
                        best[kind] = found

        contacts: list[ActiveChargeContact | None] = []
        for found in best:
            if found is None:
                contacts.append(None)
                continue
            distance, row, site = found
            if not math.isfinite(distance):
                msg = f"region {self.name!r} QM to MM distances overflow float64"
                raise ValueError(msg)
            is_link = site >= n_real
            contacts.append(
                ActiveChargeContact(
                    distance_angstrom=distance * BOHR_TO_ANGSTROM,
                    charge=float(field.charges[row]),
                    mm_frame_index=self.selected_mm_frame_indices[row],
                    qm_atom_index=None if is_link else self.qm_atom_indices[site],
                    cut_bond=self.cut_bonds[site - n_real] if is_link else None,
                )
            )
        qm_atom, link_atom = contacts
        return NearestActiveCharges(qm_atom=qm_atom, link_atom=link_atom)


def _contiguous_residue_group_ids(
    residue_keys: Sequence[ResidueKey],
    residue_names: Sequence[str],
) -> tuple[int, ...]:
    """Assign integer group IDs to contiguous residue runs so waters stay intact."""

    group_ids: list[int] = []
    current_group = -1
    prev_sig: tuple[ResidueKey, str] | None = None
    for res_key, res_name in zip(residue_keys, residue_names, strict=True):
        sig = (res_key, res_name.strip().upper())
        if sig != prev_sig:
            current_group += 1
            prev_sig = sig
        group_ids.append(current_group)
    return tuple(group_ids)


def _link_distance_for_element(qm_element: str) -> float:
    """Return deterministic link-hydrogen bond length in Angstrom for qm_element."""

    if qm_element in LINK_HYDROGEN_BOND_LENGTHS_ANGSTROM:
        return LINK_HYDROGEN_BOND_LENGTHS_ANGSTROM[qm_element]
    return covalent_radius_from_symbol(qm_element) + covalent_radius_from_symbol("H")


def extract_nested_qm_regions(
    positions_angstrom: Sequence[Sequence[float]] | np.ndarray,
    atom_elements: Sequence[str],
    atom_names: Sequence[str],
    residue_keys: Sequence[tuple[str, int] | tuple[str, int, str]],
    residue_names: Sequence[str],
    mm_charges: Sequence[float] | np.ndarray,
    bonds: Sequence[tuple[int, int]] | np.ndarray,
    region_specs: Sequence[NestedQMRegionSpec],
    *,
    group_ids: Sequence[int] | np.ndarray | None = None,
    cutoff_bohr: float | None = None,
    cutoff_angstrom: float | None = None,
    required_groups: Sequence[int] | np.ndarray = (),
    charge_scheme: Literal["shift", "zero_host"] = "shift",
    charge_tolerance: float = 1.0e-3,
    max_full_model_charge_delta: float | None = None,
    anchor_mode: Literal["qm_region", "core"] = "qm_region",
    include_nuc_mm: bool = True,
    imaging_convention: str = "unwrapped_same_frame",
) -> tuple[ExtractedQMRegion, ...]:
    """Extract strictly nested QM regions and finite whole-group embedding shells.

    Enforces strict set inclusion across ``region_specs`` (for example
    ``Q0 subset Q1 subset Q2``) on one identical frame, places deterministic
    link hydrogens along every covalent QM/MM cut bond, neutralizes or shifts
    cut MM host charges within each host's charge group, excludes all QM atoms
    from the MM point-charge pool, converts coordinates to Bohr with
    `BOHR_TO_ANGSTROM`, and delegates finite whole-group selection directly to
    `select_embedding_shell`.

    Args:
        positions_angstrom: ``(n_atoms, 3)`` float64 frame coordinates in
            Angstrom.
        atom_elements: Element symbol for each frame atom.
        atom_names: Atom name for each frame atom.
        residue_keys: ``(chain_id, resid)`` or ``(chain_id, resid, icode)``
            identifier for each frame atom.
        residue_names: Residue name for each frame atom.
        mm_charges: ``(n_atoms,)`` classical partial charges in elementary
            charge units ``e``.
        bonds: Covalent bond pairs ``(i, j)`` indexing the frame atoms.
        region_specs: Ordered sequence of `NestedQMRegionSpec` definitions
            satisfying strict nested set inclusion ``spec[k] < spec[k + 1]``.
        group_ids: Optional one-dimensional integer group labels of length
            ``n_atoms``. When ``None``, contiguous residue runs receive distinct
            integer group IDs so every water and side chain remains intact.
        cutoff_bohr: Inclusive whole-group selection cutoff in Bohr. Mutually
            exclusive with ``cutoff_angstrom``. Defaults to ``16.0`` Angstrom
            converted to Bohr when neither cutoff argument is provided.
        cutoff_angstrom: Optional inclusive whole-group selection cutoff in
            Angstrom converted to Bohr. Mutually exclusive with ``cutoff_bohr``.
        required_groups: Optional global MM group IDs to retain regardless of
            cutoff whenever those groups still have MM atoms outside the QM
            region.
        charge_scheme: Boundary MM host charge treatment, either ``"shift"``
            (redistribute host charge equally over remaining non-host MM atoms
            in the same group) or ``"zero_host"`` (zero host charge without
            redistribution).
        charge_tolerance: Maximum deviation allowed when inferring integer QM
            charge from excluded MM charges if ``spec.charge`` is ``None``.
        max_full_model_charge_delta: Optional finite, nonnegative bound in e
            on the absolute change from the supplied frame charge to the QM
            charge plus the entire treated MM pool. Includes discarded host
            charges and excludes cutoff effects. Equality passes. By default
            no bound is applied. The check never adjusts charges.
        anchor_mode: Anchor coordinates passed to `select_embedding_shell`,
            either ``"qm_region"`` (each region's QM plus link positions) or
            ``"core"`` (first nested region's QM positions).
        include_nuc_mm: Forwarded to `PointChargeField`.
        imaging_convention: Nonblank provenance label documenting the frame
            imaging convention.

    Returns:
        Tuple of `ExtractedQMRegion` instances aligned with ``region_specs``.

    Raises:
        ValueError: If any array shape, charge, bond, group ID, nesting order,
            boundary cut, or charge conservation check fails.
    """

    if np.iscomplexobj(positions_angstrom):
        msg = "positions_angstrom must be real-valued"
        raise ValueError(msg)
    raw_pos = np.asarray(positions_angstrom)
    if raw_pos.dtype == np.bool_ or not np.issubdtype(raw_pos.dtype, np.number):
        msg = f"positions_angstrom must be numeric, got dtype {raw_pos.dtype}"
        raise ValueError(msg)
    coords_a = np.array(raw_pos, dtype=np.float64, copy=True, order="C")
    if coords_a.ndim != 2 or coords_a.shape[1] != 3 or coords_a.shape[0] == 0:
        msg = f"positions_angstrom must have non-empty shape (n_atoms, 3), got {coords_a.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(coords_a)):
        msg = "positions_angstrom must contain only finite values"
        raise ValueError(msg)
    n_atoms = int(coords_a.shape[0])

    if isinstance(atom_elements, (str, bytes)) or isinstance(atom_names, (str, bytes)):
        msg = "atom_elements and atom_names must be sequences of strings, not bare strings"
        raise ValueError(msg)
    if isinstance(residue_names, (str, bytes)) or isinstance(residue_keys, (str, bytes)):
        msg = "residue_keys and residue_names must be sequences, not bare strings"
        raise ValueError(msg)
    if (
        len(atom_elements) != n_atoms
        or len(atom_names) != n_atoms
        or len(residue_keys) != n_atoms
        or len(residue_names) != n_atoms
    ):
        msg = (
            "atom_elements, atom_names, residue_keys, and residue_names must all "
            f"have length {n_atoms}"
        )
        raise ValueError(msg)
    elem_list = [
        normalize_element(str(el), str(aname), str(rname))
        for el, aname, rname in zip(atom_elements, atom_names, residue_names, strict=True)
    ]
    norm_res_keys = tuple(_normalize_residue_key(key) for key in residue_keys)
    norm_res_names = tuple(str(name).strip() for name in residue_names)

    if np.iscomplexobj(mm_charges):
        msg = "mm_charges must be real-valued"
        raise ValueError(msg)
    raw_q = np.asarray(mm_charges)
    if raw_q.dtype == np.bool_ or not np.issubdtype(raw_q.dtype, np.number):
        msg = f"mm_charges must be numeric, got dtype {raw_q.dtype}"
        raise ValueError(msg)
    charges = np.array(raw_q, dtype=np.float64, copy=True, order="C")
    if charges.shape != (n_atoms,) or not np.all(np.isfinite(charges)):
        msg = f"mm_charges must have finite shape {(n_atoms,)}, got {charges.shape}"
        raise ValueError(msg)

    if charge_scheme not in {"shift", "zero_host"}:
        msg = f"charge_scheme must be 'shift' or 'zero_host', got {charge_scheme!r}"
        raise ValueError(msg)
    if anchor_mode not in {"qm_region", "core"}:
        msg = f"anchor_mode must be 'qm_region' or 'core', got {anchor_mode!r}"
        raise ValueError(msg)
    if not isinstance(imaging_convention, str) or not imaging_convention.strip():
        msg = f"imaging_convention must be a nonblank string, got {imaging_convention!r}"
        raise ValueError(msg)
    imaging_tag = imaging_convention.strip()
    tol = _require_finite_float(charge_tolerance, "charge_tolerance")
    if tol < 0.0:
        msg = f"charge_tolerance must be nonnegative, got {tol}"
        raise ValueError(msg)
    if max_full_model_charge_delta is not None:
        max_full_model_charge_delta = _require_finite_float(
            max_full_model_charge_delta, "max_full_model_charge_delta"
        )
        if max_full_model_charge_delta < 0:
            raise ValueError("max_full_model_charge_delta must be nonnegative")

    if cutoff_bohr is not None and cutoff_angstrom is not None:
        msg = "specify at most one of cutoff_bohr and cutoff_angstrom"
        raise ValueError(msg)
    if cutoff_angstrom is not None:
        cut_a = _require_finite_float(cutoff_angstrom, "cutoff_angstrom")
        if cut_a < 0.0:
            msg = f"cutoff_angstrom must be nonnegative, got {cut_a}"
            raise ValueError(msg)
        resolved_cutoff_bohr = cut_a / BOHR_TO_ANGSTROM
    elif cutoff_bohr is not None:
        resolved_cutoff_bohr = _require_finite_float(cutoff_bohr, "cutoff_bohr")
        if resolved_cutoff_bohr < 0.0:
            msg = f"cutoff_bohr must be nonnegative, got {resolved_cutoff_bohr}"
            raise ValueError(msg)
    else:
        resolved_cutoff_bohr = _DEFAULT_CUTOFF_BOHR

    # Validate covalent bonds.
    bond_set: set[tuple[int, int]] = set()
    for pair in bonds:
        if isinstance(pair, (str, bytes)):
            msg = f"each bond must contain exactly 2 atom indices, got {pair!r}"
            raise ValueError(msg)
        try:
            pair_len = len(pair)
        except TypeError as exc:
            msg = f"each bond must contain exactly 2 atom indices, got {pair!r}"
            raise ValueError(msg) from exc
        if pair_len != 2:
            msg = f"each bond must contain exactly 2 atom indices, got {pair!r}"
            raise ValueError(msg)
        a_idx = _require_int(pair[0], "bond atom index")
        b_idx = _require_int(pair[1], "bond atom index")
        if a_idx < 0 or a_idx >= n_atoms or b_idx < 0 or b_idx >= n_atoms:
            msg = f"bond ({a_idx}, {b_idx}) is out of range for {n_atoms} atoms"
            raise ValueError(msg)
        if a_idx == b_idx:
            msg = f"self-bond ({a_idx}, {b_idx}) is not allowed"
            raise ValueError(msg)
        bond_set.add((min(a_idx, b_idx), max(a_idx, b_idx)))
    canonical_bonds = sorted(bond_set)

    # Resolve whole-group labels.
    if group_ids is None:
        frame_group_ids = _contiguous_residue_group_ids(norm_res_keys, norm_res_names)
    else:
        raw_groups = np.asarray(group_ids, dtype=object)
        if raw_groups.ndim != 1 or len(raw_groups) != n_atoms:
            msg = f"group_ids must be a 1D integer sequence of length {n_atoms}"
            raise ValueError(msg)
        frame_group_ids = tuple(_require_int(g, "group_id") for g in raw_groups)

    all_frame_groups = set(frame_group_ids)
    raw_req = np.asarray(required_groups, dtype=object)
    if raw_req.ndim != 1:
        msg = "required_groups must be a 1D sequence of integer group IDs"
        raise ValueError(msg)
    global_required_groups = tuple(
        dict.fromkeys(_require_int(g, "required_group") for g in raw_req)
    )
    missing_global_req = sorted(set(global_required_groups) - all_frame_groups)
    if missing_global_req:
        msg = f"required_groups absent from frame group_ids: {missing_global_req}"
        raise ValueError(msg)

    # Validate region_specs and strict nested set inclusion Q0 < Q1 < Q2.
    specs = tuple(region_specs)
    if not specs:
        msg = "region_specs must contain at least one NestedQMRegionSpec"
        raise ValueError(msg)
    seen_names: set[str] = set()
    prev_name: str | None = None
    prev_set: set[int] | None = None
    for spec in specs:
        if not isinstance(spec, NestedQMRegionSpec):
            msg = f"region_specs must contain NestedQMRegionSpec, got {type(spec).__name__}"
            raise ValueError(msg)
        if spec.name in seen_names:
            msg = f"duplicate nested region name {spec.name!r}"
            raise ValueError(msg)
        seen_names.add(spec.name)
        if spec.atom_indices[-1] >= n_atoms:
            msg = (
                f"region {spec.name!r} references atom index {spec.atom_indices[-1]} "
                f"outside frame size {n_atoms}"
            )
            raise ValueError(msg)
        curr_set = set(spec.atom_indices)
        if prev_set is not None and not (prev_set < curr_set):
            msg = (
                f"nested QM regions must satisfy strict set inclusion: "
                f"{prev_name!r} ({len(prev_set)} atoms) is not a strict subset of "
                f"{spec.name!r} ({len(curr_set)} atoms)"
            )
            raise ValueError(msg)
        prev_name = spec.name
        prev_set = curr_set

    total_frame_charge = _charge_sum(charges)
    group_to_frame_atoms: dict[int, list[int]] = {}
    for atom_idx, g_id in enumerate(frame_group_ids):
        group_to_frame_atoms.setdefault(g_id, []).append(atom_idx)

    core_anchors_bohr = coords_a[list(specs[0].atom_indices)] / BOHR_TO_ANGSTROM
    extracted: list[ExtractedQMRegion] = []

    for spec in specs:
        qm_indices = spec.atom_indices
        qm_set = set(qm_indices)

        # Identify every covalent bond crossing the QM/MM boundary.
        cut_pairs: list[tuple[int, int]] = []
        for a_idx, b_idx in canonical_bonds:
            a_in = a_idx in qm_set
            b_in = b_idx in qm_set
            if a_in and not b_in:
                cut_pairs.append((a_idx, b_idx))
            elif b_in and not a_in:
                cut_pairs.append((b_idx, a_idx))
        cut_pairs.sort()

        # Validate cut-bond chemistry and place deterministic link hydrogens first.
        raw_link_specs: list[tuple[int, int, str, str, float, np.ndarray]] = []
        for qm_idx, mm_idx in cut_pairs:
            qm_elem = elem_list[qm_idx]
            mm_elem = elem_list[mm_idx]
            if qm_elem == "H" or mm_elem == "H":
                msg = (
                    f"covalent QM/MM cut bond ({qm_idx}:{qm_elem}, {mm_idx}:{mm_elem}) "
                    f"in region {spec.name!r} cannot involve a hydrogen atom"
                )
                raise ValueError(msg)
            bond_vec = coords_a[mm_idx] - coords_a[qm_idx]
            bond_len = float(np.linalg.norm(bond_vec))
            if not math.isfinite(bond_len) or bond_len < 1e-8:
                msg = (
                    f"degenerate cut bond length between QM atom {qm_idx} and MM host "
                    f"{mm_idx} in region {spec.name!r}"
                )
                raise ValueError(msg)
            link_dist = _link_distance_for_element(qm_elem)
            if abs(bond_len - link_dist) < 1e-8:
                msg = (
                    f"link hydrogen for cut bond ({qm_idx}, {mm_idx}) in region "
                    f"{spec.name!r} coincides with MM host atom {mm_idx}"
                )
                raise ValueError(msg)
            link_pos = coords_a[qm_idx] + link_dist * (bond_vec / bond_len)
            raw_link_specs.append((qm_idx, mm_idx, qm_elem, mm_elem, link_dist, link_pos))

        mm_host_set = {mm_idx for _, mm_idx in cut_pairs}
        mm_charges_work = charges.copy()
        redistributed_by_host: dict[int, tuple[int, ...]] = {}
        zeroed_host_charge = 0.0

        # A shared host can appear in several cut bonds. Treat its charge once.
        hosts = sorted(mm_host_set)
        mm_charges_work[hosts] = 0.0
        if charge_scheme == "zero_host":
            zeroed_host_charge = _charge_sum(charges[i] for i in hosts)
        else:
            for mm_host_idx in hosts:
                orig_host_q = float(charges[mm_host_idx])
                host_group = frame_group_ids[mm_host_idx]
                receivers = tuple(
                    idx
                    for idx in group_to_frame_atoms[host_group]
                    if idx not in qm_set and idx not in mm_host_set
                )
                if not receivers:
                    msg = (
                        f"cannot shift cut MM host charge from atom {mm_host_idx} "
                        f"(group {host_group}) in region {spec.name!r}: no remaining "
                        "non-host MM atoms in that group"
                    )
                    raise ValueError(msg)
                share = orig_host_q / float(len(receivers))
                for recv_idx in receivers:
                    mm_charges_work[recv_idx] += share
                redistributed_by_host[mm_host_idx] = receivers

        cut_details: list[CovalentCutBond] = []
        link_positions_list: list[np.ndarray] = []
        for qm_idx, mm_idx, qm_elem, mm_elem, link_dist, link_pos in raw_link_specs:
            link_positions_list.append(link_pos)
            cut_details.append(
                CovalentCutBond(
                    qm_atom_index=qm_idx,
                    mm_host_index=mm_idx,
                    qm_element=qm_elem,
                    mm_host_element=mm_elem,
                    link_element="H",
                    link_distance_angstrom=link_dist,
                    link_position_angstrom=link_pos,
                    original_mm_host_charge=float(charges[mm_idx]),
                    redistributed_mm_indices=redistributed_by_host.get(mm_idx, ()),
                )
            )

        link_positions_a = (
            np.asarray(link_positions_list, dtype=np.float64)
            if link_positions_list
            else np.empty((0, 3), dtype=np.float64)
        )

        # Build QM MolecularSystem in Bohr.
        qm_symbols = tuple(elem_list[i] for i in qm_indices) + ("H",) * len(cut_pairs)
        qm_coords_a = (
            np.vstack([coords_a[list(qm_indices)], link_positions_a])
            if cut_pairs
            else coords_a[list(qm_indices)]
        )
        excluded_qm_charge = _charge_sum(charges[i] for i in qm_indices)
        if spec.charge is not None:
            qm_int_charge = spec.charge
        else:
            rounded_q = round(excluded_qm_charge)
            if abs(excluded_qm_charge - float(rounded_q)) > tol:
                msg = (
                    f"region {spec.name!r} omitted explicit integer charge and excluded "
                    f"MM charge sum {excluded_qm_charge:.6f} e deviates from nearest "
                    f"integer {rounded_q} by more than tolerance {tol:g} e"
                )
                raise ValueError(msg)
            qm_int_charge = int(rounded_q)

        qm_system = MolecularSystem.from_positions(
            qm_symbols,
            qm_coords_a,
            charge=qm_int_charge,
            spin=spec.spin,
            unit="angstrom",
        )

        # Exclude all QM atoms from the MM point-charge pool and verify exact conservation.
        mm_pool_frame_indices = tuple(i for i in range(n_atoms) if i not in qm_set)
        mm_pool_coords_a = (
            coords_a[list(mm_pool_frame_indices)]
            if mm_pool_frame_indices
            else np.empty((0, 3), dtype=np.float64)
        )
        mm_pool_charges = (
            mm_charges_work[list(mm_pool_frame_indices)]
            if mm_pool_frame_indices
            else np.empty((0,), dtype=np.float64)
        )
        mm_pool_groups = tuple(frame_group_ids[i] for i in mm_pool_frame_indices)
        mm_pool_group_set = set(mm_pool_groups)

        total_mm_pool_charge = _charge_sum(mm_pool_charges)
        conservation_residual = _charge_sum(
            (total_mm_pool_charge, excluded_qm_charge, zeroed_host_charge, -total_frame_charge)
        )
        if abs(conservation_residual) > _CHARGE_CONSERVATION_TOL:
            msg = (
                f"charge conservation violation in region {spec.name!r}: "
                f"residual {conservation_residual:.3e} e exceeds {_CHARGE_CONSERVATION_TOL:.1e} e"
            )
            raise ValueError(msg)

        if max_full_model_charge_delta is not None:
            delta = _full_model_charge_delta(
                qm_system.charge, total_mm_pool_charge, total_frame_charge
            )
            if abs(delta) > max_full_model_charge_delta:
                msg = (
                    f"region {spec.name!r} pre-cutoff charge change {delta:+} e exceeds "
                    f"max_full_model_charge_delta={max_full_model_charge_delta} e in magnitude "
                    f"(QM={qm_system.charge:+d}, removed MM={excluded_qm_charge:+}, "
                    f"discarded hosts={zeroed_host_charge:+}, MM pool={total_mm_pool_charge:+}, "
                    f"frame={total_frame_charge:+} e)"
                )
                raise ValueError(msg)

        # Validate per-region required groups and filter global groups promoted to QM.
        missing_spec_req = sorted(set(spec.required_groups) - mm_pool_group_set)
        if missing_spec_req:
            msg = (
                f"region {spec.name!r} required_groups absent from MM pool: "
                f"{missing_spec_req}"
            )
            raise ValueError(msg)
        region_required = tuple(
            dict.fromkeys(
                [g for g in global_required_groups if g in mm_pool_group_set]
                + list(spec.required_groups)
            )
        )

        mm_pool_field = PointChargeField.from_angstrom(
            mm_pool_coords_a,
            mm_pool_charges,
            include_nuc_mm=include_nuc_mm,
        )
        anchors_bohr = (
            qm_system.positions_bohr if anchor_mode == "qm_region" else core_anchors_bohr
        )
        shell = select_embedding_shell(
            mm_pool_field,
            anchors_bohr,
            mm_pool_groups,
            resolved_cutoff_bohr,
            required_groups=region_required,
        )
        selected_mm_frame_indices = tuple(
            mm_pool_frame_indices[row] for row in shell.selected_indices
        )

        extracted.append(
            ExtractedQMRegion(
                name=spec.name,
                qm_atom_indices=qm_indices,
                cut_bonds=tuple(cut_pairs),
                cut_bond_details=tuple(cut_details),
                link_atom_positions_angstrom=link_positions_a,
                qm_system=qm_system,
                point_charge_field=shell.field,
                embedding_shell=shell,
                mm_pool_frame_indices=mm_pool_frame_indices,
                selected_mm_frame_indices=selected_mm_frame_indices,
                charge_scheme=charge_scheme,
                excluded_qm_charge_sum=excluded_qm_charge,
                zeroed_host_charge_sum=zeroed_host_charge,
                total_mm_pool_charge=total_mm_pool_charge,
                total_frame_charge=total_frame_charge,
                mm_shell_net_charge=shell.net_charge,
                charge_conservation_residual=conservation_residual,
                cutoff_bohr=resolved_cutoff_bohr,
                imaging_convention=imaging_tag,
            )
        )

    return tuple(extracted)
