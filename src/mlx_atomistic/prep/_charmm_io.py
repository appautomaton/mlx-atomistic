"""Modular CHARMM PSF, parameter/stream, PDB/CRD coordinate, and XSC box readers."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from mlx_atomistic.prep._errors import TopologyImportError
from mlx_atomistic.prep._parsing import (
    cell_matrix_from_lengths_angles,
    empty_index_array,
    is_finite_float32,
    is_fortran_float,
    normalize_path_sequence,
    parse_fixed_width_ints,
    parse_fortran_float,
    read_text_lines,
    read_xsc_box_vectors,
)

KCAL_TO_KJ = 4.184
RMIN_TO_SIGMA = 2 ** (-1.0 / 6.0)

_PSF_SECTION_HEADER_RE = re.compile(r"^\s*\d+(?:\s+\d+)*\s*!\s*[A-Za-z]")

_CHARMM_NONBONDED_VALUE_OPTIONS = frozenset(
    {
        "NBXMOD",
        "CUTNB",
        "CTOFNB",
        "CTONNB",
        "EPS",
        "E14FAC",
        "WMIN",
        "INBFRQ",
        "IHBFRQ",
        "IMGFRQ",
        "KAPPA",
        "FFTX",
        "FFTY",
        "FFTZ",
        "ORDER",
        "NBSCAL",
        "IMSCAL",
    }
)
_CHARMM_NONBONDED_FLAG_OPTIONS = frozenset(
    {
        "ATOM",
        "VATOM",
        "GROUP",
        "VGROUP",
        "CDIE",
        "CDIEL",
        "RDIE",
        "RDIEL",
        "SHIFT",
        "VSHIFT",
        "FSHIFT",
        "VFSHIFT",
        "SWITCH",
        "VSWITCH",
        "FSWITCH",
        "VFSWITCH",
        "DISTANCE",
        "VDISTANCE",
        "CDIS",
        "VDIS",
        "EWALD",
        "PMEWALD",
        "NOEWALD",
        "GEOM",
        "GEOMETRIC",
        "ARIT",
        "ARITHMETIC",
        "LRC",
    }
)
_CHARMM_HBOND_HEADER_OPTIONS = frozenset(
    {
        "CUTHB",
        "CTOFHB",
        "CTONHB",
        "CUTHBA",
        "CTOFHA",
        "CTONHA",
        "ACCE",
        "NOAC",
        "IHBFRQ",
        "BEST",
        "HBEX",
    }
)


@dataclass(frozen=True)
class CharmmMassPrelude:
    """PSF-derived CHARMM MASS records used only as parser aid."""

    source_path: str
    missing_atom_types: tuple[str, ...]
    text: str

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize mass prelude metadata into a JSON-ready dictionary."""

        return {
            "source_path": self.source_path,
            "missing_atom_types": list(self.missing_atom_types),
            "missing_atom_type_count": len(self.missing_atom_types),
        }


@dataclass(frozen=True)
class CharmmPsfAtom:
    """One atom record parsed from a CHARMM PSF."""

    index: int
    segid: str
    residue_id_raw: str
    residue_name: str
    atom_name: str
    atom_type: str
    charge: float
    mass: float


@dataclass(frozen=True)
class CharmmPsfTopology:
    """Native CHARMM PSF topology records for the supported subset."""

    atoms: tuple[CharmmPsfAtom, ...]
    bonds: np.ndarray
    angles: np.ndarray
    dihedrals: np.ndarray
    impropers: np.ndarray
    cmaps: np.ndarray


@dataclass(frozen=True)
class CharmmImproperParameter:
    """One harmonic CHARMM improper parameter."""

    kind: str
    k: float
    periodicity: float
    phase: float


@dataclass(frozen=True)
class CharmmParameterSetNative:
    """Native CHARMM parameter records for the supported subset."""

    bonds: dict[tuple[str, str], tuple[float, float]]
    angles: dict[tuple[str, str, str], tuple[float, float, float | None, float | None]]
    dihedrals: dict[tuple[str, str, str, str], tuple[tuple[float, float, float], ...]]
    impropers: dict[tuple[str, str, str, str], CharmmImproperParameter]
    nonbonded: dict[str, tuple[float, float, float, float]]
    nbfix: dict[tuple[str, str], tuple[float, float, float, float]]
    cmap_indices: dict[tuple[str, ...], int]
    cmap_grids: tuple[np.ndarray, ...]
    nbxmod: int
    e14fac: float
    mass_types: dict[int, str] = field(default_factory=dict)


def _is_int_token(token: str) -> bool:
    try:
        int(token)
    except ValueError:
        return False
    return True


def _charmm_psf_marker_name(value: str) -> str:
    return value.strip().upper().lstrip("!")


def _charmm_psf_section_headers(lines: Sequence[str]) -> list[tuple[str, int, int]]:
    headers: list[tuple[str, int, int]] = []
    index = 0
    total = len(lines)
    while index < total:
        raw_line = lines[index]
        if "!" not in raw_line:
            index += 1
            continue
        left, right = raw_line.split("!", maxsplit=1)
        fields = left.split()
        if not (1 <= len(fields) <= 2) or not all(_is_int_token(tok) for tok in fields):
            index += 1
            continue
        count = int(fields[0])
        if count < 0:
            index += 1
            continue
        marker_tokens = right.split(":", maxsplit=1)[0].split()
        if not marker_tokens:
            index += 1
            continue
        marker = _charmm_psf_marker_name(marker_tokens[0])
        if not marker or not marker[0].isalpha():
            index += 1
            continue
        headers.append((marker, count, index))
        if marker in {"NTITLE", "NATOM"} and count > 0:
            index += 1 + count
        else:
            index += 1
    return headers


def _try_fixed_psf_atom_slice(
    body: str,
    *,
    ext_layout: bool,
) -> tuple[int, str, str, str, str, str, float, float] | None:
    if ext_layout:
        # Canonical EXT PSF: (I10,1X,A8,1X,A8,1X,A8,1X,A8,1X,A8,2G14.6,I8) -> charge at 55:69.
        if len(body) < 83:
            return None
        idx_s = body[0:10].strip()
        segid = body[11:19].strip()
        resid = body[20:28].strip()
        resname = body[29:37].strip()
        atomname = body[38:46].strip()
        atomtype = body[47:55].strip()
        separators = (body[10], body[19], body[28], body[37], body[46])
        charge_mass_windows = [(55, 69, 69, 83)]
        if len(body) >= 84 and body[55] == " ":
            charge_mass_windows.append((56, 70, 70, 84))
    else:
        # Canonical standard PSF: (I8,1X,A4,1X,A4,1X,A4,1X,A4,1X,A4,2G14.6,I8) -> charge at 33:47.
        if len(body) < 61:
            return None
        idx_s = body[0:8].strip()
        segid = body[9:13].strip()
        resid = body[14:18].strip()
        resname = body[19:23].strip()
        atomname = body[24:28].strip()
        atomtype = body[29:33].strip()
        separators = (body[8], body[13], body[18], body[23], body[28])
        charge_mass_windows = [(33, 47, 47, 61)]
        if len(body) >= 62 and body[33] == " ":
            charge_mass_windows.append((34, 48, 48, 62))

    if any(sep != " " for sep in separators):
        return None
    if any(not part or " " in part for part in (idx_s, resid, resname, atomname, atomtype)):
        return None
    if " " in segid:
        return None
    try:
        atom_index = int(idx_s) - 1
    except ValueError:
        return None

    for c_start, c_end, m_start, m_end in charge_mass_windows:
        charge_s = body[c_start:c_end].strip()
        mass_s = body[m_start:m_end].strip()
        if not charge_s or " " in charge_s or not mass_s or " " in mass_s:
            continue
        try:
            charge = parse_fortran_float(charge_s)
            mass = parse_fortran_float(mass_s)
        except ValueError:
            continue
        return atom_index, segid, resid, resname, atomname, atomtype, charge, mass
    return None


def _looks_like_psf_float_mass(token: str) -> bool:
    if not is_fortran_float(token):
        return False
    lower = token.lower()
    return "." in lower or "e" in lower or "d" in lower or lower in {"nan", "inf", "+inf", "-inf"}


def _split_charge_equilibration_columns(record: str) -> tuple[str, float]:
    """Return a PSF atom record without its ECH and EHA columns, and the ECH value.

    CHARMM builds with charge equilibration append both columns to every PSF.
    A fixed-charge topology leaves the electronegativity ECH at zero.
    """

    if len(record.split()) >= 10:
        body, electronegativity, hardness = record.rsplit(maxsplit=2)
        if is_fortran_float(electronegativity) and is_fortran_float(hardness):
            return body, parse_fortran_float(electronegativity)
    return record, 0.0


def _parse_charmm_psf_atom_line(
    raw_line: str,
    *,
    is_ext: bool,
) -> tuple[int, str, str, str, str, str, float, float] | None:
    body, _ = _split_charge_equilibration_columns(raw_line.split("!", maxsplit=1)[0].rstrip("\r\n"))
    fields = body.split()
    if len(fields) >= 9:
        try:
            atom_index = int(fields[0]) - 1
            charge = parse_fortran_float(fields[6])
            mass = parse_fortran_float(fields[7])
            return (
                atom_index,
                fields[1],
                fields[2],
                fields[3],
                fields[4],
                fields[5],
                charge,
                mass,
            )
        except ValueError:
            pass

    if len(fields) == 8:
        for layout in (is_ext, not is_ext):
            sliced = _try_fixed_psf_atom_slice(body, ext_layout=layout)
            if sliced is not None:
                return sliced
        # Free-format 8-token row: either blank segid with trailing integer imove,
        # or non-blank segid with omitted imove.
        if (
            _is_int_token(fields[7])
            and "." not in fields[7]
            and "e" not in fields[7].lower()
            and "d" not in fields[7].lower()
            and is_fortran_float(fields[5])
            and _looks_like_psf_float_mass(fields[6])
        ):
            try:
                return (
                    int(fields[0]) - 1,
                    "",
                    fields[1],
                    fields[2],
                    fields[3],
                    fields[4],
                    parse_fortran_float(fields[5]),
                    parse_fortran_float(fields[6]),
                )
            except ValueError:
                pass
        try:
            return (
                int(fields[0]) - 1,
                fields[1],
                fields[2],
                fields[3],
                fields[4],
                fields[5],
                parse_fortran_float(fields[6]),
                parse_fortran_float(fields[7]),
            )
        except ValueError:
            pass

    if len(fields) == 7:
        for layout in (is_ext, not is_ext):
            sliced = _try_fixed_psf_atom_slice(body, ext_layout=layout)
            if sliced is not None:
                return sliced
        try:
            return (
                int(fields[0]) - 1,
                "",
                fields[1],
                fields[2],
                fields[3],
                fields[4],
                parse_fortran_float(fields[5]),
                parse_fortran_float(fields[6]),
            )
        except ValueError:
            pass

    for layout in (is_ext, not is_ext):
        sliced = _try_fixed_psf_atom_slice(body, ext_layout=layout)
        if sliced is not None:
            return sliced
    return None


def _read_charmm_psf(path: Path) -> CharmmPsfTopology:
    path = Path(path)
    lines = read_text_lines(
        path,
        label="CHARMM PSF",
        code="charmm_missing_file",
        legacy_blocker="unsupported_terms:charmm_malformed_psf",
    )
    if not lines or "PSF" not in lines[0].upper():
        raise TopologyImportError(
            code="charmm_malformed_psf",
            path=path,
            line_number=1,
            label="CHARMM PSF",
            detail="missing PSF header line",
            legacy_blocker="unsupported_terms:charmm_malformed_psf",
        )
    header = lines[0].upper()
    is_ext = "EXT" in header.split()
    if "DRUDE" in header:
        msg = "unsupported_terms:charmm_polarizable_psf"
        raise TopologyImportError(msg)

    section_headers = _charmm_psf_section_headers(lines)
    supported = {"NATOM", "NBOND", "NTHETA", "NPHI", "NIMPHI", "NCRTERM"}
    ignored_metadata = {"NTITLE", "NGRP", "NDON", "NACC", "MOLNT"}
    tolerated_empty = {"NNB", "NUMLP", "NUMLPH"}
    blockers = [
        _charmm_psf_marker_name(marker)
        for marker, count, _line_index in section_headers
        if marker not in supported
        and marker not in ignored_metadata
        and not (marker in tolerated_empty and count == 0)
    ]
    if blockers:
        msg = "unsupported_terms:" + ",".join(
            f"charmm_psf_{blocker.lower()}" for blocker in sorted(set(blockers))
        )
        raise TopologyImportError(msg)

    atoms = _read_charmm_psf_atoms(lines, is_ext=is_ext, path=path)
    atom_count = len(atoms)
    return CharmmPsfTopology(
        atoms=tuple(atoms),
        bonds=_read_charmm_psf_indices(
            lines, marker="NBOND", width=2, atom_count=atom_count, is_ext=is_ext, path=path
        ),
        angles=_read_charmm_psf_indices(
            lines, marker="NTHETA", width=3, atom_count=atom_count, is_ext=is_ext, path=path
        ),
        dihedrals=_read_charmm_psf_indices(
            lines, marker="NPHI", width=4, atom_count=atom_count, is_ext=is_ext, path=path
        ),
        impropers=_read_charmm_psf_indices(
            lines, marker="NIMPHI", width=4, atom_count=atom_count, is_ext=is_ext, path=path
        ),
        cmaps=_read_charmm_psf_indices(
            lines, marker="NCRTERM", width=8, atom_count=atom_count, is_ext=is_ext, path=path
        ),
    )


def _read_charmm_psf_atoms(
    lines: Sequence[str],
    *,
    is_ext: bool = False,
    path: Path | None = None,
) -> list[CharmmPsfAtom]:
    for marker, atom_count, line_index in _charmm_psf_section_headers(lines):
        if marker != "NATOM":
            continue
        if atom_count <= 0 or len(lines) < line_index + 1 + atom_count:
            raise TopologyImportError(
                code="charmm_malformed_psf",
                path=path,
                line_number=line_index + 1,
                section="!NATOM",
                label="CHARMM PSF",
                detail="invalid or truncated !NATOM section",
                legacy_blocker="unsupported_terms:charmm_malformed_psf",
            )
        atoms: list[CharmmPsfAtom] = []
        for offset, raw_line in enumerate(
            lines[line_index + 1 : line_index + 1 + atom_count],
            start=line_index + 2,
        ):
            if _PSF_SECTION_HEADER_RE.match(raw_line):
                raise TopologyImportError(
                    code="charmm_malformed_psf",
                    path=path,
                    line_number=offset,
                    section="!NATOM",
                    label="CHARMM PSF",
                    detail="unexpected PSF section header inside !NATOM block",
                    legacy_blocker="unsupported_terms:charmm_malformed_psf",
                )
            parsed = _parse_charmm_psf_atom_line(raw_line, is_ext=is_ext)
            if parsed is None:
                raise TopologyImportError(
                    code="charmm_malformed_psf",
                    path=path,
                    line_number=offset,
                    section="!NATOM",
                    label="CHARMM PSF",
                    detail="malformed PSF atom record",
                    legacy_blocker="unsupported_terms:charmm_malformed_psf",
                )
            record = raw_line.split("!", maxsplit=1)[0]
            if _split_charge_equilibration_columns(record)[1] != 0.0:
                raise TopologyImportError(
                    code="charmm_polarizable_psf",
                    category="unsupported_term",
                    path=path,
                    line_number=offset,
                    section="!NATOM",
                    label="CHARMM PSF",
                    detail="the atom has charge-equilibration parameters",
                    legacy_blocker="unsupported_terms:charmm_polarizable_psf",
                )
            atom_index, segid, resid, resname, atomname, atomtype, charge, mass = parsed
            if not (is_finite_float32(charge) and is_finite_float32(mass)):
                raise TopologyImportError("unsupported_terms:charmm_malformed_psf_atom_parameters")
            if atom_index != len(atoms):
                raise TopologyImportError(
                    code="charmm_malformed_psf",
                    path=path,
                    line_number=offset,
                    section="!NATOM",
                    label="CHARMM PSF",
                    detail=f"expected atom index {len(atoms) + 1}, got {atom_index + 1}",
                    legacy_blocker="unsupported_terms:charmm_malformed_psf",
                )
            atoms.append(
                CharmmPsfAtom(
                    index=atom_index,
                    segid=segid,
                    residue_id_raw=resid,
                    residue_name=resname,
                    atom_name=atomname,
                    atom_type=atomtype,
                    charge=charge,
                    mass=mass,
                )
            )
        return atoms
    raise TopologyImportError(
        code="charmm_malformed_psf",
        path=path,
        label="CHARMM PSF",
        detail="missing !NATOM section",
        legacy_blocker="unsupported_terms:charmm_malformed_psf",
    )


def _read_charmm_psf_indices(
    lines: Sequence[str],
    *,
    marker: str,
    width: int,
    atom_count: int,
    is_ext: bool = False,
    path: Path | None = None,
) -> np.ndarray:
    legacy_blocker = f"unsupported_terms:charmm_malformed_psf_{marker.lower()}"
    primary_width = 10 if is_ext else 8
    fallback_width = 8 if is_ext else 10
    for section_marker, count, line_index in _charmm_psf_section_headers(lines):
        if section_marker != marker:
            continue
        raw_values: list[int] = []
        target = count * width
        for offset, raw_line in enumerate(lines[line_index + 1 :], start=line_index + 2):
            if _PSF_SECTION_HEADER_RE.match(raw_line):
                break
            clean_line = raw_line.split("!", maxsplit=1)[0].rstrip("\r\n")
            if not clean_line.strip():
                continue
            try:
                row_ints = parse_fixed_width_ints(clean_line, primary_width)
            except ValueError:
                try:
                    row_ints = parse_fixed_width_ints(clean_line, fallback_width)
                except ValueError as exc:
                    raise TopologyImportError(
                        code="charmm_malformed_psf_indices",
                        path=path,
                        line_number=offset,
                        section=f"!{marker}",
                        label="CHARMM PSF",
                        detail=str(exc),
                        legacy_blocker=legacy_blocker,
                    ) from exc
            raw_values.extend(row_ints)
        if len(raw_values) != target:
            raise TopologyImportError(
                code="charmm_malformed_psf_indices",
                path=path,
                line_number=line_index + 1,
                section=f"!{marker}",
                label="CHARMM PSF",
                detail=f"expected {target} indices in !{marker}, got {len(raw_values)}",
                legacy_blocker=legacy_blocker,
            )
        if raw_values and (min(raw_values) < 1 or max(raw_values) > atom_count):
            raise TopologyImportError(
                code="charmm_malformed_psf_indices",
                path=path,
                line_number=line_index + 1,
                section=f"!{marker}",
                label="CHARMM PSF",
                detail=f"out-of-range atom index in !{marker}",
                legacy_blocker=legacy_blocker,
            )
        return np.asarray(raw_values, dtype=np.int32).reshape((count, width)) - 1
    return empty_index_array(width)


def _strip_charmm_comment(line: str) -> str:
    return line.split("!", maxsplit=1)[0].strip()


def _read_charmm_logical_lines(path: Path) -> list[tuple[int, str]]:
    raw_lines = read_text_lines(
        path,
        label="CHARMM parameter file",
        code="charmm_missing_file",
        legacy_blocker="unsupported_terms:charmm_malformed_topology",
    )
    logical: list[tuple[int, str]] = []
    index = 0
    total = len(raw_lines)
    while index < total:
        start_line = index + 1
        cleaned = _strip_charmm_comment(raw_lines[index])
        index += 1
        if not cleaned or cleaned.startswith("*"):
            continue
        parts: list[str] = []
        current = cleaned
        while True:
            if not current.endswith("-"):
                if current:
                    parts.append(current)
                break
            prefix = current[:-1].rstrip()
            if prefix:
                parts.append(prefix)
            current = ""
            while index < total:
                candidate = _strip_charmm_comment(raw_lines[index])
                index += 1
                if candidate and not candidate.startswith("*"):
                    current = candidate
                    break
            if not current:
                break
        joined = " ".join(parts).strip()
        if joined:
            logical.append((start_line, joined))
    return logical


def _is_charmm_nonbonded_option_line(fields: Sequence[str]) -> bool:
    if not fields:
        return False
    idx = 0
    while idx < len(fields):
        token = fields[idx].upper()
        if token in _CHARMM_NONBONDED_FLAG_OPTIONS:
            idx += 1
        elif token in _CHARMM_NONBONDED_VALUE_OPTIONS:
            if idx + 1 < len(fields) and is_fortran_float(fields[idx + 1]):
                idx += 2
            else:
                return False
        else:
            return False
    return True


def _record_charmm_mass_entry(
    fields: Sequence[str],
    mass_types: dict[int, str],
    *,
    path: Path,
    line_number: int,
) -> None:
    if len(fields) < 4:
        raise TopologyImportError(
            code="charmm_malformed_mass_parameter",
            path=path,
            line_number=line_number,
            section="MASS",
            label="CHARMM parameter file",
            detail="MASS record requires code, type name, and mass",
            legacy_blocker="unsupported_terms:charmm_malformed_parameter_value",
        )
    try:
        code_int = int(fields[1])
        mass_val = parse_fortran_float(fields[3])
    except ValueError as exc:
        raise TopologyImportError(
            code="charmm_malformed_mass_parameter",
            path=path,
            line_number=line_number,
            section="MASS",
            label="CHARMM parameter file",
            detail=str(exc),
            legacy_blocker="unsupported_terms:charmm_malformed_parameter_value",
        ) from exc
    if not is_finite_float32(mass_val):
        raise TopologyImportError(
            code="charmm_malformed_mass_parameter",
            path=path,
            line_number=line_number,
            section="MASS",
            label="CHARMM parameter file",
            detail="non-finite MASS value",
            legacy_blocker="unsupported_terms:charmm_malformed_parameter_value",
        )
    if code_int > 0:
        mass_types[code_int] = _charmm_type_key(fields[2])


def _read_charmm_parameters(
    paths: str | Path | Sequence[str | Path],
) -> CharmmParameterSetNative:
    parameter_paths = normalize_path_sequence(paths)
    bonds: dict[tuple[str, str], tuple[float, float]] = {}
    angles: dict[tuple[str, str, str], tuple[float, float, float | None, float | None]] = {}
    dihedrals: dict[tuple[str, str, str, str], list[tuple[float, float, float]]] = {}
    impropers: dict[tuple[str, str, str, str], CharmmImproperParameter] = {}
    nonbonded: dict[str, tuple[float, float, float, float]] = {}
    nbfix: dict[tuple[str, str], tuple[float, float, float, float]] = {}
    cmap_indices: dict[tuple[str, ...], int] = {}
    cmap_grids: list[np.ndarray] = []
    mass_types: dict[int, str] = {}
    nbxmod = 5
    e14fac = 1.0

    for path in parameter_paths:
        logical_lines = _read_charmm_logical_lines(path)
        plain_lines = [text for _ln, text in logical_lines]
        section = ""
        index = 0
        while index < len(logical_lines):
            line_number, line = logical_lines[index]
            index += 1
            if not line or line.startswith("*"):
                continue
            fields = line.split()
            keyword = fields[0].upper()

            if keyword == "MASS":
                _record_charmm_mass_entry(fields, mass_types, path=path, line_number=line_number)
                continue

            maybe_section = _charmm_parameter_section(keyword)
            if (
                maybe_section is not None
                and len(fields) > 1
                and maybe_section not in {"NONBONDED", "HBOND"}
            ):
                maybe_section = None
            if maybe_section is not None:
                if maybe_section == "END":
                    section = ""
                    continue
                section = maybe_section
                if section == "NONBONDED":
                    nbxmod = _charmm_nbxmod(fields, current=nbxmod)
                    e14fac = _charmm_e14fac(fields, current=e14fac)
                    if len(fields) > 1 and not _is_charmm_nonbonded_option_line(fields[1:]):
                        raise TopologyImportError(
                            code="charmm_malformed_nonbonded_parameters",
                            path=path,
                            line_number=line_number,
                            section="NONBONDED",
                            label="CHARMM parameter file",
                            detail=f"unrecognized NONBONDED header options in {line!r}",
                            legacy_blocker=(
                                "unsupported_terms:charmm_malformed_nonbonded_parameters"
                            ),
                        )
                    continue
                if section in {"LONEPAIR", "DRUDE", "THOLE", "ANISOTROPY"}:
                    msg = f"unsupported_terms:charmm_parameter_{section.lower()}"
                    raise TopologyImportError(msg)
                if section == "HBOND":
                    if len(fields) == 1 or fields[1].upper() in _CHARMM_HBOND_HEADER_OPTIONS:
                        continue
                    msg = "unsupported_terms:charmm_parameter_hbond"
                    raise TopologyImportError(msg)
                if len(fields) == 1 or section in {"ATOMS", "CMAP", "NBFIX"}:
                    continue

            if section == "NONBONDED":
                nbxmod = _charmm_nbxmod(fields, current=nbxmod)
                e14fac = _charmm_e14fac(fields, current=e14fac)
                if _is_charmm_nonbonded_option_line(fields):
                    continue
                key_nb, val_nb = _parse_charmm_nonbonded_parameter(
                    fields, path=path, line_number=line_number
                )
                nonbonded[key_nb] = val_nb
            elif section == "BONDS":
                key_b, val_b = _parse_charmm_bond_parameter(fields)
                canon_bond = min(key_b, key_b[::-1])
                bonds[canon_bond] = val_b
            elif section == "ANGLES":
                key_a, val_a = _parse_charmm_angle_parameter(
                    fields, path=path, line_number=line_number
                )
                canon_angle = min(key_a, key_a[::-1])
                angles[canon_angle] = val_a
            elif section == "DIHEDRALS":
                key_d, val_d = _parse_charmm_dihedral_parameter(fields)
                canon_dihe = min(key_d, key_d[::-1])
                existing_terms = dihedrals.setdefault(canon_dihe, [])
                replaced = False
                for term_idx, existing in enumerate(existing_terms):
                    if existing[1] == val_d[1]:
                        existing_terms[term_idx] = val_d
                        replaced = True
                        break
                if not replaced:
                    existing_terms.append(val_d)
            elif section == "IMPROPERS":
                key_i, val_i = _parse_charmm_improper_parameter(fields)
                impropers[key_i] = val_i
            elif section == "NBFIX":
                key_nbf, val_nbf = _parse_charmm_nbfix_parameter(fields)
                nbfix[key_nbf] = val_nbf
            elif section == "CMAP":
                key_cmap, grid, next_index = _parse_charmm_cmap_parameter(
                    fields, plain_lines, index
                )
                index = next_index
                cmap_indices[key_cmap] = len(cmap_grids)
                cmap_grids.append(grid)
            elif section == "HBOND":
                msg = "unsupported_terms:charmm_parameter_hbond"
                raise TopologyImportError(msg)
            else:
                msg = f"unsupported_terms:charmm_parameter_record:{keyword.lower()}"
                raise TopologyImportError(msg)

    return CharmmParameterSetNative(
        bonds=bonds,
        angles=angles,
        dihedrals={key: tuple(values) for key, values in dihedrals.items()},
        impropers=impropers,
        nonbonded=nonbonded,
        nbfix=nbfix,
        cmap_indices=cmap_indices,
        cmap_grids=tuple(cmap_grids),
        nbxmod=nbxmod,
        e14fac=e14fac,
        mass_types=mass_types,
    )


def _charmm_nbxmod(fields: Sequence[str], *, current: int) -> int:
    upper = [str(field).upper() for field in fields]
    if "NBXMOD" not in upper:
        return current
    index = upper.index("NBXMOD")
    if index + 1 >= len(fields):
        msg = "unsupported_terms:charmm_malformed_nbxmod"
        raise TopologyImportError(msg)
    try:
        value = int(fields[index + 1])
    except ValueError as exc:
        msg = "unsupported_terms:charmm_malformed_nbxmod"
        raise TopologyImportError(msg) from exc
    if abs(value) != 5:
        msg = f"unsupported_terms:charmm_nbxmod_{value}"
        raise TopologyImportError(msg)
    return value


def _charmm_e14fac(fields: Sequence[str], *, current: float) -> float:
    upper = [str(field).upper() for field in fields]
    if "E14FAC" not in upper:
        return current
    index = upper.index("E14FAC")
    if index + 1 >= len(fields):
        msg = "unsupported_terms:charmm_malformed_e14fac"
        raise TopologyImportError(msg)
    try:
        value = parse_fortran_float(fields[index + 1])
    except ValueError as exc:
        msg = "unsupported_terms:charmm_malformed_e14fac"
        raise TopologyImportError(msg) from exc
    if not np.isfinite(value) or value < 0.0:
        msg = "unsupported_terms:charmm_malformed_e14fac"
        raise TopologyImportError(msg)
    return value


def _charmm_parameter_section(keyword: str) -> str | None:
    sections = {
        "ATOM": "ATOMS",
        "ATOMS": "ATOMS",
        "MASS": "ATOMS",
        "BOND": "BONDS",
        "BONDS": "BONDS",
        "THET": "ANGLES",
        "THETA": "ANGLES",
        "THETAS": "ANGLES",
        "ANGL": "ANGLES",
        "ANGLE": "ANGLES",
        "ANGLES": "ANGLES",
        "DIHE": "DIHEDRALS",
        "DIHEDRAL": "DIHEDRALS",
        "DIHEDRALS": "DIHEDRALS",
        "PHI": "DIHEDRALS",
        "IMPR": "IMPROPERS",
        "IMPH": "IMPROPERS",
        "IMPHI": "IMPROPERS",
        "IMPROPER": "IMPROPERS",
        "IMPROPERS": "IMPROPERS",
        "CMAP": "CMAP",
        "NONB": "NONBONDED",
        "NONBOND": "NONBONDED",
        "NONBONDED": "NONBONDED",
        "NBOND": "NONBONDED",
        "NBFI": "NBFIX",
        "NBFIX": "NBFIX",
        "HBOND": "HBOND",
        "END": "END",
        "RETURN": "END",
        "LONEPAIR": "LONEPAIR",
        "DRUDE": "DRUDE",
        "THOLE": "THOLE",
        "ANISOTROPY": "ANISOTROPY",
    }
    return sections.get(keyword)


def _parse_charmm_bond_parameter(
    fields: Sequence[str],
) -> tuple[tuple[str, str], tuple[float, float]]:
    if len(fields) < 4:
        msg = "unsupported_terms:charmm_malformed_bond_parameters"
        raise TopologyImportError(msg)
    try:
        k = 2.0 * parse_fortran_float(fields[2]) * KCAL_TO_KJ
        distance = parse_fortran_float(fields[3])
    except ValueError as exc:
        msg = "unsupported_terms:charmm_malformed_bond_parameters"
        raise TopologyImportError(msg) from exc
    _validate_charmm_finite("unsupported_terms:charmm_malformed_bond_parameters", k, distance)
    # CGenFF lists its lone pairs with a zero bond. Those records carry no term.
    if k < 0.0 or distance < 0.0 or (distance == 0.0 and k > 0.0):
        msg = "unsupported_terms:charmm_invalid_bond_parameters"
        raise TopologyImportError(msg)
    return (_charmm_type_key(fields[0]), _charmm_type_key(fields[1])), (k, distance)


def _parse_charmm_angle_parameter(
    fields: Sequence[str],
    *,
    path: Path,
    line_number: int,
) -> tuple[tuple[str, str, str], tuple[float, float, float | None, float | None]]:
    try:
        if len(fields) not in {5, 7}:
            msg = f"expected 5 fields or 7 with Urey-Bradley parameters, got {len(fields)}"
            raise ValueError(msg)
        k = 2.0 * parse_fortran_float(fields[3]) * KCAL_TO_KJ
        theta = np.deg2rad(parse_fortran_float(fields[4]))
        urey_k = 2.0 * parse_fortran_float(fields[5]) * KCAL_TO_KJ if len(fields) == 7 else None
        urey_distance = parse_fortran_float(fields[6]) if len(fields) == 7 else None
    except ValueError as exc:
        raise TopologyImportError(
            code="charmm_malformed_angle_parameters",
            path=path,
            line_number=line_number,
            section="ANGLES",
            label="CHARMM parameter file",
            detail=str(exc),
        ) from exc
    values = [k, float(theta)]
    if urey_k is not None and urey_distance is not None:
        values.extend([urey_k, urey_distance])
    _validate_charmm_finite("unsupported_terms:charmm_malformed_angle_parameters", *values)
    if k < 0.0:
        msg = "unsupported_terms:charmm_invalid_angle_parameters"
        raise TopologyImportError(msg)
    return (
        (_charmm_type_key(fields[0]), _charmm_type_key(fields[1]), _charmm_type_key(fields[2])),
        (k, float(theta), urey_k, urey_distance),
    )


def _parse_charmm_dihedral_parameter(
    fields: Sequence[str],
) -> tuple[tuple[str, str, str, str], tuple[float, float, float]]:
    if len(fields) < 7:
        msg = "unsupported_terms:charmm_malformed_dihedral_parameters"
        raise TopologyImportError(msg)
    try:
        k = parse_fortran_float(fields[4]) * KCAL_TO_KJ
        periodicity = parse_fortran_float(fields[5])
        phase = np.deg2rad(parse_fortran_float(fields[6]))
    except ValueError as exc:
        msg = "unsupported_terms:charmm_malformed_dihedral_parameters"
        raise TopologyImportError(msg) from exc
    _validate_charmm_finite(
        "unsupported_terms:charmm_malformed_dihedral_parameters",
        k,
        periodicity,
        float(phase),
    )
    key = (
        _charmm_type_key(fields[0]),
        _charmm_type_key(fields[1]),
        _charmm_type_key(fields[2]),
        _charmm_type_key(fields[3]),
    )
    return key, (k, periodicity, float(phase))


def _parse_charmm_improper_parameter(
    fields: Sequence[str],
) -> tuple[tuple[str, str, str, str], CharmmImproperParameter]:
    if len(fields) < 6:
        msg = "unsupported_terms:charmm_malformed_improper_parameters"
        raise TopologyImportError(msg)
    try:
        k = parse_fortran_float(fields[4]) * KCAL_TO_KJ
        # CHARMM uses the harmonic form only when the field before the angle is
        # zero. The value is kept so that a topology using another one is refused.
        periodicity = parse_fortran_float(fields[5]) if len(fields) >= 7 else 0.0
        phase = np.deg2rad(parse_fortran_float(fields[-1]))
        kind = "harmonic"
    except ValueError as exc:
        msg = "unsupported_terms:charmm_malformed_improper_parameters"
        raise TopologyImportError(msg) from exc
    _validate_charmm_finite(
        "unsupported_terms:charmm_malformed_improper_parameters",
        k,
        periodicity,
        float(phase),
    )
    key = (
        _charmm_type_key(fields[0]),
        _charmm_type_key(fields[1]),
        _charmm_type_key(fields[2]),
        _charmm_type_key(fields[3]),
    )
    return (
        key,
        CharmmImproperParameter(kind=kind, k=k, periodicity=periodicity, phase=float(phase)),
    )


def _parse_charmm_nonbonded_parameter(
    fields: Sequence[str],
    *,
    path: Path | None = None,
    line_number: int | None = None,
) -> tuple[str, tuple[float, float, float, float]]:
    if len(fields) < 4:
        raise TopologyImportError(
            code="charmm_malformed_nonbonded_parameters",
            path=path,
            line_number=line_number,
            section="NONBONDED",
            label="CHARMM parameter file",
            detail=f"expected at least 4 fields in NONBONDED record, got {len(fields)}",
            legacy_blocker="unsupported_terms:charmm_malformed_nonbonded_parameters",
        )
    try:
        _ignored = parse_fortran_float(fields[1])
        epsilon_kcal = parse_fortran_float(fields[2])
        rmin_half = parse_fortran_float(fields[3])
    except ValueError as exc:
        raise TopologyImportError(
            code="charmm_malformed_nonbonded_parameters",
            path=path,
            line_number=line_number,
            section="NONBONDED",
            label="CHARMM parameter file",
            detail=str(exc),
            legacy_blocker="unsupported_terms:charmm_malformed_nonbonded_parameters",
        ) from exc
    sigma = 2.0 * rmin_half * RMIN_TO_SIGMA
    epsilon = abs(epsilon_kcal) * KCAL_TO_KJ
    if len(fields) in {5, 6}:
        raise TopologyImportError(
            code="charmm_malformed_nonbonded_parameters",
            path=path,
            line_number=line_number,
            section="NONBONDED",
            label="CHARMM parameter file",
            detail=f"incomplete 1-4 NONBONDED columns (got {len(fields)} fields)",
            legacy_blocker="unsupported_terms:charmm_malformed_nonbonded_parameters",
        )
    if len(fields) >= 7:
        try:
            _ignored_14 = parse_fortran_float(fields[4])
            epsilon_14_kcal = parse_fortran_float(fields[5])
            rmin_half_14 = parse_fortran_float(fields[6])
        except ValueError as exc:
            raise TopologyImportError(
                code="charmm_malformed_nonbonded_parameters",
                path=path,
                line_number=line_number,
                section="NONBONDED",
                label="CHARMM parameter file",
                detail=str(exc),
                legacy_blocker="unsupported_terms:charmm_malformed_nonbonded_parameters",
            ) from exc
    else:
        epsilon_14_kcal = epsilon_kcal
        rmin_half_14 = rmin_half
    sigma_14 = 2.0 * rmin_half_14 * RMIN_TO_SIGMA
    epsilon_14 = abs(epsilon_14_kcal) * KCAL_TO_KJ
    _validate_charmm_finite(
        "unsupported_terms:charmm_malformed_nonbonded_parameters",
        sigma,
        epsilon,
        sigma_14,
        epsilon_14,
    )
    # A type without a well has no LJ interaction, so its zero size is stored as 1 A.
    if sigma == 0.0 and epsilon == 0.0:
        sigma = 1.0
    if sigma_14 == 0.0 and epsilon_14 == 0.0:
        sigma_14 = 1.0
    return _charmm_type_key(fields[0]), (sigma, epsilon, sigma_14, epsilon_14)


def _parse_charmm_nbfix_parameter(
    fields: Sequence[str],
) -> tuple[tuple[str, str], tuple[float, float, float, float]]:
    if len(fields) not in {4, 6}:
        msg = "unsupported_terms:nbfix_pair_overrides:malformed_entries"
        raise TopologyImportError(msg)
    try:
        epsilon = parse_fortran_float(fields[2])
        rmin = parse_fortran_float(fields[3])
        epsilon14 = parse_fortran_float(fields[4]) if len(fields) >= 6 else epsilon
        rmin14 = parse_fortran_float(fields[5]) if len(fields) >= 6 else rmin
    except ValueError as exc:
        msg = "unsupported_terms:nbfix_pair_overrides:malformed_entries"
        raise TopologyImportError(msg) from exc
    values = (rmin, epsilon, rmin14, epsilon14)
    _validate_charmm_finite("unsupported_terms:nbfix_pair_overrides:missing_values", *values)
    if rmin <= 0.0 or rmin14 <= 0.0:
        msg = "unsupported_terms:nbfix_pair_overrides:nonpositive_rmin"
        raise TopologyImportError(msg)
    left, right = sorted((_charmm_type_key(fields[0]), _charmm_type_key(fields[1])))
    return (left, right), values


def _parse_charmm_cmap_parameter(
    fields: Sequence[str],
    lines: Sequence[str],
    next_index: int,
) -> tuple[tuple[str, ...], np.ndarray, int]:
    if len(fields) < 9:
        msg = "unsupported_terms:charmm_cmap_terms"
        raise TopologyImportError(msg)
    try:
        resolution = int(fields[8])
    except ValueError as exc:
        msg = "unsupported_terms:charmm_cmap_terms"
        raise TopologyImportError(msg) from exc
    if resolution < 4:
        msg = "unsupported_terms:charmm_cmap_terms"
        raise TopologyImportError(msg)
    values = _charmm_float_fields(fields[9:])
    index = next_index
    target = resolution * resolution
    while len(values) < target and index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line or line.startswith("*"):
            continue
        values.extend(_charmm_float_fields(line.split()))
    if len(values) != target:
        msg = "unsupported_terms:charmm_cmap_terms"
        raise TopologyImportError(msg)
    grid_values = np.asarray(values, dtype=np.float64) * KCAL_TO_KJ
    _validate_charmm_finite("unsupported_terms:charmm_cmap_terms", grid_values)
    raw_grid = grid_values.astype(np.float32).reshape((resolution, resolution))
    grid = _charmm_cmap_runtime_grid(raw_grid)
    return tuple(_charmm_type_key(field) for field in fields[:8]), grid, index


def _charmm_cmap_runtime_grid(raw_grid: np.ndarray) -> np.ndarray:
    grid = np.asarray(raw_grid, dtype=np.float32)
    if grid.ndim != 2 or grid.shape[0] != grid.shape[1]:
        msg = "unsupported_terms:charmm_cmap_terms"
        raise TopologyImportError(msg)
    midpoint = grid.shape[0] // 2
    return np.roll(
        grid,
        shift=(-midpoint, -midpoint),
        axis=(0, 1),
    ).copy()


def _charmm_float_fields(fields: Sequence[str]) -> list[float]:
    values: list[float] = []
    for field_token in fields:
        try:
            values.append(parse_fortran_float(field_token))
        except ValueError as exc:
            msg = "unsupported_terms:charmm_malformed_parameter_value"
            raise TopologyImportError(msg) from exc
    return values


def _validate_charmm_finite(blocker: str, *values: Any) -> None:
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)) or np.any(np.abs(array) > np.finfo(np.float32).max):
        raise TopologyImportError(blocker)


def _charmm_type_key(atom_type: str) -> str:
    return str(atom_type).strip().upper()


def _read_charmm_coordinates(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return positions, atom names, cell lengths, and cell matrix."""

    path = Path(path)
    lines = read_text_lines(
        path,
        label="CHARMM coordinate file",
        code="charmm_missing_file",
        legacy_blocker="unsupported_terms:charmm_malformed_coordinates",
    )
    if any(line.startswith(("ATOM", "HETATM", "CRYST1")) for line in lines):
        return _read_charmm_pdb_coordinates(lines, path=path)
    return _read_charmm_crd_coordinates(lines, path=path)


def _read_charmm_pdb_coordinates(
    lines: Sequence[str],
    *,
    path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    positions: list[tuple[float, float, float]] = []
    names: list[str] = []
    cell_lengths = np.asarray([], dtype=np.float32)
    cell_matrix = np.asarray([], dtype=np.float32)
    for line_number, line in enumerate(lines, start=1):
        if line.startswith("CRYST1"):
            cell_lengths, cell_matrix = _read_charmm_pdb_cryst1(
                line, path=path, line_number=line_number
            )
            continue
        if positions and (line.startswith(("ENDMDL", "END   ")) or line.strip() == "END"):
            break
        if not line.startswith(("ATOM", "HETATM")):
            continue
        if len(line) >= 54 and line[16] not in {" ", "A", "1"}:
            continue
        try:
            if len(line) >= 54:
                name = line[12:16].strip()
                x = parse_fortran_float(line[30:38])
                y = parse_fortran_float(line[38:46])
                z = parse_fortran_float(line[46:54])
            else:
                fields = line.split()
                name = fields[2]
                x = parse_fortran_float(fields[6])
                y = parse_fortran_float(fields[7])
                z = parse_fortran_float(fields[8])
        except (ValueError, IndexError) as exc:
            raise TopologyImportError(
                code="charmm_malformed_coordinates",
                path=path,
                line_number=line_number,
                label="CHARMM PDB coordinate file",
                detail=str(exc),
                legacy_blocker="unsupported_terms:charmm_malformed_coordinates",
            ) from exc
        if not (is_finite_float32(x) and is_finite_float32(y) and is_finite_float32(z)):
            raise TopologyImportError(
                code="charmm_malformed_coordinates",
                path=path,
                line_number=line_number,
                label="CHARMM PDB coordinate file",
                detail="non-finite or out-of-range coordinate in PDB record",
                legacy_blocker="unsupported_terms:charmm_malformed_coordinates",
            )
        positions.append((x, y, z))
        names.append(name)
    if not positions:
        raise TopologyImportError(
            code="charmm_malformed_coordinates",
            path=path,
            label="CHARMM PDB coordinate file",
            detail="no valid ATOM/HETATM coordinate records found",
            legacy_blocker="unsupported_terms:charmm_malformed_coordinates",
        )
    positions_array = np.asarray(positions, dtype=np.float32)
    return positions_array, np.asarray(names, dtype="<U4"), cell_lengths, cell_matrix


def _read_charmm_pdb_cryst1(
    line: str,
    *,
    path: Path | None = None,
    line_number: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        if len(line) >= 54:
            lengths = np.asarray(
                [
                    parse_fortran_float(line[6:15]),
                    parse_fortran_float(line[15:24]),
                    parse_fortran_float(line[24:33]),
                ],
                dtype=np.float32,
            )
            angles = np.asarray(
                [
                    parse_fortran_float(line[33:40]),
                    parse_fortran_float(line[40:47]),
                    parse_fortran_float(line[47:54]),
                ],
                dtype=np.float32,
            )
        else:
            fields = line.split()
            lengths = np.asarray(
                [parse_fortran_float(value) for value in fields[1:4]], dtype=np.float32
            )
            angles = np.asarray(
                [parse_fortran_float(value) for value in fields[4:7]], dtype=np.float32
            )
    except (ValueError, IndexError) as exc:
        raise TopologyImportError(
            code="charmm_invalid_periodic_box",
            path=path,
            line_number=line_number,
            label="CHARMM PDB CRYST1",
            detail=str(exc),
            legacy_blocker="unsupported_terms:charmm_invalid_periodic_box",
        ) from exc
    if np.all(lengths == 0.0):
        return np.asarray([], dtype=np.float32), np.asarray([], dtype=np.float32)
    return _charmm_cell_from_lengths_angles(lengths, angles)


def _is_crd_int_or_overflow(field_slice: str, width: int) -> bool:
    if field_slice == "*" * width:
        return True
    stripped = field_slice.strip()
    if not stripped or " " in stripped:
        return False
    return _is_int_token(stripped)


def _parse_charmm_crd_atom_line(
    body: str,
    *,
    is_ext: bool,
) -> tuple[str, tuple[float, float, float]] | None:
    if not is_ext and len(body) >= 50:
        if (
            _is_crd_int_or_overflow(body[0:5], 5)
            and _is_crd_int_or_overflow(body[5:10], 5)
            and body[10] == " "
            and body[15] == " "
        ):
            chunks = (body[20:30].strip(), body[30:40].strip(), body[40:50].strip())
            if all(chunk and " " not in chunk for chunk in chunks):
                try:
                    return body[16:20].strip(), (
                        parse_fortran_float(chunks[0]),
                        parse_fortran_float(chunks[1]),
                        parse_fortran_float(chunks[2]),
                    )
                except ValueError:
                    pass
    elif (
        is_ext
        and len(body) >= 100
        and _is_crd_int_or_overflow(body[0:10], 10)
        and _is_crd_int_or_overflow(body[10:20], 10)
        and body[20:22] == "  "
        and body[30:32] == "  "
    ):
        chunks = (body[40:60].strip(), body[60:80].strip(), body[80:100].strip())
        if all(chunk and " " not in chunk for chunk in chunks):
            try:
                return body[32:40].strip(), (
                    parse_fortran_float(chunks[0]),
                    parse_fortran_float(chunks[1]),
                    parse_fortran_float(chunks[2]),
                )
            except ValueError:
                pass

    # Short line with fixed 2I5 prefix (handles glued `atomno` + `resno >= 10000`
    # or `*****` overflow followed by whitespace-separated tail fields).
    if (
        not is_ext
        and len(body) >= 11
        and _is_crd_int_or_overflow(body[0:5], 5)
        and _is_crd_int_or_overflow(body[5:10], 5)
        and body[10] == " "
    ):
        tail_fields = body[10:].split()
        if len(tail_fields) >= 5:
            try:
                return tail_fields[1], (
                    parse_fortran_float(tail_fields[2]),
                    parse_fortran_float(tail_fields[3]),
                    parse_fortran_float(tail_fields[4]),
                )
            except ValueError:
                pass

    fields = body.split()
    if len(fields) < 7:
        return None
    head0 = fields[0]
    if head0 not in {"*" * 5, "*" * 10}:
        if not _is_int_token(head0):
            return None
        atom_no = int(head0)
        if atom_no <= 0 or (not is_ext and atom_no > 99999):
            return None
    head1 = fields[1]
    if head1 not in {"*" * 5, "*" * 10} and not _is_int_token(head1):
        return None
    try:
        return fields[3], (
            parse_fortran_float(fields[4]),
            parse_fortran_float(fields[5]),
            parse_fortran_float(fields[6]),
        )
    except ValueError:
        return None


def _read_charmm_crd_coordinates(
    lines: Sequence[str],
    *,
    path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    header_index: int | None = None
    header_line = ""
    for idx, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if raw_line.lstrip().startswith("*"):
            continue
        header_index = idx
        header_line = stripped
        break

    if header_index is None:
        raise TopologyImportError(
            code="charmm_malformed_coordinates",
            path=path,
            line_number=max(1, len(lines)),
            label="CHARMM CRD coordinate file",
            detail="missing atom-count header line",
            legacy_blocker="unsupported_terms:charmm_malformed_coordinates",
        )
    header_tokens = header_line.split()
    try:
        atom_count = int(header_tokens[0])
    except (ValueError, IndexError) as exc:
        raise TopologyImportError(
            code="charmm_malformed_coordinates",
            path=path,
            line_number=header_index + 1,
            label="CHARMM CRD coordinate file",
            detail=str(exc),
            legacy_blocker="unsupported_terms:charmm_malformed_coordinates",
        ) from exc
    if atom_count <= 0:
        raise TopologyImportError(
            code="charmm_malformed_coordinates",
            path=path,
            line_number=header_index + 1,
            label="CHARMM CRD coordinate file",
            detail=f"non-positive atom count {atom_count}",
            legacy_blocker="unsupported_terms:charmm_malformed_coordinates",
        )
    is_ext = any(tok.upper() == "EXT" for tok in header_tokens[1:])

    positions: list[tuple[float, float, float]] = []
    names: list[str] = []
    for line_number, raw_line in enumerate(lines[header_index + 1 :], start=header_index + 2):
        if not raw_line.strip():
            continue
        body = raw_line.rstrip("\r\n")
        record = _parse_charmm_crd_atom_line(body, is_ext=is_ext)
        if record is None:
            raise TopologyImportError(
                code="charmm_malformed_coordinates",
                path=path,
                line_number=line_number,
                label="CHARMM CRD coordinate file",
                detail="malformed CHARMM .crd atom record",
                legacy_blocker="unsupported_terms:charmm_malformed_coordinates",
            )
        name, coords = record
        if not all(is_finite_float32(val) for val in coords):
            raise TopologyImportError(
                code="charmm_malformed_coordinates",
                path=path,
                line_number=line_number,
                label="CHARMM CRD coordinate file",
                detail="non-finite or out-of-range coordinate in CHARMM .crd record",
                legacy_blocker="unsupported_terms:charmm_malformed_coordinates",
            )
        positions.append(coords)
        names.append(name)

    if len(positions) != atom_count:
        raise TopologyImportError(
            code="charmm_malformed_coordinates",
            path=path,
            line_number=header_index + 1,
            label="CHARMM CRD coordinate file",
            detail=f"header declared {atom_count} atoms, parsed {len(positions)}",
            legacy_blocker="unsupported_terms:charmm_malformed_coordinates",
        )
    empty = np.asarray([], dtype=np.float32)
    return (
        np.asarray(positions, dtype=np.float32),
        np.asarray(names, dtype="<U8" if is_ext else "<U4"),
        empty,
        empty,
    )


def _read_charmm_xsc_box(path: Path) -> tuple[np.ndarray, np.ndarray]:
    path = Path(path)
    # Validate readability via `read_text_lines` so missing files raise structured errors.
    read_text_lines(
        path,
        label="CHARMM XSC box file",
        code="charmm_missing_file",
        legacy_blocker="unsupported_terms:charmm_invalid_periodic_box",
    )
    latest = read_xsc_box_vectors(path)
    if latest is None:
        raise TopologyImportError(
            code="charmm_invalid_periodic_box",
            path=path,
            label="CHARMM XSC box file",
            detail="no valid 10-column periodic box vector row found",
            legacy_blocker="unsupported_terms:charmm_invalid_periodic_box",
        )
    _step, vectors = latest
    return _validate_charmm_cell_matrix(vectors.astype(np.float32))


def _charmm_cell_from_lengths_angles(
    lengths: np.ndarray,
    angles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.asarray(lengths, dtype=np.float32)
    angles = np.asarray(angles, dtype=np.float32)
    if lengths.shape != (3,) or angles.shape != (3,):
        msg = "unsupported_terms:charmm_invalid_periodic_box"
        raise TopologyImportError(msg)
    if not np.all(np.isfinite(lengths)) or not np.all(np.isfinite(angles)):
        msg = "unsupported_terms:charmm_invalid_periodic_box"
        raise TopologyImportError(msg)
    if np.any(lengths <= 0.0):
        msg = "unsupported_terms:charmm_invalid_periodic_box"
        raise TopologyImportError(msg)
    if np.allclose(angles, np.asarray([90.0, 90.0, 90.0], dtype=np.float32), atol=1e-5):
        return lengths.astype(np.float32), np.asarray([], dtype=np.float32)
    matrix = cell_matrix_from_lengths_angles(
        lengths,
        angles,
        error_blocker="unsupported_terms:charmm_invalid_periodic_box",
    )
    return _validate_charmm_cell_matrix(matrix)


def _validate_charmm_cell_matrix(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        msg = "unsupported_terms:charmm_invalid_periodic_box"
        raise TopologyImportError(msg)
    lengths = np.linalg.norm(matrix, axis=1).astype(np.float32)
    determinant = float(np.linalg.det(matrix.astype(np.float64)))
    if not np.all(np.isfinite(lengths)) or np.any(lengths <= 0.0):
        msg = "unsupported_terms:charmm_invalid_periodic_box"
        raise TopologyImportError(msg)
    if not np.isfinite(determinant) or determinant <= 0.0:
        msg = "unsupported_terms:charmm_invalid_periodic_box"
        raise TopologyImportError(msg)
    return lengths, matrix


def _psf_atom_type_masses(path: Path) -> dict[str, float]:
    path = Path(path)
    lines = read_text_lines(
        path,
        label="CHARMM PSF",
        code="charmm_missing_file",
        legacy_blocker="unsupported_terms:charmm_malformed_psf",
    )
    masses: dict[str, float] = {}
    if not lines:
        return masses
    is_ext = "EXT" in lines[0].upper().split()
    atom_count = 0
    atom_start = 0
    for marker, count, line_index in _charmm_psf_section_headers(lines):
        if marker == "NATOM":
            atom_count = count
            atom_start = line_index + 1
            break
    if atom_count <= 0:
        return masses
    for raw_line in lines[atom_start : atom_start + atom_count]:
        parsed = _parse_charmm_psf_atom_line(raw_line, is_ext=is_ext)
        if parsed is None:
            continue
        _atom_index, _segid, _resid, _resname, _atomname, atom_type, _charge, mass = parsed
        previous = masses.get(atom_type)
        if previous is not None and abs(previous - mass) > 1e-3:
            msg = f"PSF atom type {atom_type!r} has inconsistent masses"
            raise TopologyImportError(msg)
        masses[atom_type] = mass
    return masses


def _charmm_parameter_mass_types(params: str | Path | Sequence[str | Path]) -> set[str]:
    mass_types: set[str] = set()
    for path in normalize_path_sequence(params):
        if not path.exists() or not path.is_file():
            continue
        for _ln, line in _read_charmm_logical_lines(path):
            fields = line.split()
            if len(fields) >= 3 and fields[0].upper() == "MASS":
                mass_types.add(fields[2])
    return mass_types


__all__ = [
    "CharmmImproperParameter",
    "CharmmMassPrelude",
    "CharmmParameterSetNative",
    "CharmmPsfAtom",
    "CharmmPsfTopology",
    "_charmm_cell_from_lengths_angles",
    "_charmm_cmap_runtime_grid",
    "_charmm_e14fac",
    "_charmm_float_fields",
    "_charmm_nbxmod",
    "_charmm_parameter_mass_types",
    "_charmm_parameter_section",
    "_charmm_psf_marker_name",
    "_charmm_psf_section_headers",
    "_charmm_type_key",
    "_parse_charmm_angle_parameter",
    "_parse_charmm_bond_parameter",
    "_parse_charmm_cmap_parameter",
    "_parse_charmm_dihedral_parameter",
    "_parse_charmm_improper_parameter",
    "_parse_charmm_nbfix_parameter",
    "_parse_charmm_nonbonded_parameter",
    "_psf_atom_type_masses",
    "_read_charmm_coordinates",
    "_read_charmm_crd_coordinates",
    "_read_charmm_parameters",
    "_read_charmm_pdb_coordinates",
    "_read_charmm_pdb_cryst1",
    "_read_charmm_psf",
    "_read_charmm_psf_atoms",
    "_read_charmm_psf_indices",
    "_read_charmm_xsc_box",
    "_strip_charmm_comment",
    "_validate_charmm_cell_matrix",
    "_validate_charmm_finite",
]
