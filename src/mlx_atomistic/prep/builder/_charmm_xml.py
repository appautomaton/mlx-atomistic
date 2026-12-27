"""Pure-Python CHARMM RTF/PRM/STR custom-residue to OpenMM-format XML converter."""

from __future__ import annotations

import contextlib
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from mlx_atomistic.prep.builder._chemistry import atomic_mass_from_symbol, normalize_element

KCAL_TO_KJ = 4.184
ANG_TO_NM = 0.1
DEG_TO_RAD = math.pi / 180.0
RMIN_TO_SIGMA = 2.0 ** (-1.0 / 6.0)

_PARAM_SECTIONS = frozenset({
    "ATOMS",
    "BONDS",
    "ANGLES",
    "DIHEDRALS",
    "IMPROPER",
    "IMPROPERS",
    "CMAP",
    "NONBONDED",
    "NBFIX",
    "HBOND",
    "END",
})


@dataclass
class CharmmResidueDef:
    """Parsed CHARMM RESI topology entry."""

    name: str
    charge: float = 0.0
    atoms: list[tuple[str, str, float]] = field(default_factory=list)
    bonds: list[tuple[str, str]] = field(default_factory=list)
    external_bonds: list[str] = field(default_factory=list)
    impropers: list[tuple[str, str, str, str]] = field(default_factory=list)
    cmaps: list[tuple[str, ...]] = field(default_factory=list)


@dataclass
class CharmmParsedData:
    """Aggregated CHARMM topology and parameter records."""

    masses: dict[str, tuple[float, str]] = field(default_factory=dict)
    residues: dict[str, CharmmResidueDef] = field(default_factory=dict)
    bonds: list[tuple[str, str, float, float]] = field(default_factory=list)
    angles: list[tuple[str, str, str, float, float, float, float]] = field(default_factory=list)
    dihedrals: list[tuple[str, str, str, str, float, int, float]] = field(default_factory=list)
    impropers: list[tuple[str, str, str, str, float, int, float]] = field(default_factory=list)
    nonbonded: dict[str, tuple[float, float, float | None, float | None]] = field(
        default_factory=dict
    )
    nbfix: list[tuple[str, str, float, float]] = field(default_factory=list)
    cmaps: list[tuple[tuple[str, ...], np.ndarray]] = field(default_factory=list)


def _strip_comment(line: str) -> str:
    return line.split("!", 1)[0].strip()


def _normalize_paths(paths: str | Path | Sequence[str | Path] | None) -> list[Path]:
    if paths is None:
        return []
    if isinstance(paths, (str, Path)):
        return [Path(paths)]
    return [Path(p) for p in paths]


def _guess_element_from_mass(mass: float, type_name: str) -> str:
    candidates = (
        ("H", 1.008),
        ("C", 12.011),
        ("N", 14.007),
        ("O", 15.999),
        ("F", 18.998),
        ("Na", 22.990),
        ("Mg", 24.305),
        ("P", 30.974),
        ("S", 32.06),
        ("Cl", 35.45),
        ("K", 39.098),
        ("Ca", 40.078),
        ("Fe", 55.845),
        ("Zn", 65.38),
        ("Br", 79.904),
        ("I", 126.90),
    )
    best_sym = normalize_element("", type_name)
    best_diff = 1e9
    for sym, ref_mass in candidates:
        diff = abs(ref_mass - mass)
        if diff < best_diff:
            best_diff = diff
            best_sym = sym
    if best_diff <= 1.2:
        return best_sym
    return normalize_element("", type_name)


def _parse_rtf_lines(lines: Sequence[str], out: CharmmParsedData) -> None:
    current_res: CharmmResidueDef | None = None
    in_pres = False
    decl_external_refs: set[str] = set()

    for raw in lines:
        line = _strip_comment(raw)
        if not line or line.startswith("*"):
            continue
        toks = line.split()
        head = toks[0].upper()

        if head == "MASS" and len(toks) >= 4:
            try:
                tname = toks[2].upper()
                mass = float(toks[3])
                elem = (
                    normalize_element(toks[4], tname)
                    if len(toks) >= 5 and toks[4].isalpha()
                    else _guess_element_from_mass(mass, tname)
                )
                out.masses[tname] = (mass, elem)
            except ValueError:
                pass
            continue

        if head == "DECL" and len(toks) >= 2:
            decl_external_refs.add(toks[1].upper())
            continue

        if head == "RESI" and len(toks) >= 2:
            in_pres = False
            rname = toks[1].upper()
            try:
                q_val = float(toks[2]) if len(toks) >= 3 else 0.0
            except ValueError:
                q_val = 0.0
            current_res = CharmmResidueDef(name=rname, charge=q_val)
            out.residues[rname] = current_res
            continue

        if head == "PRES":
            in_pres = True
            current_res = None
            continue

        if head in {"END", "RETURN"}:
            current_res = None
            in_pres = False
            continue

        if in_pres or current_res is None:
            continue

        if head == "ATOM" and len(toks) >= 4:
            with contextlib.suppress(ValueError):
                current_res.atoms.append((toks[1].upper(), toks[2].upper(), float(toks[3])))
        elif head in {"BOND", "DOUBLE", "DOUB", "TRIPLE", "TRIP"}:
            pair_toks = toks[1:]
            for idx in range(0, len(pair_toks) - 1, 2):
                a1 = pair_toks[idx].upper()
                a2 = pair_toks[idx + 1].upper()
                if a1.startswith(("+", "-")):
                    if a2 not in current_res.external_bonds:
                        current_res.external_bonds.append(a2)
                elif a2.startswith(("+", "-")):
                    if a1 not in current_res.external_bonds:
                        current_res.external_bonds.append(a1)
                else:
                    current_res.bonds.append((a1, a2))
        elif head in {"IMPR", "IMPH"}:
            quad_toks = toks[1:]
            for idx in range(0, len(quad_toks) - 3, 4):
                q = tuple(tok.upper() for tok in quad_toks[idx : idx + 4])
                current_res.impropers.append((q[0], q[1], q[2], q[3]))
                if (
                    "-C" in q
                    and "N" in {a[0] for a in current_res.atoms}
                    and "N" not in current_res.external_bonds
                ):
                    current_res.external_bonds.append("N")
        elif head == "CMAP" and len(toks) >= 9:
            cmap_atoms = tuple(tok.upper() for tok in toks[1:9])
            current_res.cmaps.append(cmap_atoms)
            if (
                "-C" in cmap_atoms
                and "N" in {a[0] for a in current_res.atoms}
                and "N" not in current_res.external_bonds
            ):
                current_res.external_bonds.append("N")
        elif head == "IC" and len(toks) >= 5:
            ic_atoms = [tok.upper().lstrip("*") for tok in toks[1:5]]
            if (
                "-C" in ic_atoms
                and "N" in {a[0] for a in current_res.atoms}
                and "N" not in current_res.external_bonds
            ):
                current_res.external_bonds.append("N")

    # Ensure standard peptide residues declaring -C and bonded to +N also expose N external bond.
    if "-C" in decl_external_refs:
        for res in out.residues.values():
            atom_names = {a[0] for a in res.atoms}
            if "C" in res.external_bonds and "N" in atom_names and "N" not in res.external_bonds:
                res.external_bonds.append("N")


def _parse_prm_lines(lines: Sequence[str], out: CharmmParsedData) -> None:
    section: str | None = None
    idx = 0
    n_lines = len(lines)
    while idx < n_lines:
        line = _strip_comment(lines[idx])
        idx += 1
        if not line or line.startswith("*"):
            continue
        toks = line.split()
        head = toks[0].upper()
        if head in _PARAM_SECTIONS:
            section = "IMPROPER" if head == "IMPROPERS" else head
            if section == "END":
                section = None
            continue
        if head in {
            "READ", "RETURN", "TITLE", "CUTNB", "CTOFNB", "CTONNB", "EPS", "E14FAC", "WMIN"
        }:
            continue

        if section == "ATOMS" and head == "MASS" and len(toks) >= 4:
            with contextlib.suppress(ValueError):
                tname = toks[2].upper()
                mass = float(toks[3])
                elem = (
                    normalize_element(toks[4], tname)
                    if len(toks) >= 5 and toks[4].isalpha()
                    else _guess_element_from_mass(mass, tname)
                )
                out.masses[tname] = (mass, elem)
            continue

        if section == "BONDS" and len(toks) >= 4:
            with contextlib.suppress(ValueError):
                out.bonds.append((toks[0].upper(), toks[1].upper(), float(toks[2]), float(toks[3])))
        elif section == "ANGLES" and len(toks) >= 5:
            with contextlib.suppress(ValueError):
                kth = float(toks[3])
                th0 = float(toks[4])
                kub = float(toks[5]) if len(toks) >= 7 else 0.0
                s0 = float(toks[6]) if len(toks) >= 7 else 0.0
                out.angles.append(
                    (toks[0].upper(), toks[1].upper(), toks[2].upper(), kth, th0, kub, s0)
                )
        elif section == "DIHEDRALS" and len(toks) >= 7:
            with contextlib.suppress(ValueError):
                out.dihedrals.append(
                    (
                        toks[0].upper(),
                        toks[1].upper(),
                        toks[2].upper(),
                        toks[3].upper(),
                        float(toks[4]),
                        int(float(toks[5])),
                        float(toks[6]),
                    )
                )
        elif section == "IMPROPER" and len(toks) >= 7:
            with contextlib.suppress(ValueError):
                out.impropers.append(
                    (
                        toks[0].upper(),
                        toks[1].upper(),
                        toks[2].upper(),
                        toks[3].upper(),
                        float(toks[4]),
                        int(float(toks[5])),
                        float(toks[6]),
                    )
                )
        elif section == "NONBONDED" and len(toks) >= 4:
            if head in {"NONBONDED", "NBXMOD", "ATOM", "CDIEL", "FSHIFT", "VATOM", "VFSWITCH"}:
                continue
            try:
                _ = float(toks[1])
                eps_kcal = float(toks[2])
                rmin_half = float(toks[3])
                sig_nm = 2.0 * rmin_half * RMIN_TO_SIGMA * ANG_TO_NM
                eps_kj = abs(eps_kcal) * KCAL_TO_KJ
                sig14_nm: float | None = None
                eps14_kj: float | None = None
                if len(toks) >= 7:
                    _ = float(toks[4])
                    eps14_kj = abs(float(toks[5])) * KCAL_TO_KJ
                    sig14_nm = 2.0 * float(toks[6]) * RMIN_TO_SIGMA * ANG_TO_NM
                out.nonbonded[toks[0].upper()] = (sig_nm, eps_kj, sig14_nm, eps14_kj)
            except ValueError:
                pass
        elif section == "NBFIX" and len(toks) >= 4:
            try:
                eps_kj = abs(float(toks[2])) * KCAL_TO_KJ
                sig_nm = float(toks[3]) * RMIN_TO_SIGMA * ANG_TO_NM
                out.nbfix.append((toks[0].upper(), toks[1].upper(), sig_nm, eps_kj))
            except ValueError:
                pass
        elif section == "CMAP" and len(toks) >= 9:
            try:
                types8 = tuple(tok.upper() for tok in toks[:8])
                res_n = int(toks[8])
            except ValueError:
                continue
            vals = [float(t) for t in toks[9:]]
            target = res_n * res_n
            while len(vals) < target and idx < n_lines:
                sub = _strip_comment(lines[idx])
                idx += 1
                if not sub or sub.startswith("*"):
                    continue
                for tok in sub.split():
                    vals.append(float(tok))
            if len(vals) == target:
                raw_grid = (np.asarray(vals, dtype=np.float64) * KCAL_TO_KJ).reshape((res_n, res_n))
                half = res_n // 2
                # Shift CHARMM origin (-pi, -pi) to OpenMM origin (0, 0), column-major.
                shifted = np.roll(raw_grid, shift=(-half, -half), axis=(0, 1))
                out.cmaps.append((types8, shifted))


def _parse_charmm_file(path: Path, out: CharmmParsedData) -> None:
    text = path.read_text(encoding="utf-8", errors="replace")
    suffix = path.suffix.lower()
    if suffix == ".str":
        # Split stream file into read rtf / read para blocks.
        lines = text.splitlines()
        mode: str | None = None
        buf: list[str] = []

        def _flush() -> None:
            if not buf or mode is None:
                return
            if mode == "rtf":
                _parse_rtf_lines(buf, out)
            elif mode == "prm":
                _parse_prm_lines(buf, out)
            buf.clear()

        for line in lines:
            stripped = _strip_comment(line)
            if re.match(r"^read\s+rtf\b", stripped, flags=re.IGNORECASE):
                _flush()
                mode = "rtf"
                continue
            if re.match(r"^read\s+para", stripped, flags=re.IGNORECASE):
                _flush()
                mode = "prm"
                continue
            buf.append(line)
        _flush()
        return

    lines = text.splitlines()
    if suffix in {".prm", ".par"}:
        _parse_prm_lines(lines, out)
    else:
        _parse_rtf_lines(lines, out)


def charmm_residue_to_xml(
    str_or_rtf_paths: str | Path | Sequence[str | Path],
    residue_names: str | Sequence[str],
    *,
    prm_paths: str | Path | Sequence[str | Path] | None = None,
    output_path: str | Path | None = None,
    class_to_type_map: Mapping[str, str] | None = None,
    include_atom_types: bool = True,
    include_nonbonded: bool = True,
    extra_env_classes: Sequence[str] = (),
) -> str:
    """Convert CHARMM RTF/PRM/STR custom residues into OpenMM-format XML.

    Args:
        str_or_rtf_paths: One or more CHARMM ``.str`` or ``.rtf`` files defining
            the custom residues (and optionally inline parameters).
        residue_names: One or more CHARMM ``RESI`` names to convert.
        prm_paths: Optional CHARMM ``.prm`` or ``.str`` parameter files supplying
            bond, angle, Urey-Bradley, dihedral, improper, CMAP, and nonbonded
            parameters.
        output_path: Optional destination path to write the generated XML file.
        class_to_type_map: Optional mapping from CHARMM atom type/class names to
            existing XML atom type names when extending a parent XML force field.
        include_atom_types: Emit ``<AtomTypes>`` definitions for residue atom
            types not overridden by ``class_to_type_map``.
        include_nonbonded: Emit zero-epsilon ``<NonbondedForce>`` entries paired
            with ``<LennardJonesForce>`` (including 1-4 LJ overrides and NBFIX
            records when present) for included atom types.
        extra_env_classes: Extra atom type/class names (such as flanking peptide
            backbone types) to include when filtering bonded parameter records.

    Returns:
        UTF-8 XML string consumable directly by ``XMLForceField``.
    """

    top_paths = _normalize_paths(str_or_rtf_paths)
    param_paths = _normalize_paths(prm_paths)
    if not top_paths:
        msg = "charmm_residue_to_xml requires at least one RTF or STR file"
        raise ValueError(msg)

    requested = (
        [residue_names.strip().upper()]
        if isinstance(residue_names, str)
        else [name.strip().upper() for name in residue_names]
    )
    if not requested:
        msg = "residue_names must contain at least one residue name"
        raise ValueError(msg)

    parsed = CharmmParsedData()
    for path in top_paths:
        if not path.exists():
            msg = f"CHARMM topology/stream file not found: {path}"
            raise FileNotFoundError(msg)
        _parse_charmm_file(path, parsed)
    for path in param_paths:
        if not path.exists():
            msg = f"CHARMM parameter file not found: {path}"
            raise FileNotFoundError(msg)
        _parse_charmm_file(path, parsed)

    missing = [name for name in requested if name not in parsed.residues]
    if missing:
        msg = f"CHARMM residue(s) not found in input files: {', '.join(missing)}"
        raise ValueError(msg)

    type_map = {k.upper(): v for k, v in (class_to_type_map or {}).items()}
    used_classes: set[str] = set()
    for rname in requested:
        for _, atype, _ in parsed.residues[rname].atoms:
            used_classes.add(atype.upper())

    env_classes = used_classes | {c.upper() for c in extra_env_classes} | {"X"}

    root = ET.Element("ForceField")

    # 1. AtomTypes
    if include_atom_types:
        types_el = ET.SubElement(root, "AtomTypes")
        for cls_name in sorted(used_classes):
            if cls_name in type_map:
                continue
            mass_info = parsed.masses.get(cls_name)
            if mass_info is not None:
                mass, elem = mass_info
            else:
                elem = normalize_element("", cls_name)
                mass = atomic_mass_from_symbol(elem)
            ET.SubElement(
                types_el,
                "Type",
                name=cls_name,
                **{"class": cls_name},
                element=elem,
                mass=f"{mass:.6f}",
            )

    # 2. Residues
    residues_el = ET.SubElement(root, "Residues")
    for rname in requested:
        rdef = parsed.residues[rname]
        res_el = ET.SubElement(residues_el, "Residue", name=rdef.name)
        for aname, acls, q_val in rdef.atoms:
            xml_type = type_map.get(acls, acls)
            ET.SubElement(res_el, "Atom", name=aname, type=xml_type, charge=f"{q_val:.6f}")
        for a1, a2 in rdef.bonds:
            ET.SubElement(res_el, "Bond", atomName1=a1, atomName2=a2)
        for ext_name in rdef.external_bonds:
            ET.SubElement(res_el, "ExternalBond", atomName=ext_name)

    # 3. HarmonicBondForce
    bond_records: list[tuple[str, str, float, float]] = []
    seen_bonds: set[tuple[str, str]] = set()
    for c1, c2, kb, b0 in parsed.bonds:
        if c1 in env_classes and c2 in env_classes and (c1 in used_classes or c2 in used_classes):
            key = (c1, c2) if c1 <= c2 else (c2, c1)
            if key not in seen_bonds:
                seen_bonds.add(key)
                k_nm2 = 2.0 * kb * KCAL_TO_KJ / (ANG_TO_NM**2)
                bond_records.append((c1, c2, b0 * ANG_TO_NM, k_nm2))
    if bond_records:
        hb_el = ET.SubElement(root, "HarmonicBondForce")
        for c1, c2, length_nm, k_nm2 in bond_records:
            ET.SubElement(
                hb_el,
                "Bond",
                class1=c1,
                class2=c2,
                length=f"{length_nm:.6f}",
                k=f"{k_nm2:.6f}",
            )

    # 4. HarmonicAngleForce and AmoebaUreyBradleyForce
    angle_records: list[tuple[str, str, str, float, float]] = []
    ub_records: list[tuple[str, str, str, float, float]] = []
    seen_angles: set[tuple[str, tuple[str, str]]] = set()
    for c1, c2, c3, kth, th0, kub, s0 in parsed.angles:
        if (
            c1 in env_classes
            and c2 in env_classes
            and c3 in env_classes
            and any(c in used_classes for c in (c1, c2, c3))
        ):
            key = (c2, (c1, c3) if c1 <= c3 else (c3, c1))
            if key not in seen_angles:
                seen_angles.add(key)
                angle_records.append((c1, c2, c3, th0 * DEG_TO_RAD, 2.0 * kth * KCAL_TO_KJ))
                if kub > 0.0 and s0 > 0.0:
                    # OpenMM AmoebaUreyBradleyForce uses V = k*(r - d)^2, matching CHARMM Kub.
                    ub_records.append(
                        (c1, c2, c3, s0 * ANG_TO_NM, kub * KCAL_TO_KJ / (ANG_TO_NM**2))
                    )
    if angle_records:
        ha_el = ET.SubElement(root, "HarmonicAngleForce")
        for c1, c2, c3, ang_rad, k_rad2 in angle_records:
            ET.SubElement(
                ha_el,
                "Angle",
                class1=c1,
                class2=c2,
                class3=c3,
                angle=f"{ang_rad:.8f}",
                k=f"{k_rad2:.6f}",
            )
    if ub_records:
        ub_el = ET.SubElement(root, "AmoebaUreyBradleyForce")
        for c1, c2, c3, d_nm, k_nm2 in ub_records:
            ET.SubElement(
                ub_el,
                "UreyBradley",
                class1=c1,
                class2=c2,
                class3=c3,
                d=f"{d_nm:.6f}",
                k=f"{k_nm2:.6f}",
            )

    # 5. PeriodicTorsionForce (propers and periodic CHARMM impropers with n_per > 0)
    dih_groups: dict[tuple[str, str, str, str], dict[int, tuple[float, float]]] = {}
    for c1, c2, c3, c4, kchi, n_per, delta in parsed.dihedrals:
        if (
            all(c in env_classes for c in (c1, c2, c3, c4))
            and any(c in used_classes for c in (c1, c2, c3, c4))
        ):
            if n_per <= 0:
                msg = (
                    f"proper dihedral {(c1, c2, c3, c4)} must have positive "
                    f"periodicity, got {n_per}"
                )
                raise ValueError(msg)
            cs = (c1, c2, c3, c4)
            canon = min(cs, cs[::-1])
            dih_groups.setdefault(canon, {})[n_per] = (delta * DEG_TO_RAD, kchi * KCAL_TO_KJ)

    periodic_imp_groups: dict[tuple[str, str, str, str], dict[int, tuple[float, float]]] = {}
    harm_imp_records: list[tuple[str, str, str, str, float, float]] = []
    seen_harm_imps: set[tuple[str, str, str, str]] = set()
    for c1, c2, c3, c4, kpsi, n_per, psi0 in parsed.impropers:
        if (
            all(c in env_classes for c in (c1, c2, c3, c4))
            and any(c in used_classes for c in (c1, c2, c3, c4))
        ):
            if n_per < 0:
                msg = (
                    f"improper {(c1, c2, c3, c4)} must have non-negative "
                    f"periodicity, got {n_per}"
                )
                raise ValueError(msg)
            key = (c1, c2, c3, c4)
            if n_per > 0:
                periodic_imp_groups.setdefault(key, {})[n_per] = (
                    psi0 * DEG_TO_RAD,
                    kpsi * KCAL_TO_KJ,
                )
            elif key not in seen_harm_imps:
                seen_harm_imps.add(key)
                harm_imp_records.append((c1, c2, c3, c4, kpsi * KCAL_TO_KJ, psi0 * DEG_TO_RAD))

    def _wildcard_sort_key(
        item: tuple[tuple[str, str, str, str], dict[int, tuple[float, float]]],
    ) -> tuple[int, tuple[str, str, str, str]]:
        quad = item[0]
        return (sum(1 for cls in quad if cls == "X"), quad)

    if dih_groups or periodic_imp_groups:
        pt_el = ET.SubElement(root, "PeriodicTorsionForce", ordering="charmm")
        for (c1, c2, c3, c4), per_map in sorted(dih_groups.items(), key=_wildcard_sort_key):
            attrs: dict[str, str] = {
                "class1": "" if c1 == "X" else c1,
                "class2": "" if c2 == "X" else c2,
                "class3": "" if c3 == "X" else c3,
                "class4": "" if c4 == "X" else c4,
            }
            for idx, (per, (phase, kv)) in enumerate(sorted(per_map.items()), start=1):
                attrs[f"periodicity{idx}"] = str(per)
                attrs[f"phase{idx}"] = f"{phase:.8f}"
                attrs[f"k{idx}"] = f"{kv:.6f}"
            ET.SubElement(pt_el, "Proper", **attrs)
        for (c1, c2, c3, c4), per_map in sorted(
            periodic_imp_groups.items(), key=_wildcard_sort_key
        ):
            attrs = {
                "class1": "" if c1 == "X" else c1,
                "class2": "" if c2 == "X" else c2,
                "class3": "" if c3 == "X" else c3,
                "class4": "" if c4 == "X" else c4,
            }
            for idx, (per, (phase, kv)) in enumerate(sorted(per_map.items()), start=1):
                attrs[f"periodicity{idx}"] = str(per)
                attrs[f"phase{idx}"] = f"{phase:.8f}"
                attrs[f"k{idx}"] = f"{kv:.6f}"
            ET.SubElement(pt_el, "Improper", **attrs)

    # 6. CustomTorsionForce (CHARMM harmonic impropers with n_per == 0)
    if harm_imp_records:
        harm_imp_records.sort(
            key=lambda rec: (sum(1 for cls in rec[:4] if cls == "X"), rec[:4])
        )
        ct_el = ET.SubElement(
            root,
            "CustomTorsionForce",
            energy="k*atan2(sin(theta-theta0),cos(theta-theta0))^2",
            ordering="charmm",
        )
        ET.SubElement(ct_el, "PerTorsionParameter", name="k")
        ET.SubElement(ct_el, "PerTorsionParameter", name="theta0")
        for c1, c2, c3, c4, k_val, th0 in harm_imp_records:
            ET.SubElement(
                ct_el,
                "Improper",
                class1="" if c1 == "X" else c1,
                class2="" if c2 == "X" else c2,
                class3="" if c3 == "X" else c3,
                class4="" if c4 == "X" else c4,
                k=f"{k_val:.6f}",
                theta0=f"{th0:.8f}",
            )

    # 7. CMAPTorsionForce
    cmap_entries: list[tuple[tuple[str, str, str, str, str], np.ndarray]] = []
    for types8, grid in parsed.cmaps:
        if (
            all(t in env_classes for t in types8)
            and any(t in used_classes for t in types8)
            and types8[1:4] == types8[4:7]
        ):
            cmap_entries.append(((types8[0], types8[1], types8[2], types8[3], types8[7]), grid))
    if cmap_entries:
        cm_el = ET.SubElement(root, "CMAPTorsionForce")
        for _, grid in cmap_entries:
            map_el = ET.SubElement(cm_el, "Map")
            # OpenMM XML stores phi varying fastest (column-major of [phi, psi]).
            flat_vals = grid.T.ravel()
            map_el.text = " ".join(f"{float(v):.6f}" for v in flat_vals)
        for m_idx, ((t1, t2, t3, t4, t5), _) in enumerate(cmap_entries):
            ET.SubElement(
                cm_el,
                "Torsion",
                class1=t1,
                class2=t2,
                class3=t3,
                class4=t4,
                class5=t5,
                map=str(m_idx),
            )

    # 8. NonbondedForce + LennardJonesForce (always zero-epsilon NonbondedForce +
    # LennardJonesForce so generated XML composes cleanly with charmm36_2024.xml).
    if include_nonbonded:
        relevant_nb = [
            cls
            for cls in sorted(used_classes)
            if cls in parsed.nonbonded and cls not in type_map
        ]
        relevant_nbfix = [
            rec
            for rec in parsed.nbfix
            if rec[0] in env_classes
            and rec[1] in env_classes
            and (rec[0] in used_classes or rec[1] in used_classes)
        ]
        if relevant_nb or relevant_nbfix:
            nb_el = ET.SubElement(root, "NonbondedForce", coulomb14scale="1.0", lj14scale="1.0")
            ET.SubElement(nb_el, "UseAttributeFromResidue", name="charge")
            lj_el = ET.SubElement(root, "LennardJonesForce", lj14scale="1.0")
            for cls in relevant_nb:
                sig_nm, eps_kj, sig14_nm, eps14_kj = parsed.nonbonded[cls]
                ET.SubElement(nb_el, "Atom", **{"class": cls}, sigma="1.0", epsilon="0.0")
                lj_attrs: dict[str, str] = {
                    "class": cls,
                    "sigma": f"{sig_nm:.8f}",
                    "epsilon": f"{eps_kj:.8f}",
                }
                if sig14_nm is not None:
                    lj_attrs["sigma14"] = f"{sig14_nm:.8f}"
                if eps14_kj is not None:
                    lj_attrs["epsilon14"] = f"{eps14_kj:.8f}"
                ET.SubElement(lj_el, "Atom", **lj_attrs)
            for c1, c2, sig_nm, eps_kj in relevant_nbfix:
                ET.SubElement(
                    lj_el,
                    "NBFixPair",
                    class1=c1,
                    class2=c2,
                    sigma=f"{sig_nm:.8f}",
                    epsilon=f"{eps_kj:.8f}",
                )

    ET.indent(root, space="  ")
    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    xml_text = xml_bytes.decode("utf-8") + "\n"
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(xml_text, encoding="utf-8")
    return xml_text
