"""Pure-Python OpenMM-format XML force-field parser and PreparedSystem builder."""

from __future__ import annotations

import ast
import itertools
import math
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from mlx_atomistic.mm import molecule_identity_sha256, normalize_molecule_ids
from mlx_atomistic.pme import PME_SUPPORTED_ASSIGNMENT_ORDERS, normalize_pme_background_policy
from mlx_atomistic.prep.builder._chemistry import (
    TIP3P_HH_DISTANCE_A,
    TIP3P_HOH_ANGLE_RAD,
    TIP3P_OH_DISTANCE_A,
    atomic_mass_from_symbol,
    is_ion_residue,
    is_protein_residue,
    is_water_residue,
    normalize_element,
)
from mlx_atomistic.prep.builder._structure import Residue, Structure
from mlx_atomistic.prep.hmr import apply_hydrogen_mass_repartitioning
from mlx_atomistic.prep.schema import (
    ARTIFACT_VERSION,
    PreparedSystem,
    PreparedSystemMetadata,
    empty_indices,
    empty_string_pairs,
)

BUNDLED_FF_DATA_DIR = Path(__file__).resolve().parent.parent / "ff_data"
NM_TO_ANGSTROM = 10.0
NM2_TO_ANGSTROM2 = 100.0
_FFT_LEGAL_PRIME_FACTORS = (2, 3, 5, 7, 11, 13)
_DEFAULT_PME_CHARGE_TOLERANCE = 1.0e-4

_WATER_TEMPLATE_ALIASES: frozenset[str] = frozenset({"HOH", "WAT", "TIP3", "TP3", "SOL", "T3P"})
_ION_TEMPLATE_ALIASES: dict[str, str] = {
    "SOD": "NA",
    "NA+": "NA",
    "CLA": "CL",
    "CL-": "CL",
    "POT": "K",
    "K+": "K",
    "I": "IOD",
}


def resolve_ff_xml_path(spec: str | Path) -> Path:
    """Resolve an OpenMM XML path against disk or bundled ff_data."""

    candidate = Path(spec)
    if candidate.exists():
        return candidate
    bundled = BUNDLED_FF_DATA_DIR / str(spec)
    if bundled.exists():
        return bundled
    msg = f"force-field XML file not found: {spec} (checked {candidate} and {bundled})"
    raise FileNotFoundError(msg)


@dataclass(frozen=True)
class AtomTypeDef:
    """Single <AtomTypes>/<Type> entry."""

    name: str
    atom_class: str
    element: str
    mass: float


@dataclass(frozen=True)
class TemplateAtom:
    """Single atom inside a residue template."""

    name: str
    atom_type: str
    element: str
    charge: float | None = None


@dataclass
class ResidueTemplate:
    """Residue topology template parsed from <Residues>/<Residue>."""

    name: str
    atoms: list[TemplateAtom] = field(default_factory=list)
    bonds: list[tuple[int, int]] = field(default_factory=list)
    external_bonds: list[int] = field(default_factory=list)
    allowed_patches: list[str] = field(default_factory=list)
    override_level: int = 0
    _atom_index_by_name: dict[str, int] = field(default_factory=dict, repr=False)

    def rebuild_index(self) -> None:
        self._atom_index_by_name = {atom.name: idx for idx, atom in enumerate(self.atoms)}

    def atom_index(self, name: str) -> int:
        if not self._atom_index_by_name and self.atoms:
            self.rebuild_index()
        return self._atom_index_by_name[name]

    def adjacency(self) -> list[list[int]]:
        adj: list[list[int]] = [[] for _ in self.atoms]
        for i, j in self.bonds:
            adj[i].append(j)
            adj[j].append(i)
        return adj

    def external_counts(self) -> list[int]:
        counts = [0] * len(self.atoms)
        for idx in self.external_bonds:
            counts[idx] += 1
        return counts


@dataclass
class PatchDef:
    """Single-residue or multi-residue <Patches>/<Patch> definition."""

    name: str
    num_residues: int
    added_atoms: list[tuple[int, str, str, float | None]] = field(default_factory=list)
    removed_atoms: list[tuple[int, str]] = field(default_factory=list)
    changed_atoms: list[tuple[int, str, str, float | None]] = field(default_factory=list)
    added_bonds: list[tuple[int, str, int, str]] = field(default_factory=list)
    removed_bonds: list[tuple[int, str, int, str]] = field(default_factory=list)
    added_external_bonds: list[tuple[int, str]] = field(default_factory=list)
    removed_external_bonds: list[tuple[int, str]] = field(default_factory=list)
    apply_to_residues: dict[int, list[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class BondParam:
    """Parsed <HarmonicBondForce>/<Bond> parameter in XML units (nm, kJ/(mol*nm^2))."""

    types1: frozenset[str]
    types2: frozenset[str]
    length_nm: float
    k_nm2: float


@dataclass(frozen=True)
class AngleParam:
    """Parsed <HarmonicAngleForce>/<Angle> parameter in XML units (rad, kJ/(mol*rad^2))."""

    types1: frozenset[str]
    types2: frozenset[str]
    types3: frozenset[str]
    angle_rad: float
    k_rad2: float


@dataclass(frozen=True)
class UreyBradleyParam:
    """Parsed <AmoebaUreyBradleyForce>/<UreyBradley> parameter (nm, kJ/(mol*nm^2))."""

    types1: frozenset[str]
    types2: frozenset[str]
    types3: frozenset[str]
    d_nm: float
    k_nm2: float


@dataclass(frozen=True)
class PeriodicTorsionParam:
    """Parsed <PeriodicTorsionForce> proper or improper torsion definition."""

    types1: frozenset[str]
    types2: frozenset[str]
    types3: frozenset[str]
    types4: frozenset[str]
    terms: tuple[tuple[int, float, float], ...]
    has_wildcard: bool
    ordering: str = "default"


@dataclass(frozen=True)
class HarmonicImproperParam:
    """Parsed <CustomTorsionForce> CHARMM harmonic improper definition."""

    types1: frozenset[str]
    types2: frozenset[str]
    types3: frozenset[str]
    types4: frozenset[str]
    k_rad2: float
    theta0_rad: float
    has_wildcard: bool
    ordering: str = "charmm"


@dataclass(frozen=True)
class CMAPTorsionParam:
    """Parsed <CMAPTorsionForce>/<Torsion> entry."""

    types1: frozenset[str]
    types2: frozenset[str]
    types3: frozenset[str]
    types4: frozenset[str]
    types5: frozenset[str]
    map_index: int
    has_wildcard: bool


@dataclass(frozen=True)
class NonbondedAtomParam:
    """Parsed per-type nonbonded parameters in XML units (e, nm, kJ/mol)."""

    charge: float | None
    sigma_nm: float
    epsilon_kj: float


@dataclass(frozen=True)
class LJAtomParam:
    """Parsed <LennardJonesForce>/<Atom> parameters in XML units (nm, kJ/mol)."""

    sigma_nm: float
    epsilon_kj: float
    sigma14_nm: float | None = None
    epsilon14_kj: float | None = None


@dataclass(frozen=True)
class NBFixParam:
    """Parsed <LennardJonesForce>/<NBFixPair> override in XML units (nm, kJ/mol)."""

    types1: frozenset[str]
    types2: frozenset[str]
    sigma_nm: float
    epsilon_kj: float


def _parse_patch_atom_ref(raw: str) -> tuple[int, str]:
    if ":" in raw:
        left, right = raw.split(":", 1)
        return int(left) - 1, right.strip()
    return 0, raw.strip()


def _parse_bool_attr(raw: str | None) -> bool | None:
    if raw is None:
        return None
    lower = raw.strip().lower()
    if lower in {"true", "1", "yes"}:
        return True
    if lower in {"false", "0", "no"}:
        return False
    msg = f"invalid boolean XML attribute value: {raw!r}"
    raise ValueError(msg)


def _fft_legal_pme_dimension(minimum: int) -> int:
    candidate = max(4, int(minimum))
    while True:
        rem = candidate
        for factor in _FFT_LEGAL_PRIME_FACTORS:
            while rem > 1 and rem % factor == 0:
                rem //= factor
        if rem == 1:
            return candidate
        candidate += 1


def _graph_signature(
    elements: Sequence[str],
    adj: Sequence[Sequence[int]],
    ext_counts: Sequence[int],
) -> tuple[int, tuple[tuple[str, int], ...], tuple[tuple[str, int, int], ...]]:
    n_atoms = len(elements)
    elem_counts = tuple(sorted(Counter(elements).items()))
    node_sigs = tuple(
        sorted((elements[i], len(adj[i]), ext_counts[i]) for i in range(n_atoms))
    )
    return (n_atoms, elem_counts, node_sigs)


def _node_wl_signature(
    elements: Sequence[str],
    adj: Sequence[Sequence[int]],
    ext_counts: Sequence[int],
) -> list[tuple[str, int, int, tuple[tuple[str, int, int], ...]]]:
    base = [(elements[i], len(adj[i]), ext_counts[i]) for i in range(len(elements))]
    sigs = []
    for i in range(len(elements)):
        nbr_sig = tuple(sorted(base[j] for j in adj[i]))
        sigs.append((base[i][0], base[i][1], base[i][2], nbr_sig))
    return sigs


def _match_template_graph(
    res_names: Sequence[str],
    res_elements: Sequence[str],
    res_adj: Sequence[Sequence[int]],
    res_ext: Sequence[int],
    template: ResidueTemplate,
) -> list[int] | None:
    """Return mapping res_atom_idx -> template_atom_idx if graphs are isomorphic."""

    n = len(res_elements)
    if n != len(template.atoms):
        return None
    tmpl_elements = [a.element for a in template.atoms]
    tmpl_adj = template.adjacency()
    tmpl_ext = template.external_counts()
    tmpl_names = [a.name for a in template.atoms]

    res_wl = _node_wl_signature(res_elements, res_adj, res_ext)
    tmpl_wl = _node_wl_signature(tmpl_elements, tmpl_adj, tmpl_ext)

    if Counter(res_wl) != Counter(tmpl_wl):
        return None

    tmpl_by_wl: dict[Any, list[int]] = defaultdict(list)
    for j, sig in enumerate(tmpl_wl):
        tmpl_by_wl[sig].append(j)

    candidates: list[list[int]] = []
    for i, sig in enumerate(res_wl):
        cands = list(tmpl_by_wl[sig])
        if not cands:
            return None
        # Prefer exact atom-name match first to keep symmetric labels aligned.
        rname = res_names[i]
        cands.sort(key=lambda j: (0 if tmpl_names[j] == rname else 1, j))
        candidates.append(cands)

    res_adj_sets = [set(nbrs) for nbrs in res_adj]
    tmpl_adj_sets = [set(nbrs) for nbrs in tmpl_adj]

    # Order variables by fewest candidates first, then highest degree.
    order = sorted(range(n), key=lambda i: (len(candidates[i]), -len(res_adj[i]), i))
    mapping = [-1] * n
    used = [False] * n

    def _backtrack(depth: int) -> bool:
        if depth == n:
            return True
        u = order[depth]
        u_nbrs = res_adj_sets[u]
        for v in candidates[u]:
            if used[v]:
                continue
            v_nbrs = tmpl_adj_sets[v]
            ok = True
            for u2 in u_nbrs:
                v2 = mapping[u2]
                if v2 != -1 and v2 not in v_nbrs:
                    ok = False
                    break
            if not ok:
                continue
            mapping[u] = v
            used[v] = True
            if _backtrack(depth + 1):
                return True
            mapping[u] = -1
            used[v] = False
        return False

    if _backtrack(0):
        return mapping
    return None


def _compute_molecule_ids(
    n_atoms: int,
    bonds: np.ndarray,
    constraints: np.ndarray,
) -> np.ndarray:
    parent = list(range(n_atoms))

    def _find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while x != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for arr in (bonds, constraints):
        for i, j in np.asarray(arr, dtype=np.int32).reshape((-1, 2)).tolist():
            _union(int(i), int(j))

    label_map: dict[int, int] = {}
    out = np.empty((n_atoms,), dtype=np.int32)
    for idx in range(n_atoms):
        root = _find(idx)
        if root not in label_map:
            label_map[root] = len(label_map)
        out[idx] = label_map[root]
    return normalize_molecule_ids(out, atom_count=n_atoms)


class XMLForceField:
    """Pure-Python OpenMM-format XML force field and parameterizer."""

    def __init__(self, *xml_files: str | Path) -> None:
        self.source_files: list[str] = []
        self.atom_types: dict[str, AtomTypeDef] = {}
        self.class_to_types: dict[str, set[str]] = defaultdict(set)
        self.residues: dict[str, ResidueTemplate] = {}
        self.patches: dict[str, PatchDef] = {}

        self.bonds: list[BondParam] = []
        self.angles: list[AngleParam] = []
        self.urey_bradleys: list[UreyBradleyParam] = []
        self.propers: list[PeriodicTorsionParam] = []
        self.impropers: list[PeriodicTorsionParam] = []
        self.harmonic_impropers: list[HarmonicImproperParam] = []
        self.cmap_maps: list[np.ndarray] = []
        self.cmap_torsions: list[CMAPTorsionParam] = []

        self._has_nonbonded_force: bool = False
        self.coulomb14scale: float = 1.0 / 1.2
        self.lj14scale: float = 0.5
        self.use_charge_from_residue: bool = False
        self.use_dispersion_correction: bool | None = None
        self.nonbonded_atoms: dict[str, NonbondedAtomParam] = {}

        self.has_lj_force: bool = False
        self.lj_force_14scale: float = 1.0
        self.lj_force_dispersion: bool | None = None
        self.lj_atoms: dict[str, LJAtomParam] = {}
        self.nbfix_pairs: list[NBFixParam] = []
        self._nbfix_types1: dict[str, set[int]] = defaultdict(set)
        self._nbfix_types2: dict[str, set[int]] = defaultdict(set)

        self._script_residue_impropers: dict[str, tuple[tuple[tuple[int, str], ...], ...]] = {}
        self._script_patch_impropers: dict[str, tuple[tuple[tuple[int, str], ...], ...]] = {}
        self._script_delete_impropers: dict[str, tuple[tuple[tuple[int, str], ...], ...]] = {}
        self._script_residue_order: dict[str, int] = {}
        self._script_patch_order: dict[str, int] = {}
        self._script_periodic_impropers: dict[tuple[str | None, ...], tuple[int, float, float]] = {}
        self._script_harmonic_impropers: dict[
            tuple[str | None, ...], tuple[tuple[float, float], ...]
        ] = {}

        self._all_force_elements: list[ET.Element] = []
        self._forces_dirty: bool = False
        self._template_buckets: dict[Any, list[ResidueTemplate]] | None = None
        self._patched_templates_built: bool = False

        for xml_spec in xml_files:
            self.load_file(xml_spec)
        self._finalize_loaded_forces()

    @classmethod
    def from_xml_strings(cls, *xml_texts: str) -> XMLForceField:
        """Construct an ``XMLForceField`` directly from XML strings."""

        ff = cls()
        for idx, text in enumerate(xml_texts):
            root = ET.fromstring(text)
            ff.source_files.append(f"inline_xml_{idx}")
            ff._parse_root(root)
        ff._finalize_loaded_forces()
        return ff

    def load_file(self, xml_spec: str | Path) -> None:
        """Parse and merge an additional OpenMM XML force-field file."""

        resolved = resolve_ff_xml_path(xml_spec)
        self.source_files.append(str(xml_spec))
        root = ET.parse(resolved).getroot()
        self._parse_root(root)
        self._template_buckets = None
        self._patched_templates_built = False

    def _parse_root(self, root: ET.Element) -> None:
        # First pass: AtomTypes, Residues, and Patches (types may span multiple files).
        for atom_types_el in root.findall("AtomTypes"):
            for type_el in atom_types_el.findall("Type"):
                name = type_el.attrib["name"]
                atom_class = type_el.attrib.get("class", name)
                raw_elem = type_el.attrib.get("element", "")
                mass = float(type_el.attrib["mass"])
                element = (
                    normalize_element(raw_elem, name)
                    if raw_elem
                    else _element_from_mass(mass)
                )
                self.atom_types[name] = AtomTypeDef(
                    name=name,
                    atom_class=atom_class,
                    element=element,
                    mass=mass,
                )
                self.class_to_types[atom_class].add(name)

        for residues_el in root.findall("Residues"):
            for res_el in residues_el.findall("Residue"):
                self._parse_residue(res_el)

        for patches_el in root.findall("Patches"):
            for patch_el in patches_el.findall("Patch"):
                self._parse_patch(patch_el)

        for tag in (
            "HarmonicBondForce",
            "HarmonicAngleForce",
            "AmoebaUreyBradleyForce",
            "PeriodicTorsionForce",
            "CustomTorsionForce",
            "CMAPTorsionForce",
            "NonbondedForce",
            "LennardJonesForce",
        ):
            for el in root.findall(tag):
                self._all_force_elements.append(el)
                self._forces_dirty = True
        if root.findall("AtomTypes"):
            self._forces_dirty = True

        for script_el in root.findall("Script"):
            self._parse_charmm_script_impropers(script_el.text or "")

    def _parse_charmm_script_impropers(self, script_text: str) -> None:
        """Extract declarative improper tables from CHARMM36-2024 <Script> blocks.

        Uses ``ast.parse`` and ``ast.literal_eval`` only, never ``exec``.
        """

        if "residue_impropers" not in script_text:
            return
        try:
            tree = ast.parse(script_text)
        except SyntaxError:
            return
        wanted = {
            "residue_impropers",
            "patch_impropers",
            "delete_impropers",
            "residue_order",
            "patch_order",
            "periodic_improper_types",
            "harmonic_improper_types",
        }
        extracted: dict[str, Any] = {}
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in wanted
            ):
                try:
                    val = ast.literal_eval(node.value)
                except (ValueError, SyntaxError, TypeError):
                    continue
                if isinstance(val, dict):
                    extracted[node.targets[0].id] = val
        if not extracted.get("residue_impropers"):
            return
        res_offset = len(self._script_residue_order)
        patch_offset = len(self._script_patch_order)
        for key, val in extracted.get("residue_impropers", {}).items():
            self._script_residue_impropers[str(key)] = val
        for key, val in extracted.get("patch_impropers", {}).items():
            self._script_patch_impropers[str(key)] = val
        for key, val in extracted.get("delete_impropers", {}).items():
            self._script_delete_impropers[str(key)] = val
        for key, val in extracted.get("residue_order", {}).items():
            self._script_residue_order[str(key)] = int(val) + res_offset
        for key, val in extracted.get("patch_order", {}).items():
            self._script_patch_order[str(key)] = int(val) + patch_offset
        for key, val in extracted.get("periodic_improper_types", {}).items():
            self._script_periodic_impropers[tuple(key)] = val
        for key, val in extracted.get("harmonic_improper_types", {}).items():
            self._script_harmonic_impropers[tuple(key)] = val

    def _parse_residue(self, res_el: ET.Element) -> None:
        name = res_el.attrib["name"]
        override_level = int(res_el.attrib.get("override", "0"))
        existing = self.residues.get(name)
        if existing is not None and override_level < existing.override_level:
            return

        tmpl = ResidueTemplate(name=name, override_level=override_level)
        for atom_el in res_el.findall("Atom"):
            aname = atom_el.attrib["name"]
            atype = atom_el.attrib["type"]
            charge = float(atom_el.attrib["charge"]) if "charge" in atom_el.attrib else None
            tdef = self.atom_types.get(atype)
            element = (
                tdef.element
                if (tdef is not None and tdef.element)
                else normalize_element("", aname, name)
            )
            tmpl.atoms.append(
                TemplateAtom(name=aname, atom_type=atype, element=element, charge=charge)
            )
        tmpl.rebuild_index()

        for bond_el in res_el.findall("Bond"):
            if "atomName1" in bond_el.attrib and "atomName2" in bond_el.attrib:
                i = tmpl.atom_index(bond_el.attrib["atomName1"])
                j = tmpl.atom_index(bond_el.attrib["atomName2"])
            else:
                i = int(bond_el.attrib["from"])
                j = int(bond_el.attrib["to"])
            tmpl.bonds.append((i, j))

        for ext_el in res_el.findall("ExternalBond"):
            if "atomName" in ext_el.attrib:
                idx = tmpl.atom_index(ext_el.attrib["atomName"])
            else:
                idx = int(ext_el.attrib["from"])
            tmpl.external_bonds.append(idx)

        for allow_el in res_el.findall("AllowPatch"):
            tmpl.allowed_patches.append(allow_el.attrib["name"])

        self.residues[name] = tmpl

    def _parse_patch(self, patch_el: ET.Element) -> None:
        name = patch_el.attrib["name"]
        num_res = int(patch_el.attrib.get("residues", "1"))
        pdef = PatchDef(name=name, num_residues=num_res)
        for el in patch_el.findall("AddAtom"):
            r_idx, aname = _parse_patch_atom_ref(el.attrib["name"])
            charge = float(el.attrib["charge"]) if "charge" in el.attrib else None
            pdef.added_atoms.append((r_idx, aname, el.attrib["type"], charge))
        for el in patch_el.findall("RemoveAtom"):
            r_idx, aname = _parse_patch_atom_ref(el.attrib["name"])
            pdef.removed_atoms.append((r_idx, aname))
        for el in patch_el.findall("ChangeAtom"):
            r_idx, aname = _parse_patch_atom_ref(el.attrib["name"])
            charge = float(el.attrib["charge"]) if "charge" in el.attrib else None
            pdef.changed_atoms.append((r_idx, aname, el.attrib["type"], charge))
        for el in patch_el.findall("AddBond"):
            r1, a1 = _parse_patch_atom_ref(el.attrib["atomName1"])
            r2, a2 = _parse_patch_atom_ref(el.attrib["atomName2"])
            pdef.added_bonds.append((r1, a1, r2, a2))
        for el in patch_el.findall("RemoveBond"):
            r1, a1 = _parse_patch_atom_ref(el.attrib["atomName1"])
            r2, a2 = _parse_patch_atom_ref(el.attrib["atomName2"])
            pdef.removed_bonds.append((r1, a1, r2, a2))
        for el in patch_el.findall("AddExternalBond"):
            r_idx, aname = _parse_patch_atom_ref(el.attrib["atomName"])
            pdef.added_external_bonds.append((r_idx, aname))
        for el in patch_el.findall("RemoveExternalBond"):
            r_idx, aname = _parse_patch_atom_ref(el.attrib["atomName"])
            pdef.removed_external_bonds.append((r_idx, aname))
        for el in patch_el.findall("ApplyToResidue"):
            r_idx, rname = _parse_patch_atom_ref(el.attrib["name"])
            pdef.apply_to_residues.setdefault(r_idx, []).append(rname)
        self.patches[name] = pdef

    def _resolve_types_attr(
        self,
        attrib: dict[str, str],
        count: int,
        *,
        all_types: frozenset[str] | None = None,
        class_frozensets: dict[str, frozenset[str]] | None = None,
    ) -> tuple[list[frozenset[str]] | None, bool]:
        """Resolve type1..N or class1..N attributes to sets of atom type names."""

        if all_types is None:
            all_types = getattr(self, "_all_types_cache", None)
        if class_frozensets is None:
            class_frozensets = getattr(self, "_class_frozensets_cache", None)
        resolved: list[frozenset[str]] = []
        has_wildcard = False
        for k in range(1, count + 1):
            t_key = f"type{k}" if count > 1 else "type"
            c_key = f"class{k}" if count > 1 else "class"
            if t_key in attrib:
                val = attrib[t_key]
                if val == "":
                    if all_types is None:
                        all_types = frozenset(self.atom_types.keys())
                    resolved.append(all_types)
                    has_wildcard = True
                elif val in self.atom_types:
                    resolved.append(frozenset((val,)))
                else:
                    return None, False
            elif c_key in attrib:
                val = attrib[c_key]
                if val == "":
                    if all_types is None:
                        all_types = frozenset(self.atom_types.keys())
                    resolved.append(all_types)
                    has_wildcard = True
                elif class_frozensets is not None and val in class_frozensets:
                    resolved.append(class_frozensets[val])
                elif val in self.class_to_types:
                    resolved.append(frozenset(self.class_to_types[val]))
                else:
                    return None, False
            else:
                return None, False
        return resolved, has_wildcard

    def _finalize_loaded_forces(self) -> None:
        if not self._forces_dirty:
            return
        self._forces_dirty = False

        self.bonds.clear()
        self.angles.clear()
        self.urey_bradleys.clear()
        self.propers.clear()
        self.impropers.clear()
        self.harmonic_impropers.clear()
        self.cmap_maps.clear()
        self.cmap_torsions.clear()
        self._has_nonbonded_force = False
        self.coulomb14scale = 1.0 / 1.2
        self.lj14scale = 0.5
        self.use_charge_from_residue = False
        self.use_dispersion_correction = None
        self.nonbonded_atoms.clear()
        self.has_lj_force = False
        self.lj_force_14scale = 1.0
        self.lj_force_dispersion = None
        self.lj_atoms.clear()
        self.nbfix_pairs.clear()
        self._nbfix_types1.clear()
        self._nbfix_types2.clear()

        all_types = frozenset(self.atom_types.keys())
        class_frozensets = {
            cls_name: frozenset(names) for cls_name, names in self.class_to_types.items()
        }
        self._all_types_cache = all_types
        self._class_frozensets_cache = class_frozensets
        # Update element labels on any residues loaded before their AtomTypes file.
        for tmpl in self.residues.values():
            updated_atoms: list[TemplateAtom] = []
            for atom in tmpl.atoms:
                tdef = self.atom_types.get(atom.atom_type)
                elem = tdef.element if (tdef is not None and tdef.element) else atom.element
                updated_atoms.append(
                    TemplateAtom(
                        name=atom.name,
                        atom_type=atom.atom_type,
                        element=elem,
                        charge=atom.charge,
                    )
                )
            tmpl.atoms = updated_atoms
            tmpl.rebuild_index()

        for el in self._all_force_elements:
            tag = el.tag
            if tag == "HarmonicBondForce":
                for bond_el in el.findall("Bond"):
                    types, _ = self._resolve_types_attr(
                        bond_el.attrib,
                        2,
                        all_types=all_types,
                        class_frozensets=class_frozensets,
                    )
                    if types is not None:
                        self.bonds.append(
                            BondParam(
                                types1=types[0],
                                types2=types[1],
                                length_nm=float(bond_el.attrib["length"]),
                                k_nm2=float(bond_el.attrib["k"]),
                            )
                        )
            elif tag == "HarmonicAngleForce":
                for ang_el in el.findall("Angle"):
                    types, _ = self._resolve_types_attr(
                        ang_el.attrib,
                        3,
                        all_types=all_types,
                        class_frozensets=class_frozensets,
                    )
                    if types is not None:
                        self.angles.append(
                            AngleParam(
                                types1=types[0],
                                types2=types[1],
                                types3=types[2],
                                angle_rad=float(ang_el.attrib["angle"]),
                                k_rad2=float(ang_el.attrib["k"]),
                            )
                        )
            elif tag == "AmoebaUreyBradleyForce":
                for ub_el in el.findall("UreyBradley"):
                    types, _ = self._resolve_types_attr(ub_el.attrib, 3)
                    if types is not None:
                        self.urey_bradleys.append(
                            UreyBradleyParam(
                                types1=types[0],
                                types2=types[1],
                                types3=types[2],
                                d_nm=float(ub_el.attrib["d"]),
                                k_nm2=float(ub_el.attrib["k"]),
                            )
                        )
            elif tag == "PeriodicTorsionForce":
                ordering = el.attrib.get("ordering", "default")
                for p_el in el.findall("Proper"):
                    parsed = self._parse_periodic_torsion(p_el.attrib, ordering="default")
                    if parsed is not None:
                        self.propers.append(parsed)
                for imp_el in el.findall("Improper"):
                    parsed = self._parse_periodic_torsion(imp_el.attrib, ordering=ordering)
                    if parsed is not None:
                        self.impropers.append(parsed)
            elif tag == "CustomTorsionForce":
                self._parse_custom_torsion_force(el)
            elif tag == "CMAPTorsionForce":
                self._parse_cmap_force(el)
            elif tag == "NonbondedForce":
                self._parse_nonbonded_force(el)
            elif tag == "LennardJonesForce":
                self._parse_lj_force(el)

        if self.has_lj_force and any(
            param.epsilon_kj > 0.0 for param in self.nonbonded_atoms.values()
        ):
            msg = (
                "incompatible XML force fields: cannot mix <LennardJonesForce> with "
                "nonzero-epsilon <NonbondedForce> atom parameters (for example CHARMM "
                "and AMBER force fields)"
            )
            raise ValueError(msg)

    def _parse_periodic_torsion(
        self,
        attrib: dict[str, str],
        *,
        ordering: str,
    ) -> PeriodicTorsionParam | None:
        types, has_wildcard = self._resolve_types_attr(attrib, 4)
        if types is None:
            return None
        terms: list[tuple[int, float, float]] = []
        idx = 1
        while f"periodicity{idx}" in attrib:
            per = int(attrib[f"periodicity{idx}"])
            phase = float(attrib[f"phase{idx}"])
            k_val = float(attrib[f"k{idx}"])
            terms.append((per, phase, k_val))
            idx += 1
        return PeriodicTorsionParam(
            types1=types[0],
            types2=types[1],
            types3=types[2],
            types4=types[3],
            terms=tuple(terms),
            has_wildcard=has_wildcard,
            ordering=ordering,
        )

    def _parse_custom_torsion_force(self, el: ET.Element) -> None:
        energy = el.attrib.get("energy", "").replace(" ", "")
        ordering = el.attrib.get("ordering", "charmm")
        param_names = [p.attrib["name"] for p in el.findall("PerTorsionParameter")]
        if "k" not in param_names or "theta0" not in param_names:
            return
        k_scale = 0.5 if energy.startswith("0.5*k") else 1.0
        for imp_el in el.findall("Improper"):
            types, has_wildcard = self._resolve_types_attr(imp_el.attrib, 4)
            if types is None:
                continue
            self.harmonic_impropers.append(
                HarmonicImproperParam(
                    types1=types[0],
                    types2=types[1],
                    types3=types[2],
                    types4=types[3],
                    k_rad2=k_scale * float(imp_el.attrib["k"]),
                    theta0_rad=float(imp_el.attrib["theta0"]),
                    has_wildcard=has_wildcard,
                    ordering=ordering,
                )
            )

    def _parse_cmap_force(self, el: ET.Element) -> None:
        map_offset = len(self.cmap_maps)
        for map_el in el.findall("Map"):
            raw_vals = [float(tok) for tok in (map_el.text or "").split()]
            size = int(round(math.sqrt(len(raw_vals))))
            if size * size != len(raw_vals) or size < 4:
                msg = f"CMAP map must be a square grid >= 4x4, got {len(raw_vals)} values"
                raise ValueError(msg)
            # OpenMM XML CMAP maps store phi varying fastest: reshape(n, n).T gives [phi, psi].
            grid = np.asarray(raw_vals, dtype=np.float32).reshape((size, size)).T.copy()
            self.cmap_maps.append(grid)
        for tor_el in el.findall("Torsion"):
            types, has_wildcard = self._resolve_types_attr(tor_el.attrib, 5)
            if types is None:
                continue
            self.cmap_torsions.append(
                CMAPTorsionParam(
                    types1=types[0],
                    types2=types[1],
                    types3=types[2],
                    types4=types[3],
                    types5=types[4],
                    map_index=int(tor_el.attrib["map"]) + map_offset,
                    has_wildcard=has_wildcard,
                )
            )

    def _parse_nonbonded_force(self, el: ET.Element) -> None:
        coul14 = float(el.attrib["coulomb14scale"])
        lj14 = float(el.attrib["lj14scale"])
        if self._has_nonbonded_force:
            if abs(coul14 - self.coulomb14scale) > 1.0e-5 or abs(lj14 - self.lj14scale) > 1.0e-5:
                msg = (
                    "incompatible <NonbondedForce> 1-4 scaling across XML files: "
                    f"existing (coulomb14scale={self.coulomb14scale}, lj14scale={self.lj14scale}) "
                    f"conflicts with new (coulomb14scale={coul14}, lj14scale={lj14})"
                )
                raise ValueError(msg)
        else:
            self._has_nonbonded_force = True
            self.coulomb14scale = coul14
            self.lj14scale = lj14
        disp = _parse_bool_attr(el.attrib.get("useDispersionCorrection"))
        if disp is not None:
            self.use_dispersion_correction = disp
        for use_el in el.findall("UseAttributeFromResidue"):
            if use_el.attrib.get("name") == "charge":
                self.use_charge_from_residue = True
        for atom_el in el.findall("Atom"):
            types, _ = self._resolve_types_attr(atom_el.attrib, 1)
            if types is None:
                continue
            charge = float(atom_el.attrib["charge"]) if "charge" in atom_el.attrib else None
            sigma_nm = float(atom_el.attrib["sigma"])
            epsilon_kj = float(atom_el.attrib["epsilon"])
            param = NonbondedAtomParam(charge=charge, sigma_nm=sigma_nm, epsilon_kj=epsilon_kj)
            for tname in types[0]:
                self.nonbonded_atoms[tname] = param

    def _parse_lj_force(self, el: ET.Element) -> None:
        lj14 = float(el.attrib.get("lj14scale", "1.0"))
        if self.has_lj_force and abs(lj14 - self.lj_force_14scale) > 1.0e-5:
            msg = (
                "incompatible <LennardJonesForce> lj14scale across XML files: "
                f"{self.lj_force_14scale} vs {lj14}"
            )
            raise ValueError(msg)
        self.has_lj_force = True
        self.lj_force_14scale = lj14
        disp = _parse_bool_attr(el.attrib.get("useDispersionCorrection"))
        if disp is not None:
            self.lj_force_dispersion = disp
        for atom_el in el.findall("Atom"):
            types, _ = self._resolve_types_attr(atom_el.attrib, 1)
            if types is None:
                continue
            sigma_nm = float(atom_el.attrib["sigma"])
            epsilon_kj = float(atom_el.attrib["epsilon"])
            sigma14 = float(atom_el.attrib["sigma14"]) if "sigma14" in atom_el.attrib else None
            eps14 = float(atom_el.attrib["epsilon14"]) if "epsilon14" in atom_el.attrib else None
            param = LJAtomParam(
                sigma_nm=sigma_nm,
                epsilon_kj=epsilon_kj,
                sigma14_nm=sigma14,
                epsilon14_kj=eps14,
            )
            for tname in types[0]:
                self.lj_atoms[tname] = param
        for nbfix_el in el.findall("NBFixPair"):
            types, _ = self._resolve_types_attr(nbfix_el.attrib, 2)
            if types is None:
                continue
            nb_idx = len(self.nbfix_pairs)
            self.nbfix_pairs.append(
                NBFixParam(
                    types1=types[0],
                    types2=types[1],
                    sigma_nm=float(nbfix_el.attrib["sigma"]),
                    epsilon_kj=float(nbfix_el.attrib["epsilon"]),
                )
            )
            for t1 in types[0]:
                self._nbfix_types1[t1].add(nb_idx)
            for t2 in types[1]:
                self._nbfix_types2[t2].add(nb_idx)

    def _apply_patch_slot(
        self,
        template: ResidueTemplate,
        patch: PatchDef,
        *,
        slot: int = 0,
    ) -> ResidueTemplate | None:
        """Apply one residue slot of a single- or multi-residue patch to a template."""

        removed = {aname for r_idx, aname in patch.removed_atoms if r_idx == slot}
        if removed and not removed.issubset({a.name for a in template.atoms}):
            return None
        new_tmpl = ResidueTemplate(name=f"{template.name}-{patch.name}")
        for atom in template.atoms:
            if atom.name not in removed:
                new_tmpl.atoms.append(atom)
        existing_names = {a.name for a in new_tmpl.atoms}
        for r_idx, aname, atype, charge in patch.added_atoms:
            if r_idx != slot:
                continue
            if aname in existing_names:
                return None
            tdef = self.atom_types.get(atype)
            elem = (
                tdef.element
                if (tdef is not None and tdef.element)
                else normalize_element("", aname)
            )
            new_tmpl.atoms.append(
                TemplateAtom(name=aname, atom_type=atype, element=elem, charge=charge)
            )
            existing_names.add(aname)
        new_tmpl.rebuild_index()

        for r_idx, aname, atype, charge in patch.changed_atoms:
            if r_idx != slot:
                continue
            if aname not in existing_names:
                return None
            idx = new_tmpl.atom_index(aname)
            old = new_tmpl.atoms[idx]
            tdef = self.atom_types.get(atype)
            elem = tdef.element if (tdef is not None and tdef.element) else old.element
            new_tmpl.atoms[idx] = TemplateAtom(
                name=aname,
                atom_type=atype,
                element=elem,
                charge=old.charge if charge is None else charge,
            )

        removed_bonds = {
            (a1, a2) for r1, a1, r2, a2 in patch.removed_bonds if r1 == slot and r2 == slot
        }
        removed_bonds |= {(a2, a1) for a1, a2 in list(removed_bonds)}
        for i, j in template.bonds:
            n1, n2 = template.atoms[i].name, template.atoms[j].name
            if n1 in existing_names and n2 in existing_names and (n1, n2) not in removed_bonds:
                new_tmpl.bonds.append((new_tmpl.atom_index(n1), new_tmpl.atom_index(n2)))

        removed_ext = {aname for r_idx, aname in patch.removed_external_bonds if r_idx == slot}
        for i in template.external_bonds:
            aname = template.atoms[i].name
            if aname in existing_names and aname not in removed_ext:
                new_tmpl.external_bonds.append(new_tmpl.atom_index(aname))

        for r1, a1, r2, a2 in patch.added_bonds:
            if r1 == slot and r2 == slot:
                if a1 not in existing_names or a2 not in existing_names:
                    return None
                new_tmpl.bonds.append((new_tmpl.atom_index(a1), new_tmpl.atom_index(a2)))
            elif r1 == slot and r2 != slot:
                if a1 not in existing_names:
                    return None
                new_tmpl.external_bonds.append(new_tmpl.atom_index(a1))
            elif r2 == slot and r1 != slot:
                if a2 not in existing_names:
                    return None
                new_tmpl.external_bonds.append(new_tmpl.atom_index(a2))

        for r_idx, aname in patch.added_external_bonds:
            if r_idx == slot and aname in existing_names:
                new_tmpl.external_bonds.append(new_tmpl.atom_index(aname))

        return new_tmpl

    def _apply_single_patch(
        self,
        template: ResidueTemplate,
        patch: PatchDef,
    ) -> ResidueTemplate | None:
        if patch.num_residues != 1:
            return None
        return self._apply_patch_slot(template, patch, slot=0)

    def _ensure_template_buckets(self) -> dict[Any, list[ResidueTemplate]]:
        if self._template_buckets is not None:
            return self._template_buckets
        buckets: dict[Any, list[ResidueTemplate]] = defaultdict(list)

        def _index_template(tmpl: ResidueTemplate) -> None:
            sig = _graph_signature(
                [a.element for a in tmpl.atoms],
                tmpl.adjacency(),
                tmpl.external_counts(),
            )
            buckets[sig].append(tmpl)

        # Index ApplyToResidue bindings for multi-residue patches (such as CHARMM DISU).
        multi_patches_for_res: dict[str, list[tuple[PatchDef, int]]] = defaultdict(list)
        for pdef in self.patches.values():
            if pdef.num_residues > 1 and pdef.apply_to_residues:
                for slot, res_names in pdef.apply_to_residues.items():
                    for rname in res_names:
                        multi_patches_for_res[rname].append((pdef, slot))

        terminal_prefixes = (
            "NTER",
            "CTER",
            "NNEU",
            "CNEU",
            "PROP",
            "GLYP",
            "ACE",
            "CT1",
            "CT2",
            "CT3",
            "NACP",
        )

        for tmpl in self.residues.values():
            _index_template(tmpl)
            if not self._patched_templates_built:
                term_patched: list[ResidueTemplate] = []
                side_specs: list[tuple[PatchDef, int]] = []
                seen_specs: set[tuple[str, int]] = set()
                for pname in tmpl.allowed_patches:
                    pdef = self.patches.get(pname)
                    if pdef is not None and pdef.num_residues == 1:
                        seen_specs.add((pdef.name, 0))
                        patched = self._apply_patch_slot(tmpl, pdef, slot=0)
                        if patched is not None:
                            _index_template(patched)
                            p_base = pdef.name.rsplit("_", maxsplit=1)[0].upper()
                            if p_base.startswith(terminal_prefixes):
                                term_patched.append(patched)
                            else:
                                side_specs.append((pdef, 0))
                for pdef, slot in multi_patches_for_res.get(tmpl.name, ()):
                    if (pdef.name, slot) in seen_specs:
                        continue
                    seen_specs.add((pdef.name, slot))
                    patched = self._apply_patch_slot(tmpl, pdef, slot=slot)
                    if patched is not None:
                        _index_template(patched)
                        side_specs.append((pdef, slot))
                # Compose terminal + sidechain/crosslink patches (e.g. NTER + GLUP or DISU).
                if term_patched and side_specs:
                    for t_tmpl in term_patched:
                        for pdef, slot in side_specs:
                            composed = self._apply_patch_slot(t_tmpl, pdef, slot=slot)
                            if composed is not None:
                                _index_template(composed)

        self._patched_templates_built = True
        self._template_buckets = buckets
        return buckets

    def match_residue(
        self,
        residue: Residue,
        internal_bonds: Sequence[tuple[int, int]],
        external_bond_counts: Sequence[int],
    ) -> tuple[ResidueTemplate, list[int]]:
        """Match a residue bond graph to a force-field template."""

        buckets = self._ensure_template_buckets()
        res_names = [a.name for a in residue.atoms]
        res_elements = [a.element for a in residue.atoms]
        n = len(residue.atoms)
        res_adj: list[list[int]] = [[] for _ in range(n)]
        for i, j in internal_bonds:
            res_adj[i].append(j)
            res_adj[j].append(i)

        sig = _graph_signature(res_elements, res_adj, external_bond_counts)
        candidates = list(buckets.get(sig, ()))
        if not candidates:
            msg = (
                f"no XML force-field template matches residue {residue.name} "
                f"(chain={residue.chain_id}, resid={residue.resid}, atoms={n}, "
                f"external_bonds={sum(external_bond_counts)})"
            )
            raise ValueError(msg)

        res_upper = residue.name.strip().upper()
        preferred_names: list[str] = [res_upper, f"N{res_upper}", f"C{res_upper}"]
        if res_upper in _WATER_TEMPLATE_ALIASES:
            preferred_names.append("HOH")
        if res_upper in _ION_TEMPLATE_ALIASES:
            preferred_names.append(_ION_TEMPLATE_ALIASES[res_upper])

        def _rank_template(tmpl: ResidueTemplate) -> tuple[int, int, str]:
            t_upper = tmpl.name.upper()
            if t_upper == res_upper:
                return (0, -tmpl.override_level, tmpl.name)
            if t_upper in preferred_names:
                return (1, -tmpl.override_level, tmpl.name)
            if t_upper.startswith(f"{res_upper}-"):
                return (2, -tmpl.override_level, tmpl.name)
            return (3, -tmpl.override_level, tmpl.name)

        candidates.sort(key=_rank_template)
        for tmpl in candidates:
            mapping = _match_template_graph(
                res_names,
                res_elements,
                res_adj,
                external_bond_counts,
                tmpl,
            )
            if mapping is not None:
                return tmpl, mapping

        msg = (
            f"residue {residue.name} (chain={residue.chain_id}, resid={residue.resid}) "
            "failed bond-graph isomorphism against candidate XML templates: "
            f"{[c.name for c in candidates]}"
        )
        raise ValueError(msg)

    def _build_lookup_indices(
        self,
        active_types: frozenset[str] | None = None,
    ) -> tuple[
        dict[str, list[int]],
        dict[str, list[int]],
        dict[str, list[int]],
        dict[str, list[int]],
        dict[str, list[int]],
    ]:
        bonds_by_type: dict[str, list[int]] = defaultdict(list)
        for idx, bp in enumerate(self.bonds):
            keys = (
                (active_types & bp.types1) | (active_types & bp.types2)
                if active_types is not None
                else (bp.types1 | bp.types2)
            )
            for t in keys:
                bonds_by_type[t].append(idx)

        angles_by_center: dict[str, list[int]] = defaultdict(list)
        for idx, ap in enumerate(self.angles):
            keys = active_types & ap.types2 if active_types is not None else ap.types2
            for t in keys:
                angles_by_center[t].append(idx)

        ub_by_center: dict[str, list[int]] = defaultdict(list)
        for idx, ub in enumerate(self.urey_bradleys):
            keys = active_types & ub.types2 if active_types is not None else ub.types2
            for t in keys:
                ub_by_center[t].append(idx)

        propers_by_center: dict[str, list[int]] = defaultdict(list)
        for idx, pp in enumerate(self.propers):
            keys = (
                (active_types & pp.types2) | (active_types & pp.types3)
                if active_types is not None
                else (pp.types2 | pp.types3)
            )
            for t in keys:
                propers_by_center[t].append(idx)

        cmap_by_center: dict[str, list[int]] = defaultdict(list)
        for idx, cp in enumerate(self.cmap_torsions):
            keys = active_types & cp.types3 if active_types is not None else cp.types3
            for t in keys:
                cmap_by_center[t].append(idx)

        return bonds_by_type, angles_by_center, ub_by_center, propers_by_center, cmap_by_center

    def _get_nbfix(self, type1: str, type2: str) -> tuple[float, float] | None:
        matches = (self._nbfix_types1.get(type1, set()) & self._nbfix_types2.get(type2, set())) | (
            self._nbfix_types2.get(type1, set()) & self._nbfix_types1.get(type2, set())
        )
        if not matches:
            return None
        nb = self.nbfix_pairs[max(matches)]
        return nb.sigma_nm, nb.epsilon_kj

    @staticmethod
    def _find_script_improper(
        improper_types: dict[tuple[str | None, ...], Any],
        atom_classes: Sequence[str],
    ) -> Any:
        for wildcard_count in range(len(atom_classes) + 1):
            for wildcard_indices in itertools.combinations(
                range(len(atom_classes)), wildcard_count
            ):
                key_list: list[str | None] = list(atom_classes)
                for w_idx in wildcard_indices:
                    key_list[w_idx] = None
                lookup_key = tuple(key_list)
                if lookup_key in improper_types:
                    return improper_types[lookup_key]
        return None

    def _match_improper_from_list(
        self,
        torsion: tuple[int, int, int, int],
        atom_types: Sequence[str],
        atom_elements: Sequence[str],
        atom_masses: Sequence[float],
        atom_res_index: Sequence[int],
        atom_tmpl_index: Sequence[int],
        definitions: Sequence[PeriodicTorsionParam] | Sequence[HarmonicImproperParam],
    ) -> tuple[int, int, int, int, Any] | None:
        """Exact OpenMM _matchImproper semantics across amber/charmm/default/smirnoff."""

        type1 = atom_types[torsion[0]]
        type2 = atom_types[torsion[1]]
        type3 = atom_types[torsion[2]]
        type4 = atom_types[torsion[3]]
        match: tuple[int, int, int, int, Any] | None = None

        for tordef in definitions:
            # A wildcard is a fallback. An unrelated specific rule must not
            # end the search for a later match on all four atom types.
            if match is not None and tordef.has_wildcard:
                continue
            if type1 not in tordef.types1:
                continue
            for perm in itertools.permutations(((type2, 1), (type3, 2), (type4, 3))):
                p2, p3, p4 = perm
                if p2[0] in tordef.types2 and p3[0] in tordef.types3 and p4[0] in tordef.types4:
                    ordering = tordef.ordering
                    if ordering == "default" or (ordering == "charmm" and tordef.has_wildcard):
                        a1 = torsion[p2[1]]
                        a2 = torsion[p3[1]]
                        e1 = atom_elements[a1]
                        e2 = atom_elements[a2]
                        if (e1 == e2 and a1 > a2) or (
                            e1 != "C" and (e2 == "C" or atom_masses[a1] < atom_masses[a2])
                        ):
                            a1, a2 = a2, a1
                        match = (a1, a2, torsion[0], torsion[p4[1]], tordef)
                        break
                    if ordering in {"charmm", "smirnoff"}:
                        match = (
                            torsion[0],
                            torsion[p2[1]],
                            torsion[p3[1]],
                            torsion[p4[1]],
                            tordef,
                        )
                        break
                    if ordering == "amber":
                        a2 = torsion[p2[1]]
                        a3 = torsion[p3[1]]
                        a4 = torsion[p4[1]]
                        r2, r3, r4 = atom_res_index[a2], atom_res_index[a3], atom_res_index[a4]
                        ta2, ta3, ta4 = (
                            atom_tmpl_index[a2],
                            atom_tmpl_index[a3],
                            atom_tmpl_index[a4],
                        )
                        e2, e3, e4 = atom_elements[a2], atom_elements[a3], atom_elements[a4]
                        if not tordef.has_wildcard:
                            if p2[0] == p4[0] and (r2 > r4 or (r2 == r4 and ta2 > ta4)):
                                a2, a4 = a4, a2
                                r2, r4 = atom_res_index[a2], atom_res_index[a4]
                                ta2, ta4 = atom_tmpl_index[a2], atom_tmpl_index[a4]
                            if p3[0] == p4[0] and (r3 > r4 or (r3 == r4 and ta3 > ta4)):
                                a3, a4 = a4, a3
                                r3, r4 = atom_res_index[a3], atom_res_index[a4]
                                ta3, ta4 = atom_tmpl_index[a3], atom_tmpl_index[a4]
                            if p2[0] == p3[0] and (r2 > r3 or (r2 == r3 and ta2 > ta3)):
                                a2, a3 = a3, a2
                        else:
                            if e2 == e4 and (r2 > r4 or (r2 == r4 and ta2 > ta4)):
                                a2, a4 = a4, a2
                                r2, r4 = atom_res_index[a2], atom_res_index[a4]
                                ta2, ta4 = atom_tmpl_index[a2], atom_tmpl_index[a4]
                            if e3 == e4 and (r3 > r4 or (r3 == r4 and ta3 > ta4)):
                                a3, a4 = a4, a3
                                r3, r4 = atom_res_index[a3], atom_res_index[a4]
                                ta3, ta4 = atom_tmpl_index[a3], atom_tmpl_index[a4]
                            if r2 > r3 or (r2 == r3 and ta2 > ta3):
                                a2, a3 = a3, a2
                        match = (a2, a3, torsion[0], a4, tordef)
                        break
        return match

    def create_prepared_system(
        self,
        structure: Structure,
        *,
        constraints: str | None = "hbonds",
        rigid_water: bool = True,
        flexible_constraints: bool = True,
        nonbonded_cutoff: float = 9.0,
        pme_order: int = 5,
        ewald_error_tolerance: float = 5.0e-4,
        background_policy: str = "reject_non_neutral",
        use_dispersion_correction: bool | None = None,
        hmr: bool = False,
        hmr_hydrogen_mass: float = 3.0,
    ) -> PreparedSystem:
        """Parameterize a ``Structure`` into a validated production ``PreparedSystem``.

        Args:
            structure: All-atom ``Structure`` with covalent bonds inferred or supplied.
            constraints: Constraint mode: ``"hbonds"`` (default), ``"allbonds"``,
                or ``"none"`` / ``None``.
            rigid_water: If ``True``, add SETTLE-compatible O-H and H-H constraints
                for 3-atom waters.
            flexible_constraints: If ``True`` (default, matching the native AMBER,
                CHARMM, and GROMACS importers), retain harmonic bond and water-angle
                force constants alongside constraints so unconstrained minimization
                keeps constrained geometries intact. At constrained coordinates these
                terms evaluate to zero energy and force. Set ``False`` to zero
                constrained bond springs and omit rigid-water angle terms.
            nonbonded_cutoff: Nonbonded cutoff radius in Angstrom.
            pme_order: B-spline PME assignment order (2, 4, or 5).
            ewald_error_tolerance: Target Ewald direct-space error tolerance.
            background_policy: PME net-charge policy (``"reject_non_neutral"`` or
                ``"uniform_neutralizing_plasma"``).
            use_dispersion_correction: Override long-range LJ dispersion correction.
                ``None`` uses the XML setting (default ``True`` for periodic systems).
            hmr: If ``True``, apply hydrogen mass repartitioning to solute hydrogens.
            hmr_hydrogen_mass: Target hydrogen mass in Dalton when ``hmr=True``.

        Returns:
            Validated ``PreparedSystem`` ready for ``run_mlx`` or artifact export.
        """

        self._finalize_loaded_forces()

        constraints_mode = "none" if constraints is None else constraints.strip().lower()
        if constraints_mode not in {"hbonds", "allbonds", "none"}:
            msg = (
                f"unsupported constraints mode {constraints!r}, expected "
                "'hbonds', 'allbonds', or 'none'"
            )
            raise ValueError(msg)

        work = structure.copy()
        if not work.bonds:
            work.infer_bonds()

        flat = work.iter_atoms_with_context()
        n_atoms = len(flat)
        if n_atoms == 0:
            msg = "cannot parameterize an empty Structure"
            raise ValueError(msg)

        # Build atom-to-residue index tables directly by sequential residue index
        # (never keyed by res.key, so >9999 wrapped water resids never collide).
        atom_res_index: list[int] = [0] * n_atoms
        res_global_atoms: list[list[int]] = []
        residues_flat: list[Residue] = []
        g_cursor = 0
        for chain in work.chains:
            for res in chain.residues:
                r_idx = len(residues_flat)
                residues_flat.append(res)
                g_list: list[int] = []
                for _ in res.atoms:
                    atom_res_index[g_cursor] = r_idx
                    g_list.append(g_cursor)
                    g_cursor += 1
                res_global_atoms.append(g_list)

        bonded_to: list[set[int]] = [set() for _ in range(n_atoms)]
        unique_bonds: list[tuple[int, int]] = []
        seen_bond_set: set[tuple[int, int]] = set()
        for i, j in work.bonds:
            pair = (min(int(i), int(j)), max(int(i), int(j)))
            if pair[0] != pair[1] and pair not in seen_bond_set:
                seen_bond_set.add(pair)
                unique_bonds.append(pair)
                bonded_to[pair[0]].add(pair[1])
                bonded_to[pair[1]].add(pair[0])
        bonded_sorted: list[list[int]] = [sorted(nbrs) for nbrs in bonded_to]

        # Match every residue to an XML template.
        atom_types: list[str] = [""] * n_atoms
        atom_tmpl_index: list[int] = [0] * n_atoms
        matched_templates: list[tuple[ResidueTemplate, list[int]]] = []
        masses = np.zeros((n_atoms,), dtype=np.float64)
        charges = np.zeros((n_atoms,), dtype=np.float64)
        sigma_ang = np.ones((n_atoms,), dtype=np.float64)
        epsilon_kj = np.zeros((n_atoms,), dtype=np.float64)

        for r_idx, res in enumerate(residues_flat):
            g_indices = res_global_atoms[r_idx]
            g_to_local = {g: local for local, g in enumerate(g_indices)}
            internal_bonds: list[tuple[int, int]] = []
            ext_counts = [0] * len(g_indices)
            for local_i, g_i in enumerate(g_indices):
                for g_j in bonded_sorted[g_i]:
                    if g_j in g_to_local:
                        local_j = g_to_local[g_j]
                        if local_i < local_j:
                            internal_bonds.append((local_i, local_j))
                    else:
                        ext_counts[local_i] += 1

            tmpl, mapping = self.match_residue(res, internal_bonds, ext_counts)
            matched_templates.append((tmpl, mapping))
            for local_i, g_i in enumerate(g_indices):
                t_idx = mapping[local_i]
                t_atom = tmpl.atoms[t_idx]
                t_def = self.atom_types[t_atom.atom_type]
                atom_types[g_i] = t_atom.atom_type
                atom_tmpl_index[g_i] = t_idx
                masses[g_i] = t_def.mass

                nb_param = self.nonbonded_atoms.get(t_atom.atom_type)
                if self.use_charge_from_residue and t_atom.charge is not None:
                    charges[g_i] = t_atom.charge
                elif nb_param is not None and nb_param.charge is not None:
                    charges[g_i] = nb_param.charge
                elif t_atom.charge is not None:
                    charges[g_i] = t_atom.charge

                if self.has_lj_force and t_atom.atom_type in self.lj_atoms:
                    lj_p = self.lj_atoms[t_atom.atom_type]
                    sig = lj_p.sigma_nm * NM_TO_ANGSTROM
                    eps = lj_p.epsilon_kj
                elif nb_param is not None:
                    sig = nb_param.sigma_nm * NM_TO_ANGSTROM
                    eps = nb_param.epsilon_kj
                else:
                    sig = 1.0
                    eps = 0.0
                sigma_ang[g_i] = sig if sig > 0.0 else 1.0
                epsilon_kj[g_i] = max(0.0, eps)

        symbols = np.asarray([atom.element for _, _, _, atom in flat], dtype=str)
        atom_names = np.asarray([atom.name for _, _, _, atom in flat], dtype=str)
        residue_names = np.asarray([res.name for _, _, res, _ in flat], dtype=str)
        residue_ids = np.asarray([int(res.resid) for _, _, res, _ in flat], dtype=np.int32)
        chain_ids = np.asarray([chain.chain_id for _, chain, _, _ in flat], dtype=str)
        positions = np.asarray([atom.position for _, _, _, atom in flat], dtype=np.float32)

        hydrogen_count = int(np.count_nonzero(np.char.upper(symbols) == "H"))
        if hydrogen_count == 0:
            msg = (
                "XML force-field build found no hydrogens. Call add_hydrogens() before "
                "creating a production PreparedSystem."
            )
            raise ValueError(msg)

        water_mask = np.asarray([is_water_residue(str(r)) for r in residue_names], dtype=bool)
        ion_mask = np.asarray([is_ion_residue(str(r)) for r in residue_names], dtype=bool)
        lipid_mask = np.zeros((n_atoms,), dtype=bool)
        protein_mask = np.asarray([is_protein_residue(str(r)) for r in residue_names], dtype=bool)
        ligand_mask = (~water_mask) & (~ion_mask) & (~lipid_mask) & (~protein_mask)
        receptor_mask = (~water_mask) & (~ion_mask) & (~lipid_mask) & (~ligand_mask)
        restraint_mask = receptor_mask.copy()

        # Identify 3-atom rigid waters (O, H1, H2) for SETTLE constraints.
        water_bond_pairs: set[tuple[int, int]] = set()
        water_angle_triplets: set[tuple[int, int, int]] = set()
        water_triples: list[tuple[int, int, int]] = []
        if rigid_water:
            for r_idx, res in enumerate(residues_flat):
                if not is_water_residue(res.name):
                    continue
                g_indices = res_global_atoms[r_idx]
                if len(g_indices) != 3:
                    continue
                ox = [g for g in g_indices if symbols[g].upper() == "O"]
                hy = sorted(g for g in g_indices if symbols[g].upper() == "H")
                if len(ox) == 1 and len(hy) == 2:
                    o_i, h1_i, h2_i = ox[0], hy[0], hy[1]
                    water_triples.append((o_i, h1_i, h2_i))
                    water_bond_pairs.add((min(o_i, h1_i), max(o_i, h1_i)))
                    water_bond_pairs.add((min(o_i, h2_i), max(o_i, h2_i)))
                    water_angle_triplets.add((min(h1_i, h2_i), o_i, max(h1_i, h2_i)))

        bonds_by_type, angles_by_center, ub_by_center, propers_by_center, cmap_by_center = (
            self._build_lookup_indices(frozenset(atom_types))
        )

        # Parameterize bonds and collect bond constraints.
        bond_rows: list[tuple[int, int]] = []
        bond_k_vals: list[float] = []
        bond_len_vals: list[float] = []
        constraint_map: dict[tuple[int, int], float] = {}
        bond_length_by_pair: dict[tuple[int, int], float] = {}

        for i, j in unique_bonds:
            t1, t2 = atom_types[i], atom_types[j]
            matched_bp: BondParam | None = None
            for b_idx in bonds_by_type.get(t1, ()):
                bp = self.bonds[b_idx]
                if (t1 in bp.types1 and t2 in bp.types2) or (t1 in bp.types2 and t2 in bp.types1):
                    matched_bp = bp
                    break
            if matched_bp is None:
                msg = (
                    f"no HarmonicBondForce parameter found for bond ({i}, {j}) "
                    f"types=({t1}, {t2})"
                )
                raise ValueError(msg)

            r0_ang = matched_bp.length_nm * NM_TO_ANGSTROM
            k_ang = matched_bp.k_nm2 / NM2_TO_ANGSTROM2
            pair = (i, j)
            bond_length_by_pair[pair] = r0_ang

            is_h_bond = symbols[i].upper() == "H" or symbols[j].upper() == "H"
            is_constrained = (
                (constraints_mode == "allbonds")
                or (constraints_mode == "hbonds" and is_h_bond)
                or (rigid_water and pair in water_bond_pairs)
            )
            if is_constrained:
                constraint_map[pair] = r0_ang

            bond_rows.append(pair)
            bond_len_vals.append(r0_ang)
            bond_k_vals.append(k_ang if (not is_constrained or flexible_constraints) else 0.0)

        # Enumerate and parameterize angles and Urey-Bradley terms.
        unique_angles: list[tuple[int, int, int]] = []
        for center in range(n_atoms):
            nbrs = bonded_sorted[center]
            if len(nbrs) < 2:
                continue
            for a_pos in range(len(nbrs)):
                for b_pos in range(a_pos + 1, len(nbrs)):
                    unique_angles.append((nbrs[a_pos], center, nbrs[b_pos]))

        angle_rows: list[tuple[int, int, int]] = []
        angle_k_vals: list[float] = []
        angle_theta_vals: list[float] = []
        ub_rows: list[tuple[int, int, int]] = []
        ub_k_vals: list[float] = []
        ub_dist_vals: list[float] = []
        water_theta_by_triplet: dict[tuple[int, int, int], float] = {}

        for i, j, k in unique_angles:
            t1, t2, t3 = atom_types[i], atom_types[j], atom_types[k]
            matched_ap: AngleParam | None = None
            for a_idx in angles_by_center.get(t2, ()):
                ap = self.angles[a_idx]
                if (t1 in ap.types1 and t2 in ap.types2 and t3 in ap.types3) or (
                    t1 in ap.types3 and t2 in ap.types2 and t3 in ap.types1
                ):
                    matched_ap = ap
                    break
            if matched_ap is None:
                msg = (
                    f"no HarmonicAngleForce parameter found for angle ({i}, {j}, {k}) "
                    f"types=({t1}, {t2}, {t3})"
                )
                raise ValueError(msg)

            triplet = (i, j, k)
            if rigid_water and triplet in water_angle_triplets:
                water_theta_by_triplet[triplet] = matched_ap.angle_rad
                if not flexible_constraints:
                    continue

            if matched_ap.k_rad2 != 0.0:
                angle_rows.append(triplet)
                angle_k_vals.append(matched_ap.k_rad2)
                angle_theta_vals.append(matched_ap.angle_rad)

            for u_idx in ub_by_center.get(t2, ()):
                ub = self.urey_bradleys[u_idx]
                if (t1 in ub.types1 and t2 in ub.types2 and t3 in ub.types3) or (
                    t1 in ub.types3 and t2 in ub.types2 and t3 in ub.types1
                ):
                    if ub.k_nm2 > 0.0:
                        ub_rows.append(triplet)
                        # OpenMM AmoebaUreyBradleyForce stores k for V = k*(r - d)^2,
                        # while CHARMMUreyBradleyPotential uses 0.5*k*(r - d)^2.
                        ub_k_vals.append(2.0 * ub.k_nm2 / NM2_TO_ANGSTROM2)
                        ub_dist_vals.append(ub.d_nm * NM_TO_ANGSTROM)
                    break

        # Add rigid water H-H constraints (SETTLE requires O-H1, O-H2, H1-H2).
        for o_i, h1_i, h2_i in water_triples:
            p1 = (min(o_i, h1_i), max(o_i, h1_i))
            p2 = (min(o_i, h2_i), max(o_i, h2_i))
            r1 = bond_length_by_pair.get(p1, TIP3P_OH_DISTANCE_A)
            r2 = bond_length_by_pair.get(p2, TIP3P_OH_DISTANCE_A)
            triplet = (min(h1_i, h2_i), o_i, max(h1_i, h2_i))
            theta = water_theta_by_triplet.get(triplet, TIP3P_HOH_ANGLE_RAD)
            r_hh = math.sqrt(max(1e-12, r1 * r1 + r2 * r2 - 2.0 * r1 * r2 * math.cos(theta)))
            constraint_map[p1] = r1
            constraint_map[p2] = r2
            hh_pair = (min(h1_i, h2_i), max(h1_i, h2_i))
            constraint_map[hh_pair] = r_hh if r_hh > 0.0 else TIP3P_HH_DISTANCE_A

        # Enumerate and parameterize proper dihedrals (OpenMM canonical orientation).
        unique_propers_set: set[tuple[int, int, int, int]] = set()
        for a0, a1, a2 in unique_angles:
            for nbr in bonded_sorted[a0]:
                if nbr not in (a0, a1, a2):
                    if nbr < a2:
                        unique_propers_set.add((nbr, a0, a1, a2))
                    else:
                        unique_propers_set.add((a2, a1, a0, nbr))
            for nbr in bonded_sorted[a2]:
                if nbr not in (a0, a1, a2):
                    if nbr > a0:
                        unique_propers_set.add((a0, a1, a2, nbr))
                    else:
                        unique_propers_set.add((nbr, a2, a1, a0))
        unique_propers = sorted(unique_propers_set)

        dih_rows: list[tuple[int, int, int, int]] = []
        dih_k_vals: list[float] = []
        dih_per_vals: list[float] = []
        dih_phase_vals: list[float] = []
        proper_cache: dict[frozenset[tuple[str, str, str, str]], PeriodicTorsionParam | None] = {}

        for p0, p1, p2, p3 in unique_propers:
            t1, t2, t3, t4 = atom_types[p0], atom_types[p1], atom_types[p2], atom_types[p3]
            sig = frozenset(((t1, t2, t3, t4), (t4, t3, t2, t1)))
            if sig in proper_cache:
                matched_p = proper_cache[sig]
            else:
                matched_p = None
                for idx in propers_by_center.get(t2, ()):
                    tdef = self.propers[idx]
                    if (
                        t2 in tdef.types2
                        and t3 in tdef.types3
                        and t4 in tdef.types4
                        and t1 in tdef.types1
                    ) or (
                        t2 in tdef.types3
                        and t3 in tdef.types2
                        and t4 in tdef.types1
                        and t1 in tdef.types4
                    ):
                        if matched_p is None or not tdef.has_wildcard:
                            matched_p = tdef
                        if not tdef.has_wildcard:
                            break
                proper_cache[sig] = matched_p
            if matched_p is not None:
                for per, phase, k_val in matched_p.terms:
                    if k_val != 0.0:
                        dih_rows.append((p0, p1, p2, p3))
                        dih_k_vals.append(k_val)
                        dih_per_vals.append(float(per))
                        dih_phase_vals.append(phase)

        # Enumerate and parameterize improper torsions (periodic + CHARMM harmonic).
        atom_elements_list = [str(s) for s in symbols.tolist()]
        atom_masses_list = [float(m) for m in masses.tolist()]
        imp_rows: list[tuple[int, int, int, int]] = []
        imp_k_vals: list[float] = []
        imp_per_vals: list[float] = []
        imp_phase_vals: list[float] = []
        periodic_imp_count = 0
        harmonic_imp_count = 0

        improper_candidates: list[tuple[int, int, int, int]] = []
        for center in range(n_atoms):
            nbrs = bonded_sorted[center]
            if len(nbrs) > 2:
                for subset in itertools.combinations(nbrs, 3):
                    improper_candidates.append((center, subset[0], subset[1], subset[2]))

        if self.impropers:
            for cand in improper_candidates:
                matched = self._match_improper_from_list(
                    cand,
                    atom_types,
                    atom_elements_list,
                    atom_masses_list,
                    atom_res_index,
                    atom_tmpl_index,
                    self.impropers,
                )
                if matched is not None:
                    a1, a2, a3, a4, tdef = matched
                    for per, phase, k_val in tdef.terms:
                        if k_val == 0.0:
                            continue
                        if tdef.ordering == "smirnoff":
                            for quad in ((a1, a2, a3, a4), (a1, a3, a4, a2), (a1, a4, a2, a3)):
                                imp_rows.append(quad)
                                imp_k_vals.append(k_val)
                                imp_per_vals.append(float(per))
                                imp_phase_vals.append(phase)
                                periodic_imp_count += 1
                        else:
                            imp_rows.append((a1, a2, a3, a4))
                            imp_k_vals.append(k_val)
                            imp_per_vals.append(float(per))
                            imp_phase_vals.append(phase)
                            periodic_imp_count += 1

        if self.harmonic_impropers:
            for cand in improper_candidates:
                matched = self._match_improper_from_list(
                    cand,
                    atom_types,
                    atom_elements_list,
                    atom_masses_list,
                    atom_res_index,
                    atom_tmpl_index,
                    self.harmonic_impropers,
                )
                if matched is not None:
                    a1, a2, a3, a4, hdef = matched
                    if hdef.k_rad2 != 0.0:
                        imp_rows.append((a1, a2, a3, a4))
                        imp_k_vals.append(hdef.k_rad2)
                        imp_per_vals.append(0.0)
                        imp_phase_vals.append(hdef.theta0_rad)
                        harmonic_imp_count += 1

        # Apply CHARMM36-2024 script-table impropers if parsed from <Script>.
        if self._script_residue_impropers:
            script_res_data: list[tuple[dict[str, tuple[int, str]], list[str], list[str]]] = []
            for r_idx, (tmpl, mapping) in enumerate(matched_templates):
                g_indices = res_global_atoms[r_idx]
                templates: set[str] = set()
                for t_pos, part in enumerate(tmpl.name.split("-")):
                    if t_pos:
                        templates.add(part.rsplit("_", maxsplit=1)[0])
                    else:
                        templates.add(part)
                res_tmpls = sorted(
                    (t for t in templates if t in self._script_residue_impropers),
                    key=lambda t: self._script_residue_order.get(t, 0),
                )
                patch_tmpls = sorted(
                    (t for t in templates if t in self._script_patch_impropers),
                    key=lambda t: self._script_patch_order.get(t, 0),
                )
                atom_data = {
                    tmpl.atoms[mapping[loc_i]].name: (
                        g_i,
                        self.atom_types[atom_types[g_i]].atom_class,
                    )
                    for loc_i, g_i in enumerate(g_indices)
                }
                script_res_data.append((atom_data, res_tmpls, patch_tmpls))

            for r_idx, (_, res_tmpls, patch_tmpls) in enumerate(script_res_data):
                res_imp_defs: list[tuple[tuple[int, str], ...]] = []
                for r_name in res_tmpls:
                    for imp_spec in self._script_residue_impropers.get(r_name, ()):
                        if imp_spec not in res_imp_defs:
                            res_imp_defs.append(imp_spec)
                for p_name in patch_tmpls:
                    for del_spec in self._script_delete_impropers.get(p_name, ()):
                        if del_spec in res_imp_defs:
                            res_imp_defs.remove(del_spec)
                    for add_spec in self._script_patch_impropers.get(p_name, ()):
                        if add_spec not in res_imp_defs:
                            res_imp_defs.append(add_spec)

                for imp_spec in res_imp_defs:
                    atom_indices: list[int] = []
                    atom_classes: list[str] = []
                    skip = False
                    for offset, aname in imp_spec:
                        target_r = r_idx + offset
                        if not (0 <= target_r < len(script_res_data)):
                            skip = True
                            break
                        offset_atoms = script_res_data[target_r][0]
                        if aname not in offset_atoms:
                            skip = True
                            break
                        g_i, a_cls = offset_atoms[aname]
                        atom_indices.append(g_i)
                        atom_classes.append(a_cls)
                    if skip or len(atom_indices) != 4:
                        continue
                    i0, i1, i2, i3 = atom_indices
                    is_imp_1 = (
                        i1 in bonded_to[i0] and i2 in bonded_to[i0] and i3 in bonded_to[i0]
                    )
                    is_imp_4 = (
                        i0 in bonded_to[i3] and i1 in bonded_to[i3] and i2 in bonded_to[i3]
                    )
                    if not (is_imp_1 or is_imp_4):
                        continue
                    per_imp = self._find_script_improper(
                        self._script_periodic_impropers,
                        atom_classes,
                    )
                    harm_imp = self._find_script_improper(
                        self._script_harmonic_impropers,
                        atom_classes,
                    )
                    if per_imp is not None:
                        per_n, phase_val, k_val = per_imp
                        if float(k_val) != 0.0:
                            imp_rows.append((i0, i1, i2, i3))
                            imp_k_vals.append(float(k_val))
                            imp_per_vals.append(float(per_n))
                            imp_phase_vals.append(float(phase_val))
                            periodic_imp_count += 1
                    elif harm_imp is not None:
                        k_val, theta0_val = harm_imp[0]
                        imp_rows.append((i0, i1, i2, i3))
                        imp_k_vals.append(float(k_val))
                        imp_per_vals.append(0.0)
                        imp_phase_vals.append(float(theta0_val))
                        harmonic_imp_count += 1

        # Enumerate and parameterize CMAP 5-atom chains.
        cmap_rows: list[tuple[int, int, int, int, int, int, int, int]] = []
        cmap_grid_indices: list[int] = []
        if self.cmap_torsions:
            unique_chains: set[tuple[int, int, int, int, int]] = set()
            for p0, p1, p2, p3 in unique_propers:
                for nbr in bonded_sorted[p0]:
                    if nbr not in (p0, p1, p2, p3):
                        cand = (nbr, p0, p1, p2, p3)
                        unique_chains.add(min(cand, cand[::-1]))
                for nbr in bonded_sorted[p3]:
                    if nbr not in (p0, p1, p2, p3):
                        cand = (p0, p1, p2, p3, nbr)
                        unique_chains.add(min(cand, cand[::-1]))
            for c0, c1, c2, c3, c4 in sorted(unique_chains):
                t1, t2, t3, t4, t5 = (
                    atom_types[c0],
                    atom_types[c1],
                    atom_types[c2],
                    atom_types[c3],
                    atom_types[c4],
                )
                matched_c: CMAPTorsionParam | None = None
                matched_reversed = False
                for idx in cmap_by_center.get(t3, ()):
                    cdef = self.cmap_torsions[idx]
                    fwd = (
                        t1 in cdef.types1
                        and t2 in cdef.types2
                        and t3 in cdef.types3
                        and t4 in cdef.types4
                        and t5 in cdef.types5
                    )
                    rev = (
                        t1 in cdef.types5
                        and t2 in cdef.types4
                        and t3 in cdef.types3
                        and t4 in cdef.types2
                        and t5 in cdef.types1
                    )
                    if fwd or rev:
                        if matched_c is None or not cdef.has_wildcard:
                            matched_c = cdef
                            matched_reversed = (not fwd) and rev
                        if not cdef.has_wildcard:
                            break
                if matched_c is not None:
                    if matched_reversed:
                        cmap_rows.append((c4, c3, c2, c1, c3, c2, c1, c0))
                    else:
                        cmap_rows.append((c0, c1, c2, c3, c1, c2, c3, c4))
                    cmap_grid_indices.append(matched_c.map_index)

        # Build 1-2, 1-3 exclusions and 1-4 scaled exceptions via shortest graph distance.
        pairs_12: set[tuple[int, int]] = set(unique_bonds)
        pairs_13: set[tuple[int, int]] = set()
        for i, _, k in unique_angles:
            pair = (min(i, k), max(i, k))
            if pair not in pairs_12:
                pairs_13.add(pair)
        pairs_14: set[tuple[int, int]] = set()
        for p0, _, _, p3 in unique_propers:
            pair = (min(p0, p3), max(p0, p3))
            if pair not in pairs_12 and pair not in pairs_13:
                pairs_14.add(pair)

        # Also exclude H-H inside rigid water (already in pairs_13 since H1-O-H2 is an angle).
        exc_pairs_list: list[tuple[int, int]] = []
        exc_qprod_list: list[float] = []
        exc_sig_list: list[float] = []
        exc_eps_list: list[float] = []

        for pair in sorted(pairs_12 | pairs_13):
            exc_pairs_list.append(pair)
            exc_qprod_list.append(0.0)
            exc_sig_list.append(1.0)
            exc_eps_list.append(0.0)

        for i, j in sorted(pairs_14):
            qprod = self.coulomb14scale * float(charges[i]) * float(charges[j])
            if self.has_lj_force:
                nbfix = self._get_nbfix(atom_types[i], atom_types[j])
                if nbfix is not None:
                    sig14_ang = nbfix[0] * NM_TO_ANGSTROM
                    eps14_kj = self.lj_force_14scale * nbfix[1]
                else:
                    lj_i = self.lj_atoms.get(atom_types[i])
                    lj_j = self.lj_atoms.get(atom_types[j])
                    s1_nm = (
                        lj_i.sigma14_nm if lj_i.sigma14_nm is not None else lj_i.sigma_nm
                    ) if lj_i is not None else None
                    s2_nm = (
                        lj_j.sigma14_nm if lj_j.sigma14_nm is not None else lj_j.sigma_nm
                    ) if lj_j is not None else None
                    s1 = s1_nm * NM_TO_ANGSTROM if s1_nm is not None else float(sigma_ang[i])
                    s2 = s2_nm * NM_TO_ANGSTROM if s2_nm is not None else float(sigma_ang[j])
                    e1 = (
                        (lj_i.epsilon14_kj if lj_i.epsilon14_kj is not None else lj_i.epsilon_kj)
                        if lj_i is not None
                        else float(epsilon_kj[i])
                    )
                    e2 = (
                        (lj_j.epsilon14_kj if lj_j.epsilon14_kj is not None else lj_j.epsilon_kj)
                        if lj_j is not None
                        else float(epsilon_kj[j])
                    )
                    sig14_ang = 0.5 * (s1 + s2)
                    eps14_kj = self.lj_force_14scale * math.sqrt(max(0.0, e1 * e2))
            else:
                sig14_ang = 0.5 * (float(sigma_ang[i]) + float(sigma_ang[j]))
                eps14_kj = self.lj14scale * math.sqrt(
                    max(0.0, float(epsilon_kj[i]) * float(epsilon_kj[j]))
                )
            exc_pairs_list.append((i, j))
            exc_qprod_list.append(qprod)
            exc_sig_list.append(sig14_ang if sig14_ang > 0.0 else 1.0)
            exc_eps_list.append(max(0.0, eps14_kj))

        # Collect applicable NBFIX type-pair overrides if LennardJonesForce is present.
        nbfix_type_pair_rows: list[tuple[str, str]] = []
        nbfix_type_sig_vals: list[float] = []
        nbfix_type_eps_vals: list[float] = []
        if self.nbfix_pairs:
            present_types = sorted(set(atom_types))
            seen_nb_pairs: set[tuple[str, str]] = set()
            for idx_a, t_a in enumerate(present_types):
                for t_b in present_types[idx_a:]:
                    ov = self._get_nbfix(t_a, t_b)
                    if ov is not None:
                        key = (t_a, t_b)
                        if key not in seen_nb_pairs:
                            seen_nb_pairs.add(key)
                            nbfix_type_pair_rows.append(key)
                            sig_ov = ov[0] * NM_TO_ANGSTROM
                            nbfix_type_sig_vals.append(sig_ov if sig_ov > 0.0 else 1.0)
                            nbfix_type_eps_vals.append(max(0.0, ov[1]))

        # Assemble arrays.
        bonds_arr = (
            np.asarray(bond_rows, dtype=np.int32).reshape((-1, 2))
            if bond_rows
            else empty_indices(2)
        )
        angles_arr = (
            np.asarray(angle_rows, dtype=np.int32).reshape((-1, 3))
            if angle_rows
            else empty_indices(3)
        )
        dih_arr = (
            np.asarray(dih_rows, dtype=np.int32).reshape((-1, 4))
            if dih_rows
            else empty_indices(4)
        )
        imp_arr = (
            np.asarray(imp_rows, dtype=np.int32).reshape((-1, 4))
            if imp_rows
            else empty_indices(4)
        )
        ub_arr = (
            np.asarray(ub_rows, dtype=np.int32).reshape((-1, 3))
            if ub_rows
            else empty_indices(3)
        )
        cmap_terms_arr = (
            np.asarray(cmap_rows, dtype=np.int32).reshape((-1, 8))
            if cmap_rows
            else empty_indices(8)
        )
        cmap_grid_idx_arr = np.asarray(cmap_grid_indices, dtype=np.int32)
        if cmap_rows:
            used_maps = sorted(set(cmap_grid_indices))
            remap = {old: new for new, old in enumerate(used_maps)}
            cmap_grid_idx_arr = np.asarray([remap[m] for m in cmap_grid_indices], dtype=np.int32)
            cmap_grids_arr = np.stack([self.cmap_maps[m] for m in used_maps], axis=0).astype(
                np.float32
            )
        else:
            cmap_grids_arr = np.empty((0, 0, 0), dtype=np.float32)

        sorted_constraints = sorted(constraint_map.items())
        constraints_arr = (
            np.asarray([pair for pair, _ in sorted_constraints], dtype=np.int32).reshape((-1, 2))
            if sorted_constraints
            else empty_indices(2)
        )
        constraint_dist_arr = np.asarray(
            [dist for _, dist in sorted_constraints],
            dtype=np.float32,
        )

        exc_pairs_arr = (
            np.asarray(exc_pairs_list, dtype=np.int32).reshape((-1, 2))
            if exc_pairs_list
            else empty_indices(2)
        )
        nbfix_type_pairs_arr = (
            np.asarray(nbfix_type_pair_rows, dtype=str).reshape((-1, 2))
            if nbfix_type_pair_rows
            else empty_string_pairs()
        )

        molecule_ids = _compute_molecule_ids(n_atoms, bonds_arr, constraints_arr)
        molecule_count = int(np.max(molecule_ids)) + 1
        mol_sha = molecule_identity_sha256(molecule_ids, atom_count=n_atoms)

        # Periodic cell and PME configuration.
        is_periodic = work.box_lengths is not None and len(work.box_lengths) == 3
        cell_lengths = (
            np.asarray(work.box_lengths, dtype=np.float32)
            if is_periodic
            else np.asarray([], dtype=np.float32)
        )
        if is_periodic and work.box_matrix is not None:
            cell_matrix = np.asarray(work.box_matrix, dtype=np.float32)
        elif is_periodic:
            cell_matrix = np.diag(cell_lengths).astype(np.float32)
        else:
            cell_matrix = np.asarray([], dtype=np.float32)

        pme_mesh_shape = np.asarray([], dtype=np.int32)
        pme_alpha = np.asarray([], dtype=np.float32)
        pme_real_cutoff = np.asarray([], dtype=np.float32)
        pme_assignment_order = np.asarray([], dtype=np.int32)
        pme_charge_tolerance = np.asarray([], dtype=np.float32)
        pme_deconvolve = np.asarray([], dtype=bool)
        pme_bg_policy_arr = np.asarray([], dtype=str)
        pme_config_meta: dict[str, Any] = {}

        charges_f32 = charges.astype(np.float32)
        net_charge = float(np.sum(charges_f32, dtype=np.float64))

        if is_periodic:
            cutoff_val = float(nonbonded_cutoff)
            min_box = float(np.min(cell_lengths))
            if cutoff_val > 0.5 * min_box + 1e-7:
                msg = (
                    f"nonbonded_cutoff={cutoff_val:g} A exceeds half the minimum box length "
                    f"{0.5 * min_box:g} A"
                )
                raise ValueError(msg)
            if pme_order not in PME_SUPPORTED_ASSIGNMENT_ORDERS:
                allowed_orders = sorted(PME_SUPPORTED_ASSIGNMENT_ORDERS)
                msg = f"pme_order must be one of {allowed_orders}, got {pme_order}"
                raise ValueError(msg)
            norm_bg = normalize_pme_background_policy(background_policy)
            if norm_bg == "reject_non_neutral" and abs(net_charge) > _DEFAULT_PME_CHARGE_TOLERANCE:
                msg = (
                    f"periodic PME system is non-neutral (net_charge={net_charge:+.4f} e) with "
                    "background_policy='reject_non_neutral'. Neutralize with counterions or pass "
                    "background_policy='uniform_neutralizing_plasma'"
                )
                raise ValueError(msg)
            alpha_val = math.sqrt(-math.log(2.0 * float(ewald_error_tolerance))) / cutoff_val
            mesh_scale = 2.0 * alpha_val / (3.0 * (float(ewald_error_tolerance) ** 0.2))
            mesh_tuple = (
                _fft_legal_pme_dimension(
                    max(6, int(math.ceil(mesh_scale * float(cell_lengths[0]))))
                ),
                _fft_legal_pme_dimension(
                    max(6, int(math.ceil(mesh_scale * float(cell_lengths[1]))))
                ),
                _fft_legal_pme_dimension(
                    max(6, int(math.ceil(mesh_scale * float(cell_lengths[2]))))
                ),
            )
            pme_mesh_shape = np.asarray(mesh_tuple, dtype=np.int32)
            pme_alpha = np.asarray([alpha_val], dtype=np.float32)
            pme_real_cutoff = np.asarray([cutoff_val], dtype=np.float32)
            pme_assignment_order = np.asarray([int(pme_order)], dtype=np.int32)
            pme_charge_tolerance = np.asarray([_DEFAULT_PME_CHARGE_TOLERANCE], dtype=np.float32)
            pme_deconvolve = np.asarray([True], dtype=bool)
            pme_bg_policy_arr = np.asarray([norm_bg], dtype=str)
            pme_config_meta = {
                "mesh_shape": list(mesh_tuple),
                "alpha": float(alpha_val),
                "real_cutoff": cutoff_val,
                "assignment_order": int(pme_order),
                "charge_tolerance": float(_DEFAULT_PME_CHARGE_TOLERANCE),
                "deconvolve_assignment": True,
                "background_policy": norm_bg,
                "ewald_error_tolerance": float(ewald_error_tolerance),
            }

        # Dispersion correction resolution.
        if use_dispersion_correction is not None:
            resolved_disp = bool(use_dispersion_correction) and is_periodic
        elif self.has_lj_force and self.lj_force_dispersion is not None:
            resolved_disp = bool(self.lj_force_dispersion) and is_periodic
        elif self.use_dispersion_correction is not None:
            resolved_disp = bool(self.use_dispersion_correction) and is_periodic
        else:
            resolved_disp = is_periodic

        supported_terms = ["nonbonded_lj_coulomb"]
        if bonds_arr.shape[0]:
            supported_terms.append("harmonic_bond")
        if angles_arr.shape[0]:
            supported_terms.append("harmonic_angle")
        if dih_arr.shape[0]:
            supported_terms.append("periodic_dihedral")
        if periodic_imp_count > 0:
            supported_terms.append("periodic_improper")
        if harmonic_imp_count > 0:
            supported_terms.append("charmm_harmonic_improper")
        if ub_arr.shape[0]:
            supported_terms.append("urey_bradley")
        if cmap_terms_arr.shape[0]:
            supported_terms.append("charmm_cmap")
        if exc_pairs_arr.shape[0]:
            supported_terms.append("nonbonded_exception")
        if nbfix_type_pairs_arr.shape[0]:
            supported_terms.append("nbfix_pair_overrides")
        if constraints_arr.shape[0]:
            supported_terms.append("distance_constraint")
        if is_periodic:
            supported_terms.append("pme")

        term_counts: dict[str, int] = {}
        if bonds_arr.shape[0]:
            term_counts["harmonic_bond"] = int(bonds_arr.shape[0])
        if angles_arr.shape[0]:
            term_counts["harmonic_angle"] = int(angles_arr.shape[0])
        if dih_arr.shape[0]:
            term_counts["periodic_dihedral"] = int(dih_arr.shape[0])
        if periodic_imp_count > 0:
            term_counts["periodic_improper"] = int(periodic_imp_count)
        if harmonic_imp_count > 0:
            term_counts["charmm_harmonic_improper"] = int(harmonic_imp_count)
        if ub_arr.shape[0]:
            term_counts["urey_bradley"] = int(ub_arr.shape[0])
        if cmap_terms_arr.shape[0]:
            term_counts["charmm_cmap"] = int(cmap_terms_arr.shape[0])
        if exc_pairs_arr.shape[0]:
            term_counts["nonbonded_exception"] = int(exc_pairs_arr.shape[0])
        if nbfix_type_pairs_arr.shape[0]:
            term_counts["nbfix_pair_overrides"] = int(nbfix_type_pairs_arr.shape[0])
        if constraints_arr.shape[0]:
            term_counts["distance_constraint"] = int(constraints_arr.shape[0])
        if is_periodic:
            term_counts["pme"] = 1

        ff_label = (
            "+".join(Path(src).name for src in self.source_files)
            if self.source_files
            else "xml"
        )
        parameter_source = f"native_xml_ff:{ff_label}"

        metadata = PreparedSystemMetadata(
            artifact_version=ARTIFACT_VERSION,
            created_at=datetime.now(UTC).isoformat(),
            source={
                "kind": "native_xml_builder",
                "parser": "native_xml_forcefield",
                "structure_path": work.source_path,
                "forcefield_files": list(self.source_files),
            },
            selections={
                "atom_count": n_atoms,
                "hydrogen_count": hydrogen_count,
                "receptor_atom_count": int(np.count_nonzero(receptor_mask)),
                "ligand_atom_count": int(np.count_nonzero(ligand_mask)),
                "water_atom_count": int(np.count_nonzero(water_mask)),
                "ion_atom_count": int(np.count_nonzero(ion_mask)),
                "lipid_atom_count": 0,
                "system_charge": net_charge,
                "molecule_count": molecule_count,
                "molecule_identity_sha256": mol_sha,
            },
            units={
                "coordinates": "angstrom",
                "mass": "dalton",
                "charge": "elementary_charge",
                "energy": "kilojoule_per_mole",
                "time": "picosecond",
                "temperature": "kelvin",
            },
            parameter_source=parameter_source,
            compatibility_report={
                "engine": "mlx_atomistic",
                "parser": "native_xml_forcefield",
                "production_force_field": True,
                "hydrogens_present": True,
                "hydrogen_count": hydrogen_count,
                "water_present": bool(np.any(water_mask)),
                "ions_present": bool(np.any(ion_mask)),
                "lipids_present": False,
                "periodic_box_present": bool(is_periodic),
                "electrostatics_model": "pme" if is_periodic else "cutoff",
                "supported_terms": list(supported_terms),
                "required_terms": list(supported_terms),
                "unsupported_terms": [],
                "rejected_terms": [],
                "blockers": [],
                "parameter_counts_match_topology": True,
                "molecule_count": molecule_count,
                "term_counts": term_counts,
                "force_field_provenance": f"native OpenMM-format XML import ({ff_label})",
            },
            pme_config=pme_config_meta,
            protocol_metadata={
                "nonbonded": {
                    **(
                        {"cutoff": float(nonbonded_cutoff)}
                        if nonbonded_cutoff is not None
                        else {}
                    ),
                    "electrostatics": "pme" if is_periodic else "cutoff",
                    "lj_shift": False,
                    "dispersion_correction": resolved_disp,
                },
                "constraints": {
                    "mode": constraints_mode,
                    "rigid_water": bool(rigid_water),
                },
                "molecules": {
                    "count": molecule_count,
                    "identity_sha256": mol_sha,
                },
                **(
                    {"pme": {"ewald_error_tolerance": float(ewald_error_tolerance)}}
                    if is_periodic
                    else {}
                ),
            },
        )

        prepared = PreparedSystem(
            metadata=metadata,
            symbols=symbols,
            atom_names=atom_names,
            atom_types=np.asarray(atom_types, dtype=str),
            residue_names=residue_names,
            residue_ids=residue_ids,
            chain_ids=chain_ids,
            positions=positions,
            velocities=np.zeros_like(positions, dtype=np.float32),
            masses=masses.astype(np.float32),
            charges=charges_f32,
            sigma=sigma_ang.astype(np.float32),
            epsilon=epsilon_kj.astype(np.float32),
            bonds=bonds_arr,
            bond_k=np.asarray(bond_k_vals, dtype=np.float32),
            bond_length=np.asarray(bond_len_vals, dtype=np.float32),
            angles=angles_arr,
            angle_k=np.asarray(angle_k_vals, dtype=np.float32),
            angle_theta=np.asarray(angle_theta_vals, dtype=np.float32),
            dihedrals=dih_arr,
            dihedral_k=np.asarray(dih_k_vals, dtype=np.float32),
            dihedral_periodicity=np.asarray(dih_per_vals, dtype=np.float32),
            dihedral_phase=np.asarray(dih_phase_vals, dtype=np.float32),
            nonbonded_pairs=empty_indices(2),
            ligand_mask=ligand_mask,
            receptor_mask=receptor_mask,
            restraint_mask=restraint_mask,
            reference_positions=positions.copy(),
            cell_lengths=cell_lengths,
            cell_matrix=cell_matrix,
            constraints=constraints_arr,
            constraint_distance=constraint_dist_arr,
            impropers=imp_arr,
            improper_k=np.asarray(imp_k_vals, dtype=np.float32),
            improper_periodicity=np.asarray(imp_per_vals, dtype=np.float32),
            improper_phase=np.asarray(imp_phase_vals, dtype=np.float32),
            nonbonded_exception_pairs=exc_pairs_arr,
            nonbonded_exception_charge_product=np.asarray(exc_qprod_list, dtype=np.float32),
            nonbonded_exception_sigma=np.asarray(exc_sig_list, dtype=np.float32),
            nonbonded_exception_epsilon=np.asarray(exc_eps_list, dtype=np.float32),
            water_mask=water_mask,
            ion_mask=ion_mask,
            lipid_mask=lipid_mask,
            pme_mesh_shape=pme_mesh_shape,
            pme_alpha=pme_alpha,
            pme_real_cutoff=pme_real_cutoff,
            pme_assignment_order=pme_assignment_order,
            pme_charge_tolerance=pme_charge_tolerance,
            pme_deconvolve_assignment=pme_deconvolve,
            pme_background_policy=pme_bg_policy_arr,
            charmm_cmap_terms=cmap_terms_arr,
            charmm_cmap_grid_indices=cmap_grid_idx_arr,
            charmm_cmap_grids=cmap_grids_arr,
            urey_bradley_terms=ub_arr,
            urey_bradley_k=np.asarray(ub_k_vals, dtype=np.float32),
            urey_bradley_distance=np.asarray(ub_dist_vals, dtype=np.float32),
            nbfix_type_pairs=nbfix_type_pairs_arr,
            nbfix_type_sigma=np.asarray(nbfix_type_sig_vals, dtype=np.float32),
            nbfix_type_epsilon=np.asarray(nbfix_type_eps_vals, dtype=np.float32),
            molecule_ids=molecule_ids,
        )
        prepared.validate()

        if hmr:
            solute_h = np.flatnonzero((np.char.upper(symbols) == "H") & (~water_mask))
            if solute_h.size > 0:
                prepared = apply_hydrogen_mass_repartitioning(
                    prepared,
                    target_hydrogen_mass=float(hmr_hydrogen_mass),
                    hydrogen_indices=solute_h.tolist(),
                    require_constraints=True,
                )
            else:
                prepared = apply_hydrogen_mass_repartitioning(
                    prepared,
                    target_hydrogen_mass=float(hmr_hydrogen_mass),
                    require_constraints=True,
                )
        return prepared


def infer_residue_net_charges(
    structure: Structure,
    forcefield: XMLForceField | None = None,
) -> float:
    """Compute exact net charge of a structure using an XMLForceField or formal table."""

    if forcefield is None:
        from mlx_atomistic.prep.builder._chemistry import RESIDUE_FORMAL_CHARGES

        total = 0.0
        for chain in structure.chains:
            for res in chain.residues:
                upper = res.name.strip().upper()
                total += RESIDUE_FORMAL_CHARGES.get(upper, 0.0)
                if is_protein_residue(upper) and upper not in {"ACE", "NME", "NHE"}:
                    amap = res.atom_map()
                    if (
                        {"H1", "H2", "H3"}.issubset(amap)
                        or {"HT1", "HT2", "HT3"}.issubset(amap)
                        or (
                            upper == "PRO"
                            and ({"H2", "H3"}.issubset(amap) or {"HN1", "HN2"}.issubset(amap))
                        )
                    ):
                        total += 1.0
                    if "OXT" in amap or "OT2" in amap:
                        total -= 1.0
        return total

    work = structure.copy()
    if not work.bonds:
        work.infer_bonds()
    flat = work.iter_atoms_with_context()
    n_atoms = len(flat)
    if n_atoms == 0:
        return 0.0
    bonded: list[set[int]] = [set() for _ in range(n_atoms)]
    for i, j in work.bonds:
        if 0 <= i < n_atoms and 0 <= j < n_atoms and i != j:
            bonded[i].add(j)
            bonded[j].add(i)

    total_charge = 0.0
    g_cursor = 0
    for chain in work.chains:
        for res in chain.residues:
            g_indices = list(range(g_cursor, g_cursor + len(res.atoms)))
            g_cursor += len(res.atoms)
            if not g_indices:
                continue
            g_to_local = {g: loc for loc, g in enumerate(g_indices)}
            internal: list[tuple[int, int]] = []
            ext = [0] * len(g_indices)
            for loc_i, g_i in enumerate(g_indices):
                for g_j in bonded[g_i]:
                    if g_j in g_to_local:
                        loc_j = g_to_local[g_j]
                        if loc_i < loc_j:
                            internal.append((loc_i, loc_j))
                    else:
                        ext[loc_i] += 1
            tmpl, mapping = forcefield.match_residue(res, internal, ext)
            for loc_i in range(len(g_indices)):
                t_atom = tmpl.atoms[mapping[loc_i]]
                if forcefield.use_charge_from_residue and t_atom.charge is not None:
                    total_charge += t_atom.charge
                else:
                    nb = forcefield.nonbonded_atoms.get(t_atom.atom_type)
                    if nb is not None and nb.charge is not None:
                        total_charge += nb.charge
                    elif t_atom.charge is not None:
                        total_charge += t_atom.charge
    return float(total_charge)


def _element_from_mass(mass: float) -> str:
    """Return closest light-element symbol for an XML type lacking an element attribute."""

    best_sym = "C"
    best_diff = 1e9
    light_symbols = (
        "H", "C", "N", "O", "F", "Na", "Mg", "P", "S", "Cl", "K", "Ca", "Fe", "Zn", "Br", "I",
    )
    for sym in light_symbols:
        diff = abs(atomic_mass_from_symbol(sym) - mass)
        if diff < best_diff:
            best_diff = diff
            best_sym = sym
    return best_sym
