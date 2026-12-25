"""End-to-end CPU integration tests for lazy exports and the mVenus photophysics pipeline."""

from __future__ import annotations

import ast
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

import mlx_atomistic.prep as prep
import mlx_atomistic.qc as qc
from mlx_atomistic.prep.builder._chemistry import HEAVY_INTERNAL_COORDS, nerf_place
from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM

ROOT = Path(__file__).resolve().parents[1]


def _build_canonical_residue(
    name: str,
    resid: int,
    origin: tuple[float, float, float],
    *,
    chain_id: str = "A",
    n_pos: np.ndarray | None = None,
    ca_pos: np.ndarray | None = None,
    c_pos: np.ndarray | None = None,
    o_pos: np.ndarray | None = None,
) -> prep.Residue:
    """Build one canonical heavy-atom residue with backbone hydrogens."""

    base = np.asarray(origin, dtype=np.float64)
    p_n = base if n_pos is None else np.asarray(n_pos, dtype=np.float64)
    p_ca = (
        base + np.array([1.458, 0.0, 0.0], dtype=np.float64)
        if ca_pos is None
        else np.asarray(ca_pos, dtype=np.float64)
    )
    p_c = (
        nerf_place(
            p_n + np.array([0.0, 1.0, 0.0], dtype=np.float64),
            p_n,
            p_ca,
            1.525,
            111.2,
            180.0,
        )
        if c_pos is None
        else np.asarray(c_pos, dtype=np.float64)
    )
    p_o = (
        nerf_place(p_n, p_ca, p_c, 1.231, 120.8, 180.0)
        if o_pos is None
        else np.asarray(o_pos, dtype=np.float64)
    )

    coords: dict[str, np.ndarray] = {"N": p_n, "CA": p_ca, "C": p_c, "O": p_o}
    atoms = [
        prep.AtomRecord(name="N", element="N", position=p_n),
        prep.AtomRecord(name="CA", element="C", position=p_ca),
        prep.AtomRecord(name="C", element="C", position=p_c),
        prep.AtomRecord(name="O", element="O", position=p_o),
        prep.AtomRecord(
            name="H",
            element="H",
            position=nerf_place(p_c, p_ca, p_n, 1.01, 118.0, 0.0),
        ),
    ]
    if name != "GLY":
        atoms.append(
            prep.AtomRecord(
                name="HA",
                element="H",
                position=nerf_place(p_c, p_n, p_ca, 1.09, 109.5, 122.5),
            )
        )

    canon = "HIS" if name in {"HID", "HIE", "HIP"} else ("GLU" if name == "GLH" else name)
    for aname, elem, p1, p2, p3, length, angle, dihed in HEAVY_INTERNAL_COORDS[canon]:
        pos = nerf_place(coords[p1], coords[p2], coords[p3], length, angle, dihed)
        coords[aname] = pos
        atoms.append(prep.AtomRecord(name=aname, element=elem, position=pos))

    return prep.Residue(name=name, resid=resid, chain_id=chain_id, atoms=atoms, is_hetatm=False)


def _rotation_aligning(src_unit: np.ndarray, dst_unit: np.ndarray) -> np.ndarray:
    """Return a proper 3x3 rotation matrix mapping ``src_unit`` to ``dst_unit``."""

    v = np.cross(src_unit, dst_unit)
    c = float(np.dot(src_unit, dst_unit))
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        if c > 0.0:
            return np.eye(3, dtype=np.float64)
        ref = np.array([1.0, 0.0, 0.0]) if abs(src_unit[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(src_unit, ref)
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    k = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + k + (k @ k) * ((1.0 - c) / (s * s))


def _build_mini_mvenus_pocket() -> prep.Structure:
    """Construct a minimal synthetic 7PNN chain A chromophore-pocket ``Structure``."""

    res_65 = _build_canonical_residue("ALA", 65, (0.0, 0.0, 0.0))
    amap_65 = res_65.atom_map()
    ace_c = nerf_place(
        amap_65["C"].position, amap_65["CA"].position, amap_65["N"].position, 1.335, 121.7, -135.0
    )
    ace_o = nerf_place(amap_65["CA"].position, amap_65["N"].position, ace_c, 1.229, 122.9, 0.0)
    ace_ch3 = nerf_place(
        amap_65["CA"].position, amap_65["N"].position, ace_c, 1.522, 116.6, 180.0
    )
    res_64_ace = prep.Residue(
        name="ACE",
        resid=64,
        chain_id="A",
        atoms=[
            prep.AtomRecord(name="CH3", element="C", position=ace_ch3),
            prep.AtomRecord(name="C", element="C", position=ace_c),
            prep.AtomRecord(name="O", element="O", position=ace_o),
        ],
    )

    up_ca = amap_65["CA"].position
    up_c = amap_65["C"].position
    up_o = amap_65["O"].position
    n1 = nerf_place(up_o, up_ca, up_c, 1.335, 116.6, 180.0)
    ca1 = nerf_place(up_ca, up_c, n1, 1.458, 121.9, 180.0)
    c1 = nerf_place(up_c, n1, ca1, 1.500, 112.0, 180.0)
    e_x = (c1 - ca1) / np.linalg.norm(c1 - ca1)
    e_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    e_y = np.cross(e_z, e_x)
    e_y /= np.linalg.norm(e_y)

    def _xy(dx: float, dy: float) -> np.ndarray:
        return c1 + dx * e_x + dy * e_y

    n2 = _xy(0.75, 1.08)
    ca2 = _xy(2.05, 0.72)
    c2 = _xy(2.08, -0.68)
    o2 = _xy(3.15, -1.32)
    n3 = _xy(0.78, -1.10)
    ca3 = _xy(0.45, -2.50)
    c3 = _xy(1.65, -3.35)
    o3 = _xy(2.78, -2.90)
    cb2 = _xy(3.22, 1.42)
    cg2 = _xy(4.52, 0.85)
    cd1 = _xy(5.68, 1.63)
    cd2 = _xy(4.65, -0.54)
    ce1 = _xy(6.95, 1.04)
    ce2 = _xy(5.92, -1.13)
    cz = _xy(7.08, -0.34)
    oh = _xy(8.30, -0.92)

    cr2_res = prep.Residue(
        name="CR2",
        resid=66,
        chain_id="A",
        atoms=[
            prep.AtomRecord(name="N1", element="N", position=n1, is_hetatm=True),
            prep.AtomRecord(name="CA1", element="C", position=ca1, is_hetatm=True),
            prep.AtomRecord(name="C1", element="C", position=c1, is_hetatm=True),
            prep.AtomRecord(name="N2", element="N", position=n2, is_hetatm=True),
            prep.AtomRecord(name="CA2", element="C", position=ca2, is_hetatm=True),
            prep.AtomRecord(name="C2", element="C", position=c2, is_hetatm=True),
            prep.AtomRecord(name="O2", element="O", position=o2, is_hetatm=True),
            prep.AtomRecord(name="N3", element="N", position=n3, is_hetatm=True),
            prep.AtomRecord(name="CA3", element="C", position=ca3, is_hetatm=True),
            prep.AtomRecord(name="C3", element="C", position=c3, is_hetatm=True),
            prep.AtomRecord(name="O3", element="O", position=o3, is_hetatm=True),
            prep.AtomRecord(name="CB2", element="C", position=cb2, is_hetatm=True),
            prep.AtomRecord(name="CG2", element="C", position=cg2, is_hetatm=True),
            prep.AtomRecord(name="CD1", element="C", position=cd1, is_hetatm=True),
            prep.AtomRecord(name="CD2", element="C", position=cd2, is_hetatm=True),
            prep.AtomRecord(name="CE1", element="C", position=ce1, is_hetatm=True),
            prep.AtomRecord(name="CE2", element="C", position=ce2, is_hetatm=True),
            prep.AtomRecord(name="CZ", element="C", position=cz, is_hetatm=True),
            prep.AtomRecord(name="OH", element="O", position=oh, is_hetatm=True),
        ],
        is_hetatm=True,
    )

    down_n = nerf_place(o3, ca3, c3, 1.335, 116.6, 180.0)
    down_ca = nerf_place(ca3, c3, down_n, 1.458, 121.9, 180.0)
    down_c = nerf_place(c3, down_n, down_ca, 1.525, 111.2, 180.0)
    down_o = nerf_place(down_n, down_ca, down_c, 1.231, 120.8, 180.0)
    res_67 = _build_canonical_residue(
        "LEU",
        67,
        (0.0, 0.0, 0.0),
        n_pos=down_n,
        ca_pos=down_ca,
        c_pos=down_c,
        o_pos=down_o,
    )

    phenolate_out = (oh - cz) / np.linalg.norm(oh - cz)
    his_ref = _build_canonical_residue("HIS", 147, (0.0, 0.0, 0.0))
    his_amap = his_ref.atom_map()
    ser_cb_local = nerf_place(
        his_amap["C"].position,
        his_amap["N"].position,
        his_amap["CA"].position,
        1.530,
        110.5,
        -122.5,
    )
    ser_og_m60_local = nerf_place(
        his_amap["N"].position, his_amap["CA"].position, ser_cb_local, 1.417, 110.8, -60.0
    )
    cb_to_og_m60 = ser_og_m60_local - ser_cb_local
    cb_to_og_m60 /= np.linalg.norm(cb_to_og_m60)
    rot_his = _rotation_aligning(cb_to_og_m60, -phenolate_out)
    his_shift = (oh + 2.80 * phenolate_out) - (rot_his @ ser_og_m60_local)
    res_147_his = _build_canonical_residue(
        "HIS",
        147,
        (0.0, 0.0, 0.0),
        n_pos=rot_his @ his_amap["N"].position + his_shift,
        ca_pos=rot_his @ his_amap["CA"].position + his_shift,
        c_pos=rot_his @ his_amap["C"].position + his_shift,
        o_pos=rot_his @ his_amap["O"].position + his_shift,
    )

    res_221_glu = _build_canonical_residue("GLU", 221, (-3.0, -7.2, -5.5))
    glu_amap = res_221_glu.atom_map()
    nme_n = nerf_place(
        glu_amap["O"].position, glu_amap["CA"].position, glu_amap["C"].position, 1.335, 116.6, 180.0
    )
    nme_ch3 = nerf_place(
        glu_amap["CA"].position, glu_amap["C"].position, nme_n, 1.449, 121.9, 180.0
    )
    res_222_nme = prep.Residue(
        name="NME",
        resid=222,
        chain_id="A",
        atoms=[
            prep.AtomRecord(name="N", element="N", position=nme_n),
            prep.AtomRecord(name="CH3", element="C", position=nme_ch3),
        ],
    )

    def _water(resid: int, o_pos: np.ndarray) -> prep.Residue:
        return prep.Residue(
            name="HOH",
            resid=resid,
            chain_id="A",
            atoms=[
                prep.AtomRecord(name="O", element="O", position=o_pos, is_hetatm=True),
                prep.AtomRecord(
                    name="H1",
                    element="H",
                    position=o_pos + np.array([0.757, 0.586, 0.0]),
                    is_hetatm=True,
                ),
                prep.AtomRecord(
                    name="H2",
                    element="H",
                    position=o_pos + np.array([-0.757, 0.586, 0.0]),
                    is_hetatm=True,
                ),
            ],
            is_hetatm=True,
        )

    w_434 = _water(434, oh + np.array([2.9, 2.2, -1.8]))
    w_600 = _water(600, oh + np.array([24.0, 0.0, 0.0]))

    chain = prep.Chain(
        chain_id="A",
        residues=[res_64_ace, res_65, cr2_res, res_67, res_147_his, res_221_glu, res_222_nme,
                  w_434, w_600],
    )
    cross_links = [
        prep.CrossLink(
            atom1=("A", 65, "", "C"),
            atom2=("A", 66, "", "N1"),
            kind="covalent",
        ),
        prep.CrossLink(
            atom1=("A", 66, "", "C3"),
            atom2=("A", 67, "", "N"),
            kind="covalent",
        ),
    ]
    structure = prep.Structure(chains=[chain], cross_links=cross_links)
    structure.renumber_serials()
    structure.infer_bonds()
    return structure


def _flatten_structure_for_extraction(
    structure: prep.Structure,
) -> tuple[
    np.ndarray,
    list[str],
    list[str],
    list[tuple[str, int]],
    list[str],
    np.ndarray,
    list[tuple[int, int]],
    list[int],
    dict[tuple[str, int], list[int]],
]:
    """Flatten a ``Structure`` into arrays and peptide/CR2 bond tuples for QM extraction."""

    positions: list[np.ndarray] = []
    elements: list[str] = []
    names: list[str] = []
    res_keys: list[tuple[str, int]] = []
    res_names: list[str] = []
    charges: list[float] = []
    group_ids: list[int] = []
    by_res: dict[tuple[str, int], list[int]] = {}
    idx_lookup: dict[tuple[str, int, str], int] = {}

    for group_idx, res in enumerate(structure.residues()):
        key = (res.chain_id, res.resid)
        indices: list[int] = []
        n_atoms = len(res.atoms)
        for atom_idx, atom in enumerate(res.atoms):
            global_idx = len(positions)
            positions.append(np.asarray(atom.position, dtype=np.float64))
            elements.append(atom.element)
            names.append(atom.name)
            res_keys.append(key)
            res_names.append(res.name)
            # Assign neutral whole-residue charges for waters and flanking residues,
            # and a -1.0 formal anionic charge on CR2 spread cleanly over atoms.
            if res.name == "HOH":
                q = -0.834 if atom.name == "O" else 0.417
            elif res.name == "CR2":
                q = -1.0 / float(n_atoms)
            elif atom_idx == 0:
                q = -0.20
            elif atom_idx == n_atoms - 1:
                q = 0.20
            else:
                q = 0.0
            charges.append(q)
            group_ids.append(group_idx)
            indices.append(global_idx)
            idx_lookup[(res.chain_id, res.resid, atom.name)] = global_idx
        by_res[key] = indices

    bonds: list[tuple[int, int]] = [
        (idx_lookup[("A", 65, "C")], idx_lookup[("A", 66, "N1")]),
        (idx_lookup[("A", 65, "CA")], idx_lookup[("A", 65, "C")]),
        (idx_lookup[("A", 65, "C")], idx_lookup[("A", 65, "O")]),
        (idx_lookup[("A", 66, "C3")], idx_lookup[("A", 67, "N")]),
        (idx_lookup[("A", 67, "N")], idx_lookup[("A", 67, "CA")]),
        (idx_lookup[("A", 67, "N")], idx_lookup[("A", 67, "H")]),
    ]
    return (
        np.asarray(positions, dtype=np.float64),
        elements,
        names,
        res_keys,
        res_names,
        np.asarray(charges, dtype=np.float64),
        bonds,
        group_ids,
        by_res,
    )


def _build_periodic_pocket_charges(
    *,
    variant: bool,
) -> tuple[np.ndarray, qc.PointChargeField, np.ndarray]:
    """Build a neutral periodic 26 Bohr cubic pocket with near-field and distant groups."""

    cell_bohr = np.diag([26.0, 26.0, 26.0]).astype(np.float64)
    coords: list[list[float]] = []
    charges: list[float] = []
    group_ids: list[int] = []

    # Group 10: Pocket residue dipole representing His147 (parent) vs Ser147 (variant).
    if not variant:
        coords.extend([[0.0, 0.3, 6.8], [0.85, 0.55, 7.6], [-0.85, 0.05, 7.6]])
        charges.extend([-0.72, 0.36, 0.36])
    else:
        coords.extend([[0.0, 0.2, 5.4], [0.75, 0.45, 6.2], [-0.75, -0.05, 6.2]])
        charges.extend([-0.86, 0.43, 0.43])
    group_ids.extend([10, 10, 10])

    # Group 20: Conserved near-field pocket water HOH434, fully inside 8.0 Bohr.
    coords.extend([[4.2, -2.5, 2.4], [5.4, -2.1, 3.0], [3.4, -3.5, 2.8]])
    charges.extend([-0.834, 0.417, 0.417])
    group_ids.extend([20, 20, 20])

    # Group 30: Secondary shell water with one hydrogen inside 8.0 Bohr of the chromophore.
    # Its oxygen and second hydrogen lie outside.
    coords.extend([[-7.36, 5.96, -4.61], [-6.24, 4.73, -3.91], [-6.35, 7.45, -4.79]])
    charges.extend([-0.834, 0.417, 0.417])
    group_ids.extend([30, 30, 30])

    # Group 40 and 50: Outer-sphere bulk water and counterion pair outside the 8.0 Bohr cutoff.
    coords.extend([[11.2, 2.5, -1.0], [12.0, 3.2, -0.4], [10.8, 3.3, -1.6]])
    charges.extend([-0.834, 0.417, 0.417])
    group_ids.extend([40, 40, 40])

    coords.extend([[-11.4, -2.0, 1.5], [11.4, -2.0, 1.5]])
    charges.extend([-0.5, 0.5])
    group_ids.extend([50, 50])

    field = qc.PointChargeField(
        coords_bohr=np.asarray(coords, dtype=np.float64),
        charges=np.asarray(charges, dtype=np.float64),
    )
    return cell_bohr, field, np.asarray(group_ids, dtype=np.int64)


def test_qc_and_prep_lazy_exports_and_import_hygiene() -> None:
    """Verify lazy loading, zero disk writes, external-engine isolation, and export parity."""

    code = """
import builtins
import importlib
import io
import os
import pkgutil
import sys

write_attempts = []
orig_open = builtins.open
orig_io_open = io.open
orig_os_open = os.open
write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND


def guarded_open(file, mode="r", *args, **kwargs):
    if any(flag in str(mode) for flag in ("w", "a", "x", "+")):
        write_attempts.append(("open", str(file), str(mode)))
        raise PermissionError(f"unexpected write during import: {file!r} ({mode!r})")
    return orig_open(file, mode, *args, **kwargs)


def guarded_os_open(path, flags, *args, **kwargs):
    if flags & write_flags:
        write_attempts.append(("os.open", str(path), int(flags)))
        raise PermissionError(f"unexpected os.open write during import: {path!r}")
    return orig_os_open(path, flags, *args, **kwargs)


builtins.open = guarded_open
io.open = guarded_open
os.open = guarded_os_open

try:
    import mlx_atomistic.prep as prep_pkg
    import mlx_atomistic.qc as qc_pkg

    for pkg_name in ("mlx_atomistic.qc", "mlx_atomistic.prep"):
        loaded = sorted(name for name in sys.modules if name.startswith(pkg_name + "."))
        assert loaded == [], f"eagerly imported {pkg_name} submodules: {loaded}"

    # Resolve one submodule per package before any export loads it.
    for pkg, sub_name in ((qc_pkg, "isc_channels"), (prep_pkg, "schema")):
        full_name = f"{pkg.__name__}.{sub_name}"
        assert getattr(pkg, sub_name) is sys.modules[full_name]

    # Every public qc module on disk must contribute at least one export.
    public_qc = {m.name for m in pkgutil.iter_modules(qc_pkg.__path__) if m.name[0] != "_"}
    assert public_qc == set(qc_pkg._SUBMODULES)

    forbidden_external = ("torch", "openmm", "pyscf", "jax", "lammps", "libcint")
    leaked_before = [name for name in forbidden_external if name in sys.modules]
    assert leaked_before == [], f"forbidden modules loaded on import: {leaked_before}"

    assert qc_pkg.__all__ == sorted(qc_pkg.__all__)
    assert set(qc_pkg.__all__) == set(qc_pkg._EXPORTS)
    assert set(qc_pkg.__all__).issubset(set(dir(qc_pkg)))

    assert prep_pkg.__all__ == sorted(prep_pkg.__all__)
    assert set(prep_pkg.__all__) == set(prep_pkg._EXPORTS)
    assert set(prep_pkg.__all__).issubset(set(dir(prep_pkg)))

    for pkg in (qc_pkg, prep_pkg):
        assert not (set(pkg._EXPORTS) & set(pkg._SUBMODULES))
        for sym in pkg.__all__:
            mod_name, attr_name = pkg._EXPORTS[sym]
            resolved = getattr(pkg, sym)
            expected = getattr(importlib.import_module(mod_name), attr_name)
            assert resolved is expected, f"{pkg.__name__}.{sym} mismatch"
            assert resolved is not None, f"{pkg.__name__}.{sym} resolved to None"
        for sub_name in sorted(pkg._SUBMODULES):
            sub_mod = getattr(pkg, sub_name)
            expected_mod = importlib.import_module(f"{pkg.__name__}.{sub_name}")
            assert sub_mod is expected_mod, f"{pkg.__name__}.{sub_name} submodule mismatch"
        try:
            getattr(pkg, "_nonexistent_symbol_check")
        except AttributeError:
            pass
        else:
            raise AssertionError(f"{pkg.__name__} did not raise AttributeError")

    qc_all_set = set(qc_pkg.__all__)
    for sub in sorted(qc_pkg._SUBMODULES):
        mod = getattr(qc_pkg, sub)
        mod_all = getattr(mod, "__all__", None)
        if mod_all is not None:
            missing = set(mod_all) - qc_all_set
            assert missing == set(), f"qc.{sub} missing exports: {sorted(missing)}"

    paired_mod = getattr(prep_pkg, "paired_variants")
    missing_prep = set(paired_mod.__all__) - set(prep_pkg.__all__)
    assert missing_prep == set(), f"prep.paired_variants missing exports: {sorted(missing_prep)}"

    leaked_after = [name for name in forbidden_external if name in sys.modules]
    assert leaked_after == [], f"forbidden modules loaded on resolve: {leaked_after}"
    assert write_attempts == [], f"unexpected disk writes: {write_attempts}"
finally:
    builtins.open = orig_open
    io.open = orig_io_open
    os.open = orig_os_open
"""
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("package", [qc, prep], ids=["qc", "prep"])
def test_type_checking_imports_match_lazy_exports(package: ModuleType) -> None:
    """Verify static ``TYPE_CHECKING`` imports list exactly the lazy runtime exports."""

    tree = ast.parse(Path(package.__file__).read_text(encoding="utf-8"))
    guards = [
        node
        for node in tree.body
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "TYPE_CHECKING"
    ]
    assert len(guards) == 1
    static_exports = {
        alias.asname or alias.name: (node.module, alias.name)
        for node in guards[0].body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert static_exports == dict(package._EXPORTS)


@pytest.mark.integration
def test_mvenus_paired_photophysics_end_to_end_pipeline() -> None:
    """Verify full in-memory parent/variant mVenus photophysics pipeline on CPU."""

    # 1. Paired chromophore-pocket variant construction and nested QM region extraction.
    parent_struct = _build_mini_mvenus_pocket()
    parent_audit = prep.audit_chromophore_linkages(parent_struct, chromophore_resname="CR2")
    assert parent_audit.linkages_intact is True

    bundle = prep.build_paired_point_variant(
        parent_struct,
        "H148S",
        residue_map=prep.MVENUS_7PNN_CHAIN_A_MAP,
        chromophore_resname="CR2",
    )
    assert bundle.resolved_residue_key == ("A", 147, "")
    assert bundle.parent_chromophore_audit is not None
    assert bundle.variant_chromophore_audit is not None
    assert bundle.parent_chromophore_audit.linkages_intact is True
    assert bundle.variant_chromophore_audit.linkages_intact is True
    assert len(bundle.preserved_backbone_atoms) > 0
    parent_147 = next(r for r in bundle.parent.residues() if r.resid == 147).atom_map()
    variant_147 = next(r for r in bundle.variant.residues() if r.resid == 147).atom_map()
    for bb_name in bundle.preserved_backbone_atoms:
        np.testing.assert_array_equal(parent_147[bb_name].position, variant_147[bb_name].position)
    assert bundle.selected_rotamer.steric_clash_score == 0.0

    protonation_states = prep.enumerate_pocket_protonation_states(
        bundle.parent,
        {("A", 147): ("HID", "HIE", "HIP"), ("A", 221): ("GLU", "GLH")},
    )
    assert len(protonation_states) == 6

    nested_by_construct: dict[str, dict[str, prep.ExtractedQMRegion]] = {}
    for label, struct in (("parent", bundle.parent), ("variant", bundle.variant)):
        (
            pos_a,
            elems,
            anames,
            rkeys,
            rnames,
            mm_q,
            bonds,
            gids,
            by_res,
        ) = _flatten_structure_for_extraction(struct)
        q0_atoms = tuple(by_res[("A", 66)])
        q1_atoms = tuple(by_res[("A", 66)] + by_res[("A", 434)])
        specs = (
            prep.NestedQMRegionSpec(name="Q0", atom_indices=q0_atoms, charge=-1, spin=0),
            prep.NestedQMRegionSpec(name="Q1", atom_indices=q1_atoms, charge=-1, spin=0),
        )
        nested_regions = prep.extract_nested_qm_regions(
            pos_a,
            elems,
            anames,
            rkeys,
            rnames,
            mm_q,
            bonds,
            specs,
            group_ids=gids,
            cutoff_angstrom=12.0,
            charge_scheme="shift",
        )
        nested = {region.name: region for region in nested_regions}
        assert set(nested) == {"Q0", "Q1"}
        assert len(nested["Q0"].cut_bonds) == 2
        assert nested["Q0"].qm_system.n_atoms == len(q0_atoms) + 2
        assert nested["Q1"].qm_system.n_atoms == len(q1_atoms) + 2
        assert not (set(nested["Q0"].selected_mm_frame_indices) & set(q0_atoms))
        assert abs(nested["Q0"].embedding_shell.net_charge) < 1e-12
        nested_by_construct[label] = nested

    assert nested_by_construct["parent"]["Q0"].qm_system.n_atoms == (
        nested_by_construct["variant"]["Q0"].qm_system.n_atoms
    )

    # 2. Whole-group neutral MM shells and periodic outer-sphere Ewald compensation.
    chromophore = qc.MolecularSystem.from_positions(
        ["C", "O", "H", "H"],
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.21],
            [0.94, 0.14, -0.58],
            [-0.94, -0.09, -0.58],
        ],
        unit="angstrom",
    )
    basis = qc.load_basis(chromophore, "sto-3g")
    aux_basis = qc.load_basis(chromophore, qc.default_aux_basis("sto-3g", role="jkfit"))
    grid = qc.build_molecular_grid(chromophore, level="coarse", n_radial=10, angular_degree=7)
    ao_cache = qc.prepare_grid_ao_cache(basis, grid, deriv=1)
    dipole_ao = qc.compute_dipole_integrals(basis)
    h_so = qc.compute_soc_1e_integrals(chromophore, basis, effective_charges="koseki")

    cell_wt, field_wt, groups_wt = _build_periodic_pocket_charges(variant=False)
    cell_mut, field_mut, groups_mut = _build_periodic_pocket_charges(variant=True)

    # Group 30 straddles the cutoff, so atom-wise selection would split the water.
    for field in (field_wt, field_mut):
        water_30 = field.coords_bohr[6:9, None, :] - chromophore.positions_bohr[None, :, :]
        inside = np.min(np.linalg.norm(water_30, axis=2), axis=1) < 8.0
        assert inside.tolist() == [False, True, False]

    shell_wt = qc.select_embedding_shell(
        field_wt,
        anchors_bohr=chromophore.positions_bohr,
        group_ids=groups_wt,
        cutoff_bohr=8.0,
    )
    shell_mut = qc.select_embedding_shell(
        field_mut,
        anchors_bohr=chromophore.positions_bohr,
        group_ids=groups_mut,
        cutoff_bohr=8.0,
    )
    # Whole-group selection keeps groups 10, 20, 30 (9 atoms) and excludes groups 40 and 50.
    assert shell_wt.selected_indices == tuple(range(9))
    assert shell_mut.selected_indices == tuple(range(9))
    assert abs(shell_wt.net_charge) < 1e-12
    assert abs(shell_mut.net_charge) < 1e-12

    periodic_wt = qc.build_periodic_compensated_embedding(
        chromophore.positions_bohr,
        shell_wt,
        cell_wt,
        field_wt.coords_bohr,
        field_wt.charges,
        n_surface_charges=32,
        n_probe_points=48,
        backend="cpu",
    )
    periodic_mut = qc.build_periodic_compensated_embedding(
        chromophore.positions_bohr,
        shell_mut,
        cell_mut,
        field_mut.coords_bohr,
        field_mut.charges,
        n_surface_charges=32,
        n_probe_points=48,
        backend="cpu",
    )
    assert periodic_wt.rms_potential_error_ha_per_e < periodic_wt.uncompensated_rms_error_ha_per_e
    assert periodic_mut.rms_potential_error_ha_per_e < periodic_mut.uncompensated_rms_error_ha_per_e
    assert abs(float(np.sum(periodic_wt.compensated_field.charges)) - shell_wt.net_charge) < 1e-10
    assert abs(float(np.sum(periodic_mut.compensated_field.charges)) - shell_mut.net_charge) < 1e-10

    # 3. Embedded RI-RKS + RI-TDA (singlet/triplet) + DFT-D3(BJ) on parent vs variant.
    d3_res = qc.compute_d3bj_dispersion(chromophore, "pbe0", compute_gradient=True)
    assert d3_res.energy < 0.0
    assert d3_res.gradient is not None
    assert d3_res.forces is not None
    assert float(np.max(np.abs(np.sum(d3_res.forces, axis=0)))) < 1e-12

    rks_cfg = qc.RKSConfig(functional="pbe0", backend="cpu", grid_backend="cpu")
    rks_wt = qc.run_ri_rks(
        chromophore,
        basis,
        aux_basis=aux_basis,
        grid=grid,
        config=rks_cfg,
        point_charges=periodic_wt.compensated_field,
        eri_backend="cpu",
    )
    rks_mut = qc.run_ri_rks(
        chromophore,
        basis,
        aux_basis=aux_basis,
        grid=grid,
        config=rks_cfg,
        point_charges=periodic_mut.compensated_field,
        eri_backend="cpu",
    )
    assert rks_wt.converged and rks_mut.converged
    assert math.isfinite(rks_wt.total_energy + d3_res.energy)
    assert math.isfinite(rks_mut.total_energy + d3_res.energy)

    ints_wt = qc.build_ri_integrals(
        chromophore,
        basis,
        aux_basis=aux_basis,
        point_charges=periodic_wt.compensated_field,
        eri_backend="cpu",
    )
    ints_mut = qc.build_ri_integrals(
        chromophore,
        basis,
        aux_basis=aux_basis,
        point_charges=periodic_mut.compensated_field,
        eri_backend="cpu",
    )

    tda_s_wt = qc.run_ri_tda(
        rks_wt,
        ints_wt,
        system=chromophore,
        basis=basis,
        grid=grid,
        n_roots=3,
        spin_state="singlet",
        backend="cpu",
        grid_backend="cpu",
        dipole_ao=dipole_ao,
        ao_cache=ao_cache,
    )
    tda_t_wt = qc.run_ri_tda(
        rks_wt,
        ints_wt,
        system=chromophore,
        basis=basis,
        grid=grid,
        n_roots=3,
        spin_state="triplet",
        backend="cpu",
        grid_backend="cpu",
        ao_cache=ao_cache,
    )
    tda_s_mut = qc.run_ri_tda(
        rks_mut,
        ints_mut,
        system=chromophore,
        basis=basis,
        grid=grid,
        n_roots=3,
        spin_state="singlet",
        backend="cpu",
        grid_backend="cpu",
        dipole_ao=dipole_ao,
        ao_cache=ao_cache,
    )
    tda_t_mut = qc.run_ri_tda(
        rks_mut,
        ints_mut,
        system=chromophore,
        basis=basis,
        grid=grid,
        n_roots=3,
        spin_state="triplet",
        backend="cpu",
        grid_backend="cpu",
        ao_cache=ao_cache,
    )
    assert tda_s_wt.converged and tda_t_wt.converged
    assert tda_s_mut.converged and tda_t_mut.converged
    assert tda_s_wt.oscillator_strengths is not None
    assert tda_s_mut.oscillator_strengths is not None

    # 4. State tracking across parent and variant orbital bases, SOC, and matched ISC rates.
    n_occ = rks_wt.n_occ
    proj_s_wt = qc.project_cis_amplitudes_across_geometries(
        tda_s_wt.amplitudes,
        c_occ_ref=rks_wt.mo_coefficients[:, :n_occ],
        c_vir_ref=rks_wt.mo_coefficients[:, n_occ:],
        c_occ_target=rks_mut.mo_coefficients[:, :n_occ],
        c_vir_target=rks_mut.mo_coefficients[:, n_occ:],
        ao_overlap_ref_target=ints_wt.overlap,
    )
    tracking_s = qc.match_excited_states(proj_s_wt, tda_s_mut.amplitudes)
    assert tracking_s.is_ambiguous is False
    assert tracking_s.min_assigned_overlap > 0.85
    tracked_s1_mut = int(tracking_s.reference_to_target[0])
    s1_shift_ev = float(
        tda_s_mut.excitation_energies_ev[tracked_s1_mut] - tda_s_wt.excitation_energies_ev[0]
    )
    assert abs(s1_shift_ev) > 1.0e-3

    proj_t_wt = qc.project_cis_amplitudes_across_geometries(
        tda_t_wt.amplitudes,
        c_occ_ref=rks_wt.mo_coefficients[:, :n_occ],
        c_vir_ref=rks_wt.mo_coefficients[:, n_occ:],
        c_occ_target=rks_mut.mo_coefficients[:, :n_occ],
        c_vir_target=rks_mut.mo_coefficients[:, n_occ:],
        ao_overlap_ref_target=ints_wt.overlap,
    )
    tracking_t = qc.match_excited_states(proj_t_wt, tda_t_mut.amplitudes)
    assert tracking_t.is_ambiguous is False
    assert tracking_t.min_assigned_overlap > 0.85

    soc_s1_t1 = qc.compute_cis_soc(
        rks_wt.mo_coefficients,
        rks_wt.n_occ,
        tda_s_wt.amplitudes[0],
        tda_t_wt.amplitudes[0],
        h_so,
    )
    soc_s1_t2 = qc.compute_cis_soc(
        rks_wt.mo_coefficients,
        rks_wt.n_occ,
        tda_s_wt.amplitudes[0],
        tda_t_wt.amplitudes[1],
        h_so,
    )
    assert soc_s1_t1.rms_cm_inv > 0.0
    assert soc_s1_t2.rms_cm_inv > 1.0

    # Energies and couplings come from the same proxy RI-TDA states. Vertical gaps stand in for
    # adiabatic ones here, so the rate checks the handoff and does not predict mVenus. The bath
    # is assumed: 0.25 eV classical reorganization and one 0.17 eV (about 1370 cm^-1) stretching
    # mode with a Huang-Rhys factor of 1.0.
    isc_energies = {
        "S1": float(tda_s_wt.excitation_energies_ev[0]),
        "T1": float(tda_t_wt.excitation_energies_ev[0]),
        "T2": float(tda_t_wt.excitation_energies_ev[1]),
    }
    couplings = (
        qc.ISCChannelCoupling("S1", "T1", soc_s1_t1.rms_cm_inv),
        qc.ISCChannelCoupling("S1", "T2", soc_s1_t2.rms_cm_inv),
    )
    isc_fwd, isc_rev, isc_low, isc_high = (
        qc.compute_isc_channel_rates(
            "S1",
            isc_energies,
            channel_order,
            reorganization_energy_ev=0.25,
            initial_spin="singlet",
            high_freq_mode_ev=0.17,
            huang_rhys=huang_rhys,
        )
        for channel_order, huang_rhys in (
            (couplings, 1.0),
            (tuple(reversed(couplings)), 1.0),
            (couplings, 0.5),
            (couplings, 1.5),
        )
    )
    assert isc_fwd.total_rate_s_inv > 0.0
    assert isc_fwd.total_rate_s_inv == pytest.approx(isc_rev.total_rate_s_inv, rel=1e-14)
    # T2 couples far more strongly but lies well above S1, so its own gap closes the channel.
    rate_t1, rate_t2 = isc_fwd.channels
    assert (rate_t1.final_state, rate_t2.final_state) == ("T1", "T2")
    assert rate_t1.delta_e_ev < 0.0 < rate_t2.delta_e_ev
    assert rate_t2.spin_summed_soc_cm_inv > 10.0 * rate_t1.spin_summed_soc_cm_inv
    assert rate_t2.rate_s_inv < 1.0e-12 * rate_t1.rate_s_inv

    # The proxy absorbs in the far ultraviolet, so its radiative rate is checked but not handed on.
    bright_idx = int(np.argmax(tda_s_wt.oscillator_strengths))
    k_r_bright, tau_r_bright = qc.einstein_radiative_rate(
        float(tda_s_wt.excitation_energies_ev[bright_idx]),
        float(tda_s_wt.oscillator_strengths[bright_idx]),
        refractive_index=1.333,
    )
    assert k_r_bright > 0.0
    assert tau_r_bright == pytest.approx(1.0 / k_r_bright, rel=1e-12)

    # 5. Three-observable photophysics (CW, SAFIRe, multi-intensity OADF) and linear fit.
    # Only k_isc comes from the calculation above. The other constants are fixture values.
    parent_rates = qc.PhotophysicalRates(
        k_r=2.0e8,
        k_ic=1.0e8,
        k_isc=isc_fwd.total_rate_s_inv,
        k_t1_decay=2000.0,
        k_tn_ic=9.0e10,
        k_risc=8.0e9,
        sigma_s0_s1_cm2=2.0e-16,
        sigma_t1_tn_cm2=5.0e-17,
        primary_wavelength_nm=515.0,
        secondary_wavelength_nm=830.0,
        k_tn_to_s0=2.0e9,
    )

    cw = qc.compute_optical_modulation_curve(
        parent_rates,
        primary_intensity_w_cm2=2.0e4,
        secondary_intensities_w_cm2=[0.0, 2.0e3, 1.0e4],
    )
    assert float(cw.enhancement_percent[0]) == pytest.approx(0.0, abs=1e-12)
    assert float(cw.enhancement_percent[-1]) > 0.0

    safire_freqs = np.geomspace(1.0, 1.0e4, 12, dtype=np.float64)
    safire = qc.simulate_safire_frequency_response(
        parent_rates,
        primary_intensity_w_cm2=2.0e4,
        secondary_high_w_cm2=2.0e3,
        frequencies_hz=safire_freqs,
    )
    assert np.all(safire.dc_fluorescence_rates > 0.0)
    assert float(safire.modulation_depths[0]) > float(safire.modulation_depths[-1])

    gate_windows = np.array(
        [[1.0e-6 + idx * 40.0e-6, 1.0e-6 + (idx + 1) * 40.0e-6] for idx in range(6)],
        dtype=np.float64,
    )
    cal_intensities = (200.0, 400.0, 600.0, 800.0)
    cal_rates = []
    for i_sec in cal_intensities:
        gate_res = qc.simulate_oadf_gate(
            parent_rates,
            gate_windows_s=gate_windows,
            prep_primary_intensity_w_cm2=2.0e4,
            secondary_intensity_w_cm2=i_sec,
        )
        assert gate_res.inferred_decay_lifetime_s is not None
        cal_rates.append(1.0 / gate_res.inferred_decay_lifetime_s)

    oadf_fit = qc.fit_oadf_intensity_series(
        cal_intensities,
        cal_rates,
        secondary_wavelength_nm=830.0,
    )
    assert oadf_fit.slope_cm2_per_j > 0.0
    assert oadf_fit.lifetime_s is not None
    assert oadf_fit.lifetime_s == pytest.approx(1.0 / parent_rates.k_t1_decay, rel=5e-3)

    holdout_gate = qc.simulate_oadf_gate(
        parent_rates,
        gate_windows_s=gate_windows,
        prep_primary_intensity_w_cm2=2.0e4,
        secondary_intensity_w_cm2=500.0,
    )
    assert holdout_gate.inferred_decay_lifetime_s is not None
    pred_holdout = oadf_fit.predict_rate_s_inv(500.0)
    assert pred_holdout == pytest.approx(1.0 / holdout_gate.inferred_decay_lifetime_s, rel=5e-3)

    # 6. Frozen protocol, withheld-intensity self-consistency, tamper checks, and BIC. The same
    # simulator supplies calibration and holdout, so this does not test predictive accuracy.
    # The entry name matches the PhotophysicalRates field, which the protocol checks.
    isc_entry = qc.rate_entry_from_isc_channels(
        "k_isc",
        isc_fwd,
        origin="assumed",
        uncertainty_bounds=(isc_low.total_rate_s_inv, isc_high.total_rate_s_inv),
        reference_note="Proxy vertical RI-TDA gaps and SOC with assumed bath, S from 0.5 to 1.5",
    )
    assert isc_entry.value == parent_rates.k_isc
    proto_entries = (
        isc_entry,
        *(
            qc.RateParameterEntry(
                name=name,
                value=getattr(parent_rates, name),
                unit=unit,
                origin="assumed",
                uncertainty_bounds=bounds,
                reference_note="Illustrative fixture value",
            )
            for name, unit, bounds in (
                ("k_r", "s^-1", (1.0e8, 3.0e8)),
                ("k_ic", "s^-1", (5.0e7, 2.0e8)),
                ("k_t1_decay", "s^-1", (1500.0, 2500.0)),
                ("k_tn_ic", "s^-1", (5.0e10, 2.0e11)),
                ("k_risc", "s^-1", (2.0e9, 1.6e10)),
                ("k_tn_to_s0", "s^-1", (0.0, 8.0e9)),
                ("sigma_s0_s1_cm2", "cm^2", (1.0e-16, 4.0e-16)),
                ("sigma_t1_tn_cm2", "cm^2", (2.0e-17, 1.0e-16)),
            )
        ),
    )
    proto_inputs = qc.ProtocolInputs.from_components(
        construct_id="mVenus_7PNN_chainA_synthetic",
        geometry_positions_bohr=chromophore.positions_bohr,
        atomic_numbers=tuple(int(z) for z in chromophore.atomic_numbers),
        embedding_shell=shell_wt,
        qm_charge=0,
        qm_spin=0,
        state_tracking=tracking_s,
        electronic_method="ri-tda-pbe0-d3bj",
        orbital_basis="sto-3g",
        aux_basis=qc.default_aux_basis("sto-3g", role="jkfit"),
        software_revision="synthetic-fixture",
        primary_wavelength_nm=515.0,
        secondary_wavelength_nm=830.0,
        oadf_gate_windows_s=gate_windows,
        calibration_secondary_intensities_w_cm2=cal_intensities,
        safire_frequencies_hz=safire_freqs,
        rates=parent_rates,
        rate_parameters=proto_entries,
        holdout_settings=qc.HoldoutSettings(
            holdout_secondary_intensity_w_cm2=500.0, prep_primary_intensity_w_cm2=2.0e4
        ),
        error_budgets={
            "oadf_holdout_rel_rate": 0.05,
            "stokes_shift_mev": 15.0,
            "safire_phase_rad": 0.15,
        },
    )
    frozen = qc.freeze_prediction_protocol(proto_inputs)
    assert qc.verify_protocol_integrity(frozen, proto_inputs).valid is True

    holdout_report = qc.evaluate_frozen_oadf_holdout(frozen, proto_inputs)
    assert holdout_report.integrity.valid is True
    assert holdout_report.passed_error_budget is True
    assert holdout_report.simulated_holdout_rel_error < 0.01

    # Changing a model rate without its provenance entry is rejected.
    for entry in proto_entries:
        with pytest.raises(ValueError, match=entry.name):
            replace(
                proto_inputs, rates=replace(parent_rates, **{entry.name: 2.0 * entry.value})
            )

    # The variant pocket has the same atom indices and net charge, so its MM field must differ.
    assert shell_mut.selected_indices == shell_wt.selected_indices
    variant_pocket = replace(
        proto_inputs, mm_field=shell_mut.field, mm_net_charge=shell_mut.net_charge
    )
    pocket_report = qc.verify_protocol_integrity(frozen, variant_pocket)
    assert pocket_report.valid is False
    assert pocket_report.changed_components == ("embedding",)

    # Single-ULP geometry tamper must fail closed before holdout evaluation.
    tampered_geom = proto_inputs.geometry_positions_bohr.copy()
    tampered_geom[1, 2] = float(np.nextafter(tampered_geom[1, 2], math.inf))
    tampered_inputs = replace(proto_inputs, geometry_positions_bohr=tampered_geom)
    tamper_report = qc.verify_protocol_integrity(frozen, tampered_inputs)
    assert tamper_report.valid is False
    assert tamper_report.changed_components == ("geometry",)
    with pytest.raises(qc.ProtocolInvalidatedError):
        qc.evaluate_frozen_oadf_holdout(frozen, tampered_inputs)

    variant_rates = replace(
        parent_rates,
        include_second_dark=True,
        k_s1_to_d=1.2e4,
        k_t1_to_d=250.0,
        k_d_decay=1.0 / 0.060,
        sigma_d_to_s0_cm2=4.0e-19,
        sigma_d_to_s1_cm2=1.0e-19,
    )
    hyp_4 = qc.MechanismHypothesis(
        name="single_triplet_T1",
        rates=parent_rates,
        n_free_parameters=4,
        requires_independent_structural_evidence=("triplet_transient_absorption_830nm",),
    )
    hyp_5 = qc.MechanismHypothesis(
        name="triplet_plus_dark_D",
        rates=variant_rates,
        n_free_parameters=9,
        requires_independent_structural_evidence=("pH_titration_and_cis_trans_ir_check",),
    )
    bic_parent = qc.compare_dark_state_mechanisms(
        [hyp_4, hyp_5],
        primary_intensity_w_cm2=2.0e4,
        safire_frequencies_hz=safire_freqs,
        observed_safire_depths=safire.modulation_depths,
        observed_safire_phases_rad=safire.phase_lags_rad,
        secondary_high_w_cm2=2.0e3,
        holdout_oadf_windows_s=gate_windows,
        holdout_secondary_w_cm2=500.0,
        observed_holdout_oadf_photons=holdout_gate.net_delayed_photons,
    )
    assert bic_parent.selected_mechanism == "single_triplet_T1"
    assert bic_parent.parsimony_rejected_five_state is True

    safire_mut = qc.simulate_safire_frequency_response(
        variant_rates,
        primary_intensity_w_cm2=2.0e4,
        secondary_high_w_cm2=2.0e3,
        frequencies_hz=safire_freqs,
    )
    oadf_mut = qc.simulate_oadf_gate(
        variant_rates,
        gate_windows_s=gate_windows,
        prep_primary_intensity_w_cm2=2.0e4,
        secondary_intensity_w_cm2=500.0,
    )
    bic_variant = qc.compare_dark_state_mechanisms(
        [hyp_4, hyp_5],
        primary_intensity_w_cm2=2.0e4,
        safire_frequencies_hz=safire_freqs,
        observed_safire_depths=safire_mut.modulation_depths,
        observed_safire_phases_rad=safire_mut.phase_lags_rad,
        secondary_high_w_cm2=2.0e3,
        holdout_oadf_windows_s=gate_windows,
        holdout_secondary_w_cm2=500.0,
        observed_holdout_oadf_photons=oadf_mut.net_delayed_photons,
    )
    assert bic_variant.selected_mechanism == "triplet_plus_dark_D"
    assert bic_variant.selected_include_second_dark is True
    assert len(bic_variant.unverified_structural_evidence) > 0

    # 7. Ensemble spectroscopy, Stokes shift 15 meV gate, and model_eval fallback gate. The
    # emission energies and panel predictions are typed offsets that exercise the interfaces.
    e_abs = float(tda_s_wt.excitation_energies_ev[bright_idx])
    f_abs = float(tda_s_wt.oscillator_strengths[bright_idx])
    assert f_abs > 1.0e-3
    e_em_primary = e_abs - 0.0593
    ground_ens = [
        qc.EnsembleFrameExcitation(
            frame_id=f"r{rep}_f{k}",
            replica_id=f"rep_{rep}",
            energies_ev=np.array([e_abs + 0.002 * (rep - 1) + 0.001 * k]),
            oscillator_strengths=np.array([f_abs]),
            weight=1.0,
            tracked_bright_root=0,
        )
        for rep in range(3)
        for k in range(2)
    ]
    emit_primary = [
        qc.EnsembleFrameExcitation(
            frame_id=f"r{rep}_f{k}",
            replica_id=f"rep_{rep}",
            energies_ev=np.array([e_em_primary + 0.001 * (rep - 1) + 0.001 * k]),
            oscillator_strengths=np.array([f_abs]),
            weight=1.0,
            tracked_bright_root=0,
        )
        for rep in range(3)
        for k in range(2)
    ]
    emit_within_budget = [
        replace(frame, energies_ev=frame.energies_ev - 0.008) for frame in emit_primary
    ]
    emit_over_budget = [
        replace(frame, energies_ev=frame.energies_ev - 0.022) for frame in emit_primary
    ]

    wl_grid = np.linspace(110.0, 180.0, 128, dtype=np.float64)
    batched_spec = qc.evaluate_batched_ensemble_spectrum(
        ground_ens, wl_grid, fwhm_ev=0.25, backend="cpu"
    )
    assert batched_spec.n_frames == len(ground_ens)
    assert float(np.max(batched_spec.cross_section_cm2)) > 0.0

    stokes_pass = qc.evaluate_ensemble_stokes_shift(
        ground_ens,
        emit_primary,
        alternative_emitting_ensemble=emit_within_budget,
        geometry_budget_mev=15.0,
        backend="cpu",
    )
    assert stokes_pass.passes_geometry_budget is True

    stokes_fail = qc.evaluate_ensemble_stokes_shift(
        ground_ens,
        emit_primary,
        alternative_emitting_ensemble=emit_over_budget,
        geometry_budget_mev=15.0,
        backend="cpu",
    )
    assert stokes_fail.passes_geometry_budget is False

    # Stretch only the C=O bond by 0.02 Angstrom so the bond-length alternation changes.
    frame_a = chromophore.positions_bohr * BOHR_TO_ANGSTROM
    frame_b = frame_a.copy()
    frame_b[1, 2] += 0.02
    mode_coords = np.stack([frame_a, frame_b], axis=0)
    mode_spec = qc.ChromophoreModeSpec(
        single_bond_pairs=((0, 2), (0, 3)),
        double_bond_pairs=((0, 1),),
        torsion_quadruplets=((2, 0, 1, 3),),
        hbond_donor_acceptor_pairs=((1, 2),),
    )
    mode_summary = qc.measure_chromophore_modes(mode_coords, mode_spec)
    assert mode_summary.n_frames == 2
    assert float(np.diff(mode_summary.bla_angstrom)[0]) == pytest.approx(-0.02, abs=1e-12)
    assert mode_summary.std_bla_angstrom == pytest.approx(0.01, abs=1e-12)

    # Candidate model fallback and paired shift evaluation via model_eval.
    omni_spec = qc.CANONICAL_CANDIDATE_SPECS["omni_p3x"]
    fallback_embedded = qc.evaluate_quantum_fallback(
        omni_spec,
        observable="singlet_excitation",
        charge=-1,
        multiplicity=1,
        has_point_charges=True,
        predicted_state_energies_ev=[float(tda_s_wt.excitation_energies_ev[0]), e_abs],
        target_root_index=0,
    )
    assert fallback_embedded.use_quantum_fallback is True
    assert "electrostatic_embedding_unsupported" in fallback_embedded.reasons

    native_spec = qc.CANONICAL_CANDIDATE_SPECS["native_ri_qc"]
    e_s1_wt = float(tda_s_wt.excitation_energies_ev[0])
    e_s1_mut = float(tda_s_mut.excitation_energies_ev[0])
    refs = (
        qc.PanelGeometryCase(
            case_id="cal_wt",
            split="calibration",
            variant_group="parent_7pnn",
            pair_id="pair_cal",
            charge=-1,
            multiplicity=1,
            has_point_charges=True,
            ref_excitation_energies_ev=np.array([e_s1_wt, e_abs]),
            ref_oscillator_strengths=np.array([0.001, f_abs]),
        ),
        qc.PanelGeometryCase(
            case_id="cal_mut",
            split="calibration",
            variant_group="variant_h148s",
            pair_id="pair_cal",
            charge=-1,
            multiplicity=1,
            has_point_charges=True,
            ref_excitation_energies_ev=np.array([e_s1_mut, e_abs - 0.04]),
            ref_oscillator_strengths=np.array([0.001, f_abs]),
        ),
        qc.PanelGeometryCase(
            case_id="hold_wt",
            split="holdout",
            variant_group="parent_7pnn",
            pair_id="pair_hold",
            charge=-1,
            multiplicity=1,
            has_point_charges=True,
            ref_excitation_energies_ev=np.array([e_s1_wt + 0.005, e_abs + 0.005]),
            ref_oscillator_strengths=np.array([0.001, f_abs]),
        ),
        qc.PanelGeometryCase(
            case_id="hold_mut",
            split="holdout",
            variant_group="variant_h148s",
            pair_id="pair_hold",
            charge=-1,
            multiplicity=1,
            has_point_charges=True,
            ref_excitation_energies_ev=np.array([e_s1_mut + 0.005, e_abs - 0.035]),
            ref_oscillator_strengths=np.array([0.001, f_abs]),
        ),
    )
    preds = (
        qc.PanelPrediction(
            case_id="cal_wt",
            pred_excitation_energies_ev=np.array([e_s1_wt + 0.002, e_abs + 0.002]),
            pred_oscillator_strengths=np.array([0.001, f_abs]),
            state_overlap_matrix=np.eye(2),
        ),
        qc.PanelPrediction(
            case_id="cal_mut",
            pred_excitation_energies_ev=np.array([e_s1_mut + 0.004, e_abs - 0.038]),
            pred_oscillator_strengths=np.array([0.001, f_abs]),
            state_overlap_matrix=np.eye(2),
        ),
        qc.PanelPrediction(
            case_id="hold_wt",
            pred_excitation_energies_ev=np.array([e_s1_wt + 0.007, e_abs + 0.006]),
            pred_oscillator_strengths=np.array([0.001, f_abs]),
            state_overlap_matrix=np.eye(2),
        ),
        qc.PanelPrediction(
            case_id="hold_mut",
            pred_excitation_energies_ev=np.array([e_s1_mut + 0.009, e_abs - 0.033]),
            pred_oscillator_strengths=np.array([0.001, f_abs]),
            state_overlap_matrix=np.eye(2),
        ),
    )
    panel_eval = qc.evaluate_candidate_panel(
        native_spec,
        refs,
        preds,
        observable="singlet_excitation",
        paired_shift_budget_mev=15.0,
    )
    assert panel_eval.calibration is not None
    assert panel_eval.holdout is not None
    assert panel_eval.calibration.paired_shifts[0].within_budget is True
    assert panel_eval.holdout.paired_shifts[0].within_budget is True
