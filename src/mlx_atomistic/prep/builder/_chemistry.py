"""Canonical chemical tables, residue templates, and internal-coordinate geometry."""

from __future__ import annotations

import math

import numpy as np

# Ordered periodic table symbols indexed by atomic number (index 0 is placeholder).
_PERIODIC_SYMBOLS: tuple[str, ...] = (
    "",
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
    "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt",
    "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)

Z_TO_SYMBOL: dict[int, str] = {
    z: sym for z, sym in enumerate(_PERIODIC_SYMBOLS) if z > 0
}
SYMBOL_TO_Z: dict[str, int] = {sym.upper(): z for z, sym in Z_TO_SYMBOL.items()}

# Standard atomic weights in Dalton for common biological and small-molecule elements.
ATOMIC_MASSES: dict[str, float] = {
    "H": 1.008, "He": 4.0026, "Li": 6.94, "Be": 9.0122, "B": 10.81,
    "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998, "Ne": 20.180,
    "Na": 22.990, "Mg": 24.305, "Al": 26.982, "Si": 28.085, "P": 30.974,
    "S": 32.06, "Cl": 35.45, "Ar": 39.948, "K": 39.098, "Ca": 40.078,
    "V": 50.942, "Cr": 51.996, "Mn": 54.938, "Fe": 55.845, "Co": 58.933,
    "Ni": 58.693, "Cu": 63.546, "Zn": 65.38, "Se": 78.971, "Br": 79.904,
    "Rb": 85.468, "Sr": 87.62, "Mo": 95.95, "Ag": 107.87, "Cd": 112.41,
    "Sn": 118.71, "I": 126.90, "Cs": 132.91, "Ba": 137.33, "W": 183.84,
    "Pt": 195.08, "Au": 196.97, "Hg": 200.59, "Pb": 207.2, "U": 238.03,
}

# Single-bond covalent radii in Angstrom (Cordero et al. 2008).
COVALENT_RADII: dict[str, float] = {
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84,
    "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "Ne": 0.58,
    "Na": 1.66, "Mg": 1.41, "Al": 1.21, "Si": 1.11, "P": 1.07,
    "S": 1.05, "Cl": 1.02, "K": 2.03, "Ca": 1.76, "Fe": 1.32,
    "Co": 1.26, "Ni": 1.24, "Cu": 1.32, "Zn": 1.22, "Se": 1.20,
    "Br": 1.20, "I": 1.39,
}

CANONICAL_AMINO_ACIDS: frozenset[str] = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
})

VARIANT_TO_CANONICAL: dict[str, str] = {
    "HID": "HIS", "HIE": "HIS", "HIP": "HIS", "HSD": "HIS", "HSE": "HIS", "HSP": "HIS",
    "ASH": "ASP", "ASPP": "ASP",
    "GLH": "GLU", "GLUP": "GLU",
    "LYN": "LYS", "LSN": "LYS",
    "CYX": "CYS", "CYM": "CYS", "CYT": "CYS",
    "ARN": "ARG",
    "HYP": "PRO",
}

CAP_RESIDUES: frozenset[str] = frozenset({"ACE", "NME", "NHE"})

WATER_RESIDUES: frozenset[str] = frozenset({"HOH", "WAT", "TIP3", "TP3", "SOL", "T3P"})

ION_RESIDUES: frozenset[str] = frozenset({
    "NA", "CL", "K", "MG", "CA", "ZN", "LI", "RB", "CS", "F", "BR", "I", "IOD",
    "SOD", "CLA", "POT", "FE", "FE2", "MN", "CU", "CO", "NI", "CD", "BA", "SR",
    "AL", "HG", "PB", "AG", "CR", "PT", "YB2",
})

ION_FORMAL_CHARGES: dict[str, float] = {
    "NA": 1.0, "SOD": 1.0, "K": 1.0, "POT": 1.0, "LI": 1.0, "RB": 1.0, "CS": 1.0,
    "CL": -1.0, "CLA": -1.0, "F": -1.0, "BR": -1.0, "I": -1.0, "IOD": -1.0,
    "MG": 2.0, "CA": 2.0, "ZN": 2.0, "FE2": 2.0, "MN": 2.0, "CU": 2.0,
    "CO": 2.0, "NI": 2.0, "CD": 2.0, "BA": 2.0, "SR": 2.0, "FE": 3.0, "AL": 3.0,
}

RESIDUE_FORMAL_CHARGES: dict[str, float] = {
    "ALA": 0.0, "ARG": 1.0, "ARN": 0.0, "ASH": 0.0, "ASPP": 0.0, "ASN": 0.0, "ASP": -1.0,
    "CYM": -1.0, "CYT": -1.0, "CYS": 0.0, "CYX": 0.0, "GLH": 0.0, "GLUP": 0.0, "GLN": 0.0,
    "GLU": -1.0, "GLY": 0.0, "HID": 0.0, "HIE": 0.0, "HIP": 1.0, "HIS": 0.0, "HSD": 0.0,
    "HSE": 0.0, "HSP": 1.0, "HYP": 0.0, "ILE": 0.0, "LEU": 0.0, "LYN": 0.0, "LSN": 0.0,
    "LYS": 1.0, "MET": 0.0, "PHE": 0.0, "PRO": 0.0, "SER": 0.0, "THR": 0.0, "TRP": 0.0,
    "TYR": 0.0, "VAL": 0.0, "ACE": 0.0, "NME": 0.0, "NHE": 0.0, "HOH": 0.0, "WAT": 0.0,
    "TIP3": 0.0,
    **ION_FORMAL_CHARGES,
}

# Standard water geometry (TIP3P) in Angstrom and radians.
TIP3P_OH_DISTANCE_A = 0.9572
TIP3P_HOH_ANGLE_RAD = 1.82421813418
TIP3P_HH_DISTANCE_A = float(
    2.0 * TIP3P_OH_DISTANCE_A * math.sin(0.5 * TIP3P_HOH_ANGLE_RAD)
)

# Canonical heavy-atom bonds for each standard amino acid and cap residue.
HEAVY_BONDS_BY_RESIDUE: dict[str, tuple[tuple[str, str], ...]] = {
    "GLY": (("N", "CA"), ("CA", "C"), ("C", "O")),
    "ALA": (("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB")),
    "VAL": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG1"), ("CB", "CG2"),
    ),
    "LEU": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "CD1"), ("CG", "CD2"),
    ),
    "ILE": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG1"), ("CB", "CG2"), ("CG1", "CD1"),
    ),
    "SER": (("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"), ("CB", "OG")),
    "THR": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "OG1"), ("CB", "CG2"),
    ),
    "CYS": (("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"), ("CB", "SG")),
    "MET": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "SD"), ("SD", "CE"),
    ),
    "PRO": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "CD"), ("CD", "N"),
    ),
    "ASP": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "OD1"), ("CG", "OD2"),
    ),
    "ASN": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "OD1"), ("CG", "ND2"),
    ),
    "GLU": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "CD"), ("CD", "OE1"), ("CD", "OE2"),
    ),
    "GLN": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "CD"), ("CD", "OE1"), ("CD", "NE2"),
    ),
    "LYS": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "CD"), ("CD", "CE"), ("CE", "NZ"),
    ),
    "ARG": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "CD"), ("CD", "NE"), ("NE", "CZ"),
        ("CZ", "NH1"), ("CZ", "NH2"),
    ),
    "HIS": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "ND1"), ("ND1", "CE1"), ("CE1", "NE2"),
        ("NE2", "CD2"), ("CD2", "CG"),
    ),
    "PHE": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "CD1"), ("CD1", "CE1"), ("CE1", "CZ"),
        ("CZ", "CE2"), ("CE2", "CD2"), ("CD2", "CG"),
    ),
    "TYR": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "CD1"), ("CD1", "CE1"), ("CE1", "CZ"),
        ("CZ", "CE2"), ("CE2", "CD2"), ("CD2", "CG"), ("CZ", "OH"),
    ),
    "TRP": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "CD1"), ("CD1", "NE1"), ("NE1", "CE2"),
        ("CE2", "CD2"), ("CD2", "CG"), ("CE2", "CZ2"), ("CZ2", "CH2"),
        ("CH2", "CZ3"), ("CZ3", "CE3"), ("CE3", "CD2"),
    ),
    "ACE": (("CH3", "C"), ("C", "O")),
    "NME": (("N", "CH3"),),
    "NHE": (),
}

# Canonical heavy atom order per amino acid.
CANONICAL_HEAVY_ATOMS: dict[str, tuple[str, ...]] = {
    "GLY": ("N", "CA", "C", "O"),
    "ALA": ("N", "CA", "C", "O", "CB"),
    "VAL": ("N", "CA", "C", "O", "CB", "CG1", "CG2"),
    "LEU": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"),
    "ILE": ("N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"),
    "SER": ("N", "CA", "C", "O", "CB", "OG"),
    "THR": ("N", "CA", "C", "O", "CB", "OG1", "CG2"),
    "CYS": ("N", "CA", "C", "O", "CB", "SG"),
    "MET": ("N", "CA", "C", "O", "CB", "CG", "SD", "CE"),
    "PRO": ("N", "CA", "C", "O", "CB", "CG", "CD"),
    "ASP": ("N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"),
    "ASN": ("N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"),
    "GLU": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"),
    "GLN": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"),
    "LYS": ("N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"),
    "ARG": ("N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"),
    "HIS": ("N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"),
    "PHE": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "TYR": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"),
    "TRP": (
        "N", "CA", "C", "O", "CB", "CG", "CD1", "CD2",
        "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2",
    ),
    "ACE": ("CH3", "C", "O"),
    "NME": ("N", "CH3"),
}

# Internal coordinate definitions for deterministic heavy-atom reconstruction.
# Each entry maps atom_name -> (element, p1, p2, p3, bond_len_A, angle_deg, dihedral_deg)
# where placement computes D from (p1, p2, p3) with bond p3-D, angle p2-p3-D, dihedral p1-p2-p3-D.
# The sign of the step between two branches on one center sets its handedness. The second
# branch of ILE and THR lies 120 degrees below the first one, and that of VAL and LEU above it.
_CB_SPEC = ("C", "C", "N", "CA", 1.530, 110.5, -122.5)

HEAVY_INTERNAL_COORDS: dict[
    str,
    tuple[tuple[str, str, str, str, str, float, float, float], ...],
] = {
    "GLY": (),
    "ALA": (("CB", *_CB_SPEC),),
    "VAL": (
        ("CB", *_CB_SPEC),
        ("CG1", "C", "N", "CA", "CB", 1.526, 110.5, 180.0),
        ("CG2", "C", "N", "CA", "CB", 1.526, 110.5, -60.0),
    ),
    "LEU": (
        ("CB", *_CB_SPEC),
        ("CG", "C", "N", "CA", "CB", 1.530, 116.3, -65.0),
        ("CD1", "C", "CA", "CB", "CG", 1.524, 110.7, 175.0),
        ("CD2", "C", "CA", "CB", "CG", 1.524, 110.7, -65.0),
    ),
    "ILE": (
        ("CB", *_CB_SPEC),
        ("CG1", "C", "N", "CA", "CB", 1.530, 110.4, -60.0),
        ("CG2", "C", "N", "CA", "CB", 1.526, 110.5, 180.0),
        ("CD1", "C", "CA", "CB", "CG1", 1.518, 113.8, 170.0),
    ),
    "SER": (
        ("CB", *_CB_SPEC),
        ("OG", "O", "N", "CA", "CB", 1.417, 110.8, 65.0),
    ),
    "THR": (
        ("CB", *_CB_SPEC),
        ("OG1", "O", "N", "CA", "CB", 1.433, 109.6, 60.0),
        ("CG2", "C", "N", "CA", "CB", 1.521, 110.5, -60.0),
    ),
    "CYS": (
        ("CB", *_CB_SPEC),
        ("SG", "S", "N", "CA", "CB", 1.808, 114.4, -65.0),
    ),
    "MET": (
        ("CB", *_CB_SPEC),
        ("CG", "C", "N", "CA", "CB", 1.520, 113.7, -65.0),
        ("SD", "S", "CA", "CB", "CG", 1.803, 112.7, 180.0),
        ("CE", "C", "CB", "CG", "SD", 1.791, 100.9, 180.0),
    ),
    "PRO": (
        ("CB", "C", "C", "N", "CA", 1.530, 103.5, -118.0),
        ("CG", "C", "N", "CA", "CB", 1.495, 104.2, 28.0),
        ("CD", "C", "CA", "CB", "CG", 1.503, 105.0, -34.0),
    ),
    "ASP": (
        ("CB", *_CB_SPEC),
        ("CG", "C", "N", "CA", "CB", 1.516, 112.6, -65.0),
        ("OD1", "O", "CA", "CB", "CG", 1.249, 118.4, 0.0),
        ("OD2", "O", "CA", "CB", "CG", 1.249, 118.4, 180.0),
    ),
    "ASN": (
        ("CB", *_CB_SPEC),
        ("CG", "C", "N", "CA", "CB", 1.516, 112.6, -65.0),
        ("OD1", "O", "CA", "CB", "CG", 1.231, 120.8, 0.0),
        ("ND2", "N", "CA", "CB", "CG", 1.328, 116.4, 180.0),
    ),
    "GLU": (
        ("CB", *_CB_SPEC),
        ("CG", "C", "N", "CA", "CB", 1.520, 114.1, -65.0),
        ("CD", "C", "CA", "CB", "CG", 1.516, 112.6, 180.0),
        ("OE1", "O", "CB", "CG", "CD", 1.249, 118.4, 0.0),
        ("OE2", "O", "CB", "CG", "CD", 1.249, 118.4, 180.0),
    ),
    "GLN": (
        ("CB", *_CB_SPEC),
        ("CG", "C", "N", "CA", "CB", 1.520, 114.1, -65.0),
        ("CD", "C", "CA", "CB", "CG", 1.516, 112.6, 180.0),
        ("OE1", "O", "CB", "CG", "CD", 1.231, 120.8, 0.0),
        ("NE2", "N", "CB", "CG", "CD", 1.328, 116.4, 180.0),
    ),
    "LYS": (
        ("CB", *_CB_SPEC),
        ("CG", "C", "N", "CA", "CB", 1.521, 113.8, -65.0),
        ("CD", "C", "CA", "CB", "CG", 1.520, 111.8, 180.0),
        ("CE", "C", "CB", "CG", "CD", 1.519, 111.7, 180.0),
        ("NZ", "N", "CG", "CD", "CE", 1.489, 111.9, 180.0),
    ),
    "ARG": (
        ("CB", *_CB_SPEC),
        ("CG", "C", "N", "CA", "CB", 1.520, 114.1, -65.0),
        ("CD", "C", "CA", "CB", "CG", 1.520, 111.5, 180.0),
        ("NE", "N", "CB", "CG", "CD", 1.460, 112.0, 180.0),
        ("CZ", "C", "CG", "CD", "NE", 1.329, 124.2, 180.0),
        ("NH1", "N", "CD", "NE", "CZ", 1.326, 120.3, 0.0),
        ("NH2", "N", "CD", "NE", "CZ", 1.326, 120.3, 180.0),
    ),
    "HIS": (
        ("CB", *_CB_SPEC),
        ("CG", "C", "N", "CA", "CB", 1.497, 113.8, -65.0),
        ("ND1", "N", "CA", "CB", "CG", 1.378, 122.7, -75.0),
        ("CD2", "C", "CA", "CB", "CG", 1.354, 131.2, 105.0),
        ("CE1", "C", "CB", "CG", "ND1", 1.320, 109.2, 180.0),
        ("NE2", "N", "CB", "CG", "CD2", 1.374, 107.2, 180.0),
    ),
    "PHE": (
        ("CB", *_CB_SPEC),
        ("CG", "C", "N", "CA", "CB", 1.502, 113.8, -65.0),
        ("CD1", "C", "CA", "CB", "CG", 1.384, 120.7, 90.0),
        ("CD2", "C", "CA", "CB", "CG", 1.384, 120.7, -90.0),
        ("CE1", "C", "CB", "CG", "CD1", 1.382, 120.7, 180.0),
        ("CE2", "C", "CB", "CG", "CD2", 1.382, 120.7, 180.0),
        ("CZ", "C", "CG", "CD1", "CE1", 1.382, 120.0, 0.0),
    ),
    "TYR": (
        ("CB", *_CB_SPEC),
        ("CG", "C", "N", "CA", "CB", 1.512, 113.9, -65.0),
        ("CD1", "C", "CA", "CB", "CG", 1.387, 120.8, 90.0),
        ("CD2", "C", "CA", "CB", "CG", 1.387, 120.8, -90.0),
        ("CE1", "C", "CB", "CG", "CD1", 1.382, 121.2, 180.0),
        ("CE2", "C", "CB", "CG", "CD2", 1.382, 121.2, 180.0),
        ("CZ", "C", "CG", "CD1", "CE1", 1.378, 119.6, 0.0),
        ("OH", "O", "CD1", "CE1", "CZ", 1.376, 119.9, 180.0),
    ),
    "TRP": (
        ("CB", *_CB_SPEC),
        ("CG", "C", "N", "CA", "CB", 1.498, 113.6, -65.0),
        ("CD1", "C", "CA", "CB", "CG", 1.365, 126.9, 90.0),
        ("CD2", "C", "CA", "CB", "CG", 1.433, 126.8, -90.0),
        ("NE1", "N", "CB", "CG", "CD1", 1.374, 110.2, 180.0),
        ("CE2", "C", "CB", "CG", "CD2", 1.409, 107.2, 180.0),
        ("CE3", "C", "CB", "CG", "CD2", 1.398, 133.9, 0.0),
        ("CZ2", "C", "CG", "CD2", "CE2", 1.394, 122.4, 180.0),
        ("CZ3", "C", "CG", "CD2", "CE3", 1.382, 118.8, 180.0),
        ("CH2", "C", "CD2", "CE2", "CZ2", 1.368, 117.5, 0.0),
    ),
}

# Hydrogen placement templates per residue name (internal, excluding backbone N-H).
# Tuple fields: (parent_atom, (h_names...), bond_length_A, geom_kind)
# geom_kind values:
#   "sp3_1": single tetrahedral H on 3-bonded atom
#   "sp3_2": two tetrahedral H on 2-bonded atom
#   "sp3_3": three tetrahedral H on 1-bonded atom (rotatable)
#   "sp2_1": single planar H on 2-bonded atom
#   "sp2_2": two planar H on 1-bonded atom
#   "rot_1": single rotatable H (hydroxyl, thiol, protonated carboxylate)
#   "sp3_2_rot": two tetrahedral H on 1-bonded atom (neutral Lys NZ)
HydrogenGroup = tuple[str, tuple[str, ...], float, str]

SIDECHAIN_HYDROGENS: dict[str, tuple[HydrogenGroup, ...]] = {
    "GLY": (("CA", ("HA2", "HA3"), 1.090, "sp3_2"),),
    "ALA": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB1", "HB2", "HB3"), 1.090, "sp3_3"),
    ),
    "VAL": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB",), 1.090, "sp3_1"),
        ("CG1", ("HG11", "HG12", "HG13"), 1.090, "sp3_3"),
        ("CG2", ("HG21", "HG22", "HG23"), 1.090, "sp3_3"),
    ),
    "LEU": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
        ("CG", ("HG",), 1.090, "sp3_1"),
        ("CD1", ("HD11", "HD12", "HD13"), 1.090, "sp3_3"),
        ("CD2", ("HD21", "HD22", "HD23"), 1.090, "sp3_3"),
    ),
    "ILE": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB",), 1.090, "sp3_1"),
        ("CG2", ("HG21", "HG22", "HG23"), 1.090, "sp3_3"),
        ("CG1", ("HG12", "HG13"), 1.090, "sp3_2"),
        ("CD1", ("HD11", "HD12", "HD13"), 1.090, "sp3_3"),
    ),
    "SER": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
        ("OG", ("HG",), 0.960, "rot_1"),
    ),
    "THR": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB",), 1.090, "sp3_1"),
        ("CG2", ("HG21", "HG22", "HG23"), 1.090, "sp3_3"),
        ("OG1", ("HG1",), 0.960, "rot_1"),
    ),
    "CYS": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
        ("SG", ("HG",), 1.336, "rot_1"),
    ),
    "CYX": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
    ),
    "CYM": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
    ),
    "MET": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
        ("CG", ("HG2", "HG3"), 1.090, "sp3_2"),
        ("CE", ("HE1", "HE2", "HE3"), 1.090, "sp3_3"),
    ),
    "PRO": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
        ("CG", ("HG2", "HG3"), 1.090, "sp3_2"),
        ("CD", ("HD2", "HD3"), 1.090, "sp3_2"),
    ),
    "ASP": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
    ),
    "ASH": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
        ("OD2", ("HD2",), 0.960, "rot_1"),
    ),
    "ASN": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
        ("ND2", ("HD21", "HD22"), 1.010, "sp2_2"),
    ),
    "GLU": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
        ("CG", ("HG2", "HG3"), 1.090, "sp3_2"),
    ),
    "GLH": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
        ("CG", ("HG2", "HG3"), 1.090, "sp3_2"),
        ("OE2", ("HE2",), 0.960, "rot_1"),
    ),
    "GLN": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
        ("CG", ("HG2", "HG3"), 1.090, "sp3_2"),
        ("NE2", ("HE21", "HE22"), 1.010, "sp2_2"),
    ),
    "LYS": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
        ("CG", ("HG2", "HG3"), 1.090, "sp3_2"),
        ("CD", ("HD2", "HD3"), 1.090, "sp3_2"),
        ("CE", ("HE2", "HE3"), 1.090, "sp3_2"),
        ("NZ", ("HZ1", "HZ2", "HZ3"), 1.010, "sp3_3"),
    ),
    "LYN": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
        ("CG", ("HG2", "HG3"), 1.090, "sp3_2"),
        ("CD", ("HD2", "HD3"), 1.090, "sp3_2"),
        ("CE", ("HE2", "HE3"), 1.090, "sp3_2"),
        ("NZ", ("HZ2", "HZ3"), 1.010, "sp3_2_rot"),
    ),
    "ARG": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
        ("CG", ("HG2", "HG3"), 1.090, "sp3_2"),
        ("CD", ("HD2", "HD3"), 1.090, "sp3_2"),
        ("NE", ("HE",), 1.010, "sp2_1"),
        ("NH1", ("HH11", "HH12"), 1.010, "sp2_2"),
        ("NH2", ("HH21", "HH22"), 1.010, "sp2_2"),
    ),
    "ARN": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
        ("CG", ("HG2", "HG3"), 1.090, "sp3_2"),
        ("CD", ("HD2", "HD3"), 1.090, "sp3_2"),
        ("NE", ("HE",), 1.010, "sp2_1"),
        ("NH1", ("HH11", "HH12"), 1.010, "sp2_2"),
        ("NH2", ("HH21",), 1.010, "rot_1"),
    ),
    "HID": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
        ("ND1", ("HD1",), 1.010, "sp2_1"),
        ("CE1", ("HE1",), 1.080, "sp2_1"),
        ("CD2", ("HD2",), 1.080, "sp2_1"),
    ),
    "HIE": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
        ("CE1", ("HE1",), 1.080, "sp2_1"),
        ("NE2", ("HE2",), 1.010, "sp2_1"),
        ("CD2", ("HD2",), 1.080, "sp2_1"),
    ),
    "HIP": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
        ("ND1", ("HD1",), 1.010, "sp2_1"),
        ("CE1", ("HE1",), 1.080, "sp2_1"),
        ("NE2", ("HE2",), 1.010, "sp2_1"),
        ("CD2", ("HD2",), 1.080, "sp2_1"),
    ),
    "PHE": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
        ("CD1", ("HD1",), 1.080, "sp2_1"),
        ("CE1", ("HE1",), 1.080, "sp2_1"),
        ("CZ", ("HZ",), 1.080, "sp2_1"),
        ("CE2", ("HE2",), 1.080, "sp2_1"),
        ("CD2", ("HD2",), 1.080, "sp2_1"),
    ),
    "TYR": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
        ("CD1", ("HD1",), 1.080, "sp2_1"),
        ("CE1", ("HE1",), 1.080, "sp2_1"),
        ("OH", ("HH",), 0.960, "rot_1"),
        ("CE2", ("HE2",), 1.080, "sp2_1"),
        ("CD2", ("HD2",), 1.080, "sp2_1"),
    ),
    "TRP": (
        ("CA", ("HA",), 1.090, "sp3_1"),
        ("CB", ("HB2", "HB3"), 1.090, "sp3_2"),
        ("CD1", ("HD1",), 1.080, "sp2_1"),
        ("NE1", ("HE1",), 1.010, "sp2_1"),
        ("CZ2", ("HZ2",), 1.080, "sp2_1"),
        ("CH2", ("HH2",), 1.080, "sp2_1"),
        ("CZ3", ("HZ3",), 1.080, "sp2_1"),
        ("CE3", ("HE3",), 1.080, "sp2_1"),
    ),
    "ACE": (("CH3", ("HH31", "HH32", "HH33"), 1.090, "sp3_3"),),
    "NME": (("CH3", ("HH31", "HH32", "HH33"), 1.090, "sp3_3"),),
}


def canonical_amino_acid(resname: str) -> str | None:
    """Return the canonical 3-letter amino acid name, or None if non-canonical."""

    upper = resname.strip().upper()
    if upper in CANONICAL_AMINO_ACIDS:
        return upper
    if upper in VARIANT_TO_CANONICAL:
        return VARIANT_TO_CANONICAL[upper]
    if len(upper) == 4 and upper[0] in {"N", "C"}:
        stem = upper[1:]
        if stem in CANONICAL_AMINO_ACIDS:
            return stem
        if stem in VARIANT_TO_CANONICAL:
            return VARIANT_TO_CANONICAL[stem]
    return None


def is_protein_residue(resname: str) -> bool:
    """Return True if a residue name is a standard amino acid, variant, or cap."""

    upper = resname.strip().upper()
    return upper in CAP_RESIDUES or canonical_amino_acid(upper) is not None


def is_water_residue(resname: str) -> bool:
    """Return True if a residue name denotes water."""

    return resname.strip().upper() in WATER_RESIDUES


def is_ion_residue(resname: str) -> bool:
    """Return True if a residue name denotes a monoatomic ion."""

    return resname.strip().upper() in ION_RESIDUES


def normalize_element(raw_element: str, atom_name: str = "", resname: str = "") -> str:
    """Infer a canonical chemical element symbol from PDB/mmCIF fields."""

    cleaned = raw_element.strip()
    if cleaned:
        letters = "".join(ch for ch in cleaned if ch.isalpha())
        if letters:
            upper = letters.upper()
            if upper == "D":
                return "H"
            if upper in SYMBOL_TO_Z:
                return Z_TO_SYMBOL[SYMBOL_TO_Z[upper]]
            if len(upper) > 1 and upper[0] in SYMBOL_TO_Z:
                return Z_TO_SYMBOL[SYMBOL_TO_Z[upper[0]]]

    res_upper = resname.strip().upper()
    name_upper = atom_name.strip().upper()
    if not name_upper:
        return "C"

    # Strip leading digits such as 1HB, 2HD1.
    stripped = name_upper.lstrip("0123456789") or name_upper
    if res_upper in ION_RESIDUES:
        ion_map = {
            "SOD": "Na", "NA": "Na", "CLA": "Cl", "CL": "Cl", "POT": "K", "K": "K",
            "IOD": "I", "FE2": "Fe", "YB2": "Yb", "MG": "Mg", "CA": "Ca", "ZN": "Zn",
        }
        if res_upper in ion_map:
            return ion_map[res_upper]
        if stripped[:2] in SYMBOL_TO_Z:
            return Z_TO_SYMBOL[SYMBOL_TO_Z[stripped[:2]]]

    if is_protein_residue(res_upper) or res_upper in WATER_RESIDUES:
        if stripped.startswith("SE") and res_upper == "MSE":
            return "Se"
        first = stripped[0]
        if first in {"H", "C", "N", "O", "S", "P"}:
            return first

    # Generic heterogen fallback: prefer 2-letter halogens and metals when exact.
    if len(stripped) >= 2 and stripped[:2] in {
        "CL", "BR", "SI", "FE", "MG", "ZN", "NA", "CA", "SE"
    }:
        return Z_TO_SYMBOL[SYMBOL_TO_Z[stripped[:2]]]
    if stripped in SYMBOL_TO_Z:
        return Z_TO_SYMBOL[SYMBOL_TO_Z[stripped]]
    if stripped[0] in SYMBOL_TO_Z:
        return Z_TO_SYMBOL[SYMBOL_TO_Z[stripped[0]]]
    return "C"


def atomic_number_from_symbol(symbol: str) -> int:
    """Return the atomic number for an element symbol."""

    upper = symbol.strip().upper()
    if upper not in SYMBOL_TO_Z:
        msg = f"unsupported element symbol: {symbol!r}"
        raise ValueError(msg)
    return SYMBOL_TO_Z[upper]


def atomic_mass_from_symbol(symbol: str) -> float:
    """Return a standard atomic mass in Dalton for an element symbol."""

    norm = normalize_element(symbol)
    if norm in ATOMIC_MASSES:
        return ATOMIC_MASSES[norm]
    return float(2 * atomic_number_from_symbol(norm))


def covalent_radius_from_symbol(symbol: str) -> float:
    """Return a single-bond covalent radius in Angstrom."""

    norm = normalize_element(symbol)
    return COVALENT_RADII.get(norm, 1.50)


def orthonormal_frame(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a right-handed orthonormal frame (u, v, w) with w aligned to axis."""

    vec = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    w = np.array([0.0, 0.0, 1.0], dtype=np.float64) if norm < 1e-12 else vec / norm
    ref = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(w[0]) < 0.9
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    u = np.cross(w, ref)
    u /= np.linalg.norm(u)
    v = np.cross(w, u)
    return u, v, w


def nerf_place(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    bond_length: float,
    bond_angle_deg: float,
    dihedral_deg: float,
) -> np.ndarray:
    """Place atom D using the Natural Extension Reference Frame (NeRF).

    Places D at distance ``bond_length`` from ``c``, with bond angle ``b-c-D``
    equal to ``bond_angle_deg`` and dihedral ``a-b-c-D`` equal to
    ``dihedral_deg``.
    """

    pa = np.asarray(a, dtype=np.float64)
    pb = np.asarray(b, dtype=np.float64)
    pc = np.asarray(c, dtype=np.float64)

    bc = pc - pb
    bc_norm = float(np.linalg.norm(bc))
    bc_unit = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if bc_norm < 1e-12
        else bc / bc_norm
    )

    ab = pb - pa
    normal = np.cross(ab, bc_unit)
    n_norm = float(np.linalg.norm(normal))
    if n_norm < 1e-10:
        u, v, _ = orthonormal_frame(bc_unit)
        normal_unit = u
        in_plane = v
    else:
        normal_unit = normal / n_norm
        in_plane = np.cross(normal_unit, bc_unit)

    theta = math.radians(bond_angle_deg)
    phi = math.radians(dihedral_deg)
    local_x = -bond_length * math.cos(theta)
    local_y = bond_length * math.sin(theta) * math.cos(phi)
    local_z = bond_length * math.sin(theta) * math.sin(phi)
    return pc + local_x * bc_unit + local_y * in_plane + local_z * normal_unit


def dihedral_iupac_deg(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
) -> float:
    """Compute the IUPAC signed dihedral angle in degrees on [-180, 180)."""

    delta_ab = p1 - p0
    delta_bc = p1 - p2
    delta_cd = p3 - p2
    cross_1 = np.cross(delta_ab, delta_bc)
    cross_2 = np.cross(delta_bc, delta_cd)
    bc_norm = float(np.linalg.norm(delta_bc))
    sine = bc_norm * float(np.dot(delta_ab, cross_2))
    cosine = float(np.dot(cross_1, cross_2))
    return math.degrees(math.atan2(-sine, cosine))
