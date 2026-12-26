"""Grimme DFT-D3(BJ) two-body dispersion energy, analytical gradients, and ForceTerm.

Implements self-contained float64 Becke-Johnson rational-damped DFT-D3(BJ)
dispersion (Grimme, Antony, Ehrlich, Krieg, J. Chem. Phys. 2010, 132, 154104
and Grimme, Ehrlich, Goerigk, J. Comput. Chem. 2011, 32, 1456) for elements
``Z = 1..36`` (H through Kr). By default, the model interpolates tabulated
pair coefficients at the current fractional coordination numbers. Set
``c6_model="legacy"`` to reproduce the earlier London combination rule.
Pair evaluations use tiled CPU float64 with analytical chain-rule gradients.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from typing import Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.qc.molecule import (
    BOHR_TO_ANGSTROM,
    MolecularSystem,
    _resolve_element,
    _validate_real_numeric_positions,
)

__all__ = [
    "D3BJParams",
    "D3DispersionResult",
    "D3ForceTerm",
    "compute_d3bj_dispersion",
    "resolve_d3bj_params",
]

# CODATA 2018 / exact SI 2019 unit conversions matching QCForceTerm.
_HARTREE_TO_EV: float = 27.211386245988
_EV_TO_KJ_PER_MOL: float = 96.48533212331001
_HARTREE_TO_KJ_PER_MOL: float = _HARTREE_TO_EV * _EV_TO_KJ_PER_MOL

# Grimme D3 coordination-number and Gaussian interpolation constants.
# Grimme's reference Fortran code stores k3 = -4.0 and evaluates exp(k3 * d2).
# Here _D3_K3 = 4.0 > 0 and we evaluate exp(-_D3_K3 * d2).
_D3_K1: float = 16.0
_D3_K2: float = 4.0 / 3.0
_D3_K3: float = 4.0
_D3_MAX_Z: int = 36
_D3_MAX_REFS: int = 5
_D3_AUTOANG: float = 0.52917726
_C6Model = Literal["tabulated", "legacy"]
# Digest of the uncompressed H–Kr parameters. See data/D3_NOTICES.txt.
_C6_SHA256 = "ddda8742dfce2e129cc92d3a912428a2d35bcc491786092ee7f693714d8cfd78"

# Tile size capping peak pairwise float64 scratch below 16 MiB (well under 32 MiB).
_D3_TILE_SIZE: int = 256

# Published DFT-D3 unscaled covalent radii in Angstrom (Pyykko and Atsumi 2009
# with the Grimme 2010 metal adjustment), indexed by atomic number Z = 0..36.
# Multiplied by k2 = 4/3 after converting to Bohr with _D3_AUTOANG in CN sums.
_D3_RCOV_ANGSTROM: tuple[float, ...] = (
    0.00,  # 0 placeholder
    0.32,  # 1 H
    0.46,  # 2 He
    1.20,  # 3 Li
    0.94,  # 4 Be
    0.77,  # 5 B
    0.75,  # 6 C
    0.71,  # 7 N
    0.63,  # 8 O
    0.64,  # 9 F
    0.67,  # 10 Ne
    1.40,  # 11 Na
    1.25,  # 12 Mg
    1.13,  # 13 Al
    1.04,  # 14 Si
    1.10,  # 15 P
    1.02,  # 16 S
    0.99,  # 17 Cl
    0.96,  # 18 Ar
    1.76,  # 19 K
    1.54,  # 20 Ca
    1.33,  # 21 Sc
    1.22,  # 22 Ti
    1.21,  # 23 V
    1.10,  # 24 Cr
    1.07,  # 25 Mn
    1.04,  # 26 Fe
    1.00,  # 27 Co
    0.99,  # 28 Ni
    1.01,  # 29 Cu
    1.09,  # 30 Zn
    1.12,  # 31 Ga
    1.09,  # 32 Ge
    1.15,  # 33 As
    1.10,  # 34 Se
    1.14,  # 35 Br
    1.17,  # 36 Kr
)

_D3_RCOV_BOHR: np.ndarray = np.asarray(_D3_RCOV_ANGSTROM, dtype=np.float64) / _D3_AUTOANG
_D3_SCALED_RCOV_BOHR: np.ndarray = _D3_K2 * _D3_RCOV_BOHR

# Published Grimme DFT-D3 multipole expectation factors sqrt(Q_Z), where
# Q_Z = 0.5 * sqrt(Z) * (<r^4>/<r^2>)_Z and C8_AB = 3 * C6_AB * sqrt(Q_A * Q_B).
_D3_SQRT_Q: np.ndarray = np.asarray(
    (
        0.0,         # 0 placeholder
        2.00734898,  # 1 H
        1.56637132,  # 2 He
        5.01986934,  # 3 Li
        3.85379032,  # 4 Be
        3.64446594,  # 5 B
        3.10492822,  # 6 C
        2.71175247,  # 7 N
        2.59361680,  # 8 O
        2.38825250,  # 9 F
        2.21522516,  # 10 Ne
        6.58585536,  # 11 Na
        5.46295967,  # 12 Mg
        5.65216669,  # 13 Al
        4.88284902,  # 14 Si
        4.29727576,  # 15 P
        4.04108902,  # 16 S
        3.72932356,  # 17 Cl
        3.44677275,  # 18 Ar
        7.97762753,  # 19 K
        7.07623947,  # 20 Ca
        6.60844053,  # 21 Sc
        6.28791364,  # 22 Ti
        6.07728703,  # 23 V
        5.54643096,  # 24 Cr
        5.80491167,  # 25 Mn
        5.58415602,  # 26 Fe
        5.41374528,  # 27 Co
        5.28497229,  # 28 Ni
        5.22592821,  # 29 Cu
        5.09817141,  # 30 Zn
        6.12149689,  # 31 Ga
        5.54083734,  # 32 Ge
        5.06696878,  # 33 As
        4.87005108,  # 34 Se
        4.59089647,  # 35 Br
        4.31176304,  # 36 Kr
    ),
    dtype=np.float64,
)

# Static atomic dipole polarizabilities alpha_0(Z) in Bohr^3
# (Schwerdtfeger and Nagle, Mol. Phys. 2019, 117, 1200) used in the
# London / Slater-Kirkwood heteroatomic combination rule for C6_ref_AB.
_ATOMIC_POLARIZABILITY_BOHR3: np.ndarray = np.asarray(
    (
        0.0,       # 0 placeholder
        4.50711,   # 1 H
        1.38375,   # 2 He
        164.1125,  # 3 Li
        37.74,     # 4 Be
        20.5,      # 5 B
        11.3,      # 6 C
        7.4,       # 7 N
        5.3,       # 8 O
        3.74,      # 9 F
        2.6611,    # 10 Ne
        162.7,     # 11 Na
        71.2,      # 12 Mg
        57.8,      # 13 Al
        37.3,      # 14 Si
        25.0,      # 15 P
        19.4,      # 16 S
        14.6,      # 17 Cl
        11.083,    # 18 Ar
        289.7,     # 19 K
        160.8,     # 20 Ca
        97.0,      # 21 Sc
        100.0,     # 22 Ti
        87.0,      # 23 V
        83.0,      # 24 Cr
        68.0,      # 25 Mn
        62.0,      # 26 Fe
        55.0,      # 27 Co
        49.0,      # 28 Ni
        46.5,      # 29 Cu
        38.67,     # 30 Zn
        50.0,      # 31 Ga
        40.0,      # 32 Ge
        30.0,      # 33 As
        28.9,      # 34 Se
        21.0,      # 35 Br
        16.78,     # 36 Kr
    ),
    dtype=np.float64,
)

# Homoatomic coordination-number reference states (CN_ref, C6_AA in Ha * Bohr^6)
# for Z = 1..36. Free-atom CN = 0 values follow ab initio TD-DFT / Chu-Dalgarno
# references, and higher CN states capture valence hybridization contraction.
_HOMOATOMIC_C6_REFS: tuple[tuple[tuple[float, float], ...], ...] = (
    (),  # 0 placeholder
    ((0.0, 6.50), (1.0, 2.75)),  # 1 H
    ((0.0, 1.46),),  # 2 He
    ((0.0, 1387.0), (1.0, 420.0), (2.0, 150.0)),  # 3 Li
    ((0.0, 214.0), (1.0, 95.0), (2.0, 42.0)),  # 4 Be
    ((0.0, 99.5), (1.0, 62.0), (2.0, 45.0), (3.0, 33.0), (4.0, 24.0)),  # 5 B
    ((0.0, 46.6), (1.0, 39.2), (2.0, 33.8), (3.0, 28.4), (4.0, 22.8)),  # 6 C
    ((0.0, 24.2), (1.0, 20.6), (2.0, 17.8), (3.0, 14.9), (4.0, 11.5)),  # 7 N
    ((0.0, 15.6), (1.0, 13.3), (2.0, 10.9), (3.0, 8.5)),  # 8 O
    ((0.0, 9.52), (1.0, 7.70)),  # 9 F
    ((0.0, 6.38),),  # 10 Ne
    ((0.0, 1556.0), (1.0, 420.0), (2.0, 140.0)),  # 11 Na
    ((0.0, 627.0), (1.0, 310.0), (2.0, 145.0)),  # 12 Mg
    ((0.0, 528.0), (1.0, 340.0), (2.0, 225.0), (3.0, 155.0)),  # 13 Al
    ((0.0, 305.0), (1.0, 235.0), (2.0, 180.0), (3.0, 140.0), (4.0, 108.0)),  # 14 Si
    ((0.0, 185.0), (1.0, 150.0), (2.0, 122.0), (3.0, 98.0), (4.0, 78.0)),  # 15 P
    ((0.0, 134.0), (1.0, 112.0), (2.0, 92.0), (3.0, 76.0), (4.0, 62.0)),  # 16 S
    ((0.0, 94.6), (1.0, 78.0)),  # 17 Cl
    ((0.0, 64.3),),  # 18 Ar
    ((0.0, 3897.0), (1.0, 1100.0), (2.0, 350.0)),  # 19 K
    ((0.0, 2221.0), (1.0, 950.0), (2.0, 410.0)),  # 20 Ca
    ((0.0, 1383.0), (1.0, 820.0), (2.0, 490.0), (3.0, 310.0)),  # 21 Sc
    ((0.0, 1044.0), (1.0, 680.0), (2.0, 440.0), (3.0, 290.0), (4.0, 200.0)),  # 22 Ti
    ((0.0, 832.0), (1.0, 560.0), (2.0, 375.0), (3.0, 255.0), (4.0, 180.0)),  # 23 V
    ((0.0, 602.0), (1.0, 430.0), (2.0, 305.0), (3.0, 215.0), (4.0, 155.0)),  # 24 Cr
    ((0.0, 552.0), (1.0, 395.0), (2.0, 280.0), (3.0, 200.0), (4.0, 145.0)),  # 25 Mn
    ((0.0, 482.0), (1.0, 350.0), (2.0, 250.0), (3.0, 180.0), (4.0, 130.0)),  # 26 Fe
    ((0.0, 408.0), (1.0, 300.0), (2.0, 218.0), (3.0, 160.0), (4.0, 118.0)),  # 27 Co
    ((0.0, 373.0), (1.0, 275.0), (2.0, 200.0), (3.0, 148.0), (4.0, 110.0)),  # 28 Ni
    ((0.0, 253.0), (1.0, 195.0), (2.0, 148.0), (3.0, 112.0)),  # 29 Cu
    ((0.0, 284.0), (1.0, 210.0), (2.0, 152.0), (3.0, 115.0), (4.0, 88.0)),  # 30 Zn
    ((0.0, 498.0), (1.0, 345.0), (2.0, 240.0), (3.0, 170.0)),  # 31 Ga
    ((0.0, 354.0), (1.0, 275.0), (2.0, 210.0), (3.0, 162.0), (4.0, 125.0)),  # 32 Ge
    ((0.0, 246.0), (1.0, 200.0), (2.0, 162.0), (3.0, 132.0)),  # 33 As
    ((0.0, 210.0), (1.0, 174.0), (2.0, 144.0), (3.0, 118.0)),  # 34 Se
    ((0.0, 162.0), (1.0, 132.0)),  # 35 Br
    ((0.0, 129.6),),  # 36 Kr
)


def _legacy_reference_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute padded CN reference grid and London/Slater-Kirkwood C6 table."""

    cn_ref = np.zeros((_D3_MAX_Z + 1, _D3_MAX_REFS), dtype=np.float64)
    cn_mask = np.zeros((_D3_MAX_Z + 1, _D3_MAX_REFS), dtype=np.bool_)
    c6_aa = np.zeros((_D3_MAX_Z + 1, _D3_MAX_REFS), dtype=np.float64)

    for z in range(1, _D3_MAX_Z + 1):
        entries = _HOMOATOMIC_C6_REFS[z]
        for idx, (cn_val, c6_val) in enumerate(entries):
            cn_ref[z, idx] = cn_val
            cn_mask[z, idx] = True
            c6_aa[z, idx] = c6_val

    c6_pair = np.zeros(
        (_D3_MAX_Z + 1, _D3_MAX_Z + 1, _D3_MAX_REFS, _D3_MAX_REFS),
        dtype=np.float64,
    )
    for za in range(1, _D3_MAX_Z + 1):
        alpha_a = float(_ATOMIC_POLARIZABILITY_BOHR3[za])
        na = len(_HOMOATOMIC_C6_REFS[za])
        for zb in range(1, _D3_MAX_Z + 1):
            alpha_b = float(_ATOMIC_POLARIZABILITY_BOHR3[zb])
            nb = len(_HOMOATOMIC_C6_REFS[zb])
            ratio_ba = alpha_b / alpha_a
            ratio_ab = alpha_a / alpha_b
            for i in range(na):
                ca = float(c6_aa[za, i])
                for j in range(nb):
                    cb = float(c6_aa[zb, j])
                    c6_pair[za, zb, i, j] = (2.0 * ca * cb) / (ratio_ba * ca + ratio_ab * cb)

    cn_ref.setflags(write=False)
    cn_mask.setflags(write=False)
    c6_pair.setflags(write=False)
    return cn_ref, cn_mask, c6_pair


def _c6_digest(c6_model: _C6Model) -> str | None:
    if not isinstance(c6_model, str) or c6_model not in ("tabulated", "legacy"):
        raise ValueError("c6_model must be 'tabulated' or 'legacy'")
    return _C6_SHA256 if c6_model == "tabulated" else None


@lru_cache(maxsize=2)
def _reference_tables(digest: str | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand a symmetric table once per process. Missing data must never change models."""
    if digest is None:
        return _legacy_reference_tables()
    if digest != _C6_SHA256:
        raise ValueError("This D3 force term requires a different C6 table")
    resource = files("mlx_atomistic.qc").joinpath("data", "d3_reference.json.gz")
    raw = gzip.decompress(resource.read_bytes())
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("D3 reference table checksum mismatch")
    data = json.loads(raw)

    # States are ordered by atomic number, then by coordination number. The
    # source triangle stores one value per unordered pair of these states.
    grid = np.zeros((_D3_MAX_Z + 1, _D3_MAX_REFS), dtype=np.float64)
    mask = np.zeros_like(grid, dtype=bool)
    for z, row in enumerate(data["coordination_numbers"], start=1):
        grid[z, : len(row)] = row
        mask[z, : len(row)] = True
    z, slot = np.nonzero(mask)
    i, j = np.tril_indices(len(z))
    c6 = np.asarray(data["c6_lower"], dtype=np.float64)
    pairs = np.zeros((_D3_MAX_Z + 1, _D3_MAX_Z + 1, _D3_MAX_REFS, _D3_MAX_REFS))
    pairs[z[i], z[j], slot[i], slot[j]] = c6
    pairs[z[j], z[i], slot[j], slot[i]] = c6
    for arr in (grid, mask, pairs):
        arr.setflags(write=False)
    return grid, mask, pairs


def _require_finite_real(value: object, name: str) -> float:
    if isinstance(value, (complex, np.complexfloating)):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        msg = f"{name} must be a finite real number, got {value!r}"
        raise ValueError(msg)
    out = float(value)
    if not math.isfinite(out):
        msg = f"{name} must be finite, got {out!r}"
        raise ValueError(msg)
    return out


def _require_nonneg_real(value: object, name: str) -> float:
    out = _require_finite_real(value, name)
    if out < 0.0:
        msg = f"{name} must be a finite nonnegative real number, got {out!r}"
        raise ValueError(msg)
    return out


def _energy_scale_from_hartree(energy_unit: str) -> tuple[str, float]:
    if not isinstance(energy_unit, str):
        msg = f"energy_unit must be 'kJ/mol', 'hartree', or 'eV', got {energy_unit!r}"
        raise ValueError(msg)
    key = energy_unit.strip().lower().replace(" ", "")
    if key in ("kj/mol", "kilojoule_per_mole", "kilojoules_per_mole"):
        return "kJ/mol", _HARTREE_TO_KJ_PER_MOL
    if key in ("hartree", "ha", "eh"):
        return "hartree", 1.0
    if key == "ev":
        return "eV", _HARTREE_TO_EV
    msg = f"unsupported energy_unit {energy_unit!r}, expected 'kJ/mol', 'hartree', or 'eV'"
    raise ValueError(msg)


@dataclass(frozen=True)
class D3BJParams:
    """Becke-Johnson rational damping parameters for Grimme DFT-D3(BJ).

    Attributes:
        s6: Global scaling factor for the ``C6 / (R^6 + R_bj^6)`` term.
        a1: Dimensionless slope multiplying ``R0_AB = sqrt(C8_AB / C6_AB)``.
        s8: Global scaling factor for the ``C8 / (R^8 + R_bj^8)`` term.
        a2: Additive damping radius offset in Bohr.
        functional: Canonical functional name label. Defaults to ``"custom"``.
    """

    s6: float
    a1: float
    s8: float
    a2: float
    functional: str = "custom"

    def __post_init__(self) -> None:
        s6_val = _require_nonneg_real(self.s6, "s6")
        a1_val = _require_nonneg_real(self.a1, "a1")
        s8_val = _require_nonneg_real(self.s8, "s8")
        a2_val = _require_nonneg_real(self.a2, "a2")
        if a1_val == 0.0 and a2_val == 0.0:
            msg = "at least one of a1 or a2 must be strictly positive for BJ damping"
            raise ValueError(msg)
        if not isinstance(self.functional, str) or not self.functional.strip():
            msg = f"functional must be a nonempty string, got {self.functional!r}"
            raise ValueError(msg)
        object.__setattr__(self, "s6", s6_val)
        object.__setattr__(self, "a1", a1_val)
        object.__setattr__(self, "s8", s8_val)
        object.__setattr__(self, "a2", a2_val)
        object.__setattr__(self, "functional", self.functional.strip().lower())


# Published Grimme DFT-D3(BJ) parameter presets (a2 in Bohr).
_D3BJ_PRESETS: dict[str, D3BJParams] = {
    "pbe": D3BJParams(s6=1.0, a1=0.4289, s8=0.7875, a2=4.4407, functional="pbe"),
    "blyp": D3BJParams(s6=1.0, a1=0.4298, s8=2.6996, a2=4.2359, functional="blyp"),
    "pbe0": D3BJParams(s6=1.0, a1=0.4145, s8=1.2177, a2=4.8593, functional="pbe0"),
    "b3lyp": D3BJParams(s6=1.0, a1=0.3981, s8=1.9889, a2=4.4211, functional="b3lyp"),
    "cam-b3lyp": D3BJParams(s6=1.0, a1=0.3708, s8=2.0674, a2=5.4743, functional="cam-b3lyp"),
}

_D3BJ_ALIASES: dict[str, str] = {
    "pbe": "pbe",
    "blyp": "blyp",
    "pbe0": "pbe0",
    "pbe1pbe": "pbe0",
    "b3lyp": "b3lyp",
    "camb3lyp": "cam-b3lyp",
}


def resolve_d3bj_params(functional: str | D3BJParams) -> D3BJParams:
    """Resolve canonical DFT-D3(BJ) damping parameters from a name or parameter set.

    Supported presets (case-insensitive) are ``"pbe"``, ``"blyp"``, ``"pbe0"``
    (alias ``"pbe1pbe"``), ``"b3lyp"``, and ``"cam-b3lyp"``.

    Args:
        functional: Functional name string or pre-built `D3BJParams` instance.

    Returns:
        Validated `D3BJParams` instance with ``a2`` in Bohr.

    Raises:
        ValueError: If ``functional`` is neither a supported preset name nor a
            `D3BJParams` instance.
    """

    if isinstance(functional, D3BJParams):
        return functional
    if not isinstance(functional, str):
        msg = f"functional must be a string or D3BJParams, got {type(functional).__name__}"
        raise ValueError(msg)
    key = functional.strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    canonical = _D3BJ_ALIASES.get(key)
    if canonical is None:
        supported = ", ".join(sorted(_D3BJ_PRESETS))
        msg = f"unsupported D3(BJ) functional {functional!r}, expected one of: {supported}"
        raise ValueError(msg)
    return _D3BJ_PRESETS[canonical]


def _readonly_f64(array: np.ndarray, *, shape: tuple[int, ...], name: str) -> np.ndarray:
    arr = np.array(array, dtype=np.float64, copy=True, order="C")
    if arr.shape != shape:
        msg = f"{name} must have shape {shape}, got {arr.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class D3DispersionResult:
    """Immutable result of a Grimme DFT-D3(BJ) two-body dispersion evaluation.

    All array fields are defensively copied, C-contiguous, and marked read-only
    float64 arrays.

    Attributes:
        energy: Total two-body DFT-D3(BJ) dispersion energy in Hartree
            (``e6 + e8``).
        e6: Dipole-dipole ``R^-6`` dispersion component in Hartree.
        e8: Dipole-quadrupole ``R^-8`` dispersion component in Hartree.
        coordination_numbers: Read-only float64 fractional D3 coordination
            numbers of shape ``(n_atoms,)``.
        gradient: Optional read-only float64 analytical nuclear gradient
            ``dE_disp / dR`` of shape ``(n_atoms, 3)`` in Hartree/Bohr, or
            ``None`` when ``compute_gradient=False``.
        forces: Optional read-only float64 analytical nuclear forces
            ``-dE_disp / dR`` of shape ``(n_atoms, 3)`` in Hartree/Bohr, or
            ``None`` when ``compute_gradient=False``.
        params: Resolved `D3BJParams` used for the evaluation.
        c6_table_sha256: SHA-256 of the uncompressed pair data, or ``None``
            for historical calculations using estimated C6 coefficients.
    """

    energy: float
    e6: float
    e8: float
    coordination_numbers: np.ndarray
    gradient: np.ndarray | None
    forces: np.ndarray | None
    params: D3BJParams
    c6_table_sha256: str | None = None

    @property
    def c6_model(self) -> _C6Model:
        """Return the source of the pair coefficients used for this result."""
        return "legacy" if self.c6_table_sha256 is None else "tabulated"

    def __post_init__(self) -> None:
        if not isinstance(self.params, D3BJParams):
            msg = f"params must be a D3BJParams, got {type(self.params).__name__}"
            raise ValueError(msg)
        cn = np.array(self.coordination_numbers, dtype=np.float64, copy=True, order="C")
        if cn.ndim != 1 or not np.all(np.isfinite(cn)):
            msg = "coordination_numbers must be a finite 1D float64 array"
            raise ValueError(msg)
        cn.setflags(write=False)
        n_atoms = int(cn.shape[0])

        energy_val = _require_finite_real(self.energy, "energy")
        e6_val = _require_finite_real(self.e6, "e6")
        e8_val = _require_finite_real(self.e8, "e8")

        grad_ro: np.ndarray | None = None
        forces_ro: np.ndarray | None = None
        if self.gradient is not None:
            grad_ro = _readonly_f64(self.gradient, shape=(n_atoms, 3), name="gradient")
        if self.forces is not None:
            forces_ro = _readonly_f64(self.forces, shape=(n_atoms, 3), name="forces")
        if (grad_ro is None) != (forces_ro is None):
            msg = "gradient and forces must either both be provided or both be None"
            raise ValueError(msg)

        object.__setattr__(self, "energy", energy_val)
        object.__setattr__(self, "e6", e6_val)
        object.__setattr__(self, "e8", e8_val)
        object.__setattr__(self, "coordination_numbers", cn)
        object.__setattr__(self, "gradient", grad_ro)
        object.__setattr__(self, "forces", forces_ro)

    def __eq__(self, other: object) -> bool:
        """Compare two `D3DispersionResult` instances by exact value equality."""

        if not isinstance(other, D3DispersionResult):
            return NotImplemented
        grad_eq = (
            self.gradient is None
            and other.gradient is None
        ) or (
            self.gradient is not None
            and other.gradient is not None
            and np.array_equal(self.gradient, other.gradient)
        )
        forces_eq = (
            self.forces is None
            and other.forces is None
        ) or (
            self.forces is not None
            and other.forces is not None
            and np.array_equal(self.forces, other.forces)
        )
        return (
            self.energy == other.energy
            and self.e6 == other.e6
            and self.e8 == other.e8
            and self.params == other.params
            and self.c6_table_sha256 == other.c6_table_sha256
            and np.array_equal(self.coordination_numbers, other.coordination_numbers)
            and grad_eq
            and forces_eq
        )


_D3_FAR_DIST_BOHR: float = 1e30
_D3_SIGMOID_CUTOFF: float = 750.0


def _pairwise_distances(disp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise distances ``r`` and ``r^2`` without overflow or underflow."""

    max_abs = np.max(np.abs(disp), axis=2)
    needs_scale = (max_abs > 1e140) | ((max_abs > 0.0) & (max_abs < 1e-140))
    if not np.any(needs_scale):
        r2 = np.sum(disp * disp, axis=2)
        return np.sqrt(r2), r2
    scale = np.where(max_abs > 0.0, max_abs, 1.0)
    scaled = disp / scale[:, :, None]
    r = np.sqrt(np.sum(scaled * scaled, axis=2)) * scale
    with np.errstate(over="ignore", under="ignore"):
        r2 = r * r
    return r, r2


def _stable_sigmoid(u: np.ndarray) -> np.ndarray:
    """Evaluate ``1 / (1 + exp(-u))`` without overflow across all real ``u``."""

    pos = u >= 0.0
    out = np.empty_like(u, dtype=np.float64)
    with np.errstate(under="ignore"):
        out[pos] = 1.0 / (1.0 + np.exp(-u[pos]))
        exp_u = np.exp(u[~pos])
        out[~pos] = exp_u / (1.0 + exp_u)
    return out


def _stable_sigmoid_deriv(u: np.ndarray) -> np.ndarray:
    """Evaluate ``sigma(u) * (1 - sigma(u))`` without overflow or cancellation."""

    with np.errstate(under="ignore"):
        exp_neg_abs = np.exp(-np.abs(u))
    denom = 1.0 + exp_neg_abs
    return exp_neg_abs / (denom * denom)


def _cn_gaussian_weights_and_derivs(
    atomic_numbers: np.ndarray,
    cn: np.ndarray,
    reference_grid: np.ndarray,
    reference_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized 1D Gaussian CN weights and ``dw_hat / dCN`` per atom.

    For each atom ``A`` with element references ``c_i^A``, evaluates the shifted
    softmax ``w_hat_i^A = exp(-k3 * (CN_A - c_i^A)^2) / sum_k exp(...)``. Because
    the 2D Grimme Gaussian weights factor as ``L_{ij}^{AB} = w_i^A * w_j^B``,
    using ``w_hat`` reproduces the exact 2D ratio without underflow.
    """

    n_atoms = int(atomic_numbers.shape[0])
    cn_refs = reference_grid[atomic_numbers]  # (N, 5)
    mask = reference_mask[atomic_numbers]  # (N, 5)

    diff = cn[:, None] - cn_refs
    exponents = np.where(mask, -_D3_K3 * (diff * diff), -np.inf)
    max_exp = np.max(exponents, axis=1, keepdims=True)
    unnorm = np.where(mask, np.exp(exponents - max_exp), 0.0)
    norm = np.sum(unnorm, axis=1, keepdims=True)
    w_hat = unnorm / norm

    de_dcn = np.where(mask, -2.0 * _D3_K3 * diff, 0.0)
    mean_de = np.sum(w_hat * de_dcn, axis=1, keepdims=True)
    dw_dcn = np.where(mask, w_hat * (de_dcn - mean_de), 0.0)

    if w_hat.shape != (n_atoms, _D3_MAX_REFS):
        msg = "internal error computing D3 Gaussian interpolation weights"
        raise RuntimeError(msg)
    return w_hat, dw_dcn


def _compute_d3bj_raw(
    atomic_numbers: tuple[int, ...],
    positions_bohr: np.ndarray,
    params: D3BJParams,
    *,
    compute_gradient: bool,
    c6_table_sha256: str | None,
) -> D3DispersionResult:
    """Compute tiled float64 DFT-D3(BJ) dispersion energy and analytical gradient."""

    n_atoms = len(atomic_numbers)
    for z in atomic_numbers:
        if z < 1 or z > _D3_MAX_Z:
            msg = f"DFT-D3(BJ) supports atomic numbers 1..{_D3_MAX_Z}, got Z={z}"
            raise ValueError(msg)

    z_arr = np.asarray(atomic_numbers, dtype=np.intp)
    pos = np.ascontiguousarray(positions_bohr, dtype=np.float64)
    if pos.shape != (n_atoms, 3) or not np.all(np.isfinite(pos)):
        msg = f"positions_bohr must be finite with shape {(n_atoms, 3)}, got {pos.shape}"
        raise ValueError(msg)

    if n_atoms < 2:
        cn_zero = np.zeros((n_atoms,), dtype=np.float64)
        zero_vec = np.zeros((n_atoms, 3), dtype=np.float64) if compute_gradient else None
        return D3DispersionResult(
            energy=0.0,
            e6=0.0,
            e8=0.0,
            coordination_numbers=cn_zero,
            gradient=zero_vec,
            forces=zero_vec,
            params=params,
            c6_table_sha256=c6_table_sha256,
        )

    reference_grid, reference_mask, pair_table = _reference_tables(c6_table_sha256)
    scaled_rcov = _D3_SCALED_RCOV_BOHR[z_arr]
    sqrt_q = _D3_SQRT_Q[z_arr]
    tile = min(n_atoms, _D3_TILE_SIZE)

    # Pass 1: tiled fractional coordination numbers over unordered pairs A < B.
    cn = np.zeros((n_atoms,), dtype=np.float64)
    for i0 in range(0, n_atoms, tile):
        i1 = min(n_atoms, i0 + tile)
        bi = i1 - i0
        pos_i = pos[i0:i1]
        rcov_i = scaled_rcov[i0:i1]
        for j0 in range(i0, n_atoms, tile):
            j1 = min(n_atoms, j0 + tile)
            bj = j1 - j0
            disp = pos_i[:, None, :] - pos[None, j0:j1, :]
            r_raw, _ = _pairwise_distances(disp)

            if i0 == j0:
                upper = np.triu(np.ones((bi, bj), dtype=np.bool_), k=1)
                if np.any(r_raw[upper] == 0.0):
                    msg = "Coincident nuclei are not allowed in DFT-D3(BJ)"
                    raise ValueError(msg)
                r_safe = np.where(upper, r_raw, 1.0)
                rcov_sum = rcov_i[:, None] + scaled_rcov[None, j0:j1]
                with np.errstate(over="ignore", under="ignore"):
                    u = _D3_K1 * (rcov_sum / r_safe - 1.0)
                f_cn = np.where(upper, _stable_sigmoid(u), 0.0)
            else:
                if np.any(r_raw == 0.0):
                    msg = "Coincident nuclei are not allowed in DFT-D3(BJ)"
                    raise ValueError(msg)
                rcov_sum = rcov_i[:, None] + scaled_rcov[None, j0:j1]
                with np.errstate(over="ignore", under="ignore"):
                    u = _D3_K1 * (rcov_sum / r_raw - 1.0)
                f_cn = _stable_sigmoid(u)

            cn[i0:i1] += np.sum(f_cn, axis=1)
            cn[j0:j1] += np.sum(f_cn, axis=0)

    # Precompute per-atom Gaussian CN weights and tiled element-indexed contractions.
    w_hat, dw_dcn = _cn_gaussian_weights_and_derivs(z_arr, cn, reference_grid, reference_mask)
    unique_z, elem_idx = np.unique(z_arr, return_inverse=True)
    n_elem = int(unique_z.shape[0])
    u_mat = np.empty((n_atoms, n_elem, _D3_MAX_REFS), dtype=np.float64)
    du_mat = (
        np.empty((n_atoms, n_elem, _D3_MAX_REFS), dtype=np.float64)
        if compute_gradient
        else None
    )
    for i0 in range(0, n_atoms, tile):
        i1 = min(n_atoms, i0 + tile)
        pair_ref_tile = pair_table[z_arr[i0:i1, None], unique_z[None, :]]
        u_mat[i0:i1] = np.einsum("ai,aeij->aej", w_hat[i0:i1], pair_ref_tile)
        if du_mat is not None:
            du_mat[i0:i1] = np.einsum("ai,aeij->aej", dw_dcn[i0:i1], pair_ref_tile)

    s6 = params.s6
    a1 = params.a1
    s8 = params.s8
    a2 = params.a2

    # Pass 2: tiled energy, direct radial gradient, and dE/dCN sensitivities.
    e6 = 0.0
    e8 = 0.0
    grad = np.zeros((n_atoms, 3), dtype=np.float64) if compute_gradient else None
    g_cn = np.zeros((n_atoms,), dtype=np.float64) if compute_gradient else None

    for i0 in range(0, n_atoms, tile):
        i1 = min(n_atoms, i0 + tile)
        bi = i1 - i0
        pos_i = pos[i0:i1]
        sq_i = sqrt_q[i0:i1]
        u_i = u_mat[i0:i1]
        du_i = du_mat[i0:i1] if du_mat is not None else None

        for j0 in range(i0, n_atoms, tile):
            j1 = min(n_atoms, j0 + tile)
            bj = j1 - j0
            disp = pos_i[:, None, :] - pos[None, j0:j1, :]
            r_raw, r2 = _pairwise_distances(disp)

            if i0 == j0:
                upper = np.triu(np.ones((bi, bj), dtype=np.bool_), k=1)
                r_safe = np.where(upper, r_raw, 1.0)
                r2_safe = np.where(upper, r2, 1.0)
            else:
                upper = None
                r_safe = r_raw
                r2_safe = r2

            ej = elem_idx[j0:j1]
            wj = w_hat[j0:j1]
            u_ij = u_i[:, ej, :]  # (bi, bj, 5)
            c6 = np.sum(u_ij * wj[None, :, :], axis=2)

            gamma = 3.0 * (sq_i[:, None] * sqrt_q[None, j0:j1])
            c8 = gamma * c6
            r0 = np.sqrt(gamma)
            r_bj = a1 * r0 + a2
            r_bj2 = r_bj * r_bj
            r_bj6 = r_bj2 * r_bj2 * r_bj2
            r_bj8 = r_bj6 * r_bj2

            far = r_safe >= _D3_FAR_DIST_BOHR
            r2_near = np.where(far, 1.0, r2_safe)
            with np.errstate(under="ignore"):
                r4_near = r2_near * r2_near
                r6_near = r4_near * r2_near
                r8_near = r4_near * r4_near
            inv_d6_near = 1.0 / (r6_near + r_bj6)
            inv_d8_near = 1.0 / (r8_near + r_bj8)

            if np.any(far):
                with np.errstate(under="ignore"):
                    inv_r = np.where(far, 1.0 / r_safe, 0.0)
                    inv_r2 = inv_r * inv_r
                    inv_d6_far = inv_r2 * inv_r2 * inv_r2
                    inv_d8_far = inv_d6_far * inv_r2
                    inv_d6 = np.where(far, inv_d6_far, inv_d6_near)
                    inv_d8 = np.where(far, inv_d8_far, inv_d8_near)
            else:
                inv_d6 = inv_d6_near
                inv_d8 = inv_d8_near

            term6 = s6 * c6 * inv_d6
            term8 = s8 * c8 * inv_d8
            if upper is not None:
                term6 = np.where(upper, term6, 0.0)
                term8 = np.where(upper, term8, 0.0)

            e6 -= float(np.sum(term6))
            e8 -= float(np.sum(term8))

            if compute_gradient:
                assert grad is not None and g_cn is not None and du_i is not None
                with np.errstate(under="ignore"):
                    rad_fac_near = (
                        (6.0 * s6 * c6 * r4_near) * (inv_d6_near * inv_d6_near)
                        + (8.0 * s8 * c8 * r6_near) * (inv_d8_near * inv_d8_near)
                    )
                    if np.any(far):
                        rad_fac_far = (
                            6.0 * s6 * c6 * inv_d8_far
                            + 8.0 * s8 * c8 * (inv_d8_far * inv_r2)
                        )
                        rad_fac = np.where(far, rad_fac_far, rad_fac_near)
                    else:
                        rad_fac = rad_fac_near
                e_unit = -(s6 * inv_d6 + s8 * gamma * inv_d8)
                if upper is not None:
                    rad_fac = np.where(upper, rad_fac, 0.0)
                    e_unit = np.where(upper, e_unit, 0.0)

                pair_grad = rad_fac[:, :, None] * disp
                grad[i0:i1] += np.sum(pair_grad, axis=1)
                grad[j0:j1] -= np.sum(pair_grad, axis=0)

                du_ij = du_i[:, ej, :]
                dc6_da = np.sum(du_ij * wj[None, :, :], axis=2)
                dc6_db = np.sum(u_ij * dw_dcn[None, j0:j1, :], axis=2)
                g_cn[i0:i1] += np.sum(dc6_da * e_unit, axis=1)
                g_cn[j0:j1] += np.sum(dc6_db * e_unit, axis=0)

    # Pass 3: tiled coordination-number chain rule over unordered pairs A < B.
    if compute_gradient:
        assert grad is not None and g_cn is not None
        for i0 in range(0, n_atoms, tile):
            i1 = min(n_atoms, i0 + tile)
            bi = i1 - i0
            pos_i = pos[i0:i1]
            rcov_i = scaled_rcov[i0:i1]
            g_i = g_cn[i0:i1]
            for j0 in range(i0, n_atoms, tile):
                j1 = min(n_atoms, j0 + tile)
                bj = j1 - j0
                disp = pos_i[:, None, :] - pos[None, j0:j1, :]
                r_raw, r2 = _pairwise_distances(disp)

                if i0 == j0:
                    upper = np.triu(np.ones((bi, bj), dtype=np.bool_), k=1)
                    r_safe = np.where(upper, r_raw, 1.0)
                    r2_safe = np.where(upper, r2, 1.0)
                else:
                    upper = None
                    r_safe = r_raw
                    r2_safe = r2

                rcov_sum = rcov_i[:, None] + scaled_rcov[None, j0:j1]
                with np.errstate(over="ignore", under="ignore"):
                    u = _D3_K1 * (rcov_sum / r_safe - 1.0)
                # For |u| >= 750, sigma'(u) underflows to exact 0.0 in float64,
                # so masking avoids r^3 underflow and 0 * inf at tiny separations.
                active_cn = (np.abs(u) < _D3_SIGMOID_CUTOFF) & (r_safe < _D3_FAR_DIST_BOHR)
                if upper is not None:
                    active_cn = active_cn & upper
                if not np.any(active_cn):
                    continue
                u_safe = np.where(active_cn, u, 0.0)
                r3_safe = np.where(active_cn, r2_safe * r_safe, 1.0)
                df_over_r = np.where(
                    active_cn,
                    -_stable_sigmoid_deriv(u_safe) * (_D3_K1 * rcov_sum / r3_safe),
                    0.0,
                )
                cn_fac = (g_i[:, None] + g_cn[None, j0:j1]) * df_over_r

                pair_cn_grad = cn_fac[:, :, None] * disp
                grad[i0:i1] += np.sum(pair_cn_grad, axis=1)
                grad[j0:j1] -= np.sum(pair_cn_grad, axis=0)

    total_energy = e6 + e8
    forces = None if grad is None else -grad
    return D3DispersionResult(
        energy=total_energy,
        e6=e6,
        e8=e8,
        coordination_numbers=cn,
        gradient=grad,
        forces=forces,
        params=params,
        c6_table_sha256=c6_table_sha256,
    )


def compute_d3bj_dispersion(
    system: MolecularSystem,
    functional: str | D3BJParams = "b3lyp",
    *,
    params: D3BJParams | None = None,
    compute_gradient: bool = True,
    c6_model: _C6Model = "tabulated",
) -> D3DispersionResult:
    """Evaluate Grimme DFT-D3(BJ) two-body dispersion energy and nuclear gradient.

    Computes smooth fractional D3 coordination numbers, Gaussian-interpolated
    pairwise ``C6_AB(CN_A, CN_B)`` and ``C8_AB = 3 * C6_AB * sqrt(Q_A * Q_B)``
    coefficients, Becke-Johnson rational-damped dispersion energy in Hartree,
    and optionally the exact analytical nuclear gradient including the full
    coordination-number chain rule. The default uses the bundled H–Kr D3
    reference table. It can give different energies and forces from earlier
    versions that estimated pair coefficients from atomic values.

    Args:
        system: Validated `MolecularSystem` in Bohr with atomic numbers in
            ``1..36``.
        functional: Canonical functional name (``"pbe"``, ``"blyp"``,
            ``"pbe0"``, ``"b3lyp"``, or ``"cam-b3lyp"``) or `D3BJParams`.
            Ignored when ``params`` is provided explicitly. Defaults to
            ``"b3lyp"``.
        params: Optional explicit `D3BJParams` overriding ``functional``.
        compute_gradient: Whether to compute exact analytical nuclear gradients
            and forces. Defaults to ``True``.
        c6_model: Use ``"tabulated"`` (default) for D3 reference coefficients
            or ``"legacy"`` to reproduce the earlier London combination rule.
            This choice is independent of the functional's damping parameters.

    Returns:
        Frozen `D3DispersionResult` with read-only float64 arrays.

    Raises:
        ValueError: If an argument is invalid, an element lies outside
            ``Z = 1..36``, or the reference table fails its integrity check.
    """

    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    if not isinstance(compute_gradient, bool):
        msg = f"compute_gradient must be a bool, got {compute_gradient!r}"
        raise ValueError(msg)
    if params is not None:
        if not isinstance(params, D3BJParams):
            msg = f"params must be a D3BJParams or None, got {type(params).__name__}"
            raise ValueError(msg)
        resolved = params
    else:
        resolved = resolve_d3bj_params(functional)

    return _compute_d3bj_raw(
        system.atomic_numbers,
        system.positions_bohr,
        resolved,
        compute_gradient=compute_gradient,
        c6_table_sha256=_c6_digest(c6_model),
    )


class D3ForceTerm:
    """`ForceTerm` adapter for Grimme DFT-D3(BJ) two-body dispersion.

    Evaluates analytical DFT-D3(BJ) dispersion energies and nuclear forces for
    isolated (non-periodic) molecules and returns MLX arrays in the configured
    length and energy units. Defaults to ``unit="angstrom"`` and
    ``energy_unit="kJ/mol"`` to match `QCForceTerm` and `mlx_atomistic` MD
    force terms. Use the same ``c6_model`` throughout a trajectory.
    Checkpoints from before tabulated coefficients require ``"legacy"``.
    """

    uses_neighbor_list = False
    supports_virial = False
    supports_npt = False
    supports_compile = False
    # Session checkpoints fingerprint public instance fields. Legacy terms
    # keep the original field set so their checkpoints remain readable.
    c6_table_sha256: str | None = None

    @property
    def c6_model(self) -> _C6Model:
        """Return the source of the pair coefficients for this force term."""
        return "legacy" if self.c6_table_sha256 is None else "tabulated"

    def __init__(
        self,
        symbols_or_numbers: Sequence[str | int | np.integer],
        *,
        functional: str | D3BJParams = "b3lyp",
        params: D3BJParams | None = None,
        unit: Literal["angstrom", "bohr"] = "angstrom",
        energy_unit: Literal["kJ/mol", "hartree", "eV"] = "kJ/mol",
        name: str = "d3bj",
        c6_model: _C6Model = "tabulated",
    ) -> None:
        """Configure a Grimme DFT-D3(BJ) dispersion `ForceTerm`.

        Args:
            symbols_or_numbers: Sequence of element symbols or atomic numbers
                in ``1..36``.
            functional: Functional name preset or `D3BJParams`. Ignored when
                ``params`` is explicitly supplied. Defaults to ``"b3lyp"``.
            params: Optional explicit `D3BJParams` overriding ``functional``.
            unit: Coordinate unit of input ``positions``, either ``"angstrom"``
                or ``"bohr"``. Defaults to ``"angstrom"``.
            energy_unit: Output energy unit, ``"kJ/mol"``, ``"hartree"``, or
                ``"eV"``. Defaults to ``"kJ/mol"``.
            name: Force-term label for diagnostics. Defaults to ``"d3bj"``.
            c6_model: Use ``"tabulated"`` (default) for D3 reference data or
                ``"legacy"`` to reproduce earlier energies and forces.

        Raises:
            ValueError: If elements, damping parameters, units, ``c6_model`` or ``name`` are
                invalid.
        """

        if isinstance(symbols_or_numbers, (str, bytes)):
            msg = "symbols_or_numbers must be a sequence of element identifiers, not str or bytes"
            raise ValueError(msg)
        resolved_elems = [_resolve_element(item) for item in symbols_or_numbers]
        if not resolved_elems:
            msg = "D3ForceTerm requires at least one atom"
            raise ValueError(msg)

        symbols = tuple(sym for sym, _ in resolved_elems)
        atomic_numbers = tuple(z for _, z in resolved_elems)
        for z in atomic_numbers:
            if z < 1 or z > _D3_MAX_Z:
                msg = f"DFT-D3(BJ) supports atomic numbers 1..{_D3_MAX_Z}, got Z={z}"
                raise ValueError(msg)

        if params is not None:
            if not isinstance(params, D3BJParams):
                msg = f"params must be a D3BJParams or None, got {type(params).__name__}"
                raise ValueError(msg)
            resolved_params = params
        else:
            resolved_params = resolve_d3bj_params(functional)

        if not isinstance(unit, str) or unit.strip().lower() not in ("angstrom", "bohr"):
            msg = f"unit must be 'angstrom' or 'bohr', got {unit!r}"
            raise ValueError(msg)
        unit_norm = unit.strip().lower()
        energy_unit_norm, energy_scale = _energy_scale_from_hartree(energy_unit)

        if not isinstance(name, str) or not name.strip():
            msg = f"name must be a nonempty string, got {name!r}"
            raise ValueError(msg)

        self.name = name.strip()
        self.symbols = symbols
        self.atomic_numbers = atomic_numbers
        self.n_atoms = len(atomic_numbers)
        self.params = resolved_params
        digest = _c6_digest(c6_model)
        if digest is not None:
            self.c6_table_sha256 = digest
        self.unit: Literal["angstrom", "bohr"] = "bohr" if unit_norm == "bohr" else "angstrom"
        self.energy_unit = energy_unit_norm
        self._energy_scale = energy_scale
        self._force_scale = energy_scale * (1.0 if unit_norm == "bohr" else 1.0 / BOHR_TO_ANGSTROM)

    def _positions_to_bohr(self, positions: mx.array | np.ndarray) -> np.ndarray:
        raw_pos = _validate_real_numeric_positions(positions, "positions")
        pos_np = np.asarray(raw_pos, dtype=np.float64)
        if pos_np.shape != (self.n_atoms, 3) or not np.all(np.isfinite(pos_np)):
            msg = f"positions must be finite with shape {(self.n_atoms, 3)}, got {pos_np.shape}"
            raise ValueError(msg)
        if self.unit == "angstrom":
            return np.ascontiguousarray(pos_np / BOHR_TO_ANGSTROM, dtype=np.float64)
        return np.ascontiguousarray(pos_np, dtype=np.float64)

    def potential_energy(
        self,
        positions: mx.array,
        cell: Cell | None = None,
    ) -> mx.array:
        """Compute only the scalar DFT-D3(BJ) potential energy for ``positions``.

        Args:
            positions: Nuclear coordinates of shape ``(n_atoms, 3)`` in
                ``self.unit``.
            cell: Must be ``None``. Periodic boundary conditions are not
                supported by `D3ForceTerm`.

        Returns:
            Scalar MLX array in ``self.energy_unit``.

        Raises:
            ValueError: If ``cell is not None`` or ``positions`` is invalid.
        """

        if cell is not None:
            msg = "D3ForceTerm only supports isolated non-periodic molecules (cell must be None)"
            raise ValueError(msg)
        pos_bohr = self._positions_to_bohr(positions)
        res = _compute_d3bj_raw(
            self.atomic_numbers,
            pos_bohr,
            self.params,
            compute_gradient=False,
            c6_table_sha256=self.c6_table_sha256,
        )
        out_dtype = mx.float64 if mx.default_device() == mx.cpu else mx.float32
        return as_mx_array(
            np.asarray(res.energy * self._energy_scale, dtype=np.float64),
            dtype=out_dtype,
        )

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Compute DFT-D3(BJ) potential energy and analytical nuclear forces.

        Args:
            positions: Nuclear coordinates of shape ``(n_atoms, 3)`` in
                ``self.unit``.
            cell: Must be ``None``. Periodic boundary conditions are not
                supported by `D3ForceTerm`.
            pairs: Ignored (``uses_neighbor_list = False``).

        Returns:
            Tuple ``(energy, forces)`` as MLX arrays in ``self.energy_unit``
            and ``self.energy_unit / self.unit``.

        Raises:
            ValueError: If ``cell is not None`` or ``positions`` is invalid.
        """

        _ = pairs
        if cell is not None:
            msg = "D3ForceTerm only supports isolated non-periodic molecules (cell must be None)"
            raise ValueError(msg)
        pos_bohr = self._positions_to_bohr(positions)
        res = _compute_d3bj_raw(
            self.atomic_numbers,
            pos_bohr,
            self.params,
            compute_gradient=True,
            c6_table_sha256=self.c6_table_sha256,
        )
        assert res.forces is not None
        out_dtype = mx.float64 if mx.default_device() == mx.cpu else mx.float32
        return (
            as_mx_array(
                np.asarray(res.energy * self._energy_scale, dtype=np.float64),
                dtype=out_dtype,
            ),
            as_mx_array(res.forces * self._force_scale, dtype=out_dtype),
        )
