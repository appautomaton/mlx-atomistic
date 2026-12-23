"""Molecular geometry and electron-count model for quantum chemistry."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from mlx_atomistic.core import Atoms

BOHR_TO_ANGSTROM: float = 0.529177210903

_ELEMENT_SYMBOLS: tuple[str, ...] = (
    "",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
    "Rf",
    "Db",
    "Sg",
    "Bh",
    "Hs",
    "Mt",
    "Ds",
    "Rg",
    "Cn",
    "Nh",
    "Fl",
    "Mc",
    "Lv",
    "Ts",
    "Og",
)

_SYMBOL_TO_Z: dict[str, int] = {
    symbol: idx for idx, symbol in enumerate(_ELEMENT_SYMBOLS) if idx > 0
}

# Frozen-core spatial orbital counts per atom matching PySCF 2.15.1 chemcore_atm.
# Note that Li and Be have 0 frozen core orbitals in that convention.
_CHEMCORE_ORBITALS: tuple[int, ...] = (
    0,
    *([0] * 4),  # H..Be (Z = 1..4)
    *([1] * 8),  # B..Mg (Z = 5..12)
    *([5] * 18),  # Al..Zn (Z = 13..30)
    *([9] * 8),  # Ga..Sr (Z = 31..38)
    *([14] * 10),  # Y..Cd (Z = 39..48)
    *([18] * 22),  # In..Yb (Z = 49..70)
    *([23] * 10),  # Lu..Hg (Z = 71..80)
    *([34] * 23),  # Tl..Lr (Z = 81..103)
    *([50] * 9),  # Rf..Cn (Z = 104..112)
    *([55] * 6),  # Nh..Og (Z = 113..118)
)


def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be an integer, got {value!r}"
        raise ValueError(msg)
    return int(value)


def _normalize_symbol(symbol: object) -> str:
    if not isinstance(symbol, str):
        msg = f"element symbol must be a string, got {symbol!r}"
        raise ValueError(msg)
    normalized = symbol.strip().capitalize()
    if normalized not in _SYMBOL_TO_Z:
        msg = f"unsupported element symbol: {symbol!r}"
        raise ValueError(msg)
    return normalized


def _resolve_element(item: str | int | np.integer) -> tuple[str, int]:
    if isinstance(item, str):
        symbol = _normalize_symbol(item)
        return symbol, _SYMBOL_TO_Z[symbol]
    z = _require_int(item, "atomic_number")
    if z < 1 or z >= len(_ELEMENT_SYMBOLS):
        msg = f"atomic_number out of supported range [1, {len(_ELEMENT_SYMBOLS) - 1}]: {z}"
        raise ValueError(msg)
    return _ELEMENT_SYMBOLS[z], z


def _validate_real_numeric_positions(positions: object, name: str) -> np.ndarray:
    if np.iscomplexobj(positions):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    raw = np.asarray(positions)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        msg = f"{name} must contain real numeric values, got dtype {raw.dtype}"
        raise ValueError(msg)
    return raw


def _pairwise_nuclear_repulsion(
    atomic_numbers: tuple[int, ...],
    positions_bohr: np.ndarray,
) -> float:
    n_atoms = len(atomic_numbers)
    if n_atoms < 2:
        return 0.0
    iu, ju = np.triu_indices(n_atoms, k=1)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        deltas = positions_bohr[iu] - positions_bohr[ju]
        dists = np.linalg.norm(deltas, axis=1)
        if np.any(dists == 0.0):
            msg = "Coincident nuclei are not allowed"
            raise ValueError(msg)
        if not np.all(np.isfinite(dists)):
            msg = "pairwise nuclear distances must be finite"
            raise ValueError(msg)
        z = np.asarray(atomic_numbers, dtype=np.float64)
        energy = float(np.sum((z[iu] * z[ju]) / dists))
    if not np.isfinite(energy):
        msg = "nuclear repulsion energy must be finite"
        raise ValueError(msg)
    return energy


@dataclass(frozen=True)
class MolecularSystem:
    """Immutable molecular geometry in atomic units (Bohr).

    Attributes:
        symbols: Canonical element symbols, one per atom.
        atomic_numbers: Positive integer nuclear charges, one per atom.
        positions_bohr: Read-only contiguous ``(n_atoms, 3)`` float64 nuclear
            coordinates in Bohr.
        charge: Net molecular charge in elementary charge units.
        spin: Spin excess ``N_alpha - N_beta``.
    """

    symbols: tuple[str, ...]
    atomic_numbers: tuple[int, ...]
    positions_bohr: np.ndarray
    charge: int = 0
    spin: int = 0

    def __post_init__(self) -> None:
        charge = _require_int(self.charge, "charge")
        spin = _require_int(self.spin, "spin")
        if spin < 0:
            msg = f"spin must be nonnegative, got {spin}"
            raise ValueError(msg)

        if isinstance(self.symbols, (str, bytes)):
            msg = "symbols must be a sequence of element symbols, not a bare string or bytes"
            raise ValueError(msg)
        if isinstance(self.atomic_numbers, (str, bytes)):
            msg = "atomic_numbers must be a sequence of integers, not a bare string or bytes"
            raise ValueError(msg)
        raw_symbols = tuple(self.symbols)
        raw_numbers = tuple(self.atomic_numbers)
        if not raw_symbols:
            msg = "MolecularSystem requires at least one atom"
            raise ValueError(msg)
        if len(raw_symbols) != len(raw_numbers):
            msg = "symbols and atomic_numbers must have matching lengths"
            raise ValueError(msg)

        symbols: list[str] = []
        numbers: list[int] = []
        for raw_sym, raw_z in zip(raw_symbols, raw_numbers, strict=True):
            symbol = _normalize_symbol(raw_sym)
            z = _require_int(raw_z, "atomic_number")
            if z < 1 or z >= len(_ELEMENT_SYMBOLS):
                msg = f"atomic_number out of supported range [1, {len(_ELEMENT_SYMBOLS) - 1}]: {z}"
                raise ValueError(msg)
            if _ELEMENT_SYMBOLS[z] != symbol:
                msg = f"symbol {symbol!r} does not match atomic number {z}"
                raise ValueError(msg)
            symbols.append(symbol)
            numbers.append(z)

        raw_coords = _validate_real_numeric_positions(self.positions_bohr, "positions_bohr")
        coords = np.array(raw_coords, dtype=np.float64, copy=True, order="C")
        if coords.shape != (len(symbols), 3):
            msg = f"positions_bohr must have shape {(len(symbols), 3)}, got {coords.shape}"
            raise ValueError(msg)
        if not np.all(np.isfinite(coords)):
            msg = "positions_bohr must contain only finite values"
            raise ValueError(msg)
        coords.setflags(write=False)

        norm_symbols = tuple(symbols)
        norm_numbers = tuple(numbers)
        n_electrons = sum(norm_numbers) - charge
        if n_electrons < 1:
            msg = f"n_electrons must be at least 1, got {n_electrons}"
            raise ValueError(msg)
        if spin > n_electrons:
            msg = f"spin ({spin}) cannot exceed n_electrons ({n_electrons})"
            raise ValueError(msg)
        if (n_electrons - spin) % 2 != 0:
            msg = f"n_electrons ({n_electrons}) and spin ({spin}) have inconsistent parity"
            raise ValueError(msg)

        _pairwise_nuclear_repulsion(norm_numbers, coords)

        object.__setattr__(self, "symbols", norm_symbols)
        object.__setattr__(self, "atomic_numbers", norm_numbers)
        object.__setattr__(self, "positions_bohr", coords)
        object.__setattr__(self, "charge", charge)
        object.__setattr__(self, "spin", spin)

    def __eq__(self, other: object) -> bool:
        """Compare two `MolecularSystem` instances by exact value equality."""

        if not isinstance(other, MolecularSystem):
            return NotImplemented
        return (
            self.symbols == other.symbols
            and self.atomic_numbers == other.atomic_numbers
            and self.charge == other.charge
            and self.spin == other.spin
            and np.array_equal(self.positions_bohr, other.positions_bohr)
        )

    @property
    def n_atoms(self) -> int:
        """Return the number of nuclei in the system."""

        return len(self.atomic_numbers)

    @property
    def n_electrons(self) -> int:
        """Return the total electron count ``sum(Z) - charge``."""

        return sum(self.atomic_numbers) - self.charge

    @property
    def nuclear_repulsion_energy(self) -> float:
        """Return the pairwise nuclear repulsion energy in Hartree."""

        return _pairwise_nuclear_repulsion(self.atomic_numbers, self.positions_bohr)

    @classmethod
    def from_positions(
        cls,
        symbols_or_numbers: Sequence[str | int | np.integer],
        positions: Sequence[Sequence[float]] | np.ndarray,
        *,
        charge: int = 0,
        spin: int = 0,
        unit: str = "bohr",
    ) -> MolecularSystem:
        """Build a `MolecularSystem` from element identifiers and coordinates.

        Args:
            symbols_or_numbers: Sequence of element symbols or atomic numbers.
            positions: ``(n_atoms, 3)`` array-like nuclear coordinates.
            charge: Net molecular charge. Defaults to ``0``.
            spin: Spin excess ``N_alpha - N_beta``. Defaults to ``0``.
            unit: Coordinate unit, either ``"bohr"`` or ``"angstrom"``. Coordinates
                in ``"bohr"`` are preserved exactly without unit conversion.

        Returns:
            A validated `MolecularSystem` in Bohr.

        Raises:
            ValueError: If ``unit``, elements, coordinates, or electron counts are
                invalid.
        """

        if not isinstance(unit, str):
            msg = f"unit must be 'bohr' or 'angstrom', got {unit!r}"
            raise ValueError(msg)
        unit_key = unit.strip().lower()
        if unit_key not in {"bohr", "angstrom"}:
            msg = f"unit must be 'bohr' or 'angstrom', got {unit!r}"
            raise ValueError(msg)
        if isinstance(symbols_or_numbers, (str, bytes)):
            msg = (
                "symbols_or_numbers must be a sequence of element identifiers, "
                "not a bare string or bytes"
            )
            raise ValueError(msg)
        resolved = [_resolve_element(item) for item in symbols_or_numbers]
        if not resolved:
            msg = "MolecularSystem requires at least one atom"
            raise ValueError(msg)
        symbols = tuple(sym for sym, _ in resolved)
        numbers = tuple(z for _, z in resolved)

        raw_coords = _validate_real_numeric_positions(positions, "positions")
        coords = np.asarray(raw_coords, dtype=np.float64)
        if unit_key == "angstrom":
            with np.errstate(over="ignore"):
                coords = coords / BOHR_TO_ANGSTROM
        return cls(
            symbols=symbols,
            atomic_numbers=numbers,
            positions_bohr=coords,
            charge=charge,
            spin=spin,
        )

    @classmethod
    def from_atoms(
        cls,
        atoms: Atoms,
        *,
        charge: int = 0,
        spin: int = 0,
        unit: str = "angstrom",
    ) -> MolecularSystem:
        """Build a `MolecularSystem` from an `Atoms` collection.

        Args:
            atoms: `Atoms` instance supplying chemical symbols and positions.
            charge: Net molecular charge. Defaults to ``0``.
            spin: Spin excess ``N_alpha - N_beta``. Defaults to ``0``.
            unit: Coordinate unit of ``atoms.positions``, either ``"angstrom"`` or
                ``"bohr"``. Defaults to ``"angstrom"``.

        Returns:
            A validated `MolecularSystem` in Bohr.

        Raises:
            ValueError: If ``unit``, symbols, positions, charge, or spin are
                invalid.
        """

        coords = np.asarray(atoms.positions)
        return cls.from_positions(
            atoms.symbols,
            coords,
            charge=charge,
            spin=spin,
            unit=unit,
        )
