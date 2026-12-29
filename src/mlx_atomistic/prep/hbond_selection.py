"""Fixed-topology geometric hydrogen-bond site selection from a prepared system."""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.prep.builder._chemistry import (
    COVALENT_RADII,
    SYMBOL_TO_Z,
    Z_TO_SYMBOL,
)
from mlx_atomistic.prep.mlmm import _covalent_edges
from mlx_atomistic.prep.schema import PreparedSystem

_NET_CHARGE_TOLERANCE = 1.0e-4
_UNRESOLVED_ISOTOPE_LABELS = frozenset({"D", "T", "2H", "3H"})
_LENGTH_UNIT_SCALES: dict[str, tuple[str, float]] = {
    "angstrom": ("angstrom", 1.0),
    "nanometer": ("nm", 10.0),
    "nm": ("nm", 10.0),
}
_STRIPPED_PROTOCOL_KEYS = ("mlmm", "covalent_mlmm")


def _require_nonbool_int(value: object, *, label: str) -> int:
    """Validate that ``value`` is an integer scalar and not a boolean."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        msg = f"{label} must be an integer, got {value!r}"
        raise ValueError(msg)
    return int(value)


def _readonly_i64(array: np.ndarray, *, shape: tuple[int, ...]) -> np.ndarray:
    """Return an immutable contiguous ``int64`` copy with ``shape``."""
    out = np.array(array, dtype=np.int64, copy=True).reshape(shape)
    out.flags.writeable = False
    return out


def _readonly_str_1d(values: Sequence[str], *, length: int) -> np.ndarray:
    """Return an immutable 1D Unicode NumPy array of ``length``."""
    out = np.array(list(values), dtype=str, copy=True).reshape((length,))
    out.flags.writeable = False
    return out


def _peek_1d_count(values: object, *, label: str) -> int:
    """Inspect a 1D index sequence length before full copy and validation."""
    if isinstance(values, (str, bytes)):
        msg = f"{label} must be a 1D sequence of integer atom indices, not {type(values).__name__}"
        raise ValueError(msg)
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            msg = f"{label} must be a 1D sequence of integer atom indices, got ndim={values.ndim}"
            raise ValueError(msg)
        return int(values.shape[0])
    if isinstance(values, Collection):
        return len(values)
    msg = f"{label} must be a finite 1D sequence or collection of integer atom indices"
    raise ValueError(msg)


def _peek_row_count(value: object) -> int:
    """Return a non-negative row count estimate without copying ``value``."""
    shape = getattr(value, "shape", None)
    if isinstance(shape, tuple) and len(shape) >= 1:
        return max(0, int(shape[0]))
    if isinstance(value, Collection) and not isinstance(value, (str, bytes)):
        return len(value)
    return 0


def _forecast_selection_bytes(
    *,
    n_atoms: int,
    n_bonds: int,
    n_constraints: int,
    n_angles: int,
    n_extra: int,
    n_excluded: int,
) -> int:
    """Estimate peak simultaneously live temporary and retained bytes."""
    atoms = max(n_atoms, 1)
    # Covers normalized symbols, mass/charge float64 views, component masks,
    # degree/parent counters, immutable label tables, and output selectors.
    atom_bytes = 384 * atoms
    # Covers connectivity recovery temporaries across bonds, constraints, and angles.
    graph_bytes = 256 * (n_bonds + n_constraints + n_angles)
    override_bytes = 32 * (n_extra + n_excluded)
    return 65_536 + atom_bytes + graph_bytes + override_bytes


def _classify_atom_symbol(
    raw: object,
    *,
    index: int | None = None,
    require_known: bool = False,
) -> str:
    """Normalize an element symbol, rejecting unresolved isotopes and optionally unknown tokens."""
    where = "" if index is None else f" at atom {index}"
    if not isinstance(raw, str):
        msg = f"element symbol{where} must be a string, got {raw!r}"
        raise ValueError(msg)
    token = raw.strip()
    if not token:
        if require_known:
            msg = f"missing or empty element symbol{where}"
            raise ValueError(msg)
        return ""
    upper = token.upper()
    if upper in _UNRESOLVED_ISOTOPE_LABELS:
        msg = (
            f"unresolved hydrogen isotope label {raw!r}{where}, "
            "only explicit 'H' is supported"
        )
        raise ValueError(msg)
    atomic_number = SYMBOL_TO_Z.get(upper)
    if atomic_number is None:
        if require_known:
            msg = f"unknown element symbol {raw!r}{where}"
            raise ValueError(msg)
        return ""
    return Z_TO_SYMBOL[atomic_number]


def _normalize_donor_elements(
    donor_elements: Collection[str],
) -> tuple[str, ...]:
    """Validate and canonicalize ``donor_elements``."""
    if isinstance(donor_elements, (str, bytes)) or not isinstance(donor_elements, Collection):
        msg = "donor_elements must be a collection of element symbols, not a bare string"
        raise ValueError(msg)
    normalized: set[str] = set()
    for raw in donor_elements:
        sym = _classify_atom_symbol(raw, require_known=True)
        if sym == "H":
            raise ValueError("'H' cannot be selected as a heavy donor element")
        if sym not in COVALENT_RADII:
            msg = f"donor element {sym!r} lacks a covalent radius for X-H bond validation"
            raise ValueError(msg)
        normalized.add(sym)
    return tuple(sorted(normalized))


def _resolve_length_unit(units: Mapping[str, Any]) -> tuple[str, float]:
    """Validate physical coordinate and length units from prepared metadata."""
    coord_raw = units.get("coordinates")
    len_raw = units.get("length")
    has_coord = coord_raw is not None and str(coord_raw).strip() != ""
    has_len = len_raw is not None and str(len_raw).strip() != ""
    if not has_coord and not has_len:
        msg = (
            "prepared.metadata.units must define 'coordinates' or 'length' "
            "in 'angstrom' or 'nanometer'/'nm'"
        )
        raise ValueError(msg)

    resolved: list[tuple[str, float]] = []
    for key, present, raw in (
        ("coordinates", has_coord, coord_raw),
        ("length", has_len, len_raw),
    ):
        if not present:
            continue
        if not isinstance(raw, str):
            msg = f"prepared.metadata.units[{key!r}] must be a string, got {raw!r}"
            raise ValueError(msg)
        entry = _LENGTH_UNIT_SCALES.get(raw.strip().lower())
        if entry is None:
            msg = (
                f"unsupported or reduced unit {key}={raw!r}, "
                "expected 'angstrom' or 'nanometer'/'nm'"
            )
            raise ValueError(msg)
        resolved.append(entry)

    if len(resolved) == 2 and resolved[0][1] != resolved[1][1]:
        msg = (
            f"conflicting length units coordinates={coord_raw!r} "
            f"and length={len_raw!r} in prepared.metadata.units"
        )
        raise ValueError(msg)

    return resolved[0]


def _validate_override_indices(
    indices: Collection[int] | np.ndarray,
    *,
    n_atoms: int,
    symbols: Sequence[str],
    label: str,
) -> np.ndarray:
    """Validate explicit acceptor override indices and return sorted unique int64 IDs."""
    if isinstance(indices, np.ndarray):
        if indices.ndim != 1:
            msg = f"{label} must be 1D, got shape {tuple(indices.shape)}"
            raise ValueError(msg)
        if indices.size == 0:
            return np.empty((0,), dtype=np.int64)
        if indices.dtype.kind == "b" or not np.issubdtype(indices.dtype, np.integer):
            msg = f"{label} must contain integer atom indices, got dtype {indices.dtype}"
            raise ValueError(msg)
        arr = indices.astype(np.int64, copy=False)
    else:
        items = list(indices)
        if not items:
            return np.empty((0,), dtype=np.int64)
        validated = [_require_nonbool_int(item, label=label) for item in items]
        arr = np.asarray(validated, dtype=np.int64)

    out_of_range = arr[(arr < 0) | (arr >= n_atoms)]
    if out_of_range.size:
        bad = int(out_of_range[0])
        msg = f"{label} index {bad} lies outside [0, {n_atoms})"
        raise ValueError(msg)

    unique = np.unique(arr)
    bad_unknown = [int(idx) for idx in unique.tolist() if not symbols[int(idx)]]
    if bad_unknown:
        msg = f"{label} selects atoms with unknown element chemistry: {bad_unknown[:8]}"
        raise ValueError(msg)
    bad_h = [int(idx) for idx in unique.tolist() if symbols[int(idx)] == "H"]
    if bad_h:
        msg = f"{label} cannot include hydrogen atom indices: {bad_h[:8]}"
        raise ValueError(msg)
    return unique


def _validate_component_masks(
    prepared: PreparedSystem,
    *,
    n_atoms: int,
) -> tuple[np.ndarray, bool, np.ndarray, bool]:
    """Validate component masks and ensure water and ion selections are disjoint."""
    solute: dict[str, np.ndarray] = {}
    for name in ("ligand_mask", "receptor_mask"):
        raw = np.asarray(getattr(prepared, name))
        if raw.shape != (n_atoms,) or raw.dtype.kind != "b":
            msg = f"{name} must be a boolean array of shape ({n_atoms},)"
            raise ValueError(msg)
        solute[name] = raw

    optional: dict[str, tuple[np.ndarray, bool]] = {}
    for name in ("water_mask", "ion_mask", "lipid_mask"):
        raw = np.asarray(getattr(prepared, name))
        if raw.size == 0:
            if raw.ndim != 1:
                msg = f"{name} must be empty 1D or have shape ({n_atoms},)"
                raise ValueError(msg)
            optional[name] = (np.zeros((n_atoms,), dtype=bool), False)
        else:
            if raw.shape != (n_atoms,) or raw.dtype.kind != "b":
                msg = f"{name} must be a boolean array of shape ({n_atoms},)"
                raise ValueError(msg)
            optional[name] = (raw, True)

    water_mask, water_supplied = optional["water_mask"]
    ion_mask, ion_supplied = optional["ion_mask"]
    lipid_mask, lipid_supplied = optional["lipid_mask"]

    checks: list[tuple[str, np.ndarray, str, np.ndarray]] = []
    if water_supplied and ion_supplied:
        checks.append(("water_mask", water_mask, "ion_mask", ion_mask))
    if water_supplied:
        checks.append(("water_mask", water_mask, "ligand_mask", solute["ligand_mask"]))
        checks.append(("water_mask", water_mask, "receptor_mask", solute["receptor_mask"]))
        if lipid_supplied:
            checks.append(("water_mask", water_mask, "lipid_mask", lipid_mask))
    if ion_supplied:
        checks.append(("ion_mask", ion_mask, "ligand_mask", solute["ligand_mask"]))
        checks.append(("ion_mask", ion_mask, "receptor_mask", solute["receptor_mask"]))
        if lipid_supplied:
            checks.append(("ion_mask", ion_mask, "lipid_mask", lipid_mask))

    for left_name, left_mask, right_name, right_mask in checks:
        overlap = np.flatnonzero(left_mask & right_mask)
        if overlap.size:
            preview = [int(i) for i in overlap[:8]]
            msg = f"conflicting {left_name} and {right_name} at atom indices {preview}"
            raise ValueError(msg)

    return water_mask, water_supplied, ion_mask, ion_supplied


def _topology_sha256(
    *,
    n_atoms: int,
    symbols: Sequence[str],
    chain_ids: np.ndarray,
    residue_ids: np.ndarray,
    atom_names: np.ndarray,
    xh_pairs: np.ndarray,
) -> str:
    """Compute a stable SHA-256 identity digest over atom labels and X-H connectivity."""
    digest = hashlib.sha256()
    digest.update(f"n_atoms={n_atoms}|".encode())
    digest.update("\0".join(symbols).encode())
    digest.update(b"|")
    digest.update("\0".join(chain_ids.tolist()).encode())
    digest.update(b"|")
    digest.update(np.ascontiguousarray(residue_ids, dtype=np.int64).tobytes())
    digest.update(b"|")
    digest.update("\0".join(atom_names.tolist()).encode())
    digest.update(b"|")
    digest.update(np.ascontiguousarray(xh_pairs, dtype=np.int64).tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class HBondSelection:
    """Immutable fixed-topology hydrogen-bond site selection from a prepared system.

    Attributes:
        donor_hydrogen_pairs: Read-only ``int64`` array of shape ``(D, 2)``
            containing sorted unique ``(donor_index, hydrogen_index)`` pairs.
        acceptors: Read-only ``int64`` array of shape ``(A,)`` containing sorted
            unique heavy acceptor candidate indices.
        water_oxygens: Read-only ``int64`` array of shape ``(W,)`` containing
            sorted unique verified water oxygen indices when ``water_mask`` was
            supplied, or ``None`` when ``water_mask`` was absent.
        n_atoms: Total number of atoms in the bound topology.
        role_policy: Descriptive string summarizing the geometric role policy,
            selected donor and acceptor elements, ion filtering, and overrides.
        donor_elements: Canonical sorted tuple of heavy donor element symbols.
        acceptor_elements: Canonical tuple of automatic acceptor element symbols.
        role_counts: Immutable mapping of site and override counts.
        provenance: Immutable mapping recording source metadata and topology hash.
    """

    donor_hydrogen_pairs: np.ndarray
    acceptors: np.ndarray
    water_oxygens: np.ndarray | None
    n_atoms: int
    role_policy: str
    donor_elements: tuple[str, ...] = ("N", "O")
    acceptor_elements: tuple[str, ...] = ("O",)
    role_counts: Mapping[str, int] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    _chain_ids: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=str),
        repr=False,
        compare=False,
    )
    _residue_ids: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=np.int64),
        repr=False,
        compare=False,
    )
    _atom_names: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=str),
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        """Freeze array buffers and metadata mappings against in-place mutation."""
        atom_count = _require_nonbool_int(self.n_atoms, label="n_atoms")
        if atom_count <= 0:
            raise ValueError("n_atoms must be positive")

        dh = np.asarray(self.donor_hydrogen_pairs)
        if dh.ndim != 2 or dh.shape[1] != 2:
            raise ValueError("donor_hydrogen_pairs must have shape (n_dh, 2)")
        acc = np.asarray(self.acceptors)
        if acc.ndim != 1:
            raise ValueError("acceptors must be 1D")

        object.__setattr__(self, "n_atoms", atom_count)
        object.__setattr__(
            self,
            "donor_hydrogen_pairs",
            _readonly_i64(dh, shape=(dh.shape[0], 2)),
        )
        object.__setattr__(
            self,
            "acceptors",
            _readonly_i64(acc, shape=(acc.shape[0],)),
        )
        if self.water_oxygens is not None:
            waters = np.asarray(self.water_oxygens)
            if waters.ndim != 1:
                raise ValueError("water_oxygens must be 1D or None")
            object.__setattr__(
                self,
                "water_oxygens",
                _readonly_i64(waters, shape=(waters.shape[0],)),
            )

        object.__setattr__(self, "donor_elements", tuple(self.donor_elements))
        object.__setattr__(self, "acceptor_elements", tuple(self.acceptor_elements))
        object.__setattr__(
            self,
            "role_counts",
            MappingProxyType({str(k): int(v) for k, v in dict(self.role_counts).items()}),
        )
        object.__setattr__(
            self,
            "provenance",
            MappingProxyType(dict(self.provenance)),
        )

        chains = np.asarray(self._chain_ids, dtype=str)
        res_ids = np.asarray(self._residue_ids, dtype=np.int64)
        names = np.asarray(self._atom_names, dtype=str)
        if chains.size:
            object.__setattr__(
                self,
                "_chain_ids",
                _readonly_str_1d(chains.tolist(), length=atom_count),
            )
        if res_ids.size:
            object.__setattr__(
                self,
                "_residue_ids",
                _readonly_i64(res_ids, shape=(atom_count,)),
            )
        if names.size:
            object.__setattr__(
                self,
                "_atom_names",
                _readonly_str_1d(names.tolist(), length=atom_count),
            )

    def atom(
        self,
        chain: str | None = None,
        residue_id: int | None = None,
        atom_name: str | None = None,
    ) -> int:
        """Look up a single global atom index by chain, residue number, and atom name.

        Args:
            chain: Chain identifier string, or ``None`` to match across chains
                when the residue and atom name are globally unique.
            residue_id: Integer residue identifier.
            atom_name: Atom name within the residue.

        Returns:
            Unique zero-based integer atom index.

        Raises:
            ValueError: If arguments are malformed, no atom matches the label,
                or multiple atoms share the same label.
        """
        if self._atom_names.size != self.n_atoms or self._residue_ids.size != self.n_atoms:
            raise ValueError("HBondSelection does not contain per-atom label tables")
        if residue_id is None:
            raise ValueError("residue_id is required")
        res_num = _require_nonbool_int(residue_id, label="residue_id")
        if atom_name is None or not isinstance(atom_name, str) or not atom_name.strip():
            msg = f"atom_name must be a non-empty string, got {atom_name!r}"
            raise ValueError(msg)
        target_name = atom_name.strip()

        mask = (self._residue_ids == res_num) & (self._atom_names == target_name)
        if chain is not None:
            if not isinstance(chain, str):
                msg = f"chain must be a string or None, got {chain!r}"
                raise ValueError(msg)
            mask = mask & (self._chain_ids == chain.strip())

        matches = np.flatnonzero(mask)
        chain_desc = "*" if chain is None else repr(chain.strip())
        if matches.size == 0:
            msg = (
                f"no atom matches chain={chain_desc}, "
                f"residue_id={res_num}, atom_name={target_name!r}"
            )
            raise ValueError(msg)
        if matches.size > 1:
            ids_preview = [int(idx) for idx in matches[:16]]
            suffix = "" if matches.size <= 16 else f" (first 16 of {matches.size})"
            msg = (
                f"ambiguous atom label chain={chain_desc}, residue_id={res_num}, "
                f"atom_name={target_name!r} matched {matches.size} atoms: "
                f"{ids_preview}{suffix}"
            )
            raise ValueError(msg)
        return int(matches[0])

    def query(self, **kwargs: Any) -> Any:
        """Construct an `HBondPathQuery` forwarding this selection's bound roles.

        Args:
            **kwargs: Query configuration such as ``target``, ``sources``,
                ``kind``, ``min_edges``, ``max_edges``, ``distance_cutoff``,
                ``angle_cutoff_deg``, ``distance_mode``, and search limits.

        Returns:
            Configured `HBondPathQuery` bound to these topology selectors.
        """
        from ..hbond_paths import HBondPathQuery

        return HBondPathQuery(
            donor_hydrogen_pairs=self.donor_hydrogen_pairs,
            acceptors=self.acceptors,
            water_oxygens=self.water_oxygens,
            n_atoms=self.n_atoms,
            role_policy=self.role_policy,
            **kwargs,
        )


def hbond_selection_from_prepared(
    prepared: PreparedSystem,
    *,
    donor_elements: Collection[str] = ("N", "O"),
    extra_acceptors: Collection[int] | np.ndarray = (),
    excluded_acceptors: Collection[int] | np.ndarray = (),
    memory_budget_bytes: int | None = None,
) -> HBondSelection:
    """Extract fixed-topology geometric hydrogen-bond candidates from a prepared system.

    Recovers covalent connectivity from harmonic bond and distance constraint
    equilibrium lengths, excluding rigid-water ``H-H`` legs and ``1-3``
    Urey-Bradley springs. Defaults to ``N-H`` and ``O-H`` donors and oxygen
    acceptor candidates while excluding flagged ions and avoiding automatic
    nitrogen acceptors. Recognizes water molecules as neutral isolated
    three-real-atom ``O + 2 H`` components, cross-checks a supplied
    ``water_mask``, and treats an absent ``water_mask`` as unknown.

    Args:
        prepared: Intact `PreparedSystem` prior to ML/MM or QM internal-term
            stripping, without virtual sites or zero-mass dummy atoms.
        donor_elements: Heavy element symbols eligible as automatic covalent
            hydrogen-bond donors. Defaults to ``("N", "O")``.
        extra_acceptors: Explicit zero-based heavy atom indices added to the
            oxygen acceptor candidate set.
        excluded_acceptors: Explicit zero-based heavy atom indices removed from
            the automatic oxygen acceptor candidate set.
        memory_budget_bytes: Optional upper bound in bytes for selector binding
            working and retained memory.

    Returns:
        Immutable `HBondSelection` containing sorted unique ``int64`` selector
        arrays, atom count, role policy, provenance, and label lookup.

    Raises:
        ValueError: If ``prepared`` is stripped, uses unknown or reduced length
            units, contains virtual or zero-mass sites, has unresolved isotope
            labels or unknown chemistry at a selected site, has missing or
            conflicting hydrogen parents, has disagreeing component masks, or
            receives invalid override indices.
        MemoryError: If ``memory_budget_bytes`` or shared compute admission
            refuses the projected working set before allocation.
    """
    if not isinstance(prepared, PreparedSystem):
        msg = f"prepared must be a PreparedSystem, got {type(prepared).__name__}"
        raise ValueError(msg)

    budget: int | None = None
    if memory_budget_bytes is not None:
        budget = _require_nonbool_int(memory_budget_bytes, label="memory_budget_bytes")
        if budget <= 0:
            raise ValueError("memory_budget_bytes must be positive")

    n_extra_peek = _peek_1d_count(extra_acceptors, label="extra_acceptors")
    n_excl_peek = _peek_1d_count(excluded_acceptors, label="excluded_acceptors")
    n_atoms_peek = _peek_row_count(getattr(prepared, "positions", None))
    n_bonds_peek = _peek_row_count(getattr(prepared, "bonds", None))
    n_constraints_peek = _peek_row_count(getattr(prepared, "constraints", None))
    n_angles_peek = _peek_row_count(getattr(prepared, "angles", None))

    forecast_bytes = _forecast_selection_bytes(
        n_atoms=n_atoms_peek,
        n_bonds=n_bonds_peek,
        n_constraints=n_constraints_peek,
        n_angles=n_angles_peek,
        n_extra=n_extra_peek,
        n_excluded=n_excl_peek,
    )
    if budget is not None and forecast_bytes > budget:
        msg = (
            f"hbond selection forecast ({forecast_bytes:,} bytes) exceeds "
            f"memory_budget_bytes ({budget:,} bytes)"
        )
        raise MemoryError(msg)
    _admission.admit(additional_bytes=forecast_bytes)

    donor_elems = _normalize_donor_elements(donor_elements)
    prepared.validate()
    n_atoms = prepared.atom_count

    protocol_meta = prepared.metadata.protocol_metadata
    for strip_key in _STRIPPED_PROTOCOL_KEYS:
        if strip_key in protocol_meta:
            msg = (
                "hbond_selection_from_prepared requires an intact PreparedSystem "
                f"before internal-term stripping (found protocol_metadata[{strip_key!r}])"
            )
            raise ValueError(msg)

    compat = prepared.metadata.compatibility_report
    if (
        np.asarray(prepared.virtual_site_parent_atoms).size > 0
        or np.asarray(prepared.virtual_site_weights).size > 0
        or np.asarray(prepared.virtual_site_types).size > 0
        or bool(compat.get("virtual_sites_present"))
        or int(compat.get("virtual_site_count", 0) or 0) > 0
    ):
        raise ValueError(
            "virtual-site systems are not supported until a tested live-frame index mapping exists"
        )

    masses = np.asarray(prepared.masses, dtype=np.float64)
    bad_masses = np.flatnonzero(~np.isfinite(masses) | (masses <= 0.0))
    if bad_masses.size:
        preview = [int(i) for i in bad_masses[:8]]
        msg = f"all atoms must have finite positive masses, invalid or zero-mass sites at {preview}"
        raise ValueError(msg)

    charges = np.asarray(prepared.charges, dtype=np.float64)
    if not np.all(np.isfinite(charges)):
        raise ValueError("prepared.charges values must be finite")

    length_unit_label, to_angstrom = _resolve_length_unit(prepared.metadata.units)
    water_mask, water_supplied, ion_mask, ion_supplied = _validate_component_masks(
        prepared,
        n_atoms=n_atoms,
    )

    raw_symbols = np.asarray(prepared.symbols)
    if raw_symbols.dtype.kind not in {"U", "S", "O"}:
        msg = f"prepared.symbols must contain string element symbols, got dtype {raw_symbols.dtype}"
        raise ValueError(msg)
    norm_symbols = [
        _classify_atom_symbol(
            item if isinstance(item, str) else (item.decode() if isinstance(item, bytes) else item),
            index=idx,
            require_known=False,
        )
        for idx, item in enumerate(raw_symbols.tolist())
    ]

    extra_ids = _validate_override_indices(
        extra_acceptors,
        n_atoms=n_atoms,
        symbols=norm_symbols,
        label="extra_acceptors",
    )
    excluded_ids = _validate_override_indices(
        excluded_acceptors,
        n_atoms=n_atoms,
        symbols=norm_symbols,
        label="excluded_acceptors",
    )
    overlap_overrides = np.intersect1d(extra_ids, excluded_ids, assume_unique=True)
    if overlap_overrides.size:
        preview = [int(i) for i in overlap_overrides[:8]]
        msg = f"conflicting extra_acceptors and excluded_acceptors for atom indices {preview}"
        raise ValueError(msg)

    edges = _covalent_edges(
        prepared,
        strict_xh=True,
        symbols=norm_symbols,
        to_angstrom=to_angstrom,
    )

    mol_ids_raw = np.asarray(prepared.molecule_ids)
    mol_size_per_atom: np.ndarray | None = None
    if mol_ids_raw.size > 0:
        mol_ids = mol_ids_raw.astype(np.int64, copy=False)
        if edges.size > 0 and np.any(mol_ids[edges[:, 0]] != mol_ids[edges[:, 1]]):
            raise ValueError("recovered covalent bond crosses distinct molecule_ids")
        _, mol_inv, mol_counts = np.unique(mol_ids, return_inverse=True, return_counts=True)
        mol_size_per_atom = mol_counts[mol_inv]

    is_h = np.asarray([sym == "H" for sym in norm_symbols], dtype=bool)
    is_o = np.asarray([sym == "O" for sym in norm_symbols], dtype=bool)

    if edges.size > 0:
        if np.any(is_h[edges[:, 0]] & is_h[edges[:, 1]]):
            raise ValueError("recovered covalent graph contains an H-H bond")
        xh_edge_mask = is_h[edges[:, 0]] ^ is_h[edges[:, 1]]
        xh_edges = edges[xh_edge_mask]
        parents_col = np.where(is_h[xh_edges[:, 0]], xh_edges[:, 1], xh_edges[:, 0])
        hyds_col = np.where(is_h[xh_edges[:, 0]], xh_edges[:, 0], xh_edges[:, 1])
        total_degree = np.bincount(edges.ravel(), minlength=n_atoms)
    else:
        parents_col = np.empty((0,), dtype=np.int64)
        hyds_col = np.empty((0,), dtype=np.int64)
        total_degree = np.zeros((n_atoms,), dtype=np.int64)

    bad_parent_chem = [int(p) for p in parents_col.tolist() if not norm_symbols[int(p)]]
    if bad_parent_chem:
        msg = f"hydrogen parent atoms have unknown element chemistry: {bad_parent_chem[:8]}"
        raise ValueError(msg)

    h_parent_counts = np.bincount(hyds_col, minlength=n_atoms)
    missing_h = np.flatnonzero(is_h & (h_parent_counts == 0))
    if missing_h.size:
        preview = [int(i) for i in missing_h[:8]]
        msg = f"hydrogen atoms missing a covalent heavy parent: {preview}"
        raise ValueError(msg)
    dual_h = np.flatnonzero(is_h & (h_parent_counts > 1))
    if dual_h.size:
        h0 = int(dual_h[0])
        conflicting = sorted(int(p) for p in parents_col[hyds_col == h0].tolist())
        msg = f"hydrogen atom {h0} has multiple covalent heavy parents: {conflicting}"
        raise ValueError(msg)

    if parents_col.size:
        xh_order = np.lexsort((hyds_col, parents_col))
        all_xh_pairs = np.stack([parents_col[xh_order], hyds_col[xh_order]], axis=1)
    else:
        all_xh_pairs = np.empty((0, 2), dtype=np.int64)

    h_child_count = np.bincount(parents_col, minlength=n_atoms)
    h_charge_sum = np.bincount(
        parents_col,
        weights=charges[hyds_col] if hyds_col.size else None,
        minlength=n_atoms,
    )
    iso_oh2 = is_o & (total_degree == 2) & (h_child_count == 2)
    if mol_size_per_atom is not None:
        iso_oh2 = iso_oh2 & (mol_size_per_atom == 3)

    water_o_mask = iso_oh2 & (np.abs(charges + h_charge_sum) <= _NET_CHARGE_TOLERANCE)
    topo_water_mask = water_o_mask.copy()
    if hyds_col.size:
        topo_water_mask[hyds_col[water_o_mask[parents_col]]] = True

    if ion_supplied and np.any(ion_mask & topo_water_mask):
        bad_ion_water = [int(i) for i in np.flatnonzero(ion_mask & topo_water_mask)[:8]]
        msg = f"conflicting ion_mask marks neutral water atoms at indices {bad_ion_water}"
        raise ValueError(msg)

    water_oxygens: np.ndarray | None
    if water_supplied:
        if not np.array_equal(water_mask, topo_water_mask):
            masked_nonwater = np.flatnonzero(water_mask & ~topo_water_mask)
            unmasked_water = np.flatnonzero(topo_water_mask & ~water_mask)
            details: list[str] = []
            if masked_nonwater.size:
                preview = [int(i) for i in masked_nonwater[:8]]
                details.append(f"water_mask marks non-water atoms {preview}")
            if unmasked_water.size:
                preview = [int(i) for i in unmasked_water[:8]]
                details.append(f"water_mask omits neutral H2O atoms {preview}")
            msg = "supplied water_mask disagrees with neutral 3-atom H2O topology: " + ", ".join(
                details
            )
            raise ValueError(msg)
        water_oxygens = np.flatnonzero(water_o_mask).astype(np.int64, copy=False)
    else:
        water_oxygens = None

    donor_elem_set = set(donor_elems)
    if all_xh_pairs.shape[0] > 0 and donor_elem_set:
        donor_sym_ok = np.asarray(
            [norm_symbols[int(d)] in donor_elem_set for d in all_xh_pairs[:, 0].tolist()],
            dtype=bool,
        )
        not_ion_pair = (~ion_mask[all_xh_pairs[:, 0]]) & (~ion_mask[all_xh_pairs[:, 1]])
        donor_hydrogen_pairs = all_xh_pairs[donor_sym_ok & not_ion_pair]
    else:
        donor_hydrogen_pairs = np.empty((0, 2), dtype=np.int64)

    auto_acceptors = np.flatnonzero(is_o & ~ion_mask).astype(np.int64, copy=False)
    combined_acceptors = np.union1d(auto_acceptors, extra_ids)
    if excluded_ids.size:
        combined_acceptors = np.setdiff1d(combined_acceptors, excluded_ids, assume_unique=True)

    chain_ids_clean = _readonly_str_1d(
        [str(item).strip() for item in np.asarray(prepared.chain_ids).tolist()],
        length=n_atoms,
    )
    residue_ids_arr = np.asarray(prepared.residue_ids)
    if residue_ids_arr.dtype.kind == "b" or not np.issubdtype(residue_ids_arr.dtype, np.integer):
        raise ValueError("prepared.residue_ids must have an integer dtype")
    residue_ids_clean = _readonly_i64(residue_ids_arr, shape=(n_atoms,))
    atom_names_clean = _readonly_str_1d(
        [str(item).strip() for item in np.asarray(prepared.atom_names).tolist()],
        length=n_atoms,
    )

    donor_tag = "+".join(donor_elems) if donor_elems else "none"
    water_tag = "neutral_h2o_verified_mask" if water_supplied else "unknown_absent_mask"
    role_policy = (
        f"prepared_geometric(donor_elements={donor_tag}, acceptor_elements=O, "
        f"exclude_flagged_ions=true, extra_acceptors={int(extra_ids.size)}, "
        f"excluded_acceptors={int(excluded_ids.size)}, water={water_tag})"
    )

    unique_donors = (
        int(np.unique(donor_hydrogen_pairs[:, 0]).size)
        if donor_hydrogen_pairs.shape[0] > 0
        else 0
    )
    topo_water_count = int(np.count_nonzero(water_o_mask))
    role_counts = {
        "n_atoms": n_atoms,
        "hydrogens": int(np.count_nonzero(is_h)),
        "donor_hydrogen_pairs": int(donor_hydrogen_pairs.shape[0]),
        "donors": unique_donors,
        "acceptors": int(combined_acceptors.size),
        "water_oxygens": int(water_oxygens.size) if water_oxygens is not None else 0,
        "topological_water_oxygens": topo_water_count,
        "extra_acceptors": int(extra_ids.size),
        "excluded_acceptors": int(excluded_ids.size),
        "flagged_ions": int(np.count_nonzero(ion_mask)),
    }
    hmr_active = bool(
        np.asarray(prepared.hmr_original_masses).size == n_atoms
        or "hydrogen_mass_repartitioning" in protocol_meta
    )
    provenance = {
        "parameter_source": str(prepared.metadata.parameter_source),
        "artifact_version": int(prepared.metadata.artifact_version),
        "length_unit": length_unit_label,
        "water_mask_supplied": water_supplied,
        "ion_mask_supplied": ion_supplied,
        "hmr_active": hmr_active,
        "topology_sha256": _topology_sha256(
            n_atoms=n_atoms,
            symbols=norm_symbols,
            chain_ids=chain_ids_clean,
            residue_ids=residue_ids_clean,
            atom_names=atom_names_clean,
            xh_pairs=all_xh_pairs,
        ),
    }

    return HBondSelection(
        donor_hydrogen_pairs=donor_hydrogen_pairs,
        acceptors=combined_acceptors,
        water_oxygens=water_oxygens,
        n_atoms=n_atoms,
        role_policy=role_policy,
        donor_elements=donor_elems,
        acceptor_elements=("O",),
        role_counts=role_counts,
        provenance=provenance,
        _chain_ids=chain_ids_clean,
        _residue_ids=residue_ids_clean,
        _atom_names=atom_names_clean,
    )


__all__ = [
    "HBondSelection",
    "hbond_selection_from_prepared",
]
