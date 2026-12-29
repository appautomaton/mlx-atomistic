"""Fixed-topology geometric hydrogen-bond site selection from a prepared system."""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.mlmm import _require_nonbool_int
from mlx_atomistic.prep.builder._chemistry import (
    COVALENT_RADII,
    SYMBOL_TO_Z,
    Z_TO_SYMBOL,
)
from mlx_atomistic.prep.schema import PreparedSystem

from ..hbond_paths import _immutable
from .mlmm import _covalent_edges

if TYPE_CHECKING:
    from ..hbond_paths import HBondPathQuery

_NET_CHARGE_TOLERANCE = 1.0e-4
_UNRESOLVED_ISOTOPE_LABELS = frozenset({"D", "T", "2H", "3H"})
_LENGTH_UNIT_SCALES: dict[str, tuple[str, float]] = {
    "angstrom": ("angstrom", 1.0),
    "nanometer": ("nm", 10.0),
    "nm": ("nm", 10.0),
}
_STRIPPED_PROTOCOL_KEYS = ("mlmm", "covalent_mlmm")


def _symbol(raw: object, *, donor: bool = False) -> str:
    if isinstance(raw, bytes):
        raw = raw.decode()
    if not isinstance(raw, str):
        raise ValueError("element symbols must be strings")
    token = raw.strip().upper()
    if token in _UNRESOLVED_ISOTOPE_LABELS:
        raise ValueError(f"unresolved hydrogen isotope {raw!r}, use explicit H")
    symbol = Z_TO_SYMBOL.get(SYMBOL_TO_Z.get(token, 0), "")
    if donor and (symbol == "H" or symbol not in COVALENT_RADII):
        raise ValueError(f"unsupported donor element {raw!r}")
    return symbol


def _resolve_length_unit(units: Mapping[str, Any]) -> tuple[str, float]:
    scales = set()
    for key in ("coordinates", "length"):
        if key in units:
            unit = str(units[key]).strip().lower()
            if unit not in _LENGTH_UNIT_SCALES:
                raise ValueError(f"unsupported or reduced unit {key}={unit!r}")
            scales.add(_LENGTH_UNIT_SCALES[unit])
    if len(scales) != 1:
        raise ValueError("missing or conflicting length units")
    if units.get("charge", "elementary_charge") != "elementary_charge":
        raise ValueError("expected elementary_charge for water charge validation")
    return scales.pop()


def _override(values: Collection[int], symbols: Sequence[str], name: str) -> np.ndarray:
    ids = set()
    for raw in values:
        atom = _require_nonbool_int(raw, label=name)
        if not 0 <= atom < len(symbols):
            raise ValueError(f"{name} index {atom} outside [0, {len(symbols)})")
        if not symbols[atom]:
            raise ValueError(f"{name} includes unknown element chemistry at atom {atom}")
        if symbols[atom] == "H":
            raise ValueError(f"{name} cannot select hydrogen {atom}")
        ids.add(atom)
    return np.array(sorted(ids), dtype=np.int64)


def _component_masks(prepared: PreparedSystem) -> tuple[np.ndarray, np.ndarray]:
    masks = {}
    for name in ("water_mask", "ion_mask", "receptor_mask", "ligand_mask", "lipid_mask"):
        raw = np.asarray(getattr(prepared, name))
        if raw.size and raw.dtype != np.bool_:
            raise ValueError(f"{name} must be boolean")
        masks[name] = raw if raw.size else np.zeros(prepared.atom_count, dtype=bool)
    for first in ("water_mask", "ion_mask"):
        for other, values in masks.items():
            if first != other and np.any(masks[first] & values):
                raise ValueError(f"conflicting {first} and {other}")
    return masks["water_mask"], masks["ion_mask"]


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


@dataclass(frozen=True, slots=True, eq=False)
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
    donor_elements: tuple[str, ...]
    acceptor_elements: tuple[str, ...]
    role_counts: Mapping[str, int]
    provenance: Mapping[str, Any]
    _chain_ids: np.ndarray = field(repr=False)
    _residue_ids: np.ndarray = field(repr=False)
    _atom_names: np.ndarray = field(repr=False)

    def atom(self, *, residue_id: int, atom_name: str, chain: str | None = None) -> int:
        """Resolve an atom label only when it has one match.

        Args:
            residue_id: Integer residue identifier in the prepared system.
            atom_name: Atom name within that residue.
            chain: Optional chain identifier. Omit to match across all chains.
        """
        number = _require_nonbool_int(residue_id, label="residue_id")
        if not isinstance(atom_name, str) or not atom_name.strip():
            raise ValueError("atom_name must be a nonempty string")
        matches = (self._residue_ids == number) & (self._atom_names == atom_name.strip())
        if chain is not None:
            if not isinstance(chain, str):
                raise ValueError("chain must be a string")
            matches &= self._chain_ids == chain.strip()
        indices = np.flatnonzero(matches)
        label = (chain, number, atom_name)
        if not len(indices):
            raise ValueError(f"no atom matches {label!r}")
        if len(indices) != 1:
            raise ValueError(f"ambiguous label {label!r} matches indices {indices[:16].tolist()}")
        return int(indices[0])

    def query(self, **kwargs: Any) -> HBondPathQuery:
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

    for values in (donor_elements, extra_acceptors, excluded_acceptors):
        if (
            isinstance(values, (str, bytes))
            or not isinstance(values, Collection)
            or isinstance(values, np.ndarray)
            and values.ndim != 1
        ):
            raise ValueError("elements and overrides must be one-dimensional collections")
    # The shared graph uses Python tuples, sets of angle legs and a bond
    # dictionary. Include staging, string buffers, labels and override sorting.
    labels = (prepared.chain_ids, prepared.atom_names, prepared.symbols)
    tables = (prepared.positions, prepared.bonds, prepared.constraints, prepared.angles)
    if any(
        not isinstance(a, (np.ndarray, list, tuple)) or isinstance(a, np.ndarray) and a.ndim == 0
        for a in (*labels, *tables)
    ):
        raise ValueError("prepared atom labels and topology tables must have a row dimension")
    n_atoms = len(prepared.positions)
    label_bytes = sum(
        a.nbytes
        if isinstance(a, np.ndarray) and a.dtype.kind == "U"
        else 4 * len(a) * max((len(str(item)) for item in a), default=0)
        for a in labels
    )
    forecast = (
        (64 << 10)
        + 384 * n_atoms
        + 4 * label_bytes
        + 384 * (len(prepared.bonds) + len(prepared.constraints))
        + 1024 * len(prepared.angles)
        + 160 * (len(extra_acceptors) + len(excluded_acceptors))
    )
    if budget is not None and forecast > budget:
        raise MemoryError(
            f"selector needs {forecast} bytes, exceeding memory_budget_bytes={budget}"
        )
    _admission.admit(additional_bytes=forecast)
    donor_elems = tuple(sorted({_symbol(raw, donor=True) for raw in donor_elements}))
    # A hand-built PreparedSystem can hold lists. Normalize them only
    # after preflight, without mutating or copying existing array inputs.
    names = (
        "positions",
        "bonds",
        "constraints",
        "angles",
        "chain_ids",
        "atom_names",
        "symbols",
        "residue_ids",
        "water_mask",
        "ion_mask",
    )
    changes = {
        name: np.asarray(getattr(prepared, name))
        for name in names
        if not isinstance(getattr(prepared, name), np.ndarray)
    }
    if changes:
        prepared = replace(prepared, **changes)
    prepared.validate()
    for indices in (prepared.bonds, prepared.constraints, prepared.angles):
        if indices.size and (
            indices.dtype.kind not in "iu" or indices.max() >= n_atoms or indices.min() < 0
        ):
            raise ValueError("topology requires in-range integer atom indices")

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
    water_mask, ion_mask = _component_masks(prepared)
    water_supplied = bool(prepared.water_mask.size)
    norm_symbols = [_symbol(sym) for sym in prepared.symbols.tolist()]
    extra_ids = _override(extra_acceptors, norm_symbols, "extra_acceptors")
    excluded_ids = _override(excluded_acceptors, norm_symbols, "excluded_acceptors")
    if np.intersect1d(extra_ids, excluded_ids).size:
        raise ValueError("conflicting extra_acceptors and excluded_acceptors")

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

    if np.any(ion_mask & topo_water_mask):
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

    if not np.issubdtype(prepared.residue_ids.dtype, np.integer):
        raise ValueError("prepared.residue_ids must have an integer dtype")
    chain_ids_clean = _immutable(np.char.strip(prepared.chain_ids.astype(str, copy=False)))
    residue_ids_clean = _immutable(prepared.residue_ids.astype(np.int64, copy=False))
    atom_names_clean = _immutable(np.char.strip(prepared.atom_names.astype(str, copy=False)))

    donor_tag = "+".join(donor_elems) if donor_elems else "none"
    water_tag = "neutral_h2o_verified_mask" if water_supplied else "unknown_absent_mask"
    role_policy = (
        f"prepared_geometric(donor_elements={donor_tag}, acceptor_elements=O, "
        f"exclude_flagged_ions=true, extra_acceptors={int(extra_ids.size)}, "
        f"excluded_acceptors={int(excluded_ids.size)}, water={water_tag})"
    )

    unique_donors = (
        int(np.unique(donor_hydrogen_pairs[:, 0]).size) if donor_hydrogen_pairs.shape[0] > 0 else 0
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
        "ion_mask_supplied": bool(prepared.ion_mask.size),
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
        donor_hydrogen_pairs=_immutable(donor_hydrogen_pairs),
        acceptors=_immutable(combined_acceptors),
        water_oxygens=None if water_oxygens is None else _immutable(water_oxygens),
        n_atoms=n_atoms,
        role_policy=role_policy,
        donor_elements=donor_elems,
        acceptor_elements=("O",),
        role_counts=MappingProxyType(role_counts),
        provenance=MappingProxyType(provenance),
        _chain_ids=chain_ids_clean,
        _residue_ids=residue_ids_clean,
        _atom_names=atom_names_clean,
    )


__all__ = [
    "HBondSelection",
    "hbond_selection_from_prepared",
]
