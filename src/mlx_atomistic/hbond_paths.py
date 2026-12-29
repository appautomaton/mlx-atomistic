"""Bounded single-frame hydrogen-bond paths on the CPU.

Use explicit donor pairs and acceptor sites for fixed covalent connectivity.
The search follows incoming edges from one target. Geometry uses float64,
including periodic images. No dense donor-by-acceptor array is constructed.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import chain
from math import isfinite
from numbers import Real
from typing import Any, Literal

import numpy as np

from . import _admission
from .analysis import (
    _HBOND_DIST_REFINE_MARGIN,
    _eval_hbonds_fp64,
    _geometry_validation_bytes,
    _image_cells,
    _inspect_geometry_positions,
    _materialize_geometry_positions,
    _minimum_image_single,
    _normalize_atom_selectors,
    _normalize_cells,
    _peek_selector_count,
    _validate_positions_finite_bounded,
)

_TILE = 4096
_MAX_INDEX = int(np.iinfo(np.int64).max)
_Edge = tuple[int, int, int]
_Box = tuple[np.ndarray | None, np.ndarray | None, bool]


class HBondSearchLimitError(RuntimeError):
    """A frame exceeded a search limit. No partial paths are returned."""

    def __init__(self, name: str, limit: int, requested: int) -> None:
        self.name = name
        self.limit = limit
        self.requested = requested
        super().__init__(f"{name}={limit} exceeded (requested {requested})")

    def __reduce__(self):
        return type(self), (self.name, self.limit, self.requested)


@dataclass(frozen=True, slots=True, eq=False)
class HBondPathFrameResult:
    """Packed paths in lexicographic order, without retained frame coordinates.

    Attributes:
        triplets: Immutable int64 (R, 3) array of global (D,H,A) indices.
            Each path runs from source to target. A bridge can traverse a
            triple backwards without changing the physical donor and acceptor.
        offsets: Immutable int64 offsets. Path i occupies rows from offsets[i]
            up to but excluding offsets[i+1]. Empty results have offsets [0].
        contains_internal_water: Boolean per path, or None without water labels.
        kind: Directed paths or water-only bridges.
        min_edges: Inclusive minimum number of hydrogen bonds.
        max_edges: Requested maximum number of hydrogen bonds.
        distance_mode: Atom pair used for the distance test.
        distance_cutoff: Inclusive distance cutoff in Angstrom.
        angle_cutoff_deg: Minimum angle at the hydrogen in degrees.
        role_policy: Origin of the donor and acceptor selections.
        candidate_count: Geometric tests charged before self exclusion.
        edge_count: Distinct active triples stored in the reachable graph.
        expansion_count: Incident triples examined during path enumeration.
    """

    triplets: np.ndarray
    offsets: np.ndarray
    contains_internal_water: np.ndarray | None
    kind: str
    min_edges: int
    max_edges: int
    distance_mode: str
    distance_cutoff: float
    angle_cutoff_deg: float
    role_policy: str
    candidate_count: int
    edge_count: int
    expansion_count: int


def _immutable(a: np.ndarray) -> np.ndarray:
    """Own the buffer and prevent callers from restoring the write flag."""
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def _index(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if int(value) < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return int(value)


def _contains(ids: np.ndarray, site: int) -> bool:
    i = ids.searchsorted(site)
    return bool(i < len(ids) and ids[i] == site)


def _check_limit(name: str, limit: int, count: int) -> None:
    if count > limit:
        raise HBondSearchLimitError(name, limit, count)


@dataclass(frozen=True, eq=False, slots=True, kw_only=True)
class HBondPathQuery:
    """Find simultaneous geometric paths to one atom in a fixed topology.

    All heavy sites on a path must be distinct. A directed path joins the
    acceptor of one bond to the donor of the next by atom ID. It cannot
    cross between two distinct sites on the same residue. Periodic paths
    connect atom IDs modulo lattice translations, potentially ending at
    a different image of the target. Paths do not prove proton transfer.

    In water_bridge mode either direction of a hydrogen bond may be
    traversed. The two endpoints must be nonwater sites, every interior
    site must be a water oxygen and a water donating twice must use two
    different hydrogens. Bridge order equals the number of internal waters.

    Args:
        donor_hydrogen_pairs: Integer (P, 2) rows of covalent D,H indices.
            A hydrogen must have one donor and cannot play a heavy-atom role.
        acceptors: Eligible acceptor atom indices.
        target: Endpoint index. Directed targets must be acceptors.
        max_edges: Maximum number of hydrogen bonds, inclusive.
        sources: Allowed starts. None allows any start in directed mode.
            Bridge mode requires explicit sources disjoint from the target.
        water_oxygens: Water oxygen indices, required for bridge mode.
        kind: Use directed for donor-to-acceptor paths or water_bridge
            for bridges containing only water between the endpoints.
        min_edges: Minimum length, defaulting to 1 for directed and 2 for bridges.
        distance_mode: Use donor_acceptor or hydrogen_acceptor distances.
        distance_cutoff: Positive inclusive distance in Angstrom.
        angle_cutoff_deg: Minimum D-H-A angle in (0, 180] degrees.
        n_atoms: Expected frame atom count when known during binding.
        role_policy: Description of how candidate roles were selected.
        max_candidates: Limit on tests before self exclusion, across all layers.
        max_edges_stored: Limit on distinct active triples stored.
        max_expansions: Limit on edges examined while enumerating paths.
        max_paths: Limit on complete paths, including distinct H witnesses.
        memory_budget_bytes: Upper bound for each binding or evaluation forecast.
    """

    donor_hydrogen_pairs: Any = field(repr=False)
    acceptors: Any = field(repr=False)
    target: int
    max_edges: int
    sources: Any = field(default=None, repr=False)
    water_oxygens: Any = field(default=None, repr=False)
    kind: Literal["directed", "water_bridge"] = "directed"
    min_edges: int | None = None
    distance_mode: Literal["donor_acceptor", "hydrogen_acceptor"] = "donor_acceptor"
    distance_cutoff: float = 3.5
    angle_cutoff_deg: float = 120.0
    n_atoms: int | None = None
    role_policy: str = "explicit"
    max_candidates: int = 2_000_000
    max_edges_stored: int = 4096
    max_expansions: int = 100_000
    max_paths: int = 256
    memory_budget_bytes: int = 64 << 20
    _min_atoms: int = field(init=False, repr=False)
    _depth: int = field(init=False, repr=False)
    _workspace: _admission.Workspace = field(
        default_factory=_admission.Workspace, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if self.kind not in ("directed", "water_bridge"):
            raise ValueError("kind must be directed or water_bridge")
        if self.distance_mode not in ("donor_acceptor", "hydrogen_acceptor"):
            raise ValueError("distance_mode must be donor_acceptor or hydrogen_acceptor")
        if not isinstance(self.role_policy, str) or not self.role_policy:
            raise ValueError("role_policy must be a nonempty string")
        for name in ("distance_cutoff", "angle_cutoff_deg"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be positive and finite")
            object.__setattr__(self, name, float(value))
        if self.angle_cutoff_deg > 180:
            raise ValueError("angle_cutoff_deg cannot exceed 180")
        for name in (
            "max_edges",
            "max_candidates",
            "max_edges_stored",
            "max_expansions",
            "max_paths",
            "memory_budget_bytes",
        ):
            object.__setattr__(self, name, _index(getattr(self, name), name))
        if self.n_atoms is not None:
            object.__setattr__(self, "n_atoms", _index(self.n_atoms, "n_atoms"))
        bound = min(self.n_atoms or _MAX_INDEX, _MAX_INDEX)
        object.__setattr__(self, "target", _index(self.target, "target", minimum=0))
        if self.target >= bound:
            raise ValueError("target is outside the atom index range")
        minimum = 2 if self.kind == "water_bridge" else 1
        lo = (
            minimum
            if self.min_edges is None
            else _index(self.min_edges, "min_edges", minimum=minimum)
        )
        if lo > self.max_edges:
            raise ValueError("min_edges cannot exceed max_edges")
        object.__setattr__(self, "min_edges", lo)
        self._bind(bound)

    def _bind(self, bound: int) -> None:
        widths = {"donor_hydrogen_pairs": 2, "acceptors": 1}
        for name in ("sources", "water_oxygens"):
            if getattr(self, name) is not None:
                widths[name] = 1
        size = sum(
            width
            * _peek_selector_count(getattr(self, name), width=width, name=name, shape_label="n")
            for name, width in widths.items()
        )
        # Normalization, sort keys, unique rows, intersections and immutable copies.
        needed = (32 << 10) + 160 * size
        self._check_budget(needed)
        _admission.admit(additional_bytes=needed)
        highest = self.target
        for name, width in widths.items():
            raw = _normalize_atom_selectors(
                getattr(self, name),
                width=width,
                n_atoms=bound,
                name=name,
                shape_label="n",
                item_label=name,
            )
            values = np.unique(raw, axis=0) if width == 2 else np.unique(raw)
            if values.size:
                highest = max(highest, int(values.max()))
            object.__setattr__(self, name, _immutable(values))
        object.__setattr__(self, "_min_atoms", highest + 1)
        if self.sources is not None and not len(self.sources):
            raise ValueError("sources cannot be empty")
        donors, hydrogens = self.donor_hydrogen_pairs.T
        if len(np.unique(hydrogens)) != len(hydrogens):
            raise ValueError("a hydrogen cannot have multiple donors")
        sites = np.union1d(donors, self.acceptors)
        for ids in (sites, self.sources, self.water_oxygens):
            if ids is not None and np.intersect1d(hydrogens, ids).size:
                raise ValueError("a hydrogen cannot also be a heavy site")
        if self.kind == "directed":
            if not _contains(self.acceptors, self.target):
                raise ValueError("directed target must be in acceptors")
        else:
            if self.sources is None or self.water_oxygens is None:
                raise ValueError("water_bridge requires sources and water_oxygens")
            if _contains(self.sources, self.target):
                raise ValueError("water_bridge sources and target must be disjoint")
            endpoints = np.append(self.sources, self.target)
            if (
                np.intersect1d(endpoints, self.water_oxygens).size
                or np.setdiff1d(endpoints, sites).size
            ):
                raise ValueError("bridge endpoints must be eligible nonwater sites")
        object.__setattr__(self, "_depth", min(self.max_edges, len(sites) - 1))

    def _check_budget(self, needed: int) -> None:
        if needed > self.memory_budget_bytes:
            raise MemoryError(
                f"H-bond search requires {needed} bytes, exceeding "
                f"memory_budget_bytes={self.memory_budget_bytes}"
            )

    def _frame_bytes(self, atoms: int, periodic: bool) -> int:
        # One FP64 frame if promotion is necessary. The tile includes distance
        # screening, surviving triples and the 27-image table for skew cells.
        pairs = len(self.donor_hydrogen_pairs)
        acceptors = len(self.acceptors)
        width = max(pairs, acceptors if self.kind == "water_bridge" else 0)
        tile = min(_TILE, width, self.max_candidates)
        edges = min(self.max_edges_stored, self.max_candidates, pairs * acceptors)
        depth = min(self._depth, edges)
        paths = min(self.max_paths, self.max_expansions)
        # Per-edge allowance covers CPython tuples, integers, both adjacency
        # lists, frontier sets and traversal stack. Paths share the edge
        # tuples. Include sorting, offsets and both copies of packed results.
        return (
            (64 << 10)
            + 24 * atoms
            + tile * (2560 if periodic else 768)
            + 2048 * edges
            + paths * (192 + 96 * depth)
        )

    def _forecast(self, atoms: int, cell: Any, stage: int, integer: bool) -> int:
        if atoms < self._min_atoms or self.n_atoms is not None and atoms != self.n_atoms:
            raise ValueError("frame atom count does not match the query selectors")
        needed = stage + _geometry_validation_bytes(1, atoms, integer, cell)
        needed += self._frame_bytes(atoms, cell is not None)
        self._check_budget(needed)
        return needed

    def evaluate(self, positions: Any, *, cell: Any = None) -> HBondPathFrameResult:
        """Find all qualifying paths in one frame using CPU float64 geometry.

        Args:
            positions: Finite (N, 3) coordinates in Angstrom in the selector index space.
            cell: Optional periodic lengths, row-vector matrix or Cell for this frame.

        Returns:
            A packed frame result with the search settings and work counts.

        Raises:
            ValueError: For invalid selectors, coordinates or periodic cells.
            MemoryError: If the workspace budget or shared admission refuses the frame.
            HBondSearchLimitError: If the complete search exceeds a work or output cap.
        """
        _, atoms, single, stage, integer = _inspect_geometry_positions(positions)
        if not single:
            raise ValueError("positions must describe a single (n_atoms, 3) frame")
        needed = self._forecast(atoms, cell, stage, integer)
        self._workspace.check(needed)
        cells = _image_cells(_normalize_cells(cell, 1, is_single_frame=True))
        box = (None, None, True) if cells is None else (cells[0][0], cells[1][0], bool(cells[2][0]))
        raw, _ = _materialize_geometry_positions(
            positions, n_frames=1, n_atoms=atoms, is_single=True
        )
        _validate_positions_finite_bounded(raw)
        xyz = np.asarray(raw[0], dtype=np.float64)
        return _search(self, xyz, box)


def _active_edges(
    query: HBondPathQuery, xyz: np.ndarray, box: _Box, pairs: np.ndarray, acceptors: np.ndarray
) -> Iterator[_Edge]:
    """Scan one acceptor against D,H rows or one D,H row against acceptors."""
    matrix, inverse, ortho = box
    donor_mode = query.distance_mode == "donor_acceptor"
    donors, hydrogens, targets = np.broadcast_arrays(pairs[:, 0], pairs[:, 1], acceptors)
    for start in range(0, len(donors), _TILE):
        part = slice(start, start + _TILE)
        d, h, a = donors[part], hydrogens[part], targets[part]
        delta = xyz[a] - xyz[d if donor_mode else h]
        if matrix is not None and inverse is not None:
            delta = _minimum_image_single(delta, matrix, inverse, ortho)
        # A D-A screen would silently discard valid H-A hits in hydrogen mode.
        close = (d != a) & (
            np.linalg.norm(delta, axis=1) <= query.distance_cutoff + _HBOND_DIST_REFINE_MARGIN
        )
        if not np.any(close):
            continue
        triples = np.column_stack((d[close], h[close], a[close]))
        active = _eval_hbonds_fp64(
            xyz,
            triples,
            matrix,
            inverse,
            ortho,
            donor_mode=donor_mode,
            dist_cut=query.distance_cutoff,
            ang_cut=query.angle_cutoff_deg,
        )
        for donor, hydrogen, acceptor in triples[active]:
            yield int(donor), int(hydrogen), int(acceptor)


def _discover(query: HBondPathQuery, xyz: np.ndarray, box: _Box) -> tuple[set[_Edge], int]:
    """Discover each vertex once at its shortest depth, keeping every active edge."""
    pairs = query.donor_hydrogen_pairs
    acceptors = query.acceptors
    bridge = query.kind == "water_bridge"
    frontier = {query.target}
    seen: set[int] = set()
    edges: set[_Edge] = set()
    count = 0
    for _ in range(query._depth):
        if not frontier:
            break
        # Charge the complete layer before touching any distance tile.
        incoming: list[int] = []
        outgoing: list[range] = []
        for site in sorted(frontier):
            if _contains(acceptors, site):
                incoming.append(site)
            if bridge:
                first = int(pairs[:, 0].searchsorted(site))
                end = int(pairs[:, 0].searchsorted(site, side="right"))
                outgoing.append(range(first, end))
        count += len(incoming) * len(pairs) + sum(map(len, outgoing)) * len(acceptors)
        _check_limit("max_candidates", query.max_candidates, count)
        seen.update(frontier)
        frontier = set()

        scans_in = ((pairs, np.array([a]), 0) for a in incoming)
        scans_out = ((pairs[r : r + 1], acceptors, 2) for rows in outgoing for r in rows)
        for left, right, neighbor_index in chain(scans_in, scans_out):
            for edge in _active_edges(query, xyz, box, left, right):
                if edge not in edges:
                    _check_limit("max_edges_stored", query.max_edges_stored, len(edges) + 1)
                    edges.add(edge)
                neighbor = edge[neighbor_index]
                if neighbor not in seen and (
                    not bridge or _contains(query.water_oxygens, neighbor)
                ):
                    frontier.add(neighbor)
    return edges, count


def _search(query: HBondPathQuery, xyz: np.ndarray, box: _Box) -> HBondPathFrameResult:
    edges, count = _discover(query, xyz, box)
    bridge = query.kind == "water_bridge"
    adjacency: dict[int, list[_Edge]] = defaultdict(list)
    for edge in sorted(edges):
        adjacency[edge[2]].append(edge)
        if bridge:
            adjacency[edge[0]].append(edge)

    # Keep one partial path in reverse order. A globally visited vertex
    # can still be part of another valid path through the same graph.
    stack = [(query.target, iter(adjacency[query.target]))]
    visited = {query.target}
    partial: list[_Edge] = []
    paths: list[tuple[_Edge, ...]] = []
    expansions = 0
    while stack:
        site, choices = stack[-1]
        edge = next(choices, None)
        if edge is None:
            stack.pop()
            visited.remove(site)
            if partial:
                partial.pop()
            continue
        expansions += 1
        _check_limit("max_expansions", query.max_expansions, expansions)
        other = edge[0] if site == edge[2] else edge[2]
        if other in visited:
            continue
        # Each H has one donor. On a simple path only adjacent edges can
        # reuse it, when the shared site donates in both directions.
        if bridge and partial and partial[-1][1] == edge[1]:
            continue
        length = len(partial) + 1
        if length >= query.min_edges and (query.sources is None or _contains(query.sources, other)):
            _check_limit("max_paths", query.max_paths, len(paths) + 1)
            paths.append((edge, *reversed(partial)))
        if length < query._depth and (not bridge or _contains(query.water_oxygens, other)):
            visited.add(other)
            partial.append(edge)
            stack.append((other, iter(adjacency[other])))

    paths.sort()
    offsets = np.empty(len(paths) + 1, dtype=np.int64)
    offsets[0] = 0
    triplets = np.empty((sum(map(len, paths)), 3), dtype=np.int64)
    water = None if query.water_oxygens is None else np.empty(len(paths), dtype=bool)
    for i, path in enumerate(paths):
        offsets[i + 1] = offsets[i] + len(path)
        triplets[offsets[i] : offsets[i + 1]] = path
        if water is not None:
            water[i] = bridge or any(_contains(query.water_oxygens, e[0]) for e in path[1:])
    return HBondPathFrameResult(
        triplets=_immutable(triplets),
        offsets=_immutable(offsets),
        contains_internal_water=None if water is None else _immutable(water),
        kind=query.kind,
        min_edges=query.min_edges,
        max_edges=query.max_edges,
        distance_mode=query.distance_mode,
        distance_cutoff=query.distance_cutoff,
        angle_cutoff_deg=query.angle_cutoff_deg,
        role_policy=query.role_policy,
        candidate_count=count,
        edge_count=len(edges),
        expansion_count=expansions,
    )
