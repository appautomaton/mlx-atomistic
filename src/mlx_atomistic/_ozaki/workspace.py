"""Bounded outer tiles and logical payload accounting for serial Metal products."""

from collections.abc import Iterator
from dataclasses import dataclass

from .policy import MAX_WORKSPACE, PREFIXES, SLAB_K, Hardware, validate_shape
from .tiles import TILE_K, TILE_M, TILE_N, Geometry, _padded


@dataclass(frozen=True)
class Usage:
    """Peak live Metal payload and cumulative host copy bytes for one output tile."""

    peak_bytes: int
    copy_bytes: int


def input_usage(m: int, n: int, k: int, is_complex: bool, *, shared: bool = False) -> Usage:
    """Account for the single word upload per operand and resident scan results."""
    parts = 2 if is_complex else 1
    lengths = (m,) if shared else (m, n)
    words = sum(max(32, 8 * parts * length * k) for length in lengths)
    metadata = sum(4 * max(8, 3 * parts * length) for length in lengths)
    # Count only the three fields read for each row or column, excluding padding.
    readback = 12 * parts * sum(lengths)
    descriptors = 16 * len(lengths)
    return Usage(words + metadata + descriptors, words + descriptors + readback)


def tile_usage(m: int, n: int, k: int, prefixes: tuple[int, ...]) -> Usage:
    """Count padded device buffers and explicit uploads and result writes.

    One slab completes before the next one is packed. A complex component
    retains its first set of reduced bytes during the second contraction.
    Host input views, the caller's output, allocator caches and optional
    parity checks are outside the Metal scratch budget.
    """
    if len(prefixes) not in (1, 4) or any(s not in PREFIXES for s in prefixes):
        raise ValueError("Expected one or four binary64 prefixes")
    if min(m, n, k) <= 0:
        raise ValueError("Expected positive tile dimensions")
    rows, cols = _padded(m, TILE_M), _padded(n, TILE_N)
    area, span = rows * cols, rows + cols
    depth = _padded(min(k, SLAB_K), TILE_K)
    slabs = (k + SLAB_K - 1) // SLAB_K
    peak = copies = 0
    for start in range(0, len(prefixes), 2):
        pair = prefixes[start : start + 2]
        held = 0
        # The last slab and its consumer share a lazy graph. Include the output
        # words and scale buffers while the multiplication inputs are still live.
        metadata = 4 * (len(pair) * span + (4 if len(pair) == 1 else 5))
        for index, s in enumerate(pair):
            # Two pack descriptors and one multiplication descriptor per slab.
            # A fused single slab writes only the reduced bytes.
            buffers = 1 if slabs == 1 else 6
            live = held + s * (span * depth + buffers * area) + 112
            if index == len(pair) - 1:
                live += 8 * area + metadata
            peak = max(peak, live)
            copies += 112 * slabs
            held += s * area
        copies += metadata + 8 * m * n
    return Usage(peak, copies)


@dataclass(frozen=True)
class WorkspacePlan:
    """A column-major stream of disjoint output rectangles for one GEMM."""

    m: int
    n: int
    k: int
    prefixes: tuple[int, ...]
    m_tile: int
    n_tile: int
    budget: int

    def tiles(self) -> Iterator[tuple[slice, slice]]:
        """Yield cropped outer slices without allocating a tile list."""
        for j in range(0, self.n, self.n_tile):
            for i in range(0, self.m, self.m_tile):
                yield slice(i, min(self.m, i + self.m_tile)), slice(j, min(self.n, j + self.n_tile))

    @property
    def tile_count(self) -> int:
        """Return the number of independently completed rectangles."""
        return ((self.m - 1) // self.m_tile + 1) * ((self.n - 1) // self.n_tile + 1)

    @property
    def usage(self) -> Usage:
        """Include repeated packing and the smaller payloads of boundary tiles."""
        peak = copies = 0
        full_m, rem_m = divmod(self.m, self.m_tile)
        full_n, rem_n = divmod(self.n, self.n_tile)
        for m, nr in ((self.m_tile, full_m), (rem_m, int(bool(rem_m)))):
            for n, nc in ((self.n_tile, full_n), (rem_n, int(bool(rem_n)))):
                if nr and nc:
                    usage = tile_usage(m, n, self.k, self.prefixes)
                    peak = max(peak, usage.peak_bytes)
                    copies += nr * nc * usage.copy_bytes
        if len(self.prefixes) == 1 and self.k <= SLAB_K:
            # Each column strip uploads its B descriptor only once.
            copies -= 48 * (self.tile_count - (self.n - 1) // self.n_tile - 1)
        return Usage(peak, copies)


def plan_workspace(
    m: int, n: int, k: int, prefixes: tuple[int, ...], host: Hardware, workspace: int
) -> WorkspacePlan:
    """Choose output tiles from the budget left after reserving both input buffers."""
    validate_shape(m, n, k, 16 if len(prefixes) == 4 else 8)
    if isinstance(workspace, bool) or not isinstance(workspace, int) or workspace < 0:
        raise ValueError("Workspace budget must be a nonnegative integer")
    if min(m, n, k) < 1:
        raise ValueError("Empty products must be handled before tiling")
    minimum = tile_usage(1, 1, k, prefixes)
    # Check the same hardware and index limits as a single classical tile.
    Geometry(1, 1, k, max(prefixes)).admit(host, MAX_WORKSPACE)
    budget = min(MAX_WORKSPACE, workspace, host.recommended_bytes // 10)
    if minimum.peak_bytes > budget:
        raise MemoryError("Workspace cannot fit one padded output tile")
    rows, cols = _padded(m, TILE_M), _padded(n, TILE_N)

    def fits(r: int, c: int) -> bool:
        return tile_usage(r, c, k, prefixes).peak_bytes <= budget

    # Halve the longer axis, then reclaim remaining space along each axis.
    while not fits(rows, cols):
        if rows >= cols and rows > TILE_M:
            rows = _padded(rows // 2, TILE_M)
        else:
            cols = _padded(cols // 2, TILE_N)
    for axis, limit, step in ((0, m, TILE_M), (1, n, TILE_N)):
        lo = (rows if axis == 0 else cols) // step
        hi = _padded(limit, step) // step
        while lo < hi:
            mid = (lo + hi + 1) // 2
            candidate = (mid * step, cols) if axis == 0 else (rows, mid * step)
            if fits(*candidate):
                lo = mid
            else:
                hi = mid - 1
        if axis == 0:
            rows = lo * step
        else:
            cols = lo * step

    # Shrink each axis to the smallest aligned span with the same number of tiles.
    # This avoids a large peak allocation for a short final strip.
    def balanced(length: int, span: int, step: int) -> int:
        count = (length + span - 1) // span
        return min(length, _padded((length + count - 1) // count, step))

    m_tile = balanced(m, rows, TILE_M)
    n_tile = balanced(n, cols, TILE_N)
    # Validate the actual plane strides even if a future workspace limit grows.
    Geometry(m_tile, n_tile, k, max(prefixes))
    return WorkspacePlan(m, n, k, prefixes, m_tile, n_tile, budget)
