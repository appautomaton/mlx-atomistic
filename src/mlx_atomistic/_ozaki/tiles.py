"""Geometry and host packing for the classical Ozaki-II Metal product."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .packing import centered_residues
from .policy import MAX_WORKSPACE, MODULI, PREFIXES, SLAB_K, Hardware, validate_shape

TILE_M = 64
TILE_N = 32
TILE_K = 64
GROUP = (128, 1, 1)


def _padded(size: int, quantum: int) -> int:
    return (size + quantum - 1) // quantum * quantum


@dataclass(frozen=True)
class Geometry:
    """One matrix product with one output plane for each modulus."""

    m: int
    n: int
    k: int
    planes: int

    def __post_init__(self):
        validate_shape(self.m, self.n, self.k, 8)
        if min(self.m, self.n, self.k) < 1 or not 1 <= self.planes <= len(MODULI):
            raise ValueError("Expected a nonempty product and a valid plane count")
        rows, cols = self.padded
        slab = _padded(min(self.k, SLAB_K), TILE_K)
        if max(self.k, self.planes * max(rows * cols, rows * slab, slab * cols)) >= 2**31:
            raise OverflowError("Padded Metal index exceeds signed 32-bit range")

    @property
    def padded(self) -> tuple[int, int]:
        """Return the physical row and column counts."""
        return _padded(self.m, TILE_M), _padded(self.n, TILE_N)

    @property
    def grid(self) -> tuple[int, int, int]:
        """Dispatch exactly four SIMD groups per output tile and plane."""
        rows, cols = self.padded
        return GROUP[0] * (cols // TILE_N), rows // TILE_M, self.planes

    @property
    def slab_count(self) -> int:
        """Return the number of independent INT32 accumulations."""
        return (self.k + SLAB_K - 1) // SLAB_K

    def slabs(self) -> Iterator[tuple[slice, int]]:
        """Yield logical K slices paired with zero-padded physical lengths."""
        for start in range(0, self.k, SLAB_K):
            stop = min(start + SLAB_K, self.k)
            yield slice(start, stop), _padded(stop - start, TILE_K)

    def dimensions(self, slab: int) -> np.ndarray:
        """Return constant metadata for a single physical slab."""
        if not 0 < slab <= _padded(min(self.k, SLAB_K), TILE_K) or slab % TILE_K:
            raise ValueError("Invalid physical K slab")
        return np.array([*self.padded, slab, self.planes], dtype=np.int32)

    @property
    def scratch_bytes(self) -> int:
        """Bound live device buffers for one slab, including padding and merge buffers."""
        rows, cols = self.padded
        depth = _padded(min(self.k, SLAB_K), TILE_K)
        inputs = self.planes * depth * (rows + cols)
        # Slab evaluation completes before exponent vectors and output words are allocated.
        slab = inputs + 6 * self.planes * rows * cols + 16
        reconstruction = (self.planes + 8) * rows * cols + 4 * (rows + cols + 4)
        return max(slab, reconstruction)

    def admit(self, host: Hardware, workspace: int) -> None:
        """Enforce the explicit GPU contract even for small correctness fixtures."""
        if host.system != "darwin" or not host.gpu_stream:
            raise RuntimeError("GPU execution requires an active macOS GPU stream")
        if not host.metal or host.macos_major < 26 or (host.apple_family or 0) < 10:
            raise RuntimeError(
                "GPU execution requires a recognized Apple10 or later Metal 4 device"
            )
        if self.planes not in PREFIXES:
            raise ValueError("Unsupported binary64 prefix")
        if not host.recommended_bytes:
            raise RuntimeError("GPU working set is unknown")
        if self.scratch_bytes > min(MAX_WORKSPACE, workspace, host.recommended_bytes // 10):
            raise MemoryError("Padded Metal buffers exceed the workspace budget")

    def pack_slab(
        self, left: np.ndarray, right: np.ndarray, block: slice
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pack scaled A rows and B columns as zero-padded planes in NN order."""
        if left.shape != (self.m, self.k) or right.shape != (self.n, self.k):
            raise ValueError("Scaled operand shapes disagree with tile geometry")
        start, stop, step = block.indices(self.k)
        if step != 1 or not 0 < stop - start <= SLAB_K:
            raise ValueError("Invalid logical K slab")
        rows, cols = self.padded
        depth = _padded(stop - start, TILE_K)
        lhs = np.zeros((self.planes, rows, depth), dtype=np.int8)
        rhs = np.zeros((self.planes, depth, cols), dtype=np.int8)
        for i, modulus in enumerate(MODULI[: self.planes]):
            lhs[i, : self.m, : stop - start] = centered_residues(left[:, block], modulus)
            rhs[i, : stop - start, : self.n] = centered_residues(right[:, block].T, modulus)
        return lhs, rhs
