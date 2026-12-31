"""Directed neural pairs for eager TensorNet2 evaluation on the current MLX device."""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx


@dataclass(frozen=True)
class LocalEdges:
    """Map a packed edge to its dense pair and two batch-local atom indices."""

    pairs: mx.array
    receivers: mx.array
    senders: mx.array
    shape: tuple[int, int]

    def select(self, pair_values: mx.array) -> mx.array:
        """Gather differentiable values from (batch, receiver, sender, ...)."""
        return pair_values.reshape(-1, *pair_values.shape[3:])[self.pairs]

    def gather(self, atoms: mx.array, *, receiver: bool = False) -> mx.array:
        """Gather atom features with the molecule offset included."""
        indices = self.receivers if receiver else self.senders
        return atoms.reshape(-1, *atoms.shape[2:])[indices]

    def reduce(self, values: mx.array) -> mx.array:
        """Sum messages into their receiving atoms, keeping padding zero."""
        batch, atoms = self.shape
        result = mx.zeros((batch * atoms, *values.shape[1:]), dtype=values.dtype)
        return result.at[self.receivers].add(values).reshape(batch, atoms, *values.shape[1:])


def compact_edges(mask: mx.array) -> LocalEdges | None:
    """Read one count and stably partition the directed pair IDs on device.

    Only membership is discrete. Geometry and the gather/scatter operations
    on features remain in the differentiable graph. Full graphs can use the
    dense reductions directly.
    """
    batch, atoms, _ = mask.shape
    keep = mx.stop_gradient(mask).reshape(-1)
    prefix = mx.cumsum(keep.astype(mx.int32))
    count = int(prefix[-1].item())
    if count == keep.size:
        return None
    # Each edge has a unique destination. Rejected rows follow the active
    # prefix, avoiding duplicate scatter writes even for mostly empty graphs.
    index = mx.arange(keep.size, dtype=mx.int32)
    destination = mx.where(keep, prefix - 1, (index - prefix) + count)
    pairs = mx.put_along_axis(mx.zeros_like(index), destination, index, axis=0)[:count]
    receivers = pairs // atoms
    senders = (receivers // atoms) * atoms + pairs % atoms
    return LocalEdges(pairs, receivers, senders, (batch, atoms))
