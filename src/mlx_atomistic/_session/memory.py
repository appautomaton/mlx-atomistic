"""Sample MLX allocator counters and bound the frame storage reserved by a session."""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx


@dataclass(slots=True)
class SessionMemory:
    """Track simultaneous usage, without resetting the process-wide MLX peak counter."""

    sampled_peak_bytes: int = 0

    def sample(self, frame_bytes: int) -> dict[str, int]:
        """Read the process allocator and this session's separately allocated NumPy buffers."""
        active = int(mx.get_active_memory())
        cache = int(mx.get_cache_memory())
        total = active + cache + frame_bytes
        self.sampled_peak_bytes = max(self.sampled_peak_bytes, total)
        return {
            "mlx_active_bytes": active,
            "mlx_cache_bytes": cache,
            "frame_bytes": frame_bytes,
            "total_bytes": total,
            "sampled_peak_bytes": self.sampled_peak_bytes,
        }

    def check(
        self, *, step: int, frame_bytes: int, projected_bytes: int, limit: int | None
    ) -> int | None:
        """Check a committed boundary and return the remaining allowance for MLX cache."""
        usage = self.sample(frame_bytes)
        if limit is None:
            return None
        active = usage["mlx_active_bytes"]
        cache = usage["mlx_cache_bytes"]
        needed = active + cache + projected_bytes
        if needed > limit:
            raise MemoryError(
                f"Simulation at step {step}: {needed:,} bytes exceed "
                f"max_working_set_bytes={limit:,} "
                f"(MLX active {active:,}, cache {cache:,}, planned frames {projected_bytes:,})"
            )
        return limit - active - projected_bytes
