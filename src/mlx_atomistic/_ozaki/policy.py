"""Integer range proofs and CPU dispatch for binary64 matrix products."""

from dataclasses import dataclass
from math import prod
from sys import platform

import numpy as np

# Source: Ozaki et al., arXiv:2504.08009, equation 19, followed by six smaller primes.
MODULI = (
    256,
    255,
    253,
    251,
    247,
    239,
    233,
    229,
    227,
    223,
    217,
    211,
    199,
    197,
    193,
    191,
    181,
    179,
    173,
    167,
    163,
    157,
)
PREFIXES = (14, 16, 18, 20, 22)
HEADROOM = {s: prod(MODULI[:s]).bit_length() - 2 for s in (7, 8, *PREFIXES)}
SLAB_K = 65_536
MAX_WORKSPACE = 512 << 20
_INT32_MAX = (1 << 31) - 1


def max_safe_k(modulus: int) -> int:
    """Return the last safe signed INT32 dot length for centered residues."""
    if modulus not in MODULI:
        raise ValueError("Unsupported modulus")
    return _INT32_MAX // (modulus // 2) ** 2


def choose_prefix(left_bits: int, right_bits: int, k: int, *, allow_14: bool = False) -> int | None:
    """Bound the entire dot, including all slabs, before selecting its CRT prefix."""
    if min(left_bits, right_bits, k) < 0:
        raise ValueError("Bit widths and dot length must be nonnegative")
    required = left_bits + right_bits + max(0, k - 1).bit_length()
    choices = PREFIXES if allow_14 else PREFIXES[1:]
    return next((s for s in choices if required <= HEADROOM[s]), None)


def validate_shape(m: int, n: int, k: int, itemsize: int) -> None:
    """Reject impossible host byte counts before allocating buffers."""
    if min(m, n, k) < 0 or itemsize <= 0:
        raise ValueError("Invalid matrix dimensions or item size")
    if max(m * k, k * n, m * n) > np.iinfo(np.intp).max // itemsize:
        raise OverflowError("Matrix byte count exceeds host addressing")


def workspace_bytes(m: int, n: int, k: int, prefix: int) -> int:
    """Budget one real Metal tile with packed planes and one INT32 accumulator."""
    validate_shape(m, n, k, 8)
    if prefix not in PREFIXES:
        raise ValueError("Unsupported binary64 prefix")
    slab = min(k, SLAB_K)
    limbs = (prod(MODULI[:prefix]).bit_length() + 31) // 32
    return prefix * (m * slab + slab * n + m * n) + 4 * (1 + limbs) * m * n


@dataclass(frozen=True)
class Hardware:
    """Host facts used for admission without initializing or probing a GPU."""

    system: str = platform
    gpu_stream: bool = False
    metal: bool = False
    macos_major: int = 0
    apple_family: int | None = None
    recommended_bytes: int | None = None


def metal_rejection(
    host: Hardware, m: int, n: int, k: int, *, prefix: int = 16, workspace: int = MAX_WORKSPACE
) -> str:
    """Explain why automatic dispatch stays on CPU, including on unvalidated Apple10."""
    scratch = workspace_bytes(m, n, k, prefix)
    if workspace < 0:
        raise ValueError("Workspace budget must be nonnegative")
    if host.system != "darwin":
        return "non-Apple host"
    if not host.gpu_stream:
        return "CPU stream"
    if not host.metal or host.macos_major < 26:
        return "Metal 4 unavailable"
    if host.apple_family in (7, 8, 9):
        return "no integer matrix hardware"
    if host.apple_family != 10:
        return "unknown GPU family"
    if max(m, n, k, m * n, m * min(k, SLAB_K), n * min(k, SLAB_K)) > _INT32_MAX:
        return "index range"
    if min(m, n, k) < 256 or 2 * m * n * k < 2**31:
        return "small product"
    if host.recommended_bytes is None:
        return "unknown memory budget"
    if scratch > min(workspace, MAX_WORKSPACE, host.recommended_bytes // 10):
        return "workspace limit"
    return "Metal execution not validated"


def blas_provider() -> str:
    """Report NumPy's configured BLAS without assuming a provider from the OS."""
    config = getattr(np.__config__, "CONFIG", {})
    return config.get("Build Dependencies", {}).get("blas", {}).get("name", "unknown")
