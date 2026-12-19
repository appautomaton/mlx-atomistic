"""Shared fixed-width, Fortran-float, PDB, and XSC parsing primitives."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np

from mlx_atomistic.prep._errors import TopologyImportError

_FLOAT32_MAX = float(np.finfo(np.float32).max)
_HYBRID36_DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_HYBRID36_LOWER = "0123456789abcdefghijklmnopqrstuvwxyz"


def normalize_path_sequence(paths: str | Path | Sequence[str | Path]) -> tuple[Path, ...]:
    """Normalize a single path or sequence of paths into a tuple of `Path` objects."""

    if isinstance(paths, (str, Path)):
        return (Path(paths),)
    return tuple(Path(item) for item in paths)


def read_magic_bytes(
    path: Path,
    count: int = 4,
    *,
    label: str,
    code: str,
    legacy_blocker: str | None = None,
) -> bytes:
    """Read only the first `count` bytes of a file without loading the full file."""

    try:
        with path.open("rb") as handle:
            return handle.read(count)
    except OSError as exc:
        raise TopologyImportError(
            code=code,
            category="missing_input" if isinstance(exc, FileNotFoundError) else "malformed_input",
            path=path,
            label=label,
            detail=str(exc),
            legacy_blocker=legacy_blocker,
        ) from exc


def iter_text_lines(
    path: Path,
    *,
    label: str,
    code: str,
    legacy_blocker: str | None = None,
) -> Iterator[str]:
    """Stream records from large inputs and retain structured read errors."""

    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                yield line.removesuffix("\n")
    except OSError as exc:
        raise TopologyImportError(
            code=code,
            category="missing_input" if isinstance(exc, FileNotFoundError) else "malformed_input",
            path=path,
            label=label,
            detail=str(exc),
            legacy_blocker=legacy_blocker,
        ) from exc


def read_text_lines(
    path: Path,
    *,
    label: str,
    code: str,
    legacy_blocker: str | None = None,
) -> list[str]:
    """Read UTF-8 text lines with safe replacement decoding and structured I/O errors."""

    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise TopologyImportError(
            code=code,
            category="missing_input" if isinstance(exc, FileNotFoundError) else "malformed_input",
            path=path,
            label=label,
            detail=str(exc),
            legacy_blocker=legacy_blocker,
        ) from exc


def parse_fortran_float(token: str) -> float:
    """Parse an IEEE or Fortran `D`/`d`-exponent floating-point token."""

    try:
        return float(token)
    except ValueError:
        if "D" in token or "d" in token:
            return float(token.replace("D", "E").replace("d", "e"))
        raise


def is_fortran_float(token: str) -> bool:
    """Return whether `token` parses as a valid IEEE or Fortran float."""

    try:
        parse_fortran_float(token)
    except ValueError:
        return False
    return True


def is_finite_float32(value: float) -> bool:
    """Return whether `value` is finite and representable in IEEE float32."""

    return -_FLOAT32_MAX <= value <= _FLOAT32_MAX


def fixed_width_chunks(raw_line: str, width: int) -> Iterable[str]:
    """Yield fixed-width slices of `raw_line` without stripping leading columns."""

    line = raw_line.rstrip("\r\n")
    for start in range(0, len(line), width):
        yield line[start : start + width]


def split_fixed_width_float_tokens(raw_line: str, width: int) -> list[str]:
    """Split a numeric line on whitespace, falling back to fixed-width `width` slices.

    Preserves leading whitespace during fixed-width slicing so right-justified
    Fortran fields (such as AMBER `6F12.7` or CHARMM `3F10.5`) retain exact
    column alignment when full-width negative or 4-digit numbers touch adjacent
    fields. If neither interpretation produces valid floats, returns the
    whitespace tokens so the caller raises its malformed-input error.
    """

    body = raw_line.rstrip()
    if not body:
        return []
    tokens = body.split()
    if all(is_fortran_float(token) for token in tokens):
        return tokens
    if width > 0 and len(body) % width == 0:
        fields = [body[start : start + width].strip() for start in range(0, len(body), width)]
        if fields and all(
            field and " " not in field and is_fortran_float(field) for field in fields
        ):
            return fields
    return tokens


def parse_fixed_width_floats(raw_line: str, width: int) -> list[float]:
    """Parse one line of floats in a single pass with `width`-column fallback."""

    body = raw_line.rstrip()
    if not body:
        return []
    tokens = body.split()
    try:
        return [parse_fortran_float(token) for token in tokens]
    except ValueError:
        if width > 0 and len(body) % width == 0:
            fields = [body[start : start + width].strip() for start in range(0, len(body), width)]
            if fields and all(field and " " not in field for field in fields):
                return [parse_fortran_float(field) for field in fields]
        raise


def parse_fixed_width_ints(raw_line: str, width: int) -> list[int]:
    """Parse one line of integers in a single pass with `width`-column fallback."""

    body = raw_line.rstrip()
    if not body:
        return []
    tokens = body.split()
    try:
        return [int(token) for token in tokens]
    except ValueError:
        if width > 0 and len(body) % width == 0:
            fields = [body[start : start + width].strip() for start in range(0, len(body), width)]
            if fields and all(field and " " not in field for field in fields):
                return [int(field) for field in fields]
        raise


def parse_amber_restart_header_atom_count(raw_header_line: str) -> int:
    """Parse `atom_count` from line 2 of an AMBER ASCII `.inpcrd`/`.rst7` file.

    Handles both whitespace-separated headers (`58433  0.1000000E+03`) and
    fixed-width Fortran `(I5,5E15.7)` / `(I6,5E15.7)` / `(I7,5E15.7)` headers
    where a full-width atom count touches a negative time (`100000-0.1000000E+01`).
    """

    stripped = raw_header_line.strip()
    if not stripped:
        raise ValueError("empty AMBER header line")
    first_token = stripped.split()[0]
    try:
        count = int(first_token)
    except ValueError:
        raw = raw_header_line.rstrip("\r\n")
        count = -1
        for width in (5, 6, 7, 8):
            if len(raw) > width and raw[width] in {"-", "+"}:
                head = raw[:width].strip()
                tail = raw[width:].strip()
                if head and " " not in head and tail and is_fortran_float(tail.split()[0]):
                    try:
                        candidate = int(head)
                    except ValueError:
                        continue
                    if candidate > 0:
                        count = candidate
                        break
        if count <= 0:
            raise
    if count <= 0:
        raise ValueError(f"non-positive AMBER atom count: {count}")
    return count


def _infer_decimal_field_width(segment: str, *, expected_fields: int, default: int = 8) -> int:
    dots: list[int] = []
    start = 0
    while len(dots) < expected_fields:
        pos = segment.find(".", start)
        if pos < 0:
            break
        dots.append(pos)
        start = pos + 1
    if len(dots) >= 2:
        width = dots[1] - dots[0]
        if width >= 4 and (len(dots) < 3 or dots[2] - dots[1] == width):
            return width
    return default


def parse_gro_numeric_tail(
    raw_line: str,
) -> tuple[tuple[float, float, float], tuple[float, float, float] | None]:
    """Parse `(x, y, z)` and optional `(vx, vy, vz)` from columns 20+ of a `.gro` atom line.

    Follows the GROMACS `groio.cpp` specification: attempts whitespace splitting
    when 3 or 6 clean floats are separated by spaces, and falls back to fixed-width
    slicing inferred from decimal-point spacing (`p2 - p1`, default 8 columns)
    whenever full-width coordinates (`<= -100.000 nm`) or velocities
    (`<= -10.0000 nm/ps`) glue adjacent fields together.
    """

    if len(raw_line) <= 20:
        raise ValueError("GROMACS atom line shorter than 20-column atom prefix")
    tail = raw_line[20:].rstrip("\r\n")
    tokens = tail.split()
    if len(tokens) in {3, 6}:
        try:
            floats = [parse_fortran_float(tok) for tok in tokens]
            pos = (floats[0], floats[1], floats[2])
            vel = (floats[3], floats[4], floats[5]) if len(floats) == 6 else None
            return pos, vel
        except ValueError:
            pass

    trimmed_tail = tail.rstrip()
    coord_width = _infer_decimal_field_width(trimmed_tail, expected_fields=3, default=8)
    coord_end = 3 * coord_width
    if len(trimmed_tail) < coord_end:
        raise ValueError(f"cannot slice 3 coordinates of width {coord_width} from {trimmed_tail!r}")
    coord_chunks = [trimmed_tail[i * coord_width : (i + 1) * coord_width].strip() for i in range(3)]
    if any(not chunk or " " in chunk for chunk in coord_chunks):
        raise ValueError(f"invalid fixed-width GROMACS coordinate fields in {trimmed_tail!r}")
    pos = (
        parse_fortran_float(coord_chunks[0]),
        parse_fortran_float(coord_chunks[1]),
        parse_fortran_float(coord_chunks[2]),
    )

    vel_segment = trimmed_tail[coord_end:]
    if not vel_segment.strip():
        return pos, None

    vel_tokens = vel_segment.split()
    if len(vel_tokens) == 3:
        try:
            vfloats = [parse_fortran_float(tok) for tok in vel_tokens]
            return pos, (vfloats[0], vfloats[1], vfloats[2])
        except ValueError:
            pass

    vel_width = _infer_decimal_field_width(vel_segment, expected_fields=3, default=8)
    if len(vel_segment) != 3 * vel_width:
        raise ValueError(f"unexpected GROMACS velocity tail {vel_segment!r}")
    vel_chunks = [vel_segment[i * vel_width : (i + 1) * vel_width].strip() for i in range(3)]
    if any(not chunk or " " in chunk for chunk in vel_chunks):
        raise ValueError(f"invalid fixed-width GROMACS velocity fields in {vel_segment!r}")
    vel = (
        parse_fortran_float(vel_chunks[0]),
        parse_fortran_float(vel_chunks[1]),
        parse_fortran_float(vel_chunks[2]),
    )
    return pos, vel


def _encode_base36(value: int, width: int, alphabet: str) -> str:
    chars = ["0"] * width
    rem = value
    for idx in range(width - 1, -1, -1):
        rem, digit = divmod(rem, 36)
        chars[idx] = alphabet[digit]
    return "".join(chars)


def format_pdb_field_hybrid36(value: int, width: int) -> str:
    """Format a PDB serial (`width=5`) or residue ID (`width=4`) without column overflow."""

    max_decimal = 10**width - 1
    min_decimal = -(10 ** (width - 1) - 1)
    if min_decimal <= value <= max_decimal:
        return f"{value:{width}d}"
    if value > max_decimal:
        span = 26 * (36 ** (width - 1))
        offset = value - (max_decimal + 1)
        if offset < span:
            return _encode_base36(10 * (36 ** (width - 1)) + offset, width, _HYBRID36_DIGITS)
        offset -= span
        if offset < span:
            return _encode_base36(10 * (36 ** (width - 1)) + offset, width, _HYBRID36_LOWER)
    wrapped = value % (10**width)
    return f"{wrapped:{width}d}"


def parse_pdb_int_hybrid36(token: str) -> int:
    """Parse a standard decimal or hybrid-36 PDB serial / residue integer field."""

    stripped = token.strip()
    if not stripped:
        raise ValueError("empty PDB integer field")
    try:
        return int(stripped)
    except ValueError:
        width = len(token)
        first = stripped[0]
        max_decimal = 10**width - 1
        if (
            len(stripped) == width
            and "A" <= first <= "Z"
            and all(c in _HYBRID36_DIGITS for c in stripped)
        ):
            raw = int(stripped, 36) - 10 * (36 ** (width - 1))
            return max_decimal + 1 + raw
        if (
            len(stripped) == width
            and "a" <= first <= "z"
            and all(c in _HYBRID36_LOWER for c in stripped)
        ):
            span = 26 * (36 ** (width - 1))
            raw = int(stripped.upper(), 36) - 10 * (36 ** (width - 1))
            return max_decimal + 1 + span + raw
        raise


def empty_index_array(columns: int) -> np.ndarray:
    """Return an empty `int32` index array with shape `(0, columns)`."""

    return np.empty((0, columns), dtype=np.int32)


def cell_matrix_from_lengths_angles(
    lengths: np.ndarray,
    angles: np.ndarray,
    *,
    error_blocker: str = "unsupported_terms:amber_invalid_periodic_box",
) -> np.ndarray:
    """Construct a lower-triangular 3x3 periodic cell matrix from lengths (Å) and angles (deg)."""

    lengths_f64 = np.asarray(lengths, dtype=np.float64)
    angles_f64 = np.asarray(angles, dtype=np.float64)
    if lengths_f64.shape != (3,) or angles_f64.shape != (3,):
        raise TopologyImportError(error_blocker)
    if not np.all(np.isfinite(lengths_f64)) or not np.all(np.isfinite(angles_f64)):
        raise TopologyImportError(error_blocker)
    if np.any(lengths_f64 <= 0.0):
        raise TopologyImportError(error_blocker)
    # The three inter-vector angles must form a non-degenerate spherical triangle.
    angle_sum = float(angles_f64.sum())
    if np.any(angles_f64 <= 0) or angle_sum >= 360 or 2 * max(angles_f64) >= angle_sum:
        raise TopologyImportError(error_blocker)
    alpha, beta, gamma = np.deg2rad(angles_f64)
    sin_gamma = np.sin(gamma)
    if abs(float(sin_gamma)) < 1.0e-7:
        raise TopologyImportError(error_blocker)
    ax = lengths_f64[0]
    bx = lengths_f64[1] * np.cos(gamma)
    by = lengths_f64[1] * sin_gamma
    cx = lengths_f64[2] * np.cos(beta)
    cy = lengths_f64[2] * (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / sin_gamma
    cz2 = lengths_f64[2] * lengths_f64[2] - cx * cx - cy * cy
    if cz2 <= 0.0:
        raise TopologyImportError(error_blocker)
    return np.asarray(
        [
            [ax, 0.0, 0.0],
            [bx, by, 0.0],
            [cx, cy, np.sqrt(cz2)],
        ],
        dtype=np.float32,
    )


def read_xsc_box_vectors(path: Path) -> tuple[int | None, np.ndarray] | None:
    """Read the latest valid 3x3 periodic box row (`a_x..c_z`) from a NAMD/ACEMD `.xsc` file."""

    latest: tuple[int | None, np.ndarray] | None = None
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 10:
            continue
        try:
            step: int | None = int(fields[0])
        except ValueError:
            step = None
        try:
            vectors = np.asarray(
                [parse_fortran_float(v) for v in fields[1:10]], dtype=np.float64
            ).reshape((3, 3))
        except ValueError:
            continue
        latest = (step, vectors)
    return latest
