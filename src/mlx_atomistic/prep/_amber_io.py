"""Modular AMBER prmtop, ASCII restart/inpcrd, and NetCDF3 coordinate readers."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from mlx_atomistic.prep._errors import TopologyImportError
from mlx_atomistic.prep._parsing import (
    fixed_width_chunks,
    is_fortran_float,
    parse_amber_restart_header_atom_count,
    parse_fixed_width_floats,
    parse_fortran_float,
    read_magic_bytes,
    read_text_lines,
    split_fixed_width_float_tokens,
)

AMBER_AKMA_VELOCITY_TO_ANGSTROM_PER_PS = 20.45482706
AMBER_RESTART_FIELD_WIDTH = 12

_PAREN_FORMAT_RE = re.compile(r"\(([^)]*)\)")
_FORTRAN_DESCRIPTOR_RE = re.compile(r"(ES|EN|[AIFEDG])(\d+)", flags=re.IGNORECASE)
_FORTRAN_KIND_FALLBACK_RE = re.compile(r"\d*\s*(ES|EN|[AIFEDG])", flags=re.IGNORECASE)


@dataclass(frozen=True)
class AmberPrmtop:
    """Parsed AMBER prmtop flags and format metadata."""

    flags: dict[str, list[str] | list[int] | list[float]]
    formats: dict[str, str]
    path: Path | None = None
    flag_lines: dict[str, int] = field(default_factory=dict)

    def values(self, name: str) -> list[str] | list[int] | list[float]:
        """Return values for a required `%FLAG` section or raise `TopologyImportError`."""

        if name not in self.flags:
            msg = f"AMBER prmtop is missing required %FLAG {name}"
            raise TopologyImportError(msg)
        return self.flags[name]

    def optional_values(self, name: str) -> list[str] | list[int] | list[float]:
        """Return values for an optional `%FLAG` section, defaulting to an empty list."""

        return self.flags.get(name, [])


def _format_kind(format_line: str) -> str:
    paren_match = _PAREN_FORMAT_RE.search(format_line)
    if paren_match is None:
        return ""
    inner = paren_match.group(1)
    descriptor = _FORTRAN_DESCRIPTOR_RE.search(inner)
    if descriptor is not None:
        return descriptor.group(1).lower()
    fallback = _FORTRAN_KIND_FALLBACK_RE.search(inner)
    if fallback is None:
        return ""
    return fallback.group(1).lower()


def _format_width(format_line: str, *, default: int) -> int:
    paren_match = _PAREN_FORMAT_RE.search(format_line)
    target = paren_match.group(1) if paren_match is not None else format_line
    descriptor = _FORTRAN_DESCRIPTOR_RE.search(target)
    if descriptor is None:
        return default
    return int(descriptor.group(2))


def _fixed_width_chunks(line: str, width: int) -> Iterable[str]:
    return fixed_width_chunks(line, width)


def _numeric_or_split_values(line: str, format_line: str) -> list[str]:
    split_values = line.split()
    if _format_kind(format_line) not in {"i", "f", "e", "es", "en", "d", "g"}:
        return split_values
    width = _format_width(format_line, default=0)
    if width <= 0:
        return split_values
    fixed_values = [chunk.strip() for chunk in _fixed_width_chunks(line, width) if chunk.strip()]
    if len(fixed_values) > len(split_values) and all(" " not in val for val in fixed_values):
        return fixed_values
    return split_values


def _read_amber_prmtop(path: Path) -> AmberPrmtop:
    path = Path(path)
    lines = read_text_lines(
        path,
        label="AMBER prmtop",
        code="amber_missing_file",
        legacy_blocker="unsupported_terms:amber_malformed_topology",
    )
    current_flag: str | None = None
    current_format = ""
    data: dict[str, list[tuple[int, str]]] = {}
    formats: dict[str, str] = {}
    flag_lines: dict[str, int] = {}

    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.rstrip("\r\n")
        if line.startswith(("%COMMENT", "%VERSION")):
            continue
        if line.startswith("%FLAG"):
            parts = line.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                raise TopologyImportError(
                    code="amber_malformed_prmtop",
                    path=path,
                    line_number=line_number,
                    label="AMBER prmtop",
                    detail="bare %FLAG directive without a section name",
                    legacy_blocker="unsupported_terms:amber_malformed_topology",
                )
            current_flag = parts[1].strip()
            data[current_flag] = []
            flag_lines[current_flag] = line_number
            current_format = ""
            continue
        if line.startswith("%FORMAT"):
            current_format = line
            if current_flag is not None:
                formats[current_flag] = line
            continue
        if current_flag is None or not line:
            continue
        if _format_kind(current_format) == "a":
            if not line.strip():
                continue
            width = _format_width(current_format, default=4)
            data[current_flag].extend(
                (line_number, chunk.strip())
                for chunk in _fixed_width_chunks(line.rstrip(), width)
            )
        else:
            data[current_flag].extend(
                (line_number, token) for token in _numeric_or_split_values(line, current_format)
            )

    parsed: dict[str, list[str] | list[int] | list[float]] = {}
    for flag, entries in data.items():
        fmt = formats.get(flag, "")
        kind = _format_kind(fmt)
        if kind == "a":
            parsed[flag] = [value for _ln, value in entries]
        elif kind == "i":
            int_values: list[int] = []
            for token_line, value in entries:
                try:
                    int_values.append(int(value))
                except ValueError as exc:
                    raise TopologyImportError(
                        code="amber_malformed_prmtop",
                        path=path,
                        line_number=token_line,
                        section=f"%FLAG {flag}",
                        label="AMBER prmtop",
                        detail=str(exc),
                        legacy_blocker="unsupported_terms:amber_malformed_topology",
                    ) from exc
            parsed[flag] = int_values
        else:
            float_values: list[float] = []
            for token_line, value in entries:
                try:
                    float_values.append(parse_fortran_float(value))
                except ValueError as exc:
                    raise TopologyImportError(
                        code="amber_malformed_prmtop",
                        path=path,
                        line_number=token_line,
                        section=f"%FLAG {flag}",
                        label="AMBER prmtop",
                        detail=str(exc),
                        legacy_blocker="unsupported_terms:amber_malformed_topology",
                    ) from exc
            parsed[flag] = float_values

    return AmberPrmtop(flags=parsed, formats=formats, path=path, flag_lines=flag_lines)


def _parse_amber_float(token: str) -> float:
    return parse_fortran_float(token)


def _is_amber_float(token: str) -> bool:
    return is_fortran_float(token)


def _split_amber_restart_line(line: str) -> list[str]:
    """Split one AMBER restart/inpcrd data line into its numeric fields.

    The format is fixed-width `6F12.7`, so a value that fills all twelve
    columns leaves no space before the following value. Whitespace splitting is
    attempted first so free-format files keep their existing behavior, falling
    back to 12-column slicing when whitespace tokens fail float parsing.
    """

    return split_fixed_width_float_tokens(line, AMBER_RESTART_FIELD_WIDTH)


def _read_amber_restart(
    path: Path,
    *,
    expect_periodic_box: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = Path(path)
    magic = read_magic_bytes(
        path,
        4,
        label="AMBER coordinate file",
        code="amber_missing_file",
        legacy_blocker="unsupported_terms:amber_malformed_topology",
    )
    if magic[:3] == b"CDF":
        return _read_amber_netcdf_restart(path, expect_periodic_box=expect_periodic_box)
    if magic[:4] == b"\x89HDF":
        raise TopologyImportError(
            code="amber_netcdf4_unsupported",
            path=path,
            label="AMBER coordinate file",
            detail="HDF5/NetCDF4 restart files are not supported by the NetCDF3 reader",
            legacy_blocker="unsupported_terms:amber_malformed_topology",
        )

    lines = read_text_lines(
        path,
        label="AMBER coordinate file",
        code="amber_missing_file",
        legacy_blocker="unsupported_terms:amber_malformed_topology",
    )
    if len(lines) < 2:
        raise TopologyImportError(
            code="amber_malformed_coordinates",
            path=path,
            line_number=max(1, len(lines)),
            label="AMBER coordinate file",
            detail="AMBER coordinate file is too short",
            legacy_blocker="unsupported_terms:amber_malformed_topology",
        )
    try:
        atom_count = parse_amber_restart_header_atom_count(lines[1])
    except ValueError as exc:
        raise TopologyImportError(
            code="amber_malformed_coordinates",
            path=path,
            line_number=2,
            label="AMBER coordinate file",
            detail=str(exc),
            legacy_blocker="unsupported_terms:amber_malformed_topology",
        ) from exc

    values: list[float] = []
    nonempty_data_lines = 0
    last_line_count = 0
    for line_number, line in enumerate(lines[2:], start=3):
        try:
            row_values = parse_fixed_width_floats(line, AMBER_RESTART_FIELD_WIDTH)
        except ValueError as exc:
            raise TopologyImportError(
                code="amber_malformed_coordinates",
                path=path,
                line_number=line_number,
                label="AMBER coordinate file",
                detail=str(exc),
                legacy_blocker="unsupported_terms:amber_malformed_topology",
            ) from exc
        if row_values:
            values.extend(row_values)
            nonempty_data_lines += 1
            last_line_count = len(row_values)

    coordinate_count = 3 * atom_count
    if len(values) < coordinate_count:
        raise TopologyImportError(
            code="amber_malformed_coordinates",
            path=path,
            label="AMBER coordinate file",
            detail=f"AMBER coordinate file has fewer than {coordinate_count} coordinate values",
            legacy_blocker="unsupported_terms:amber_malformed_topology",
        )
    positions = np.asarray(values[:coordinate_count], dtype=np.float32).reshape((atom_count, 3))
    if not np.all(np.isfinite(positions)):
        raise TopologyImportError(
            code="amber_malformed_coordinates",
            path=path,
            label="AMBER coordinate file",
            detail="non-finite coordinate values in AMBER restart",
            legacy_blocker="unsupported_terms:amber_malformed_topology",
        )

    remainder = values[coordinate_count:]
    velocities = np.asarray([], dtype=np.float32)
    cell_lengths = np.asarray([], dtype=np.float32)
    cell_matrix = np.asarray([], dtype=np.float32)
    box_value_count = 0
    if expect_periodic_box:
        if len(remainder) == coordinate_count + 6:
            box_value_count = 6
        elif len(remainder) == coordinate_count + 3:
            box_value_count = 3
        elif len(remainder) == 6:
            if coordinate_count == 6 and nonempty_data_lines > 1 and last_line_count != 6:
                box_value_count = 0
            else:
                box_value_count = 6
        elif len(remainder) == 3:
            if coordinate_count == 3 and nonempty_data_lines > 1 and last_line_count != 3:
                box_value_count = 0
            else:
                box_value_count = 3

    if len(remainder) - box_value_count == coordinate_count:
        raw_velocities = np.asarray(
            remainder[:coordinate_count],
            dtype=np.float64,
        ).reshape((atom_count, 3))
        if not np.all(np.isfinite(raw_velocities)):
            raise TopologyImportError(
                code="amber_malformed_coordinates",
                path=path,
                label="AMBER coordinate file",
                detail="non-finite velocity values in AMBER restart",
                legacy_blocker="unsupported_terms:amber_malformed_topology",
            )
        velocities = (raw_velocities * AMBER_AKMA_VELOCITY_TO_ANGSTROM_PER_PS).astype(np.float32)
        if not np.all(np.isfinite(velocities)):
            raise TopologyImportError(
                code="amber_malformed_coordinates",
                path=path,
                label="AMBER coordinate file",
                detail="velocity values overflow float32 in AMBER restart",
                legacy_blocker="unsupported_terms:amber_malformed_topology",
            )
        remainder = remainder[coordinate_count:]

    if box_value_count == 0 and remainder:
        msg = "unsupported_terms:amber_restart_remainder"
        raise TopologyImportError(msg)
    if len(remainder) in {3, 6}:
        cell_lengths = np.asarray(remainder[:3], dtype=np.float32)
        _validate_amber_box_lengths(cell_lengths)
    if len(remainder) == 6:
        cell_angles = np.asarray(remainder[3:6], dtype=np.float32)
        cell_matrix = _cell_matrix_from_lengths_angles(cell_lengths, cell_angles)
        cell_lengths = np.linalg.norm(cell_matrix, axis=1).astype(np.float32)
    return positions, velocities, cell_lengths, cell_matrix


def _read_amber_netcdf_restart(
    path: Path,
    *,
    expect_periodic_box: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = Path(path)
    try:
        from scipy.io import netcdf_file
    except ImportError as exc:  # pragma: no cover - scipy is a project dependency.
        msg = "unsupported_terms:amber_netcdf_restart_requires_scipy"
        raise TopologyImportError(msg) from exc
    try:
        with netcdf_file(path, "r", mmap=False) as restart:
            if "coordinates" not in restart.variables:
                msg = "unsupported_terms:amber_netcdf_restart_missing_coordinates"
                raise TopologyImportError(msg)
            positions = np.asarray(restart.variables["coordinates"].data, dtype=np.float32)
            if "velocities" in restart.variables:
                velocity_var = restart.variables["velocities"]
                raw_scale = getattr(velocity_var, "scale_factor", None)
                if raw_scale is None:
                    velocity_scale = AMBER_AKMA_VELOCITY_TO_ANGSTROM_PER_PS
                else:
                    scale_values = np.asarray(raw_scale, dtype=np.float64).reshape(-1)
                    if (
                        scale_values.size != 1
                        or not np.isfinite(scale_values[0])
                        or scale_values[0] <= 0.0
                    ):
                        msg = "unsupported_terms:amber_malformed_netcdf_restart"
                        raise TopologyImportError(msg)
                    velocity_scale = float(scale_values[0])
                raw_velocities = np.asarray(velocity_var.data, dtype=np.float64)
                velocities = (raw_velocities * velocity_scale).astype(np.float32)
            else:
                velocities = np.asarray([], dtype=np.float32)
            cell_lengths = (
                np.asarray(restart.variables["cell_lengths"].data, dtype=np.float32)
                if "cell_lengths" in restart.variables
                else np.asarray([], dtype=np.float32)
            )
            cell_angles = (
                np.asarray(restart.variables["cell_angles"].data, dtype=np.float32)
                if "cell_angles" in restart.variables
                else np.asarray([], dtype=np.float32)
            )
    except TopologyImportError:
        raise
    except (OSError, TypeError, ValueError) as exc:
        raise TopologyImportError(
            code="amber_malformed_netcdf_restart",
            path=path,
            label="AMBER NetCDF restart",
            detail=str(exc),
            legacy_blocker="unsupported_terms:amber_malformed_netcdf_restart",
        ) from exc

    if positions.ndim != 2 or positions.shape[1] != 3 or not np.all(np.isfinite(positions)):
        msg = "unsupported_terms:amber_malformed_netcdf_restart"
        raise TopologyImportError(msg)
    if velocities.size and (
        velocities.shape != positions.shape or not np.all(np.isfinite(velocities))
    ):
        msg = "unsupported_terms:amber_malformed_netcdf_restart"
        raise TopologyImportError(msg)
    if expect_periodic_box:
        _validate_amber_box_lengths(cell_lengths)
    cell_matrix = np.asarray([], dtype=np.float32)
    if cell_angles.size == 3:
        cell_matrix = _cell_matrix_from_lengths_angles(cell_lengths, cell_angles)
        cell_lengths = np.linalg.norm(cell_matrix, axis=1).astype(np.float32)
    return positions, velocities, cell_lengths, cell_matrix


def _amber_box_from_topology(topology: AmberPrmtop) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(topology.optional_values("BOX_DIMENSIONS"), dtype=np.float32)
    if values.size < 4:
        return np.asarray([], dtype=np.float32), np.asarray([], dtype=np.float32)
    beta = float(values[0])
    lengths = values[1:4].astype(np.float32)
    if not np.isfinite(beta):
        msg = "unsupported_terms:amber_invalid_periodic_box"
        raise TopologyImportError(msg)
    _validate_amber_box_lengths(lengths)
    if abs(beta - 90.0) <= 1.0e-5:
        return lengths, np.asarray([], dtype=np.float32)
    angles = np.asarray([beta, beta, beta], dtype=np.float32)
    matrix = _cell_matrix_from_lengths_angles(lengths, angles)
    return np.linalg.norm(matrix, axis=1).astype(np.float32), matrix


def _validate_amber_box_lengths(lengths: np.ndarray) -> None:
    lengths = np.asarray(lengths, dtype=np.float64)
    if lengths.shape != (3,) or not np.all(np.isfinite(lengths)) or np.any(lengths <= 0.0):
        msg = "unsupported_terms:amber_invalid_periodic_box"
        raise TopologyImportError(msg)


def _require_valid_amber_periodic_box(cell_lengths: np.ndarray, cell_matrix: np.ndarray) -> None:
    _validate_amber_box_lengths(cell_lengths)
    matrix = np.asarray(cell_matrix, dtype=np.float64)
    if matrix.size == 0:
        return
    if (
        matrix.shape != (3, 3)
        or not np.all(np.isfinite(matrix))
        or np.any(np.linalg.norm(matrix, axis=1) <= 0.0)
        or abs(float(np.linalg.det(matrix))) <= 1.0e-12
    ):
        msg = "unsupported_terms:amber_invalid_periodic_box"
        raise TopologyImportError(msg)


def _cell_matrix_from_lengths_angles(lengths: np.ndarray, angles: np.ndarray) -> np.ndarray:
    lengths = np.asarray(lengths, dtype=np.float64)
    angles = np.asarray(angles, dtype=np.float64)
    if lengths.shape != (3,) or angles.shape != (3,):
        msg = "unsupported_terms:amber_invalid_periodic_box"
        raise TopologyImportError(msg)
    if not np.all(np.isfinite(lengths)) or not np.all(np.isfinite(angles)):
        msg = "unsupported_terms:amber_invalid_periodic_box"
        raise TopologyImportError(msg)
    if np.any(lengths <= 0.0):
        msg = "unsupported_terms:amber_invalid_periodic_box"
        raise TopologyImportError(msg)
    alpha, beta, gamma = np.deg2rad(angles)
    sin_gamma = np.sin(gamma)
    if abs(float(sin_gamma)) < 1.0e-7:
        msg = "unsupported_terms:amber_invalid_periodic_box"
        raise TopologyImportError(msg)
    ax = lengths[0]
    bx = lengths[1] * np.cos(gamma)
    by = lengths[1] * sin_gamma
    cx = lengths[2] * np.cos(beta)
    cy = lengths[2] * (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / sin_gamma
    cz2 = lengths[2] * lengths[2] - cx * cx - cy * cy
    if cz2 <= 0.0:
        msg = "unsupported_terms:amber_invalid_periodic_box"
        raise TopologyImportError(msg)
    return np.asarray(
        [
            [ax, 0.0, 0.0],
            [bx, by, 0.0],
            [cx, cy, np.sqrt(cz2)],
        ],
        dtype=np.float32,
    )


__all__ = [
    "AMBER_AKMA_VELOCITY_TO_ANGSTROM_PER_PS",
    "AMBER_RESTART_FIELD_WIDTH",
    "AmberPrmtop",
    "_amber_box_from_topology",
    "_cell_matrix_from_lengths_angles",
    "_fixed_width_chunks",
    "_format_kind",
    "_format_width",
    "_is_amber_float",
    "_numeric_or_split_values",
    "_parse_amber_float",
    "_read_amber_netcdf_restart",
    "_read_amber_prmtop",
    "_read_amber_restart",
    "_require_valid_amber_periodic_box",
    "_split_amber_restart_line",
    "_validate_amber_box_lengths",
]
