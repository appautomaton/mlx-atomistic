"""Reproducible SHA-256 verified artifact bundles for enhanced sampling."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from mlx_atomistic._artifact_identity import _fsync_descriptor
from mlx_atomistic.enhanced_sampling.mbar import MBARResult, PMF2DResult

if TYPE_CHECKING:
    from mlx_atomistic.enhanced_sampling.metadynamics import MetadynamicsResult

ENHANCED_SAMPLING_BUNDLE_SCHEMA = "mlx-atomistic.enhanced-sampling.v1"
_MANIFEST_KEYS = frozenset({"schema", "units", "metadata", "artifacts"})

DEFAULT_BUNDLE_UNITS: dict[str, str] = {
    "angle": "radian",
    "length": "angstrom",
    "energy": "kilojoule_per_mole",
    "time": "picosecond",
    "temperature": "kelvin",
}


def _reject_json_constant(token: str) -> Any:
    msg = f"non-standard JSON constant {token!r} is not allowed"
    raise ValueError(msg)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    text = json.dumps(dict(payload), indent=2, sort_keys=True, allow_nan=False) + "\n"
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            _fsync_descriptor(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _sha256_and_size(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _validate_no_object_arrays(payload: Mapping[str, Any], *, label: str) -> dict[str, np.ndarray]:
    validated: dict[str, np.ndarray] = {}
    for key, value in payload.items():
        arr = np.asarray(value)
        if arr.dtype.hasobject:
            msg = f"{label} field {key!r} uses object dtype, which requires pickle"
            raise ValueError(msg)
        validated[str(key)] = arr
    return validated


def _build_umbrella_payload(
    umbrella_pmf: PMF2DResult,
    *,
    umbrella_mbar: MBARResult | None,
    umbrella_window_centers: object | None,
    umbrella_window_k: object | None,
    umbrella_window_g: object | None,
    umbrella_window_counts: object | None,
) -> dict[str, np.ndarray]:
    payload: dict[str, Any] = {
        "phi_edges": np.asarray(umbrella_pmf.phi_edges, dtype=np.float64),
        "psi_edges": np.asarray(umbrella_pmf.psi_edges, dtype=np.float64),
        "phi_centers": np.asarray(umbrella_pmf.phi_centers, dtype=np.float64),
        "psi_centers": np.asarray(umbrella_pmf.psi_centers, dtype=np.float64),
        "free_energy": np.asarray(umbrella_pmf.free_energy, dtype=np.float64),
        "uncertainty": np.asarray(umbrella_pmf.uncertainty, dtype=np.float64),
        "counts": np.asarray(umbrella_pmf.counts, dtype=np.int64),
        "neff": np.asarray(umbrella_pmf.neff, dtype=np.float64),
        "ref_bin": np.asarray(umbrella_pmf.ref_bin, dtype=np.int64),
        "kbt": np.asarray([float(umbrella_pmf.kbt)], dtype=np.float64),
    }
    if umbrella_pmf.window_histograms is not None:
        payload["window_histograms"] = np.asarray(umbrella_pmf.window_histograms, dtype=np.int64)
    if umbrella_mbar is not None:
        payload["mbar_free_energies"] = np.asarray(umbrella_mbar.free_energies, dtype=np.float64)
        payload["mbar_covariance"] = np.asarray(umbrella_mbar.covariance, dtype=np.float64)
        payload["mbar_overlap_matrix"] = np.asarray(umbrella_mbar.overlap_matrix, dtype=np.float64)
        payload["mbar_overlap_eigenvalues"] = np.asarray(
            umbrella_mbar.overlap_eigenvalues,
            dtype=np.float64,
        )
        payload["mbar_max_gradient"] = np.asarray(
            [float(umbrella_mbar.max_gradient)],
            dtype=np.float64,
        )
        payload["mbar_converged"] = np.asarray([bool(umbrella_mbar.converged)], dtype=bool)
        payload["mbar_n_iterations"] = np.asarray([int(umbrella_mbar.n_iterations)], dtype=np.int64)
    if umbrella_window_centers is not None:
        payload["window_centers"] = np.asarray(umbrella_window_centers, dtype=np.float64)
    if umbrella_window_k is not None:
        payload["window_k"] = np.asarray(umbrella_window_k, dtype=np.float64)
    if umbrella_window_g is not None:
        payload["window_g"] = np.asarray(umbrella_window_g, dtype=np.float64)
    if umbrella_window_counts is not None:
        payload["window_counts"] = np.asarray(umbrella_window_counts, dtype=np.int64)
    return _validate_no_object_arrays(payload, label="umbrella_pmf")


def _build_metadynamics_payload(metadynamics: MetadynamicsResult) -> dict[str, np.ndarray]:
    payload: dict[str, Any] = {
        "cv_steps": np.asarray(metadynamics.cv_steps, dtype=np.int64),
        "cv_time": np.asarray(metadynamics.cv_time, dtype=np.float64),
        "cv_trajectory": np.asarray(metadynamics.cv_trajectory, dtype=np.float64),
        "hill_steps": np.asarray(metadynamics.hill_steps, dtype=np.int64),
        "hill_time": np.asarray(metadynamics.hill_time, dtype=np.float64),
        "hill_centers": np.asarray(metadynamics.hill_centers, dtype=np.float64),
        "hill_heights": np.asarray(metadynamics.hill_heights, dtype=np.float64),
        "hill_sigmas": np.asarray(metadynamics.hill_sigmas, dtype=np.float64),
        "bias_snapshot_steps": np.asarray(metadynamics.bias_snapshot_steps, dtype=np.int64),
        "bias_snapshot_time": np.asarray(metadynamics.bias_snapshot_time, dtype=np.float64),
        "bias_snapshots": np.asarray(metadynamics.bias_snapshots, dtype=np.float64),
        "final_bias_grid": np.asarray(metadynamics.final_bias_grid, dtype=np.float64),
        "estimated_free_energy": np.asarray(metadynamics.estimated_free_energy, dtype=np.float64),
        "bias_factor": np.asarray([float(metadynamics.bias.bias_factor)], dtype=np.float64),
        "height": np.asarray([float(metadynamics.bias.height)], dtype=np.float64),
        "temperature": np.asarray([float(metadynamics.bias.temperature)], dtype=np.float64),
        "grid_widths": np.asarray(metadynamics.bias.grid_widths, dtype=np.int64),
    }
    for axis, (edges, centers) in enumerate(
        zip(metadynamics.grid_edges, metadynamics.grid_centers, strict=True)
    ):
        payload[f"grid_edges_{axis}"] = np.asarray(edges, dtype=np.float64)
        payload[f"grid_centers_{axis}"] = np.asarray(centers, dtype=np.float64)
    return _validate_no_object_arrays(payload, label="metadynamics")


def write_enhanced_sampling_bundle(
    output_dir: str | Path,
    *,
    metadata: Mapping[str, Any],
    umbrella_pmf: PMF2DResult | None = None,
    umbrella_mbar: MBARResult | None = None,
    umbrella_window_centers: object | None = None,
    umbrella_window_k: object | None = None,
    umbrella_window_g: object | None = None,
    umbrella_window_counts: object | None = None,
    unbiased_trajectory: Mapping[str, Any] | None = None,
    metadynamics: MetadynamicsResult | None = None,
    analysis: Mapping[str, Any] | None = None,
) -> Path:
    """Write a reproducible, SHA-256 verified enhanced-sampling bundle.

    Each provided section is written atomically as a compressed ``.npz`` file
    compatible with ``np.load(..., allow_pickle=False)`` and indexed by
    strict RFC 8259 ``manifest.json``.

    Args:
        output_dir: Destination directory for the bundle files.
        metadata: JSON-serializable run metadata (seeds, protocol, temperature,
            restraint form, solver diagnostics). Must contain no ``NaN`` or
            ``Infinity`` values.
        umbrella_pmf: Optional ``PMF2DResult`` written to ``umbrella_pmf.npz``.
        umbrella_mbar: Optional ``MBARResult`` bundled alongside ``umbrella_pmf``.
        umbrella_window_centers: Optional array of umbrella centers per window.
        umbrella_window_k: Optional array of restraint force constants per window.
        umbrella_window_g: Optional array of statistical inefficiencies per window.
        umbrella_window_counts: Optional array of sample counts per window.
        unbiased_trajectory: Optional mapping of NumPy arrays written to
            ``unbiased_trajectory.npz``.
        metadynamics: Optional ``MetadynamicsResult`` written to
            ``metadynamics.npz``.
        analysis: Optional mapping of post-processing NumPy arrays (such as
            conditional expectations, entropy decompositions, or convergence
            diagnostics) written to ``analysis.npz``.

    Returns:
        Resolved ``Path`` to the bundle directory.

    Raises:
        ValueError: If no sections are provided, umbrella companion arguments
            are supplied without ``umbrella_pmf``, metadata is not strict
            RFC 8259 JSON, or any array uses object dtype.
    """

    if not isinstance(metadata, Mapping):
        msg = "bundle metadata must be a mapping"
        raise ValueError(msg)
    metadata_dict = dict(metadata)
    try:
        json.dumps(metadata_dict, allow_nan=False)
    except (TypeError, ValueError) as exc:
        msg = f"bundle metadata must be strict RFC 8259 JSON: {exc}"
        raise ValueError(msg) from exc

    if analysis is not None and not isinstance(analysis, Mapping):
        msg = "analysis must be a mapping"
        raise ValueError(msg)

    if umbrella_pmf is None and any(
        value is not None
        for value in (
            umbrella_mbar,
            umbrella_window_centers,
            umbrella_window_k,
            umbrella_window_g,
            umbrella_window_counts,
        )
    ):
        msg = "umbrella_mbar and umbrella_window_* arguments require umbrella_pmf"
        raise ValueError(msg)

    if (
        umbrella_pmf is None
        and unbiased_trajectory is None
        and metadynamics is None
        and analysis is None
    ):
        msg = (
            "bundle must include at least one of "
            "umbrella_pmf, unbiased_trajectory, metadynamics, or analysis"
        )
        raise ValueError(msg)

    sections: list[tuple[str, dict[str, np.ndarray]]] = []
    if umbrella_pmf is not None:
        sections.append(
            (
                "umbrella_pmf.npz",
                _build_umbrella_payload(
                    umbrella_pmf,
                    umbrella_mbar=umbrella_mbar,
                    umbrella_window_centers=umbrella_window_centers,
                    umbrella_window_k=umbrella_window_k,
                    umbrella_window_g=umbrella_window_g,
                    umbrella_window_counts=umbrella_window_counts,
                ),
            )
        )
    if unbiased_trajectory is not None:
        sections.append(
            (
                "unbiased_trajectory.npz",
                _validate_no_object_arrays(unbiased_trajectory, label="unbiased_trajectory"),
            )
        )
    if metadynamics is not None:
        sections.append(("metadynamics.npz", _build_metadynamics_payload(metadynamics)))
    if analysis is not None:
        sections.append(
            (
                "analysis.npz",
                _validate_no_object_arrays(analysis, label="analysis"),
            )
        )

    from mlx_atomistic.io import _atomic_savez_compressed

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, dict[str, Any]] = {}
    for filename, arrays in sections:
        target = root / filename
        _atomic_savez_compressed(target, arrays)
        sha256, byte_size = _sha256_and_size(target)
        artifacts[filename] = {
            "path": filename,
            "byte_size": int(byte_size),
            "sha256": sha256,
        }

    manifest: dict[str, Any] = {
        "schema": ENHANCED_SAMPLING_BUNDLE_SCHEMA,
        "units": dict(DEFAULT_BUNDLE_UNITS),
        "metadata": metadata_dict,
        "artifacts": artifacts,
    }
    _atomic_write_json(root / "manifest.json", manifest)
    return root.resolve()


def verify_enhanced_sampling_bundle(bundle_dir: str | Path) -> dict[str, Any]:
    """Verify schema, path safety, sizes, SHA-256 digests, and NPZ readability.

    Args:
        bundle_dir: Directory containing ``manifest.json`` and artifact files.

    Returns:
        Parsed manifest dictionary.

    Raises:
        ValueError: If the manifest is missing, symlinked, malformed, contains
            non-standard JSON constants, unexpected keys, invalid field types,
            unsafe paths, or fails byte-size, SHA-256, or pickle-free NPZ
            verification.
    """

    root = Path(bundle_dir).resolve()
    manifest_path = root / "manifest.json"
    if manifest_path.is_symlink():
        msg = f"bundle manifest must not be a symlink: {manifest_path}"
        raise ValueError(msg)
    if not manifest_path.resolve().is_relative_to(root):
        msg = f"bundle manifest escapes bundle directory: {manifest_path}"
        raise ValueError(msg)
    if not manifest_path.is_file():
        msg = f"bundle manifest not found at {manifest_path}"
        raise ValueError(msg)
    try:
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        msg = f"failed to parse bundle manifest {manifest_path}: {exc}"
        raise ValueError(msg) from exc

    if not isinstance(manifest, dict):
        msg = "bundle manifest must be a JSON object"
        raise ValueError(msg)
    extra_keys = set(manifest) - _MANIFEST_KEYS
    missing_keys = _MANIFEST_KEYS - set(manifest)
    if extra_keys or missing_keys:
        msg = (
            f"bundle manifest keys must be exactly {sorted(_MANIFEST_KEYS)}, "
            f"got extra={sorted(extra_keys)}, missing={sorted(missing_keys)}"
        )
        raise ValueError(msg)
    if manifest.get("schema") != ENHANCED_SAMPLING_BUNDLE_SCHEMA:
        msg = (
            f"unexpected bundle schema {manifest.get('schema')!r}, "
            f"expected {ENHANCED_SAMPLING_BUNDLE_SCHEMA!r}"
        )
        raise ValueError(msg)
    if not isinstance(manifest.get("units"), dict):
        msg = "bundle manifest units must be a JSON object"
        raise ValueError(msg)
    if not isinstance(manifest.get("metadata"), dict):
        msg = "bundle manifest metadata must be a JSON object"
        raise ValueError(msg)
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        msg = "bundle manifest must declare a non-empty artifacts mapping"
        raise ValueError(msg)

    for key, record in artifacts.items():
        if not isinstance(record, dict):
            msg = f"artifact entry {key!r} must be a mapping"
            raise ValueError(msg)
        rel_path_raw = record.get("path")
        expected_size = record.get("byte_size")
        expected_sha = record.get("sha256")
        if not isinstance(rel_path_raw, str) or not rel_path_raw:
            msg = f"artifact entry {key!r} must specify a non-empty relative path"
            raise ValueError(msg)
        rel_path = Path(rel_path_raw)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            msg = f"artifact path {rel_path_raw!r} escapes bundle directory"
            raise ValueError(msg)
        candidate = (root / rel_path).resolve()
        if not candidate.is_relative_to(root):
            msg = f"artifact path {rel_path_raw!r} resolves outside bundle directory"
            raise ValueError(msg)
        if not candidate.is_file():
            msg = f"declared bundle artifact missing: {rel_path_raw!r}"
            raise ValueError(msg)
        actual_sha, actual_size = _sha256_and_size(candidate)
        if (
            isinstance(expected_size, bool)
            or not isinstance(expected_size, int)
            or actual_size != expected_size
        ):
            msg = (
                f"byte_size mismatch for {rel_path_raw!r}: "
                f"expected {expected_size!r}, got {actual_size}"
            )
            raise ValueError(msg)
        if not isinstance(expected_sha, str) or actual_sha != expected_sha:
            msg = (
                f"sha256 mismatch for {rel_path_raw!r}: "
                f"expected {expected_sha!r}, got {actual_sha!r}"
            )
            raise ValueError(msg)
        if candidate.suffix.lower() == ".npz":
            try:
                with np.load(candidate, allow_pickle=False) as loaded:
                    for name in loaded.files:
                        _ = loaded[name]
            except Exception as exc:
                msg = f"failed to read {rel_path_raw!r} with allow_pickle=False: {exc}"
                raise ValueError(msg) from exc

    return manifest


__all__ = [
    "ENHANCED_SAMPLING_BUNDLE_SCHEMA",
    "verify_enhanced_sampling_bundle",
    "write_enhanced_sampling_bundle",
]
