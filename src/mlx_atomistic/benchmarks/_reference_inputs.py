"""Read-only resolver for pinned external reference inputs.

This module uses only the Python standard library and makes no network calls.
It resolves assets from the materialized reference-input store and never falls
back to local upstream source checkouts.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from mlx_atomistic.benchmarks._paths import REFERENCE_INPUTS_ROOT

MANIFEST_SCHEMA = "mlx-atomistic.reference-inputs-manifest.v1"
MANIFEST_PATH = Path(__file__).with_name("data") / "reference_inputs_manifest.json"
REFERENCE_INPUTS_ENV_VAR = "MLX_ATOMISTIC_REFERENCE_INPUTS_DIR"
MATERIALIZER_HINT = (
    "uv run --no-project python scripts/materialize_reference_inputs.py "
    "--from-vendors (or --fetch)"
)
_HEX_DIGITS = frozenset("0123456789abcdef")


class ReferenceInputMissingError(FileNotFoundError):
    """Raised when a pinned reference input file has not been materialized."""


class ReferenceInputIntegrityError(ValueError):
    """Raised when a materialized reference input fails size or SHA-256 checks."""


@dataclass(frozen=True)
class ReferenceInputAsset:
    """Metadata for one pinned external reference input file."""

    asset_id: str
    local_relpath: str
    byte_size: int
    sha256: str
    groups: tuple[str, ...]
    project: str
    tag: str
    commit: str
    repo: str
    repo_relpath: str
    raw_url: str


def _validate_safe_relpath(raw: str, *, field_name: str) -> str:
    if not raw or "\x00" in raw or "\\" in raw:
        msg = f"reference input {field_name} must be a safe non-empty relative path: {raw!r}"
        raise ValueError(msg)
    rel = Path(raw)
    if rel.is_absolute() or not rel.parts or any(part in ("", ".", "..") for part in rel.parts):
        msg = f"reference input {field_name} must be safe and relative: {raw!r}"
        raise ValueError(msg)
    return raw


def _parse_asset(raw: dict[str, Any]) -> ReferenceInputAsset:
    upstream = raw["upstream"]
    asset_id = str(raw["asset_id"])
    local_relpath = _validate_safe_relpath(
        str(raw["local_relpath"]), field_name="local_relpath"
    )
    byte_size = int(raw["byte_size"])
    sha256 = str(raw["sha256"]).lower()
    if byte_size <= 0 or len(sha256) != 64 or any(ch not in _HEX_DIGITS for ch in sha256):
        msg = f"invalid size or SHA-256 metadata for asset {asset_id}"
        raise ValueError(msg)
    return ReferenceInputAsset(
        asset_id=asset_id,
        local_relpath=local_relpath,
        byte_size=byte_size,
        sha256=sha256,
        groups=tuple(str(item) for item in raw["groups"]),
        project=str(upstream["project"]),
        tag=str(upstream["tag"]),
        commit=str(upstream["commit"]),
        repo=str(upstream["repo"]),
        repo_relpath=str(upstream["repo_relpath"]),
        raw_url=str(upstream["raw_url"]),
    )


def _load_manifest_uncached(path: Path) -> dict[str, ReferenceInputAsset]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != MANIFEST_SCHEMA:
        msg = f"unsupported reference inputs manifest schema: {path}"
        raise ValueError(msg)
    raw_assets = payload.get("assets")
    if not isinstance(raw_assets, list) or not raw_assets:
        msg = f"reference inputs manifest has no assets: {path}"
        raise ValueError(msg)
    assets: dict[str, ReferenceInputAsset] = {}
    for entry in raw_assets:
        if not isinstance(entry, dict):
            msg = f"reference inputs manifest entry must be an object: {path}"
            raise ValueError(msg)
        asset = _parse_asset(entry)
        if asset.asset_id in assets:
            msg = f"duplicate reference input asset_id: {asset.asset_id}"
            raise ValueError(msg)
        assets[asset.asset_id] = asset
    return assets


@cache
def _load_default_manifest() -> dict[str, ReferenceInputAsset]:
    return _load_manifest_uncached(MANIFEST_PATH)


def load_reference_inputs_manifest(
    path: str | Path = MANIFEST_PATH,
) -> dict[str, ReferenceInputAsset]:
    """Load the packaged or supplied reference-inputs manifest."""

    candidate = Path(path)
    if candidate.resolve() == MANIFEST_PATH.resolve():
        return dict(_load_default_manifest())
    return _load_manifest_uncached(candidate)


def get_reference_input_asset(asset_id: str) -> ReferenceInputAsset:
    """Return pinned metadata for one asset identifier."""

    manifest = _load_default_manifest()
    try:
        return manifest[asset_id]
    except KeyError as error:
        msg = f"unknown reference input asset_id: {asset_id}"
        raise KeyError(msg) from error


def reference_inputs_root(override: str | Path | None = None) -> Path:
    """Resolve the active root directory for materialized reference inputs."""

    if override is not None:
        raw = str(override).strip()
        if not raw:
            raise ValueError("reference inputs root override must not be empty")
        return Path(override)
    env_value = os.environ.get(REFERENCE_INPUTS_ENV_VAR, "").strip()
    if env_value:
        return Path(env_value)
    return REFERENCE_INPUTS_ROOT


def default_reference_input_path(
    asset_id: str,
    *,
    root: str | Path | None = None,
) -> Path:
    """Return the expected path for an asset without performing disk I/O."""

    asset = get_reference_input_asset(asset_id)
    return reference_inputs_root(root) / asset.local_relpath


def verify_file_against_asset(path: str | Path, asset_id: str) -> Path:
    """Verify an explicit file path matches the pinned size and SHA-256."""

    asset = get_reference_input_asset(asset_id)
    candidate = Path(path)
    if not candidate.is_file():
        msg = (
            f"missing reference input {asset.asset_id} at {candidate}. "
            f"Run: {MATERIALIZER_HINT}"
        )
        raise ReferenceInputMissingError(msg)
    digest = hashlib.sha256()
    bytes_read = 0
    with candidate.open("rb") as handle:
        stat_size = os.fstat(handle.fileno()).st_size
        if stat_size != asset.byte_size:
            msg = (
                f"size mismatch for reference input {asset.asset_id} at {candidate}: "
                f"expected {asset.byte_size} bytes, got {stat_size}. "
                f"Run: {MATERIALIZER_HINT}"
            )
            raise ReferenceInputIntegrityError(msg)
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            bytes_read += len(chunk)
            if bytes_read > asset.byte_size:
                msg = (
                    f"size mismatch for reference input {asset.asset_id} at {candidate}: "
                    f"expected {asset.byte_size} bytes, read more than {asset.byte_size}. "
                    f"Run: {MATERIALIZER_HINT}"
                )
                raise ReferenceInputIntegrityError(msg)
            digest.update(chunk)
    if bytes_read != asset.byte_size:
        msg = (
            f"size mismatch for reference input {asset.asset_id} at {candidate}: "
            f"expected {asset.byte_size} bytes, read {bytes_read}. "
            f"Run: {MATERIALIZER_HINT}"
        )
        raise ReferenceInputIntegrityError(msg)
    actual_sha = digest.hexdigest()
    if actual_sha != asset.sha256:
        msg = (
            f"SHA-256 mismatch for reference input {asset.asset_id} at {candidate}: "
            f"expected {asset.sha256}, got {actual_sha}. "
            f"Run: {MATERIALIZER_HINT}"
        )
        raise ReferenceInputIntegrityError(msg)
    return candidate


def resolve_reference_input(
    asset_id: str,
    *,
    root: str | Path | None = None,
    verify_sha256: bool = True,
) -> Path:
    """Resolve one materialized reference input path and fail closed if invalid."""

    root_dir = reference_inputs_root(root)
    asset = get_reference_input_asset(asset_id)
    candidate = root_dir / asset.local_relpath
    if not candidate.is_file():
        msg = (
            f"missing reference input {asset_id} at {candidate}. "
            f"Run: {MATERIALIZER_HINT}"
        )
        raise ReferenceInputMissingError(msg)
    resolved_root = root_dir.resolve()
    resolved_candidate = candidate.resolve()
    if not resolved_candidate.is_relative_to(resolved_root):
        msg = (
            f"reference input {asset_id} at {candidate} escapes reference-inputs root "
            f"{root_dir}. Run: {MATERIALIZER_HINT}"
        )
        raise ReferenceInputIntegrityError(msg)
    if verify_sha256:
        return verify_file_against_asset(candidate, asset_id)
    return candidate


__all__ = [
    "MANIFEST_PATH",
    "MANIFEST_SCHEMA",
    "REFERENCE_INPUTS_ENV_VAR",
    "ReferenceInputAsset",
    "ReferenceInputIntegrityError",
    "ReferenceInputMissingError",
    "default_reference_input_path",
    "get_reference_input_asset",
    "load_reference_inputs_manifest",
    "reference_inputs_root",
    "resolve_reference_input",
    "verify_file_against_asset",
]
