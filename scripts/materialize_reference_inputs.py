#!/usr/bin/env python3
"""Materialize or verify pinned external reference inputs using stdlib only.

Supports offline copy-and-verify from a local reference checkout tree, pinned
commit downloads from upstream raw URLs, and read-only integrity verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import shutil
import sys
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = (
    REPO_ROOT
    / "src"
    / "mlx_atomistic"
    / "benchmarks"
    / "data"
    / "reference_inputs_manifest.json"
)
ENV_VAR = "MLX_ATOMISTIC_REFERENCE_INPUTS_DIR"
DEFAULT_OUTPUT_DIR = Path("results") / "reference-inputs"
DEFAULT_VENDORS_DIR = Path("vendors")
GROUPS = ("all", "openmm", "dft", "qe", "cp2k", "lammps", "md", "dhfr", "apoa1")
FETCH_TIMEOUT_SECONDS = 60
_HEX_DIGITS = frozenset("0123456789abcdef")
VENDOR_PROJECT_DIRS = {
    "openmm": "openmm",
    "qe": "quantum-espresso",
    "cp2k": "cp2k",
    "lammps": "lammps",
}


class _StrictHttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str):
        if not newurl.startswith("https://"):
            raise ValueError(f"refusing non-https redirect target: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _default_url_opener(url: str) -> Any:
    if not url.startswith("https://"):
        raise ValueError(f"only https:// URLs are supported for --fetch: {url}")
    opener = urllib.request.build_opener(_StrictHttpsRedirectHandler())
    return opener.open(url, timeout=FETCH_TIMEOUT_SECONDS)


def _validate_safe_relpath(raw: Any, *, field_name: str) -> str:
    value = str(raw)
    if not value or "\x00" in value or "\\" in value:
        raise ValueError(f"manifest {field_name} must be a safe non-empty relative path: {value!r}")
    rel = Path(value)
    if rel.is_absolute() or not rel.parts or any(part in ("", ".", "..") for part in rel.parts):
        raise ValueError(f"manifest {field_name} must be safe and relative: {value!r}")
    return value


def _validate_asset(entry: Any) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise ValueError("manifest entry must be an object")
    asset_id = str(entry.get("asset_id", "")).strip()
    if not asset_id:
        raise ValueError("manifest entry is missing asset_id")
    _validate_safe_relpath(entry.get("local_relpath", ""), field_name="local_relpath")
    byte_size = int(entry["byte_size"])
    sha256 = str(entry["sha256"]).lower()
    if byte_size <= 0 or len(sha256) != 64 or any(ch not in _HEX_DIGITS for ch in sha256):
        raise ValueError(f"invalid size or SHA-256 metadata for asset {asset_id}")
    upstream = entry.get("upstream")
    if not isinstance(upstream, dict):
        raise ValueError(f"manifest entry missing upstream object for asset {asset_id}")
    project = str(upstream.get("project", ""))
    if project not in VENDOR_PROJECT_DIRS:
        raise ValueError(f"unsupported upstream project {project!r} for asset {asset_id}")
    _validate_safe_relpath(upstream.get("repo_relpath", ""), field_name="repo_relpath")
    return entry


def load_manifest(path: Path = MANIFEST_PATH) -> list[dict[str, Any]]:
    """Load and validate pinned reference asset records from the JSON manifest."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "mlx-atomistic.reference-inputs-manifest.v1":
        raise ValueError(f"unsupported manifest schema: {path}")
    assets = payload.get("assets")
    if not isinstance(assets, list) or not assets:
        raise ValueError(f"manifest contains no assets: {path}")
    seen_ids: set[str] = set()
    validated: list[dict[str, Any]] = []
    for entry in assets:
        checked = _validate_asset(entry)
        asset_id = str(checked["asset_id"])
        if asset_id in seen_ids:
            raise ValueError(f"duplicate asset_id in manifest: {asset_id}")
        seen_ids.add(asset_id)
        validated.append(checked)
    return validated


def select_assets(
    assets: Sequence[dict[str, Any]],
    *,
    group: str = "all",
    asset_ids: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Filter manifest entries by group name and explicit asset IDs."""

    if group not in GROUPS:
        raise ValueError(f"unsupported group: {group}")
    if asset_ids:
        by_id = {str(item["asset_id"]): item for item in assets}
        missing = [asset_id for asset_id in asset_ids if asset_id not in by_id]
        if missing:
            raise ValueError("unknown asset_id(s): " + ", ".join(missing))
        return [by_id[asset_id] for asset_id in asset_ids]
    if group == "all":
        return list(assets)
    return [item for item in assets if group in item.get("groups", ())]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_file(path: Path, asset: dict[str, Any]) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    expected_size = int(asset["byte_size"])
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        return False, f"size mismatch: expected {expected_size}, got {actual_size}"
    expected_sha = str(asset["sha256"]).lower()
    actual_sha = _file_sha256(path)
    if actual_sha != expected_sha:
        return False, f"SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
    return True, "ok"


def _atomic_write_verified(
    dest: Path,
    write_fn: Callable[[Path], None],
    asset: dict[str, Any],
) -> tuple[bool, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    replaced = False
    try:
        write_fn(tmp)
        ok, reason = _check_file(tmp, asset)
        if not ok:
            return False, reason
        os.replace(tmp, dest)
        replaced = True
        return True, "ok"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    finally:
        if not replaced:
            tmp.unlink(missing_ok=True)


def _default_output_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        if not str(explicit).strip():
            raise ValueError("--output-dir must not be empty")
        return explicit
    env_value = os.environ.get(ENV_VAR, "").strip()
    if env_value:
        return Path(env_value)
    return DEFAULT_OUTPUT_DIR


def _resolve_dest_path(output_dir: Path, asset: dict[str, Any]) -> Path:
    rel = _validate_safe_relpath(asset["local_relpath"], field_name="local_relpath")
    dest = output_dir / rel
    resolved_output = output_dir.resolve()
    resolved_parent = dest.parent.resolve(strict=False)
    if not resolved_parent.is_relative_to(resolved_output):
        raise ValueError(f"destination path escapes output directory: {dest}")
    return dest


def _vendor_source_path(vendors_dir: Path, asset: dict[str, Any]) -> Path:
    upstream = asset["upstream"]
    project = str(upstream["project"])
    if project not in VENDOR_PROJECT_DIRS:
        raise ValueError(f"unsupported upstream project: {project!r}")
    rel = _validate_safe_relpath(upstream["repo_relpath"], field_name="repo_relpath")
    subdir = VENDOR_PROJECT_DIRS[project]
    source = vendors_dir / subdir / rel
    resolved_vendors = vendors_dir.resolve()
    resolved_source = source.resolve(strict=False)
    if not resolved_source.is_relative_to(resolved_vendors):
        raise ValueError(f"vendor source path escapes vendors directory: {source}")
    return source


def _stream_bounded(response: Any, dest: Path, max_bytes: int) -> None:
    written = 0
    with dest.open("wb") as handle:
        while True:
            remaining = max_bytes + 1 - written
            chunk = response.read(min(1024 * 1024, remaining))
            if not chunk:
                break
            written += len(chunk)
            if written > max_bytes:
                raise ValueError(f"download exceeded expected byte_size ({max_bytes})")
            handle.write(chunk)


def verify_assets(
    assets: Sequence[dict[str, Any]],
    *,
    output_dir: Path,
) -> dict[str, Any]:
    """Verify existing materialized assets without writing to disk."""

    results: list[dict[str, Any]] = []
    ok_count = 0
    for asset in assets:
        dest = _resolve_dest_path(output_dir, asset)
        if dest.is_symlink():
            ok, detail = False, "symlink not allowed in reference-inputs store"
        else:
            ok, detail = _check_file(dest, asset)
        if ok:
            ok_count += 1
        results.append(
            {
                "asset_id": asset["asset_id"],
                "path": str(dest),
                "status": "ok" if ok else "failed",
                "detail": detail,
            }
        )
    return {
        "mode": "verify",
        "output_dir": str(output_dir),
        "total": len(assets),
        "ok": ok_count,
        "failed": len(assets) - ok_count,
        "results": results,
    }


def materialize_assets(
    assets: Sequence[dict[str, Any]],
    *,
    output_dir: Path,
    from_vendors: Path | None = None,
    fetch: bool = False,
    url_opener: Callable[[str], Any] = _default_url_opener,
) -> dict[str, Any]:
    """Materialize selected assets via verified local copy or pinned URL fetch."""

    if from_vendors is None and not fetch:
        raise ValueError("specify --from-vendors, --fetch, or --verify-only")
    if from_vendors is not None and not str(from_vendors).strip():
        raise ValueError("--from-vendors directory must not be empty")

    results: list[dict[str, Any]] = []
    ok_count = 0
    for asset in assets:
        asset_id = str(asset["asset_id"])
        dest = _resolve_dest_path(output_dir, asset)
        already_ok = False
        if not dest.is_symlink():
            already_ok, _ = _check_file(dest, asset)
        if already_ok:
            ok_count += 1
            results.append(
                {
                    "asset_id": asset_id,
                    "path": str(dest),
                    "status": "ok",
                    "action": "already_valid",
                    "detail": "ok",
                }
            )
            continue

        if from_vendors is not None:
            source = _vendor_source_path(from_vendors, asset)
            src_ok, src_detail = _check_file(source, asset)
            if not src_ok:
                hint = (
                    "local checkout drifted from pinned asset, retry with --fetch"
                    if "mismatch" in src_detail
                    else "source file not found, retry with --fetch"
                )
                results.append(
                    {
                        "asset_id": asset_id,
                        "path": str(dest),
                        "source": str(source),
                        "status": "failed",
                        "action": "copy_from_vendors",
                        "detail": f"{src_detail} ({hint})",
                    }
                )
                continue
            written, write_detail = _atomic_write_verified(
                dest,
                lambda tmp, src=source: shutil.copyfile(src, tmp),
                asset,
            )
            if written:
                ok_count += 1
            results.append(
                {
                    "asset_id": asset_id,
                    "path": str(dest),
                    "source": str(source),
                    "status": "ok" if written else "failed",
                    "action": "copied_from_vendors" if written else "copy_from_vendors",
                    "detail": write_detail,
                }
            )
            continue

        raw_url = str(asset["upstream"]["raw_url"])
        expected_size = int(asset["byte_size"])
        if not raw_url.startswith("https://"):
            results.append(
                {
                    "asset_id": asset_id,
                    "path": str(dest),
                    "source": raw_url,
                    "status": "failed",
                    "action": "fetch",
                    "detail": f"only https:// URLs are supported for --fetch: {raw_url}",
                }
            )
            continue

        def _download(tmp: Path, url: str = raw_url, limit: int = expected_size) -> None:
            with url_opener(url) as response:
                _stream_bounded(response, tmp, limit)

        written, write_detail = _atomic_write_verified(dest, _download, asset)
        if written:
            ok_count += 1
        results.append(
            {
                "asset_id": asset_id,
                "path": str(dest),
                "source": raw_url,
                "status": "ok" if written else "failed",
                "action": "fetched" if written else "fetch",
                "detail": write_detail,
            }
        )

    return {
        "mode": "from_vendors" if from_vendors is not None else "fetch",
        "output_dir": str(output_dir),
        "total": len(assets),
        "ok": ok_count,
        "failed": len(assets) - ok_count,
        "results": results,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize or verify pinned external reference inputs."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--from-vendors",
        nargs="?",
        const=str(DEFAULT_VENDORS_DIR),
        default=None,
        metavar="DIR",
        help="Copy and verify pinned assets from a local reference tree (default: vendors).",
    )
    mode.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing or mismatched assets from pinned commit URLs.",
    )
    mode.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify materialized assets without writing to disk.",
    )
    parser.add_argument(
        "--group",
        choices=GROUPS,
        default="all",
        help="Select a named asset group (default: all).",
    )
    parser.add_argument(
        "--asset",
        action="append",
        default=[],
        dest="assets",
        help="Select one or more exact asset IDs (overrides --group).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"Destination directory (default: ${ENV_VAR} or {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=MANIFEST_PATH,
        help="Path to reference_inputs_manifest.json.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    assets = select_assets(
        load_manifest(args.manifest),
        group=args.group,
        asset_ids=args.assets,
    )
    output_dir = _default_output_dir(args.output_dir)
    if args.verify_only:
        report = verify_assets(assets, output_dir=output_dir)
    else:
        from_vendors: Path | None = None
        if args.from_vendors is not None:
            if not args.from_vendors.strip():
                raise ValueError("--from-vendors directory must not be empty")
            from_vendors = Path(args.from_vendors)
        report = materialize_assets(
            assets,
            output_dir=output_dir,
            from_vendors=from_vendors,
            fetch=bool(args.fetch),
        )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(
            f"{report['mode']}: {report['ok']}/{report['total']} ok "
            f"({report['failed']} failed) in {report['output_dir']}"
        )
        for item in report["results"]:
            if item["status"] != "ok":
                print(f"  FAIL {item['asset_id']}: {item['detail']}", file=sys.stderr)
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
