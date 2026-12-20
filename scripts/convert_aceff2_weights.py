"""Convert a pinned AceFF-2.0 checkpoint into an MLX safetensors package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mlx_atomistic.mlip_weights import (
    ACEFF2_CHECKPOINT_BYTE_SIZE,
    ACEFF2_CHECKPOINT_FILENAME,
    ACEFF2_CHECKPOINT_REPO,
    ACEFF2_CHECKPOINT_REVISION,
    ACEFF2_CHECKPOINT_SHA256,
    export_mlip_safetensors_package,
)


def main(argv: list[str] | None = None) -> int:
    """Run the AceFF-2.0 checkpoint converter CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Convert a pinned AceFF-2.0 PyTorch checkpoint into an atomic, "
            "checksummed MLX safetensors package without importing torch."
        )
    )
    parser.add_argument(
        "--ckpt",
        required=True,
        type=Path,
        help="Path to the source aceff_v2.0.ckpt file.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Absent destination directory for the published MLX package.",
    )
    parser.add_argument(
        "--expected-sha256",
        default=ACEFF2_CHECKPOINT_SHA256,
        help="Expected SHA-256 hex digest of the source checkpoint.",
    )
    parser.add_argument(
        "--expected-byte-size",
        type=int,
        default=ACEFF2_CHECKPOINT_BYTE_SIZE,
        help="Expected exact byte size of the source checkpoint.",
    )
    parser.add_argument(
        "--source-repo",
        default=ACEFF2_CHECKPOINT_REPO,
        help="Source repository identifier recorded in config.json.",
    )
    parser.add_argument(
        "--source-filename",
        default=ACEFF2_CHECKPOINT_FILENAME,
        help="Source filename recorded in config.json.",
    )
    parser.add_argument(
        "--source-revision",
        default=ACEFF2_CHECKPOINT_REVISION,
        help="Source revision recorded in config.json.",
    )
    args = parser.parse_args(argv)

    manifest = export_mlip_safetensors_package(
        args.ckpt,
        args.output,
        expected_sha256=args.expected_sha256,
        expected_byte_size=args.expected_byte_size,
        source_metadata={
            "repo": args.source_repo,
            "filename": args.source_filename,
            "revision": args.source_revision,
        },
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
