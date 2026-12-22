"""Convert a pinned AceFF checkpoint into an MLX safetensors package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mlx_atomistic.mlip_weights import MLIP_CHECKPOINTS, export_mlip_safetensors_package


def main(argv: list[str] | None = None) -> int:
    """Run the AceFF checkpoint converter CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Convert a pinned AceFF PyTorch checkpoint into an atomic, "
            "checksummed MLX safetensors package without importing torch."
        )
    )
    parser.add_argument(
        "--model",
        choices=sorted(MLIP_CHECKPOINTS),
        default="aceff-2.0",
        help="Checkpoint to convert. It selects the architecture and the pinned source.",
    )
    parser.add_argument(
        "--ckpt",
        required=True,
        type=Path,
        help="Path to the source checkpoint file.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Absent destination directory for the published MLX package.",
    )
    parser.add_argument(
        "--expected-sha256",
        help="Expected SHA-256 hex digest of the source checkpoint. Default: the pinned value.",
    )
    parser.add_argument(
        "--expected-byte-size",
        type=int,
        help="Expected exact byte size of the source checkpoint. Default: the pinned value.",
    )
    parser.add_argument(
        "--source-repo",
        help="Source repository recorded in config.json. Default: the pinned value.",
    )
    parser.add_argument(
        "--source-filename",
        help="Source filename recorded in config.json. Default: the pinned value.",
    )
    parser.add_argument(
        "--source-revision",
        help="Source revision recorded in config.json. Default: the pinned value.",
    )
    args = parser.parse_args(argv)

    checks = {
        "expected_sha256": args.expected_sha256,
        "expected_byte_size": args.expected_byte_size,
    }
    source = {
        "repo": args.source_repo,
        "filename": args.source_filename,
        "revision": args.source_revision,
    }
    # An option that is not given keeps the value pinned for the selected model.
    manifest = export_mlip_safetensors_package(
        args.ckpt,
        args.output,
        checkpoint=args.model,
        source_metadata={key: value for key, value in source.items() if value is not None},
        **{key: value for key, value in checks.items() if value is not None},
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
