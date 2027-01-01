"""Convert a pinned DPA-4.5 checkpoint into an MLX safetensors package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx

from mlx_atomistic.dpa4_weights import DPA4_CHECKPOINTS, export_dpa4_package


def main(argv: list[str] | None = None) -> int:
    """Run the DPA-4.5 checkpoint converter."""
    parser = argparse.ArgumentParser(
        description=(
            "Convert a pinned DPA-4.5 checkpoint into a checksummed MLX package without "
            "PyTorch. The file must match its registry entry exactly. The weights are "
            "licensed under CC BY-NC 4.0, and so is the converted package."
        )
    )
    parser.add_argument(
        "--model",
        choices=sorted(DPA4_CHECKPOINTS),
        default="dpa-4.5-plus",
        help="Registry entry that the checkpoint must match.",
    )
    parser.add_argument("--ckpt", required=True, type=Path, help="Path to the checkpoint file.")
    parser.add_argument(
        "--output", required=True, type=Path, help="Package directory to create. It must not exist."
    )
    args = parser.parse_args(argv)
    # Conversion only copies arrays and never needs the GPU.
    mx.set_default_device(mx.cpu)
    manifest = export_dpa4_package(args.ckpt, args.output, checkpoint=args.model)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
