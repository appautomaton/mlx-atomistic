"""Offline generator for the bundled quantum chemistry Gaussian basis sets.

Run strictly through the external reference environment:

    python3 scripts/run_ref.py scripts/generate_qc_basis_bundle.py

This script is never imported by ``mlx_atomistic`` at runtime.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from pyscf import gto
from pyscf.data.elements import ELEMENTS

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "src" / "mlx_atomistic" / "qc" / "data" / "basis_bundle.json.gz"

_BASIS_SPECS: tuple[tuple[str, str, bool], ...] = (
    ("sto-3g", "orbital", True),
    ("6-31g*", "orbital", False),
    ("def2-svp", "orbital", True),
    ("def2-tzvp", "orbital", True),
    ("def2-svp-jkfit", "jkfit", True),
    ("def2-tzvp-jkfit", "jkfit", True),
    ("def2-svp-ri", "rifit", True),
    ("def2-tzvp-ri", "rifit", True),
)


def _extract_elements(basis_name: str) -> dict[str, list[list[object]]]:
    elements: dict[str, list[list[object]]] = {}
    for z in range(1, 37):
        symbol = ELEMENTS[z]
        raw_shells = gto.basis.load(basis_name, symbol)
        encoded_shells: list[list[object]] = []
        for shell in raw_shells:
            ang = int(shell[0])
            primitives = [[float(x) for x in row] for row in shell[1:]]
            encoded_shells.append([ang, primitives])
        elements[str(z)] = encoded_shells
    return elements


def main() -> None:
    """Extract curated Z=1..36 basis sets and write the compressed JSON bundle."""

    bases_payload: dict[str, dict[str, object]] = {}
    seen_elements: dict[str, str] = {}

    for name, role, default_spherical in _BASIS_SPECS:
        elements = _extract_elements(name)
        fingerprint = json.dumps(elements, separators=(",", ":"), sort_keys=True)
        existing = seen_elements.get(fingerprint)
        if existing is not None:
            bases_payload[name] = {
                "role": role,
                "default_spherical": default_spherical,
                "alias_of": existing,
            }
        else:
            seen_elements[fingerprint] = name
            bases_payload[name] = {
                "role": role,
                "default_spherical": default_spherical,
                "elements": elements,
            }

    bundle = {
        "schema": "mlx_atomistic.qc.basis_bundle.v1",
        "elements_range": [1, 36],
        "bases": bases_payload,
    }
    raw_json = json.dumps(bundle, separators=(",", ":"), allow_nan=False).encode("utf-8")
    lower_text = raw_json.decode("utf-8").lower()
    for forbidden in ("pyscf", "libcint", "torch", "jax", "vendors", "results"):
        if forbidden in lower_text:
            msg = f"forbidden token {forbidden!r} found in generated basis bundle"
            raise RuntimeError(msg)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with (
        OUT_PATH.open("wb") as raw_fh,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz,
    ):
        gz.write(raw_json)

    print(
        f"Wrote {OUT_PATH.relative_to(ROOT)} "
        f"({OUT_PATH.stat().st_size:,} bytes compressed, {len(raw_json):,} bytes raw)"
    )


if __name__ == "__main__":
    main()
