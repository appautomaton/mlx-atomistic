"""Offline generator for the bundled quantum chemistry Gaussian basis sets.

The basis bundle has two sources. Each run rebuilds the entries of one source and
copies the other entries through unchanged.

Most entries come from the external reference environment:

    python3 scripts/run_ref.py scripts/generate_qc_basis_bundle.py

def2-TZVPD and its correlation fitting basis come from one pinned revision of the Basis
Set Exchange. The occupied ANO-RCC functions of neutral atoms, which ``minao_scf_guess``
reads from a file of their own, come from the same revision. Download the files listed in
``_BSE_FILES`` from ``_BSE_SOURCE`` and keep their relative paths. This command checks
their digests and does not need the reference environment. It rebuilds each data set whose
table file is in the directory:

    python3 scripts/generate_qc_basis_bundle.py --bse-data DIRECTORY

This script is never imported by ``mlx_atomistic`` at runtime.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "src" / "mlx_atomistic" / "qc" / "data" / "basis_bundle.json.gz"
MINAO_PATH = OUT_PATH.with_name("ano_rcc_occupied.json.gz")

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

_BSE_SOURCE = (
    "https://raw.githubusercontent.com/MolSSI-BSE/basis_set_exchange/"
    "4adaf1372c7101620ca1a9f3130be9ae97fb8f30/basis_set_exchange/data/"
)
# The table file of each basis names every other file that it needs.
_BSE_TABLES: tuple[tuple[str, str, str], ...] = (
    ("def2-tzvpd", "orbital", "def2-TZVPD.1.table.json"),
    ("def2-tzvpd-ri", "rifit", "def2-TZVPD-RIFIT.1.table.json"),
)
_MINAO_TABLE = "ANO-RCC.1.table.json"
# Electrons in the s, p and d shells of neutral H through Kr. These are the non-relativistic
# spin-restricted ground states with spherically averaged occupations from S. Lehtola,
# Phys. Rev. A 101, 012516, 2020. Some differ from the experimental configurations.
_NEUTRAL_ATOMS: tuple[tuple[int, int, int], ...] = (
    *((1, 0, 0), (2, 0, 0), (3, 0, 0), (4, 0, 0)),  # H to Be
    *((4, n, 0) for n in range(1, 7)),  # B to Ne
    *((5, 6, 0), (6, 6, 0)),  # Na and Mg
    *((6, n, 0) for n in range(7, 13)),  # Al to Ar
    *((7, 12, 0), (8, 12, 0), (8, 13, 0)),  # K, Ca and Sc
    *((8, 12, 2), (8, 12, 3), (8, 12, 4)),  # Ti, V and Cr
    *((6, 12, 7), (6, 12, 8), (6, 12, 9), (6, 12, 10)),  # Mn, Fe, Co and Ni
    *((7, 12, 10), (8, 12, 10)),  # Cu and Zn
    *((8, n, 10) for n in range(13, 19)),  # Ga to Kr
)
# Every file that defines these data sets for H through Kr, with its SHA-256 digest.
_BSE_FILES: dict[str, str] = {
    "def2-TZVPD.1.table.json": ("4fe02a652773ead2e1dcf9422dda1f387c363353d591a58d6381871b9cd92902"),
    "ahlrichs/def2-TZVP.1.element.json": (
        "90d2cbf2e75970ba1513d7cc94694c444b822660b49168fe853db3485f03b021"
    ),
    "ahlrichs/def2-TZVPD.1.element.json": (
        "89c2eadd39a0f88833435a6668326145c4e1670a970e1f5654186d29c5f41714"
    ),
    "ahlrichs/TZV/def2-TZVP-base.1.json": (
        "2e908171d59a1069951ab0378d0c6cc739630c8497a02f11c912862d96a9ebc3"
    ),
    "ahlrichs/TZV/def2-TZVP-add.1.json": (
        "c3bc938c501b23058cfebcb9cec9321e43312a21c5520a66c632ef98f2f2c189"
    ),
    "ahlrichs/TZV/def2-TZVPD-add.1.json": (
        "a48f9770480b85477046887be1a99fdffc95eaf5161dd838b6805ba7a4288216"
    ),
    "def2-TZVPD-RIFIT.1.table.json": (
        "07680f13cc175614c66f60a70d3f834bd426d9462c586d39bc3dcf82f1381029"
    ),
    "ahlrichs_fit/def2-TZVP-RIFIT.1.element.json": (
        "fb7bafc8f3d30475d79809259f753d1ef353455ac68df79096d6b97bb55ab390"
    ),
    "ahlrichs_fit/def2-TZVPD-RIFIT.1.element.json": (
        "12164515eb22c01bcad46243cb6f4e295a096c1f2948a25123459a611fdc8a1f"
    ),
    "ahlrichs_fit/def2-TZVP-RIFIT.1.json": (
        "1a4f3bb12a4c284aa88adcc668621e2ca0f582c177059c44eea7ea13d51ff55d"
    ),
    "ahlrichs_fit/def2-TZVPD-RIFIT-add.1.json": (
        "2f633b31594e2d3af8e5b86154149bd2a7dea78899fa1258bad6f9cdf7da6361"
    ),
    "ANO-RCC.1.table.json": ("2b990ee294dafd0d8c1506f982f229bcc34d46734456358d0da96546c0851d96"),
    "ano/ANO-RCC.1.element.json": (
        "2aeae8c80819e97e98199a90f031243e35c9725944757016522cf8462011c1a1"
    ),
    "ano/ANO-RCC.1.json": ("6f7cb3e6a61774abd9c7b5eb3b8c54f3b0381ee57c643573048cd31089b7243d"),
}


def _read_bse_file(directory: Path, path: str) -> dict[str, dict]:
    """Return one pinned source file, or fail when its content differs."""
    content = (directory / path).read_bytes()
    if hashlib.sha256(content).hexdigest() != _BSE_FILES[path]:
        msg = f"{path} differs from the pinned file at {_BSE_SOURCE}"
        raise RuntimeError(msg)
    return json.loads(content)


def _encode_bse_shell(shell: dict[str, list]) -> list[object]:
    """Convert one source shell. Unpacking fails on shells that share exponents."""
    (ang,) = shell["angular_momentum"]
    (coefficients,) = shell["coefficients"]
    if len(coefficients) == 1:
        # Loading a shell normalizes it, so this factor sets no more than a sign. The other
        # bundled bases use one.
        coefficients = ["1.0"]
    pairs = zip(shell["exponents"], coefficients, strict=True)
    return [ang, [[float(exponent), float(weight)] for exponent, weight in pairs]]


def _bse_elements(directory: Path, table: str) -> dict[str, list[list[object]]]:
    """Follow one table file and sort the shells of each element by angular momentum."""

    @cache
    def read(path: str) -> dict[str, dict]:
        return _read_bse_file(directory, path)["elements"]

    elements: dict[str, list[list[object]]] = {}
    for z in map(str, range(1, 37)):
        element_file = read(table)[z]
        shells = []
        for path in read(element_file)[z]["components"]:
            component = read(path)[z]
            if component.keys() != {"references", "electron_shells"}:
                msg = f"unsupported data for Z={z} in {path}: {sorted(component)}"
                raise RuntimeError(msg)
            shells.extend(map(_encode_bse_shell, component["electron_shells"]))
        # The sort is stable, so shells of equal angular momentum keep the source order.
        elements[z] = sorted(shells, key=lambda shell: shell[0])
    return elements


def _bse_bases(directory: Path) -> dict[str, dict[str, object]]:
    """Build every basis whose table file is in the directory."""
    bases = {
        name: {
            "role": role,
            "default_spherical": True,
            "elements": _bse_elements(directory, table),
        }
        for name, role, table in _BSE_TABLES
        if (directory / table).is_file()
    }
    return bases


def _minao_elements(directory: Path) -> dict[str, list[list[object]]]:
    """Keep the ANO-RCC contractions that hold electrons, with the electrons of each shell."""
    elements: dict[str, list[list[object]]] = {}
    for z, electrons in enumerate(_NEUTRAL_ATOMS, start=1):
        if sum(electrons) != z:
            msg = f"the configuration of Z={z} has {sum(electrons)} electrons"
            raise RuntimeError(msg)
        key = str(z)
        element_file = _read_bse_file(directory, _MINAO_TABLE)["elements"][key]
        (path,) = _read_bse_file(directory, element_file)["elements"][key]["components"]
        source = _read_bse_file(directory, path)["elements"][key]["electron_shells"]
        shells: list[list[object]] = []
        for ang, count in enumerate(electrons):
            if not count:
                continue
            (shell,) = (sh for sh in source if sh["angular_momentum"] == [ang])
            # The contractions are sorted by occupation, so the first ones hold the electrons.
            occupied = shell["coefficients"][: -(-count // (4 * ang + 2))]
            columns = [shell["exponents"], *occupied]
            rows = [[float(x) for x in row] for row in zip(*columns, strict=True)]
            shells.append([ang, count, rows])
        elements[key] = shells
    return elements


def _extract_elements(basis_name: str) -> dict[str, list[list[object]]]:
    from pyscf import gto
    from pyscf.data.elements import ELEMENTS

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


def _reference_bases() -> dict[str, dict[str, object]]:
    """Extract the entries that come from the external reference environment."""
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
    return bases_payload


def _write_payload(path: Path, payload: dict[str, object]) -> None:
    """Write compact JSON with a reproducible gzip header."""
    raw_json = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    lower_text = raw_json.decode("utf-8").lower()
    for forbidden in ("pyscf", "libcint", "torch", "jax", "vendors", "results"):
        if forbidden in lower_text:
            msg = f"forbidden token {forbidden!r} found in {path.name}"
            raise RuntimeError(msg)

    with (
        path.open("wb") as raw_fh,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz,
    ):
        gz.write(raw_json)

    print(
        f"Wrote {path.relative_to(ROOT)} "
        f"({path.stat().st_size:,} bytes compressed, {len(raw_json):,} bytes raw)"
    )


def main() -> None:
    """Rebuild the Z=1..36 entries of one source and write the compressed JSON data."""
    parser = argparse.ArgumentParser(description="Rebuild the bundled Gaussian basis sets.")
    parser.add_argument(
        "--bse-data",
        type=Path,
        metavar="DIRECTORY",
        help="rebuild only the data sets that come from these Basis Set Exchange files",
    )
    directory = parser.parse_args().bse_data
    has_minao = directory is not None and (directory / _MINAO_TABLE).is_file()
    rebuilt = _reference_bases() if directory is None else _bse_bases(directory)
    if not rebuilt and not has_minao:
        msg = f"{directory} has none of {[*(table for *_, table in _BSE_TABLES), _MINAO_TABLE]}"
        raise RuntimeError(msg)

    if rebuilt:
        bundle = json.loads(gzip.decompress(OUT_PATH.read_bytes()))
        bundle["bases"].update(rebuilt)
        _write_payload(OUT_PATH, bundle)
    if has_minao:
        payload = {
            "schema": "mlx_atomistic.qc.ano_rcc_occupied.v1",
            "elements": _minao_elements(directory),
        }
        _write_payload(MINAO_PATH, payload)


if __name__ == "__main__":
    main()
