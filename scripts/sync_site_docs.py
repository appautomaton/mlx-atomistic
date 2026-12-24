#!/usr/bin/env python
"""Generate Starlight narrative pages from the canonical ``docs/`` tree."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
OUT = ROOT / "site" / "src" / "content" / "docs"

NARRATIVE_TARGETS = {
    "overview.md": "overview.md",
    "dft-foundations.md": "foundations/dft-foundations.md",
    "runtime-boundaries.md": "foundations/runtime-boundaries.md",
    "testing.md": "foundations/testing.md",
    "units.md": "foundations/units.md",
    "md-acceleration.md": "mm/md-acceleration.md",
    "metal-interaction-engine.md": "mm/metal-interaction-engine.md",
    "molecular-mechanics.md": "mm/molecular-mechanics.md",
    "production-md.md": "mm/production-md.md",
    "real-mm-core.md": "mm/real-mm-core.md",
    "dft-core-observables.md": "dft/dft-core-observables.md",
    "dft-finite-displacement-phonons.md": "dft/dft-finite-displacement-phonons.md",
    "dft-geometry-optimization.md": "dft/dft-geometry-optimization.md",
    "dft-general-cell-geometry.md": "dft/dft-general-cell-geometry.md",
    "dft-gth-transferability.md": "dft/dft-gth-transferability.md",
    "dft-metallic-validation.md": "dft/dft-metallic-validation.md",
    "dft-periodic-relaxation.md": "dft/dft-periodic-relaxation.md",
    "dft-periodic-spin.md": "dft/dft-periodic-spin.md",
    "dft-numerics.md": "dft/dft-numerics.md",
    "dft-production-core.md": "dft/dft-production-core.md",
    "dft-pseudopotentials.md": "dft/dft-pseudopotentials.md",
    "dft-roadmap.md": "dft/dft-roadmap.md",
    "dft-scf-core.md": "dft/dft-scf-core.md",
    "dft-stress-variable-cell.md": "dft/dft-stress-variable-cell.md",
    "mlmm-explicit-water.md": "project/mlmm-explicit-water.md",
    "pet-mad.md": "project/pet-mad.md",
    "release.md": "project/release.md",
    "roadmap.md": "project/roadmap.md",
    "validation-and-performance.md": "project/validation-and-performance.md",
}

GENERATED_DIRS = ("foundations", "mm", "dft", "benchmarks", "project")
RELATIVE_LINK_RE = re.compile(r"(?P<prefix>\]\()(?P<target>(?![/#])[^)\s]+)(?P<suffix>\))")
HTTP_PREFIXES = ("http://", "https://", "mailto:")
GITHUB_BLOB = "https://github.com/appautomaton/mlx-atomistic/blob/main"
SITE_BASE = "/mlx-atomistic"


def _published_sources() -> dict[Path, Path]:
    """Return canonical source paths mapped to generated site paths."""

    mapping = {
        (DOCS / source).resolve(): Path(target)
        for source, target in NARRATIVE_TARGETS.items()
    }
    for source in sorted((DOCS / "benchmarks").glob("*.md")):
        target_name = "index.md" if source.name == "README.md" else source.name
        mapping[source.resolve()] = Path("benchmarks") / target_name
    return mapping


def _split_title(source: Path) -> tuple[str, str]:
    """Extract the required leading Markdown title and page body."""

    text = source.read_text()
    first, separator, remainder = text.partition("\n")
    if not separator or not first.startswith("# "):
        msg = f"canonical documentation must start with one H1 title: {source}"
        raise ValueError(msg)
    return first[2:].strip(), remainder.lstrip("\n")


def _site_link(
    raw_target: str,
    *,
    source: Path,
    site_target: Path,
    published: dict[Path, Path],
) -> str:
    """Translate one canonical relative link for the generated site tree."""

    if raw_target.startswith(HTTP_PREFIXES):
        return raw_target
    path_text, marker, fragment = raw_target.partition("#")
    resolved = (source.parent / path_text).resolve()
    published_target = published.get(resolved)
    if published_target is not None:
        # Starlight publishes directory URLs, not the generated Markdown files.
        # Root-relative URLs also avoid resolving a sibling beneath this page.
        route = published_target.with_suffix("")
        if route.name == "index":
            route = route.parent
        return f"{SITE_BASE}/{route.as_posix()}/{marker}{fragment}"
    try:
        repository_path = resolved.relative_to(ROOT)
    except ValueError:
        return raw_target
    if not resolved.exists():
        msg = f"broken relative documentation link in {source}: {raw_target}"
        raise ValueError(msg)
    return f"{GITHUB_BLOB}/{repository_path.as_posix()}{marker}{fragment}"


def _rewrite_links(
    body: str,
    *,
    source: Path,
    site_target: Path,
    published: dict[Path, Path],
) -> str:
    """Rewrite relative Markdown links from canonical to generated layout."""

    def replace(match: re.Match[str]) -> str:
        target = _site_link(
            match.group("target"),
            source=source,
            site_target=site_target,
            published=published,
        )
        return f"{match.group('prefix')}{target}{match.group('suffix')}"

    return RELATIVE_LINK_RE.sub(replace, body)


def _render(source: Path, site_target: Path, published: dict[Path, Path]) -> str:
    """Render one canonical page as Starlight Markdown."""

    title, body = _split_title(source)
    body = _rewrite_links(
        body,
        source=source,
        site_target=site_target,
        published=published,
    )
    metadata = ["---", f"title: {json.dumps(title)}"]
    if source.name == "overview.md":
        metadata.append(
            "description: Apple Silicon-native atomistic simulation with MLX and Metal."
        )
    metadata.extend(
        ("---", "", "<!-- Generated by scripts/sync_site_docs.py; do not edit. -->", "", "")
    )
    return "\n".join(metadata) + body.rstrip() + "\n"


def _expected_pages() -> dict[Path, str]:
    """Return every generated target and its expected content."""

    published = _published_sources()
    return {
        OUT / site_target: _render(source, site_target, published)
        for source, site_target in published.items()
    }


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    """Write ``payload`` to ``target`` via same-directory temp file replace."""

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.tmp-",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _prune_empty_dirs(root: Path) -> None:
    """Remove empty subdirectories beneath ``root`` without removing ``root``."""

    if not root.is_dir():
        return
    for directory in sorted(
        (path for path in root.rglob("*") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    ):
        try:
            directory.rmdir()
        except OSError:
            continue


def _write_pages(
    expected: dict[Path, str],
    *,
    out_dir: Path | None = None,
) -> tuple[int, int]:
    """Incrementally sync generated narrative pages without touching unchanged files."""

    target_out = OUT if out_dir is None else out_dir
    expected_paths = {path.resolve() for path in expected}
    updated = 0
    pruned = 0

    for target, content in expected.items():
        payload = content.encode("utf-8")
        if target.is_file() and target.read_bytes() == payload:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_bytes(target, payload)
        updated += 1

    owned_paths: set[Path] = set()
    overview = target_out / "overview.md"
    if overview.is_file():
        owned_paths.add(overview.resolve())
    for name in GENERATED_DIRS:
        directory = target_out / name
        if directory.is_dir():
            for existing in directory.rglob("*"):
                if existing.is_file():
                    owned_paths.add(existing.resolve())

    for orphan in sorted(owned_paths - expected_paths):
        orphan.unlink()
        pruned += 1

    for name in GENERATED_DIRS:
        _prune_empty_dirs(target_out / name)

    return updated, pruned


def _check_pages(expected: dict[Path, str]) -> list[str]:
    """Return generated paths that are missing, stale, or unexpected."""

    problems: list[str] = []
    for target, content in expected.items():
        if not target.is_file():
            problems.append(f"missing:{target.relative_to(ROOT)}")
        elif target.read_text() != content:
            problems.append(f"stale:{target.relative_to(ROOT)}")
    expected_paths = set(expected)
    actual_paths = {OUT / "overview.md"}
    for name in GENERATED_DIRS:
        directory = OUT / name
        if directory.is_dir():
            actual_paths.update(directory.rglob("*.md"))
    for target in sorted(actual_paths - expected_paths):
        if target.exists():
            problems.append(f"unexpected:{target.relative_to(ROOT)}")
    return problems


def main(argv: list[str] | None = None) -> int:
    """Generate site narrative pages or check the existing generated tree."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail when generated pages are missing, stale, or unexpected",
    )
    args = parser.parse_args(argv)
    expected = _expected_pages()
    if args.check:
        problems = _check_pages(expected)
        if problems:
            print("\n".join(problems), file=sys.stderr)
            return 1
        print(f"Verified {len(expected)} generated narrative page(s)")
        return 0
    updated, pruned = _write_pages(expected)
    print(
        f"Generated {len(expected)} narrative page(s) from docs/ "
        f"({updated} updated, {pruned} pruned)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
