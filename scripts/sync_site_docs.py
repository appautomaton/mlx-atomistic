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
    "md-shared-memory.md": "mm/md-shared-memory.md",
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
    "delivery-history.md": "project/delivery-history.md",
    "mvenus-validation.md": "project/mvenus-validation.md",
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


def _reject_symlinks_in_scope(target_out: Path, expected: dict[Path, str]) -> None:
    """Fail closed if any symlink appears inside the generated output scope."""

    out_abs = os.path.abspath(str(target_out))
    root_abs = os.path.abspath(str(ROOT))
    if os.path.islink(out_abs):
        msg = f"refusing to write through symlinked output directory: {out_abs}"
        raise RuntimeError(msg)
    try:
        rel_out = os.path.relpath(out_abs, root_abs)
    except ValueError:
        rel_out = ".."
    if rel_out != ".." and not rel_out.startswith(".." + os.sep):
        cursor = root_abs
        for part in Path(rel_out).parts:
            cursor = os.path.join(cursor, part)
            if os.path.islink(cursor):
                msg = f"refusing to write through symlinked path component: {cursor}"
                raise RuntimeError(msg)

    overview_abs = os.path.join(out_abs, "overview.md")
    if os.path.islink(overview_abs):
        msg = f"refusing to manage symlinked file: {overview_abs}"
        raise RuntimeError(msg)

    for target in expected:
        target_abs = os.path.abspath(str(target))
        if os.path.islink(target_abs):
            msg = f"refusing to overwrite symlinked file: {target_abs}"
            raise RuntimeError(msg)
        try:
            rel_target = os.path.relpath(target_abs, out_abs)
        except ValueError:
            rel_target = ".."
        if rel_target != ".." and not rel_target.startswith(".." + os.sep):
            cursor = out_abs
            for part in Path(rel_target).parts:
                cursor = os.path.join(cursor, part)
                if os.path.islink(cursor):
                    msg = f"refusing to write through symlinked path component: {cursor}"
                    raise RuntimeError(msg)

    for name in GENERATED_DIRS:
        dir_abs = os.path.join(out_abs, name)
        if os.path.islink(dir_abs):
            msg = f"refusing to manage symlinked directory: {dir_abs}"
            raise RuntimeError(msg)
        if not os.path.exists(dir_abs):
            continue
        for dirpath, dirnames, filenames in os.walk(dir_abs, followlinks=False):
            if os.path.islink(dirpath):
                msg = f"refusing to traverse symlinked directory: {dirpath}"
                raise RuntimeError(msg)
            for dirname in dirnames:
                full_dir = os.path.join(dirpath, dirname)
                if os.path.islink(full_dir):
                    msg = f"refusing to manage symlinked directory: {full_dir}"
                    raise RuntimeError(msg)
            for filename in filenames:
                full_file = os.path.join(dirpath, filename)
                if os.path.islink(full_file):
                    msg = f"refusing to manage symlinked file: {full_file}"
                    raise RuntimeError(msg)


def _prune_empty_dirs(root: Path) -> None:
    """Remove empty non-symlink subdirectories beneath ``root``."""

    root_abs = os.path.abspath(str(root))
    if os.path.islink(root_abs) or not os.path.isdir(root_abs):
        return
    for dirpath, _dirnames, _filenames in os.walk(root_abs, topdown=False, followlinks=False):
        if dirpath == root_abs or os.path.islink(dirpath):
            continue
        try:
            os.rmdir(dirpath)
        except OSError:
            continue


def _write_pages(
    expected: dict[Path, str],
    *,
    out_dir: Path | None = None,
) -> tuple[int, int]:
    """Incrementally sync generated narrative pages without touching unchanged files."""

    target_out = OUT if out_dir is None else out_dir
    out_abs = os.path.abspath(str(target_out))
    _reject_symlinks_in_scope(target_out, expected)
    expected_abs = {os.path.abspath(str(path)) for path in expected}
    updated = 0
    pruned = 0

    for target, content in expected.items():
        target_abs = Path(os.path.abspath(str(target)))
        payload = content.encode("utf-8")
        if (
            target_abs.is_file()
            and not os.path.islink(target_abs)
            and target_abs.read_bytes() == payload
        ):
            continue
        target_abs.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_bytes(target_abs, payload)
        updated += 1

    owned_md_paths: list[str] = []
    overview_abs = os.path.join(out_abs, "overview.md")
    if os.path.isfile(overview_abs) and not os.path.islink(overview_abs):
        owned_md_paths.append(overview_abs)
    for name in GENERATED_DIRS:
        dir_abs = os.path.join(out_abs, name)
        if not os.path.isdir(dir_abs) or os.path.islink(dir_abs):
            continue
        for dirpath, _dirnames, filenames in os.walk(dir_abs, followlinks=False):
            if os.path.islink(dirpath):
                continue
            for filename in filenames:
                if not filename.endswith(".md"):
                    continue
                full_file = os.path.join(dirpath, filename)
                if os.path.islink(full_file) or not os.path.isfile(full_file):
                    continue
                owned_md_paths.append(full_file)

    for orphan_abs in sorted(set(owned_md_paths) - expected_abs):
        if not os.path.islink(orphan_abs):
            os.unlink(orphan_abs)
            pruned += 1

    for name in GENERATED_DIRS:
        _prune_empty_dirs(Path(os.path.join(out_abs, name)))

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
