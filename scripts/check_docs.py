"""Check guide sources and public Google-style docstrings without rendering pages."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\]\(([^\s)]+)\)")


def guide_errors(source: Path, text: str, root: Path) -> list[str]:
    """Check the title and local destinations of inline Markdown links."""

    errors = []
    relative = source.relative_to(root)
    title = text.partition("\n")[0]
    if not title.startswith("# ") or not title[2:].strip():
        errors.append(f"{relative}: expected a title starting with '# '")
    for href in sorted(set(LINK.findall(text))):
        url = urlsplit(href)
        if url.scheme or not url.path or url.path.startswith("/"):
            continue
        target = (source.parent / unquote(url.path)).resolve()
        if not target.is_relative_to(root) or not target.exists():
            errors.append(f"{relative}: broken relative link {href}")
    return errors


def docstring_errors(src: Path) -> list[str]:
    """Reject stale parameter names without importing the scientific runtime."""

    from griffe import DocstringSectionKind, Parser, load

    package = load("mlx_atomistic", search_paths=[src], allow_inspection=False)
    errors = []

    def visit(parent):
        for obj in parent.members.values():
            if obj.is_alias:
                continue
            if obj.is_module:
                if obj.name.startswith("_") or obj.path in {
                    "mlx_atomistic.prep",
                    "mlx_atomistic.benchmarks",
                }:
                    continue
                visit(obj)
                continue
            if not obj.is_public and not (parent.is_class and obj.name == "__init__"):
                continue
            if obj.is_class:
                visit(obj)
            if not (obj.is_function or obj.is_class) or not obj.docstring:
                continue
            for section in obj.docstring.parse(Parser.google, warnings=False):
                if section.kind is DocstringSectionKind.parameters:
                    for param in section.value:
                        if param.name not in obj.parameters:
                            errors.append(
                                f"{obj.path}: unknown documented parameter {param.name!r}"
                            )

    visit(package)
    return sorted(errors)


def main() -> int:
    """Report all source errors without writing to the checkout."""

    guides = sorted((ROOT / "docs").rglob("*.md"))
    errors = [] if guides else ["No Markdown guides found in docs/"]
    for source in guides:
        errors.extend(guide_errors(source, source.read_text(encoding="utf-8"), ROOT))
    errors.extend(docstring_errors(ROOT / "src"))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Checked {len(guides)} guides and public API docstrings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
