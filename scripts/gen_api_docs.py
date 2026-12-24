#!/usr/bin/env python
"""Generate Starlight API-reference pages from mlx_atomistic docstrings.

Static-only: this uses Griffe's AST loader, so it never imports the package and
needs neither MLX nor a Metal GPU. That keeps it runnable on Linux Pages CI.

    # Apple Silicon, with the project's docs group:
    uv run --group docs python scripts/gen_api_docs.py

    # Anywhere (Linux CI), isolated, without installing the project / MLX:
    uv run --locked --isolated --only-group docs python scripts/gen_api_docs.py

Docstrings are parsed as Google style: ``Args:`` descriptions are merged with the
real signature (types/defaults come from the code), and ``Returns:``/``Raises:``/
``Examples:`` render as their own sections. Output lands in
site/src/content/docs/api/ and is git-ignored. It is a build artifact regenerated
from source every time.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import tempfile
from pathlib import Path

import griffe
from griffe import DocstringSectionKind as Kind
from griffe import ParameterKind, Parser

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
OUT = ROOT / "site" / "src" / "content" / "docs" / "api"
PACKAGE = "mlx_atomistic"

# Subpackages whose internals we do not surface as reference pages.
SKIP = {"benchmarks", "prep"}

# Curated lead ordering. Unlisted modules follow alphabetically.
ORDER_HINT = [
    # Core & MD
    "core",
    "units",
    "topology",
    "mm",
    "forcefields",
    "nonbonded",
    "neighbors",
    "pme",
    "md",
    "minimize",
    "bomd",
    "enhanced_sampling.cv",
    "enhanced_sampling.umbrella",
    "enhanced_sampling.mbar",
    "enhanced_sampling.metadynamics",
    "enhanced_sampling.alchemical",
    "enhanced_sampling.restraints",
    "enhanced_sampling.bundles",
    # ML & Potentials
    "mlip",
    "mlip_train",
    "mlip_graph",
    "mlmm",
    "tensornet2",
    "mlip_weights",
    "pet",
    "pet_weights",
    # Periodic & Molecular DFT
    "dft.system",
    "dft.periodic_scf",
    "dft.periodic_forces",
    "dft.periodic_stress",
    "dft.periodic_gth",
    "dft.periodic_upf",
    "dft.periodic_optimization",
    "dft.periodic_phonons",
    "dft.scf",
    # Quantum Chemistry
    "qc.molecule",
    "qc.basis",
    "qc.integrals",
    "qc.rhf",
    "qc.mp2",
    "qc.grad",
    "qc.ccsd",
    "qc.uhf",
    "qc.ump2",
    # Preparation & Integrations
    "runtime",
    "ase",
    "io",
    "visualization",
]

SECTION_ORDER = (
    "Core & MD",
    "ML & Potentials",
    "Periodic & Molecular DFT",
    "Quantum Chemistry",
    "Preparation & Integrations",
)

_ML_MODULES = frozenset(
    {
        "mlip",
        "mlip_graph",
        "mlip_train",
        "mlip_weights",
        "mlmm",
        "pet",
        "pet_weights",
        "tensornet2",
    }
)
_PREP_INTEGRATION_MODULES = frozenset(
    {
        "artifacts",
        "ase",
        "compatibility",
        "diagnostics",
        "examples",
        "io",
        "runtime",
        "trajectory_adapters",
        "validation",
        "visualization",
    }
)

_VAR_POSITIONAL = ParameterKind.var_positional
_VAR_KEYWORD = ParameterKind.var_keyword
_KEYWORD_ONLY = ParameterKind.keyword_only


# Sphinx/RST cross-reference roles like :class:`~pkg.mod.Name`. Starlight renders
# Markdown instead of RST, so these never resolve to links. Strip the role to
# plain inline code. A leading ``~`` keeps only the last dotted component.
_ROLE_RE = re.compile(r":(?:class|func|meth|mod|obj|data|attr|exc|ref):`(~?)([^`]+)`")
_FENCE_RE = re.compile(r"(```[\s\S]*?```)")
_RST_LITERAL_RE = re.compile(r"(?<!`)``(?!`)(\S|\S(?:(?!\n\n)[^`])*?\S)``(?!`)")


def clean(text: str) -> str:
    """Convert RST roles and double-backtick literals to Markdown inline code."""

    def repl(match: re.Match) -> str:
        name = match.group(2)
        if match.group(1):
            name = name.split(".")[-1]
        return f"`{name}`"

    parts = _FENCE_RE.split(text)
    for idx in range(0, len(parts), 2):
        segment = _ROLE_RE.sub(repl, parts[idx])
        parts[idx] = _RST_LITERAL_RE.sub(r"`\1`", segment)
    return "".join(parts)


def esc(text: str) -> str:
    """Make a string safe for a single Markdown table cell."""
    return " ".join(str(text).split()).replace("|", "\\|")


def parse_doc(obj) -> dict:
    """Pull the structured pieces out of an object's Google-style docstring."""
    out = {"summary": "", "body": [], "params": {}, "returns": [], "raises": [], "examples": []}
    doc = getattr(obj, "docstring", None)
    if doc is None:
        return out
    try:
        sections = doc.parse(Parser.google)
    except Exception:
        text = doc.value.strip()
        out["summary"] = clean(text.split("\n\n", 1)[0])
        return out

    first_text = True
    for s in sections:
        if s.kind is Kind.text:
            text = s.value.strip()
            if first_text:
                parts = text.split("\n\n", 1)
                out["summary"] = clean(parts[0])
                if len(parts) > 1:
                    out["body"].append(clean(parts[1]))
                first_text = False
            else:
                out["body"].append(clean(text))
        elif s.kind is Kind.parameters:
            for p in s.value:
                out["params"][p.name] = clean((p.description or "").strip())
        elif s.kind is Kind.returns:
            for r in s.value:
                ann = str(r.annotation) if r.annotation is not None else ""
                out["returns"].append((ann, clean((r.description or "").strip())))
        elif s.kind is Kind.raises:
            for r in s.value:
                ann = str(r.annotation) if r.annotation is not None else ""
                out["raises"].append((ann, clean((r.description or "").strip())))
        elif s.kind is Kind.examples:
            for item in s.value:
                content = item[1] if isinstance(item, tuple) else str(item)
                out["examples"].append(content.strip())
    return out


def param_list(func, *, is_method: bool = False) -> str:
    parts: list[str] = []
    star_done = False
    for p in func.parameters:
        if is_method and p.name in ("self", "cls"):
            continue
        if p.kind is _KEYWORD_ONLY and not star_done:
            parts.append("*")
            star_done = True
        tok = p.name
        if p.kind is _VAR_POSITIONAL:
            tok = "*" + tok
            star_done = True
        elif p.kind is _VAR_KEYWORD:
            tok = "**" + tok
        if p.annotation is not None:
            tok += f": {p.annotation}"
        if p.default is not None:
            tok += f" = {p.default}"
        parts.append(tok)
    return "(" + ", ".join(parts) + ")"


def render_params_table(func, descriptions: dict, *, is_method: bool = False) -> list[str]:
    params = [
        p for p in func.parameters if not (is_method and p.name in ("self", "cls"))
    ]
    if not params:
        return []
    lines = ["**Parameters**", "", "| Name | Type | Default | Description |", "|---|---|---|---|"]
    for p in params:
        name = p.name
        if p.kind is _VAR_POSITIONAL:
            name = "*" + name
        elif p.kind is _VAR_KEYWORD:
            name = "**" + name
        typ = f"`{esc(p.annotation)}`" if p.annotation is not None else ""
        default = f"`{esc(p.default)}`" if p.default is not None else ""
        desc = esc(descriptions.get(p.name, ""))
        lines.append(f"| `{name}` | {typ} | {default} | {desc} |")
    lines.append("")
    return lines


def render_returns_raises(doc: dict, func) -> list[str]:
    lines: list[str] = []
    if doc["returns"]:
        lines += ["**Returns**", ""]
        for ann, desc in doc["returns"]:
            ann = ann or (str(func.returns) if func.returns is not None else "")
            if ann and desc:
                lines.append(f"- `{ann}`: {desc}")
            elif ann:
                lines.append(f"- `{ann}`")
            elif desc:
                lines.append(f"- {desc}")
        lines.append("")
    elif func.returns is not None:
        lines += ["**Returns**", "", f"- `{func.returns}`", ""]
    if doc["raises"]:
        lines += ["**Raises**", ""]
        for ann, desc in doc["raises"]:
            if ann and desc:
                lines.append(f"- `{ann}`: {desc}")
            elif ann:
                lines.append(f"- `{ann}`")
            elif desc:
                lines.append(f"- {desc}")
        lines.append("")
    return lines


def render_examples(doc: dict) -> list[str]:
    if not doc["examples"]:
        return []
    lines = ["**Examples**", ""]
    for ex in doc["examples"]:
        lines += ["```python", ex, "```", ""]
    return lines


def render_function(func, *, level: int = 3, is_method: bool = False) -> list[str]:
    doc = parse_doc(func)
    sig = f"def {func.name}{param_list(func, is_method=is_method)}"
    if func.returns is not None:
        sig += f" -> {func.returns}"
    lines = [f"{'#' * level} `{func.name}`", "", "```python", sig, "```", ""]
    if doc["summary"]:
        lines += [doc["summary"], ""]
    for block in doc["body"]:
        lines += [block, ""]
    lines += render_params_table(func, doc["params"], is_method=is_method)
    lines += render_returns_raises(doc, func)
    lines += render_examples(doc)
    return lines


def render_class(cls, *, level: int = 3) -> list[str]:
    doc = parse_doc(cls)
    bases = [str(b) for b in cls.bases] if cls.bases else []
    header = f"class {cls.name}" + (f"({', '.join(bases)})" if bases else "")
    lines = [f"{'#' * level} `{cls.name}`", "", "```python", header]
    init = cls.members.get("__init__")
    if init is not None and getattr(init, "is_function", False):
        lines.append(f"    def __init__{param_list(init, is_method=True)}")
    lines.append("```")
    lines.append("")
    if doc["summary"]:
        lines += [doc["summary"], ""]
    for block in doc["body"]:
        lines += [block, ""]
    if init is not None and getattr(init, "is_function", False):
        init_doc = parse_doc(init)
        params = {**init_doc["params"], **doc["params"]}
        lines += render_params_table(init, params, is_method=True)

    # Properties render compactly (no parameters): name, type, summary.
    props = [
        m
        for m in cls.members.values()
        if not m.is_alias
        and m.is_public
        and getattr(m, "is_attribute", False)
        and "property" in (m.labels or set())
        and not m.name.startswith("_")
    ]
    if props:
        lines += ["**Properties**", ""]
        for p in sorted(props, key=lambda x: x.name):
            ann = f" `{p.annotation}`" if p.annotation is not None else ""
            desc = parse_doc(p)["summary"]
            tail = f": {desc}" if desc else ""
            lines.append(f"- `{p.name}`{ann}{tail}")
        lines.append("")

    # Methods render as full subsections so their Args/Returns/Raises show.
    methods = [
        m
        for m in cls.members.values()
        if not m.is_alias
        and getattr(m, "is_function", False)
        and m.is_public
        and not m.name.startswith("__")
    ]
    if methods:
        lines += ["**Methods**", ""]
        for m in sorted(methods, key=lambda x: x.name):
            lines += render_function(m, level=level + 1, is_method=True)
    return lines


def public(obj, predicate) -> list:
    out = [m for m in obj.members.values() if not m.is_alias and m.is_public and predicate(m)]
    return sorted(out, key=lambda x: x.name)


def render_module(mod, order: int) -> str | None:
    classes = public(mod, lambda m: getattr(m, "is_class", False))
    functions = public(mod, lambda m: getattr(m, "is_function", False))
    if not classes and not functions:
        return None

    title = mod.path.replace(f"{PACKAGE}.", "")
    doc = parse_doc(mod)
    lines = [
        "---",
        f"title: {title}",
        f"description: API reference for {mod.path}.",
        "sidebar:",
        f"  order: {order}",
        # These pages are signatures lifted from the source, so one reads much
        # like the next and a search engine has already declined to index them.
        # "follow" keeps them a normal part of the site: still crawled, still
        # passing their links on, just not offered as search results. The hand-
        # written index at /api/ carries no such tag and remains the one address
        # for the reference as a whole.
        "head:",
        "  - tag: meta",
        "    attrs:",
        "      name: robots",
        '      content: "noindex, follow"',
        "---",
        "",
    ]
    if doc["summary"]:
        lines += [doc["summary"], ""]
    for block in doc["body"]:
        lines += [block, ""]
    lines += [f"> `import {mod.path}`", ""]

    if classes:
        lines += ["## Classes", ""]
        for cls in classes:
            lines += render_class(cls)
    if functions:
        lines += ["## Functions", ""]
        for func in functions:
            lines += render_function(func)

    return "\n".join(lines).rstrip() + "\n"


def iter_target_modules(package):
    """Yield the package's documentable modules (descending one level into
    subpackages such as ``dft``, which Griffe reports as a plain module)."""
    for member in package.members.values():
        if member.is_alias or not getattr(member, "is_module", False):
            continue
        if member.name.startswith("_") or member.name in SKIP:
            continue
        sub = [
            s
            for s in member.members.values()
            if not s.is_alias
            and getattr(s, "is_module", False)
            and not s.name.startswith("_")
        ]
        if sub:
            yield from sorted(sub, key=lambda x: x.name)
        else:
            yield member


def order_for(name: str) -> tuple[int, str]:
    """Return a deterministic sort key placing curated modules first."""
    short = name.replace(f"{PACKAGE}.", "")
    if short in ORDER_HINT:
        return (ORDER_HINT.index(short), short)
    return (len(ORDER_HINT), short)


def section_for(short: str) -> str:
    """Assign a short module name to one API index section."""
    if short in _ML_MODULES:
        return "ML & Potentials"
    if short == "dft" or short.startswith("dft."):
        return "Periodic & Molecular DFT"
    if short == "qc" or short.startswith("qc."):
        return "Quantum Chemistry"
    if short in _PREP_INTEGRATION_MODULES:
        return "Preparation & Integrations"
    return "Core & MD"


class _DriftHandler(logging.Handler):
    """Capture Griffe warnings that signal docstring/signature drift."""

    PHRASE = "does not appear in the function signature"

    def __init__(self) -> None:
        super().__init__()
        self.drift: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if self.PHRASE in message:
            self.drift.append(message)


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


def _reject_symlinks_in_scope(out_dir: Path, expected: dict[Path, str]) -> None:
    """Fail closed if any symlink appears inside the generated API directory."""

    out_abs = os.path.abspath(str(out_dir))
    root_abs = os.path.abspath(str(ROOT))
    if os.path.islink(out_abs):
        msg = f"refusing to manage symlinked output directory: {out_abs}"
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

    if not os.path.exists(out_abs):
        return
    for dirpath, dirnames, filenames in os.walk(out_abs, followlinks=False):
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


def _sync_generated_tree(out_dir: Path, expected: dict[Path, str]) -> tuple[int, int]:
    """Incrementally sync generated API files without touching unchanged bytes."""

    out_abs = os.path.abspath(str(out_dir))
    _reject_symlinks_in_scope(out_dir, expected)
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

    if os.path.isdir(out_abs) and not os.path.islink(out_abs):
        stale_md: list[str] = []
        for dirpath, _dirnames, filenames in os.walk(out_abs, followlinks=False):
            if os.path.islink(dirpath):
                continue
            for filename in filenames:
                if not filename.endswith(".md"):
                    continue
                full_file = os.path.join(dirpath, filename)
                if os.path.islink(full_file) or not os.path.isfile(full_file):
                    continue
                if full_file not in expected_abs:
                    stale_md.append(full_file)
        for orphan_abs in sorted(stale_md):
            if not os.path.islink(orphan_abs):
                os.unlink(orphan_abs)
                pruned += 1
        for dirpath, _dirnames, _filenames in os.walk(out_abs, topdown=False, followlinks=False):
            if dirpath == out_abs or os.path.islink(dirpath):
                continue
            try:
                os.rmdir(dirpath)
            except OSError:
                continue

    return updated, pruned


def main() -> None:
    # Fail the build if a docstring documents a parameter the signature no longer
    # has. Structural auto-sync cannot catch rename-style drift.
    drift = _DriftHandler()
    griffe_logger = logging.getLogger("griffe")
    griffe_logger.addHandler(drift)
    griffe_logger.setLevel(logging.WARNING)

    package = griffe.load(PACKAGE, search_paths=[str(SRC)], docstring_parser=Parser.google)
    modules = sorted(set(iter_target_modules(package)), key=lambda m: order_for(m.path))

    expected: dict[Path, str] = {}
    written: list[str] = []
    # Reserve sidebar.order 0 for api/index.md and assign contiguous ranks 1..N.
    next_order = 1
    for mod in modules:
        page = render_module(mod, next_order)
        if page is None:
            continue
        slug = mod.path.replace(f"{PACKAGE}.", "").replace(".", "-")
        expected[OUT / f"{slug}.md"] = page
        written.append(mod.path)
        next_order += 1

    index = [
        "---",
        "title: API Reference",
        "description: Auto-generated reference for the mlx_atomistic public API.",
        "sidebar:",
        "  order: 0",
        "---",
        "",
        "Reference pages below are generated directly from the package source with",
        "[Griffe](https://mkdocstrings.github.io/griffe/). Signatures and docstrings",
        "stay in lockstep with the code and regenerate on every build.",
        "",
    ]
    grouped: dict[str, list[str]] = {name: [] for name in SECTION_ORDER}
    for path in sorted(written):
        short = path.replace(f"{PACKAGE}.", "")
        grouped[section_for(short)].append(short)

    for section in SECTION_ORDER:
        entries = grouped[section]
        if not entries:
            continue
        index += [f"## {section}", ""]
        for short in entries:
            slug = short.replace(".", "-")
            index.append(f"- [`{short}`](./{slug}/)")
        index.append("")
    expected[OUT / "index.md"] = "\n".join(index).rstrip() + "\n"

    if drift.drift:
        print(
            "\nDocstring drift detected. Documented parameters absent from the "
            "signature:",
            file=sys.stderr,
        )
        for message in sorted(set(drift.drift)):
            print(f"  - {message}", file=sys.stderr)
        sys.exit(1)

    updated, pruned = _sync_generated_tree(OUT, expected)
    print(
        f"Generated {len(written)} API page(s) into {OUT.relative_to(ROOT)} "
        f"({updated} updated, {pruned} pruned)"
    )


if __name__ == "__main__":
    main()
