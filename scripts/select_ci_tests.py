#!/usr/bin/env python3
"""Plan pull-request pytest file selection for CI, guides and reviewed scientific changes.

Uses only the Python standard library and Git plumbing. Evaluates one shared
fail-broad decision for both GitHub Actions pull-request merge commits and local
diff replays, emits a compact runner and selection summary, and defaults to
report-only mode where all non-slow tests still run.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path

ALLOWED_MODES: frozenset[str] = frozenset({"report-only", "enforce", "broad"})
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
ROOT_INIT = "src/mlx_atomistic/__init__.py"
QC_TEST_RE = re.compile(r"^tests/test_qc_[A-Za-z0-9_]+\.py$")
SAFE_TEST_RE = re.compile(r"^tests/test_[A-Za-z0-9_]+\.py$")
ROOT_QC_EXPORT_RE = re.compile(
    r'"([A-Za-z_][A-Za-z0-9_]*)":\s*\(\s*"mlx_atomistic\.qc(?:\.[^"]*)?"'
)
CANDIDATE_TEST_RE = re.compile(
    r"^tests/(?:"
    r"test_qc_[A-Za-z0-9_]+"
    r"|test_[A-Za-z0-9_]*mlmm[A-Za-z0-9_]*"
    r"|test_[A-Za-z0-9_]*ozaki[A-Za-z0-9_]*"
    r"|test_native_builder[A-Za-z0-9_]*"
    r")\.py$"
)

ALLOWLISTED_QC_MODULES: frozenset[str] = frozenset(
    f"src/mlx_atomistic/qc/{name}"
    for name in (
        "mol_xc.py",
        "mol_ks.py",
        "mol_ks_grad.py",
        "mol_tddft.py",
        "mol_tda_grad.py",
        "_ks_identity.py",
        "_supplied_results.py",
        "excited.py",
        "excited_grad.py",
        "model_eval.py",
        "periodic_embedding.py",
        "polarizable_embedding.py",
    )
)

BASELINE_CROSSING_TESTS: frozenset[str] = frozenset(
    {
        "tests/test_covalent_mlmm.py",
        "tests/test_mvenus_photophysics_pipeline.py",
        "tests/test_native_builder.py",
        "tests/test_ozaki_metal.py",
        "tests/test_ozaki_precision.py",
        "tests/test_paired_variants.py",
        "tests/test_runtime_boundaries.py",
        "tests/test_session_model_contracts.py",
        "tests/test_site_docs.py",
        "tests/test_wave_e_gpu_residency.py",
        "tests/test_resp1_gates.py",
        "tests/test_tensornet2_resp.py",
    }
)

SELECTOR_CONTRACT_TEST = "tests/test_ci_test_selection.py"
REQUIRED_CROSSING_TESTS: frozenset[str] = BASELINE_CROSSING_TESTS | {SELECTOR_CONTRACT_TEST}

REVIEWED_APP_CONSUMERS: frozenset[str] = frozenset(
    {
        "src/mlx_atomistic/__init__.py",
        "src/mlx_atomistic/_session/model_contracts.py",
        "src/mlx_atomistic/mlmm.py",
        "src/mlx_atomistic/prep/builder/_molecules.py",
        "src/mlx_atomistic/prep/paired_variants.py",
    }
)

QC_FORCE_TERMS: frozenset[str] = frozenset(
    {"QCForceTerm", "KSForceTerm", "CISForceTerm", "TDAForceTerm", "D3ForceTerm"}
)

PERIODIC_DFT_TEST_RE = re.compile(
    r"^tests/(?:test_dft(?:_[A-Za-z0-9_]+)?|test_mgo_[A-Za-z0-9_]+|test_pbe_[A-Za-z0-9_]+)\.py$"
)
ROOT_DFT_EXPORT_RE = re.compile(
    r'"([A-Za-z_][A-Za-z0-9_]*)":\s*\(\s*"mlx_atomistic\.dft(?:\.[^"]*)?"'
)
PERIODIC_DFT_CANDIDATE_TEST_RE = re.compile(
    r"^tests/(?:"
    r"test_dft(?:_[A-Za-z0-9_]+)?"
    r"|test_mgo_[A-Za-z0-9_]+"
    r"|test_pbe_[A-Za-z0-9_]+"
    r"|test_bomd(?:_[A-Za-z0-9_]+)?"
    r")\.py$"
)

PERIODIC_DFT_BRIDGE_SYMBOLS: frozenset[str] = frozenset(
    {
        "BOMDSCFRecord",
        "PeriodicDFTForceTerm",
        "evaluate_phonopy_supercells",
        "periodic_dft_system_from_ase",
    }
)

ALLOWLISTED_PERIODIC_DFT_MODULES: frozenset[str] = frozenset(
    f"src/mlx_atomistic/dft/{name}"
    for name in (
        "kpoints.py",
        "spin_gga.py",
        "periodic_electrostatics.py",
        "periodic_gth.py",
        "periodic_upf.py",
        "periodic_scf.py",
        "periodic_forces.py",
        "periodic_stress.py",
        "periodic_observables.py",
        "_periodic_models.py",
        "_periodic_density.py",
        "_periodic_hamiltonian.py",
        "_periodic_orthonormalization.py",
        "_periodic_davidson.py",
        "_periodic_davidson_subspace.py",
        "_periodic_scf_engine.py",
        "_periodic_analytic_stress.py",
        "_periodic_resume.py",
    )
)

PERIODIC_DFT_BASELINE_CROSSING_TESTS: frozenset[str] = frozenset(
    {
        "tests/test_ase_bridge.py",
        "tests/test_benchmarks.py",
        "tests/test_bomd.py",
        "tests/test_minimize.py",
        "tests/test_real_mm_core.py",
        "tests/test_runtime_boundaries.py",
        "tests/test_session_model_contracts.py",
        "tests/test_site_docs.py",
        "tests/test_wave_e_gpu_residency.py",
        "tests/test_wave_f_handoff_residency.py",
    }
)

REVIEWED_PERIODIC_DFT_CONSUMERS: frozenset[str] = frozenset(
    {
        "src/mlx_atomistic/__init__.py",
        "src/mlx_atomistic/_session/model_contracts.py",
        "src/mlx_atomistic/ase.py",
        "src/mlx_atomistic/bomd.py",
        "src/mlx_atomistic/examples.py",
    }
)
REVIEWED_PERIODIC_DFT_CONSUMER_RE = re.compile(
    r"^src/mlx_atomistic/benchmarks/_?dft_[A-Za-z0-9_]+\.py$"
)


@dataclass(frozen=True)
class DomainRule:
    """Declarative policy for one reviewed pull-request allowlist domain."""

    name: str
    eligible_reason: str
    package_prefix: str | None
    module_dot_prefix: str
    rel_import_stem: str
    root_export_re: re.Pattern[str] | None
    special_symbols: frozenset[str]
    allowlisted_modules: frozenset[str]
    allowlisted_test_re: re.Pattern[str]
    candidate_test_re: re.Pattern[str]
    baseline_crossing_tests: frozenset[str]
    reviewed_app_consumers: frozenset[str]
    reviewed_consumer_re: re.Pattern[str] | None = None
    extra_module_prefixes: tuple[str, ...] = ()

    @property
    def required_crossing_tests(self) -> frozenset[str]:
        return self.baseline_crossing_tests | {SELECTOR_CONTRACT_TEST}


QC_DOMAIN_RULE = DomainRule(
    name="qc",
    eligible_reason="eligible_qc_allowlist",
    package_prefix="src/mlx_atomistic/qc/",
    module_dot_prefix="mlx_atomistic.qc",
    rel_import_stem="qc",
    root_export_re=ROOT_QC_EXPORT_RE,
    special_symbols=QC_FORCE_TERMS,
    allowlisted_modules=ALLOWLISTED_QC_MODULES,
    allowlisted_test_re=QC_TEST_RE,
    candidate_test_re=CANDIDATE_TEST_RE,
    baseline_crossing_tests=BASELINE_CROSSING_TESTS,
    reviewed_app_consumers=REVIEWED_APP_CONSUMERS,
)

PERIODIC_DFT_DOMAIN_RULE = DomainRule(
    name="periodic_dft",
    eligible_reason="eligible_periodic_dft_allowlist",
    package_prefix="src/mlx_atomistic/dft/",
    module_dot_prefix="mlx_atomistic.dft",
    rel_import_stem="dft",
    root_export_re=ROOT_DFT_EXPORT_RE,
    special_symbols=PERIODIC_DFT_BRIDGE_SYMBOLS,
    allowlisted_modules=ALLOWLISTED_PERIODIC_DFT_MODULES,
    allowlisted_test_re=PERIODIC_DFT_TEST_RE,
    candidate_test_re=PERIODIC_DFT_CANDIDATE_TEST_RE,
    baseline_crossing_tests=PERIODIC_DFT_BASELINE_CROSSING_TESTS,
    reviewed_app_consumers=REVIEWED_PERIODIC_DFT_CONSUMERS,
    reviewed_consumer_re=REVIEWED_PERIODIC_DFT_CONSUMER_RE,
    extra_module_prefixes=(
        "mlx_atomistic.bomd",
        "mlx_atomistic.benchmarks.dft_",
        "mlx_atomistic.benchmarks._dft_",
    ),
)

# This script is scanned too. Keep the pattern together so it isn't a bare import name.
_TRANSPORT_PATTERN = "displacement|_species_transport"
_TRANSPORT_STEMS = _TRANSPORT_PATTERN.split("|")
_TRANSPORT_FILENAMES = frozenset(f"{stem}.py" for stem in _TRANSPORT_STEMS)
_TRANSPORT_FROM_IMPORT = re.compile(
    rf"\bfrom\s+mlx_atomistic\s+import\s+(?:\([^)]*|[^;\n]*)\b(?:{_TRANSPORT_PATTERN})\b"
)
_TRANSPORT_TESTS = frozenset(
    f"tests/test_{name}.py"
    for name in (
        _TRANSPORT_STEMS[0],
        "collective_conductivity",
        "molecular_displacements",
        "species_transport",
    )
)
_TRANSPORT_TEST_RE = re.compile("|".join(map(re.escape, sorted(_TRANSPORT_TESTS))))
TRANSPORT_DOMAIN_RULE = DomainRule(
    name="transport",
    eligible_reason="eligible_transport_allowlist",
    package_prefix=None,
    module_dot_prefix=f"mlx_atomistic.{_TRANSPORT_STEMS[0]}",
    rel_import_stem=_TRANSPORT_STEMS[0],
    extra_module_prefixes=(f"mlx_atomistic.{_TRANSPORT_STEMS[1]}",),
    root_export_re=None,
    special_symbols=frozenset(),
    allowlisted_modules=frozenset(f"src/mlx_atomistic/{name}" for name in _TRANSPORT_FILENAMES),
    allowlisted_test_re=_TRANSPORT_TEST_RE,
    candidate_test_re=_TRANSPORT_TEST_RE,
    baseline_crossing_tests=_TRANSPORT_TESTS
    | {
        "tests/test_runtime_boundaries.py",
        "tests/test_site_docs.py",
        "tests/test_worker_origin.py",
    },
    reviewed_app_consumers=frozenset(),
)

DOMAIN_RULES = (QC_DOMAIN_RULE, PERIODIC_DFT_DOMAIN_RULE, TRANSPORT_DOMAIN_RULE)


@dataclass(frozen=True)
class ChangedRecord:
    """One null-delimited raw Git diff entry without rename detection."""

    old_mode: str
    new_mode: str
    status: str
    path: str


@dataclass(frozen=True)
class RunnerSummary:
    """Bounded runner, worker, thread, and cache metadata."""

    runner_os: str
    runner_arch: str
    kernel_release: str
    available_cpus: int | None
    logical_cpus: int | None
    xdist_workers: str
    omp_threads: str
    openblas_threads: str
    mlx_cache_status: str


@dataclass(frozen=True)
class SelectionPlan:
    """Decision record produced by the shared pure selector."""

    mode: str
    event_name: str
    proposed_scope: str
    actual_scope: str
    reason: str
    base_sha: str
    head_sha: str
    merge_sha: str
    tree_sha: str
    affected_domains: tuple[str, ...]
    changed_files: tuple[str, ...]
    selected_tests: tuple[str, ...]
    total_test_files: int
    consumer_drift: tuple[str, ...] = ()


def parse_raw_diff_z(raw: bytes) -> tuple[ChangedRecord, ...] | None:
    """Parse ``git diff --no-renames --raw -z`` output, returning ``None`` if malformed."""

    if not raw:
        return ()
    if not raw.endswith(b"\x00"):
        return None
    tokens = raw[:-1].split(b"\x00")
    if len(tokens) % 2 != 0:
        return None
    records: list[ChangedRecord] = []
    seen_paths: set[str] = set()
    for idx in range(0, len(tokens), 2):
        meta_raw, path_raw = tokens[idx], tokens[idx + 1]
        if not meta_raw.startswith(b":") or not path_raw:
            return None
        try:
            meta_parts = meta_raw[1:].decode("ascii").split()
            path = path_raw.decode("utf-8")
        except UnicodeDecodeError:
            return None
        if len(meta_parts) != 5:
            return None
        old_mode, new_mode, _, _, status = meta_parts
        if (
            len(status) != 1
            or not status.isalpha()
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in path)
            or path.startswith("/")
            or path in seen_paths
        ):
            return None
        seen_paths.add(path)
        records.append(ChangedRecord(old_mode, new_mode, status, path))
    return tuple(records)


def is_candidate_test(
    path: str,
    required_crossing: AbstractSet[str] | None = None,
    rule: DomainRule = QC_DOMAIN_RULE,
) -> bool:
    """Return whether ``path`` belongs to the domain candidate and crossing test set."""

    crossing = rule.required_crossing_tests if required_crossing is None else required_crossing
    return bool(rule.candidate_test_re.fullmatch(path)) or path in crossing


def _resolve_relative_module(path: str, module: str | None, level: int) -> str:
    if level == 0 or not path.startswith("src/"):
        return module or ""
    pkg_parts = list(Path(path[4:]).parent.parts)
    up = level - 1
    if up > len(pkg_parts):
        return ""
    base = pkg_parts[: len(pkg_parts) - up]
    return ".".join([*base, *module.split(".")]) if module else ".".join(base)


def _extract_root_exports(init_bytes: bytes, rule: DomainRule) -> frozenset[str] | None:
    if rule.root_export_re is None:
        # Transport has no root exports. Scan the root itself as an unreviewed consumer.
        return frozenset()
    text = init_bytes.decode("utf-8", errors="replace")
    names = set(rule.root_export_re.findall(text))
    try:
        tree = ast.parse(init_bytes, filename=ROOT_INIT)
    except SyntaxError:
        return None
    dot_sub = f"{rule.module_dot_prefix}."
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = _resolve_relative_module(
                ROOT_INIT,
                node.module,
                node.level,
            )
            if mod == rule.module_dot_prefix or mod.startswith(dot_sub):
                for alias in node.names:
                    if alias.name != "*":
                        names.add(alias.asname or alias.name)
    return frozenset(names)


def _transport_string_reference(path: str, value: str, nodes: list[ast.AST]) -> bool:
    if value in _TRANSPORT_STEMS:
        # A bare physics label is common. A package/path marker or a dynamic import
        # in the same file can assemble a reference from separate literals.
        return path == ROOT_INIT or any(
            (isinstance(n, ast.Constant) and n.value in ("mlx_atomistic", "mlx_atomistic.", ".py"))
            or (isinstance(n, ast.Name) and n.id in ("import_module", "__import__"))
            or (isinstance(n, ast.Attribute) and n.attr == "import_module")
            or (isinstance(n, ast.alias) and n.name == "import_module")
            for n in nodes
        )
    return (
        value.lstrip(".") in _TRANSPORT_STEMS
        or value.rsplit("/", 1)[-1] in _TRANSPORT_FILENAMES
        or bool(_TRANSPORT_FROM_IMPORT.search(value))
    )


def _first_domain_reference(
    path: str,
    src: bytes,
    rule: DomainRule,
    domain_exports: AbstractSet[str],
) -> str | None:
    try:
        tree = ast.parse(src, filename=path)
    except SyntaxError:
        return f"syntax_error:{path}"

    prefix = rule.name
    dot_prefix = rule.module_dot_prefix
    dot_sub = f"{dot_prefix}."
    stem = rule.rel_import_stem
    stem_sub = f"{stem}."
    special = rule.special_symbols
    extra_prefixes = rule.extra_module_prefixes
    transport = rule is TRANSPORT_DOMAIN_RULE

    def _matches_module(mod_name: str) -> bool:
        if transport and mod_name in _TRANSPORT_STEMS:
            return True
        if mod_name == dot_prefix or mod_name.startswith(dot_sub):
            return True
        for extra in extra_prefixes:
            if extra.endswith("_"):
                if mod_name.startswith(extra):
                    return True
            elif mod_name == extra or mod_name.startswith(f"{extra}."):
                return True
        return False

    nodes = list(ast.walk(tree))
    doc_ids = {
        id(node.body[0].value)
        for node in nodes
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
        and isinstance(node.body[0].value.value, str)
    }
    pkg_aliases: dict[str, str] = {}
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _matches_module(alias.name):
                    return f"{prefix}_import:{path}"
                if alias.name == "mlx_atomistic":
                    pkg_aliases[alias.asname or "mlx_atomistic"] = "mlx_atomistic"
                elif alias.name.startswith("mlx_atomistic."):
                    if alias.asname:
                        pkg_aliases[alias.asname] = alias.name
                    else:
                        pkg_aliases["mlx_atomistic"] = "mlx_atomistic"
        elif isinstance(node, ast.ImportFrom):
            mod = _resolve_relative_module(path, node.module, node.level)
            if _matches_module(mod):
                return f"{prefix}_import:{path}"
            if mod == "mlx_atomistic":
                for alias in node.names:
                    if (
                        alias.name in ("*", stem)
                        or alias.name in domain_exports
                        or alias.name in special
                    ):
                        return f"{prefix}_reexport:{path}:{alias.name}"
            for alias in node.names:
                if alias.name == "*":
                    continue
                submod = f"{mod}.{alias.name}" if mod else alias.name
                if _matches_module(submod):
                    return f"{prefix}_import:{path}"
                if submod == "mlx_atomistic" or submod.startswith("mlx_atomistic."):
                    pkg_aliases[alias.asname or alias.name] = submod

    def _attr_module_path(attr_node: ast.Attribute) -> str | None:
        parts = [attr_node.attr]
        cur: ast.expr = attr_node.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name) and cur.id in pkg_aliases:
            return ".".join([pkg_aliases[cur.id], *reversed(parts)])
        return None

    for node in nodes:
        if special and isinstance(node, ast.Name) and node.id in special:
            return f"{prefix}_force_term:{path}:{node.id}"
        if isinstance(node, ast.Attribute):
            if special and node.attr in special:
                return f"{prefix}_force_term:{path}:{node.attr}"
            attr_mod = _attr_module_path(node)
            if attr_mod is not None and (
                _matches_module(attr_mod)
                or (
                    isinstance(node.value, ast.Name)
                    and pkg_aliases.get(node.value.id) == "mlx_atomistic"
                    and (node.attr == stem or node.attr in domain_exports)
                )
            ):
                return f"{prefix}_root_attr:{path}:{node.attr}"
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id in pkg_aliases
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            base_pkg = pkg_aliases[node.args[0].id]
            attr_name = node.args[1].value
            if _matches_module(f"{base_pkg}.{attr_name}") or (
                base_pkg == "mlx_atomistic"
                and (attr_name == stem or attr_name in domain_exports)
            ):
                return f"{prefix}_root_getattr:{path}:{attr_name}"
        if (
            isinstance(node, ast.Call)
            and (
                (isinstance(node.func, ast.Name) and node.func.id == "import_module")
                or (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
            )
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and node.args[0].value.startswith(".")
        ):
            raw_rel = node.args[0].value
            stripped_rel = raw_rel.lstrip(".")
            rel_level = len(raw_rel) - len(stripped_rel)
            resolved_rel = _resolve_relative_module(path, stripped_rel or None, rel_level)
            if (
                stripped_rel == stem
                or stripped_rel.startswith(stem_sub)
                or _matches_module(resolved_rel)
                or (stripped_rel and _matches_module(f"mlx_atomistic.{stripped_rel}"))
            ):
                return f"{prefix}_rel_import_module:{path}"
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in doc_ids
            and (
                dot_prefix in node.value
                or any(extra in node.value for extra in extra_prefixes)
                or (special and node.value in special)
                or (transport and _transport_string_reference(path, node.value, nodes))
            )
        ):
            return f"{prefix}_string_ref:{path}"
    return None


def scan_domain_consumer_drift(
    rule: DomainRule,
    tracked_modes: Mapping[str, str],
    blob_loader: Callable[[Iterable[str]], Mapping[str, bytes]],
    candidate_tests: AbstractSet[str],
    *,
    reviewed_app_consumers: AbstractSet[str] | None = None,
) -> tuple[str, ...]:
    """Detect direct, re-exported, string, or symbol domain consumers outside reviewed files."""

    reviewed = (
        rule.reviewed_app_consumers if reviewed_app_consumers is None else reviewed_app_consumers
    )
    required = reviewed
    if rule is TRANSPORT_DOMAIN_RULE:
        required = reviewed | rule.allowlisted_modules | {ROOT_INIT}
    for req in sorted(required):
        if tracked_modes.get(req) != "100644":
            return (f"missing_reviewed_consumer:{req}",)

    scan_paths: list[str] = []
    for path, mode in sorted(tracked_modes.items()):
        if not path.endswith(".py"):
            continue
        if rule.reviewed_consumer_re is not None and rule.reviewed_consumer_re.fullmatch(path):
            if mode != "100644":
                return (f"non_regular_python_file:{path}",)
            continue
        in_domain = (
            path in rule.allowlisted_modules
            if rule.package_prefix is None
            else path.startswith(rule.package_prefix)
        )
        in_unreviewed_src = (
            path.startswith("src/mlx_atomistic/") and not in_domain and path not in reviewed
        )
        in_unselected_tests = path.startswith("tests/") and path not in candidate_tests
        in_scripts = rule is TRANSPORT_DOMAIN_RULE and path.startswith("scripts/")
        if in_unreviewed_src or in_unselected_tests or in_scripts:
            if mode != "100644":
                return (f"non_regular_python_file:{path}",)
            scan_paths.append(path)

    blobs = blob_loader([ROOT_INIT, *scan_paths])
    init_bytes = blobs.get(ROOT_INIT)
    if init_bytes is None:
        return ("unreadable_root_exports:src/mlx_atomistic/__init__.py",)
    domain_exports = _extract_root_exports(init_bytes, rule)
    if domain_exports is None:
        return ("syntax_error:src/mlx_atomistic/__init__.py",)
    if not domain_exports and rule is not TRANSPORT_DOMAIN_RULE:
        return ("empty_root_exports:src/mlx_atomistic/__init__.py",)

    findings: list[str] = []
    for path in scan_paths:
        src = blobs.get(path)
        if src is None:
            findings.append(f"unreadable_file:{path}")
            continue
        hit = _first_domain_reference(path, src, rule, domain_exports)
        if hit is not None:
            findings.append(hit)
    return tuple(findings)


def _domain_for_path(path: str) -> str:
    if path in TRANSPORT_DOMAIN_RULE.allowlisted_modules:
        return "transport-allowlist"
    if path in _TRANSPORT_TESTS:
        return "transport-tests"
    if path in ALLOWLISTED_QC_MODULES:
        return "qc-allowlist"
    if QC_TEST_RE.fullmatch(path):
        return "qc-tests"
    if path.startswith("src/mlx_atomistic/qc/"):
        return "qc-shared"
    if path in ALLOWLISTED_PERIODIC_DFT_MODULES:
        return "periodic-dft-allowlist"
    if PERIODIC_DFT_TEST_RE.fullmatch(path):
        return "periodic-dft-tests"
    if path.startswith("src/mlx_atomistic/dft/"):
        return "periodic-dft-shared"
    if path.startswith("src/mlx_atomistic/"):
        return "src-other"
    if path.startswith("tests/"):
        return "tests-other"
    if path.startswith(("docs/", "site/")):
        return "docs"
    if path.startswith((".github/", "scripts/")):
        return "ci-or-scripts"
    return "other"


def _matching_rules(path: str) -> tuple[DomainRule, ...]:
    return tuple(
        rule
        for rule in DOMAIN_RULES
        if path in rule.allowlisted_modules or rule.allowlisted_test_re.fullmatch(path)
    )


def decide_selection(
    changes: tuple[ChangedRecord, ...] | None,
    tracked_modes: Mapping[str, str],
    blob_loader: Callable[[Iterable[str]], Mapping[str, bytes]],
    *,
    mode: str = "report-only",
    event_name: str = "pull_request",
    base_sha: str = "",
    head_sha: str = "",
    merge_sha: str = "",
    tree_sha: str = "",
    precheck_error: str | None = None,
    historical_base_modes: Mapping[str, str] | None = None,
) -> SelectionPlan:
    """Evaluate the shared fail-broad selection rule on tracked Git records."""

    all_tests = tuple(
        sorted(
            path
            for path, fmode in tracked_modes.items()
            if fmode == "100644" and path.startswith("tests/test_") and path.endswith(".py")
        )
    )
    changed_paths = tuple(sorted(rec.path for rec in (changes or ())))
    domains = tuple(sorted({_domain_for_path(rec.path) for rec in (changes or ())}))

    def _broad(reason: str, drift: tuple[str, ...] = ()) -> SelectionPlan:
        return SelectionPlan(
            mode=mode,
            event_name=event_name,
            proposed_scope="broad",
            actual_scope="broad",
            reason=reason,
            base_sha=base_sha,
            head_sha=head_sha,
            merge_sha=merge_sha,
            tree_sha=tree_sha,
            affected_domains=domains,
            changed_files=changed_paths,
            selected_tests=(),
            total_test_files=len(all_tests),
            consumer_drift=drift,
        )

    if mode not in ALLOWED_MODES:
        return _broad(f"invalid_mode:{mode}")
    if mode == "broad":
        return _broad("mode_forced_broad")
    if precheck_error is not None:
        return _broad(precheck_error)
    if changes is None:
        return _broad("malformed_git_diff")
    if not changes:
        return _broad("empty_diff")

    # CI and guide edits still exercise packaging, the isolated wheel and the
    # workflow launch contracts. Never let a mixed source change take this path.
    policy_tests = (
        SELECTOR_CONTRACT_TEST,
        "tests/test_runtime_boundaries.py",
        "tests/test_site_docs.py",
    )
    policy_paths = {
        ".github/workflows/ci.yml",
        ".github/workflows/metal.yml",
        ".github/workflows/workflow.yml",
        "README.md",
        "scripts/ci_smoke.py",
        "scripts/select_ci_tests.py",
        *policy_tests,
    }
    if all(
        (rec.path in policy_paths or (rec.path.startswith("docs/") and rec.path.endswith(".md")))
        and (rec.status, rec.old_mode) in {("M", "100644"), ("A", "000000")}
        and rec.new_mode == tracked_modes.get(rec.path) == "100644"
        for rec in changes
    ):
        if not set(policy_tests).issubset(all_tests):
            return _broad("missing_ci_contract_test")
        return SelectionPlan(
            mode=mode,
            event_name=event_name,
            proposed_scope="narrow",
            actual_scope=(
                "narrow" if mode == "enforce" and event_name == "pull_request" else "broad"
            ),
            reason="ci_and_documentation_only",
            base_sha=base_sha,
            head_sha=head_sha,
            merge_sha=merge_sha,
            tree_sha=tree_sha,
            affected_domains=domains,
            changed_files=changed_paths,
            selected_tests=policy_tests,
            total_test_files=len(all_tests),
        )

    matched_rules: dict[str, DomainRule] = {}
    for rec in changes:
        hits = _matching_rules(rec.path)
        if not hits:
            return _broad(f"path_outside_allowlist:{rec.status}:{rec.path}")
        for hit in hits:
            matched_rules[hit.name] = hit
    if len(matched_rules) > 1:
        return _broad(f"mixed_domain_changes:{','.join(sorted(matched_rules))}")
    rule = next(iter(matched_rules.values()))

    changed_tests: list[str] = []
    for rec in changes:
        if rec.path in rule.allowlisted_modules:
            if (
                rec.status != "M"
                or rec.old_mode != "100644"
                or rec.new_mode != "100644"
                or tracked_modes.get(rec.path) != "100644"
            ):
                return _broad(
                    f"disallowed_{rule.name}_module_change:"
                    f"{rec.status}:{rec.old_mode}->{rec.new_mode}:{rec.path}"
                )
        else:
            valid_edit = rec.status == "M" and rec.old_mode == "100644" and rec.new_mode == "100644"
            valid_add = rec.status == "A" and rec.old_mode == "000000" and rec.new_mode == "100644"
            if not (valid_edit or valid_add) or tracked_modes.get(rec.path) != "100644":
                return _broad(
                    f"disallowed_{rule.name}_test_change:"
                    f"{rec.status}:{rec.old_mode}->{rec.new_mode}:{rec.path}"
                )
            changed_tests.append(rec.path)

    if historical_base_modes is not None:
        effective_crossing: AbstractSet[str] = frozenset(
            path
            for path in rule.required_crossing_tests
            if path in historical_base_modes or path in tracked_modes
        )
    else:
        effective_crossing = rule.required_crossing_tests

    if historical_base_modes is not None:
        effective_reviewed: AbstractSet[str] = frozenset(
            path
            for path in rule.reviewed_app_consumers
            if path == ROOT_INIT or path in historical_base_modes or path in tracked_modes
        )
    else:
        effective_reviewed = rule.reviewed_app_consumers

    candidates = tuple(
        path for path in all_tests if is_candidate_test(path, effective_crossing, rule)
    )
    if not candidates:
        return _broad("empty_candidate_selection")
    candidate_set = frozenset(candidates)

    for req in sorted(effective_crossing):
        if tracked_modes.get(req) != "100644" or req not in candidate_set:
            return _broad(f"missing_required_crossing_test:{req}")
    for path in candidates:
        if not SAFE_TEST_RE.fullmatch(path):
            return _broad(f"unsafe_candidate_test_path:{path}")
    for path in changed_tests:
        if path not in candidate_set:
            return _broad(f"changed_test_excluded:{path}")

    drift = scan_domain_consumer_drift(
        rule,
        tracked_modes,
        blob_loader,
        candidate_set,
        reviewed_app_consumers=effective_reviewed,
    )
    if drift:
        return _broad(f"consumer_drift:{drift[0]}", drift=drift)

    actual_scope = "narrow" if (mode == "enforce" and event_name == "pull_request") else "broad"
    return SelectionPlan(
        mode=mode,
        event_name=event_name,
        proposed_scope="narrow",
        actual_scope=actual_scope,
        reason=rule.eligible_reason,
        base_sha=base_sha,
        head_sha=head_sha,
        merge_sha=merge_sha,
        tree_sha=tree_sha,
        affected_domains=domains,
        changed_files=changed_paths,
        selected_tests=candidates,
        total_test_files=len(all_tests),
    )


def _git_bytes(repo_root: Path, args: list[str], *, stdin: bytes | None = None) -> bytes | None:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        input=stdin,
        capture_output=True,
        check=False,
    )
    return proc.stdout if proc.returncode == 0 else None


def read_git_tree(
    repo_root: Path,
    tree_ref: str = "HEAD",
) -> tuple[dict[str, str], Callable[[Iterable[str]], dict[str, bytes]]] | None:
    """Read tracked modes and a batched blob loader from ``git ls-tree``."""

    raw = _git_bytes(repo_root, ["ls-tree", "-r", "-z", tree_ref])
    if raw is None or (raw and not raw.endswith(b"\x00")):
        return None
    modes: dict[str, str] = {}
    shas: dict[str, str] = {}
    for entry in raw[:-1].split(b"\x00") if raw else ():
        if b"\t" not in entry:
            return None
        header, path_b = entry.split(b"\t", 1)
        try:
            mode, obj_type, sha = header.decode("ascii").split()
            path = path_b.decode("utf-8")
        except (UnicodeDecodeError, ValueError):
            return None
        modes[path] = mode
        if obj_type == "blob":
            shas[path] = sha

    def _load_blobs(paths: Iterable[str]) -> dict[str, bytes]:
        req = [p for p in dict.fromkeys(paths) if p in shas]
        if not req:
            return {}
        payload = "".join(f"{shas[p]}\n" for p in req).encode("ascii")
        batch = _git_bytes(repo_root, ["cat-file", "--batch"], stdin=payload)
        if batch is None:
            return {}
        out: dict[str, bytes] = {}
        offset = 0
        for p in req:
            nl = batch.find(b"\n", offset)
            if nl < 0:
                return {}
            hdr_parts = batch[offset:nl].decode("ascii", errors="replace").split()
            if len(hdr_parts) != 3 or hdr_parts[1] != "blob":
                return {}
            end = nl + 1 + int(hdr_parts[2])
            if end + 1 > len(batch) or batch[end : end + 1] != b"\n":
                return {}
            out[p] = batch[nl + 1 : end]
            offset = end + 1
        return out

    return modes, _load_blobs


def read_worktree_tracked(
    repo_root: Path,
) -> tuple[dict[str, str], Callable[[Iterable[str]], dict[str, bytes]]] | None:
    """Read tracked and unignored working-tree files via ``git ls-files`` for local checks."""

    raw = _git_bytes(
        repo_root,
        ["ls-files", "--cached", "--others", "--exclude-standard", "-z"],
    )
    if raw is None or (raw and not raw.endswith(b"\x00")):
        return None
    modes: dict[str, str] = {}
    for path_b in raw[:-1].split(b"\x00") if raw else ():
        try:
            path = path_b.decode("utf-8")
        except UnicodeDecodeError:
            return None
        full = repo_root / path
        if full.is_symlink():
            modes[path] = "120000"
        elif full.is_file():
            modes[path] = "100755" if os.access(full, os.X_OK) else "100644"

    def _load(paths: Iterable[str]) -> dict[str, bytes]:
        out: dict[str, bytes] = {}
        for p in dict.fromkeys(paths):
            full = repo_root / p
            if not full.is_symlink() and full.is_file():
                with contextlib.suppress(OSError):
                    out[p] = full.read_bytes()
        return out

    return modes, _load


def _rev_parse_hex(repo_root: Path, spec: str) -> str | None:
    raw = _git_bytes(repo_root, ["rev-parse", "--verify", spec])
    if raw is None:
        return None
    val = raw.decode("ascii", errors="replace").strip()
    return val if HEX40_RE.fullmatch(val) else None


def plan_from_ci_env(
    repo_root: Path,
    *,
    env: Mapping[str, str] | None = None,
    mode: str = "report-only",
) -> SelectionPlan:
    """Plan selection for a GitHub Actions job by verifying the two-parent PR merge commit."""

    env_map = os.environ if env is None else env
    event_name = env_map.get("GITHUB_EVENT_NAME", "").strip() or "unknown"
    tree_info = read_git_tree(repo_root, "HEAD")
    modes, loader = tree_info if tree_info is not None else ({}, lambda _: {})
    merge_sha = _rev_parse_hex(repo_root, "HEAD^{commit}") or ""
    tree_sha = _rev_parse_hex(repo_root, "HEAD^{tree}") or ""

    def _fail(reason: str, base: str = "", head: str = "") -> SelectionPlan:
        return decide_selection(
            None,
            modes,
            loader,
            mode=mode,
            event_name=event_name,
            base_sha=base,
            head_sha=head,
            merge_sha=merge_sha,
            tree_sha=tree_sha,
            precheck_error=reason,
        )

    if tree_info is None or not merge_sha or not tree_sha:
        return _fail("missing_git_head_or_tree")
    if event_name != "pull_request":
        return _fail(f"non_pull_request_event:{event_name}")

    event_path = env_map.get("GITHUB_EVENT_PATH", "").strip()
    if not event_path:
        return _fail("missing_github_event_path")
    try:
        payload = json.loads(Path(event_path).read_text(encoding="utf-8"))
        pr = payload["pull_request"]
        base_sha = str(pr["base"]["sha"]).strip().lower()
        head_sha = str(pr["head"]["sha"]).strip().lower()
    except (OSError, ValueError, KeyError, TypeError):
        return _fail("invalid_github_event_payload")

    if not (HEX40_RE.fullmatch(base_sha) and HEX40_RE.fullmatch(head_sha)):
        return _fail("invalid_event_shas", base=base_sha, head=head_sha)

    parents_raw = _git_bytes(repo_root, ["rev-list", "--parents", "-n", "1", "HEAD"])
    if parents_raw is None:
        return _fail("missing_merge_parents", base=base_sha, head=head_sha)
    parts = parents_raw.decode("ascii", errors="replace").strip().split()
    if len(parts) != 3 or not all(HEX40_RE.fullmatch(p) for p in parts):
        return _fail(f"unexpected_parent_count:{len(parts) - 1}", base=base_sha, head=head_sha)
    commit_sha, parent1, parent2 = parts
    if commit_sha != merge_sha or parent1 != base_sha or parent2 != head_sha:
        return _fail("merge_parents_mismatch_event", base=base_sha, head=head_sha)

    diff_raw = _git_bytes(repo_root, ["diff", "--no-renames", "--raw", "-z", base_sha, merge_sha])
    if diff_raw is None:
        return _fail("git_diff_failed", base=base_sha, head=head_sha)

    return decide_selection(
        parse_raw_diff_z(diff_raw),
        modes,
        loader,
        mode=mode,
        event_name=event_name,
        base_sha=base_sha,
        head_sha=head_sha,
        merge_sha=merge_sha,
        tree_sha=tree_sha,
    )


def plan_local_diff(
    repo_root: Path,
    base_rev: str,
    target_rev: str = "HEAD",
    *,
    mode: str = "report-only",
) -> SelectionPlan:
    """Replay the shared selector decision locally between ``base_rev`` and ``target_rev``."""

    base_sha = _rev_parse_hex(repo_root, f"{base_rev}^{{commit}}") or ""
    target_sha = _rev_parse_hex(repo_root, f"{target_rev}^{{commit}}") or ""
    tree_sha = _rev_parse_hex(repo_root, f"{target_rev}^{{tree}}") or ""
    base_tree_info = read_git_tree(repo_root, base_sha) if base_sha else None
    tree_info = read_git_tree(repo_root, target_sha) if target_sha else None
    modes, loader = tree_info if tree_info is not None else ({}, lambda _: {})

    if not (
        base_sha
        and target_sha
        and tree_sha
        and base_tree_info is not None
        and tree_info is not None
    ):
        return decide_selection(
            None,
            modes,
            loader,
            mode=mode,
            event_name="local_replay",
            base_sha=base_sha,
            head_sha=target_sha,
            merge_sha=target_sha,
            tree_sha=tree_sha,
            precheck_error="invalid_local_revisions",
        )

    base_modes, _ = base_tree_info
    diff_raw = _git_bytes(
        repo_root,
        ["diff", "--no-renames", "--raw", "-z", base_sha, target_sha],
    )
    return decide_selection(
        None if diff_raw is None else parse_raw_diff_z(diff_raw),
        modes,
        loader,
        mode=mode,
        event_name="local_replay",
        base_sha=base_sha,
        head_sha=target_sha,
        merge_sha=target_sha,
        tree_sha=tree_sha,
        precheck_error="git_diff_failed" if diff_raw is None else None,
        # A registered test or consumer that is newer than the replayed commit does not apply.
        historical_base_modes=base_modes,
    )


def classify_mlx_cache(env: Mapping[str, str]) -> str:
    """Classify MLX CPU kernel cache status from GitHub Actions cache step outputs."""

    raw_hit = env.get("MLX_CPU_CACHE_HIT")
    raw_matched = env.get("MLX_CPU_CACHE_MATCHED_KEY")
    hit = None if raw_hit is None else raw_hit.strip().lower()
    matched = None if raw_matched is None else raw_matched.strip()

    if hit == "true":
        return "exact"
    if matched:
        return "prefix"
    if matched == "" and hit in ("false", ""):
        return "miss"
    if hit == "false":
        return "prefix-or-miss"
    return "unknown"


def collect_runner_summary(env: Mapping[str, str] | None = None) -> RunnerSummary:
    """Collect bounded runner CPU, OS, thread, and cache metadata."""

    env_map = os.environ if env is None else env
    avail_cpus: int | None = None
    if hasattr(os, "sched_getaffinity"):
        with contextlib.suppress(OSError):
            avail_cpus = len(os.sched_getaffinity(0))
    logical_cpus = os.cpu_count()
    if avail_cpus is None:
        avail_cpus = logical_cpus

    return RunnerSummary(
        runner_os=env_map.get("RUNNER_OS", "").strip() or platform.system(),
        runner_arch=env_map.get("RUNNER_ARCH", "").strip() or platform.machine(),
        kernel_release=platform.release(),
        available_cpus=avail_cpus,
        logical_cpus=logical_cpus,
        xdist_workers=env_map.get("XDIST_WORKERS", "").strip() or "4",
        omp_threads=env_map.get("OMP_NUM_THREADS", "").strip() or "unset",
        openblas_threads=env_map.get("OPENBLAS_NUM_THREADS", "").strip() or "unset",
        mlx_cache_status=classify_mlx_cache(env_map),
    )


def format_summary(plan: SelectionPlan, runner: RunnerSummary) -> str:
    """Format one compact Markdown report shared by stdout and ``GITHUB_STEP_SUMMARY``."""

    domains = ", ".join(plan.affected_domains) if plan.affected_domains else "none"
    selected_count = (
        f"{len(plan.selected_tests)} / {plan.total_test_files}"
        if plan.proposed_scope == "narrow"
        else f"{plan.total_test_files} / {plan.total_test_files} (all non-slow)"
    )
    lines = [
        "### Pull-request test selection plan",
        "",
        f"- Mode: `{plan.mode}` (event `{plan.event_name}`)",
        f"- Planned scope: `{plan.proposed_scope}`",
        f"- Target execution scope: `{plan.actual_scope}`",
        f"- Reason: `{plan.reason}`",
        f"- Revisions: base `{plan.base_sha[:12] or 'unknown'}`, "
        f"head `{plan.head_sha[:12] or 'unknown'}`, "
        f"merge `{plan.merge_sha[:12] or 'unknown'}`, "
        f"tree `{plan.tree_sha[:12] or 'unknown'}`",
        f"- Changed files ({len(plan.changed_files)}): domains `{domains}`",
        f"- Candidate test files: `{selected_count}`",
        f"- Runner: `{runner.runner_os}` `{runner.runner_arch}` (`{runner.kernel_release}`), "
        f"available CPUs `{runner.available_cpus}`, logical CPUs `{runner.logical_cpus}`",
        f"- Workers and threads: xdist `{runner.xdist_workers}`, "
        f"`OMP_NUM_THREADS={runner.omp_threads}`, "
        f"`OPENBLAS_NUM_THREADS={runner.openblas_threads}`",
        f"- MLX CPU cache status: `{runner.mlx_cache_status}`",
    ]
    if plan.selected_tests:
        lines.extend(
            [
                "",
                "<details><summary>Candidate test files</summary>",
                "",
                *[f"- `{path}`" for path in plan.selected_tests],
                "",
                "</details>",
            ]
        )
    return "\n".join(lines) + "\n"


def write_ci_outputs(
    plan: SelectionPlan,
    *,
    output_nul: Path | None = None,
    github_output: Path | None = None,
) -> tuple[int, str]:
    """Write an atomic NUL manifest plus count and SHA-256 outputs for pre-launch verification."""

    narrow_ready = (
        plan.mode == "enforce"
        and plan.event_name == "pull_request"
        and plan.actual_scope == "narrow"
        and bool(plan.selected_tests)
        and all(SAFE_TEST_RE.fullmatch(path) for path in plan.selected_tests)
    )
    target_scope = "narrow" if narrow_ready else "broad"
    manifest_count = 0
    manifest_sha256 = ""

    if output_nul is not None:
        tmp_nul = output_nul.with_name(f".{output_nul.name}.{os.getpid()}.tmp")
        with contextlib.suppress(OSError):
            output_nul.unlink()
        with contextlib.suppress(OSError):
            tmp_nul.unlink()
        if narrow_ready:
            payload = "".join(f"{path}\x00" for path in plan.selected_tests).encode("ascii")
            output_nul.parent.mkdir(parents=True, exist_ok=True)
            tmp_nul.write_bytes(payload)
            os.replace(tmp_nul, output_nul)
            manifest_count = len(plan.selected_tests)
            manifest_sha256 = hashlib.sha256(payload).hexdigest()

    if github_output is not None:
        with github_output.open("a", encoding="utf-8") as handle:
            handle.write(f"planned_scope={plan.proposed_scope}\n")
            handle.write(f"target_scope={target_scope}\n")
            handle.write(f"manifest_count={manifest_count}\n")
            handle.write(f"manifest_sha256={manifest_sha256}\n")
    return manifest_count, manifest_sha256


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ci",
        action="store_true",
        help="Evaluate a GitHub Actions event from GITHUB_EVENT_NAME and GITHUB_EVENT_PATH.",
    )
    parser.add_argument("--base", help="Base Git revision for local diff replay.")
    parser.add_argument(
        "--target",
        default="HEAD",
        help="Target Git revision for local diff replay (default: HEAD).",
    )
    parser.add_argument(
        "--mode",
        default=None,
        help="Selection mode: report-only (default), enforce, or broad.",
    )
    parser.add_argument(
        "--output-nul",
        type=Path,
        default=None,
        help="Write NUL-delimited selected test files when actual_scope is narrow.",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root path.",
    )
    args = parser.parse_args(argv)

    if not args.ci and not args.base:
        parser.error("pass --ci for GitHub Actions or --base <rev> for local replay")

    raw_mode = args.mode if args.mode is not None else os.environ.get("CI_TEST_SELECTION_MODE")
    eff_mode = (raw_mode if raw_mode is not None else "report-only").strip() or "report-only"
    gh_out_raw = os.environ.get("GITHUB_OUTPUT", "").strip()
    gh_out = Path(gh_out_raw) if gh_out_raw else None

    try:
        plan = (
            plan_from_ci_env(args.repo, mode=eff_mode)
            if args.ci
            else plan_local_diff(args.repo, args.base, args.target, mode=eff_mode)
        )
        runner = collect_runner_summary()
        report = format_summary(plan, runner)
        write_ci_outputs(plan, output_nul=args.output_nul, github_output=gh_out)
    except Exception as exc:
        if args.output_nul is not None:
            with contextlib.suppress(OSError):
                args.output_nul.unlink()
        if gh_out is not None:
            with contextlib.suppress(OSError), gh_out.open("a", encoding="utf-8") as handle:
                handle.write(
                    "planned_scope=broad\ntarget_scope=broad\nmanifest_count=0\nmanifest_sha256=\n"
                )
        report = (
            "### Pull-request test selection plan\n\n"
            f"- Mode: `{eff_mode}`\n"
            "- Planned scope: `broad`\n"
            "- Target execution scope: `broad`\n"
            f"- Reason: `planner_exception:{type(exc).__name__}`\n"
        )

    sys.stdout.write(report)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if summary_path:
        with contextlib.suppress(OSError), Path(summary_path).open(
            "a", encoding="utf-8"
        ) as handle:
            handle.write(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
