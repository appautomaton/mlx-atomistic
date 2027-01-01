from __future__ import annotations

import ast
import functools
import gzip
import importlib.metadata as metadata
import io
import json
import re
import shlex
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_ENGINE_ROOTS = {
    "cp2k",
    "lammps",
    "libcint",
    "openmm",
    "pyscf",
    "qe",
    "quantum_espresso",
}
FORBIDDEN_ML_FRAMEWORK_ROOTS = {"jax", "torch"}
NETWORK_IMPORT_PREFIXES = (
    "aiohttp",
    "http.client",
    "httpx",
    "requests",
    "socket",
    "urllib.request",
)
FORBIDDEN_REFERENCE_PATH_FRAGMENTS = (
    "vendors/",
    "quantum-espresso/",
    "cp2k/data",
    "scripts/prepare_openmm",
    "results/",
    "results/inputs/",
)
FORBIDDEN_VENDOR_PATH_FRAGMENTS = (
    "vendors/",
    "quantum-espresso/",
    "cp2k/data",
    "lammps/bench",
    "openmm/examples/benchmarks",
)
ALLOWED_VENDOR_POLICY_LITERALS = {
    Path("src/mlx_atomistic/dft/references.py"): {"vendors/ reference-only policy"},
}
ALLOWED_VENDOR_TEST_FILES = {
    Path("tests/test_reference_inputs.py"),
    Path("tests/test_runtime_boundaries.py"),
    Path("tests/test_worktree.py"),
}
ALLOWED_VENDOR_SCRIPTS = {
    Path("scripts/check_dist_contents.py"),
    Path("scripts/materialize_reference_inputs.py"),
    Path("scripts/worktree.py"),
}
FORBIDDEN_UNIGNORED_OUTPUT_ROOTS = (
    "benchmark-output/",
    "pme-profile-output",
    "dhfr-artifacts",
)
IGNORED_GENERATED_OUTPUT_PREFIX = "results/"
REFERENCE_POLICY_TEXT_FILES = {
    Path("src/mlx_atomistic/benchmarks/dhfr.py"),
    Path("src/mlx_atomistic/runtime.py"),
    Path("src/mlx_atomistic/dft/references.py"),
}
BENCHMARK_OUTPUT_POLICY_FILE = Path("src/mlx_atomistic/benchmarks/_paths.py")


def _python_files(root: Path, excluded_parts: set[str] | None = None) -> list[Path]:
    excluded_parts = excluded_parts or set()
    return sorted(
        path
        for path in root.rglob("*.py")
        if ".venv" not in path.parts and not (set(path.parts) & excluded_parts)
    )


@functools.cache
def _syntax_nodes(path: Path) -> tuple[ast.AST, ...]:
    """Keep the imports and constants of a file, the only nodes these tests read."""
    tree = ast.parse(path.read_text(), filename=str(path))
    kinds = (ast.Import, ast.ImportFrom, ast.Constant)
    return tuple(node for node in ast.walk(tree) if isinstance(node, kinds))


@functools.cache
def _import_modules(path: Path) -> frozenset[str]:
    modules: set[str] = set()
    for node in _syntax_nodes(path):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
            modules.update(f"{node.module}.{alias.name}" for alias in node.names)
    return frozenset(modules)


def _import_roots(path: Path) -> set[str]:
    return {module.split(".", maxsplit=1)[0] for module in _import_modules(path)}


@functools.cache
def _string_literals(path: Path) -> tuple[str, ...]:
    return tuple(
        node.value
        for node in _syntax_nodes(path)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    )


def _resolve_dependency_group(groups: dict, name: str, seen: set[str] | None = None) -> set[str]:
    """Flatten a PEP 735 dependency group, resolving ``include-group`` entries."""
    seen = seen if seen is not None else set()
    if name in seen:
        return set()
    seen.add(name)
    resolved: set[str] = set()
    for entry in groups.get(name, []):
        if isinstance(entry, str):
            resolved.add(entry)
        elif isinstance(entry, dict) and "include-group" in entry:
            resolved |= _resolve_dependency_group(groups, entry["include-group"], seen)
    return resolved


def test_core_runtime_does_not_import_reference_engines():
    offenders = {
        path.relative_to(ROOT): sorted(_import_roots(path) & FORBIDDEN_ENGINE_ROOTS)
        for path in _python_files(ROOT / "src/mlx_atomistic")
        if _import_roots(path) & FORBIDDEN_ENGINE_ROOTS
    }

    assert offenders == {}


def test_core_source_does_not_import_external_md_engines():
    source = "\n".join(path.read_text() for path in _python_files(ROOT / "src/mlx_atomistic"))

    assert "import openmm" not in source.lower()
    assert "pdbfixer" not in source.lower()


def test_core_runtime_does_not_import_torch_or_jax():
    offenders = {
        path.relative_to(ROOT): sorted(_import_roots(path) & FORBIDDEN_ML_FRAMEWORK_ROOTS)
        for path in _python_files(ROOT / "src/mlx_atomistic")
        if _import_roots(path) & FORBIDDEN_ML_FRAMEWORK_ROOTS
    }

    assert offenders == {}


def test_bioemu2_notices_file_is_bundled():
    notices = ROOT / "src/mlx_atomistic/BIOEMU2_NOTICES.txt"
    assert notices.is_file()
    text = notices.read_text()
    assert "microsoft/bioemu2" in text
    assert "Boltz" in text
    assert "PyTorch3D" in text


def test_qc_basis_bundle_and_notices_are_bundled_and_clean():
    data_dir = ROOT / "src/mlx_atomistic/qc/data"
    notices = data_dir / "BASIS_NOTICES.txt"
    bundle = data_dir / "basis_bundle.json.gz"
    assert notices.is_file() and notices.stat().st_size > 0
    assert bundle.is_file() and 0 < bundle.stat().st_size <= 100_000

    notices_text = notices.read_text(encoding="utf-8")
    assert "Basis Set Exchange" in notices_text
    assert "BSD-3-Clause" in notices_text
    assert "Redistribution and use in source and binary forms" in notices_text
    bundle_text = gzip.decompress(bundle.read_bytes()).decode("utf-8")
    payload = json.loads(bundle_text)
    assert payload.get("schema") == "mlx_atomistic.qc.basis_bundle.v1"

    for label, content in (
        ("BASIS_NOTICES.txt", notices_text),
        ("basis_bundle.json.gz", bundle_text),
    ):
        lowered = content.lower()
        for forbidden in ("pyscf", "libcint", "torch", "jax", "vendors", "results"):
            assert forbidden not in lowered, f"{forbidden!r} leaked into {label}"


def test_dft_runtime_evidence_and_oracle_never_import_external_or_product_kernels():
    harness_files = [
        ROOT / "src/mlx_atomistic/benchmarks/dft_runtime.py",
        ROOT / "src/mlx_atomistic/benchmarks/dft_runtime_contract.py",
        ROOT / "src/mlx_atomistic/benchmarks/dft_runtime_core.py",
    ]
    oracle = ROOT / "scripts/run_dft_runtime_oracle.py"
    assert all(not (_import_roots(path) & FORBIDDEN_ENGINE_ROOTS) for path in harness_files)
    oracle_imports = _import_modules(oracle)
    assert not (_import_roots(oracle) & FORBIDDEN_ENGINE_ROOTS)
    assert not any(
        module == "mlx_atomistic.dft" or module.startswith("mlx_atomistic.dft.")
        for module in oracle_imports
    )


def test_dft_artifacts_cli_stays_outside_protocol_and_runtime_fingerprint_scopes():
    from mlx_atomistic.benchmarks.dft_runtime_contract import build_source_fingerprints

    sources = build_source_fingerprints(ROOT)
    protocol_paths = {record["path"] for record in sources["protocol_inventory"]}
    runtime_paths = {record["path"] for record in sources["runtime_inventory"]}
    adapter = "src/mlx_atomistic/benchmarks/dft_artifacts.py"
    codec = "src/mlx_atomistic/dft/artifacts.py"

    assert adapter not in protocol_paths
    assert adapter not in runtime_paths
    assert codec not in protocol_paths
    assert codec in runtime_paths


def test_dft_runtime_host_inspection_contains_no_state_changing_power_command():
    from mlx_atomistic.benchmarks.dft_runtime_contract import READ_ONLY_HOST_COMMANDS

    assert READ_ONLY_HOST_COMMANDS
    assert all(
        command[0] in {"pmset", "sw_vers", "system_profiler", "sysctl"}
        for command in READ_ONLY_HOST_COMMANDS
    )
    assert all(
        command[0] != "pmset"
        or command[1:3] in {("-g", "batt"), ("-g", "custom")}
        for command in READ_ONLY_HOST_COMMANDS
    )


def test_installed_package_does_not_hardcode_reference_tree_paths():
    offenders: dict[Path, list[str]] = {}
    for path in _python_files(ROOT / "src/mlx_atomistic"):
        relative = path.relative_to(ROOT)
        if relative in REFERENCE_POLICY_TEXT_FILES:
            continue
        matches = sorted(
            {
                fragment
                for literal in _string_literals(path)
                for fragment in FORBIDDEN_REFERENCE_PATH_FRAGMENTS
                if fragment in literal
            }
        )
        if matches:
            offenders[relative] = matches

    assert offenders == {}


def _json_strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        items: list[str] = []
        for key, item in value.items():
            items.extend(_json_strings(key))
            items.extend(_json_strings(item))
        return items
    if isinstance(value, list):
        items = []
        for item in value:
            items.extend(_json_strings(item))
        return items
    return []


def test_packaged_python_and_json_contain_no_vendors_paths():
    offenders: dict[Path, list[str]] = {}
    pkg_root = ROOT / "src/mlx_atomistic"
    for path in _python_files(pkg_root):
        relative = path.relative_to(ROOT)
        allowed = ALLOWED_VENDOR_POLICY_LITERALS.get(relative, set())
        matches = sorted(
            {
                fragment
                for literal in _string_literals(path)
                if literal not in allowed
                for fragment in FORBIDDEN_VENDOR_PATH_FRAGMENTS
                if fragment in literal
            }
        )
        if matches:
            offenders[relative] = matches
    for path in sorted(pkg_root.rglob("*.json")):
        relative = path.relative_to(ROOT)
        strings = _json_strings(json.loads(path.read_text(encoding="utf-8")))
        matches = sorted(
            {
                fragment
                for literal in strings
                for fragment in FORBIDDEN_VENDOR_PATH_FRAGMENTS
                if fragment in literal
            }
        )
        if matches:
            offenders[relative] = matches

    assert offenders == {}


def test_tests_do_not_hardcode_vendors_data_paths():
    offenders: dict[Path, list[str]] = {}
    for path in _python_files(ROOT / "tests"):
        relative = path.relative_to(ROOT)
        if relative in ALLOWED_VENDOR_TEST_FILES:
            continue
        matches = sorted(
            {
                fragment
                for literal in _string_literals(path)
                for fragment in FORBIDDEN_VENDOR_PATH_FRAGMENTS
                if fragment in literal
            }
        )
        if matches:
            offenders[relative] = matches

    assert offenders == {}


def test_scripts_do_not_hardcode_vendors_data_paths():
    offenders: dict[Path, list[str]] = {}
    for path in _python_files(ROOT / "scripts"):
        relative = path.relative_to(ROOT)
        if relative in ALLOWED_VENDOR_SCRIPTS:
            continue
        matches = sorted(
            {
                fragment
                for literal in _string_literals(path)
                for fragment in FORBIDDEN_VENDOR_PATH_FRAGMENTS
                if fragment in literal
            }
        )
        if matches:
            offenders[relative] = matches

    assert offenders == {}


def test_installed_package_does_not_hardcode_unignored_output_roots():
    offenders: dict[Path, list[str]] = {}
    for path in _python_files(ROOT / "src/mlx_atomistic"):
        if path.relative_to(ROOT) == BENCHMARK_OUTPUT_POLICY_FILE:
            continue
        matches = sorted(
            {
                fragment
                for literal in _string_literals(path)
                for fragment in FORBIDDEN_UNIGNORED_OUTPUT_ROOTS
                if fragment in literal and not literal.startswith(IGNORED_GENERATED_OUTPUT_PREFIX)
            }
        )
        if matches:
            offenders[path.relative_to(ROOT)] = matches

    assert offenders == {}


def test_benchmark_output_policy_stays_under_results():
    from mlx_atomistic.benchmarks._paths import (
        DHFR_ARTIFACT_ROOT,
        DHFR_NPT_CLOSURE_ARTIFACT_DIR,
        LJ_SCALING_OUTPUT_ROOT,
        PME_PROFILE_OUTPUT_ROOT,
        REFERENCE_INPUTS_ROOT,
        SAME_WORKLOAD_OUTPUT_ROOT,
    )

    roots = (
        DHFR_ARTIFACT_ROOT,
        DHFR_NPT_CLOSURE_ARTIFACT_DIR,
        LJ_SCALING_OUTPUT_ROOT,
        PME_PROFILE_OUTPUT_ROOT,
        REFERENCE_INPUTS_ROOT,
        SAME_WORKLOAD_OUTPUT_ROOT,
    )
    assert all(path != Path("results") for path in roots)
    assert all(path.is_relative_to("results") for path in roots)


def test_default_generated_benchmark_paths_are_gitignored():
    paths = [
        "results/pme-profile/pme-profile.json",
        "results/dhfr-artifacts/dhfr-implicit/prepared_system.json",
        "results/dhfr-artifacts/"
        "dhfr-amber20-jac-pme/prepared_system.json",
        "results/same-workload-openmm-comparison/mlx-dhfr-implicit.json",
        "results/same-workload-lj-scaling/summary.json",
    ]
    result = subprocess.run(
        ["git", "check-ignore", *paths],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    ignored = set(result.stdout.splitlines())
    assert ignored == set(paths), result.stdout + result.stderr


def test_core_runtime_does_not_import_prep_layer():
    offenders: dict[Path, list[str]] = {}

    for path in _python_files(ROOT / "src/mlx_atomistic", excluded_parts={"benchmarks", "prep"}):
        imports = sorted(
            module
            for module in _import_modules(path)
            if module == "mlx_atomistic.prep" or module.startswith("mlx_atomistic.prep.")
        )
        if imports:
            offenders[path.relative_to(ROOT)] = imports

    assert offenders == {}


def test_importing_core_package_does_not_load_prep_layer():
    code = """
import sys
import mlx_atomistic

loaded = sorted(
    name for name in sys.modules
    if name == "mlx_atomistic.prep"
    or name.startswith("mlx_atomistic.prep.")
)
assert loaded == [], loaded
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_molecule_import_survives_a_fault_in_the_protein_pipeline(tmp_path):
    (tmp_path / "h2.xyz").write_text("2\nhydrogen\nH 0 0 0\nH 0 0 0.74\n")
    (tmp_path / "h2.sdf").write_text(
        "hydrogen\n\n\n  2  1  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 H   0  0\n"
        "    0.0000    0.0000    0.7400 H   0  0\n"
        "  1  2  1  0\nM  END\n"
    )
    code = """
import sys


class Fault:
    def find_spec(self, name, path=None, target=None):
        if name == "mlx_atomistic._bioemu2_features":
            raise RuntimeError("injected fault")


fault = Fault()
sys.meta_path.insert(0, fault)

from mlx_atomistic import prep
from mlx_atomistic.prep import builder, prepare_molecule_from_file

for name in ("h2.xyz", "h2.sdf"):
    molecule = prepare_molecule_from_file(f"{sys.argv[1]}/{name}")
    assert molecule.symbols == ("H", "H")
    assert molecule.positions[1].tolist() == [0.0, 0.0, 0.74]

# A request that needs the pipeline reports the cause, and it works once the fault is gone.
for module in (prep, builder):
    try:
        module.prepare_pdb
    except RuntimeError as error:
        assert str(error) == "injected fault"
    else:
        raise AssertionError("the fault did not reach the request")
sys.meta_path.remove(fault)
assert prep.prepare_pdb is builder.prepare_pdb
assert all(hasattr(builder, name) for name in builder.__all__)
assert not hasattr(builder, "prepare_everything")
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_reading_a_molfile_record_loads_no_solver_model_or_chemistry_package():
    code = """
import sys
from mlx_atomistic.prep import read_molfile_record

counts = "  1  0  0  0  0  0  0  0  0  0999 V2000"
atom = "    0.0000    0.0000    0.0000 He  0  0"
record = read_molfile_record("\\n".join(["helium", "", "", counts, atom, "M  END"]))
assert record.comparison_key()
unwanted = (
    "mlx_atomistic.qc", "mlx_atomistic.dft", "mlx_atomistic.mlip", "mlx_atomistic.pet",
    "mlx_atomistic.tensornet2", "mlx_atomistic._bioemu2", "rdkit", "gemmi",
)
loaded = [name for name in sys.modules if name.startswith(unwanted)]
assert loaded == [], loaded
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_legacy_prep_import_is_removed():
    code = """
import importlib.util

legacy_name = "atomistic" + "_prep"
assert importlib.util.find_spec(legacy_name) is None
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_prep_canonical_import_works():
    import mlx_atomistic.prep
    from mlx_atomistic.prep.runner import run_mlx as canonical_run_mlx

    assert "run_mlx" in mlx_atomistic.prep.__all__
    assert canonical_run_mlx is not None


def test_external_engine_imports_stay_in_documented_reference_scripts():
    allowed = {
        Path("scripts/benchmark_lammps_opencl.py"),
        Path("scripts/benchmark_m5max_reference.py"),
        Path("scripts/benchmark_openmm_dhfr.py"),
        Path("scripts/benchmark_openmm_opencl.py"),
        Path("scripts/calibrate_openmm_dhfr_npt.py"),
        Path("scripts/generate_openmm_golden_reference.py"),
        Path("scripts/generate_pyscf_mol_dft_reference.py"),
        Path("scripts/generate_pyscf_silicon_reference.py"),
        Path("scripts/generate_qc_basis_bundle.py"),
        Path("scripts/openmm_mlx_parity.py"),
        Path("scripts/prepare_mvenus_q0_reference.py"),
        Path("scripts/prepare_openmm_dhfr_implicit.py"),
        Path("scripts/run_charged_pme_parity.py"),
        Path("scripts/run_openmm_mlx_npt_parity.py"),
        Path("scripts/run_openmm_gpcrmd_preview.py"),
        Path("scripts/run_openmm_gpcrmd_charmm_md.py"),
        Path("scripts/run_gpcrmd_pme_parity.py"),
    }
    scanned_roots = [ROOT / "src", ROOT / "scripts", ROOT / "tests"]
    offenders: dict[Path, list[str]] = {}
    observed: set[Path] = set()

    for root in scanned_roots:
        for path in _python_files(root):
            relative = path.relative_to(ROOT)
            imports = _import_roots(path) & FORBIDDEN_ENGINE_ROOTS
            if not imports:
                continue
            observed.add(relative)
            if relative not in allowed:
                offenders[relative] = sorted(imports)

    assert offenders == {}
    assert observed == allowed


def test_pwscf_execution_stays_in_the_reference_runner():
    allowed = {Path("scripts/run_qe_silicon_reference.py")}
    observed = {
        path.relative_to(ROOT)
        for root in (ROOT / "src", ROOT / "scripts")
        for path in _python_files(root)
        if any(
            "pw.x" in literal or "PWscf executable" in literal for literal in _string_literals(path)
        )
    }

    assert observed == allowed


def test_external_acquisition_network_code_stays_in_documented_script():
    allowed = {
        Path("scripts/acquire_gpcrmd_fixture.py"),
        Path("scripts/materialize_reference_inputs.py"),
    }
    offenders: dict[Path, list[str]] = {}
    observed: set[Path] = set()

    for root in [ROOT / "src", ROOT / "scripts"]:
        for path in _python_files(root):
            relative = path.relative_to(ROOT)
            imports = sorted(
                module
                for module in _import_modules(path)
                if module.startswith(NETWORK_IMPORT_PREFIXES)
            )
            if not imports:
                continue
            observed.add(relative)
            if relative not in allowed:
                offenders[relative] = imports

    assert offenders == {}
    assert observed == allowed


def test_engine_dependencies_are_not_core_runtime_dependencies():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    groups = data["dependency-groups"]
    core_dependencies = set(data["project"]["dependencies"])
    scripts = data["project"]["scripts"]
    uv_cfg = data["tool"]["uv"]

    assert uv_cfg["default-groups"] == ["test"]
    assert "no-binary-package" not in uv_cfg
    assert "config-settings-package" not in uv_cfg

    forbidden_prefixes = ("openmm", "lammps", "libcint", "pyscf", "mpich")
    all_group_deps: set[str] = set()
    for group_name in groups:
        all_group_deps.update(_resolve_dependency_group(groups, group_name))

    for dep in core_dependencies | all_group_deps:
        normalized = dep.lower().strip()
        assert not normalized.startswith(forbidden_prefixes), (
            f"External reference engine {dep!r} must live outside pyproject.toml"
        )

    assert "reference" not in groups
    assert "dev" not in groups
    legacy_command = "atomistic" + "-prep"
    assert legacy_command not in scripts
    assert legacy_command not in {
        entry_point.name for entry_point in metadata.entry_points(group="console_scripts")
    }


@functools.cache
def _complete_wheel_members() -> tuple[str, ...]:
    source = ROOT / "src"
    members = {
        rel.as_posix()
        for file in (source / "mlx_atomistic").rglob("*")
        if file.is_file()
        and (rel := file.relative_to(source))
        and "__pycache__" not in rel.parts
        and not any(part.startswith(".") for part in rel.parts)
        and file.suffix not in {".pyc", ".pyo"}
    }
    members.update(
        f"mlx_atomistic-0.0.1.dist-info/{name}"
        for name in ("METADATA", "WHEEL", "entry_points.txt", "licenses/LICENSE")
    )
    return tuple(sorted(members))


def _write_complete_wheel(path: Path, *, omit: str | None = None) -> None:
    """Assemble a wheel in RAM with an empty member for each package file, except ``omit``."""
    members = _complete_wheel_members()
    if omit is not None and omit not in members:
        msg = f"cannot omit absent wheel member: {omit}"
        raise KeyError(msg)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for member in members:
            if member != omit:
                archive.writestr(member, "")
    path.write_bytes(buf.getvalue())


def _check_dist_in_process(
    archive_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, str, str]:
    """Run ``scripts/check_dist_contents.py`` in-process and capture stdout and stderr."""
    from scripts import check_dist_contents

    capsys.readouterr()
    returncode = check_dist_contents.main([str(archive_path)])
    captured = capsys.readouterr()
    return returncode, captured.out, captured.err


@pytest.mark.parametrize(
    "missing",
    [
        "mlx_atomistic/prep/runner.py",
        "mlx_atomistic/benchmarks/data/md_suite_cases.json",
        "mlx_atomistic/BIOEMU2_NOTICES.txt",
    ],
)
def test_dist_content_checker_requires_every_package_file(tmp_path, capsys, missing):
    archive_path = tmp_path / "incomplete.whl"
    _write_complete_wheel(archive_path, omit=missing)

    returncode, _, stderr = _check_dist_in_process(archive_path, capsys)

    assert returncode == 1
    assert stderr.splitlines()[1:] == [
        f"- incomplete.whl: missing required wheel member {missing}"
    ]


def test_dist_content_checker_rejects_monorepo_surfaces(tmp_path, capsys):
    safe_archive = tmp_path / "safe.whl"
    unsafe_archive = tmp_path / "unsafe.whl"
    _write_complete_wheel(safe_archive)
    unsafe_buf = io.BytesIO()
    with zipfile.ZipFile(unsafe_buf, "w") as archive:
        archive.writestr("mlx_atomistic/__pycache__/stale.pyc", "")
        archive.writestr("vendors/reference.py", "")
    unsafe_archive.write_bytes(unsafe_buf.getvalue())

    safe = subprocess.run(
        [sys.executable, "scripts/check_dist_contents.py", str(safe_archive)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    unsafe_rc, _, unsafe_stderr = _check_dist_in_process(unsafe_archive, capsys)

    assert safe.returncode == 0, safe.stdout + safe.stderr
    assert "checked 1 distribution archive(s)" in safe.stdout
    assert unsafe_rc == 1
    assert "__pycache__" in unsafe_stderr
    assert "vendors" in unsafe_stderr


def test_dist_content_checker_rejects_documented_forbidden_surfaces(tmp_path, capsys):
    archive_path = tmp_path / "unsafe.tar.gz"
    forbidden_members = [
        "mlx_atomistic-0.0.1/.github/workflow.yml",
        "mlx_atomistic-0.0.1/.coverage",
        "mlx_atomistic-0.0.1/.DS_Store",
        "mlx_atomistic-0.0.1/.venv/bin/python",
        "mlx_atomistic-0.0.1/artifacts/report.json",
        "mlx_atomistic-0.0.1/docs/index.md",
        "mlx_atomistic-0.0.1/outputs/run.json",
        "mlx_atomistic-0.0.1/scratch/work.txt",
        "mlx_atomistic-0.0.1/tests/test_release.py",
        "mlx_atomistic-0.0.1/tmp/cache.txt",
        "mlx_atomistic-0.0.1/scripts/helper.py",
        "mlx_atomistic-0.0.1/AGENTS.md",
        "mlx_atomistic-0.0.1/CLAUDE.md",
        "mlx_atomistic-0.0.1/uv.lock",
    ]

    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:gz") as archive:
        for member in forbidden_members:
            info = tarfile.TarInfo(member)
            info.size = 0
            archive.addfile(info, io.BytesIO())
    archive_path.write_bytes(tar_buf.getvalue())

    returncode, _, stderr = _check_dist_in_process(archive_path, capsys)

    assert returncode == 1
    for expected in [
        ".github",
        ".coverage",
        ".DS_Store",
        ".venv",
        "artifacts",
        "docs",
        "outputs",
        "scratch",
        "tests",
        "tmp",
        "scripts",
        "AGENTS.md",
        "CLAUDE.md",
        "uv.lock",
    ]:
        assert expected in stderr


def test_dist_content_checker_requires_release_metadata(tmp_path, capsys):
    archive_path = tmp_path / "missing-metadata.whl"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("mlx_atomistic/__init__.py", "")
        archive.writestr("mlx_atomistic-0.0.1.dist-info/METADATA", "")
    archive_path.write_bytes(buf.getvalue())

    returncode, _, stderr = _check_dist_in_process(archive_path, capsys)

    assert returncode == 1
    assert "missing required wheel member mlx_atomistic/py.typed" in stderr
    assert "missing required dist-info file WHEEL" in stderr
    assert "missing required dist-info file entry_points.txt" in stderr
    assert "missing required dist-info file LICENSE" in stderr


def test_dist_content_checker_requires_package_code(tmp_path, capsys):
    archive_path = tmp_path / "metadata-only.whl"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("mlx_atomistic/py.typed", "")
        archive.writestr("mlx_atomistic-0.0.1.dist-info/METADATA", "")
        archive.writestr("mlx_atomistic-0.0.1.dist-info/WHEEL", "")
        archive.writestr("mlx_atomistic-0.0.1.dist-info/entry_points.txt", "")
        archive.writestr("mlx_atomistic-0.0.1.dist-info/licenses/LICENSE", "")
    archive_path.write_bytes(buf.getvalue())

    returncode, _, stderr = _check_dist_in_process(archive_path, capsys)

    assert returncode == 1
    assert "missing required wheel member mlx_atomistic/__init__.py" in stderr


def test_runtime_boundary_docs_label_reference_surfaces():
    runtime_doc = (ROOT / "docs/runtime-boundaries.md").read_text()
    notebook_doc = (ROOT / "notebooks/README.md").read_text()
    ligand_doc = (ROOT / "notebooks/ligand-receptor-motion/README.md").read_text()
    gitignore = (ROOT / ".gitignore").read_text()

    assert "primary trajectory generator" in runtime_doc
    assert "OpenMM is a reference and preview engine" in runtime_doc
    assert "LAMMPS is a reference engine" in runtime_doc
    assert "`vendors/` contains local reference source trees only" in runtime_doc
    assert "openmm-reference" in notebook_doc
    assert "openmm-reference" in ligand_doc
    assert "not production runtime output" in ligand_doc
    assert "generated MLX and OpenMM reference outputs are ignored" in gitignore


def _workflow_jobs(name: str) -> dict[str, dict[str, str]]:
    """Return the steps of each job in a workflow as ``{job: {step name: step text}}``.

    The test group has no YAML parser, so this reads the block layout of the two workflow
    files: jobs at two spaces and named steps at six. Any other layout fails here. The text
    before the first step has the key ``""``. Comment lines are left out.
    """
    text = (ROOT / ".github/workflows" / name).read_text()
    lines = [line for line in text.splitlines() if line.strip() and line.strip()[0] != "#"]
    jobs: dict[str, dict[str, str]] = {}
    for line in lines[lines.index("jobs:") + 1 :]:
        indent = len(line) - len(line.lstrip())
        if indent <= 2:
            job = re.fullmatch(r"  ([\w-]+):", line)
            assert job and job[1] not in jobs, f"{name}: unexpected job line {line!r}"
            steps = jobs[job[1]] = {"": ""}
            step = ""
        elif indent == 6 and line.startswith("      - "):
            start = re.fullmatch(r"      - name: (.+)", line)
            assert start and start[1] not in steps, f"{name}: unexpected step line {line!r}"
            step = start[1]
            steps[step] = ""
        else:
            steps[step] += line + "\n"
    return jobs


def _run_commands(job: dict[str, str]) -> list[str]:
    """Return every shell line that a job runs, in order."""
    commands: list[str] = []
    for step in job.values():
        lines = step.splitlines()
        for index, line in enumerate(lines):
            if not (run := re.fullmatch(r"        run: (.+)", line)):
                continue
            if run[1] != "|":
                assert run[1][0] not in "|>", f"unsupported block style: {line!r}"
                commands.append(run[1])
                continue
            for block_line in lines[index + 1 :]:
                if not block_line.startswith(" " * 10):
                    break
                commands.append(block_line.strip())
    return commands


def _pytest_command(job: dict[str, str]) -> tuple[str, list[str]]:
    """Return the only pytest command of a job and its pytest options."""
    (command,) = [line for line in _run_commands(job) if "pytest" in line]
    launcher, options = command.split(" python -m pytest ")
    assert launcher == "uv run --locked --no-default-groups --extra prep --group test"
    return command, shlex.split(options)


PARALLEL_FAST_OPTIONS = ["-m", "not slow", "-n", "4", "--dist", "loadfile", "-rs"]


def test_testing_documentation_matches_linux_cpu_ci_and_opt_in_tiers():
    testing_doc = (ROOT / "docs/testing.md").read_text()
    release_doc = (ROOT / "docs/release.md").read_text()
    agents_doc = (ROOT / "AGENTS.md").read_text()
    ci = _workflow_jobs("ci.yml")
    release = _workflow_jobs("workflow.yml")
    assert set(ci) == {"fast", "compatibility"}
    assert set(release) == {"build", "pypi-publish"}
    fast, full, build = ci["fast"], ci["compatibility"], release["build"]

    # Each lane runs these options, and the documented local commands match them.
    fast_command, options = _pytest_command(fast)
    assert options == [*PARALLEL_FAST_OPTIONS, "--durations=25", "${args[@]+${args[@]}}"]
    local_fast_command = fast_command.removesuffix(' ${args[@]+"${args[@]}"}')
    assert local_fast_command in testing_doc
    full_command, options = _pytest_command(full)
    assert options == ["-rs", "--durations=25"]
    assert full_command in testing_doc
    release_command, options = _pytest_command(build)
    assert options == PARALLEL_FAST_OPTIONS
    assert release_command in release_doc.splitlines()
    for name in ("ci.yml", "workflow.yml"):
        workflow = (ROOT / ".github/workflows" / name).read_text()
        assert not re.search(r"--run-(?:reference|data|gpu|perf)|PYTEST_ADDOPTS", workflow)

    for job in (fast, full, build):
        assert re.search(r"^    runs-on: ubuntu-24\.04(?: |$)", job[""], re.MULTILINE)
    assert "MLX_CPU_CACHE_DIR: ${{ runner.temp }}/mlx-cpu-cache\n" in "".join(fast.values())
    assert "path: ${{ runner.temp }}/mlx-cpu-cache\n" in fast["Cache MLX CPU kernels"]
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        assert f'{variable}: "1"' in fast["CPU test suite (not slow)"]
        assert f'{variable}: "1"' in build["CPU test suite (not slow)"]
        assert f"{variable}=1" in testing_doc
    assert "MLX_CPU_CACHE_DIR" in testing_doc
    assert "ubuntu-24.04" in testing_doc
    assert "--run-reference" in testing_doc
    assert "--run-data" in testing_doc
    assert "--run-perf" in testing_doc
    metal = _workflow_jobs("metal.yml")["metal"]
    assert "runs-on: xcode-27" in metal[""] and "xcode-27" in testing_doc
    assert any("python -m scripts.ci_smoke metal" in command for command in _run_commands(metal))
    assert "`reference`, `data`, `gpu`, `perf`" in agents_doc
    check = "uv run --locked --isolated --only-group docs python -B scripts/check_docs.py"
    for job in (fast, build):
        commands = _run_commands(job)
        assert check in commands
        assert not any(re.search(r"\b(npm|npx|pnpm|yarn|astro)\b", cmd) for cmd in commands)
    assert check in testing_doc and check in release_doc
    assert "docs/testing.md#documentation-sources" in agents_doc


def test_pull_request_test_selector_workflow_and_consumer_boundaries():
    from scripts import select_ci_tests

    testing_doc = (ROOT / "docs/testing.md").read_text()
    fast = _workflow_jobs("ci.yml")["fast"]
    step_names = list(fast)

    assert 'CI_TEST_SELECTION_MODE: "enforce"\n' in fast[""]
    assert "fetch-depth: 2\n" in fast["Check out repository"]
    assert "id: mlx-cache\n" in fast["Cache MLX CPU kernels"]
    assert "uses: actions/cache/restore@v6\n" in fast["Cache MLX CPU kernels"]
    planner_step = fast["Plan pull-request test selection"]
    assert "id: test-plan\n" in planner_step
    assert "continue-on-error: true\n" in planner_step
    assert (
        "run: uv run --no-project --python 3.13.12 python scripts/select_ci_tests.py --ci "
        '--output-nul "${{ runner.temp }}/ci-selected-tests.nul"\n' in planner_step
    )
    assert "GITHUB_EVENT_NAME: ${{ github.event_name }}\n" in planner_step
    assert "GITHUB_EVENT_PATH: ${{ github.event_path }}\n" in planner_step
    assert "MLX_CPU_CACHE_HIT: ${{ steps.mlx-cache.outputs.cache-hit }}\n" in planner_step
    assert (
        "MLX_CPU_CACHE_MATCHED_KEY: ${{ steps.mlx-cache.outputs.cache-matched-key }}\n"
        in planner_step
    )
    save_step = fast["Save MLX CPU kernels"]
    assert "id: cpu-tests\n" in fast["CPU test suite (not slow)"]
    assert "uses: actions/cache/save@v6\n" in save_step
    assert (
        "if: steps.mlx-cache.outputs.cache-hit != 'true' && "
        "steps.cpu-tests.outputs.executed_scope == 'broad'\n" in save_step
    )
    assert (
        step_names.index("Cache MLX CPU kernels")
        < step_names.index("Plan pull-request test selection")
        < step_names.index("CPU test suite (not slow)")
        < step_names.index("Save MLX CPU kernels")
    )
    assert "scripts/select_ci_tests.py --base main --target HEAD" in testing_doc
    assert 'CI_TEST_SELECTION_MODE: "enforce"' in testing_doc
    assert '"report-only"' in testing_doc

    tracked = select_ci_tests.read_worktree_tracked(ROOT)
    assert tracked is not None
    modes, loader = tracked
    qc_change = (
        select_ci_tests.ChangedRecord("100644", "100644", "M", "src/mlx_atomistic/qc/mol_xc.py"),
    )
    plan = select_ci_tests.decide_selection(qc_change, modes, loader)
    assert plan.mode == "report-only"
    assert plan.proposed_scope == "narrow", plan.reason
    assert plan.actual_scope == "broad"
    assert plan.consumer_drift == ()
    assert "tests/test_runtime_boundaries.py" in plan.selected_tests

    qc_enforced = select_ci_tests.decide_selection(
        qc_change, modes, loader, mode="enforce", event_name="pull_request"
    )
    assert qc_enforced.actual_scope == "narrow"
    assert "tests/test_runtime_boundaries.py" in qc_enforced.selected_tests

    dft_change = (
        select_ci_tests.ChangedRecord(
            "100644",
            "100644",
            "M",
            "src/mlx_atomistic/dft/periodic_scf.py",
        ),
    )
    dft_plan = select_ci_tests.decide_selection(
        dft_change, modes, loader, mode="enforce", event_name="pull_request"
    )
    assert dft_plan.proposed_scope == "narrow", dft_plan.reason
    assert dft_plan.actual_scope == "narrow"
    assert dft_plan.consumer_drift == ()
    assert "tests/test_runtime_boundaries.py" in dft_plan.selected_tests

    crossing_plan = select_ci_tests.decide_selection(
        qc_change + dft_change, modes, loader, mode="enforce", event_name="pull_request"
    )
    assert crossing_plan.proposed_scope == "broad"
    assert crossing_plan.actual_scope == "broad"


def test_pull_request_and_release_jobs_run_the_same_package_checks():
    testing_doc = (ROOT / "docs/testing.md").read_text()
    package_steps = (
        "uv build",
        "twine check",
        "check_dist_contents.py",
        "check_installed_wheel.py",
    )
    fast, build = (
        [line for line in _run_commands(job) if any(part in line for part in package_steps)]
        for job in (_workflow_jobs("ci.yml")["fast"], _workflow_jobs("workflow.yml")["build"])
    )

    assert fast == build
    assert len(fast) == len(package_steps)
    for command, part in zip(fast, package_steps, strict=True):
        assert part in command
        assert command in testing_doc
    # uv adds the checkout's .venv to the import path unless --isolated is given.
    assert " --isolated " in fast[-1]


def test_scheduled_checks_cannot_select_the_full_suite():
    job = _workflow_jobs("ci.yml")["compatibility"]
    commands = _run_commands(job)
    upgrade = next(i for i, line in enumerate(commands) if line.startswith("uv lock --upgrade"))
    install = next(i for i, line in enumerate(commands) if line.startswith("uv sync"))
    assert upgrade < install
    assert all("--locked" in line for line in commands[install:] if line.startswith("uv "))
    assert "python -m scripts.ci_smoke cpu" in job["Verify numerical compatibility"]
    fallback = job["Diagnose a failure with the committed numerical dependencies"]
    assert "failure() && steps.numerical.outcome == 'failure'" in fallback
    assert fallback.index("git show HEAD:uv.lock") < fallback.index("python -m scripts.ci_smoke cpu")
    full = job["Full CPU suite"]
    assert "if: github.event_name == 'workflow_dispatch' && inputs.scope == 'full'" in full
    assert "python -m pytest" in full


def test_release_job_restores_no_cache():
    build = _workflow_jobs("workflow.yml")["build"]

    assert "actions/cache" not in "".join(build.values())
    assert "enable-cache: false" in build["Install uv"]


def test_importing_package_stays_lazy_and_caches_resolved_exports():
    code = """
import sys
import mlx_atomistic

eager_forbidden = [
    "mlx_atomistic.md",
    "mlx_atomistic.metal_kernels",
    "mlx_atomistic.dft",
    "mlx_atomistic.qc",
    "mlx_atomistic.forcefields",
]
loaded_before = [name for name in eager_forbidden if name in sys.modules]
assert loaded_before == [], loaded_before
assert isinstance(mlx_atomistic.__version__, str) and mlx_atomistic.__version__

assert "simulate_nvt" not in mlx_atomistic.__dict__
simulate_nvt = mlx_atomistic.simulate_nvt
assert "mlx_atomistic.md" in sys.modules
assert "mlx_atomistic.dft" not in sys.modules
assert mlx_atomistic.__dict__["simulate_nvt"] is simulate_nvt
assert mlx_atomistic.simulate_nvt is simulate_nvt

assert "PeriodicSCFConfig" not in mlx_atomistic.__dict__
periodic_scf_config = mlx_atomistic.PeriodicSCFConfig
assert "mlx_atomistic.dft" in sys.modules
assert mlx_atomistic.__dict__["PeriodicSCFConfig"] is periodic_scf_config
assert mlx_atomistic.PeriodicSCFConfig is periodic_scf_config

assert "run_rhf" not in mlx_atomistic.__dict__
assert "mlx_atomistic.qc" not in sys.modules
run_rhf = mlx_atomistic.run_rhf
assert "mlx_atomistic.qc" in sys.modules
assert mlx_atomistic.__dict__["run_rhf"] is run_rhf
assert mlx_atomistic.run_rhf is run_rhf

# Guard against submodule import shadowing an identically named DFT export.
from mlx_atomistic.dft import PERIODIC_DENSITY_VOLUME_SCHEMA, periodic_density_volume

assert isinstance(PERIODIC_DENSITY_VOLUME_SCHEMA, str)
assert callable(periodic_density_volume)
assert callable(mlx_atomistic.dft.periodic_density_volume)

for module in (mlx_atomistic, mlx_atomistic.dft, mlx_atomistic.qc):
    try:
        getattr(module, "_nonexistent_lazy_symbol_check")
    except AttributeError:
        pass
    else:
        raise AssertionError(f"{module.__name__} failed to raise AttributeError")
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_all_public_exports_resolve_and_match_dir():
    import mlx_atomistic
    import mlx_atomistic.dft
    import mlx_atomistic.qc

    expected_new_dft = {
        "GammaCenteredGrid",
        "PeriodicCollinearSpinConfig",
        "PeriodicDensityVolume",
        "PeriodicFermiDiracSmearing",
        "PeriodicPhononConfig",
        "PeriodicUPFNonlocalOperator",
        "ProductionSpinPBEExchangeCorrelation",
        "assemble_periodic_phonons",
        "compare_periodic_convergence",
        "evaluate_periodic_phonon_sample",
        "periodic_analytic_stress",
        "periodic_density_of_states",
        "periodic_ewald_stress",
        "plan_periodic_phonon_displacements",
        "reduce_kpoint_mesh_by_symmetry",
        "run_periodic_band_structure",
        "unfold_periodic_band_structure",
    }
    expected_new_md = {
        "LangevinThermostat",
        "LennardJonesPotential",
        "MonteCarloBarostat",
        "NeighborListManager",
        "NoseHooverThermostat",
        "SimulationConfig",
        "simulate_npt",
        "simulate_nve",
        "simulate_nvt",
    }

    expected_new_qc = {
        "BasisSet",
        "BasisShell",
        "MolecularSystem",
        "QCForceTerm",
        "RHFConfig",
        "RHFGradientResult",
        "RHFResult",
        "RICCSDConfig",
        "RICCSDResult",
        "RIIntegrals",
        "RIMP2Config",
        "RIMP2GradientConfig",
        "RIMP2GradientResult",
        "RIMP2Result",
        "RIUMP2Config",
        "RIUMP2Result",
        "UHFConfig",
        "UHFResult",
        "available_basis_sets",
        "build_ri_b_tensor",
        "build_ri_integrals",
        "compute_eri_2c",
        "compute_eri_3c",
        "compute_kinetic",
        "compute_nuclear_attraction",
        "compute_overlap",
        "compute_riccsd_triples",
        "default_aux_basis",
        "load_basis",
        "run_rhf",
        "run_rhf_gradient",
        "run_riccsd",
        "run_rimp2",
        "run_rimp2_gradient",
        "run_riump2",
        "run_uhf",
    }

    root_all = set(mlx_atomistic.__all__)
    dft_all = set(mlx_atomistic.dft.__all__)
    qc_all = set(mlx_atomistic.qc.__all__)
    assert expected_new_dft.issubset(dft_all)
    assert expected_new_dft.issubset(root_all)
    assert expected_new_qc.issubset(qc_all)
    assert expected_new_qc.issubset(root_all)
    assert expected_new_md.issubset(root_all)
    assert root_all == set(mlx_atomistic._EXPORTS) | {"__version__"}
    assert dft_all == set(mlx_atomistic.dft._EXPORTS)
    assert qc_all == set(mlx_atomistic.qc._EXPORTS)

    root_dir = set(dir(mlx_atomistic))
    dft_dir = set(dir(mlx_atomistic.dft))
    qc_dir = set(dir(mlx_atomistic.qc))
    assert root_all.issubset(root_dir)
    assert dft_all.issubset(dft_dir)
    assert qc_all.issubset(qc_dir)

    for name in mlx_atomistic.__all__:
        assert getattr(mlx_atomistic, name) is not None
    for name in mlx_atomistic.dft.__all__:
        assert getattr(mlx_atomistic.dft, name) is not None
    for name in mlx_atomistic.qc.__all__:
        assert getattr(mlx_atomistic.qc, name) is not None
    assert callable(mlx_atomistic.dft.periodic_density_volume)

