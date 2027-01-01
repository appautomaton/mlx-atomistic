"""Unit, synthetic Git record, and history replay tests for scripts/select_ci_tests.py."""

from __future__ import annotations

import fnmatch
import json
import subprocess
import sys
from pathlib import Path, PurePosixPath

import pytest

from scripts import select_ci_tests as sel

ROOT = Path(__file__).resolve().parents[1]
ZERO_SHA = "0" * 40
ONE_SHA = "1" * 40
TWO_SHA = "2" * 40


def _raw_diff(entries: list[tuple[str, str, str, str]]) -> bytes:
    chunks: list[bytes] = []
    for old_mode, new_mode, status, path in entries:
        old_sha = ZERO_SHA if old_mode == "000000" else ONE_SHA
        new_sha = ZERO_SHA if new_mode == "000000" else TWO_SHA
        meta = f":{old_mode} {new_mode} {old_sha} {new_sha} {status}".encode("ascii")
        chunks.extend((meta, path.encode("utf-8")))
    return b"\x00".join(chunks) + (b"\x00" if chunks else b"")


@pytest.fixture(scope="module")
def repo_tracked():
    tracked = sel.read_worktree_tracked(ROOT)
    assert tracked is not None
    return tracked


@pytest.fixture(scope="module")
def root_init_bytes() -> bytes:
    return (ROOT / "src/mlx_atomistic/__init__.py").read_bytes()


def _synthetic_tracked(
    rule: sel.DomainRule,
    init_bytes: bytes,
    extra_tests: tuple[str, ...] = (),
):
    paths = (
        sel.ROOT_INIT,
        *rule.allowlisted_modules,
        *rule.required_crossing_tests,
        *rule.reviewed_app_consumers,
        *extra_tests,
    )
    modes = {path: "100644" for path in paths}

    def _loader(req_paths):
        out: dict[str, bytes] = {}
        for path in dict.fromkeys(req_paths):
            if path == "src/mlx_atomistic/__init__.py":
                out[path] = init_bytes
            elif path in modes:
                out[path] = b"VALUE = 1\n"
        return out

    return modes, _loader


_TRANSPORT = ("src/mlx_atomistic/displacement.py", "src/mlx_atomistic/_species_transport.py")
_TRANSPORT_TESTS = {
    "tests/test_collective_conductivity.py",
    "tests/test_displacement.py",
    "tests/test_molecular_displacements.py",
    "tests/test_species_transport.py",
}
_TRANSPORT_SELECTION = _TRANSPORT_TESTS | {
    "tests/test_ci_test_selection.py",
    "tests/test_runtime_boundaries.py",
    "tests/test_site_docs.py",
    "tests/test_worker_origin.py",
}


def _edit(path: str) -> sel.ChangedRecord:
    return sel.ChangedRecord("100644", "100644", "M", path)


def test_transport_selection_covers_all_readers_in_the_checkout(repo_tracked) -> None:
    modes, loader = repo_tracked
    plan = sel.decide_selection(tuple(map(_edit, _TRANSPORT)), modes, loader, mode="enforce")
    assert plan.actual_scope == "narrow", plan.reason
    assert plan.reason == "eligible_transport_allowlist"
    assert plan.selected_tests == tuple(sorted(_TRANSPORT_SELECTION))


def test_transport_edits_require_the_complete_set_and_one_domain(root_init_bytes) -> None:
    modes, loader = _synthetic_tracked(sel.TRANSPORT_DOMAIN_RULE, root_init_bytes)
    for path in (*_TRANSPORT, *_TRANSPORT_TESTS):
        plan = sel.decide_selection((_edit(path),), modes, loader)
        assert plan.proposed_scope == "narrow" and plan.actual_scope == "broad"
        assert set(plan.selected_tests) == _TRANSPORT_SELECTION

    edits = (_edit(_TRANSPORT[0]),)
    for event in ("push", "schedule", "workflow_dispatch", "local_replay"):
        plan = sel.decide_selection(edits, modes, loader, mode="enforce", event_name=event)
        assert plan.actual_scope == "broad"
    added_test = sel.ChangedRecord("000000", "100644", "A", "tests/test_molecular_displacements.py")
    assert sel.decide_selection((*edits, added_test), modes, loader).proposed_scope == "narrow"
    for path in (*_TRANSPORT, *_TRANSPORT_SELECTION, sel.ROOT_INIT):
        missing = modes.copy()
        del missing[path]
        for tree in (missing, {**modes, path: "120000"}):
            assert sel.decide_selection(edits, tree, loader).proposed_scope == "broad", path
    for path in (
        "src/mlx_atomistic/qc/mol_xc.py",
        "src/mlx_atomistic/dft/periodic_scf.py",
        "src/mlx_atomistic/harmonic_thermal.py",
        "src/mlx_atomistic/analysis.py",
        "src/mlx_atomistic/minimize.py",
        "src/mlx_atomistic/_nearest_image.py",
        "src/mlx_atomistic/displacement_extra.py",
        "tests/test_displacement_extra.py",
        "tests/test_worker_origin.py",
        "scripts/select_ci_tests.py",
    ):
        plan = sel.decide_selection((*edits, _edit(path)), {**modes, path: "100644"}, loader)
        assert plan.proposed_scope == "broad" and not plan.selected_tests, path
    for status, old, new in (
        ("A", "000000", "100644"),
        ("D", "100644", "000000"),
        ("M", "100755", "100644"),
        ("R", "100644", "100644"),
        ("C", "100644", "100644"),
    ):
        record = sel.ChangedRecord(old, new, status, _TRANSPORT[1])
        assert sel.decide_selection((*edits, record), modes, loader).proposed_scope == "broad"


@pytest.mark.parametrize(
    ("path", "source"),
    [
        (sel.ROOT_INIT, 'exports = {"move": ("mlx_atomistic.displacement", "f")}'),
        (sel.ROOT_INIT, '_SUBMODULES = {"_species_transport"}'),
        (sel.ROOT_INIT, "from ._species_transport import read_species as read"),
        (sel.ROOT_INIT, "broken = ("),
        (sel.ROOT_INIT, None),
        ("src/mlx_atomistic/neighbor.py", "from . import displacement as d"),
        ("src/mlx_atomistic/neighbor.py", "from . import _species_transport"),
        ("src/mlx_atomistic/qc/new.py", "from .. import _species_transport as t"),
        ("tests/test_new.py", "import mlx_atomistic as ma\nf = ma.displacement.msd_log_slope"),
        ("tests/test_new.py", "from mlx_atomistic import _species_transport as t"),
        ("tests/test_new.py", "import mlx_atomistic as ma\ngetattr(ma, '_species_transport')"),
        ("tests/test_new.py", 'source = Path("src/mlx_atomistic/displacement.py")'),
        ("tests/test_new.py", 'code = "from mlx_atomistic import _species_transport as t"'),
        ("scripts/report.py", '__import__("mlx_atomistic", fromlist=["displacement"])'),
        ("scripts/report.py", "import mlx_atomistic._species_transport as t"),
        ("scripts/report.py", "from ._species_transport import read_species"),
        ("scripts/report.py", 'import_module(".displacement", "mlx_atomistic")'),
        (
            "scripts/report.py",
            'from importlib import import_module as m\nm("._species_transport", pkg)',
        ),
        ("scripts/report.py", 'source = Path(root) / "_species_transport.py"'),
        ("scripts/report.py", 'import_module("mlx_atomistic." + "displacement")'),
        (
            "scripts/report.py",
            'for p in ("_species_transport",): importlib.import_module("mlx_atomistic." + p)',
        ),
        ("tests/test_new.py", 'p = Path("src") / "mlx_atomistic" / ("displacement" + ".py")'),
        (
            "tests/test_new.py",
            'from importlib import import_module as load\nload("." + "_species_transport", pkg)',
        ),
        ("scripts/report.py", "not valid python !"),
        ("scripts/report.py", None),
    ],
)
def test_transport_unreviewed_consumers_force_broad(root_init_bytes, path, source) -> None:
    modes, loader = _synthetic_tracked(sel.TRANSPORT_DOMAIN_RULE, root_init_bytes)
    modes[path] = "100644"

    def patched(paths):
        blobs = loader(paths)
        if source is None:
            blobs.pop(path, None)
        elif path in paths:
            blobs[path] = source.encode()
        return blobs

    plan = sel.decide_selection((_edit(_TRANSPORT[1]),), modes, patched, mode="enforce")
    assert plan.actual_scope == "broad" and not plan.selected_tests
    assert plan.reason.startswith("consumer_drift:") and path in plan.reason


@pytest.mark.parametrize("rule", sel.DOMAIN_RULES)
def test_only_transport_accepts_an_empty_root_export_set(rule) -> None:
    modes, loader = _synthetic_tracked(rule, b"__all__ = []\n")
    path = "src/mlx_atomistic/dft/forces.py"
    modes[path] = "100644"

    def patched(paths):
        return {**loader(paths), path: b'data = {"displacement": self.displacement}\n'}

    plan = sel.decide_selection((_edit(sorted(rule.allowlisted_modules)[0]),), modes, patched)
    if rule is sel.TRANSPORT_DOMAIN_RULE:
        assert plan.proposed_scope == "narrow", plan.reason
    else:
        assert plan.reason.startswith("consumer_drift:empty_root_exports:")


def _is_expected_qc_test(path: str, crossing: frozenset[str]) -> bool:
    if path in crossing:
        return True
    pure = PurePosixPath(path)
    if pure.parent != PurePosixPath("tests"):
        return False
    name = pure.name
    return any(
        fnmatch.fnmatchcase(name, pattern)
        for pattern in (
            "test_qc_*.py",
            "test_*mlmm*.py",
            "test_*ozaki*.py",
            "test_native_builder*.py",
        )
    )


def _is_expected_periodic_dft_test(path: str, crossing: frozenset[str]) -> bool:
    if path in crossing:
        return True
    pure = PurePosixPath(path)
    if pure.parent != PurePosixPath("tests"):
        return False
    name = pure.name
    return name in {"test_dft.py", "test_bomd.py"} or any(
        fnmatch.fnmatchcase(name, pattern)
        for pattern in ("test_dft_*.py", "test_mgo_*.py", "test_pbe_*.py", "test_bomd_*.py")
    )


def test_allowlisted_edits_and_new_qc_test_select_candidate_set(repo_tracked) -> None:
    modes, loader = repo_tracked
    modes_with_new = {**modes, "tests/test_qc_new_case.py": "100644"}
    changes = sel.parse_raw_diff_z(
        _raw_diff(
            [
                ("100644", "100644", "M", "src/mlx_atomistic/qc/mol_xc.py"),
                ("000000", "100644", "A", "tests/test_qc_new_case.py"),
            ]
        )
    )
    plan = sel.decide_selection(changes, modes_with_new, loader)
    assert plan.proposed_scope == "narrow"
    assert plan.actual_scope == "broad"
    assert plan.reason == "eligible_qc_allowlist"
    assert "tests/test_qc_new_case.py" in plan.selected_tests
    assert sel.SELECTOR_CONTRACT_TEST in plan.selected_tests
    assert tuple(sorted(plan.selected_tests)) == plan.selected_tests
    qc_crossing = frozenset(
        {
            "tests/test_ci_test_selection.py",
            "tests/test_covalent_mlmm.py",
            "tests/test_mvenus_photophysics_pipeline.py",
            "tests/test_native_builder.py",
            "tests/test_ozaki_metal.py",
            "tests/test_ozaki_precision.py",
            "tests/test_paired_variants.py",
            "tests/test_resp1_gates.py",
            "tests/test_runtime_boundaries.py",
            "tests/test_session_model_contracts.py",
            "tests/test_site_docs.py",
            "tests/test_tensornet2_resp.py",
            "tests/test_wave_e_gpu_residency.py",
        }
    )
    expected = tuple(
        sorted(
            p
            for p, mode in modes_with_new.items()
            if mode == "100644" and _is_expected_qc_test(p, qc_crossing)
        )
    )
    assert plan.selected_tests == expected
    assert len(plan.selected_tests) >= 71


def test_allowlisted_edits_and_new_periodic_dft_test_select_candidate_set(repo_tracked) -> None:
    modes, loader = repo_tracked
    modes_with_new = {**modes, "tests/test_dft_new_case.py": "100644"}
    changes = sel.parse_raw_diff_z(
        _raw_diff(
            [
                ("100644", "100644", "M", "src/mlx_atomistic/dft/periodic_scf.py"),
                ("000000", "100644", "A", "tests/test_dft_new_case.py"),
            ]
        )
    )
    plan = sel.decide_selection(changes, modes_with_new, loader)
    assert plan.proposed_scope == "narrow"
    assert plan.actual_scope == "broad"
    assert plan.reason == "eligible_periodic_dft_allowlist"
    assert plan.affected_domains == ("periodic-dft-allowlist", "periodic-dft-tests")
    assert "tests/test_dft_new_case.py" in plan.selected_tests
    dft_crossing = frozenset(
        {
            "tests/test_ase_bridge.py",
            "tests/test_benchmarks.py",
            "tests/test_bomd.py",
            "tests/test_ci_test_selection.py",
            "tests/test_minimize.py",
            "tests/test_real_mm_core.py",
            "tests/test_runtime_boundaries.py",
            "tests/test_session_model_contracts.py",
            "tests/test_site_docs.py",
            "tests/test_wave_e_gpu_residency.py",
            "tests/test_wave_f_handoff_residency.py",
        }
    )
    for crossing_test in sorted(dft_crossing):
        assert crossing_test in plan.selected_tests
    assert tuple(sorted(plan.selected_tests)) == plan.selected_tests
    expected = tuple(
        sorted(
            p
            for p, mode in modes_with_new.items()
            if mode == "100644" and _is_expected_periodic_dft_test(p, dft_crossing)
        )
    )
    assert plan.selected_tests == expected
    assert len(plan.selected_tests) >= 68


@pytest.mark.parametrize(
    ("rule", "reviewed", "names"),
    [
        (
            sel.QC_DOMAIN_RULE,
            "mol_xc.py",
            ("model_eval.py", "periodic_embedding.py", "polarizable_embedding.py"),
        ),
        (
            sel.PERIODIC_DFT_DOMAIN_RULE,
            "periodic_scf.py",
            ("_periodic_analytic_stress.py", "_periodic_resume.py"),
        ),
    ],
)
def test_later_reviewed_modules_select_the_same_tests_when_only_modified(
    root_init_bytes: bytes, rule: sel.DomainRule, reviewed: str, names: tuple[str, ...]
) -> None:
    modes, loader = _synthetic_tracked(rule, root_init_bytes)

    def _plan(*edits: tuple[str, str, str]) -> sel.SelectionPlan:
        changes = tuple(
            sel.ChangedRecord(old, "100644", status, f"{rule.package_prefix}{name}")
            for old, status, name in edits
        )
        return sel.decide_selection(changes, modes, loader)

    expected = _plan(("100644", "M", reviewed))
    for name in names:
        plan = _plan(("100644", "M", name))
        assert plan.proposed_scope == "narrow", plan.reason
        assert plan.selected_tests == expected.selected_tests
        added = _plan(("000000", "A", name))
        assert added.proposed_scope == "broad" and added.reason.startswith("disallowed_")
        exported = _plan(("100644", "M", name), ("100644", "M", "__init__.py"))
        assert exported.reason.startswith("path_outside_allowlist:")


@pytest.mark.parametrize(
    ("entries", "expected_prefix"),
    [
        ([("100644", "100644", "M", "src/mlx_atomistic/dft/system.py")], "path_outside_allowlist"),
        (
            [("100644", "100644", "M", "src/mlx_atomistic/dft/_geometry_math.py")],
            "path_outside_allowlist",
        ),
        ([("100644", "100644", "M", "src/mlx_atomistic/dft/fft.py")], "path_outside_allowlist"),
        (
            [("100644", "100644", "M", "src/mlx_atomistic/dft/__init__.py")],
            "path_outside_allowlist",
        ),
        ([("100644", "100644", "M", "src/mlx_atomistic/bomd.py")], "path_outside_allowlist"),
        (
            [
                ("100644", "100644", "M", "src/mlx_atomistic/qc/mol_xc.py"),
                ("100644", "100644", "M", "src/mlx_atomistic/dft/periodic_scf.py"),
            ],
            "mixed_domain_changes:periodic_dft,qc",
        ),
        (
            [("000000", "100644", "A", "src/mlx_atomistic/dft/periodic_scf.py")],
            "disallowed_periodic_dft_module_change:",
        ),
        (
            [("100644", "000000", "D", "src/mlx_atomistic/dft/periodic_scf.py")],
            "disallowed_periodic_dft_module_change:",
        ),
        (
            [("100644", "100755", "M", "src/mlx_atomistic/dft/periodic_scf.py")],
            "disallowed_periodic_dft_module_change:",
        ),
        (
            [("100644", "000000", "D", "tests/test_dft_periodic_scf.py")],
            "disallowed_periodic_dft_test_change:",
        ),
        (
            [("100644", "100644", "M", "src/mlx_atomistic/unknown_feature.py")],
            "path_outside_allowlist",
        ),
        (
            [
                ("100644", "100644", "M", "docs/dft-production-core.md"),
                ("100644", "100644", "M", "src/mlx_atomistic/dft/periodic_scf.py"),
            ],
            "path_outside_allowlist",
        ),
        ([("000000", "100644", "A", "unknown/path.txt")], "path_outside_allowlist"),
    ],
)
def test_periodic_dft_broad_fallbacks_on_shared_mixed_disallowed_and_unknown_paths(
    repo_tracked,
    entries: list[tuple[str, str, str, str]],
    expected_prefix: str,
) -> None:
    modes, loader = repo_tracked
    extra = {p: nm for _, nm, st, p in entries if st != "D"}
    plan = sel.decide_selection(
        sel.parse_raw_diff_z(_raw_diff(entries)),
        {**modes, **extra},
        loader,
    )
    assert plan.proposed_scope == "broad"
    assert plan.actual_scope == "broad"
    assert plan.selected_tests == ()
    assert plan.reason.startswith(expected_prefix), plan.reason


def test_periodic_dft_missing_required_files_go_broad(repo_tracked) -> None:
    modes, loader = repo_tracked
    valid_change = (
        sel.ChangedRecord("100644", "100644", "M", "src/mlx_atomistic/dft/periodic_scf.py"),
    )

    missing_cross = {k: v for k, v in modes.items() if k != "tests/test_ase_bridge.py"}
    plan_cross = sel.decide_selection(valid_change, missing_cross, loader)
    assert plan_cross.proposed_scope == "broad"
    assert plan_cross.reason == "missing_required_crossing_test:tests/test_ase_bridge.py"

    missing_app = {k: v for k, v in modes.items() if k != "src/mlx_atomistic/ase.py"}
    plan_app = sel.decide_selection(valid_change, missing_app, loader)
    assert plan_app.proposed_scope == "broad"
    assert plan_app.reason == "consumer_drift:missing_reviewed_consumer:src/mlx_atomistic/ase.py"

    bad_bench = {**modes, "src/mlx_atomistic/benchmarks/dft_silicon.py": "100755"}
    plan_bench = sel.decide_selection(valid_change, bad_bench, loader)
    assert plan_bench.proposed_scope == "broad"
    assert (
        plan_bench.reason
        == "consumer_drift:non_regular_python_file:src/mlx_atomistic/benchmarks/dft_silicon.py"
    )

    symlink_bench = {**modes, "src/mlx_atomistic/benchmarks/dft_silicon.py": "120000"}
    plan_symlink_bench = sel.decide_selection(valid_change, symlink_bench, loader)
    assert plan_symlink_bench.proposed_scope == "broad"
    assert (
        plan_symlink_bench.reason
        == "consumer_drift:non_regular_python_file:src/mlx_atomistic/benchmarks/dft_silicon.py"
    )


@pytest.mark.parametrize(
    ("new_path", "snippet", "should_flag"),
    [
        (
            "tests/test_unlisted_dft.py",
            "from mlx_atomistic.dft.periodic_scf import run_periodic_scf\n",
            True,
        ),
        (
            "tests/test_unlisted_dft_reexport.py",
            "from mlx_atomistic import run_periodic_scf\n",
            True,
        ),
        (
            "src/mlx_atomistic/unlisted_dft_attr.py",
            "import mlx_atomistic as ma\nx = ma.run_periodic_scf\n",
            True,
        ),
        (
            "src/mlx_atomistic/unlisted_dft_getattr.py",
            "import mlx_atomistic as ma\nx = getattr(ma, 'run_periodic_scf')\n",
            True,
        ),
        (
            "src/mlx_atomistic/unlisted_dft_rel_dyn.py",
            "import importlib\nimportlib.import_module('.dft.periodic_scf', __package__)\n",
            True,
        ),
        (
            "src/mlx_atomistic/unlisted_dft_str.py",
            "import sys\nm = sys.modules.get('mlx_atomistic.dft.periodic_scf')\n",
            True,
        ),
        (
            "tests/test_unlisted_bomd_reexport.py",
            "from mlx_atomistic import PeriodicDFTForceTerm\n",
            True,
        ),
        (
            "tests/test_unlisted_bomd_direct.py",
            "from mlx_atomistic.bomd import PeriodicDFTForceTerm\n",
            True,
        ),
        (
            "tests/test_unlisted_ase_dft.py",
            "from mlx_atomistic import periodic_dft_system_from_ase\n",
            True,
        ),
        (
            "tests/test_unlisted_bench_dft.py",
            "from mlx_atomistic.benchmarks.dft_silicon import run_silicon_benchmark\n",
            True,
        ),
        (
            "tests/test_unlisted_bench_from_pkg.py",
            "from mlx_atomistic.benchmarks import dft_silicon\n",
            True,
        ),
        (
            "tests/test_unlisted_bomd_from_root.py",
            "from mlx_atomistic import bomd\n",
            True,
        ),
        (
            "src/mlx_atomistic/unlisted_rel_bomd_from.py",
            "from . import bomd\n",
            True,
        ),
        (
            "src/mlx_atomistic/unlisted_root_bomd_attr.py",
            "import mlx_atomistic as ma\nx = ma.bomd\n",
            True,
        ),
        (
            "src/mlx_atomistic/unlisted_root_bomd_getattr.py",
            "import mlx_atomistic as ma\nx = getattr(ma, 'bomd')\n",
            True,
        ),
        (
            "src/mlx_atomistic/unlisted_rel_bomd_dyn.py",
            "import importlib\nimportlib.import_module('.bomd', __package__)\n",
            True,
        ),
        (
            "src/mlx_atomistic/unlisted_rel_bench_dyn.py",
            "import importlib\nimportlib.import_module('.benchmarks.dft_silicon', __package__)\n",
            True,
        ),
        (
            "src/mlx_atomistic/dft_doc_only.py",
            '"""Mentions mlx_atomistic.dft and PeriodicDFTForceTerm in prose."""\nx = 1\n',
            False,
        ),
    ],
)
def test_periodic_dft_consumer_drift_guard_catches_new_consumers_and_ignores_docstrings(
    root_init_bytes: bytes,
    new_path: str,
    snippet: str,
    should_flag: bool,
) -> None:
    modes, loader = _synthetic_tracked(sel.PERIODIC_DFT_DOMAIN_RULE, root_init_bytes)
    patched_modes = {**modes, new_path: "100644"}

    def _patched_loader(paths):
        data = loader(paths)
        if new_path in paths:
            data[new_path] = snippet.encode("utf-8")
        return data

    valid_change = (
        sel.ChangedRecord("100644", "100644", "M", "src/mlx_atomistic/dft/periodic_scf.py"),
    )
    plan = sel.decide_selection(valid_change, patched_modes, _patched_loader)
    if should_flag:
        assert plan.proposed_scope == "broad"
        assert plan.reason.startswith("consumer_drift:"), plan.reason
    else:
        assert plan.proposed_scope == "narrow", plan.reason


@pytest.mark.parametrize(
    ("entries", "expected_prefix"),
    [
        ([], "empty_diff"),
        (
            [("000000", "100644", "A", "src/mlx_atomistic/qc/_ks_identity.py")],
            "disallowed_qc_module",
        ),
        ([("100644", "000000", "D", "src/mlx_atomistic/qc/mol_xc.py")], "disallowed_qc_module"),
        ([("100644", "100755", "M", "src/mlx_atomistic/qc/mol_xc.py")], "disallowed_qc_module"),
        ([("000000", "120000", "A", "tests/test_qc_symlink.py")], "disallowed_qc_test"),
        ([("100644", "160000", "M", "tests/test_qc_mol_ks.py")], "disallowed_qc_test"),
        ([("100644", "000000", "D", "tests/test_qc_mol_ks.py")], "disallowed_qc_test"),
        (
            [
                ("100644", "000000", "D", "tests/test_qc_mol_ks.py"),
                ("000000", "100644", "A", "tests/test_qc_renamed.py"),
            ],
            "disallowed_qc_test",
        ),
        ([("100644", "100644", "M", "src/mlx_atomistic/qc/grad.py")], "path_outside_allowlist"),
        ([("100644", "100644", "M", "src/mlx_atomistic/qc/molecule.py")], "path_outside_allowlist"),
        (
            [("100644", "100644", "M", "src/mlx_atomistic/qc/_response_exec.py")],
            "path_outside_allowlist",
        ),
        ([("100644", "100644", "M", "src/mlx_atomistic/qc/__init__.py")], "path_outside_allowlist"),
        (
            [
                ("100644", "100644", "M", "src/mlx_atomistic/qc/mol_xc.py"),
                ("100644", "100644", "M", "docs/overview.md"),
            ],
            "path_outside_allowlist",
        ),
        ([("000000", "100644", "A", "tests/test_qc_bad-hyphen.py")], "path_outside_allowlist"),
        ([("000000", "100644", "A", "tests/sub/test_qc_nested.py")], "path_outside_allowlist"),
        ([("100644", "100644", "M", "tests/conftest.py")], "path_outside_allowlist"),
    ],
)
def test_broad_fallbacks_on_disallowed_paths_statuses_and_modes(
    repo_tracked,
    entries: list[tuple[str, str, str, str]],
    expected_prefix: str,
) -> None:
    modes, loader = repo_tracked
    extra = {p: nm for _, nm, st, p in entries if st != "D"}
    plan = sel.decide_selection(
        sel.parse_raw_diff_z(_raw_diff(entries)),
        {**modes, **extra},
        loader,
    )
    assert plan.proposed_scope == "broad"
    assert plan.actual_scope == "broad"
    assert plan.selected_tests == ()
    assert plan.reason.startswith(expected_prefix), plan.reason


def test_malformed_raw_diff_and_missing_required_files_go_broad(repo_tracked) -> None:
    modes, loader = repo_tracked
    assert sel.parse_raw_diff_z(b"not-null-terminated") is None
    assert sel.parse_raw_diff_z(b":100644 100644 a b M\x00/abs/path.py\x00") is None

    bad_plan = sel.decide_selection(None, modes, loader)
    assert bad_plan.proposed_scope == "broad" and bad_plan.reason == "malformed_git_diff"

    valid_change = (sel.ChangedRecord("100644", "100644", "M", "src/mlx_atomistic/qc/mol_xc.py"),)
    missing_cross = {k: v for k, v in modes.items() if k != "tests/test_paired_variants.py"}
    plan_cross = sel.decide_selection(valid_change, missing_cross, loader)
    assert plan_cross.proposed_scope == "broad"
    assert plan_cross.reason == "missing_required_crossing_test:tests/test_paired_variants.py"

    missing_app = {k: v for k, v in modes.items() if k != "src/mlx_atomistic/mlmm.py"}
    plan_app = sel.decide_selection(valid_change, missing_app, loader)
    assert plan_app.proposed_scope == "broad"
    assert plan_app.reason == "consumer_drift:missing_reviewed_consumer:src/mlx_atomistic/mlmm.py"


@pytest.mark.parametrize(
    ("new_path", "snippet", "should_flag"),
    [
        (
            "tests/test_unlisted_qc.py",
            "from mlx_atomistic.qc.mol_xc import resolve_functional\n",
            True,
        ),
        ("tests/test_unlisted_reexport.py", "from mlx_atomistic import run_rhf\n", True),
        ("tests/test_unlisted_attr.py", "import mlx_atomistic as ma\nx = ma.QCForceTerm\n", True),
        (
            "src/mlx_atomistic/unlisted_mod.py",
            "import sys\nm = sys.modules.get('mlx_atomistic.qc.grad')\n",
            True,
        ),
        ("tests/helpers/unlisted_helper.py", "def f(term):\n    return KSForceTerm\n", True),
        (
            "tests/test_unlisted_getattr.py",
            "import mlx_atomistic as ma\nx = getattr(ma, 'run_rhf')\n",
            True,
        ),
        (
            "src/mlx_atomistic/unlisted_rel_dyn.py",
            "import importlib\nimportlib.import_module('.qc.mol_xc', __package__)\n",
            True,
        ),
        (
            "src/mlx_atomistic/doc_only.py",
            '"""Mentions `QCForceTerm` and mlx_atomistic.qc in prose."""\nx = 1\n',
            False,
        ),
    ],
)
def test_consumer_drift_guard_catches_new_consumers_and_ignores_docstrings(
    root_init_bytes: bytes,
    new_path: str,
    snippet: str,
    should_flag: bool,
) -> None:
    modes, loader = _synthetic_tracked(sel.QC_DOMAIN_RULE, root_init_bytes)
    patched_modes = {**modes, new_path: "100644"}

    def _patched_loader(paths):
        data = loader(paths)
        if new_path in paths:
            data[new_path] = snippet.encode("utf-8")
        return data

    valid_change = (sel.ChangedRecord("100644", "100644", "M", "src/mlx_atomistic/qc/mol_xc.py"),)
    plan = sel.decide_selection(valid_change, patched_modes, _patched_loader)
    if should_flag:
        assert plan.proposed_scope == "broad"
        assert plan.reason.startswith("consumer_drift:"), plan.reason
    else:
        assert plan.proposed_scope == "narrow", plan.reason


def _git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def test_ci_merge_parent_verification_and_step_summary(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI")

    for rel in (
        *sel.ALLOWLISTED_QC_MODULES,
        *sel.REQUIRED_CROSSING_TESTS,
        *sel.REVIEWED_APP_CONSUMERS,
        "tests/test_qc_mol_xc.py",
    ):
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel == "src/mlx_atomistic/__init__.py":
            target.write_text('_EXPORTS = {"run_rhf": ("mlx_atomistic.qc", "run_rhf")}\n')
        else:
            target.write_text("VALUE = 1\n")

    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    base_sha = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "-b", "pr")
    (repo / "src/mlx_atomistic/qc/mol_xc.py").write_text("VALUE = 2\n")
    _git(repo, "commit", "-am", "edit allowlisted leaf")
    head_sha = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "main")
    _git(repo, "merge", "--no-ff", "-m", "Merge PR", "pr")
    merge_sha = _git(repo, "rev-parse", "HEAD")

    event_file = tmp_path / "event.json"
    event_file.write_text(
        json.dumps({"pull_request": {"base": {"sha": base_sha}, "head": {"sha": head_sha}}})
    )
    env = {
        "GITHUB_EVENT_NAME": "pull_request",
        "GITHUB_EVENT_PATH": str(event_file),
        "MLX_CPU_CACHE_HIT": "true",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    plan = sel.plan_from_ci_env(repo, env=env)
    assert plan.proposed_scope == "narrow"
    assert plan.actual_scope == "broad"
    assert plan.merge_sha == merge_sha

    # Swapped parents (like local git merge main on a feature branch) must fall back broad.
    swapped_event = tmp_path / "swapped.json"
    swapped_event.write_text(
        json.dumps({"pull_request": {"base": {"sha": head_sha}, "head": {"sha": base_sha}}})
    )
    swapped = sel.plan_from_ci_env(
        repo,
        env={**env, "GITHUB_EVENT_PATH": str(swapped_event)},
    )
    assert swapped.proposed_scope == "broad" and swapped.reason == "merge_parents_mismatch_event"

    # Push events and shallow single-commit clones fall back broad cleanly.
    push_plan = sel.plan_from_ci_env(repo, env={**env, "GITHUB_EVENT_NAME": "push"})
    assert push_plan.proposed_scope == "broad" and push_plan.reason == "non_pull_request_event:push"

    shallow = tmp_path / "shallow"
    _git(tmp_path, "clone", "--depth=1", f"file://{repo}", str(shallow))
    shallow_plan = sel.plan_from_ci_env(shallow, env=env)
    assert shallow_plan.proposed_scope == "broad"
    assert shallow_plan.reason.startswith("unexpected_parent_count:")

    # Cache output classification and GITHUB_STEP_SUMMARY rendering.
    assert sel.classify_mlx_cache({"MLX_CPU_CACHE_HIT": "true"}) == "exact"
    assert (
        sel.classify_mlx_cache(
            {"MLX_CPU_CACHE_HIT": "false", "MLX_CPU_CACHE_MATCHED_KEY": "mlx-cpu-prefix"}
        )
        == "prefix"
    )
    assert (
        sel.classify_mlx_cache({"MLX_CPU_CACHE_HIT": "false", "MLX_CPU_CACHE_MATCHED_KEY": ""})
        == "miss"
    )
    assert sel.classify_mlx_cache({}) == "unknown"

    summary_md = sel.format_summary(plan, sel.collect_runner_summary(env))
    assert "Planned scope: `narrow`" in summary_md
    assert "Target execution scope: `broad`" in summary_md
    assert "MLX CPU cache status: `exact`" in summary_md


def test_periodic_dft_ci_merge_parent_verification_and_missing_crossing_guard(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "dft_repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI")

    dft_crossing = sel.PERIODIC_DFT_DOMAIN_RULE.required_crossing_tests
    for rel in (
        *sel.ALLOWLISTED_PERIODIC_DFT_MODULES,
        *(p for p in dft_crossing if p != "tests/test_ase_bridge.py"),
        *sel.REVIEWED_PERIODIC_DFT_CONSUMERS,
        "tests/test_dft_periodic_scf.py",
    ):
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel == "src/mlx_atomistic/__init__.py":
            target.write_text(
                '_EXPORTS = {"run_periodic_scf": ("mlx_atomistic.dft", "run_periodic_scf")}\n'
            )
        else:
            target.write_text("VALUE = 1\n")

    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base missing crossing test")
    base_missing = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "-b", "pr-missing")
    (repo / "src/mlx_atomistic/dft/periodic_scf.py").write_text("VALUE = 2\n")
    _git(repo, "commit", "-am", "edit periodic_scf without crossing test")
    head_missing = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "main")
    _git(repo, "merge", "--no-ff", "-m", "Merge PR missing", "pr-missing")
    event_missing = tmp_path / "event_missing.json"
    event_missing.write_text(
        json.dumps({"pull_request": {"base": {"sha": base_missing}, "head": {"sha": head_missing}}})
    )
    missing_plan = sel.plan_from_ci_env(
        repo,
        env={"GITHUB_EVENT_NAME": "pull_request", "GITHUB_EVENT_PATH": str(event_missing)},
    )
    assert missing_plan.proposed_scope == "broad"
    assert missing_plan.reason == "missing_required_crossing_test:tests/test_ase_bridge.py"

    # Once all required crossing tests exist on base, plan_from_ci_env proposes narrow.
    (repo / "tests/test_ase_bridge.py").write_text("VALUE = 1\n")
    _git(repo, "add", "tests/test_ase_bridge.py")
    _git(repo, "commit", "-m", "restore crossing test")
    base_ok = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "-b", "pr-ok")
    (repo / "src/mlx_atomistic/dft/periodic_scf.py").write_text("VALUE = 3\n")
    _git(repo, "commit", "-am", "edit periodic_scf")
    head_ok = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "main")
    _git(repo, "merge", "--no-ff", "-m", "Merge PR ok", "pr-ok")
    merge_ok = _git(repo, "rev-parse", "HEAD")
    event_ok = tmp_path / "event_ok.json"
    event_ok.write_text(
        json.dumps({"pull_request": {"base": {"sha": base_ok}, "head": {"sha": head_ok}}})
    )
    ok_plan = sel.plan_from_ci_env(
        repo,
        env={"GITHUB_EVENT_NAME": "pull_request", "GITHUB_EVENT_PATH": str(event_ok)},
    )
    assert ok_plan.proposed_scope == "narrow"
    assert ok_plan.actual_scope == "broad"
    assert ok_plan.reason == "eligible_periodic_dft_allowlist"
    assert ok_plan.merge_sha == merge_ok


def test_replay_pr163_pr164_and_recent_main_merges() -> None:
    if sel._rev_parse_hex(ROOT, "934cee8~20^{commit}") is None:
        pytest.skip("requires at least 20 commits of main history")

    plan_163 = sel.plan_local_diff(ROOT, "6610ad1^1", "6610ad1")
    assert plan_163.proposed_scope == "broad"

    plan_164 = sel.plan_local_diff(ROOT, "934cee8^1", "934cee8")
    assert plan_164.proposed_scope == "narrow", plan_164.reason
    assert "tests/test_qc_tda_close_roots.py" in plan_164.selected_tests
    assert len(plan_164.selected_tests) == 69

    if sel._rev_parse_hex(ROOT, "179beed^{commit}") is not None:
        plan_166 = sel.plan_local_diff(ROOT, "0ce2907^1", "0ce2907")
        assert plan_166.proposed_scope == "broad"
        assert plan_166.reason == "path_outside_allowlist:M:src/mlx_atomistic/qc/_response_exec.py"

        plan_167 = sel.plan_local_diff(ROOT, "179beed^1", "179beed")
        assert plan_167.proposed_scope == "narrow", plan_167.reason
        assert plan_167.reason == "eligible_qc_allowlist"
        assert "tests/test_qc_xc_capabilities.py" in plan_167.selected_tests
        assert "tests/test_qc_xc_components.py" in plan_167.selected_tests

    revs = _git(ROOT, "rev-list", "--first-parent", "-n", "20", "934cee8").splitlines()
    narrow_shas = [
        rev[:7]
        for rev in revs
        if sel.plan_local_diff(ROOT, f"{rev}^1", rev).proposed_scope == "narrow"
    ]
    assert narrow_shas == ["934cee8", "41cd918", "54ca559", "de3df4c", "2e334a3"]


def test_replay_periodic_dft_and_wave_f_commits() -> None:
    required_revs = ("1c92075^1^{commit}", "6e2c224^1^{commit}", "5ea9bf6^1^{commit}")
    if any(sel._rev_parse_hex(ROOT, rev) is None for rev in required_revs):
        pytest.skip("requires Periodic DFT and Wave F commits in local history")

    plan_1c = sel.plan_local_diff(ROOT, "1c92075^1", "1c92075")
    assert plan_1c.proposed_scope == "narrow", plan_1c.reason
    assert plan_1c.reason == "eligible_periodic_dft_allowlist"
    assert "tests/test_dft_batching.py" in plan_1c.selected_tests
    assert "tests/test_dft_incremental_davidson.py" in plan_1c.selected_tests

    plan_6e = sel.plan_local_diff(ROOT, "6e2c224^1", "6e2c224")
    assert plan_6e.proposed_scope == "narrow", plan_6e.reason
    assert plan_6e.reason == "eligible_periodic_dft_allowlist"

    plan_wave_f = sel.plan_local_diff(ROOT, "5ea9bf6^1", "5ea9bf6")
    assert plan_wave_f.proposed_scope == "broad", plan_wave_f.reason
    assert plan_wave_f.reason.startswith("path_outside_allowlist:")


def _workflow_shell(step: str) -> str:
    lines = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8").splitlines()
    start = lines.index(f"      - name: {step}")
    run_idx = next(i for i in range(start, len(lines)) if lines[i] == "        run: |")
    body: list[str] = []
    for line in lines[run_idx + 1 :]:
        if line and not line.startswith(" " * 10):
            break
        body.append(line[10:] if line.startswith(" " * 10) else "")
    return "\n".join(body).strip() + "\n"


def test_activation_modes_nul_outputs_and_workflow_shell_runner(
    root_init_bytes: bytes,
    tmp_path: Path,
) -> None:
    modes, loader = _synthetic_tracked(
        sel.QC_DOMAIN_RULE,
        root_init_bytes,
        ("tests/test_qc_mol_ks.py",),
    )
    change = (sel.ChangedRecord("100644", "100644", "M", "src/mlx_atomistic/qc/mol_xc.py"),)

    enforce_pr = sel.decide_selection(
        change,
        modes,
        loader,
        mode="enforce",
        event_name="pull_request",
    )
    assert enforce_pr.proposed_scope == "narrow" and enforce_pr.actual_scope == "narrow"

    enforce_push = sel.decide_selection(change, modes, loader, mode="enforce", event_name="push")
    assert enforce_push.proposed_scope == "narrow" and enforce_push.actual_scope == "broad"

    forced_broad = sel.decide_selection(
        change,
        modes,
        loader,
        mode="broad",
        event_name="pull_request",
    )
    assert forced_broad.proposed_scope == "broad" and forced_broad.reason == "mode_forced_broad"

    bad_mode = sel.decide_selection(change, modes, loader, mode="bogus", event_name="pull_request")
    assert bad_mode.proposed_scope == "broad" and bad_mode.reason == "invalid_mode:bogus"

    nul_path = tmp_path / "ci-selected-tests.nul"
    gh_out = tmp_path / "github_output.txt"
    exp_count, exp_sha = sel.write_ci_outputs(
        enforce_pr,
        output_nul=nul_path,
        github_output=gh_out,
    )
    assert nul_path.is_file()
    assert exp_count == len(enforce_pr.selected_tests) and len(exp_sha) == 64
    out_txt = gh_out.read_text(encoding="utf-8")
    assert "planned_scope=narrow\n" in out_txt and "target_scope=narrow\n" in out_txt

    # Switching back to report-only or broad deletes any stale NUL manifest.
    gh_out_broad = tmp_path / "github_output_broad.txt"
    b_count, b_sha = sel.write_ci_outputs(
        forced_broad,
        output_nul=nul_path,
        github_output=gh_out_broad,
    )
    assert not nul_path.exists() and b_count == 0 and b_sha == ""
    assert "target_scope=broad\n" in gh_out_broad.read_text(encoding="utf-8")

    # Exercise the real ci.yml shell block with a stubbed uv executable.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls_log = tmp_path / "uv_calls.jsonl"
    step_out = tmp_path / "cpu_tests_output.txt"
    step_sum = tmp_path / "step_summary.md"
    uv_stub = bin_dir / "uv"
    uv_stub.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['UV_CALLS_LOG'], 'a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "sys.exit(int(os.environ.get('UV_FAKE_EXIT', '0')))\n",
        encoding="utf-8",
    )
    uv_stub.chmod(0o755)
    raw_block = _workflow_shell("CPU test suite (not slow)")

    def _run_block(
        *,
        event: str,
        mode: str,
        plan_outcome: str,
        target_scope: str,
        count_str: str,
        sha_str: str,
        exit_code: int = 0,
    ) -> tuple[int, list[list[str]], str, str]:
        calls_log.unlink(missing_ok=True)
        step_out.unlink(missing_ok=True)
        step_sum.unlink(missing_ok=True)
        script = (
            raw_block.replace("${{ steps.test-plan.outcome }}", plan_outcome)
            .replace("${{ steps.test-plan.outputs.target_scope }}", target_scope)
            .replace("${{ steps.test-plan.outputs.manifest_count }}", count_str)
            .replace("${{ steps.test-plan.outputs.manifest_sha256 }}", sha_str)
            .replace("${{ runner.temp }}", str(tmp_path))
        )
        env = {
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "GITHUB_EVENT_NAME": event,
            "CI_TEST_SELECTION_MODE": mode,
            "GITHUB_OUTPUT": str(step_out),
            "GITHUB_STEP_SUMMARY": str(step_sum),
            "UV_CALLS_LOG": str(calls_log),
            "UV_FAKE_EXIT": str(exit_code),
        }
        proc = subprocess.run(
            ["/bin/bash", "-euo", "pipefail", "-c", script],
            cwd=ROOT,
            env=env,
            check=False,
        )
        recorded = [
            json.loads(line)
            for line in calls_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return (
            proc.returncode,
            recorded,
            step_out.read_text(encoding="utf-8"),
            step_sum.read_text(encoding="utf-8"),
        )

    exp_count, exp_sha = sel.write_ci_outputs(enforce_pr, output_nul=nul_path)

    # 1. Default report-only runs broad even when NUL file exists.
    rc, calls, out_kv, sum_txt = _run_block(
        event="pull_request",
        mode="report-only",
        plan_outcome="success",
        target_scope="broad",
        count_str="0",
        sha_str="",
    )
    assert rc == 0 and len(calls) == 1 and calls[0][-1] == "--durations=25"
    assert "executed_scope=broad\n" in out_kv

    # 2. Enforce on pull_request with verified outcome, count, and SHA-256 narrows cleanly.
    rc, calls, out_kv, sum_txt = _run_block(
        event="pull_request",
        mode="enforce",
        plan_outcome="success",
        target_scope="narrow",
        count_str=str(exp_count),
        sha_str=exp_sha,
    )
    assert rc == 0 and len(calls) == 1
    idx = calls[0].index("--durations=25")
    assert tuple(calls[0][idx + 1 :]) == enforce_pr.selected_tests
    assert "executed_scope=narrow\n" in out_kv
    assert "Actual test launch: `narrow`" in sum_txt

    # 3. Failed planner outcome stays broad even if narrow outputs and valid file exist.
    rc, calls, out_kv, sum_txt = _run_block(
        event="pull_request",
        mode="enforce",
        plan_outcome="failure",
        target_scope="narrow",
        count_str=str(exp_count),
        sha_str=exp_sha,
    )
    assert rc == 0 and len(calls) == 1 and calls[0][-1] == "--durations=25"
    assert "executed_scope=broad\n" in out_kv
    assert "planner_outcome_failure" in sum_txt

    # 4. Truncated NUL manifest with a valid first path + fake failing pytest goes broad
    #    without accepting the valid prefix, records broad fallback, and keeps exit code 1.
    import hashlib

    truncated_bytes = b"tests/test_qc_mol_xc.py\x00tests/test_qc_mol_ks.p"
    nul_path.write_bytes(truncated_bytes)
    rc, calls, out_kv, sum_txt = _run_block(
        event="pull_request",
        mode="enforce",
        plan_outcome="success",
        target_scope="narrow",
        count_str=str(exp_count),
        sha_str=exp_sha,
        exit_code=1,
    )
    assert rc == 1 and len(calls) == 1 and calls[0][-1] == "--durations=25"
    assert "executed_scope=broad\n" in out_kv
    assert "manifest_digest_mismatch" in sum_txt

    # Even if a truncated stream somehow matched its digest, trailing non-NUL bytes or
    # wrong entry count still reject the prefix and fall back broad while keeping exit 1.
    trunc_sha = hashlib.sha256(truncated_bytes).hexdigest()
    rc, calls, out_kv, sum_txt = _run_block(
        event="pull_request",
        mode="enforce",
        plan_outcome="success",
        target_scope="narrow",
        count_str="2",
        sha_str=trunc_sha,
        exit_code=1,
    )
    assert rc == 1 and len(calls) == 1 and calls[0][-1] == "--durations=25"
    assert "executed_scope=broad\n" in out_kv
    assert "manifest_entry_or_count_mismatch" in sum_txt

    # 5. Unreadable or symlinked manifest falls back broad without aborting under set -eo pipefail.
    if hasattr(nul_path, "chmod"):
        sel.write_ci_outputs(enforce_pr, output_nul=nul_path)
        nul_path.chmod(0o000)
        try:
            rc, calls, out_kv, sum_txt = _run_block(
                event="pull_request",
                mode="enforce",
                plan_outcome="success",
                target_scope="narrow",
                count_str=str(exp_count),
                sha_str=exp_sha,
            )
        finally:
            nul_path.chmod(0o644)
        assert rc == 0 and len(calls) == 1 and calls[0][-1] == "--durations=25"
        assert "executed_scope=broad\n" in out_kv

    real_nul = tmp_path / "real-manifest.nul"
    sel.write_ci_outputs(enforce_pr, output_nul=real_nul)
    nul_path.unlink(missing_ok=True)
    nul_path.symlink_to(real_nul)
    rc, calls, out_kv, _ = _run_block(
        event="pull_request",
        mode="enforce",
        plan_outcome="success",
        target_scope="narrow",
        count_str=str(exp_count),
        sha_str=exp_sha,
    )
    assert rc == 0 and len(calls) == 1 and calls[0][-1] == "--durations=25"
    assert "executed_scope=broad\n" in out_kv
    nul_path.unlink()

    # 6. Push event never narrows even if mode=enforce.
    sel.write_ci_outputs(enforce_pr, output_nul=nul_path)
    rc, calls, out_kv, _ = _run_block(
        event="push",
        mode="enforce",
        plan_outcome="success",
        target_scope="narrow",
        count_str=str(exp_count),
        sha_str=exp_sha,
    )
    assert rc == 0 and len(calls) == 1 and calls[0][-1] == "--durations=25"
    assert "executed_scope=broad\n" in out_kv


def test_policy_selection_stops_at_science_and_shared_helpers(repo_tracked):
    modes, loader = repo_tracked
    doc = _edit("docs/dft-production-core.md")
    docs_only = sel.decide_selection((doc,), modes, loader, mode="enforce")
    assert docs_only.actual_scope == "narrow"
    assert "tests/test_site_docs.py" in docs_only.selected_tests
    paths = (".github/workflows/metal.yml", "docs/testing.md", "scripts/ci_smoke.py")
    modes = {**modes, **dict.fromkeys(paths, "100644")}
    changes = tuple(_edit(path) for path in paths)
    plan = sel.decide_selection(changes, modes, loader, mode="enforce")
    assert plan.actual_scope == "narrow"
    assert set(plan.selected_tests) == {
        "tests/test_runtime_boundaries.py",
        "tests/test_ci_test_selection.py",
        "tests/test_site_docs.py",
    }
    for other in ("src/mlx_atomistic/qc/rhf.py", "tests/conftest.py", "uv.lock"):
        mixed = sel.decide_selection((*changes, _edit(other)), modes, loader, mode="enforce")
        assert mixed.actual_scope == "broad"
    del modes["tests/test_runtime_boundaries.py"]
    assert sel.decide_selection(changes, modes, loader, mode="enforce").actual_scope == "broad"


def test_required_cases_must_reach_the_test_body():
    from types import SimpleNamespace

    from scripts.ci_smoke import _Executed

    check = _Executed()
    requested = ["case", "other[2]"]
    for node, when, passed in (
        ("case[1]", "setup", True), ("other[1]", "call", True), ("case[2]", "setup", False)
    ):
        check.pytest_runtest_logreport(
            SimpleNamespace(nodeid=node, when=when, passed=passed, skipped=not passed)
        )
    assert check.missing(requested) == {"case", "case[2]", "other[2]"}
    for node in ("case[1]", "other[2]"):
        check.pytest_runtest_logreport(
            SimpleNamespace(nodeid=node, when="call", passed=True, skipped=False)
        )
    assert check.missing(requested) == {"case[2]"}


def test_post_merge_reuse_needs_exact_parents_tree_and_success(tmp_path):
    import shutil

    if not shutil.which("jq"):
        pytest.skip("GitHub-hosted Ubuntu includes jq")

    _git(tmp_path, "init", "-b", "main")
    _git(tmp_path, "config", "user.email", "ci@example.com")
    _git(tmp_path, "config", "user.name", "CI")
    _git(tmp_path, "commit", "--allow-empty", "-m", "base")
    base = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "checkout", "-b", "pr")
    (tmp_path / "file").write_text("tested")
    _git(tmp_path, "add", "file")
    _git(tmp_path, "commit", "-m", "proposed")
    head = _git(tmp_path, "rev-parse", "HEAD")

    # Execute the workflow step against real merge trees. Only replace the network.
    script = 'gh() { cat response.json; }\n' + _workflow_shell("Check for an already tested merge")
    result = tmp_path / "outputs"

    def reused(**overrides):
        run = dict(head_sha=head, conclusion="success", event="pull_request",
                   display_title=f"PR 42 on {base}", html_url="https://example.org/run/1")
        run.update(overrides)
        (tmp_path / "response.json").write_text(json.dumps({"workflow_runs": [run]}))
        result.write_text("")
        subprocess.run(
            ["/bin/bash", "-euo", "pipefail", "-c", script],
            cwd=tmp_path,
            env={
                "PATH": "/usr/bin:/bin:" + str(Path(shutil.which("jq")).parent),
                "BEFORE": base,
                "GITHUB_REPOSITORY": "owner/repo",
                "GITHUB_OUTPUT": str(result),
                "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
            },
            check=True,
        )
        return result.read_text().strip() == "tested=true"

    assert not reused()  # A one-parent push has no matching merge.
    _git(tmp_path, "checkout", "main")
    _git(tmp_path, "merge", "--no-ff", "-m", "merge", "pr")
    assert reused()
    assert not reused(head_sha=ZERO_SHA)
    assert not reused(display_title=f"PR 42 on {ZERO_SHA}")
    assert not reused(conclusion="failure")
    (tmp_path / "file").write_text("changed during the merge")
    _git(tmp_path, "commit", "-am", "modified merge", "--amend")
    assert not reused()
