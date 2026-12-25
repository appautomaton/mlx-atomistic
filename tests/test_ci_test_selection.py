"""Unit, synthetic Git record, and history replay tests for scripts/select_ci_tests.py."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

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
    # 69 baseline candidate files at 934cee8 + this selector test + synthetic new QC test.
    assert len(plan.selected_tests) == 71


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
                ("100644", "100644", "M", "docs/roadmap.md"),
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
            "src/mlx_atomistic/doc_only.py",
            '"""Mentions `QCForceTerm` and mlx_atomistic.qc in prose."""\nx = 1\n',
            False,
        ),
    ],
)
def test_consumer_drift_guard_catches_new_consumers_and_ignores_docstrings(
    repo_tracked,
    new_path: str,
    snippet: str,
    should_flag: bool,
) -> None:
    modes, loader = repo_tracked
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
    assert "Proposed scope: `narrow`" in summary_md
    assert "Executed scope: `broad`" in summary_md
    assert "MLX CPU cache status: `exact`" in summary_md


def test_replay_pr163_pr164_and_recent_main_merges() -> None:
    if sel._rev_parse_hex(ROOT, "934cee8~20^{commit}") is None:
        pytest.skip("requires at least 20 commits of main history")

    plan_163 = sel.plan_local_diff(ROOT, "6610ad1^1", "6610ad1")
    assert plan_163.proposed_scope == "broad"

    plan_164 = sel.plan_local_diff(ROOT, "934cee8^1", "934cee8")
    assert plan_164.proposed_scope == "narrow", plan_164.reason
    assert "tests/test_qc_tda_close_roots.py" in plan_164.selected_tests
    assert len(plan_164.selected_tests) == 69

    revs = _git(ROOT, "rev-list", "--first-parent", "-n", "20", "934cee8").splitlines()
    narrow_shas = [
        rev[:7]
        for rev in revs
        if sel.plan_local_diff(ROOT, f"{rev}^1", rev).proposed_scope == "narrow"
    ]
    assert narrow_shas == ["934cee8", "41cd918", "54ca559", "de3df4c", "2e334a3"]
