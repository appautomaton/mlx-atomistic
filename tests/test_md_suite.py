from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from mlx_atomistic.artifacts import load_prepared_mlx_artifact
from mlx_atomistic.benchmarks._host_provenance import collect_host_provenance
from mlx_atomistic.benchmarks._paths import REFERENCE_INPUTS_ROOT
from mlx_atomistic.benchmarks._reference_inputs import default_reference_input_path
from mlx_atomistic.benchmarks.md_suite import (
    STAGE_PROFILE_SCHEMA,
    SUITE_SCHEMA,
    _route_stage,
    case_inventory,
    compare_suites,
    load_case_registry,
    main,
    profile_suite,
    resolve_cases,
    run_suite,
)
from mlx_atomistic.benchmarks.tip3p_water import (
    TIP3P_DENSITY_G_CM3,
    build_tip3p_water_box,
)
from mlx_atomistic.prep.io import save_prepared_system
from scripts import prepare_openmm_dhfr_explicit


def test_md_suite_registry_defines_local_acceptance_pair_and_release_cases():
    registry = load_case_registry()

    local = resolve_cases(registry=registry, suite="local")
    release = resolve_cases(registry=registry, suite="release")

    assert [case.case_id for case in local] == ["dhfr-5dfr-pme", "jac-94k-pme"]
    assert [case.role for case in local] == ["non_regression", "improvement"]
    assert {case.case_id for case in release} >= {
        "tip3p-water-30k",
        "tip3p-water-90k",
        "apoa1-pme",
        "gpcrmd-729-pme",
    }
    assert len({case.fingerprint for case in release}) == len(release)
    gpcrmd = next(case for case in release if case.case_id == "gpcrmd-729-pme")
    assert gpcrmd.neighbor_backend == "mlx_interaction32"


def test_md_suite_inventory_reports_prepared_artifact_availability(tmp_path: Path):
    registry_path = tmp_path / "cases.json"
    prepared = tmp_path / "results" / "case" / "prepared"
    prepared.mkdir(parents=True)
    (prepared / "prepared_system.json").write_text("{}")
    (prepared / "prepared_system.npz").write_bytes(b"npz")
    registry_path.write_text(
        json.dumps(
            {
                "schema": "mlx_atomistic.md_suite_cases.v1",
                "suites": {"local": ["case"]},
                "cases": [
                    {
                        "id": "case",
                        "description": "test",
                        "prepared_path": "results/case/prepared",
                        "expected_atom_count": 12,
                        "tier": "local",
                        "role": "improvement",
                        "neighbor_backend": "mlx_cell_tiles",
                        "features": ["pme"],
                        "preparation_command": "uv run prepare",
                    }
                ],
            }
        )
    )

    inventory = case_inventory(repo_root=tmp_path, registry_path=registry_path)

    assert inventory["cases"][0]["available"] is True


def test_md_suite_runner_persists_medians_and_contracts(tmp_path: Path):
    calls = []
    events = []

    def fake_host():
        events.append("host")
        return _host()

    def fake_runner(**kwargs):
        calls.append(kwargs)
        events.append(kwargs["out"].stem)
        prepared = str(kwargs["prepared"])
        atom_count = 23558 if "dhfr-npt-closure" in prepared else 94232
        repeat = len(calls)
        seconds_per_step = 0.1 + 0.001 * (repeat % 3)
        return {
            "passed": True,
            "blockers": [],
            "atom_count": atom_count,
            "hardware": {"machine": "arm64"},
            "runtime": {"mlx_version": "test", "default_device": "gpu"},
            "neighbor": {
                "measured_rebuild_wall_seconds": 0.01,
                "measured_rebuild_count": 20 + repeat,
            },
            "timings": {"seconds_per_measured_step": seconds_per_step},
            "throughput": {"ns_per_day": 100.0 / seconds_per_step},
        }

    out = tmp_path / "suite.json"
    payload = run_suite(
        repo_root=Path.cwd(),
        out=out,
        repeats=3,
        warmup_steps=2,
        measured_steps=4,
        runner=fake_runner,
        host_reader=fake_host,
    )

    assert payload["schema"] == SUITE_SCHEMA
    assert payload["passed"] is True
    assert [row["case_id"] for row in payload["cases"]] == [
        "dhfr-5dfr-pme",
        "jac-94k-pme",
    ]
    assert all(row["sample_count"] == 3 for row in payload["cases"])
    assert all(row["rehearsal_passed"] for row in payload["cases"])
    assert all(row["relative_timing_spread"] < 0.10 for row in payload["cases"])
    assert all(row["contract_fingerprint"] for row in payload["cases"])
    assert len(calls) == 8
    assert [call["steps"] for call in calls if call["out"].name == "rehearsal.json"] == [
        75,
        75,
    ]
    assert {call["neighbor_backend"] for call in calls} == {"mlx_interaction32"}
    # Host reads sit between runner calls, so no timed interval contains one.
    assert events == 2 * [
        "rehearsal",
        "host",
        "repeat-01",
        "host",
        "repeat-02",
        "host",
        "repeat-03",
        "host",
    ]
    assert payload["cases"][0]["measured_rebuild_count_samples"] == [22, 23, 24]
    assert payload["cases"][0]["host_observations"] == 4 * [_observation()]
    assert json.loads(out.read_text())["passed"] is True


def test_md_suite_runner_blocks_unstable_timing_samples(tmp_path: Path):
    timings = iter((0.1, 0.1, 0.14, 0.1))

    def fake_runner(**kwargs):
        seconds_per_step = next(timings)
        return {
            "passed": True,
            "blockers": [],
            "atom_count": 23558,
            "hardware": {"machine": "arm64"},
            "runtime": {"mlx_version": "test", "default_device": "gpu"},
            "timings": {"seconds_per_measured_step": seconds_per_step},
            "throughput": {"ns_per_day": 100.0 / seconds_per_step},
        }

    payload = run_suite(
        repo_root=Path.cwd(),
        out=tmp_path / "unstable.json",
        case_ids=("dhfr-5dfr-pme",),
        repeats=3,
        warmup_steps=2,
        measured_steps=4,
        runner=fake_runner,
        host_reader=_host,
    )

    assert payload["passed"] is False
    assert payload["cases"][0]["relative_timing_spread"] == pytest.approx(0.4)
    assert any(
        blocker.startswith("timing_spread_exceeded:") for blocker in payload["cases"][0]["blockers"]
    )


def test_md_stage_profile_keeps_clean_throughput_separate_from_stage_attribution(
    tmp_path: Path,
):
    calls = []

    def fake_runner(**kwargs):
        calls.append(kwargs)
        instrumented = kwargs["runtime_profile"]
        route_profile = (
            {
                "instrumented_wall_seconds": 10.0,
                "accounted_route_seconds": 9.0,
                "residual_seconds": 1.0,
                "reconciled": True,
                "routes": {
                    "direct_spatial_tiles": {
                        "wall_seconds": 4.0,
                        "completion_seconds": 3.8,
                        "graph_and_host_seconds": 0.2,
                    },
                    "neighbor_update_rebuild": {
                        "wall_seconds": 3.0,
                        "completion_seconds": 2.0,
                        "graph_and_host_seconds": 1.0,
                    },
                    "composite_constraints_position": {
                        "wall_seconds": 2.0,
                        "completion_seconds": 1.8,
                        "graph_and_host_seconds": 0.2,
                    },
                },
            }
            if instrumented
            else {}
        )
        return {
            "passed": True,
            "blockers": [],
            "atom_count": 23558,
            "hardware": {"machine": "arm64"},
            "runtime": {"mlx_version": "test", "default_device": "gpu"},
            "timings": {
                "seconds_per_measured_step": 0.2 if instrumented else 0.1,
            },
            "throughput": {"ns_per_day": 50.0 if instrumented else 100.0},
            "state": {
                "potential_energy_kj_mol": -1.0,
                "kinetic_energy_kj_mol": 1.0,
                "total_energy_kj_mol": 0.0,
                "temperature_k": 300.0,
                "constraint_max_error_angstrom": 1.0e-7,
            },
            "route_profile": route_profile,
        }

    out = tmp_path / "profile.json"
    payload = profile_suite(
        repo_root=Path.cwd(),
        out=out,
        case_ids=("dhfr-5dfr-pme",),
        warmup_steps=2,
        measured_steps=4,
        runner=fake_runner,
    )

    assert payload["schema"] == STAGE_PROFILE_SCHEMA
    assert payload["passed"] is True
    assert [call["runtime_profile"] for call in calls] == [False, True]
    row = payload["cases"][0]
    assert row["clean_seconds_per_step"] == 0.1
    assert row["instrumentation_slowdown_ratio"] == 2.0
    assert row["dominant_stage"] == "direct_nonbonded"
    assert row["stages"][0]["instrumented_wall_fraction"] == pytest.approx(0.4)
    assert payload["cross_case_stage_ranking"][0]["stage"] == "direct_nonbonded"
    assert (
        json.loads(out.read_text())["profile_semantics"][
            "instrumented_preserves_lazy_force_schedule"
        ]
        is False
    )


@pytest.mark.parametrize(
    "route_name",
    ("direct_spatial_tiles", "direct_lj_screened_coulomb", "direct_interaction32"),
)
def test_md_stage_profile_classifies_every_direct_nonbonded_route(route_name):
    assert _route_stage(route_name) == "direct_nonbonded"


def test_md_suite_comparison_requires_5dfr_non_regression_and_jac_improvement():
    baseline = _suite_payload(five_seconds=1.0, jac_seconds=2.0, commit="baseline")
    candidate = _suite_payload(five_seconds=1.01, jac_seconds=1.8, commit="candidate")

    comparison = compare_suites(baseline, candidate)

    assert comparison["passed"] is True
    speedups = {row["case_id"]: row["speedup_fraction"] for row in comparison["cases"]}
    assert speedups["dhfr-5dfr-pme"] == pytest.approx(1.0 / 1.01 - 1.0)
    assert speedups["jac-94k-pme"] == pytest.approx(2.0 / 1.8 - 1.0)

    regressed = _suite_payload(five_seconds=1.1, jac_seconds=1.8, commit="candidate")
    failed = compare_suites(baseline, regressed)
    assert failed["passed"] is False
    assert "dhfr-5dfr-pme:regression" in failed["blockers"]


def test_duplicate_case_cannot_overwrite_a_failed_repeat(tmp_path):
    ids = ("dhfr-5dfr-pme", "jac-94k-pme", "jac-94k-pme")
    with pytest.raises(ValueError, match="duplicate"):
        run_suite(
            repo_root=tmp_path,
            out=tmp_path / "suite.json",
            case_ids=ids,
            runner=lambda **kw: pytest.fail("started an ambiguous workload"),
        )
    assert not list(tmp_path.iterdir())
    for arm in ("baseline", "candidate"):
        pair = {
            "baseline": _suite_payload(five_seconds=1.0, jac_seconds=2.0, commit="before"),
            "candidate": _suite_payload(five_seconds=1.0, jac_seconds=1.0, commit="after"),
        }
        cases = pair[arm]["cases"]
        cases.insert(1, {**cases[1], "passed": False})
        result = compare_suites(**pair)
        assert not result["passed"]
        assert f"duplicate_case_id:{arm}:jac-94k-pme" in result["blockers"]
        assert all(row["speedup_fraction"] is None for row in result["cases"])


@pytest.mark.parametrize(
    "field",
    [
        "hardware",
        "runtime",
        "contract_fingerprint",
        "prepared_fingerprint",
        "chip",
        "power_source",
        "power_mode",
    ],
)
def test_two_unknown_values_do_not_prove_matching_conditions(field):
    pair = [
        _suite_payload(five_seconds=1.0, jac_seconds=cost, commit=str(cost)) for cost in (2.0, 1.0)
    ]
    for run in pair:
        row = run["cases"][1]
        if field in row:
            del row[field]
        else:
            for reading in row["host_observations"]:
                reading[field] = "unknown"
    result = compare_suites(*pair)
    assert not result["passed"]
    assert not result["cases"][1]["eligible"]
    assert result["cases"][1]["speedup_fraction"] is None


def test_incompatible_repeat_contract_cannot_report_an_eligible_row():
    before = _suite_payload(five_seconds=1.0, jac_seconds=2.0, commit="before")
    after = _suite_payload(five_seconds=1.0, jac_seconds=1.0, commit="after")
    after["repeats"] = 4
    result = compare_suites(before, after)
    assert "repeats_mismatch" in result["blockers"]
    assert all(row["status"] == "blocked" for row in result["cases"])
    assert all(row["speedup_fraction"] is None for row in result["cases"])


@pytest.mark.parametrize(
    ("name", "changed"),
    [
        ("chip", "Apple M4 Max"),
        ("power_source", "Battery Power"),
        ("power_mode", "low_power"),
        ("thermal_pressure", "1"),
    ],
)
def test_md_suite_comparison_blocks_different_host_conditions(name, changed):
    baseline = _suite_payload(five_seconds=1.0, jac_seconds=2.0, commit="baseline")
    candidate = _suite_payload(
        five_seconds=1.0, jac_seconds=1.0, commit="candidate", **{name: changed}
    )

    comparison = compare_suites(baseline, candidate)

    assert comparison["status"] == "failed"
    assert comparison["blockers"] == ["dhfr-5dfr-pme:ineligible", "jac-94k-pme:ineligible"]
    for row in comparison["cases"]:
        assert row["status"] == "blocked"
        assert row["blockers"] == [f"{name}_mismatch"]
        assert row["speedup_fraction"] is None
        assert row["diagnostic_speedup_fraction"] is None
        assert row["host_conditions"]["candidate"][name] == changed


def test_md_suite_comparison_keeps_legacy_reports_as_diagnostics():
    baseline = _suite_payload(five_seconds=1.0, jac_seconds=2.0, commit="baseline")
    candidate = _suite_payload(five_seconds=1.0, jac_seconds=1.0, commit="candidate")
    for row in baseline["cases"]:
        del row["host_observations"], row["measured_rebuild_count_samples"]

    comparison = compare_suites(baseline, candidate)

    assert comparison["passed"] is False
    assert comparison["status"] == "diagnostic_only"
    assert comparison["blockers"] == [
        "dhfr-5dfr-pme:diagnostic_only",
        "jac-94k-pme:diagnostic_only",
    ]
    jac = comparison["cases"][1]
    assert jac["eligible"] is False
    assert jac["speedup_fraction"] is None
    assert jac["diagnostic_speedup_fraction"] == pytest.approx(1.0)
    assert jac["blockers"] == [
        "chip_not_recorded:baseline",
        "power_mode_not_recorded:baseline",
        "power_source_not_recorded:baseline",
        "thermal_pressure_not_recorded:baseline",
    ]
    assert jac["measured_rebuild_counts"] == {"baseline": None, "candidate": [20, 21, 22]}


def test_md_suite_comparison_never_lets_a_gap_hide_a_failure():
    baseline = _suite_payload(five_seconds=1.0, jac_seconds=2.0, commit="baseline")
    candidate = _suite_payload(five_seconds=1.1, jac_seconds=1.0, commit="candidate")
    five, jac = candidate["cases"]

    # One unknown value leaves the evidence incomplete.
    jac["host_observations"][1] = _observation(power_mode=None)
    comparison = compare_suites(baseline, candidate)
    assert comparison["status"] == "failed"
    assert comparison["blockers"] == ["dhfr-5dfr-pme:regression", "jac-94k-pme:diagnostic_only"]
    assert comparison["cases"][1]["blockers"] == ["power_mode_not_recorded:candidate"]

    # The values that remain still disagree with the baseline.
    low_power = _observation(power_mode="low_power")
    jac["host_observations"] = [*3 * [low_power], _observation(power_mode="")]
    row = compare_suites(baseline, candidate)["cases"][1]
    assert row["status"] == "blocked"
    assert "power_mode_mismatch" in row["blockers"]

    # A changed condition blocks the row even in a report marked as passed.
    jac["host_observations"] = [*3 * [_observation()], low_power]
    row = compare_suites(baseline, candidate)["cases"][1]
    assert row["status"] == "blocked"
    assert row["blockers"] == ["power_mode_changed_between_repeats:candidate"]
    assert five["passed"] is jac["passed"] is True


@pytest.mark.parametrize("arm", ["baseline", "candidate"])
@pytest.mark.parametrize("count", [1, 3, 5])
def test_md_suite_comparison_blocks_an_incomplete_observation_series(arm, count):
    pair = {
        "baseline": _suite_payload(five_seconds=1.0, jac_seconds=2.0, commit="baseline"),
        "candidate": _suite_payload(five_seconds=1.0, jac_seconds=1.0, commit="candidate"),
    }
    five, jac = pair[arm]["cases"]
    # Every value that is left matches, so only the length shows the loss.
    jac["host_observations"] = count * [_observation()]

    comparison = compare_suites(**pair)

    assert comparison["status"] == "failed"
    assert comparison["blockers"] == ["jac-94k-pme:ineligible"]
    row = comparison["cases"][1]
    assert row["status"] == "blocked"
    assert row["blockers"] == [f"host_observations_incomplete:{arm}"]
    assert row["speedup_fraction"] is row["diagnostic_speedup_fraction"] is None

    # An empty series is missing evidence, and a conflict still shows beside a short one.
    jac["host_observations"] = []
    assert compare_suites(**pair)["cases"][1]["status"] == "diagnostic_only"
    jac["host_observations"] = [_observation(chip="Apple M4 Max", power_mode=None)]
    assert compare_suites(**pair)["cases"][1]["blockers"] == [
        "chip_mismatch",
        f"host_observations_incomplete:{arm}",
        f"power_mode_not_recorded:{arm}",
    ]
    assert five["host_observations"] == 4 * [_observation()]


def test_md_suite_comparison_accepts_hosts_without_a_thermal_reading():
    pair = [
        _suite_payload(five_seconds=1.0, jac_seconds=seconds, commit=commit, thermal_pressure=None)
        for seconds, commit in ((2.0, "baseline"), (1.8, "candidate"))
    ]
    pair[1]["cases"][1]["measured_rebuild_count_samples"] = [30, 31, 32]

    comparison = compare_suites(*pair)

    assert comparison["passed"] is True
    jac = comparison["cases"][1]
    assert jac["host_conditions"]["baseline"] == _observation(thermal_pressure=None)
    # Different rebuild counts explain a timing. They do not block it.
    assert jac["measured_rebuild_counts"] == {
        "baseline": [20, 21, 22],
        "candidate": [30, 31, 32],
    }


@pytest.mark.parametrize(
    ("setting", "expected"),
    [
        ("powermode 0", "automatic"),
        ("lowpowermode 1", "low_power"),
        ("powermode 2", "high_power"),
        ("powermode 7", None),
        ("lowpowermode 0\n powermode 1", None),
        ("sleep 1", None),
    ],
)
def test_md_suite_records_the_active_power_profile(tmp_path: Path, setting, expected):
    def commands(command):
        outputs = {
            ("system_profiler", "SPHardwareDataType"): (
                "    Chip: Apple M5 Max\n    Serial Number (system): PRIVATE\n"
            ),
            ("pmset", "-g", "batt"): "Now drawing from 'Battery Power'\n",
            ("pmset", "-g", "custom"): f"Battery Power:\n {setting}\nAC Power:\n powermode 0\n",
        }
        if command not in outputs:
            return {"status": "blocked", "error": "unavailable"}
        return {"status": "ok", "stdout": outputs[command]}

    out = tmp_path / "battery.json"
    payload = run_suite(
        repo_root=Path.cwd(),
        out=out,
        case_ids=("dhfr-5dfr-pme",),
        runner=_steady_runner,
        host_reader=partial(collect_host_provenance, commands),
    )

    assert payload["passed"] is True
    assert payload["cases"][0]["host_observations"] == 4 * [
        _observation(power_source="Battery Power", power_mode=expected, thermal_pressure=None)
    ]
    assert "PRIVATE" not in out.read_text()


def test_md_suite_run_stops_when_the_active_power_mode_changes(tmp_path: Path):
    unplugged = _observation(power_source="Battery Power", power_mode="low_power")
    readings = iter(
        (_host(), _host(), {**_host(), "power_source": "Battery Power", "low_power_mode": 1})
    )

    payload = run_suite(
        repo_root=Path.cwd(),
        out=tmp_path / "unplugged.json",
        case_ids=("dhfr-5dfr-pme",),
        runner=_steady_runner,
        host_reader=lambda: next(readings),
    )

    row = payload["cases"][0]
    assert payload["passed"] is False
    assert row["sample_count"] == 2
    assert row["blockers"] == [
        "power_mode_changed_between_repeats",
        "power_source_changed_between_repeats",
    ]
    assert row["host_observations"] == [_observation(), _observation(), unplugged]


@pytest.mark.parametrize(
    ("host", "repeats", "exit_code", "status"),
    [
        ("known", 3, 0, "passed"),
        ("unknown", 3, 2, "diagnostic_only"),
        ("known", 1, 2, "diagnostic_only"),
    ],
)
def test_md_suite_run_reports_feed_the_compare_command(
    tmp_path: Path, capsys, host, repeats, exit_code, status
):
    for case in resolve_cases(registry=load_case_registry(), suite="local"):
        prepared = tmp_path / case.prepared_path
        prepared.mkdir(parents=True)
        (prepared / "prepared_system.json").write_text("{}")
        np.savez(prepared / "prepared_system.npz", n_atoms=case.expected_atom_count)
    paths = [tmp_path / "baseline.json", tmp_path / "candidate.json"]
    for path, seconds in zip(paths, (0.2, 0.1), strict=True):
        payload = run_suite(
            repo_root=tmp_path,
            out=path,
            repeats=repeats,
            runner=partial(_steady_runner, seconds=seconds),
            host_reader=_host if host == "known" else dict,
        )
        assert payload["passed"] is True
        if repeats == 1:
            assert all(row["relative_timing_spread"] is None for row in payload["cases"])

    code = main(["compare", "--baseline", str(paths[0]), "--candidate", str(paths[1])])

    comparison = json.loads(capsys.readouterr().out)
    assert code == exit_code
    assert comparison["status"] == status
    if repeats == 1:
        for row in comparison["cases"]:
            assert row["blockers"] == ["single_repeat_no_spread"]
            assert row["speedup_fraction"] is None
    field = "speedup_fraction" if status == "passed" else "diagnostic_speedup_fraction"
    assert [row[field] for row in comparison["cases"]] == pytest.approx([1.0, 1.0])


def test_tip3p_water_builder_is_deterministic_neutral_and_production_admissible(
    tmp_path: Path,
):
    first = build_tip3p_water_box(grid_shape=(2, 2, 2), mesh_shape=(8, 8, 8), seed=7)
    second = build_tip3p_water_box(grid_shape=(2, 2, 2), mesh_shape=(8, 8, 8), seed=7)

    assert first.atom_count == 24
    assert first.constraints.shape == (24, 2)
    assert first.molecule_ids.shape == (24,)
    assert np.array_equal(first.positions, second.positions)
    assert float(np.sum(first.charges, dtype=np.float64)) == pytest.approx(0.0, abs=1e-6)
    assert first.metadata.source["density_g_cm3"] == TIP3P_DENSITY_G_CM3
    assert first.metadata.pme_config["assignment_order"] == 5
    assert first.metadata.pme_config["background_policy"] == "reject_non_neutral"

    artifact_dir = tmp_path / "prepared"
    save_prepared_system(first, artifact_dir)
    artifact = load_prepared_mlx_artifact(artifact_dir, require_production=True)
    assert artifact.atom_count == 24
    assert artifact.molecule_ids.shape == (24,)


def test_apoa1_preparation_contract_uses_official_openmm_fixture():
    spec = prepare_openmm_dhfr_explicit.APOA1_SPEC

    assert spec.case_id == "apoa1-pme"
    assert spec.source_pdb == default_reference_input_path(
        "openmm/8.5.1/apoa1.pdb", root=REFERENCE_INPUTS_ROOT
    )
    assert spec.default_out == Path("results/md-benchmarks/apoa1/prepared")
    assert spec.force_field_files == (
        "amber14/protein.ff14SB.xml",
        "amber14/lipid17.xml",
        "amber14/tip3p.xml",
    )
    assert "TIP" in spec.water_residue_names
    assert "POP" in spec.lipid_residue_names


def _host() -> dict:
    """Return shared reader output, including one field the suite must ignore."""

    return {
        "chip": "Apple M5 Max",
        "power_source": "AC Power",
        "low_power_mode": 0,
        "thermal_pressure": "0",
        "model_identifier": "ignored",
    }


def _observation(**changes: str | None) -> dict:
    return {
        "chip": "Apple M5 Max",
        "power_source": "AC Power",
        "power_mode": "automatic",
        "thermal_pressure": "0",
        **changes,
    }


def _steady_runner(*, seconds: float = 0.1, **kwargs) -> dict:
    return {
        "passed": True,
        "blockers": [],
        "atom_count": 23558 if "dhfr-npt-closure" in str(kwargs["prepared"]) else 94232,
        "hardware": {"machine": "arm64"},
        "runtime": {"mlx_version": "test", "default_device": "gpu"},
        "timings": {"seconds_per_measured_step": seconds},
        "throughput": {"ns_per_day": 1.0 / seconds},
    }


def _suite_payload(
    *, five_seconds: float, jac_seconds: float, commit: str, **host_changes: str | None
) -> dict:
    observed = {
        "host_observations": [_observation(**host_changes) for _ in range(4)],
        "measured_rebuild_count_samples": [20, 21, 22],
    }
    return {
        "schema": SUITE_SCHEMA,
        "commit": commit,
        "repeats": 3,
        "warmup_steps": 10,
        "measured_steps": 75,
        "rehearsal_steps": 75,
        "maximum_relative_spread": 0.10,
        "neighbor_backend": "mlx_cell_tiles",
        "cases": [
            {
                "case_id": "dhfr-5dfr-pme",
                "passed": True,
                "contract_fingerprint": "five",
                "prepared_fingerprint": "five-input",
                "hardware": {"machine": "arm64"},
                "runtime": {"mlx_version": "test", "default_device": "gpu"},
                "median_seconds_per_step": five_seconds,
                **json.loads(json.dumps(observed)),
            },
            {
                "case_id": "jac-94k-pme",
                "passed": True,
                "contract_fingerprint": "jac",
                "prepared_fingerprint": "jac-input",
                "hardware": {"machine": "arm64"},
                "runtime": {"mlx_version": "test", "default_device": "gpu"},
                "median_seconds_per_step": jac_seconds,
                **json.loads(json.dumps(observed)),
            },
        ],
    }
