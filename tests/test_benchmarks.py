import builtins
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.benchmarks import (
    NORMALIZED_BENCHMARK_FIELDS,
    cadence_sensitivity,
    charged_pme,
    dft_geometry,
    dft_nonlocal,
    dft_operator,
    dft_pseudopotential,
    dft_relaxation,
    dft_scf,
    dft_solver,
    dft_spin_kpoints,
    dhfr,
    ewald_reference,
    lj_md,
    md_acceleration,
    md_performance,
    mm_force_terms,
    neighbor_nonbonded_parity,
    normalize_benchmark_row,
    phase3_physics,
    pme_performance,
    same_workload_compare,
    stability,
    validation_gauntlet,
)
from mlx_atomistic.constraints import SettleWaterConstraints

ROOT = Path(__file__).resolve().parents[1]
def _load_script_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    root_str = str(ROOT)
    inserted = root_str not in sys.path
    if inserted:
        sys.path.insert(0, root_str)
    try:
        spec.loader.exec_module(module)
    finally:
        if inserted and root_str in sys.path:
            sys.path.remove(root_str)
    return module


_EXPLICIT_PREP_PATH = ROOT / "scripts" / "prepare_openmm_dhfr_explicit.py"
_EXPLICIT_PREP = _load_script_module("prepare_openmm_dhfr_explicit_under_test", _EXPLICIT_PREP_PATH)
_OPENMM_BENCH_PATH = ROOT / "scripts" / "benchmark_openmm_opencl.py"
_OPENMM_BENCH = _load_script_module("benchmark_openmm_opencl_under_test", _OPENMM_BENCH_PATH)
_OPENMM_DHFR_BENCH_PATH = ROOT / "scripts" / "benchmark_openmm_dhfr.py"
_OPENMM_DHFR_BENCH = _load_script_module(
    "benchmark_openmm_dhfr_under_test", _OPENMM_DHFR_BENCH_PATH
)
_LAMMPS_BENCH_PATH = ROOT / "scripts" / "benchmark_lammps_opencl.py"
_LAMMPS_BENCH = _load_script_module("benchmark_lammps_opencl_under_test", _LAMMPS_BENCH_PATH)
_M5MAX_BENCH_PATH = ROOT / "scripts" / "benchmark_m5max_reference.py"
_M5MAX_BENCH = _load_script_module(
    "benchmark_m5max_reference_cli_under_test", _M5MAX_BENCH_PATH
)


def _block_openmm_imports(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Intercept imports of openmm in-process without spawning a subprocess."""

    attempted: list[str] = []
    for name in list(sys.modules):
        if name == "openmm" or name.startswith("openmm."):
            monkeypatch.delitem(sys.modules, name, raising=False)
    real_import = builtins.__import__

    def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "openmm" or name.startswith("openmm."):
            attempted.append(name)
            raise ImportError("synthetic missing openmm")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)
    return attempted


def test_benchmark_documentation_has_one_index_and_decision_ledgers():
    index = (ROOT / "docs/benchmarks/README.md").read_text()
    md_ledger = (ROOT / "docs/benchmarks/md-performance-decisions-m5max.md").read_text()
    dft_ledger = (
        ROOT / "docs/benchmarks/dft-performance-decisions-m5max.md"
    ).read_text()

    assert "Active Performance and Decisions" in index
    assert "MD Performance Decision Ledger" in md_ledger
    assert "8899994" in md_ledger
    assert "DFT Performance Decision Ledger" in dft_ledger
    assert "59.231 s" in dft_ledger
    assert "Reference engines never enter" in index
    assert "position-balanced" in md_ledger


def test_constraint_inventory_accepts_topology_recovered_settle():
    constraints = SettleWaterConstraints(
        [(0, 1, 2)],
        oh_distance=0.9572,
        hh_distance=1.5139,
    )

    complete = charged_pme._constraint_route_inventory(
        constraints,
        water_atom_count=3,
        molecule_ids_present=False,
    )
    incomplete = charged_pme._constraint_route_inventory(
        constraints,
        water_atom_count=6,
        molecule_ids_present=False,
    )

    assert complete["pair_count_matches"] is True
    assert complete["performance_eligible"] is True
    assert incomplete["performance_eligible"] is False


def _assert_normalized_payload(payload, *, timing_metric, status="ok"):
    for field in NORMALIZED_BENCHMARK_FIELDS:
        assert field in payload
    assert payload["engine"] == "mlx_atomistic"
    assert payload["timing_metric"] == timing_metric
    assert payload["status"] == status
    assert payload["command"].startswith("uv run python -m mlx_atomistic.benchmarks.")
    assert "runtime" in payload
    assert "hardware" in payload
    assert "commit" in payload


def _assert_normalized_row(row, *, benchmark_name, timing_metric):
    assert row["engine"] == "mlx_atomistic"
    assert row["benchmark_name"] == benchmark_name
    assert row["timing_metric"] == timing_metric
    assert row["timing_value"] == row[timing_metric]
    assert row["status"] in {"ok", "failed", "blocked"}
    assert "system" in row
    assert "atom_count" in row


def _assert_reference_payload(payload, *, engine, benchmark_name, timing_metric):
    for field in NORMALIZED_BENCHMARK_FIELDS:
        assert field in payload
    assert payload["engine"] == engine
    assert payload["benchmark_name"] == benchmark_name
    assert payload["timing_metric"] == timing_metric
    assert payload["status"] in {"ok", "failed", "blocked", "diagnostic"}
    assert payload["command"].startswith("uv run python scripts/")
    assert "runtime" in payload
    assert "hardware" in payload
    assert "commit" in payload


def test_charged_pme_tile_mask_occupancy_counts_empty_rows_and_columns():
    occupancy = charged_pme._tile_mask_occupancy(
        [
            [524545, 0],
            [255, 0],
        ],
        [
            [0, 1],
            [0, 2],
        ],
        block_size=8,
    )

    assert occupancy == {
        "right_column_count": 16,
        "empty_right_column_count": 6,
        "empty_right_column_fraction": 0.375,
        "right_column_member_count_histogram": {
            "0": 6,
            "1": 9,
            "2": 1,
            "3": 0,
            "4": 0,
            "5": 0,
            "6": 0,
            "7": 0,
            "8": 0,
        },
        "left_row_count": 16,
        "empty_left_row_count": 12,
        "empty_left_row_fraction": 0.75,
        "subdivision_4x4_tile_count": 3,
        "subdivision_4x4_padded_lane_count": 48,
        "subdivision_4x4_active_lane_fraction": 11 / 48,
        "subdivision_4x4_force_group_count": 1,
    }

    execution_occupancy = charged_pme._tile_mask_occupancy(
        [[33]],
        [[0, 1]],
        block_size=4,
    )
    assert execution_occupancy == {
        "right_column_count": 4,
        "empty_right_column_count": 2,
        "empty_right_column_fraction": 0.5,
        "right_column_member_count_histogram": {
            "0": 2,
            "1": 2,
            "2": 0,
            "3": 0,
            "4": 0,
        },
        "left_row_count": 4,
        "empty_left_row_count": 2,
        "empty_left_row_fraction": 0.5,
    }


def _assert_mlx_comparison_fields(row, *, pair_id, metric_family):
    assert row["comparison_pair_id"] == pair_id
    assert row["comparison_role"] == "mlx"
    assert row["comparison_metric_family"] == metric_family
    assert row["comparison_command"].startswith("uv run python -m mlx_atomistic.benchmarks.")
    assert row["comparison_raw_output_path"].startswith(
        "results/same-workload-openmm-comparison/mlx-"
    )


def test_dhfr_and_jac_readiness_require_explicit_inputs():
    implicit = dhfr.readiness_payload(case_spec=dhfr.CASE_SPECS["dhfr-implicit"])
    explicit = dhfr.readiness_payload(case_spec=dhfr.CASE_SPECS[dhfr.AMBER20_JAC_CASE])

    _assert_normalized_payload(implicit, timing_metric="ns_per_day", status="blocked")
    _assert_normalized_payload(explicit, timing_metric="ns_per_day", status="blocked")
    assert implicit["case"] == "dhfr-implicit"
    assert explicit["case"] == "dhfr-amber20-jac-pme"
    assert explicit["benchmark_name"] == "dhfr"
    assert implicit["comparison_pair_id"] == "dhfr-implicit"
    assert explicit["comparison_pair_id"] == "dhfr-amber20-jac-pme"
    assert implicit["solvent_model"] == "implicit"
    assert explicit["solvent_model"] == "explicit"
    assert implicit["electrostatics_model"] == "gbsa_obc"
    assert explicit["electrostatics_model"] == "pme"
    assert implicit["input_status"]["downloads_attempted"] is False
    assert explicit["input_status"]["downloads_attempted"] is False
    assert implicit["atom_count"] is None
    assert explicit["atom_count"] is None
    assert explicit["cell_metadata_available"] is False
    assert "caller-provided DHFR input path" in implicit["blocker"]
    assert "caller-provided DHFR · AMBER20 JAC input path" in explicit["blocker"]


def test_jac_readiness_missing_inputs_fail_closed(tmp_path):
    payload = dhfr.readiness_payload(
        case_spec=dhfr.CASE_SPECS[dhfr.AMBER20_JAC_CASE],
        repo_root=tmp_path,
    )

    _assert_normalized_payload(payload, timing_metric="ns_per_day", status="blocked")
    assert payload["input_status"]["all_inputs_present"] is False
    assert payload["input_status"]["downloads_attempted"] is False
    assert "caller-provided DHFR · AMBER20 JAC input path" in payload["blocker"]


def test_dhfr_implicit_prepare_blocks_without_explicit_inputs():
    payload = dhfr.prepare_payload(case_spec=dhfr.CASE_SPECS["dhfr-implicit"])

    _assert_normalized_payload(payload, timing_metric="ns_per_day", status="blocked")
    assert payload["prepare"] is True
    assert payload["artifact_status"] == "not_attempted"
    assert payload["electrostatics_model"] == "gbsa_obc"
    assert payload["artifact_path"].startswith("results/dhfr-artifacts/")
    assert "caller-provided DHFR input path" in payload["blocker"]


def test_jac_explicit_prepare_reports_amber_or_pme_gate():
    payload = dhfr.prepare_payload(case_spec=dhfr.CASE_SPECS[dhfr.AMBER20_JAC_CASE])

    _assert_normalized_payload(payload, timing_metric="ns_per_day", status="blocked")
    assert payload["prepare"] is True
    assert payload["electrostatics_model"] == "pme"
    assert payload["artifact_path"] == ("results/dhfr-artifacts/dhfr-amber20-jac-pme")
    assert payload["force_term_required_arrays"] == [
        "pme_mesh_shape",
        "pme_alpha",
        "pme_real_cutoff",
        "pme_assignment_order",
        "pme_charge_tolerance",
        "pme_deconvolve_assignment",
        "pme_background_policy",
    ]
    assert payload["artifact_status"] == "not_attempted"
    assert "caller-provided DHFR · AMBER20 JAC input path" in payload["blocker"]


def test_dhfr_implicit_runtime_blocks_without_explicit_inputs():
    payload = dhfr.runtime_payload(
        case_spec=dhfr.CASE_SPECS["dhfr-implicit"],
        steps=1,
    )

    _assert_normalized_payload(payload, timing_metric="ns_per_day", status="blocked")
    assert payload["comparison_pair_id"] == "dhfr-implicit"
    assert payload["step_count"] == 1
    assert payload["runtime_attempted"] is False
    assert payload["runtime_stage"] == "blocked"
    assert payload["runtime_blocker_category"] == "input_absence"
    assert "caller-provided DHFR input path" in payload["blocker"]


def test_jac_explicit_runtime_blocks_without_explicit_inputs():
    payload = dhfr.runtime_payload(
        case_spec=dhfr.CASE_SPECS[dhfr.AMBER20_JAC_CASE],
        steps=1,
    )

    _assert_normalized_payload(payload, timing_metric="ns_per_day", status="blocked")
    assert payload["comparison_pair_id"] == "dhfr-amber20-jac-pme"
    assert payload["step_count"] == 1
    assert payload["runtime_attempted"] is False
    assert payload["runtime_stage"] == "blocked"
    assert payload["runtime_blocker_category"] == "input_absence"
    assert "caller-provided DHFR · AMBER20 JAC input path" in payload["blocker"]


def test_jac_explicit_pme_defaults_to_charged_order_five_contract():
    config = dhfr._default_amber20_jac_pme_config()

    assert config.assignment_order == 5
    assert config.background_policy == "uniform_neutralizing_plasma"
    assert config.mesh_shape == (64, 64, 64)
    assert config.alpha == pytest.approx(0.35)
    assert config.real_cutoff == pytest.approx(9.0)


def test_jac_explicit_pme_cli_requires_caller_provided_jac_inputs():
    args = dhfr._parse_args(["--case", "dhfr-amber20-jac-pme", "--steps", "1", "--json"])

    spec = dhfr._case_spec_from_args(args)

    assert spec.amber_topology_path is None
    assert spec.amber_coordinates_path is None
    assert spec.input_paths == ()
    assert dhfr.CASE_SPECS[dhfr.AMBER20_JAC_CASE].input_paths == ()

    topology = Path("caller/JAC.prmtop")
    coordinates = Path("caller/JAC.inpcrd")
    explicit_args = dhfr._parse_args(
        [
            "--case",
            "dhfr-amber20-jac-pme",
            "--steps",
            "1",
            "--amber-topology",
            str(topology),
            "--amber-coordinates",
            str(coordinates),
            "--json",
        ]
    )

    explicit_spec = dhfr._case_spec_from_args(explicit_args)

    assert explicit_spec.amber_topology_path == topology
    assert explicit_spec.amber_coordinates_path == coordinates
    assert explicit_spec.input_paths == (topology, coordinates)


def test_openmm_5dfr_and_amber20_jac_are_distinct_dhfr_preparations():
    target = dhfr.CASE_SPECS[dhfr.OPENMM_5DFR_CASE]
    jac = dhfr.CASE_SPECS[dhfr.AMBER20_JAC_CASE]

    assert target.case == _EXPLICIT_PREP.CASE_ID
    assert target.input_paths == (dhfr.OPENMM_DHFR_SOLVATED,)
    assert target.force_field_family == "openmm-amber99sb-tip3p"
    assert target.fixture == "openmm_5dfr_amber99sb_tip3p_pme"
    assert jac.input_paths == ()
    assert target.benchmark_name == jac.benchmark_name == "dhfr"
    assert jac.fixture == "amber20_dhfr_jac_pme"
    assert jac.force_field_family == "caller-provided-amber-pme"
    assert target.case != jac.case
    assert target.fixture != jac.fixture


def test_legacy_dhfr_name_for_jac_is_rejected():
    with pytest.raises(SystemExit):
        dhfr._parse_args(["--case", "dhfr-explicit-pme", "--readiness"])


def test_openmm_5dfr_cli_rejects_jac_and_source_substitution():
    default_args = dhfr._parse_args(["--case", dhfr.OPENMM_5DFR_CASE, "--readiness"])

    assert dhfr._case_spec_from_args(default_args) == dhfr.CASE_SPECS[dhfr.OPENMM_5DFR_CASE]

    substituted = dhfr._parse_args(
        [
            "--case",
            dhfr.OPENMM_5DFR_CASE,
            "--primary-structure",
            "synthetic-solvent.pdb",
        ]
    )
    with pytest.raises(ValueError, match="requires exactly"):
        dhfr._case_spec_from_args(substituted)

    jac = dhfr._parse_args(
        [
            "--case",
            dhfr.OPENMM_5DFR_CASE,
            "--amber-topology",
            "JAC.prmtop",
        ]
    )
    with pytest.raises(ValueError, match="does not accept JAC"):
        dhfr._case_spec_from_args(jac)


def test_openmm_5dfr_prep_enforces_source_output_and_molecule_identity(tmp_path, monkeypatch):
    from mlx_atomistic.benchmarks._reference_inputs import ReferenceInputIntegrityError

    # Build expected path from a guaranteed repo-relative path so an absolute
    # MLX_ATOMISTIC_REFERENCE_INPUTS_DIR can never escape tmp_path.
    rel = Path("results/reference-inputs") / _EXPLICIT_PREP.OPENMM_DHFR_SOLVATED_ASSET_ID
    expected = tmp_path / rel
    expected.parent.mkdir(parents=True)
    expected.write_text("CRYST1\n")

    with pytest.raises(ReferenceInputIntegrityError, match="size mismatch"):
        _EXPLICIT_PREP._require_exact_source(tmp_path, rel)

    wrong_symlink = tmp_path / "wrong.pdb"
    wrong_symlink.symlink_to(expected)
    with pytest.raises(ValueError, match="cannot be substituted"):
        _EXPLICIT_PREP._require_exact_source(tmp_path, wrong_symlink)

    monkeypatch.setattr(_EXPLICIT_PREP, "verify_file_against_asset", lambda path, _asset_id: path)
    assert _EXPLICIT_PREP._require_exact_source(tmp_path, rel) == expected
    with pytest.raises(ValueError, match="cannot be substituted"):
        _EXPLICIT_PREP._require_exact_source(tmp_path, Path("JAC.prmtop"))
    assert (
        _EXPLICIT_PREP._results_output_path(
            tmp_path,
            Path("results/selected"),
        )
        == tmp_path / "results/selected"
    )
    with pytest.raises(ValueError, match="results/"):
        _EXPLICIT_PREP._results_output_path(tmp_path, Path("outputs/selected"))

    molecule_ids = _EXPLICIT_PREP._molecule_ids_from_table(
        ((0, 1), (2,), (3, 4)),
        atom_count=5,
    )
    assert molecule_ids.tolist() == [0, 0, 1, 2, 2]
    with pytest.raises(ValueError, match="more than once"):
        _EXPLICIT_PREP._molecule_ids_from_table(((0, 1), (1, 2)), atom_count=3)
    assert _EXPLICIT_PREP._inverse_nanometer_to_inverse_angstrom(
        3.5,
        unit=object(),
    ) == pytest.approx(0.35)


def test_validation_gauntlet_cli_json_and_csv(tmp_path, capsys):
    csv_path = tmp_path / "validation.csv"

    validation_gauntlet.main(
        [
            "--cases-per-term",
            "1",
            "--csv",
            str(csv_path),
            "--json",
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["total_cases"] == 6
    assert payload["summary"]["all_passed"]
    assert len(payload["cases"]) == 6
    assert csv_path.read_text().startswith("case_name,term_name")


def test_stability_cli_json_and_csv_smoke(tmp_path, capsys):
    csv_path = tmp_path / "stability.csv"

    stability.main(
        [
            "--sizes",
            "16",
            "--steps",
            "2",
            "--bonded-steps",
            "2",
            "--dt-values",
            "0.001",
            "--csv",
            str(csv_path),
            "--json",
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["case_count"] == 3
    assert payload["summary"]["nonfinite_cases"] == 0
    assert {case["ensemble"] for case in payload["cases"]} == {"nve", "nvt"}
    assert csv_path.read_text().startswith("case,ensemble")


def test_lj_benchmark_csv_smoke(tmp_path):
    csv_path = tmp_path / "lj.csv"

    lj_md.main(["--particles", "16", "--steps", "1", "--csv", str(csv_path)])

    text = csv_path.read_text()
    assert text.startswith("mode,particles")
    assert "all-pairs" in text
    assert "nvt-dynamic-neighbor" in text


def test_force_term_benchmark_includes_profile_rows():
    results = mm_force_terms.run_benchmark(evaluations=1, particles=16)

    categories = {result.category for result in results}
    assert "bonded-autodiff" in categories
    assert "neighbor-list" in categories
    assert "lj-pair-eval" in categories
    assert "coulomb-direct" in categories
    assert "combined-nonbonded" in categories
    assert "constraints" in categories
    assert "virtual-sites" in categories


def test_shared_benchmark_schema_helper_contract():
    required = set(NORMALIZED_BENCHMARK_FIELDS)
    assert {
        "engine",
        "benchmark_name",
        "fixture",
        "system",
        "atom_count",
        "step_count",
        "evaluation_count",
        "timing_metric",
        "hardware",
        "runtime",
        "finite",
        "status",
        "blocker",
        "command",
        "commit",
        "raw_output_path",
    } <= required


def test_shared_benchmark_schema_maps_legacy_local_fields():
    row = normalize_benchmark_row(
        {
            "case": "legacy-case",
            "test": "fallback-test",
            "steps": 3,
            "evaluations": 4,
            "median_s": 0.25,
        },
        benchmark_name="legacy_benchmark",
        timing_metric="median_s",
    )

    assert row["system"] == "legacy-case"
    assert row["step_count"] == 3
    assert row["evaluation_count"] == 4
    assert row["timing_value"] == 0.25
    assert row["timing_unit"] == "s"
    assert row["status"] == "ok"


def test_force_term_payload_uses_normalized_schema():
    payload = mm_force_terms.build_payload(evaluations=1, particles=16)

    _assert_normalized_payload(payload, timing_metric="ms_per_eval")
    row = payload["cases"][0]
    _assert_normalized_row(
        row,
        benchmark_name="mm_force_terms",
        timing_metric="ms_per_eval",
    )
    assert row["evaluation_count"] == 1
    assert row["atom_count"] > 0
    assert row["category"]


def test_phase3_physics_benchmark_covers_required_feature_rows():
    payload = phase3_physics.build_payload(
        evaluations=1,
        waters=1,
        atoms=4,
        replica_steps=1,
    )

    _assert_normalized_payload(payload, timing_metric="ms_per_eval")
    features = {row["feature"] for row in payload["cases"]}
    assert {
        "virtual_sites",
        "tip4p_ew",
        "gbsa_obc",
        "soft_core_lambda",
        "replica_exchange",
    } <= features
    for row in payload["cases"]:
        _assert_normalized_row(
            row,
            benchmark_name="phase3_physics",
            timing_metric="ms_per_eval",
        )
        assert row["status"] == "ok"
        assert row["blocker"] is None

    virtual_rows = [row for row in payload["cases"] if row["feature"] == "virtual_sites"]
    assert {row["operation"] for row in virtual_rows} == {
        "reconstruct_positions",
        "redistribute_forces",
    }
    tip4p_row = next(row for row in payload["cases"] if row["feature"] == "tip4p_ew")
    assert tip4p_row["json_csv_status"] == "available"
    _assert_mlx_comparison_fields(
        tip4p_row,
        pair_id="tip4p-ew-water",
        metric_family="ms/eval",
    )
    gbsa_ops = {row["operation"] for row in payload["cases"] if row["feature"] == "gbsa_obc"}
    assert {"obc_pair_accumulation_and_force", "surface_area_term"} <= gbsa_ops
    for gbsa_row in (row for row in payload["cases"] if row["feature"] == "gbsa_obc"):
        _assert_mlx_comparison_fields(
            gbsa_row,
            pair_id="gbsa-obc-small",
            metric_family="ms/eval",
        )
    soft_core = next(row for row in payload["cases"] if row["feature"] == "soft_core_lambda")
    assert soft_core["lambda_evaluation_count"] == 3
    replica = next(row for row in payload["cases"] if row["feature"] == "replica_exchange")
    assert replica["swap_attempts"] == 1
    assert 0.0 <= replica["acceptance_rate"] <= 1.0
    assert replica["history_materialization_count"] > 0


def test_phase3_physics_benchmark_json_and_csv_smoke(tmp_path, capsys):
    csv_path = tmp_path / "phase3.csv"

    phase3_physics.main(
        [
            "--evaluations",
            "1",
            "--waters",
            "1",
            "--atoms",
            "4",
            "--replica-steps",
            "1",
            "--csv",
            str(csv_path),
            "--json",
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["benchmark_name"] == "phase3_physics"
    assert payload["case_count"] >= 7
    assert "replica_exchange" in {row["feature"] for row in payload["cases"]}
    csv_text = csv_path.read_text()
    assert csv_text.startswith("feature,case")
    assert "tip4p_ew" in csv_text


def test_md_acceleration_baseline_schema_reports_neighbor_split(monkeypatch):
    grants = []
    original = md_acceleration._admission.admit

    def record(*args, **kwargs):
        grants.append(kwargs.get("additional_bytes"))
        return original(*args, **kwargs)

    monkeypatch.setattr(md_acceleration._admission, "admit", record)
    payload = md_acceleration.build_payload(
        sizes=(16,),
        backends=("mlx_pairs",),
        evaluations=1,
    )
    assert grants[0] == md_acceleration.estimate_dense_nonbonded_bytes(16)

    row = payload["cases"][0]
    _assert_normalized_payload(payload, timing_metric="ms_per_eval")
    _assert_normalized_row(
        row,
        benchmark_name="md_acceleration",
        timing_metric="ms_per_eval",
    )
    assert payload["benchmark_name"] == "md_acceleration"
    assert "hardware" in payload
    assert row["atom_count"] == 16
    assert row["evaluation_count"] == 1
    assert row["neighbor_build_ms_per_eval"] >= 0.0
    assert row["force_eval_ms_per_eval"] >= 0.0
    assert row["candidate_count"] >= row["compact_pair_count"]
    assert row["candidate_waste_count"] is not None
    assert row["selected_policy"] == "requested:mlx_pairs"
    assert row["representation_kind"] == "pairs"


def test_md_performance_baseline_schema_reports_cadence_and_neighbor_fields():
    payload = md_performance.build_payload(
        sizes=(32,),
        steps=1,
        dt=0.002,
        mode="dynamic-neighbor",
        dense_threshold=1536,
        sample_interval=1,
        diagnostic_interval=1,
        evaluation_interval=1,
        neighbor_check_interval=1,
    )

    row = payload["cases"][0]
    _assert_normalized_payload(payload, timing_metric="steps_per_s")
    _assert_normalized_row(
        row,
        benchmark_name="md_performance",
        timing_metric="steps_per_s",
    )
    assert payload["benchmark_name"] == "md_performance"
    assert "hardware" in payload
    assert payload["platform_evidence"]["product_runtime"] == "mlx_atomistic"
    assert payload["platform_evidence"]["finite_outputs"] is True
    assert "AC5" in payload["platform_evidence"]["acceptance_criteria"]
    assert "G11" in payload["platform_evidence"]["gap_ids"]
    assert row["atom_count"] == 32
    assert row["step_count"] == 1
    _assert_mlx_comparison_fields(
        row,
        pair_id="lj-synthetic-loop",
        metric_family="steps/s",
    )
    assert row["neighbor_candidate_count"] >= row["compact_pair_count"]
    assert row["force_eval_ms_per_step"] >= 0.0
    assert row["sample_interval"] == 1
    assert row["diagnostic_interval"] == 1
    assert row["evaluation_interval"] == 1
    assert row["materialized_frame_count"] >= 1
    assert "diagnostics:1" in row["sync_cadence"]


def test_md_performance_json_output(tmp_path, capsys):
    out = tmp_path / "md-performance.json"

    md_performance.main(
        [
            "--sizes",
            "16",
            "--steps",
            "1",
            "--mode",
            "dynamic-neighbor",
            "--sample-interval",
            "1",
            "--diagnostic-interval",
            "1",
            "--evaluation-interval",
            "1",
            "--json-out",
            str(out),
            "--json",
        ]
    )

    stdout_payload = json.loads(capsys.readouterr().out)
    persisted = json.loads(out.read_text())
    assert persisted == stdout_payload
    assert persisted["cases"][0]["neighbor_candidate_count"] is not None


def test_neighbor_nonbonded_parity_command_writes_validated_row(tmp_path, capsys):
    out = tmp_path / "neighbor-parity.json"

    neighbor_nonbonded_parity.main(
        [
            "--sizes",
            "32",
            "--density",
            "0.1",
            "--cutoff",
            "1.5",
            "--tile-size",
            "8",
            "--out",
            str(out),
            "--json",
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    persisted = json.loads(out.read_text())
    row = payload["cases"][0]
    assert persisted == payload
    assert row["status"] == "validated"
    assert row["backend"] == "mlx_cell_pairs"
    assert row["pair_policy"] == "lazy"
    assert row["dense_pair_cache_materialized"] is False
    assert row["semantic_topology"] is True
    assert row["exclusion_count"] >= 2
    assert row["one_four_count"] == 1
    assert row["energy_abs_delta"] <= (
        row["energy_tolerance"]["atol"]
        + row["energy_tolerance"]["rtol"] * max(abs(row["reference_energy"]), 1.0)
    )
    assert row["force_max_abs_delta"] <= (
        row["force_tolerance"]["atol"]
        + row["force_tolerance"]["rtol"] * max(row["reference_force_max_abs"], 1.0)
    )
    assert payload["largest_validated_size"] == 32
    assert payload["triclinic_status"] == "deferred_fail_closed"


def test_cadence_sensitivity_reports_timing_and_sync_counts():
    payload = cadence_sensitivity.build_payload(
        sizes=(16,),
        steps=2,
        cadences=(
            cadence_sensitivity.CadenceConfig("sparse", 2, 2, 2),
            cadence_sensitivity.CadenceConfig("frequent", 1, 1, 1),
        ),
    )

    assert payload["benchmark_name"] == "cadence_sensitivity"
    _assert_normalized_payload(payload, timing_metric="steps_per_s")
    assert payload["case_count"] == 2
    sparse, frequent = payload["cases"]
    assert sparse["steps_per_s"] > 0.0
    assert frequent["steps_per_s"] > 0.0
    assert sparse["sync_materialization_counts"]["materialized_frame_count"] == 2
    assert frequent["sync_materialization_counts"]["materialized_frame_count"] == 3
    assert sparse["sync_materialization_counts"]["diagnostic_sync_count"] == 2
    assert frequent["sync_materialization_counts"]["diagnostic_sync_count"] == 3
    assert sparse["sync_materialization_counts"]["evaluation_sync_count"] == 1
    assert frequent["sync_materialization_counts"]["evaluation_sync_count"] == 2
    assert payload["comparisons"][0]["cadence_name"] == "frequent"


def test_cadence_sensitivity_auto_uses_s5_default_neighbor_policy():
    payload = cadence_sensitivity.build_payload(
        sizes=(512,),
        steps=1,
        mode="auto",
        cadences=(
            cadence_sensitivity.CadenceConfig("sparse", 1, 1, 1),
            cadence_sensitivity.CadenceConfig("frequent", 1, 1, 1),
        ),
    )

    assert payload["config"]["dense_threshold"] == 1536
    for row in payload["cases"]:
        assert row["backend"] == "mlx_dense"
        assert row["selected_policy"] == (
            "auto:evidence_dense_below_threshold; dense_threshold:1536"
        )


def test_cadence_sensitivity_compares_each_size_to_own_baseline():
    payload = cadence_sensitivity.build_payload(
        sizes=(16, 32),
        steps=2,
        cadences=(
            cadence_sensitivity.CadenceConfig("sparse", 2, 2, 2),
            cadence_sensitivity.CadenceConfig("frequent", 1, 1, 1),
        ),
    )

    comparisons = payload["comparisons"]
    assert [item["particles"] for item in comparisons] == [16, 32]
    assert all(item["baseline_cadence_name"] == "sparse" for item in comparisons)
    assert all(item["cadence_name"] == "frequent" for item in comparisons)
    assert all(item["materialized_frame_delta"] == 1 for item in comparisons)
    assert all(item["diagnostic_sync_delta"] == 1 for item in comparisons)
    assert all(item["evaluation_sync_delta"] == 1 for item in comparisons)


def test_openmm_opencl_unavailable_platform_non_json_does_not_crash(
    tmp_path,
    monkeypatch,
    capsys,
):
    csv_path = tmp_path / "blocked-openmm.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(_OPENMM_BENCH_PATH),
            "--platform",
            "DefinitelyMissing",
            "--particles",
            "16",
            "--steps",
            "1",
            "--spacing-nm",
            "1.0",
            "--csv",
            str(csv_path),
        ],
    )

    _OPENMM_BENCH.main()
    stdout = capsys.readouterr().out

    assert "blocked" in stdout
    assert "DefinitelyMissing" in stdout
    assert "available_platforms=" in stdout
    csv_text = csv_path.read_text()
    assert "status" in csv_text
    assert "blocked" in csv_text


def test_openmm_opencl_unavailable_platform_json_uses_normalized_schema():
    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_openmm_opencl.py"

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--platform",
            "DefinitelyMissing",
            "--particles",
            "16",
            "--steps",
            "1",
            "--spacing-nm",
            "1.0",
            "--json",
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    _assert_reference_payload(
        payload,
        engine="openmm-reference",
        benchmark_name="openmm_opencl_reference",
        timing_metric="steps_per_s",
    )
    assert payload["status"] == "blocked"
    assert payload["blocker"]
    assert payload["atom_count"] == 16
    assert payload["step_count"] == 1
    assert payload["evaluation_count"] == 1


class _FakeQuantity:
    def __init__(self, value, unit=None):
        self.value = value
        self.unit = unit

    def value_in_unit(self, target_unit):
        _ = target_unit
        return self.value

    def __mul__(self, other):
        return _FakeQuantity(self.value * other, self.unit)

    def __truediv__(self, other):
        return _FakeQuantity(self.value, self.unit)


class _FakeUnit:
    __array_ufunc__ = None

    def __init__(self, name: str):
        self.name = name

    def __pow__(self, exponent: int):
        return _FakeUnit(f"{self.name}**{exponent}")

    def __mul__(self, other):
        return _FakeQuantity(other, self)

    def __rmul__(self, other):
        return _FakeQuantity(other, self)

    def __truediv__(self, other):
        return _FakeUnit(f"{self.name}/{other}")

    def __rtruediv__(self, other):
        return _FakeQuantity(other, self)


def _make_fake_openmm_api():
    class _FakePlatform:
        def __init__(self, name: str):
            self._name = name

        def getName(self) -> str:
            return self._name

        def getPropertyNames(self) -> tuple[str, ...]:
            return ()

        def getPropertyValue(self, context, name: str) -> str:
            _ = (context, name)
            return ""

        @classmethod
        def getPlatformByName(cls, name: str):
            if name != "Reference":
                raise RuntimeError(f"There is no platform named '{name}'")
            return cls(name)

        @classmethod
        def getNumPlatforms(cls) -> int:
            return 1

        @classmethod
        def getPlatform(cls, index: int):
            if index != 0:
                raise IndexError(index)
            return cls("Reference")

    class _FakeGBSAOBCForce:
        NoCutoff = 0

        def __init__(self):
            self.nonbonded_method = None
            self.solvent_dielectric = None
            self.solute_dielectric = None
            self.surface_area_energy = None
            self.particles = []

        def setNonbondedMethod(self, method):
            self.nonbonded_method = method

        def setSolventDielectric(self, value: float):
            self.solvent_dielectric = value

        def setSoluteDielectric(self, value: float):
            self.solute_dielectric = value

        def setSurfaceAreaEnergy(self, value):
            self.surface_area_energy = value

        def addParticle(self, charge: float, radius_nm: float, scale: float):
            self.particles.append((charge, radius_nm, scale))

    class _FakeThreeParticleAverageSite:
        def __init__(self, p0: int, p1: int, p2: int, w0: float, w1: float, w2: float):
            self.indices = (p0, p1, p2)
            self.weights = (w0, w1, w2)

    class _FakeSystem:
        def __init__(self):
            self.masses = []
            self.forces = []
            self.virtual_sites = {}

        def addParticle(self, mass):
            self.masses.append(mass)

        def addForce(self, force):
            self.forces.append(force)

        def setVirtualSite(self, index: int, site):
            self.virtual_sites[index] = site

    class _FakeVerletIntegrator:
        def __init__(self, step_size):
            self.step_size = step_size

    class _FakeState:
        def __init__(self, positions: np.ndarray):
            self._positions = positions

        def getForces(self, asNumpy: bool = False):
            _ = asNumpy
            return _FakeQuantity(np.full_like(self._positions, 0.25))

        def getPotentialEnergy(self):
            return _FakeQuantity(-12.5)

        def getPositions(self, asNumpy: bool = False):
            _ = asNumpy
            return _FakeQuantity(self._positions.copy())

    class _FakeContext:
        def __init__(self, system, integrator, platform):
            self._system = system
            self._integrator = integrator
            self._platform = platform
            self._positions = np.zeros((len(system.masses), 3), dtype=np.float64)

        def setPositions(self, positions):
            self._positions = np.array(positions.value, dtype=np.float64, copy=True)

        def computeVirtualSites(self):
            for index, site in self._system.virtual_sites.items():
                p0, p1, p2 = site.indices
                w0, w1, w2 = site.weights
                self._positions[index] = (
                    w0 * self._positions[p0]
                    + w1 * self._positions[p1]
                    + w2 * self._positions[p2]
                )

        def getPlatform(self):
            return self._platform

        def getState(self, getEnergy: bool = False, getForces: bool = False, getPositions=False):
            _ = (getEnergy, getForces, getPositions)
            return _FakeState(self._positions)

    units = SimpleNamespace(
        dalton=_FakeUnit("dalton"),
        kilojoule_per_mole=_FakeUnit("kilojoule_per_mole"),
        nanometer=_FakeUnit("nanometer"),
        picoseconds=_FakeUnit("picoseconds"),
    )
    fake_openmm = SimpleNamespace(
        Context=_FakeContext,
        ThreeParticleAverageSite=_FakeThreeParticleAverageSite,
        version=SimpleNamespace(version="8.5.1-synthetic"),
    )
    return _OPENMM_BENCH.OpenMMApi(
        openmm=fake_openmm,
        GBSAOBCForce=_FakeGBSAOBCForce,
        LangevinMiddleIntegrator=object,
        NonbondedForce=object,
        Platform=_FakePlatform,
        System=_FakeSystem,
        Vec3=object,
        VerletIntegrator=_FakeVerletIntegrator,
        unit=units,
    )


def _openmm_controlled_args(case: str, *, json_output: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        case=case,
        particles=4,
        steps=1,
        warmup_steps=1,
        dt_ps=0.002,
        platform="Reference",
        precision=None,
        temperature=120.0,
        friction=1.0,
        cutoff_nm=1.0,
        spacing_nm=0.5,
        seed=11,
        json=json_output,
        csv=None,
    )


def _assert_gbsa_controlled_ok(payload):
    _assert_reference_payload(
        payload,
        engine="openmm-reference",
        benchmark_name="openmm_opencl_reference",
        timing_metric="ms_per_eval",
    )
    assert payload["fixture"] == "gbsa_obc_small"
    assert payload["case"] == "gbsa-obc-small"
    assert payload["status"] == "ok", payload.get("blocker")
    assert payload["atom_count"] == 4
    assert payload["step_count"] == 1
    assert payload["evaluation_count"] == 1
    assert payload["blocker"] is None
    assert payload["finite"] is True
    assert payload["ms_per_eval"] >= 0.0
    assert payload["timing_value"] == payload["ms_per_eval"]
    assert payload["potential_energy_kj_mol"] is not None
    assert payload["force_norm_kj_mol_nm"] >= 0.0
    setup = payload["obc_force_setup"]
    assert setup["force"] == "GBSAOBCForce"
    assert setup["nonbonded_method"] == "NoCutoff"
    assert setup["solvent_dielectric"] == 78.5
    assert setup["solute_dielectric"] == 1.0
    assert setup["surface_area_energy_kj_mol_nm2"] == 2.25936
    assert [round(value, 6) for value in setup["charge_e"]] == [0.4, -0.35, 0.4, -0.35]
    assert [round(value, 6) for value in setup["radius_angstrom"]] == [1.45, 1.55, 1.65, 1.75]
    assert [round(value, 6) for value in setup["scale"]] == [0.72, 0.763333, 0.806667, 0.85]


def _assert_tip4p_controlled_ok(payload):
    _assert_reference_payload(
        payload,
        engine="openmm-reference",
        benchmark_name="openmm_opencl_reference",
        timing_metric="ms_per_eval",
    )
    assert payload["fixture"] == "tip4p_ew_water"
    assert payload["case"] == "tip4p-ew-water"
    assert payload["status"] == "ok", payload.get("blocker")
    assert payload["atom_count"] == 4
    assert payload["step_count"] == 1
    assert payload["evaluation_count"] == 1
    assert payload["blocker"] is None
    assert payload["finite"] is True
    assert payload["ms_per_eval"] >= 0.0
    assert payload["timing_value"] == payload["ms_per_eval"]
    assert payload["operation_semantics"] == "virtual_site_reconstruction"
    assert payload["openmm_operation"] == "Context.computeVirtualSites"
    assert payload["water_model"] == "TIP4P-Ew"
    assert payload["virtual_site_type"] == "ThreeParticleAverageSite"
    assert payload["virtual_site_count"] == 1
    assert payload["virtual_site_indices"] == [3]
    assert len(payload["virtual_site_positions_nm"]) == 1
    assert payload["virtual_site_position_norm_nm"] > 0.0
    geometry = payload["tip4p_ew_geometry"]
    assert geometry["oh_distance_angstrom"] == 0.9572
    assert geometry["hoh_angle_degrees"] == 104.52
    assert geometry["om_distance_angstrom"] == 0.125
    assert set(geometry["m_site_weights"]) == {"oxygen", "hydrogen1", "hydrogen2"}


def test_openmm_controlled_gbsa_case_in_process_ok(monkeypatch):
    monkeypatch.setattr(_OPENMM_BENCH, "_load_openmm", _make_fake_openmm_api)
    payload = _OPENMM_BENCH.build_payload(_openmm_controlled_args("gbsa-obc-small"))
    _assert_gbsa_controlled_ok(payload)

    human_out = _OPENMM_BENCH._format_human_payload(payload)
    assert "OpenMM Reference 4 atoms:" in human_out
    assert "ms/eval" in human_out
    assert "blocked" not in human_out


def test_openmm_controlled_tip4p_case_in_process_ok(monkeypatch):
    monkeypatch.setattr(_OPENMM_BENCH, "_load_openmm", _make_fake_openmm_api)
    payload = _OPENMM_BENCH.build_payload(_openmm_controlled_args("tip4p-ew-water"))
    _assert_tip4p_controlled_ok(payload)

    geometry = payload["tip4p_ew_geometry"]
    weights = geometry["m_site_weights"]
    input_nm = np.asarray(geometry["input_positions_angstrom"], dtype=np.float64) * 0.1
    expected_m = (
        weights["oxygen"] * input_nm[0]
        + weights["hydrogen1"] * input_nm[1]
        + weights["hydrogen2"] * input_nm[2]
    )
    np.testing.assert_allclose(payload["virtual_site_positions_nm"][0], expected_m, atol=1e-12)


def test_openmm_controlled_cases_missing_openmm_blocked(monkeypatch):
    def _missing_openmm():
        raise RuntimeError("OpenMM import unavailable: synthetic missing openmm")

    monkeypatch.setattr(_OPENMM_BENCH, "_load_openmm", _missing_openmm)
    for case, fixture in (
        ("gbsa-obc-small", "gbsa_obc_small"),
        ("tip4p-ew-water", "tip4p_ew_water"),
    ):
        payload = _OPENMM_BENCH.build_payload(_openmm_controlled_args(case))
        _assert_reference_payload(
            payload,
            engine="openmm-reference",
            benchmark_name="openmm_opencl_reference",
            timing_metric="ms_per_eval",
        )
        assert payload["fixture"] == fixture
        assert payload["case"] == case
        assert payload["status"] == "blocked"
        assert payload["atom_count"] == 4
        assert payload["step_count"] == 1
        assert payload["evaluation_count"] == 1
        assert "OpenMM import unavailable" in payload["blocker"]
        assert "not implemented yet" not in payload["blocker"]
        if case == "gbsa-obc-small":
            human_out = _OPENMM_BENCH._format_human_payload(payload)
            assert "OpenMM Reference 4 atoms:" in human_out
            assert "blocked" in human_out
            assert "KeyError" not in human_out


@pytest.mark.reference
def test_openmm_controlled_gbsa_case_reference_ok():
    script = ROOT / "scripts" / "benchmark_openmm_opencl.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--case",
            "gbsa-obc-small",
            "--platform",
            "Reference",
            "--particles",
            "4",
            "--steps",
            "1",
            "--json",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    _assert_gbsa_controlled_ok(payload)

    human = subprocess.run(
        [
            sys.executable,
            str(script),
            "--case",
            "gbsa-obc-small",
            "--platform",
            "Reference",
            "--particles",
            "4",
            "--steps",
            "1",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert human.returncode == 0, human.stdout + human.stderr
    assert "OpenMM Reference 4 atoms:" in human.stdout
    assert "ms/eval" in human.stdout
    assert "blocked" not in human.stdout
    assert "KeyError" not in human.stderr


@pytest.mark.reference
def test_openmm_controlled_tip4p_case_reference_ok():
    script = ROOT / "scripts" / "benchmark_openmm_opencl.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--case",
            "tip4p-ew-water",
            "--platform",
            "Reference",
            "--particles",
            "4",
            "--steps",
            "1",
            "--json",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    _assert_tip4p_controlled_ok(payload)


def test_openmm_import_failure_reports_blocked_json(monkeypatch, capsys):
    attempted = _block_openmm_imports(monkeypatch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(_OPENMM_BENCH_PATH),
            "--platform",
            "OpenCL",
            "--particles",
            "16",
            "--steps",
            "1",
            "--json",
        ],
    )

    _OPENMM_BENCH.main()
    payload = json.loads(capsys.readouterr().out)

    assert attempted
    _assert_reference_payload(
        payload,
        engine="openmm-reference",
        benchmark_name="openmm_opencl_reference",
        timing_metric="steps_per_s",
    )
    assert payload["status"] == "blocked"
    assert "OpenMM import unavailable" in payload["blocker"]
    assert "synthetic missing openmm" in payload["blocker"]


def test_openmm_invalid_input_exits_nonzero(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(_OPENMM_BENCH_PATH),
            "--platform",
            "DefinitelyMissing",
            "--particles",
            "-1",
            "--steps",
            "1",
            "--json",
        ],
    )

    with pytest.raises(ValueError, match="particles must be positive"):
        _OPENMM_BENCH.main()


def test_openmm_import_failure_does_not_mask_invalid_input(monkeypatch):
    attempted = _block_openmm_imports(monkeypatch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(_OPENMM_BENCH_PATH),
            "--platform",
            "OpenCL",
            "--particles",
            "-1",
            "--steps",
            "1",
            "--json",
        ],
    )

    with pytest.raises(ValueError, match="particles must be positive"):
        _OPENMM_BENCH.main()
    assert attempted == []


def test_openmm_jac_missing_inputs_report_normalized_blocker(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_openmm_dhfr.py"

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--case",
            "dhfr-amber20-jac-pme",
            "--platform",
            "Reference",
            "--steps",
            "1",
            "--repo-root",
            str(tmp_path),
            "--json",
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    _assert_reference_payload(
        payload,
        engine="openmm-reference",
        benchmark_name="openmm_dhfr_reference",
        timing_metric="ns_per_day",
    )
    assert payload["status"] == "blocked"
    assert "missing OpenMM input path" in payload["blocker"]
    assert payload["input_status"]["all_inputs_present"] is False
    assert payload["input_status"]["downloads_attempted"] is False
    assert payload["ns_per_day"] is None


@pytest.mark.data  # needs materialized reference inputs
@pytest.mark.reference  # the platform error comes from OpenMM
def test_openmm_dhfr_unavailable_platform_reports_blocked_json():
    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_openmm_dhfr.py"

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--case",
            "dhfr-implicit",
            "--platform",
            "DefinitelyMissing",
            "--steps",
            "1",
            "--json",
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    _assert_reference_payload(
        payload,
        engine="openmm-reference",
        benchmark_name="openmm_dhfr_reference",
        timing_metric="ns_per_day",
    )
    assert payload["status"] == "blocked"
    assert "DefinitelyMissing" in payload["blocker"]
    assert payload["atom_count"] and payload["atom_count"] > 0


def test_openmm_dhfr_invalid_input_exits_nonzero_before_import(monkeypatch):
    attempted = _block_openmm_imports(monkeypatch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(_OPENMM_DHFR_BENCH_PATH),
            "--case",
            "dhfr-implicit",
            "--platform",
            "Reference",
            "--steps",
            "-1",
            "--json",
        ],
    )

    with pytest.raises(ValueError, match="steps must be positive"):
        _OPENMM_DHFR_BENCH.main()
    assert attempted == []


def test_openmm_controlled_case_invalid_input_exits_nonzero(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(_OPENMM_BENCH_PATH),
            "--case",
            "gbsa-obc-small",
            "--platform",
            "Reference",
            "--particles",
            "-1",
            "--steps",
            "1",
            "--json",
        ],
    )

    with pytest.raises(ValueError, match="particles must be positive"):
        _OPENMM_BENCH.main()


def test_openmm_tip4p_invalid_particle_count_exits_nonzero_before_import(monkeypatch):
    attempted = _block_openmm_imports(monkeypatch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(_OPENMM_BENCH_PATH),
            "--case",
            "tip4p-ew-water",
            "--platform",
            "Reference",
            "--particles",
            "5",
            "--steps",
            "1",
            "--json",
        ],
    )

    with pytest.raises(ValueError, match="particles must be a multiple of 4 for tip4p-ew-water"):
        _OPENMM_BENCH.main()
    assert attempted == []


def test_same_workload_comparison_summary_computes_only_comparable_ratios():
    mlx_payloads = [
        {
            "cases": [
                {
                    "comparison_pair_id": "lj-synthetic-loop",
                    "status": "ok",
                    "timing_metric": "steps_per_s",
                    "timing_value": 50.0,
                    "atom_count": 32,
                    "step_count": 1,
                    "command": "uv run python -m mlx_atomistic.benchmarks.md_performance",
                    "hardware": {"device": "mlx"},
                    "runtime": {"engine": "mlx"},
                },
                {
                    "comparison_pair_id": "gbsa-obc-small",
                    "status": "ok",
                    "timing_metric": "ms_per_eval",
                    "timing_value": 1.0,
                    "atom_count": 4,
                    "step_count": None,
                    "command": "uv run python -m mlx_atomistic.benchmarks.phase3_physics",
                    "hardware": {"device": "mlx"},
                    "runtime": {"engine": "mlx"},
                },
            ],
        }
    ]
    openmm_payloads = [
        {
            "case": "synthetic-lj-periodic",
            "fixture": "synthetic_lj_periodic",
            "status": "ok",
            "timing_metric": "steps_per_s",
            "timing_value": 100.0,
            "atom_count": 32,
            "step_count": 1,
            "command": "uv run python scripts/benchmark_openmm_opencl.py",
            "hardware": {"device": "openmm"},
            "runtime": {"engine": "openmm"},
        },
        {
            "case": "gbsa-obc-small",
            "fixture": "gbsa_obc_small",
            "status": "blocked",
            "blocker": "controlled reference not implemented",
            "timing_metric": "ms_per_eval",
            "timing_value": None,
            "atom_count": 4,
            "step_count": 1,
            "command": "uv run python scripts/benchmark_openmm_opencl.py --case gbsa-obc-small",
            "hardware": {"device": "openmm"},
            "runtime": {"engine": "openmm"},
        },
    ]

    payload = same_workload_compare.build_summary(
        mlx_payloads=mlx_payloads,
        openmm_payloads=openmm_payloads,
    )

    for field in NORMALIZED_BENCHMARK_FIELDS:
        assert field in payload
    assert payload["engine"] == "mlx-openmm-comparison"
    assert payload["benchmark_name"] == "same_workload_openmm_comparison"
    assert payload["timing_metric"] == "openmm_to_mlx_ratio"
    assert payload["command"].startswith("uv run python -m mlx_atomistic.benchmarks.")
    rows = {row["pair_id"]: row for row in payload["cases"]}
    assert rows["lj-synthetic-loop"]["comparison_status"] == "comparable"
    assert rows["lj-synthetic-loop"]["openmm_to_mlx_ratio"] == 2.0
    assert rows["gbsa-obc-small"]["comparison_status"] == "blocked"
    assert "OpenMM status is blocked" in rows["gbsa-obc-small"]["blocker"]
    assert rows["gbsa-obc-small"]["openmm_to_mlx_ratio"] is None
    assert rows["tip4p-ew-water"]["comparison_status"] == "blocked"
    assert rows["tip4p-ew-water"]["blocker"] == "missing MLX normalized row for pair"


def _mlx_lj_case(*, atom_count, step_count, steps_per_s, status="ok"):
    return {
        "case": "synthetic_lj",
        "status": status,
        "timing_metric": "steps_per_s",
        "timing_value": steps_per_s,
        "atom_count": atom_count,
        "step_count": step_count,
        "command": "uv run python -m mlx_atomistic.benchmarks.md_performance",
    }


def _reference_lj_row(*, fixture, atom_count, step_count, steps_per_s, status="ok", blocker=None):
    return {
        "fixture": fixture,
        "case": fixture,
        "status": status,
        "blocker": blocker,
        "timing_metric": "steps_per_s",
        "timing_value": steps_per_s,
        "atom_count": atom_count,
        "step_count": step_count,
        "command": f"uv run python scripts/benchmark_{fixture}.py",
    }


def test_scaling_summary_pairs_ladder_by_size_and_computes_ratios():
    mlx_payloads = [
        {
            "cases": [
                _mlx_lj_case(atom_count=1000, step_count=500, steps_per_s=50.0),
                _mlx_lj_case(atom_count=4000, step_count=500, steps_per_s=12.0),
            ]
        }
    ]
    openmm_payloads = [
        _reference_lj_row(
            fixture="synthetic_lj_periodic", atom_count=1000, step_count=500, steps_per_s=100.0
        ),
        _reference_lj_row(
            fixture="synthetic_lj_periodic", atom_count=4000, step_count=500, steps_per_s=18.0
        ),
    ]
    lammps_payloads = [
        _reference_lj_row(
            fixture="synthetic_lj_periodic", atom_count=1000, step_count=500, steps_per_s=200.0
        ),
        _reference_lj_row(
            fixture="synthetic_lj_periodic",
            atom_count=4000,
            step_count=500,
            steps_per_s=None,
            status="diagnostic",
            blocker="GPU pair style not confirmed active",
        ),
    ]

    payload = same_workload_compare.build_scaling_summary(
        mlx_payloads=mlx_payloads,
        openmm_payloads=openmm_payloads,
        lammps_payloads=lammps_payloads,
    )

    assert payload["benchmark_name"] == "same_workload_lj_scaling"
    # The ladder must NOT collide on a single comparison_pair_id.
    assert payload["size_count"] == 2
    rows = {row["pair_id"]: row for row in payload["cases"]}
    assert set(rows) == {"lj-synthetic@N=1000", "lj-synthetic@N=4000"}

    small = rows["lj-synthetic@N=1000"]
    assert small["comparison_status"] == "comparable"
    assert small["openmm_to_mlx_ratio"] == 2.0
    assert small["lammps_to_mlx_ratio"] == 4.0
    assert small["mlx_steps_per_s"] == 50.0

    large = rows["lj-synthetic@N=4000"]
    assert large["comparison_status"] == "comparable"  # OpenMM is comparable
    assert large["openmm_to_mlx_ratio"] == 1.5
    # LAMMPS diagnostic at this size suppresses its ratio but does not block the row.
    assert large["lammps_status"] == "diagnostic"
    assert large["lammps_to_mlx_ratio"] is None


def test_scaling_summary_mismatched_size_does_not_pair():
    mlx_payloads = [{"cases": [_mlx_lj_case(atom_count=1000, step_count=500, steps_per_s=50.0)]}]
    openmm_payloads = [
        _reference_lj_row(
            fixture="synthetic_lj_periodic", atom_count=2000, step_count=500, steps_per_s=99.0
        )
    ]

    payload = same_workload_compare.build_scaling_summary(
        mlx_payloads=mlx_payloads,
        openmm_payloads=openmm_payloads,
    )

    rows = {row["pair_id"]: row for row in payload["cases"]}
    assert set(rows) == {"lj-synthetic@N=1000", "lj-synthetic@N=2000"}
    # MLX-only size: reference missing, no spurious ratio.
    assert rows["lj-synthetic@N=1000"]["comparison_status"] == "blocked"
    assert rows["lj-synthetic@N=1000"]["openmm_to_mlx_ratio"] is None
    # OpenMM-only size: no MLX row, blocked.
    assert rows["lj-synthetic@N=2000"]["comparison_status"] == "blocked"


def test_scaling_summary_nonpositive_reference_is_diagnostic():
    mlx_payloads = [{"cases": [_mlx_lj_case(atom_count=1000, step_count=500, steps_per_s=50.0)]}]
    openmm_payloads = [
        _reference_lj_row(
            fixture="synthetic_lj_periodic", atom_count=1000, step_count=500, steps_per_s=0.0
        )
    ]

    payload = same_workload_compare.build_scaling_summary(
        mlx_payloads=mlx_payloads,
        openmm_payloads=openmm_payloads,
    )

    row = {r["pair_id"]: r for r in payload["cases"]}["lj-synthetic@N=1000"]
    assert row["openmm_status"] == "diagnostic"
    assert row["openmm_to_mlx_ratio"] is None
    assert row["comparison_status"] == "diagnostic"


def test_same_workload_comparison_controlled_pairs_require_matching_operations():
    mlx_payloads = [
        {
            "cases": [
                {
                    "comparison_pair_id": "gbsa-obc-small",
                    "feature": "gbsa_obc",
                    "operation": "obc_pair_accumulation_and_force",
                    "status": "ok",
                    "timing_metric": "ms_per_eval",
                    "timing_value": 2.0,
                    "atom_count": 4,
                    "command": "uv run python -m mlx_atomistic.benchmarks.phase3_physics",
                },
                {
                    "comparison_pair_id": "tip4p-ew-water",
                    "feature": "tip4p_ew",
                    "operation": "m_site_reconstruction",
                    "status": "ok",
                    "timing_metric": "ms_per_eval",
                    "timing_value": 4.0,
                    "atom_count": 4,
                    "command": "uv run python -m mlx_atomistic.benchmarks.phase3_physics",
                },
            ]
        }
    ]
    openmm_payloads = [
        {
            "case": "gbsa-obc-small",
            "fixture": "gbsa_obc_small",
            "status": "ok",
            "timing_metric": "ms_per_eval",
            "timing_value": 6.0,
            "atom_count": 4,
            "command": "uv run python scripts/benchmark_openmm_opencl.py --case gbsa-obc-small",
            "obc_force_setup": {"force": "GBSAOBCForce"},
        },
        {
            "case": "tip4p-ew-water",
            "fixture": "tip4p_ew_water",
            "status": "ok",
            "timing_metric": "ms_per_eval",
            "timing_value": 8.0,
            "atom_count": 4,
            "command": "uv run python scripts/benchmark_openmm_opencl.py --case tip4p-ew-water",
            "operation_semantics": "virtual_site_reconstruction",
            "openmm_operation": "Context.computeVirtualSites",
        },
    ]

    payload = same_workload_compare.build_summary(
        mlx_payloads=mlx_payloads,
        openmm_payloads=openmm_payloads,
    )

    rows = {row["pair_id"]: row for row in payload["cases"]}
    assert rows["gbsa-obc-small"]["comparison_status"] == "comparable"
    assert rows["gbsa-obc-small"]["openmm_to_mlx_ratio"] == 3.0
    assert rows["tip4p-ew-water"]["comparison_status"] == "comparable"
    assert rows["tip4p-ew-water"]["openmm_to_mlx_ratio"] == 2.0


def test_same_workload_comparison_controlled_pair_operation_mismatch_is_diagnostic():
    mlx_payloads = [
        {
            "comparison_pair_id": "tip4p-ew-water",
            "feature": "tip4p_ew",
            "operation": "m_site_reconstruction",
            "status": "ok",
            "timing_metric": "ms_per_eval",
            "timing_value": 4.0,
            "atom_count": 4,
        }
    ]
    openmm_payloads = [
        {
            "case": "tip4p-ew-water",
            "fixture": "tip4p_ew_water",
            "status": "ok",
            "timing_metric": "ms_per_eval",
            "timing_value": 8.0,
            "atom_count": 4,
            "operation_semantics": "full_water_force_evaluation",
            "openmm_operation": "Context.getState",
        }
    ]

    payload = same_workload_compare.build_summary(
        mlx_payloads=mlx_payloads,
        openmm_payloads=openmm_payloads,
    )

    row = {row["pair_id"]: row for row in payload["cases"]}["tip4p-ew-water"]
    assert row["comparison_status"] == "diagnostic"
    assert row["status"] == "diagnostic"
    assert "full_water_force_evaluation" in row["blocker"]
    assert row["openmm_to_mlx_ratio"] is None


def test_same_workload_comparison_controlled_pair_status_gates_retain_reasons():
    mlx_payloads = [
        {
            "comparison_pair_id": "gbsa-obc-small",
            "feature": "gbsa_obc",
            "operation": "obc_pair_accumulation_and_force",
            "status": "diagnostic",
            "blocker": "MLX row is an instrumentation-only GBSA probe",
            "timing_metric": "ms_per_eval",
            "timing_value": 2.0,
            "atom_count": 4,
        },
        {
            "comparison_pair_id": "tip4p-ew-water",
            "feature": "tip4p_ew",
            "operation": "m_site_reconstruction",
            "status": "ok",
            "timing_metric": "ms_per_eval",
            "timing_value": 4.0,
            "atom_count": 4,
        },
    ]
    openmm_payloads = [
        {
            "case": "gbsa-obc-small",
            "fixture": "gbsa_obc_small",
            "status": "blocked",
            "blocker": "OpenMM GBSA control unavailable",
            "timing_metric": "ms_per_eval",
            "timing_value": None,
            "atom_count": 4,
            "obc_force_setup": {"force": "GBSAOBCForce"},
        },
        {
            "case": "tip4p-ew-water",
            "fixture": "tip4p_ew_water",
            "status": "blocked",
            "blocker": "OpenMM platform lacks virtual site reconstruction support",
            "timing_metric": "ms_per_eval",
            "timing_value": None,
            "atom_count": 4,
        },
    ]

    payload = same_workload_compare.build_summary(
        mlx_payloads=mlx_payloads,
        openmm_payloads=openmm_payloads,
    )

    rows = {row["pair_id"]: row for row in payload["cases"]}
    assert rows["gbsa-obc-small"]["comparison_status"] == "diagnostic"
    assert "instrumentation-only GBSA probe" in rows["gbsa-obc-small"]["blocker"]
    assert rows["gbsa-obc-small"]["openmm_to_mlx_ratio"] is None
    assert rows["tip4p-ew-water"]["comparison_status"] == "blocked"
    assert "virtual site reconstruction support" in rows["tip4p-ew-water"]["blocker"]
    assert rows["tip4p-ew-water"]["openmm_to_mlx_ratio"] is None


def test_same_workload_comparison_protein_rows_suppress_blocked_ratio():
    mlx_payloads = [
        {
            "comparison_pair_id": "dhfr-implicit",
            "status": "blocked",
            "blocker": "missing GBSA/OBC artifact capability",
            "timing_metric": "ns_per_day",
            "timing_value": None,
            "atom_count": 2489,
            "step_count": 1,
            "solvent_model": "implicit",
            "electrostatics_model": "gbsa_obc",
        },
        {
            "comparison_pair_id": "dhfr-amber20-jac-pme",
            "status": "blocked",
            "blocker": "AMBER explicit PME artifact import blocked",
            "timing_metric": "ns_per_day",
            "timing_value": None,
            "atom_count": 23558,
            "step_count": 1,
            "solvent_model": "explicit",
            "electrostatics_model": "pme",
        },
    ]
    openmm_payloads = [
        {
            "case": "dhfr-implicit",
            "fixture": "dhfr_implicit",
            "status": "ok",
            "timing_metric": "ns_per_day",
            "timing_value": 2.0,
            "atom_count": 2489,
            "step_count": 1,
            "solvent_model": "implicit",
            "electrostatics_model": "gbsa_obc",
        },
        {
            "case": "dhfr-amber20-jac-pme",
            "fixture": "amber20_dhfr_jac_pme",
            "status": "ok",
            "timing_metric": "ns_per_day",
            "timing_value": 1.0,
            "atom_count": 23558,
            "step_count": 1,
            "solvent_model": "explicit",
            "electrostatics_model": "pme",
        },
    ]

    payload = same_workload_compare.build_summary(
        mlx_payloads=mlx_payloads,
        openmm_payloads=openmm_payloads,
    )

    rows = {row["pair_id"]: row for row in payload["cases"]}
    assert rows["dhfr-implicit"]["comparison_status"] == "blocked"
    assert "missing GBSA/OBC" in rows["dhfr-implicit"]["blocker"]
    assert rows["dhfr-implicit"]["openmm_to_mlx_ratio"] is None
    assert rows["dhfr-amber20-jac-pme"]["comparison_status"] == "blocked"
    assert "AMBER explicit PME" in rows["dhfr-amber20-jac-pme"]["blocker"]
    assert rows["dhfr-amber20-jac-pme"]["openmm_to_mlx_ratio"] is None


def test_same_workload_comparison_dhfr_semantic_mismatch_is_diagnostic():
    mlx_payloads = [
        {
            "comparison_pair_id": "dhfr-implicit",
            "status": "ok",
            "timing_metric": "ns_per_day",
            "timing_value": 1.0,
            "atom_count": 2489,
            "step_count": 1,
            "solvent_model": "explicit",
            "electrostatics_model": "pme",
        }
    ]
    openmm_payloads = [
        {
            "case": "dhfr-implicit",
            "status": "ok",
            "timing_metric": "ns_per_day",
            "timing_value": 2.0,
            "atom_count": 2489,
            "step_count": 1,
            "solvent_model": "implicit",
            "electrostatics_model": "gbsa_obc",
        }
    ]

    payload = same_workload_compare.build_summary(
        mlx_payloads=mlx_payloads,
        openmm_payloads=openmm_payloads,
    )

    row = {row["pair_id"]: row for row in payload["cases"]}["dhfr-implicit"]
    assert row["comparison_status"] == "diagnostic"
    assert "solvent/electrostatics semantics differ" in row["blocker"]
    assert row["openmm_to_mlx_ratio"] is None


def test_charged_pme_same_workload_ratio_requires_full_manifest_match():
    mlx_row = {
        "operation": "fixed_cell_nvt_step",
        "atom_count": 23558,
        "fixture_hash": "fixture",
        "parameter_manifest_hash": "parameters",
        "pme_parameters": {
            "mesh_shape": [64, 64, 64],
            "alpha": 0.35,
            "real_cutoff": 9.0,
            "assignment_order": 5,
            "background_policy": "uniform_neutralizing_plasma",
        },
        "step_count": 1,
        "precision": "float32",
        "timing_metric": "ns_per_day",
        "timing_value": 2.0,
    }
    reference_row = {**mlx_row, "timing_value": 4.0}

    matched = same_workload_compare.build_strict_timing_comparison(
        mlx_row,
        reference_row,
    )
    mismatched = same_workload_compare.build_strict_timing_comparison(
        mlx_row,
        {
            **reference_row,
            "pme_parameters": {
                **reference_row["pme_parameters"],
                "assignment_order": 4,
            },
        },
    )

    assert matched == {"status": "comparable", "ratio": 2.0, "blocker": None}
    assert mismatched["status"] == "diagnostic"
    assert mismatched["ratio"] is None
    assert mismatched["blocker"] == "pme_parameters differs; ratio suppressed"


def test_charged_pme_runtime_missing_artifact_is_blocked_and_written(tmp_path):
    out = tmp_path / "runtime.json"

    payload = charged_pme.runtime_payload(
        prepared=tmp_path / "missing",
        warmups=1,
        steps=2,
        out=out,
    )

    assert payload["kind"] == charged_pme.RUNTIME_SCHEMA
    assert payload["status"] == "blocked"
    assert payload["passed"] is False
    assert len(payload["blockers"]) == 2
    assert json.loads(out.read_text())["blockers"] == payload["blockers"]


def test_charged_pme_runtime_requires_warmup_and_two_measured_steps(tmp_path):
    out = tmp_path / "runtime.json"

    payload = charged_pme.runtime_payload(
        prepared=tmp_path / "missing",
        warmups=0,
        steps=1,
        out=out,
    )

    assert "warmups_must_be_positive" in payload["blockers"]
    assert "measured_steps_must_be_at_least_two" in payload["blockers"]


def test_charged_pme_runtime_config_propagates_cmm_removal_cadence():
    config = charged_pme._simulation_config(
        steps=2,
        dt_ps=0.004,
        simulation_units={
            "kinetic_energy_scale": 1.0,
            "force_to_acceleration_scale": 1.0,
            "boltzmann_constant": 1.0,
        },
        sample_interval=2,
        diagnostic_interval=2,
        center_of_mass_motion_interval=1,
    )

    assert config.center_of_mass_motion_interval == 1


def _write_openmm_admission_inputs(tmp_path, *, complete):
    runtime_path = tmp_path / "openmm-runtime.json"
    manifest_path = tmp_path / "openmm-manifest.json"
    comparison_path = tmp_path / "manifest-comparison.json"
    runtime = {
        "atom_count": 8,
        "replicas": [1, 1, 1],
        "steps": 750,
        "warmups": 10,
        "elapsed_seconds": 1.5,
        "pme": {
            "mesh_shape": [32, 32, 32],
            "alpha_per_angstrom": 0.35,
            "cutoff_angstrom": 9.0,
        },
        "platform_properties": {
            "Precision": "single",
            "DeviceName": "Synthetic GPU",
        },
    }
    manifest = {
        "manifest_hash": "workload",
        "workload": {
            "operation": (
                "fixed_cell_nvt_step"
                if complete
                else "fixed_coordinate_total_energy_and_complete_forces"
            ),
            "atom_count": 8,
            "replicas": [1, 1, 1],
        },
        "pme": {
            "mesh_shape": [32, 32, 32],
            "alpha_per_angstrom": 0.35,
            "real_cutoff_angstrom": 9.0,
        },
    }
    if complete:
        runtime.update(
            {
                "operation": "fixed_cell_nvt_step",
                "dt_ps": 0.004,
                "thermostat": {"kind": "langevin"},
                "constraint_protocol": {"kind": "settle"},
                "completion_barrier": "explicit_device_completion_inside_timer",
                "timing_boundary": {
                    "initialization_included": False,
                    "io_included": False,
                },
                "workload_manifest_hash": "workload",
            }
        )
    runtime_path.write_text(json.dumps(runtime))
    manifest_path.write_text(json.dumps(manifest))
    comparison_path.write_text(json.dumps({"matched": True}))
    return runtime_path, manifest_path, comparison_path


def test_charged_pme_openmm_manifest_audit_is_fail_closed(tmp_path):
    runtime_path, manifest_path, comparison_path = _write_openmm_admission_inputs(
        tmp_path,
        complete=False,
    )

    payload = charged_pme.audit_openmm_runtime_artifacts(
        runtime_path=runtime_path,
        workload_manifest_path=manifest_path,
        manifest_comparison_path=comparison_path,
    )

    assert payload["status"] == "provisional"
    assert payload["admitted"] is False
    assert "runtime_operation_declared" in payload["blockers"]
    assert "completion_barrier_declared" in payload["blockers"]
    assert payload["target_seconds_at_ten_times"] == pytest.approx(15.0)


def test_charged_pme_openmm_manifest_audit_admits_complete_runtime(tmp_path):
    runtime_path, manifest_path, comparison_path = _write_openmm_admission_inputs(
        tmp_path,
        complete=True,
    )

    payload = charged_pme.audit_openmm_runtime_artifacts(
        runtime_path=runtime_path,
        workload_manifest_path=manifest_path,
        manifest_comparison_path=comparison_path,
        out=tmp_path / "admission.json",
    )

    assert payload["status"] == "admitted"
    assert payload["admitted"] is True
    assert payload["blockers"] == []
    assert json.loads((tmp_path / "admission.json").read_text()) == payload


def test_charged_pme_profile_combines_clean_instrumented_and_inventory(
    monkeypatch,
    tmp_path,
):
    runtime_path, manifest_path, comparison_path = _write_openmm_admission_inputs(
        tmp_path,
        complete=False,
    )
    state = {
        "potential_energy_kj_mol": -10.0,
        "kinetic_energy_kj_mol": 2.0,
        "total_energy_kj_mol": -8.0,
        "temperature_k": 300.0,
        "constraint_max_error_angstrom": 1.0e-6,
    }

    def fake_runtime_payload(**kwargs):
        profiled = kwargs["runtime_profile"]
        backend = kwargs["neighbor_backend"]
        return {
            "passed": True,
            "state": state,
            "neighbor": {"compact_pair_count": 24},
            "timings": {"measured_seconds": (1.0 if backend == "mlx_cell_pairs" else 0.8)},
            "route_profile": (
                {
                    "reconciled": True,
                    "routes": {
                        "direct_spatial_tiles": {},
                        "reciprocal_pme": {},
                        "neighbor_update_rebuild": {},
                        "integration_thermostat": {},
                    },
                }
                if profiled
                else {}
            ),
        }

    monkeypatch.setattr(charged_pme, "runtime_payload", fake_runtime_payload)
    monkeypatch.setattr(charged_pme, "_mlx_memory_value", lambda _name: 1024)
    monkeypatch.setattr(
        charged_pme,
        "_profile_tile_inventory",
        lambda *args, **kwargs: {
            "exact_pair_count": 24,
            "reference_pair_count": 24,
            "pair_inventory_matches": True,
            "force_rms_delta_kj_mol_angstrom": 1.0e-4,
            "force_max_delta_kj_mol_angstrom": 1.0e-2,
            "active_lane_fraction": 0.5,
            "padded_lane_count": 64,
            "estimated_persistent_bytes": 1024,
            "direct_speedup_fraction": 0.3,
            "correction_force_rms_delta_kj_mol_angstrom": 1.0e-4,
            "correction_force_max_delta_kj_mol_angstrom": 1.0e-2,
            "correction_speedup_fraction": 0.25,
        },
    )

    payload = charged_pme.profile_payload(
        prepared=tmp_path / "prepared",
        warmups=1,
        steps=2,
        seed=17,
        openmm_runtime=runtime_path,
        openmm_manifest=manifest_path,
        manifest_comparison=comparison_path,
        out=tmp_path / "profile.json",
    )

    assert payload["passed"] is True
    assert payload["checks"]["route_profile_reconciled"] is True
    assert payload["checks"]["complete_wall_speedup"] is True
    assert payload["checks"]["compact_pair_fallback_absent"] is True
    assert payload["checks"]["tile_direct_latency_speedup"] is True
    assert payload["checks"]["correction_latency_speedup"] is True
    assert payload["diagnostics"]["complete_wall_speedup_fraction"] == pytest.approx(0.2)
    assert payload["diagnostics"]["tile_pair_inventory_matches"] is True
    assert payload["diagnostics"]["tile_pair_inventory_delta"] == 0
    assert payload["openmm_admission"]["status"] == "provisional"
    assert json.loads((tmp_path / "profile.json").read_text())["passed"] is True


def test_charged_pme_profile_rejects_complete_regression_and_pair_fallback(
    monkeypatch,
    tmp_path,
):
    state = {
        "potential_energy_kj_mol": -10.0,
        "kinetic_energy_kj_mol": 2.0,
        "total_energy_kj_mol": -8.0,
        "temperature_k": 300.0,
        "constraint_max_error_angstrom": 1.0e-6,
    }

    def fake_runtime_payload(**kwargs):
        backend = kwargs["neighbor_backend"]
        profiled = kwargs["runtime_profile"]
        return {
            "passed": True,
            "state": state,
            "timings": {"measured_seconds": 1.0 if backend == "mlx_cell_pairs" else 0.95},
            "route_profile": (
                {
                    "reconciled": True,
                    "routes": {
                        "direct_spatial_tiles": {},
                        "direct_lj_screened_coulomb": {},
                        "reciprocal_pme": {},
                        "neighbor_update_rebuild": {},
                        "integration_thermostat": {},
                    },
                }
                if profiled
                else {}
            ),
        }

    monkeypatch.setattr(charged_pme, "runtime_payload", fake_runtime_payload)
    monkeypatch.setattr(charged_pme, "_mlx_memory_value", lambda _name: 1024)
    monkeypatch.setattr(
        charged_pme,
        "_profile_tile_inventory",
        lambda *args, **kwargs: {
            "exact_pair_count": 24,
            "reference_pair_count": 24,
            "pair_inventory_matches": True,
            "force_rms_delta_kj_mol_angstrom": 1.0e-4,
            "force_max_delta_kj_mol_angstrom": 1.0e-2,
            "active_lane_fraction": 0.5,
            "padded_lane_count": 64,
            "estimated_persistent_bytes": 1024,
            "direct_speedup_fraction": 0.35,
            "correction_force_rms_delta_kj_mol_angstrom": 1.0e-4,
            "correction_force_max_delta_kj_mol_angstrom": 1.0e-2,
            "correction_speedup_fraction": 0.25,
        },
    )

    payload = charged_pme.profile_payload(
        prepared=tmp_path / "prepared",
        warmups=1,
        steps=2,
        seed=17,
        out=tmp_path / "profile.json",
    )

    assert payload["passed"] is False
    assert "complete_wall_speedup" in payload["blockers"]
    assert "compact_pair_fallback_absent" in payload["blockers"]


def test_charged_pme_profile_resolves_new_report_schema(tmp_path):
    report_path = tmp_path / pme_performance.CHARGED_PARITY_REPORT_NAME
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    report_path.write_text(
        json.dumps(
            {
                "kind": "mlx_atomistic.charged_pme_parity",
                "status": "passed",
                "passed": True,
                "fixture": "amber20_dhfr_jac_pme",
                "atom_count": 94232,
                "force_metrics": {
                    "energy_error_per_atom_kj_mol": 0.001,
                    "maximum_absolute_kj_mol_nm": 1.0,
                    "rms_absolute_kj_mol_nm": 0.1,
                },
                "mlx": {"pme_readiness": {"status": "ready"}},
                "pme": {"mesh_shape": [128, 128, 64]},
                "normalized_prepared": str(prepared),
                "manifest_comparison": {"matched": True},
            }
        )
    )

    resolved_report, resolved_prepared = pme_performance._resolve_fixture_paths(tmp_path)
    parity = pme_performance._load_parity_report(resolved_report)

    assert resolved_report == report_path
    assert resolved_prepared == prepared
    assert parity["schema"] == "charged_pme_parity_v1"
    assert parity["passed"] is True
    assert parity["total_energy_abs_error_kj_mol"] == pytest.approx(94.232)


def _pme_profile_test_config(*, mesh_shape=(78, 78, 108), real_cutoff=9.0):
    return {
        "mesh_shape": list(mesh_shape),
        "alpha": 0.292029,
        "real_cutoff": real_cutoff,
        "assignment_order": 5,
        "charge_tolerance": 1e-4,
        "deconvolve_assignment": True,
        "background_policy": "reject_non_neutral",
    }


def _write_legacy_pme_profile_report(path, pme_config, *, atom_count=4):
    path.write_text(
        json.dumps(
            {
                "status": "passed",
                "passed": True,
                "fixture": "tiny-pme",
                "atom_count": atom_count,
                "pme_config": pme_config,
            }
        )
    )


def test_gpcrmd_pme_profile_resolves_report_schema_and_explicit_paths(tmp_path):
    fixture_report = tmp_path / "fixture" / pme_performance.LEGACY_PARITY_REPORT_NAME
    fixture_prepared = tmp_path / "fixture" / "prepared"
    fixture_report.parent.mkdir()
    fixture_report.write_text("{}")
    fixture_prepared.mkdir()
    report_path = tmp_path / pme_performance.GPCRMD_PARITY_REPORT_NAME
    prepared = tmp_path / "explicit-prepared"
    prepared.mkdir()
    report_path.write_text(
        json.dumps(
            {
                "kind": "mlx_atomistic.gpcrmd_pme_parity",
                "status": "passed",
                "passed": True,
                "fixture": "gpcrmd-729-beta1-5f8u-cyanopindolol",
                "atom_count": 92001,
                "force_metrics": {
                    "energy_error_per_atom_kj_mol": 1e-7,
                    "maximum_absolute_kj_mol_nm": 11.0,
                    "rms_absolute_kj_mol_nm": 0.1,
                },
                "mlx": {
                    "pme_readiness": {
                        "status": "ready",
                        "production_executable": True,
                        "atom_count": 92001,
                        "mesh_shape": [78, 78, 108],
                        "alpha": 0.292029,
                        "real_cutoff": 9.0,
                        "assignment_order": 5,
                        "background_policy": "reject_non_neutral",
                        "blockers": [],
                    },
                    "topology": {"pair_policy": "lazy"},
                    "neighbor": {"representation": "blocks"},
                },
                "mlx_prepared": str(prepared),
                "manifests": {"mlx": "mlx_workload_manifest.json"},
                "manifest_comparison": {"matched": True},
            }
        )
    )

    fixture, resolved_report, resolved_prepared = pme_performance._resolve_profile_paths(
        fixture_dir=fixture_report.parent,
        parity_report=report_path,
        prepared=prepared,
    )
    parity = pme_performance._load_parity_report(resolved_report)

    assert fixture == fixture_report.parent
    assert resolved_report == report_path
    assert resolved_prepared == prepared
    assert parity["schema"] == "gpcrmd_pme_parity_v1"
    assert parity["prepared_dir"] == str(prepared)
    assert parity["pme_config"] == {
        "mesh_shape": [78, 78, 108],
        "alpha": 0.292029,
        "real_cutoff": 9.0,
        "assignment_order": 5,
        "background_policy": "reject_non_neutral",
    }
    assert parity["total_energy_abs_error_kj_mol"] == pytest.approx(0.0092001)


def test_gpcrmd_pme_profile_admission_is_fail_closed(tmp_path):
    runtime_pme = _pme_profile_test_config()
    manifest = {
        "kind": "gpcrmd_mlx_workload",
        "workload": {
            "name": "gpcrmd-729-beta1-5f8u-cyanopindolol",
            "atom_count": 92001,
        },
        "pme": {
            "mesh_shape": [78, 78, 108],
            "alpha_per_angstrom": 0.292029,
            "real_cutoff_angstrom": 9.0,
            "assignment_order": 5,
            "charge_tolerance_e": 1e-4,
            "deconvolve_assignment": True,
            "background_policy": "reject_non_neutral",
        },
        "runtime_contract": {
            "topology_pair_policy": "lazy",
            "eager_nonbonded_pair_limit": 0,
            "neighbor_backend": "mlx_interaction32",
            "neighbor_representation": "interaction32",
            "fixed_cell_pme_plan_reuse": True,
            "dense_or_tiled_fallback_allowed": False,
        },
    }
    manifest["manifest_sha256"] = pme_performance.manifest_hash(manifest)
    (tmp_path / pme_performance.GPCRMD_WORKLOAD_MANIFEST_NAME).write_text(json.dumps(manifest))
    parity = {
        "schema": "gpcrmd_pme_parity_v1",
        "fixture": "gpcrmd-729-beta1-5f8u-cyanopindolol",
        "atom_count": 92001,
        "pme_config": runtime_pme,
        "manifest_comparison": {"matched": True},
        "pme_readiness": {
            "status": "ready",
            "production_executable": True,
            "atom_count": 92001,
            "blockers": [],
        },
    }
    nonbonded = SimpleNamespace(pme_config=SimpleNamespace(**runtime_pme))

    blockers, diagnostics = pme_performance._profile_admission(
        parity=parity,
        artifact_atom_count=92001,
        nonbonded=nonbonded,
        prepared_dir=tmp_path,
    )

    assert blockers == []
    assert diagnostics["manifest_comparison_matched"] is True
    assert diagnostics["gpcrmd_workload_manifest"]["integrity"] is True
    assert diagnostics["gpcrmd_workload_manifest"]["pme_matches_runtime"] is True

    drifted_manifest = {
        "kind": "gpcrmd_mlx_workload",
        "workload": {"name": "wrong-fixture", "atom_count": 7},
        "pme": {
            "mesh_shape": [78, 78, 106],
            "alpha_per_angstrom": 0.292029,
            "real_cutoff_angstrom": 9.0,
            "assignment_order": 5,
            "charge_tolerance_e": 1e-4,
            "deconvolve_assignment": True,
            "background_policy": "reject_non_neutral",
        },
        "runtime_contract": {"topology_pair_policy": "eager"},
    }
    drifted_manifest["manifest_sha256"] = pme_performance.manifest_hash(drifted_manifest)
    (tmp_path / pme_performance.GPCRMD_WORKLOAD_MANIFEST_NAME).write_text(
        json.dumps(drifted_manifest)
    )
    drifted_parity = {
        **parity,
        "atom_count": 92000,
        "manifest_comparison": {"matched": False},
        "pme_readiness": {
            "status": "blocked",
            "production_executable": False,
            "atom_count": 92000,
            "blockers": ["drift"],
        },
    }

    blockers, _ = pme_performance._profile_admission(
        parity=drifted_parity,
        artifact_atom_count=92001,
        nonbonded=nonbonded,
        prepared_dir=tmp_path,
    )

    assert any(item.startswith("atom_count_mismatch:") for item in blockers)
    assert "parity_manifest_comparison:not_matched" in blockers
    assert any("runtime_contract_mismatch" in item for item in blockers)
    assert any("pme_config_mismatch:mesh_shape" in item for item in blockers)


def test_pme_performance_build_payload_blocks_nonlazy_topology(tmp_path, monkeypatch):
    report = tmp_path / "parity.json"
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    pme_config = _pme_profile_test_config(mesh_shape=(8, 8, 8), real_cutoff=4.0)
    _write_legacy_pme_profile_report(report, pme_config)
    artifact = SimpleNamespace(atom_count=4, base_dir=prepared)
    system = SimpleNamespace(cell=object())
    nonbonded = SimpleNamespace(
        pme_config=SimpleNamespace(**pme_config),
        topology=SimpleNamespace(
            nonbonded_pair_policy="eager",
            nonbonded_pair_count=6,
            _nonbonded_pairs=None,
        ),
    )
    monkeypatch.setattr(
        pme_performance,
        "load_prepared_mlx_artifact",
        lambda *_args, **_kwargs: artifact,
    )
    monkeypatch.setattr(
        pme_performance,
        "build_mlx_system_from_artifact",
        lambda *_args, **_kwargs: (system, [], None),
    )
    monkeypatch.setattr(
        pme_performance,
        "_find_pme_nonbonded",
        lambda _terms: nonbonded,
    )

    payload = pme_performance.build_payload(
        parity_report=report,
        prepared=prepared,
        iterations=1,
        warmups=0,
    )

    assert payload["status"] == "blocked"
    assert "prepared_topology:not_lazy" in payload["blocker"]


def test_charged_pme_rebuild_profile_requires_structured_metal_backend(tmp_path):
    payload = charged_pme.runtime_payload(
        prepared=tmp_path / "missing",
        warmups=1,
        steps=2,
        neighbor_backend="mlx_cell_pairs",
        neighbor_rebuild_profile=True,
        out=tmp_path / "blocked.json",
    )

    assert payload["neighbor_rebuild_profile"] is True
    assert (
        "neighbor_rebuild_profile_requires_structured_metal_backend"
        in payload["blockers"]
    )


def test_pme_performance_build_payload_blocks_neighbor_build_failure(
    tmp_path,
    monkeypatch,
):
    report = tmp_path / "parity.json"
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    pme_config = _pme_profile_test_config(mesh_shape=(8, 8, 8), real_cutoff=4.0)
    _write_legacy_pme_profile_report(report, pme_config)

    class FakeNonbonded:
        def __init__(self):
            self.pme_config = SimpleNamespace(**pme_config)
            self.topology = SimpleNamespace(
                nonbonded_pair_policy="lazy",
                nonbonded_pair_count=6,
                _nonbonded_pairs=None,
            )
            self.charges = object()

        def bind_pme_plan(self, _cell):
            return self

    artifact = SimpleNamespace(atom_count=4, base_dir=prepared)
    system = SimpleNamespace(cell=object(), positions=object())
    nonbonded = FakeNonbonded()
    monkeypatch.setattr(
        pme_performance,
        "load_prepared_mlx_artifact",
        lambda *_args, **_kwargs: artifact,
    )
    monkeypatch.setattr(
        pme_performance,
        "build_mlx_system_from_artifact",
        lambda *_args, **_kwargs: (system, [], None),
    )
    monkeypatch.setattr(
        pme_performance,
        "_find_pme_nonbonded",
        lambda _terms: nonbonded,
    )
    monkeypatch.setattr(
        pme_performance,
        "_validate_inputs_mx",
        lambda *_args, **_kwargs: (
            object(),
            object(),
            object(),
            [20.0, 20.0, 20.0],
        ),
    )

    def fail_neighbor_build(*_args, **_kwargs):
        raise RuntimeError("no NeighborBlocks")

    monkeypatch.setattr(
        pme_performance,
        "build_neighbor_list",
        fail_neighbor_build,
    )

    payload = pme_performance.build_payload(
        parity_report=report,
        prepared=prepared,
        iterations=1,
        warmups=0,
    )

    assert payload["status"] == "blocked"
    assert "pme_direct_space_shared_neighbor_build_failed" in payload["blocker"]


def test_pme_performance_cli_forwards_explicit_profile_paths(
    tmp_path,
    monkeypatch,
    capsys,
):
    captured = {}

    def fake_build_payload(**kwargs):
        captured.update(kwargs)
        return {"status": "ok", "parity": {}, "timings": []}

    monkeypatch.setattr(pme_performance, "build_payload", fake_build_payload)
    report = tmp_path / "parity.json"
    prepared = tmp_path / "prepared"
    out_dir = tmp_path / "profile"

    pme_performance.main(
        [
            "--parity-report",
            str(report),
            "--prepared",
            str(prepared),
            "--iterations",
            "2",
            "--warmups",
            "1",
            "--out-dir",
            str(out_dir),
            "--json",
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert captured == {
        "fixture_dir": None,
        "parity_report": report,
        "prepared": prepared,
        "iterations": 2,
        "warmups": 1,
    }
    assert payload["raw_output_path"] == str(out_dir / "pme-profile.json")


def test_lammps_opencl_unsupported_fixture_reports_normalized_blocker():
    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_lammps_opencl.py"

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--fixture",
            "missing-fixture",
            "--particles",
            "16",
            "--steps",
            "1",
            "--json",
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    _assert_reference_payload(
        payload,
        engine="lammps-reference",
        benchmark_name="lammps_opencl_reference",
        timing_metric="steps_per_s",
    )
    assert payload["status"] == "blocked"
    assert "unsupported fixture" in payload["blocker"]
    assert payload["atom_count"] == 16
    assert payload["step_count"] == 1
    assert payload["opencl_device"] is None
    assert payload["requested_opencl_device"] == "0"
    assert payload["opencl_device_applied"] is False


def test_lammps_invalid_input_exits_nonzero(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(_LAMMPS_BENCH_PATH),
            "--particles",
            "-1",
            "--steps",
            "1",
            "--json",
        ],
    )

    with pytest.raises(ValueError, match="particles must be positive"):
        _LAMMPS_BENCH.main()


def test_reference_payload_allows_diagnostic_status():
    payload = {field: None for field in NORMALIZED_BENCHMARK_FIELDS}
    payload.update(
        {
            "engine": "lammps-reference",
            "benchmark_name": "diagnostic_reference",
            "fixture": "diagnostic",
            "system": "diagnostic",
            "timing_metric": "steps_per_s",
            "timing_value": None,
            "hardware": {},
            "runtime": {},
            "finite": False,
            "status": "diagnostic",
            "blocker": "style has no GPU/OpenCL equivalent",
            "command": "uv run python scripts/benchmark_lammps_opencl.py",
            "commit": "test",
            "raw_output_path": "results/diagnostic.json",
        }
    )

    _assert_reference_payload(
        payload,
        engine="lammps-reference",
        benchmark_name="diagnostic_reference",
        timing_metric="steps_per_s",
    )


def test_m5max_reference_environment_probe_reports_reference_engines():
    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_m5max_reference.py"

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "environment",
            "--json",
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    _assert_reference_payload(
        payload,
        engine="reference-environment",
        benchmark_name="m5max_reference_environment",
        timing_metric="environment_probe",
    )
    assert payload["status"] in {"ok", "diagnostic"}
    assert payload["raw_output_path"] is None
    cases = {case["engine"]: case for case in payload["cases"]}
    assert {"openmm-reference", "lammps-reference"} == set(cases)
    assert cases["openmm-reference"]["status"] in {"ok", "diagnostic"}
    assert cases["lammps-reference"]["status"] in {"ok", "diagnostic"}
    assert payload["command_surface"]["harness"].startswith(
        "uv run python scripts/benchmark_m5max_reference.py"
    )
    assert payload["command_surface"]["lammps_console_script"] == ".venv/bin/lmp"
    assert "packaged executable" in payload["command_surface"]["lammps_console_script_policy"]


@pytest.mark.data  # needs materialized reference inputs, skipped on CI fast lane
def test_m5max_reference_lammps_classify_only_covers_official_cases(capsys, tmp_path):
    _M5MAX_BENCH.main(["lammps", "--classify-only", "--json"])
    payload = json.loads(capsys.readouterr().out)
    _assert_reference_payload(
        payload,
        engine="lammps-reference",
        benchmark_name="m5max_lammps_official",
        timing_metric="loop_time_s",
    )
    assert payload["raw_output_path"] is None
    cases = {case["case"]: case for case in payload["cases"]}
    assert set(cases) == {"lj", "chain", "eam", "chute", "rhodo"}
    assert payload["status"] == "diagnostic"
    assert {case["status"] for case in cases.values()} == {"diagnostic"}
    assert cases["lj"]["acceleration_classification"] == "full_gpu_opencl"
    assert cases["eam"]["acceleration_classification"] == "full_gpu_opencl"
    assert cases["chain"]["acceleration_classification"] == "partial_gpu_opencl"
    assert cases["rhodo"]["acceleration_classification"] == "partial_gpu_opencl"
    assert cases["chute"]["acceleration_classification"] == "cpu_only_diagnostic"
    for case in cases.values():
        assert "vendors" not in Path(case["input_script"]).parts
        for dep in case["dependencies"]:
            assert "vendors" not in Path(dep).parts
        assert "lammps/stable_22Jul2025" in case["input_script"]
        assert Path(case["input_script"]).name == f"in.{case['case']}"
        assert case["work_dir"] is None
        assert case["raw_output_path"] is None
        assert case["command"].startswith("uv run python scripts/benchmark_m5max_reference.py")
        assert case["blocker"] == "classification only; benchmark not executed"

    out_root = tmp_path / "m5max-lammps"
    _M5MAX_BENCH.main(
        ["lammps", "--classify-only", "--output-root", str(out_root), "--json"]
    )
    opt_in = json.loads(capsys.readouterr().out)
    assert opt_in["raw_output_path"] == str(out_root / "lammps" / "manifest.json")
    for case in opt_in["cases"]:
        assert case["work_dir"] == str(out_root / "lammps" / case["case"] / "work")
        assert case["raw_output_path"] == str(out_root / "lammps" / f"{case['case']}.json")


@pytest.mark.data  # needs materialized reference inputs, skipped on CI fast lane
def test_m5max_reference_openmm_dry_run_covers_named_systems(capsys, tmp_path):
    _M5MAX_BENCH.main(["openmm", "--dry-run", "--json"])
    payload = json.loads(capsys.readouterr().out)
    _assert_reference_payload(
        payload,
        engine="openmm-reference",
        benchmark_name="m5max_openmm_official",
        timing_metric="ns_per_day",
    )
    assert payload["raw_output_path"] is None
    cases = {case["case"]: case for case in payload["cases"]}
    assert set(cases) == {"dhfr", "apoa1", "amber20"}
    assert [case["case"] for case in payload["cases"]] == ["dhfr", "apoa1", "amber20"]
    assert payload["status"] == "diagnostic"
    assert {case["status"] for case in cases.values()} == {"diagnostic"}
    assert cases["dhfr"]["tests"] == "gbsa,rf,pme"
    assert cases["apoa1"]["tests"] == "apoa1rf,apoa1pme,apoa1ljpme"
    assert cases["amber20"]["tests"] == "amber20-cellulose,amber20-stmv"
    assert cases["amber20"]["external_inputs"] == [
        "https://ambermd.org/Amber20_Benchmark_Suite.tar.gz"
    ]
    for case in cases.values():
        assert "benchmark.py" in case["command"]
        assert "vendors" not in Path(case["working_directory"]).parts
        assert "vendors" not in Path(case["script"]).parts
        assert "vendors" not in case["command"]
        for inp in case["inputs"]:
            assert "vendors" not in Path(inp).parts
        assert "--platform OpenCL" in case["command"]
        assert "--precision single" in case["command"]
        assert case["timeout_s"] == 1200
        assert case["raw_output_path"] is None
        assert case["blocker"] == "dry run; benchmark not executed"

    out_root = tmp_path / "m5max-openmm"
    _M5MAX_BENCH.main(
        ["openmm", "--dry-run", "--output-root", str(out_root), "--json"]
    )
    opt_in = json.loads(capsys.readouterr().out)
    assert opt_in["raw_output_path"] == str(out_root / "openmm" / "manifest.json")
    for case in opt_in["cases"]:
        assert case["raw_output_path"] == str(out_root / "openmm" / f"{case['case']}.json")


@pytest.mark.data  # needs materialized reference inputs, skipped on CI fast lane
def test_m5max_reference_openmm_run_path_invokes_executor(monkeypatch, tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_m5max_reference.py"
    spec = importlib.util.spec_from_file_location("benchmark_m5max_reference_under_test", script)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    calls = []

    def fake_execute(record):
        calls.append(record["case"])
        updated = dict(record)
        updated.update(
            {
                "status": "ok",
                "blocker": None,
                "benchmarks": [{"ns_per_day": 1.0}],
                "benchmark_count": 1,
                "ns_per_day": 1.0,
                "timing_value": 1.0,
                "finite": True,
            }
        )
        return updated

    monkeypatch.setattr(module, "_execute_openmm_case", fake_execute)

    payload = module.build_openmm_payload(
        cases=["dhfr"],
        dry_run=False,
        output_root=tmp_path / "m5max-reference",
        seconds=0.01,
    )

    assert calls == ["dhfr"]
    assert payload["status"] == "ok"
    case = payload["cases"][0]
    assert case["case"] == "dhfr"
    assert case["benchmark_count"] == 1
    assert case["timing_value"] == 1.0


def test_pme_performance_stage_summary_schema_without_fixture(tmp_path):
    payload = pme_performance.build_payload(
        fixture_dir=tmp_path / "missing-pme-fixture",
        iterations=1,
        warmups=0,
    )

    assert payload["benchmark_name"] == "pme_performance"
    _assert_normalized_payload(payload, timing_metric="median_s", status="blocked")
    assert payload["status"] == "blocked"
    assert payload["blocker"].startswith("missing PME parity report")
    assert payload["evaluation_count"] == 1
    assert "hardware" in payload
    assert payload["stage_timings"]["direct_space"]["available"] is False
    assert payload["unsupported_timing_split_blockers"][0]["name"] == "pme_fixture"


def test_pme_performance_stage_summary_prefers_production_force_rows():
    def row(name, seconds):
        return {
            "name": name,
            "mean_s": seconds,
            "median_s": seconds,
            "min_s": seconds,
            "max_s": seconds,
        }

    summary = pme_performance._stage_timings(
        [
            row("charge_assignment_bspline", 10.0),
            row("interpolate_field", 20.0),
            row("charge_assignment_order5_metal", 0.2),
            row("interpolate_normalized_real_grid_force_only", 0.3),
            row("forward_fft", 30.0),
            row("influence_function", 40.0),
            row("inverse_fft_potential_and_fields", 50.0),
            row("forward_real_fft_force_path", 0.4),
            row("inverse_real_fft_influence_force_path", 0.5),
            row("reciprocal_full", 60.0),
            row("reciprocal_force_only", 0.7),
        ]
    )

    assert summary["assignment_interpolation"]["median_s"] == pytest.approx(0.5)
    assert summary["reciprocal_fft_influence"]["median_s"] == pytest.approx(0.9)
    assert summary["reciprocal_space"]["median_s"] == pytest.approx(0.7)


def test_pme_performance_admits_current_compact_pair_policy():
    assert pme_performance._compact_pair_policy_admitted(
        {
            "policy": "compact_pair",
            "representation": "pairs",
            "uses_shared_neighbor_policy": True,
            "fallback_reason": None,
        }
    )
    assert not pme_performance._compact_pair_policy_admitted(
        {
            "policy": "block_candidate",
            "representation": "blocks",
            "uses_shared_neighbor_policy": True,
            "fallback_reason": None,
        }
    )


def test_ewald_reference_benchmark_json_and_csv_smoke(tmp_path, capsys):
    csv_path = tmp_path / "ewald.csv"

    ewald_reference.main(
        [
            "--atoms",
            "4",
            "--evaluations",
            "1",
            "--reciprocal-cutoff",
            "1",
            "--csv",
            str(csv_path),
            "--json",
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["case_count"] == 1
    assert "correctness backend" in payload["scope_note"]
    assert "not GPCRmd-scale PME" in payload["scope_note"]
    row = payload["cases"][0]
    assert row["atoms"] == 4
    assert row["evaluations"] == 1
    assert row["k_vector_count"] == 26
    assert row["real_shift_count"] == 125
    assert row["finite"]
    assert "coulomb_real" in row
    assert csv_path.read_text().startswith("case,atoms")


def test_dft_scf_benchmark_json_smoke(capsys):
    dft_scf.main(["--grid", "4,4,4", "--iterations", "2", "--json"])

    payload = json.loads(capsys.readouterr().out)
    assert payload["grid_shape"] == [4, 4, 4]
    assert payload["iterations_requested"] == 2
    assert payload["iterations_completed"] == 2
    assert payload["solver"] == "dense"
    assert payload["fft_backend"] in {"mlx", "numpy"}
    assert "runtime" in payload
    assert "energy_by_term" in payload
    assert "timings" in payload


def test_dft_scf_benchmark_csv_and_mixer_matrix(tmp_path, capsys):
    csv_path = tmp_path / "dft.csv"

    dft_scf.main(
        [
            "--sizes",
            "4",
            "--iterations",
            "1",
            "--mixer",
            "both",
            "--csv",
            str(csv_path),
            "--json",
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["case_count"] == 2
    assert {case["mixer"] for case in payload["cases"]} == {"linear", "diis"}
    assert "fft_probe_ms" in payload["cases"][0]
    assert csv_path.read_text().startswith("grid_shape,grid_points")


def test_dft_operator_benchmark_json_and_csv_smoke(tmp_path, capsys):
    csv_path = tmp_path / "dft_operator.csv"

    dft_operator.main(
        [
            "--grid",
            "2,2,2",
            "--iterations",
            "1",
            "--csv",
            str(csv_path),
            "--json",
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["grid_shape"] == [2, 2, 2]
    assert payload["case_count"] == 1
    assert payload["dense_vs_operator_max_error"] < 1e-5
    assert "operator_apply_ms" in payload
    assert csv_path.read_text().startswith("grid_shape,grid_points")


def test_dft_pseudopotential_benchmark_json_and_csv_smoke(tmp_path, capsys):
    csv_path = tmp_path / "dft_pseudo.csv"

    dft_pseudopotential.main(
        [
            "--grid",
            "2,2,2",
            "--iterations",
            "1",
            "--csv",
            str(csv_path),
            "--json",
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["grid_shape"] == [2, 2, 2]
    assert payload["case_count"] == 1
    assert {case["case"] for case in payload["cases"]} == {"gaussian"}
    assert payload["external_pseudopotentials"] == {
        "upf_path": None,
        "gth_path": None,
        "gth_element": None,
        "gth_name": None,
    }
    assert csv_path.read_text().startswith("case,grid_shape")


def test_dft_geometry_benchmark_json_and_csv_smoke(tmp_path, capsys):
    csv_path = tmp_path / "dft_geometry.csv"

    dft_geometry.main(
        [
            "--grid",
            "4,4,4",
            "--steps",
            "1",
            "--systems",
            "gaussian-dimer",
            "--csv",
            str(csv_path),
            "--json",
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["grid_shape"] == [4, 4, 4]
    assert payload["case_count"] == 1
    assert {case["case"] for case in payload["cases"]} == {"gaussian-dimer"}
    assert all(case["steps_completed"] == 1 for case in payload["cases"])
    assert csv_path.read_text().startswith("case,grid_shape")


def test_dft_nonlocal_benchmark_json_and_csv_smoke(tmp_path, capsys):
    csv_path = tmp_path / "dft_nonlocal.csv"

    dft_nonlocal.main(["--grid", "4,4,4", "--iterations", "1", "--csv", str(csv_path), "--json"])

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "blocked"
    assert payload["projector_count"] == 0
    assert payload["nonlocal_applied"] is False
    assert "explicit --upf" in payload["blocker"]
    assert csv_path.read_text().startswith("case,status")


def test_dft_solver_benchmark_json_and_csv_smoke(tmp_path, capsys):
    csv_path = tmp_path / "dft_solver.csv"

    dft_solver.main(["--grid", "4,4,4", "--iterations", "1", "--csv", str(csv_path), "--json"])

    payload = json.loads(capsys.readouterr().out)
    assert payload["eigenvalue_error"] < 1e-6
    assert "davidson_metadata" in payload
    assert csv_path.read_text().startswith("grid_shape,grid_points")


def test_dft_spin_kpoints_benchmark_json_and_csv_smoke(tmp_path, capsys):
    csv_path = tmp_path / "dft_spin_kpoints.csv"

    dft_spin_kpoints.main(["--csv", str(csv_path), "--json"])

    payload = json.loads(capsys.readouterr().out)
    assert payload["band_reused_density"]
    assert payload["band_shape"] == [3, 1]
    assert csv_path.read_text().startswith("kpoint_count,occupation_count")


def test_dft_relaxation_benchmark_json_and_csv_smoke(tmp_path, capsys):
    csv_path = tmp_path / "dft_relaxation.csv"

    dft_relaxation.main(["--csv", str(csv_path), "--json"])

    payload = json.loads(capsys.readouterr().out)
    assert payload["steps_completed"] == 1
    assert "stress" in payload
    assert csv_path.read_text().startswith("status,steps_completed")


def test_pme_performance_default_cli_skips_disk_write_and_syncs_before_zero_warmup(
    monkeypatch,
    capsys,
):
    stub_payload = {
        "benchmark_name": "pme_performance",
        "status": "ok",
        "finite": True,
        "parity": {"fixture": "small", "status": "ok", "passed": True},
        "diagnostics": {"atom_count": 4, "mesh_shape": [4, 4, 4]},
        "timings": [],
        "raw_output_path": "placeholder",
    }
    monkeypatch.setattr(pme_performance, "build_payload", lambda **_kw: dict(stub_payload))

    def _forbidden_write(*_args, **_kwargs):
        raise AssertionError("_write_payload must not run when --out-dir is omitted")

    monkeypatch.setattr(pme_performance, "_write_payload", _forbidden_write)
    pme_performance.main(["--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["raw_output_path"] is None

    events: list[str] = []
    real_sync = pme_performance.mx.synchronize
    real_clock = pme_performance.perf_counter

    def _spy_sync(*args, **kwargs):
        events.append("sync")
        return real_sync(*args, **kwargs)

    def _spy_clock():
        events.append("clock")
        return real_clock()

    monkeypatch.setattr(pme_performance.mx, "synchronize", _spy_sync)
    monkeypatch.setattr(pme_performance, "perf_counter", _spy_clock)
    row = pme_performance._time(
        "zero_warmup_sync",
        "pme",
        lambda: mx.array([1.0], dtype=mx.float32),
        eval_outputs=pme_performance._eval_all,
        warmups=0,
        iterations=1,
    )
    assert row.iterations == 1
    assert events[:2] == ["sync", "clock"]

    influence = mx.ones((4, 4, 4), dtype=mx.float32) * 2.0
    rho_hat = mx.ones((4, 4, 4), dtype=mx.complex64) * (1.0 + 0.5j)
    k_components = [
        mx.ones((4, 4, 4), dtype=mx.float32) * float(axis + 1)
        for axis in range(3)
    ]
    out = pme_performance._inverse_fft_potential_and_fields(
        influence,
        rho_hat,
        k_components,
        64,
    )
    mx.eval(*out)
    ref = (
        mx.real(mx.fft.ifftn(influence * rho_hat)) * 64.0,
        *[
            mx.real(mx.fft.ifftn((-1j * k_axis) * influence * rho_hat)) * 64.0
            for k_axis in k_components
        ],
    )
    mx.eval(*ref)
    for actual, expected in zip(out, ref, strict=True):
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=1e-5)

    monkeypatch.setattr(pme_performance.mx, "get_active_memory", lambda: 1000)
    monkeypatch.setattr(pme_performance.mx, "get_cache_memory", lambda: 2500)
    assert pme_performance._active_plus_cache_memory_bytes() == 3500
    monkeypatch.setattr(
        pme_performance.mx,
        "get_cache_memory",
        lambda: (_ for _ in ()).throw(RuntimeError("unavailable")),
    )
    assert pme_performance._active_plus_cache_memory_bytes() is None


def test_m5max_reference_opt_in_output_and_unchanged_json_skip(
    tmp_path,
    monkeypatch,
    capsys,
):
    target = tmp_path / "env.json"
    payload = {"status": "ok", "value": 1}
    assert _M5MAX_BENCH._write_json(target, payload) is True
    mtime_first = target.stat().st_mtime_ns
    assert _M5MAX_BENCH._write_json(target, payload) is False
    assert target.stat().st_mtime_ns == mtime_first
    assert _M5MAX_BENCH._write_json(target, {"status": "ok", "value": 2}) is True

    outside = tmp_path / "outside.json"
    outside.write_text('{"keep": true}\n', encoding="utf-8")
    link_target = tmp_path / "link.json"
    link_target.symlink_to(outside)
    assert _M5MAX_BENCH._write_json(link_target, payload) is True
    assert not link_target.is_symlink()
    assert json.loads(outside.read_text(encoding="utf-8")) == {"keep": True}

    out_env = tmp_path / "explicit-env.json"
    _M5MAX_BENCH.main(["environment", "--output", str(out_env), "--json"])
    printed = json.loads(capsys.readouterr().out)
    assert printed["raw_output_path"] == str(out_env)
    assert out_env.is_file()

    write_calls: list[Path] = []
    real_write = _M5MAX_BENCH._write_json

    def _spy_write(path: Path, data: dict):
        write_calls.append(Path(path))
        return real_write(path, data)

    monkeypatch.setattr(_M5MAX_BENCH, "_write_json", _spy_write)
    monkeypatch.setattr(
        _M5MAX_BENCH,
        "build_lammps_payload",
        lambda **_kw: {"status": "diagnostic", "blocker": None, "cases": []},
    )
    monkeypatch.setattr(
        _M5MAX_BENCH,
        "build_openmm_payload",
        lambda **_kw: {"status": "diagnostic", "blocker": None, "cases": []},
    )
    _M5MAX_BENCH.main(["run", "--json"])
    run_stdout = json.loads(capsys.readouterr().out)
    assert run_stdout["result_root"] is None
    assert run_stdout["environment"]["raw_output_path"] is None
    assert write_calls == []

    explicit_root = tmp_path / "suite-out"
    _M5MAX_BENCH.main(["run", "--output-root", str(explicit_root), "--json"])
    run_written = json.loads(capsys.readouterr().out)
    assert run_written["result_root"] == str(explicit_root)
    assert (explicit_root / "manifest.json").is_file()
    assert (explicit_root / "environment.json").is_file()
    assert (explicit_root / "lammps" / "manifest.json").is_file()
    assert (explicit_root / "openmm" / "manifest.json").is_file()


def test_md_performance_rss_platform_units(monkeypatch):
    monkeypatch.setattr(
        md_performance.resource,
        "getrusage",
        lambda _who: SimpleNamespace(ru_maxrss=2 * 1024 * 1024),
    )
    monkeypatch.setattr(md_performance, "sys", SimpleNamespace(platform="darwin"))
    assert md_performance._max_rss_mb() == pytest.approx(2.0)

    monkeypatch.setattr(
        md_performance.resource,
        "getrusage",
        lambda _who: SimpleNamespace(ru_maxrss=12_000_000),
    )
    monkeypatch.setattr(md_performance, "sys", SimpleNamespace(platform="linux"))
    assert md_performance._max_rss_mb() == pytest.approx(12_000_000 / 1024.0)


def test_md_performance_pre_timer_eval(monkeypatch):
    events: list[str] = []
    real_eval = md_performance.mx.eval
    real_clock = md_performance.perf_counter

    def _spy_eval(*args, **kwargs):
        events.append("eval")
        return real_eval(*args, **kwargs)

    def _spy_clock():
        events.append("clock")
        return real_clock()

    monkeypatch.setattr(md_performance.mx, "eval", _spy_eval)
    monkeypatch.setattr(md_performance, "perf_counter", _spy_clock)
    md_performance.run_synthetic_case(particles=8, steps=1, dt=0.002, mode="dense")
    assert events[0] == "eval"
    assert "clock" in events

    events.clear()
    md_performance.run_batched_synthetic_case(particles=8, replicas=2, steps=1, dt=0.002)
    assert events[0] == "eval"
    assert "clock" in events

    sync_events: list[str] = []
    real_sync = md_performance.mx.synchronize

    def _spy_sync(*args, **kwargs):
        sync_events.append("sync")
        return real_sync(*args, **kwargs)

    def _spy_atp_clock():
        sync_events.append("clock")
        return real_clock()

    from mlx_atomistic.prep.io import synthetic_prepared_system

    monkeypatch.setattr(md_performance.mx, "synchronize", _spy_sync)
    monkeypatch.setattr(md_performance, "perf_counter", _spy_atp_clock)
    md_performance.run_atp_case(
        prepared=synthetic_prepared_system(),
        steps=1,
        dt=0.001,
        sample_interval=1,
        diagnostic_interval=1,
        constraint_max_iterations=2,
        require_production=False,
    )
    assert sync_events[0] == "sync"
    assert "clock" in sync_events


def test_aceff2_benchmark_caches_package_identity_without_extra_weight_load(monkeypatch):
    bench = _load_script_module(
        "benchmark_aceff2_dedup_under_test", ROOT / "scripts" / "benchmark_aceff2.py"
    )
    from tests.helpers.tensornet2_numpy_oracle import make_synthetic_tensornet2_fixture

    cfg_dict, sd = make_synthetic_tensornet2_fixture(seed=0, coulomb_cutoff=None, scale=0.05)
    load_calls = {"count": 0}
    min_trace: list[str] = []

    def _fake_load_package(_target):
        load_calls["count"] += 1
        mx_sd = {k: mx.array(np.asarray(v, dtype=np.float32)) for k, v in sd.items()}
        return SimpleNamespace(
            config=cfg_dict,
            weights=mx_sd,
            manifest={
                "identity": {"source_sha256": "src_sha_test"},
                "files": [{"path": "model.safetensors", "sha256": "model_sha_test"}],
            },
        )

    real_eval = bench.mx.eval
    real_min = bench.minimize_energy

    def _spy_eval(*args, **kwargs):
        if len(args) == 1 and getattr(args[0], "shape", None) == (7, 3):
            min_trace.append("eval_pos1")
        return real_eval(*args, **kwargs)

    def _spy_minimize(*args, **kwargs):
        min_trace.append("minimize_energy")
        return real_min(*args, **kwargs)

    monkeypatch.setattr(bench, "load_mlip_safetensors_package", _fake_load_package)
    monkeypatch.setattr(bench.mx, "eval", _spy_eval)
    monkeypatch.setattr(bench, "minimize_energy", _spy_minimize)
    payload = bench.run_benchmark(
        mode="dev",
        fixture="acetate",
        batch_sizes=(1,),
        order=("cpu",),
        synthetic=False,
        warmup=0,
        repeats=1,
    )
    # One slot loads the package once instead of loading and discarding an extra time.
    assert load_calls["count"] == 1
    assert payload["runtime"]["source_sha256"] == "src_sha_test"
    assert payload["runtime"]["model_sha256"] == "model_sha_test"
    assert min_trace[:2] == ["eval_pos1", "minimize_energy"]
