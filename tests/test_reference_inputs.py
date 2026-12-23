from __future__ import annotations

import hashlib
import importlib
import io
import json
import sys
from pathlib import Path

import pytest

from mlx_atomistic.benchmarks._paths import REFERENCE_INPUTS_ROOT
from mlx_atomistic.benchmarks._reference_inputs import (
    MANIFEST_PATH,
    REFERENCE_INPUTS_ENV_VAR,
    ReferenceInputIntegrityError,
    ReferenceInputMissingError,
    _parse_asset,
    default_reference_input_path,
    load_reference_inputs_manifest,
    reference_inputs_root,
    resolve_reference_input,
)
from mlx_atomistic.benchmarks.dhfr_npt import (
    DHFRNPTValidationError,
    load_validation_contract,
    validate_source_manifest,
)
from mlx_atomistic.benchmarks.dhfr_npt_v2 import load_contract as load_v2_contract
from scripts import materialize_reference_inputs as materializer


def _fake_manifest_entry(asset_id: str, payload: bytes) -> dict:
    return {
        "asset_id": asset_id,
        "local_relpath": asset_id,
        "groups": ["openmm", "md"],
        "byte_size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "upstream": {
            "project": "openmm",
            "tag": "8.5.1",
            "commit": "0" * 40,
            "repo": "https://github.com/openmm/openmm.git",
            "repo_relpath": "examples/benchmarks/sample.dat",
            "raw_url": "https://example.invalid/sample.dat",
        },
    }


def test_manifest_lists_21_pinned_assets_without_vendor_paths():
    assets = load_reference_inputs_manifest(MANIFEST_PATH)
    assert len(assets) == 21
    for asset_id, asset in assets.items():
        assert asset_id == asset.asset_id
        assert asset.byte_size > 0
        assert len(asset.sha256) == 64
        int(asset.sha256, 16)
    raw = MANIFEST_PATH.read_text(encoding="utf-8")
    for forbidden in ("vendors/", "quantum-espresso/", "cp2k/data"):
        assert forbidden not in raw


def test_reference_inputs_root_precedence_and_empty_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.delenv(REFERENCE_INPUTS_ENV_VAR, raising=False)
    assert reference_inputs_root() == Path("results") / "reference-inputs"

    env_root = tmp_path / "env-ref"
    monkeypatch.setenv(REFERENCE_INPUTS_ENV_VAR, str(env_root))
    assert reference_inputs_root() == env_root

    explicit = tmp_path / "explicit-ref"
    assert reference_inputs_root(explicit) == explicit
    assert default_reference_input_path("qe/7.5/H-q1.gth") == env_root / "qe/7.5/H-q1.gth"

    with pytest.raises(ValueError, match="must not be empty"):
        reference_inputs_root("")
    with pytest.raises(ValueError, match="must not be empty"):
        reference_inputs_root("   ")


@pytest.mark.parametrize("bad_relpath", ["", ".", "../escape", "a/../b", "a\\b", "/abs/path"])
def test_parse_asset_rejects_unsafe_local_relpath(bad_relpath: str):
    entry = _fake_manifest_entry("openmm/8.5.1/sample.dat", b"abc")
    entry["local_relpath"] = bad_relpath
    with pytest.raises(ValueError, match="safe"):
        _parse_asset(entry)


def test_parse_asset_rejects_non_hex_sha256():
    entry = _fake_manifest_entry("openmm/8.5.1/sample.dat", b"abc")
    entry["sha256"] = "z" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        _parse_asset(entry)


def test_resolve_reference_input_verifies_and_blocks_symlink_escape(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    asset_id = "qe/7.5/H-q1.gth"
    asset = load_reference_inputs_manifest(MANIFEST_PATH)[asset_id]
    ref_root = tmp_path / "ref-store"
    fake_vendor = tmp_path / "vendors" / "quantum-espresso" / "pseudo" / "H-q1.gth"
    fake_vendor.parent.mkdir(parents=True)
    fake_vendor.write_bytes(b"should never be read as fallback")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(REFERENCE_INPUTS_ENV_VAR, str(ref_root))

    with pytest.raises(ReferenceInputMissingError, match="materialize_reference_inputs.py"):
        resolve_reference_input(asset_id)

    target = ref_root / asset_id
    target.parent.mkdir(parents=True)
    # Symlink escaping the reference-inputs store must fail closed even before hashing.
    target.symlink_to(fake_vendor)
    with pytest.raises(ReferenceInputIntegrityError, match="escapes reference-inputs root"):
        resolve_reference_input(asset_id)
    target.unlink()

    # Same-size wrong bytes must trigger SHA-256 mismatch (not just size mismatch).
    target.write_bytes(b"X" * asset.byte_size)
    with pytest.raises(ReferenceInputIntegrityError, match="SHA-256 mismatch"):
        resolve_reference_input(asset_id)

    assert resolve_reference_input(asset_id, verify_sha256=False) == target

    # Happy path with real asset copied from primary store when available.
    real_asset = Path(__file__).resolve().parents[1] / "results/reference-inputs" / asset_id
    if real_asset.is_file():
        target.write_bytes(real_asset.read_bytes())
        assert resolve_reference_input(asset_id) == target


def test_materializer_copies_verifies_replaces_symlink_and_rejects_drift(tmp_path: Path):
    payload = b"pinned openmm benchmark bytes\n"
    asset = _fake_manifest_entry("openmm/8.5.1/sample.dat", payload)
    vendors = tmp_path / "vendors"
    vendor_file = vendors / "openmm" / "examples" / "benchmarks" / "sample.dat"
    vendor_file.parent.mkdir(parents=True)
    vendor_file.write_bytes(payload)
    out = tmp_path / "out"

    copied = materializer.materialize_assets([asset], output_dir=out, from_vendors=vendors)
    assert copied["ok"] == 1 and copied["failed"] == 0
    assert copied["results"][0]["action"] == "copied_from_vendors"

    # Re-running is idempotent.
    second = materializer.materialize_assets([asset], output_dir=out, from_vendors=vendors)
    assert second["ok"] == 1 and second["results"][0]["action"] == "already_valid"

    verified = materializer.verify_assets([asset], output_dir=out)
    assert verified["ok"] == 1 and verified["failed"] == 0

    # A symlinked destination pointing to valid bytes must be replaced with a real file.
    dest = out / asset["local_relpath"]
    dest.unlink()
    dest.symlink_to(vendor_file)
    replaced = materializer.materialize_assets([asset], output_dir=out, from_vendors=vendors)
    assert replaced["ok"] == 1 and replaced["results"][0]["action"] == "copied_from_vendors"
    assert not dest.is_symlink()

    drifted_out = tmp_path / "drifted-out"
    vendor_file.write_bytes(b"upgraded openmm file contents\n")
    rejected = materializer.materialize_assets(
        [asset], output_dir=drifted_out, from_vendors=vendors
    )
    assert rejected["ok"] == 0 and rejected["failed"] == 1
    assert rejected["results"][0]["action"] == "copy_from_vendors"
    assert "mismatch" in rejected["results"][0]["detail"]
    assert not (drifted_out / asset["local_relpath"]).exists()


def test_materializer_fetch_security_and_cleanup(tmp_path: Path):
    payload = b"good fetched payload\n"
    asset = _fake_manifest_entry("openmm/8.5.1/sample.dat", payload)
    out = tmp_path / "fetched"

    # Reject non-https URLs before opening.
    insecure = _fake_manifest_entry("openmm/8.5.1/sample.dat", payload)
    insecure["upstream"]["raw_url"] = "file:///etc/passwd"
    insecure_report = materializer.materialize_assets(
        [insecure], output_dir=out, fetch=True
    )
    assert insecure_report["failed"] == 1
    assert "https://" in insecure_report["results"][0]["detail"]
    assert not (out / insecure["local_relpath"]).exists()

    # Reject oversize stream without waiting for unbounded writes.
    oversize_report = materializer.materialize_assets(
        [asset],
        output_dir=out,
        fetch=True,
        url_opener=lambda _url: io.BytesIO(payload + b"extra"),
    )
    assert oversize_report["failed"] == 1
    assert "exceeded expected byte_size" in oversize_report["results"][0]["detail"]
    assert list(out.rglob("*.tmp")) == []

    # Reject corrupted bytes and clean up temp file.
    bad_report = materializer.materialize_assets(
        [asset],
        output_dir=out,
        fetch=True,
        url_opener=lambda _url: io.BytesIO(b"bad bytes"),
    )
    assert bad_report["failed"] == 1
    assert not (out / asset["local_relpath"]).exists()
    assert list(out.rglob("*.tmp")) == []

    # Good download writes atomically.
    good_report = materializer.materialize_assets(
        [asset],
        output_dir=out,
        fetch=True,
        url_opener=lambda _url: io.BytesIO(payload),
    )
    assert good_report["ok"] == 1 and good_report["failed"] == 0
    assert (out / asset["local_relpath"]).read_bytes() == payload


def test_materializer_rejects_traversal_manifest_and_cli_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    bad_entry = _fake_manifest_entry("openmm/8.5.1/sample.dat", b"abc")
    bad_entry["local_relpath"] = "../escape.dat"
    manifest_file = tmp_path / "bad-manifest.json"
    manifest_file.write_text(
        json.dumps(
            {"schema": "mlx-atomistic.reference-inputs-manifest.v1", "assets": [bad_entry]}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="safe"):
        materializer.load_manifest(manifest_file)

    assert "md" in materializer.GROUPS
    assert "dhfr" in materializer.GROUPS
    assert "apoa1" in materializer.GROUPS

    good_entry = _fake_manifest_entry("openmm/8.5.1/sample.dat", b"abc")
    good_manifest = tmp_path / "good-manifest.json"
    good_manifest.write_text(
        json.dumps(
            {"schema": "mlx-atomistic.reference-inputs-manifest.v1", "assets": [good_entry]}
        ),
        encoding="utf-8",
    )
    out = tmp_path / "cli-out"
    code = materializer.main(
        ["--verify-only", "--manifest", str(good_manifest), "--output-dir", str(out), "--json"]
    )
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "verify" and payload["failed"] == 1


def test_module_defaults_stay_relative_under_absolute_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    abs_root = (tmp_path / "abs-ref-store").resolve()
    monkeypatch.setenv(REFERENCE_INPUTS_ENV_VAR, str(abs_root))
    for module_name in (
        "mlx_atomistic.benchmarks.dhfr",
        "scripts.prepare_openmm_dhfr_explicit",
        "scripts.prepare_openmm_dhfr_implicit",
        "scripts.benchmark_openmm_dhfr",
    ):
        module = importlib.import_module(module_name)
        importlib.reload(module)

    dhfr = sys.modules["mlx_atomistic.benchmarks.dhfr"]
    explicit = sys.modules["scripts.prepare_openmm_dhfr_explicit"]
    implicit = sys.modules["scripts.prepare_openmm_dhfr_implicit"]
    bench = sys.modules["scripts.benchmark_openmm_dhfr"]

    assert not dhfr.OPENMM_DHFR_SOLVATED.is_absolute()
    assert dhfr.OPENMM_DHFR_SOLVATED.is_relative_to(REFERENCE_INPUTS_ROOT)
    assert not explicit.OPENMM_DHFR_SOLVATED.is_absolute()
    assert not explicit.OPENMM_BENCHMARK_SOURCE.is_absolute()
    assert not explicit.APOA1_SPEC.source_pdb.is_absolute()
    assert not implicit.OPENMM_DHFR_MINIMIZED.is_absolute()
    assert not bench.OPENMM_DHFR_MINIMIZED.is_absolute()
    assert not bench.OPENMM_DHFR_SOLVATED.is_absolute()


def test_historical_and_decoupled_5dfr_manifests_validate_against_v1_and_v2():
    v1 = load_validation_contract()
    v2 = load_v2_contract()
    assert v1["target"] == v2["target"]
    assert "pdb_path" not in v1["target"]
    assert "vendor_benchmark_path" not in v1["target"]

    target = v1["target"]
    workload = v1["workload"]
    for pdb_path, bench_path in (
        (
            "vendors/openmm/examples/benchmarks/5dfr_solv-cube_equil.pdb",
            "vendors/openmm/examples/benchmarks/benchmark.py",
        ),
        (
            f"results/reference-inputs/{target['pdb_asset_id']}",
            f"results/reference-inputs/{target['benchmark_asset_id']}",
        ),
    ):
        manifest = {
            "schema": "mlx-atomistic.openmm-5dfr-preparation.v1",
            "case_id": target["case_id"],
            "source": {
                "pdb": {"path": pdb_path, "sha256": target["pdb_sha256"]},
                "vendor_benchmark": {
                    "path": bench_path,
                    "sha256": target["vendor_benchmark_sha256"],
                },
                "forcefield_resources": [
                    {"resource": f"openmm.app/data/{name}", "sha256": digest}
                    for name, digest in target["forcefield_resources"].items()
                ],
            },
            "identity": {
                "atom_count": target["atom_count"],
                "molecule_count": target["molecule_count"],
                "molecule_identity_sha256": target["molecule_identity_sha256"],
                "atom_order_sha256": target["atom_order_sha256"],
            },
            "forces": {
                "classes_sha256": target["force_classes_sha256"],
                "parameters_sha256": target["parameters_sha256"],
                "constraints_sha256": target["constraints_sha256"],
            },
            "construction": {
                "forcefield_files": ["amber99sb.xml", "tip3p.xml"],
                "nonbonded_method": "PME",
                "constraints": "HBonds",
                "rigid_water": True,
                "hydrogen_mass_amu": workload["hydrogen_mass_amu"],
            },
            "pme": dict(workload["pme"]),
        }
        assert all(validate_source_manifest(manifest, v1).values())
        assert all(validate_source_manifest(manifest, v2).values())

        bad_pdb_sha = json.loads(json.dumps(manifest))
        bad_pdb_sha["source"]["pdb"]["sha256"] = "0" * 64
        with pytest.raises(DHFRNPTValidationError, match="pdb_sha256"):
            validate_source_manifest(bad_pdb_sha, v1)

        bad_bench_sha = json.loads(json.dumps(manifest))
        bad_bench_sha["source"]["vendor_benchmark"]["sha256"] = "0" * 64
        with pytest.raises(DHFRNPTValidationError, match="vendor_benchmark_sha256"):
            validate_source_manifest(bad_bench_sha, v1)

        bad_bench_name = json.loads(json.dumps(manifest))
        bad_bench_name["source"]["vendor_benchmark"]["path"] = "other_script.py"
        with pytest.raises(DHFRNPTValidationError, match="benchmark_filename"):
            validate_source_manifest(bad_bench_name, v1)
