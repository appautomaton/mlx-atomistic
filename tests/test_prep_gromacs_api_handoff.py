"""Tests for GROMACS parser fixes, structured error consumers, lazy prep API, and PME handoff."""

from __future__ import annotations

import importlib.util
import inspect
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = ROOT / "tests" / "fixtures" / "gromacs"


def _minimal_two_atom_top(
    *,
    defaults_row: str = "1 2 no",
    system_title: str = "Two-atom CH",
) -> str:
    return (
        "[ defaults ]\n"
        f"{defaults_row}\n\n"
        "[ atomtypes ]\n"
        "C 12.011 -0.15 A 0.3400 0.276144\n"
        "H  1.008  0.15 A 0.2500 0.125520\n\n"
        "[ moleculetype ]\n"
        "MOL 3\n\n"
        "[ atoms ]\n"
        "1 C 1 LIG C1 0\n"
        "2 H 1 LIG H1 0 0.15\n\n"
        "[ bonds ]\n"
        "1 2 1 0.109 \\\n"
        "  284512.0 ; continued bond force constant\n\n"
        "[ system ]\n"
        f"{system_title}\n\n"
        "[ molecules ]\n"
        "MOL 1\n"
    )


def test_gromacs_gro_glued_coordinates_glued_velocities_and_5_decimal_precision(
    tmp_path: Path,
) -> None:
    from mlx_atomistic.prep import import_gromacs_top_gro

    top = tmp_path / "glued.top"
    top.write_text(_minimal_two_atom_top())

    gro_glued = tmp_path / "glued.gro"
    gro_glued.write_text(
        "Glued full-width coordinates and velocities\n"
        "2\n"
        "    1LIG     C1    1-100.123-200.456-300.789-10.1234-20.5678-30.9012\n"
        "    1LIG     H1    2-100.014-200.456-300.789  1.2500-12.5000  0.5000\n"
        "   2.50000   2.60000   2.70000\n"
    )
    prepared = import_gromacs_top_gro(top_path=top, gro_path=gro_glued)
    np.testing.assert_allclose(
        prepared.positions,
        [[-1001.23, -2004.56, -3007.89], [-1000.14, -2004.56, -3007.89]],
        rtol=1e-6,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        prepared.velocities,
        [[-101.234, -205.678, -309.012], [12.5, -125.0, 5.0]],
        rtol=1e-6,
        atol=1e-4,
    )

    gro_5dec = tmp_path / "five-dec.gro"
    gro_5dec.write_text(
        "Variable 5-decimal (%10.5f) coordinates\n"
        "2\n"
        f"{'    1LIG     C1    1'}{-100.12345:10.5f}{-200.23456:10.5f}{-300.34567:10.5f}\n"
        f"{'    1LIG     H1    2'}{-100.01445:10.5f}{-200.23456:10.5f}{-300.34567:10.5f}\n"
        "   3.00000   3.00000   3.00000\n"
    )
    prepared_5dec = import_gromacs_top_gro(top_path=top, coords_path=gro_5dec)
    np.testing.assert_allclose(
        prepared_5dec.positions[0],
        [-1001.2345, -2002.3456, -3003.4567],
        rtol=1e-6,
        atol=1e-3,
    )
    np.testing.assert_allclose(prepared_5dec.velocities, np.zeros((2, 3), dtype=np.float32))


def test_gromacs_gro_errors_report_exact_path_and_line_numbers(tmp_path: Path) -> None:
    from mlx_atomistic.prep import TopologyImportError, import_gromacs_top_gro

    top = tmp_path / "err.top"
    top.write_text(_minimal_two_atom_top())

    bad_atom_gro = tmp_path / "bad-atom.gro"
    bad_atom_gro.write_text(
        "Bad atom on line 4\n"
        "2\n"
        "    1LIG     C1    1   0.000   0.000   0.000\n"
        "    1LIG     H1    2   0.109   not_a_float   0.000\n"
        "   2.50000   2.50000   2.50000\n"
    )
    with pytest.raises(TopologyImportError) as atom_exc:
        import_gromacs_top_gro(top_path=top, gro_path=bad_atom_gro)
    assert atom_exc.value.path == bad_atom_gro
    assert atom_exc.value.line_number == 4
    assert atom_exc.value.code == "gromacs_malformed_gro"
    assert atom_exc.value.blocker_string == "unsupported_terms:gromacs_malformed_gro"

    mixed_vel_gro = tmp_path / "mixed-vel.gro"
    mixed_vel_gro.write_text(
        "Mixed velocity columns\n"
        "2\n"
        "    1LIG     C1    1   0.000   0.000   0.000\n"
        "    1LIG     H1    2   0.109   0.000   0.000  0.1000  0.2000  0.3000\n"
        "   2.50000   2.50000   2.50000\n"
    )
    with pytest.raises(TopologyImportError) as vel_exc:
        import_gromacs_top_gro(top_path=top, gro_path=mixed_vel_gro)
    assert vel_exc.value.line_number == 4
    assert vel_exc.value.blocker_string == "unsupported_terms:gromacs_malformed_gro"

    bad_box_gro = tmp_path / "bad-box.gro"
    bad_box_gro.write_text(
        "Bad box on line 5\n"
        "2\n"
        "    1LIG     C1    1   0.000   0.000   0.000\n"
        "    1LIG     H1    2   0.109   0.000   0.000\n"
        "   2.50000  -1.00000   2.50000\n"
    )
    with pytest.raises(TopologyImportError) as box_exc:
        import_gromacs_top_gro(top_path=top, gro_path=bad_box_gro)
    assert box_exc.value.path == bad_box_gro
    assert box_exc.value.line_number == 5
    assert box_exc.value.blocker_string == "unsupported_terms:gromacs_invalid_periodic_box"


def test_gromacs_top_continuations_defaults3_atoms67_cgnr0_and_system_titles(
    tmp_path: Path,
) -> None:
    from mlx_atomistic.prep import TopologyImportError, import_gromacs_top_gro

    gro = tmp_path / "mini4.gro"
    gro.write_text(
        "4-atom fixture\n"
        "4\n"
        "    1LIG     C1    1   0.000   0.000   0.000\n"
        "    1LIG     H1    2   0.109   0.000   0.000\n"
        "    1LIG     O1    3   0.210   0.080   0.000\n"
        "    1LIG     H2    4   0.260   0.150   0.050\n"
        "   2.50000   2.50000   2.50000\n"
    )

    for title in (
        "#1 Solvated [Fe-S] ligand test",
        "[Complex A] #2 in water",
        "[unclosed bracket system title",
    ):
        top = tmp_path / "features.top"
        top.write_text(
            "[ defaults ]\n"
            "1 2 yes\n\n"
            "[ atomtypes ]\n"
            "C 12.011  0.10 A 0.3400 0.276144\n"
            "H  1.008  0.05 A 0.2500 0.125520\n"
            "O 15.999 -0.25 A 0.3000 0.210000\n\n"
            "[ moleculetype ]\n"
            "MOL 3\n\n"
            "[ atoms ]\n"
            "; 6-col (fallback charge & mass), 7-col (fallback mass), 8-col, all with cgnr == 0\n"
            "1 C 1 LIG C1 0\n"
            "2 H 1 LIG H1 0  0.05\n"
            "3 O 1 LIG O1 0 -0.20 15.999\n"
            "4 H 1 LIG H2 0  0.05  1.008\n\n"
            "[ bonds ]\n"
            "1 2 1 0.109 284512.0\n"
            "2 3 1 0.143 320000.0\n"
            "3 4 1 0.096 300000.0\n\n"
            "[ dihedrals ]\n"
            "1 2 3 4 3 \\\n"
            "  0.10 -0.20 0.30 \\ ; mid-continuation comment\n"
            "  -0.40 0.50 -0.60\n\n"
            "[ pairs ]\n"
            "1 4 1\n\n"
            "[ system ]\n"
            f"{title}\n\n"
            "[ molecules ]\n"
            "MOL 1\n"
        )
        prepared = import_gromacs_top_gro(top_path=top, coords_path=gro)
        np.testing.assert_allclose(prepared.charges, [0.10, 0.05, -0.20, 0.05], rtol=1e-6)
        np.testing.assert_allclose(prepared.masses, [12.011, 1.008, 15.999, 1.008], rtol=1e-6)
        np.testing.assert_allclose(prepared.rb_c5, [-0.60], rtol=1e-6)
        details = prepared.metadata.compatibility_report["term_details"]["nonbonded_exception"]
        assert details["fudge_lj"] == pytest.approx(1.0)
        assert details["fudge_qq"] == pytest.approx(1.0)
        pair_idx = prepared.nonbonded_exception_pairs.tolist().index([0, 3])
        np.testing.assert_allclose(
            prepared.nonbonded_exception_charge_product[pair_idx],
            0.10 * 0.05 * 1.0,
            rtol=1e-6,
        )

    # Identical gro_path and coords_path succeed, while conflicting or missing paths fail cleanly.
    same = import_gromacs_top_gro(top_path=top, gro_path=gro, coords_path=gro)
    assert same.atom_count == 4
    with pytest.raises(TopologyImportError, match="gromacs_missing_coordinates"):
        import_gromacs_top_gro(top_path=top)
    with pytest.raises(TopologyImportError, match="gromacs_conflicting_coordinates"):
        import_gromacs_top_gro(top_path=top, gro_path=gro, coords_path=tmp_path / "other.gro")


def test_gromacs_cross_section_duplicate_atomtypes_and_line_numbered_section_errors(
    tmp_path: Path,
) -> None:
    from mlx_atomistic.prep import TopologyImportError, import_gromacs_top_gro

    gro = FIXTURE_ROOT / "native-mini.gro"
    dup_top = tmp_path / "dup-atomtypes.top"
    dup_top.write_text(
        "[ defaults ]\n"
        "1 2 no\n\n"
        "[ atomtypes ]\n"
        "C 12.011 0.0 A 0.3400 0.276144\n"
        "H  1.008 0.0 A 0.2500 0.125520\n\n"
        "[ atomtypes ]\n"
        "O 15.999 0.0 A 0.3000 0.210000\n"
        "C 12.011 0.0 A 0.3500 0.300000\n\n"
        "[ moleculetype ]\n"
        "MOL 3\n"
    )
    with pytest.raises(TopologyImportError) as dup_exc:
        import_gromacs_top_gro(top_path=dup_top, gro_path=gro)
    assert dup_exc.value.path == dup_top
    assert dup_exc.value.line_number == 10
    assert dup_exc.value.section == "[ atomtypes ]"
    assert dup_exc.value.code == "gromacs_duplicate_atomtype"
    assert "unsupported_terms:gromacs_duplicate_atomtype" in dup_exc.value.blocker_string

    # Continued record error keeps the starting physical line number of the logical record.
    cont_err_top = tmp_path / "continued-bond-err.top"
    cont_err_top.write_text(
        "[ defaults ]\n"
        "1 2 no\n"
        "[ atomtypes ]\n"
        "C 12.011 0.0 A 0.3400 0.276144\n"
        "H  1.008 0.0 A 0.2500 0.125520\n"
        "[ moleculetype ]\n"
        "MOL 3\n"
        "[ atoms ]\n"
        "1 C 1 LIG C1 0 0.0 12.011\n"
        "2 H 1 LIG H1 0 0.0  1.008\n"
        "[ bonds ]\n"
        "1 2 \\\n"
        "  2 0.109 284512.0\n"
        "[ system ]\n"
        "Bad bond function\n"
        "[ molecules ]\n"
        "MOL 1\n"
    )
    with pytest.raises(TopologyImportError) as bond_exc:
        import_gromacs_top_gro(top_path=cont_err_top, gro_path=gro)
    assert bond_exc.value.line_number == 12
    assert bond_exc.value.section == "[ bonds ]"
    assert bond_exc.value.blocker_string == "unsupported_terms:gromacs_bond_function_2"


def test_structured_error_consumers_preserve_machine_blockers(tmp_path: Path) -> None:
    from mlx_atomistic.benchmarks.dhfr import _unsupported_terms_from_error
    from mlx_atomistic.prep import TopologyImportError
    from mlx_atomistic.prep.gpcrmd import _topology_import_error_blockers

    spec = importlib.util.spec_from_file_location(
        "openmm_mlx_parity",
        ROOT / "scripts" / "openmm_mlx_parity.py",
    )
    assert spec is not None and spec.loader is not None
    parity_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = parity_mod
    spec.loader.exec_module(parity_mod)

    err = TopologyImportError(
        code="gromacs_directive_settles",
        path=tmp_path / "water.top",
        line_number=22,
        section="[ settles ]",
        label="GROMACS topology file",
        detail="unsupported GROMACS directive [ settles ]",
        legacy_blocker="unsupported_terms:gromacs_directive_settles",
    )
    assert "line 22" in str(err)
    assert _topology_import_error_blockers(err) == ["unsupported_terms:gromacs_directive_settles"]
    assert _unsupported_terms_from_error(err) == ["gromacs_directive_settles"]

    bad_top = tmp_path / "settles.top"
    bad_top.write_text(
        (FIXTURE_ROOT / "native-mini.top").read_text() + "\n[ settles ]\n1 1 0.09572 0.15139\n"
    )
    report = parity_mod.run_gromacs_openmm_mlx_parity(
        top_path=bad_top,
        gro_path=FIXTURE_ROOT / "native-mini.gro",
        out_dir=tmp_path / "parity-out",
    )
    assert report.status == "blocked"
    assert report.blockers == ("unsupported_terms:gromacs_directive_settles",)
    assert report.unsupported_terms == ("gromacs_directive_settles",)


def test_lazy_prep_import_does_not_load_mlx_core_and_exposes_real_signatures() -> None:
    env = dict(os.environ)
    src_path = str(ROOT / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path

    code = """
import sys
import mlx_atomistic as ma

assert "prep" not in ma.__dict__
assert "mlx_atomistic.prep" not in sys.modules
assert "mlx.core" not in sys.modules

prep = ma.prep
assert prep is sys.modules["mlx_atomistic.prep"]
assert ma.__dict__["prep"] is prep
assert "mlx.core" not in sys.modules
assert "mlx" not in sys.modules
assert "mlx_atomistic.prep.runner" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    import mlx_atomistic.prep as prep

    required_new_exports = {
        "PreparedSimulationBundle",
        "build_charmm_psf_mass_prelude",
        "build_mlx_simulation_bundle",
        "configure_prepared_pme",
        "initialize_velocities",
        "run_gpcrmd_mlx",
        "write_view_pdb",
    }
    assert required_new_exports.issubset(set(prep.__all__))
    assert set(prep.__all__) == set(prep._EXPORTS)
    assert set(prep.__all__).issubset(set(dir(prep)))

    sig = inspect.signature(prep.build_mlx_system)
    params = sig.parameters
    assert "prepared" in params
    assert "restraint_k" in params and params["restraint_k"].default == 0.0
    assert "require_production" in params and params["require_production"].default is False
    assert "constraint_max_iterations" in params
    assert all(p.kind not in {p.VAR_POSITIONAL, p.VAR_KEYWORD} for p in params.values())

    for name in prep.__all__:
        assert getattr(prep, name) is not None


def test_end_to_end_configure_prepared_pme_and_simulation_bundle_nvt() -> None:
    from mlx_atomistic.md import LangevinThermostat, simulate_nvt
    from mlx_atomistic.prep import (
        PreparedSimulationBundle,
        build_mlx_simulation_bundle,
        configure_prepared_pme,
        import_gromacs_top_gro,
        initialize_velocities,
    )

    prepared = import_gromacs_top_gro(
        top_path=FIXTURE_ROOT / "native-mini.top",
        coords_path=FIXTURE_ROOT / "native-mini.gro",
    )

    non_periodic = replace(
        prepared,
        cell_lengths=np.asarray([], dtype=np.float32),
        cell_matrix=np.asarray([], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="periodic"):
        configure_prepared_pme(non_periodic)

    pme_prepared = configure_prepared_pme(prepared, cutoff=9.0, ewald_error_tolerance=5e-4)
    assert pme_prepared.metadata.compatibility_report["electrostatics_model"] == "pme"
    assert "pme" in pme_prepared.metadata.compatibility_report["supported_terms"]
    assert pme_prepared.pme_mesh_shape.shape == (3,)
    assert int(pme_prepared.pme_assignment_order[0]) == 4
    assert float(pme_prepared.pme_real_cutoff[0]) == pytest.approx(9.0)

    bundle = build_mlx_simulation_bundle(pme_prepared)
    assert isinstance(bundle, PreparedSimulationBundle)
    assert bundle.unit_system is not None
    assert bundle.unit_system.kinetic_energy_scale == pytest.approx(0.01)
    assert bundle.unit_system.force_to_acceleration_scale == pytest.approx(100.0)
    assert bundle.unit_system.boltzmann_constant == pytest.approx(0.00831446261815324)
    assert bundle.constraints is not None
    assert any(getattr(term, "electrostatics", None) == "pme" for term in bundle.force_terms)

    cfg = bundle.simulation_config(dt=0.001, steps=2)
    assert cfg.dt == pytest.approx(0.001)
    assert cfg.steps == 2
    assert cfg.kinetic_energy_scale == pytest.approx(0.01)
    assert cfg.force_to_acceleration_scale == pytest.approx(100.0)
    assert cfg.boltzmann_constant == pytest.approx(0.00831446261815324)

    override_cfg = bundle.simulation_config(dt=0.001, steps=2, sample_interval=2)
    assert override_cfg.sample_interval == 2

    velocities = initialize_velocities(
        pme_prepared,
        np.asarray(bundle.system.masses, dtype=np.float32),
        temperature=300.0,
        seed=7,
        kinetic_energy_scale=bundle.unit_system.kinetic_energy_scale,
        boltzmann_constant=bundle.unit_system.boltzmann_constant,
    )
    result = simulate_nvt(
        bundle.system.positions,
        velocities,
        masses=bundle.system.masses,
        cell=bundle.system.cell,
        force_terms=bundle.force_terms,
        constraints=bundle.constraints,
        config=cfg,
        thermostat=LangevinThermostat(temperature=300.0, friction=1.0, seed=7),
    )
    assert np.asarray(result.potential_energy).shape[0] >= 2
    assert np.all(np.isfinite(np.asarray(result.potential_energy)))
    assert np.all(np.isfinite(np.asarray(result.final_state.positions)))
    assert float(np.max(np.asarray(result.constraint_max_error))) < 1.0e-4


@pytest.mark.parametrize("prefix", ["#include", "# include", "#\tinclude"])
def test_gromacs_system_directive_still_rejects_unexpanded_cpp_directives(
    tmp_path: Path,
    prefix: str,
) -> None:
    from mlx_atomistic.prep import TopologyImportError, import_gromacs_top_gro

    gro = FIXTURE_ROOT / "native-mini.gro"
    cpp_after_sys = tmp_path / "cpp-after-system.top"
    base_top = (FIXTURE_ROOT / "native-mini.top").read_text()
    injected = base_top.replace(
        "[ molecules ]",
        f'{prefix} "sneaky.itp"\n\n[ molecules ]',
    )
    cpp_after_sys.write_text(injected)
    with pytest.raises(
        TopologyImportError,
        match="unsupported_terms:gromacs_preprocessor_directive:include",
    ):
        import_gromacs_top_gro(top_path=cpp_after_sys, gro_path=gro)


def test_gromacs_dihedral_requires_integer_multiplicity(tmp_path: Path) -> None:
    from mlx_atomistic.prep import TopologyImportError, import_gromacs_top_gro

    top = tmp_path / "torsion.top"
    gro = FIXTURE_ROOT / "native-mini.gro"
    original = (FIXTURE_ROOT / "native-mini.top").read_text()
    row = "1 2 3 4 1 0.0 1.5 3"
    top.write_text(original.replace(row, row[:-1] + "2.5"))
    with pytest.raises(TopologyImportError, match="gromacs_malformed_dihedrals") as error:
        import_gromacs_top_gro(top_path=top, gro_path=gro)
    assert error.value.section == "[ dihedrals ]"
    assert error.value.line_number == original.splitlines().index(row) + 1

    top.write_text(original.replace(row, row[:-1] + "2.999"))
    prepared = import_gromacs_top_gro(top_path=top, gro_path=gro)
    np.testing.assert_array_equal(prepared.dihedral_periodicity, [3, 3])


def test_bundle_resolves_physical_units_before_constructing_pme() -> None:
    from mlx_atomistic.prep import (
        build_mlx_simulation_bundle,
        configure_prepared_pme,
        import_gromacs_top_gro,
    )
    from mlx_atomistic.units import COULOMB_CONSTANT_KJ_MOL_NM

    prepared = import_gromacs_top_gro(
        top_path=FIXTURE_ROOT / "native-mini.top",
        gro_path=FIXTURE_ROOT / "native-mini.gro",
    )
    report = dict(prepared.metadata.compatibility_report)
    report.pop("production_force_field", None)
    report.pop("physical_units", None)
    metadata = replace(
        prepared.metadata,
        units={**prepared.metadata.units, "coordinates": "nm"},
        compatibility_report=report,
    )
    in_nm = replace(
        prepared,
        metadata=metadata,
        positions=prepared.positions / 10,
        reference_positions=prepared.reference_positions / 10,
        velocities=prepared.velocities / 10,
        cell_lengths=prepared.cell_lengths / 10,
        cell_matrix=prepared.cell_matrix / 10,
        sigma=prepared.sigma / 10,
        nonbonded_exception_sigma=prepared.nonbonded_exception_sigma / 10,
        bond_length=prepared.bond_length / 10,
        bond_k=prepared.bond_k * 100,
        constraint_distance=prepared.constraint_distance / 10,
    )
    bundle = build_mlx_simulation_bundle(configure_prepared_pme(in_nm, cutoff=0.9))
    term = next(t for t in bundle.force_terms if getattr(t, "electrostatics", None) == "pme")
    assert bundle.unit_system.coulomb_constant == pytest.approx(COULOMB_CONSTANT_KJ_MOL_NM)
    assert term.coulomb_constant == pytest.approx(COULOMB_CONSTANT_KJ_MOL_NM)
    assert term.pme_plan.coulomb_constant == pytest.approx(COULOMB_CONSTANT_KJ_MOL_NM)
    assert bundle.simulation_config(dt=0.001).kinetic_energy_scale == 1.0

    original = build_mlx_simulation_bundle(configure_prepared_pme(prepared, cutoff=9.0))
    original_term = next(
        t for t in original.force_terms if getattr(t, "electrostatics", None) == "pme"
    )
    energy, forces = term.energy_forces(bundle.system.positions, cell=bundle.system.cell)
    energy_a, forces_a = original_term.energy_forces(
        original.system.positions, cell=original.system.cell
    )
    np.testing.assert_allclose(float(energy), float(energy_a), atol=2e-5)
    np.testing.assert_allclose(np.asarray(forces) / 10, np.asarray(forces_a), atol=2e-5)


def test_reduced_bundle_preserves_dimensionless_scales() -> None:
    from mlx_atomistic.prep import build_mlx_simulation_bundle
    from mlx_atomistic.prep.io import synthetic_prepared_system

    bundle = build_mlx_simulation_bundle(synthetic_prepared_system())
    assert bundle.unit_system is None
    config = bundle.simulation_config(dt=0.001)
    assert config.kinetic_energy_scale == config.force_to_acceleration_scale == 1.0
    assert config.boltzmann_constant == 1.0


def test_errors_multi_code_prose_extraction_and_pme_edge_cases() -> None:
    from mlx_atomistic.md import LangevinThermostat, MonteCarloBarostat, simulate_npt, simulate_nve
    from mlx_atomistic.prep import (
        TopologyImportError,
        build_mlx_simulation_bundle,
        configure_prepared_pme,
        import_gromacs_top_gro,
        initialize_velocities,
    )
    from mlx_atomistic.prep._errors import extract_unsupported_term_names

    assert extract_unsupported_term_names(
        "blocked: unsupported_terms:amber_cap,amber_perturbation"
    ) == ("amber_cap", "amber_perturbation")

    multi_err = TopologyImportError(
        "blocked import",
        codes=("amber_cap", "amber_perturbation"),
        label="AMBER prmtop",
        detail="multiple unsupported flags",
    )
    assert "blocked import (multiple unsupported flags)" in str(multi_err)
    assert "code: amber_cap |" not in str(multi_err)
    assert multi_err.blocker_string == "unsupported_terms:amber_cap,amber_perturbation"

    prepared = import_gromacs_top_gro(
        top_path=FIXTURE_ROOT / "native-mini.top",
        coords_path=FIXTURE_ROOT / "native-mini.gro",
    )

    # Triclinic cell_matrix rejection and oversized cutoff rejection.
    triclinic = replace(
        prepared,
        cell_matrix=np.asarray(
            [[25.0, 0.0, 0.0], [4.0, 25.0, 0.0], [0.0, 0.0, 25.0]],
            dtype=np.float32,
        ),
    )
    with pytest.raises(ValueError, match="orthorhombic"):
        configure_prepared_pme(triclinic)
    with pytest.raises(ValueError, match="cutoff"):
        configure_prepared_pme(prepared, cutoff=50.0)
    with pytest.raises(ValueError, match="integers"):
        configure_prepared_pme(prepared, grid_shape=(16, 16, True))  # type: ignore[arg-type]

    # Pre-existing `report["electrostatics"] = "cutoff"` is cleared and non-neutral selects plasma.
    stale_meta = replace(
        prepared.metadata,
        compatibility_report={
            **prepared.metadata.compatibility_report,
            "electrostatics": "cutoff",
        },
    )
    charged_charges = np.asarray(prepared.charges, dtype=np.float32).copy()
    charged_charges[0] += 1.0
    charged = replace(prepared, metadata=stale_meta, charges=charged_charges)
    pme_charged = configure_prepared_pme(charged, cutoff=9.0)
    assert "electrostatics" not in pme_charged.metadata.compatibility_report
    assert str(pme_charged.pme_background_policy[0]) == "uniform_neutralizing_plasma"

    bundle = build_mlx_simulation_bundle(pme_charged)
    vel = initialize_velocities(
        pme_charged,
        np.asarray(bundle.system.masses, dtype=np.float32),
        temperature=300.0,
        seed=11,
        kinetic_energy_scale=bundle.unit_system.kinetic_energy_scale,
        boltzmann_constant=bundle.unit_system.boltzmann_constant,
    )
    nve_res = simulate_nve(
        bundle.system.positions,
        vel,
        masses=bundle.system.masses,
        cell=bundle.system.cell,
        force_terms=bundle.force_terms,
        constraints=bundle.constraints,
        config=bundle.simulation_config(dt=0.001, steps=2),
    )
    assert np.all(np.isfinite(np.asarray(nve_res.potential_energy)))

    npt_res = simulate_npt(
        bundle.system.positions,
        vel,
        masses=bundle.system.masses,
        cell=bundle.system.cell,
        molecule_ids=bundle.system.molecule_ids,
        force_terms=bundle.force_terms,
        constraints=bundle.constraints,
        config=bundle.simulation_config(dt=0.001, steps=2),
        thermostat=LangevinThermostat(temperature=300.0, friction=1.0, seed=11),
        barostat=MonteCarloBarostat(pressure=1.0, temperature=300.0, interval=1, seed=13),
    )
    assert npt_res.barostat_metadata["molecule_count"] == 2
    assert np.all(np.isfinite(np.asarray(npt_res.potential_energy)))
