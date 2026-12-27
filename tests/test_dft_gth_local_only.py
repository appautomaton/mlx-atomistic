"""Focused tests for explicitly declared local-only GTH pseudopotentials."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic._session import model_contracts as session_model_contracts
from mlx_atomistic.dft import (
    BandPath,
    GammaCenteredGrid,
    GTHProjectorChannel,
    KPoint,
    NonlocalProjectorData,
    PeriodicCollinearSpinConfig,
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicGTHNonlocalOperator,
    PeriodicKohnShamOperator,
    PeriodicSCFConfig,
    PeriodicStressConfig,
    PlaneWaveBasis,
    PseudopotentialData,
    PseudopotentialFormat,
    RadialGrid,
    RealSpaceGrid,
    periodic_analytic_stress,
    periodic_finite_difference_stress,
    periodic_scf_calculation_contract,
    periodic_scf_forces,
    read_gth,
    run_periodic_band_structure,
    run_periodic_scf,
)
from mlx_atomistic.dft import periodic_gth as periodic_gth_module
from mlx_atomistic.dft._compact import _CompactBatch, _CompactBatchPolicy, _CompactLaneState
from mlx_atomistic.dft._periodic_artifact_contracts import _calculation_fingerprint
from mlx_atomistic.dft._pseudopotential_identity import _pseudopotential_fingerprint

_STANDALONE_LOCAL_H = (
    "Goedecker pseudopotential for H\n"
    "    1   1  070301 zatom,zion,pspdat\n"
    "10 11 -1 2 2001 0  pspcod,pspxc,lmax,lloc,mmax,r2well\n"
    "     0.20000000    2    -4.17890044     0.72446331  rloc nloc c1 c2\n"
    "    0  nnonloc\n"
)

_DATABASE_MIXED = (
    "H GTH-PBE-q1 GTH-PBE\n"
    "    1\n"
    "     0.20000000    2    -4.17890044     0.72446331\n"
    "    0\n"
    "He GTH-PBE-q2 GTH-PBE\n"
    "    2\n"
    "     0.20000000    2    -9.11202340     1.69836797\n"
    "    0\n"
    "C GTH-PBE-q4 GTH-PBE\n"
    "    2    2\n"
    "     0.33847124    2    -8.80367398     1.33921085\n"
    "    2\n"
    "     0.30257575    1     9.62248665\n"
    "     0.29150694    0\n"
)


def _local_h_pseudo(*, local_only: bool = True) -> PseudopotentialData:
    return PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.2,
        gth_coefficients=(-4.17890044, 0.72446331),
        gth_channels=(),
        gth_local_only=local_only,
    )


def _projecting_h_pseudo() -> PseudopotentialData:
    return PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.2,
        gth_coefficients=(-4.17890044, 0.72446331),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )


def test_gth_local_only_parser_accepts_standalone_and_database_entries(tmp_path: Path):
    standalone_path = tmp_path / "H-q1.gth"
    standalone_path.write_text(_STANDALONE_LOCAL_H)
    h_standalone = read_gth(standalone_path, element="H")
    assert h_standalone.gth_local_only is True
    assert h_standalone.gth_channels == ()
    assert h_standalone.nonlocal_projectors == ()
    assert h_standalone.nonlocal_available is False

    db_path = tmp_path / "GTH_POTENTIALS"
    db_path.write_text(_DATABASE_MIXED)
    h_db = read_gth(db_path, element="H", name="GTH-PBE-q1")
    he_db = read_gth(db_path, element="He", name="GTH-PBE-q2")
    c_db = read_gth(db_path, element="C", name="GTH-PBE-q4")

    assert h_db.gth_local_only is True and h_db.gth_channels == ()
    assert he_db.gth_local_only is True and he_db.gth_channels == ()
    assert c_db.gth_local_only is False and len(c_db.gth_channels) == 1
    assert c_db.nonlocal_available is True
    assert _pseudopotential_fingerprint(h_standalone) == _pseudopotential_fingerprint(h_db)

    # A positive channel count with zero usable projectors is not an explicit zero.
    pos_empty_standalone = tmp_path / "H-pos-empty.gth"
    pos_empty_standalone.write_text(
        "Goedecker pseudopotential for H\n"
        "    1   1  070301\n"
        "10 11 0 2 2001 0\n"
        "     0.20000000    2    -4.17890044     0.72446331\n"
        "    1\n"
        "     0.20000000    0\n"
    )
    parsed_pos_empty = read_gth(pos_empty_standalone, element="H")
    assert parsed_pos_empty.gth_channels == ()
    assert parsed_pos_empty.gth_local_only is False

    pos_empty_db = tmp_path / "GTH_POS_EMPTY"
    pos_empty_db.write_text(
        "H GTH-PBE-q1\n"
        "    1\n"
        "     0.20000000    2    -4.17890044     0.72446331\n"
        "    1\n"
        "     0.20000000    0\n"
        "He GTH-PBE-q2\n"
        "    2\n"
        "     0.20000000    2    -9.11202340     1.69836797\n"
        "    0\n"
    )
    parsed_db_pos_empty = read_gth(pos_empty_db, element="H", name="GTH-PBE-q1")
    assert parsed_db_pos_empty.gth_channels == ()
    assert parsed_db_pos_empty.gth_local_only is False
    assert read_gth(pos_empty_db, element="He", name="GTH-PBE-q2").gth_local_only is True


@pytest.mark.parametrize(
    ("body", "match"),
    [
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 -1 2 2001 0\n"
            "0.2 2 -4.1 0.7\n-1\n",
            "non-negative",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 -1 2 2001 0\n"
            "0.2 2 -4.1 0.7\n0 1\n",
            "unexpected numeric data",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 -1 2 2001 0\n"
            "0.2 2 -4.1 0.7\n0\n0.3 1 0.5\n",
            "unexpected trailing data",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 0 2 2001 0\n"
            "0.2 2 -4.1 0.7\n1\n",
            "incomplete",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 0 2 2001 0\n"
            "0.2 2 -4.1 0.7\n1\n0.2 -1\n",
            "non-negative",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 0 2 2001 0\n"
            "0.2 2 -4.1 0.7\n1\n0.2 0 1.25\n",
            "zero-projector channel",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 0 2 2001 0\n"
            "0.2 2 -4.1 0.7\n1\n0.2 2 1.0\n",
            "incomplete",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 0 2 2001 0\n"
            "0.2 2 -4.1 0.7\n1\n0.2 1 1.0 2.0\n",
            "row length",
        ),
        (
            "Goedecker pseudopotential for C\n6 4 070301\n10 11 1 2 2001 0\n"
            "0.33 2 -8.8 1.3\n2\n0.3 1 9.6\n0.29 1 0.0\n",
            "spin-orbit",
        ),
        (
            "Goedecker pseudopotential for C\n6 4 070301\n10 11 1 2 2001 0\n"
            "0.33 2 -8.8 1.3\n0 nnonloc\n",
            "does not match header lmax",
        ),
        (
            "Goedecker pseudopotential for H\n1 NaN 070301\n10 11 -1 2 2001 0\n"
            "0.2 2 -4.1 0.7\n0\n",
            "positive and finite",
        ),
        (
            "Goedecker pseudopotential for H\n1 0 070301\n10 11 -1 2 2001 0\n"
            "0.2 2 -4.1 0.7\n0\n",
            "positive and finite",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n12 11 -1 2 2001 0\n"
            "0.2 2 -4.1 0.7\n0\n",
            "unsupported standalone GTH pspcod",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 -1 2 2001 0\n"
            "0.2 5 -4 1 0 0 2\n0\n",
            "at most 4 local coefficients",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 -1 2 2001 0\n"
            "0.2 2 -4 NaN\n0\n",
            "local coefficients must be finite",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 4 2 2001 0\n"
            "0.2 2 -4.1 0.7\n5\n",
            "unsupported standalone GTH lmax",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 0 2 2001 0\n"
            "0.2 2 -4.1 0.7\n1\n0.2 4 1.0 0.0 0.0 0.0\n0.0 0.0 0.0\n0.0 0.0\n0.0\n",
            "unsupported GTH projector count",
        ),
    ],
)
def test_gth_standalone_parser_rejects_malformed_nonlocal_declarations(
    tmp_path: Path, body: str, match: str
):
    path = tmp_path / "H-bad.gth"
    path.write_text(body)
    with pytest.raises(ValueError, match=match):
        read_gth(path, element="H")


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("H GTH-PBE-q1\n1\n0.2 2 -4.1 0.7\n-1\n", "non-negative"),
        ("H GTH-PBE-q1\n1\n0.2 2 -4.1 0.7\n0 0.3\n", "unexpected numeric data"),
        (
            "H GTH-PBE-q1\n1\n0.2 2 -4.1 0.7\n0\n0.3 1 0.5\nHe GTH-PBE-q2\n2\n0.2 2 -9.1 1.7\n0\n",
            "unexpected trailing numeric data",
        ),
        ("H GTH-PBE-q1\n1\n0.2 2 -4.1 0.7\n1\n", "incomplete"),
        ("H GTH-PBE-q1\n1\n0.2 2 -4.1 0.7\n1\n0.2 0 0.5\n", "zero-projector channel"),
        ("H GTH-PBE-q1\n1\n0.2 2 -4.1 0.7\n5\n", "unsupported GTH nonlocal channel count"),
        ("H GTH-PBE-q1\n1\n0.2 5 -4 1 0 0 2\n0\n", "at most 4 local coefficients"),
        ("H GTH-PBE-q1\n1\n0.2 2 -4 NaN\n0\n", "local coefficients must be finite"),
        ("H GTH-PBE-q1\n0\n0.2 2 -4.1 0.7\n0\n", "positive sum"),
    ],
)
def test_gth_database_parser_rejects_malformed_nonlocal_declarations(
    tmp_path: Path, body: str, match: str
):
    path = tmp_path / "GTH_BAD"
    path.write_text(body)
    with pytest.raises(ValueError, match=match):
        read_gth(path, element="H", name="GTH-PBE-q1")


def test_gth_local_only_invariants_and_identity_separation():
    marked = _local_h_pseudo(local_only=True)
    unmarked = _local_h_pseudo(local_only=False)
    projecting = _projecting_h_pseudo()

    with pytest.raises(TypeError, match="boolean"):
        PseudopotentialData(
            element="H",
            format=PseudopotentialFormat.GTH,
            valence_charge=1.0,
            gth_rloc=0.2,
            gth_local_only=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="valid only for GTH"):
        PseudopotentialData(
            element="H",
            format=PseudopotentialFormat.UPF,
            valence_charge=1.0,
            local_grid=RadialGrid(np.array([0.0, 1.0]), np.array([0.0, 0.0])),
            gth_local_only=True,
        )
    with pytest.raises(ValueError, match="at most 4 local coefficients"):
        PseudopotentialData(
            element="H",
            format=PseudopotentialFormat.GTH,
            valence_charge=1.0,
            gth_rloc=0.2,
            gth_coefficients=(-4.0, 1.0, 0.0, 0.0, 2.0),
            gth_local_only=True,
        )
    with pytest.raises(ValueError, match="local coefficients must be finite"):
        PseudopotentialData(
            element="H",
            format=PseudopotentialFormat.GTH,
            valence_charge=1.0,
            gth_rloc=0.2,
            gth_coefficients=(-4.0, float("nan")),
            gth_local_only=True,
        )
    with pytest.raises(ValueError, match="cannot carry nonlocal"):
        replace(projecting, gth_local_only=True)
    with pytest.raises(ValueError, match="at most 4 local coefficients"):
        PseudopotentialData(
            element="H",
            format=PseudopotentialFormat.GTH,
            valence_charge=1.0,
            gth_rloc=0.2,
            gth_coefficients=(-4.0, 1.0, 0.0, 0.0, 2.0),
            gth_local_only=True,
        )
    with pytest.raises(ValueError, match="local coefficients must be finite"):
        PseudopotentialData(
            element="H",
            format=PseudopotentialFormat.GTH,
            valence_charge=1.0,
            gth_rloc=0.2,
            gth_coefficients=(-4.0, float("nan")),
            gth_local_only=True,
        )
    with pytest.raises(ValueError, match="cannot carry nonlocal"):
        PseudopotentialData(
            element="H",
            format=PseudopotentialFormat.GTH,
            valence_charge=1.0,
            gth_rloc=0.2,
            nonlocal_projectors=(NonlocalProjectorData(angular_momentum=0, coupling=0.5),),
            gth_local_only=True,
        )

    # Distinct system, calculation, and session identities separate marked from unmarked.
    assert _pseudopotential_fingerprint(marked) != _pseudopotential_fingerprint(unmarked)
    mesh = GammaCenteredGrid((1, 1, 1))
    positions = ((1.0, 1.0, 1.0), (3.0, 1.0, 1.0))
    sys_marked = PeriodicDFTSystem((6.0, 6.0, 6.0), (8, 8, 8), positions, marked)
    sys_unmarked = PeriodicDFTSystem((6.0, 6.0, 6.0), (8, 8, 8), positions, unmarked)
    assert sys_marked.fingerprint != sys_unmarked.fingerprint

    c_marked = periodic_scf_calculation_contract(sys_marked, cutoff_hartree=4.0, kpoint_mesh=mesh)
    c_unmarked = periodic_scf_calculation_contract(
        sys_unmarked, cutoff_hartree=4.0, kpoint_mesh=mesh
    )
    assert _calculation_fingerprint(c_marked) != _calculation_fingerprint(c_unmarked)
    assert c_marked["system"]["pseudopotentials"]["species"][0]["gth_local_only"] is True
    assert "gth_local_only" not in c_unmarked["system"]["pseudopotentials"]["species"][0]

    s_marked = session_model_contracts._pseudopotential(marked)
    s_unmarked = session_model_contracts._pseudopotential(unmarked)
    assert s_marked != s_unmarked and s_marked["gth_local_only"] is True
    assert "gth_local_only" not in s_unmarked

    # Mutating metadata does not alter identity or declaration.
    with_meta = replace(marked, metadata={"source_path": "/a", "name": "x"})
    fp_before = _pseudopotential_fingerprint(with_meta)
    assert with_meta.metadata is not None
    with_meta.metadata["source_path"] = "/b"
    with_meta.metadata["gth_local_only"] = False
    assert with_meta.gth_local_only is True
    assert _pseudopotential_fingerprint(with_meta) == fp_before

    # Existing valid projecting GTH hash and canonical payload remain byte-identical.
    legacy_digest = sha256()
    legacy_digest.update(b"mlx-atomistic.gth-nonlocal.v1\0")
    legacy_digest.update(b"H")
    legacy_digest.update(b"gth")
    legacy_digest.update(
        np.asarray([1.0, 0.2, -4.17890044, 0.72446331], dtype=np.float64).tobytes()
    )
    legacy_digest.update(np.asarray([0], dtype=np.int64).tobytes())
    legacy_digest.update(np.asarray([0.3], dtype=np.float64).tobytes())
    legacy_digest.update(np.asarray(((0.5,),), dtype=np.float64).tobytes())
    assert _pseudopotential_fingerprint(projecting) == legacy_digest.hexdigest()

    sys_proj = PeriodicDFTSystem((6.0, 6.0, 6.0), (8, 8, 8), positions, projecting)
    c_proj = periodic_scf_calculation_contract(sys_proj, cutoff_hartree=4.0, kpoint_mesh=mesh)
    assert "gth_local_only" not in c_proj["system"]["pseudopotentials"]["species"][0]


def _compact_scf_config(*, max_iterations: int = 50, spin=None) -> PeriodicSCFConfig:
    return PeriodicSCFConfig(
        max_iterations=max_iterations,
        min_iterations=2,
        density_tolerance=1e-6,
        energy_tolerance=5e-7,
        orbital_tolerance=1e-6,
        mixer="diis",
        mixing_beta=0.5,
        spin=spin,
        davidson=PeriodicDavidsonConfig(
            max_iterations=24,
            tolerance=1e-6,
            max_subspace_size=16,
        ),
    )


def _archive_three_ion_system(pseudo: PseudopotentialData) -> PeriodicDFTSystem:
    cell = ((5.5, 0.0, 0.0), (0.25, 5.25, 0.0), (0.0, 0.5, 5.5))
    positions = ((1.0, 1.0, 0.875), (2.5, 1.25, 1.0), (3.125, 3.5, 3.25))
    return PeriodicDFTSystem(cell, (11, 11, 11), positions, pseudo)


_ARCHIVE_FORCE_DIRECTION = np.array(
    [[2.0, -4.0, 3.0], [0.0, 1.0, -2.0], [-1.0, 0.0, 2.0]],
    dtype=np.float64,
) / 8.0


def test_gth_local_only_zero_operator_padded_metrics_and_guards(tmp_path: Path, monkeypatch):
    grid = RealSpaceGrid((8, 8, 8), (6.0, 6.0, 6.0))
    basis_gamma = PlaneWaveBasis(grid, 3.5, (0.0, 0.0, 0.0))
    basis_shifted = PlaneWaveBasis(grid, 3.5, (0.25, 0.0, 0.0))
    positions = ((1.0, 1.5, 2.0), (3.5, 2.5, 4.0))

    marked = _local_h_pseudo(local_only=True)
    unmarked = _local_h_pseudo(local_only=False)

    # Unmarked empty, positive-count empty, and mixed GTH + UPF stay rejected.
    with pytest.raises(ValueError, match="complete nonlocal channels"):
        PeriodicGTHNonlocalOperator(unmarked, basis_gamma, positions)
    with pytest.raises(ValueError, match="complete nonlocal channels"):
        periodic_gth_module._flattened_gth_coupling((marked, unmarked))
    pos_empty_path = tmp_path / "H-pos-empty.gth"
    pos_empty_path.write_text(
        "Goedecker pseudopotential for H\n1 1 070301\n10 11 0 2 2001 0\n"
        "0.2 2 -4.17890044 0.72446331\n1\n0.2 0\n"
    )
    pos_empty = read_gth(pos_empty_path, element="H")
    with pytest.raises(ValueError, match="complete nonlocal channels"):
        PeriodicGTHNonlocalOperator(pos_empty, basis_gamma, positions)
    upf = PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.UPF,
        valence_charge=1.0,
        local_grid=RadialGrid(np.array([0.0, 1.0]), np.array([0.0, 0.0])),
    )
    with pytest.raises(ValueError, match="GTH"):
        PeriodicGTHNonlocalOperator((marked, upf), basis_gamma, positions)

    op_gamma = PeriodicGTHNonlocalOperator(marked, basis_gamma, positions)
    op_shifted = PeriodicGTHNonlocalOperator(marked, basis_shifted, positions)
    assert op_gamma.to_dict()["local_only"] is True
    assert op_gamma.to_dict()["channel_count"] == 0
    assert op_gamma.to_dict()["channel_count_total"] == 0
    assert op_gamma.to_dict()["radial_projector_count_per_ion"] == 0
    assert op_gamma.to_dict()["angular_projector_count_per_ion"] == 0
    assert op_gamma.to_dict()["angular_projector_count_total"] == 0

    rng = np.random.default_rng(7)
    coeff_gamma = basis_gamma._state_from_compact(
        mx.array(
            (rng.standard_normal((2, basis_gamma.active_count))
             + 1j * rng.standard_normal((2, basis_gamma.active_count))).astype(np.complex64)
        )
    )
    coeff_shifted = basis_shifted._state_from_compact(
        mx.array(
            (rng.standard_normal((2, basis_shifted.active_count))
             + 1j * rng.standard_normal((2, basis_shifted.active_count))).astype(np.complex64)
        )
    )

    # Validation checks still execute before the zero-operator short-circuit.
    wrong_kind = _CompactLaneState(
        coeff_gamma.values, coeff_gamma.layout, kind="hamiltonian_action"
    )
    with pytest.raises(ValueError, match="coefficient state"):
        op_gamma._apply_compact(wrong_kind)
    with pytest.raises(ValueError, match="coefficient state"):
        op_gamma._forces_compact(wrong_kind, occupations=(1.0, 1.0))
    with pytest.raises(ValueError, match="occupations length"):
        op_gamma._forces_compact(coeff_gamma, occupations=(1.0,))
    with pytest.raises(ValueError, match="finite"):
        op_gamma._forces_compact(coeff_gamma, occupations=(1.0, float("nan")))

    # Zero operator runs no projector setup, cache put, overlap, or GEMM, including padded lanes.
    def forbid(*_args, **_kwargs):
        pytest.fail("all-local GTH zero operator must not build projectors or run nonlocal GEMM")

    with monkeypatch.context() as scoped:
        scoped.setattr(PeriodicGTHNonlocalOperator, "_generate_flattened_projectors", forbid)
        scoped.setattr(PeriodicGTHNonlocalOperator, "_compensated_projector_overlaps", forbid)
        scoped.setattr(periodic_gth_module, "_compensated_projector_overlaps", forbid)
        scoped.setattr(op_gamma._cache, "put", forbid)
        scoped.setattr(op_shifted._cache, "put", forbid)

        policy = _CompactBatchPolicy(batch_cap=4, shape_policy="stable")
        op_third = PeriodicGTHNonlocalOperator(marked, basis_shifted, positions)
        scoped.setattr(op_third._cache, "put", forbid)
        padded_batch = _CompactBatch.from_states(
            (coeff_gamma, coeff_shifted, coeff_shifted),
            policy=policy,
            lane_capacity=4,
            vector_capacity=4,
        )
        assert padded_batch.lane_count == 3 and padded_batch.lane_capacity == 4
        assert padded_batch.vector_count == 4
        padded_out, metrics = PeriodicGTHNonlocalOperator._apply_compact_batch_padded(
            (op_gamma, op_shifted, op_third),
            (coeff_gamma, coeff_shifted, coeff_shifted),
            batch=padded_batch,
        )
        assert tuple(padded_out.shape) == tuple(padded_batch.values.shape)
        assert padded_out.dtype == mx.complex64
        np.testing.assert_array_equal(np.asarray(padded_out), 0.0)
        for lane_metrics in metrics:
            assert lane_metrics["projector_payload_elements"] == 0
            assert lane_metrics["projector_elements_generated"] == 0
            assert lane_metrics["projector_elements_loaded"] == 0
            assert lane_metrics["projector_traffic_elements"] == 0
            assert lane_metrics["projector_cache_hits"] == 0
            assert lane_metrics["projector_cache_misses"] == 0
            assert lane_metrics["projector_cache_bytes"] == 0

        full_wave = basis_gamma._layout.unpack_fresh(coeff_gamma.values, single=False)
        applied_full = op_gamma.apply(full_wave)
        np.testing.assert_array_equal(np.asarray(applied_full), 0.0)
        energy = op_gamma.energy(full_wave, occupations=(2.0, 0.0))
        assert float(energy) == 0.0
        forces = op_gamma.forces(full_wave, occupations=(2.0, 0.0))
        assert tuple(forces.shape) == (2, 3) and forces.dtype == mx.float32
        np.testing.assert_array_equal(np.asarray(forces), 0.0)

    assert op_gamma.cache_info()["current_bytes"] == 0
    assert op_gamma.cache_info()["peak_bytes"] == 0
    assert op_gamma.cache_info()["entry_count"] == 0
    assert PeriodicGTHNonlocalOperator._estimated_batch_transient_bytes(
        (op_gamma, op_shifted, op_third), padded_batch
    ) == padded_batch.lane_capacity * padded_batch.vector_count * padded_batch.bucket_size * 8


def test_gth_mixed_local_and_projecting_skips_local_sites_and_preserves_indexing(monkeypatch):
    grid = RealSpaceGrid((8, 8, 8), (6.0, 6.0, 6.0))
    basis = PlaneWaveBasis(grid, 3.5, (0.125, 0.0, 0.0))
    local_h = _local_h_pseudo(local_only=True)
    proj_h = _projecting_h_pseudo()

    pos_a, pos_p, pos_b = (0.8, 1.1, 0.9), (2.7, 3.2, 1.9), (4.4, 2.1, 4.3)
    op_interleaved = PeriodicGTHNonlocalOperator(
        (local_h, proj_h, local_h), basis, (pos_a, pos_p, pos_b)
    )
    op_permuted = PeriodicGTHNonlocalOperator(
        (proj_h, local_h, local_h), basis, (pos_p, pos_a, pos_b)
    )
    op_solo = PeriodicGTHNonlocalOperator(proj_h, basis, (pos_p,))

    assert op_interleaved.to_dict()["local_only"] is False
    assert op_interleaved.to_dict()["angular_projector_count_per_ion"] == [0, 1, 0]
    assert op_interleaved.to_dict()["angular_projector_count_total"] == 1

    built_species: list[bool] = []
    orig_base = PeriodicGTHNonlocalOperator._species_base_projector_matrix

    def spy_base(self, pseudopotential, harmonics, q):
        built_species.append(pseudopotential.gth_local_only)
        return orig_base(self, pseudopotential, harmonics, q)

    monkeypatch.setattr(PeriodicGTHNonlocalOperator, "_species_base_projector_matrix", spy_base)

    rng = np.random.default_rng(13)
    state = basis._state_from_compact(
        mx.array(
            (rng.standard_normal((2, basis.active_count))
             + 1j * rng.standard_normal((2, basis.active_count))).astype(np.complex64)
        )
    )
    full = basis._layout.unpack_fresh(state.values, single=False)

    act_inter = np.asarray(op_interleaved.apply(full))
    act_perm = np.asarray(op_permuted.apply(full))
    act_solo = np.asarray(op_solo.apply(full))
    np.testing.assert_allclose(act_inter, act_solo, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(act_perm, act_solo, atol=1e-6, rtol=0.0)
    assert built_species == [False, False, False]

    e_inter = float(op_interleaved.energy(full, occupations=(2.0, 0.5)))
    e_perm = float(op_permuted.energy(full, occupations=(2.0, 0.5)))
    e_solo = float(op_solo.energy(full, occupations=(2.0, 0.5)))
    assert abs(e_solo) > 1e-4
    assert e_inter == pytest.approx(e_solo, abs=1e-6)
    assert e_perm == pytest.approx(e_solo, abs=1e-6)

    f_inter = np.asarray(op_interleaved.forces(full, occupations=(2.0, 0.5)))
    f_perm = np.asarray(op_permuted.forces(full, occupations=(2.0, 0.5)))
    f_solo = np.asarray(op_solo.forces(full, occupations=(2.0, 0.5)))
    assert float(np.max(np.abs(f_solo[0]))) > 1e-4
    np.testing.assert_array_equal(f_inter[0], np.zeros(3, dtype=np.float32))
    np.testing.assert_array_equal(f_inter[2], np.zeros(3, dtype=np.float32))
    np.testing.assert_allclose(f_inter[1], f_solo[0], atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(f_perm[0], f_solo[0], atol=1e-6, rtol=0.0)
    np.testing.assert_array_equal(f_perm[1], np.zeros(3, dtype=np.float32))
    np.testing.assert_array_equal(f_perm[2], np.zeros(3, dtype=np.float32))


def test_gth_local_only_and_mixed_scf_forces_bands_stress_and_unmarked_refusal():
    assert mx.default_device().type == mx.DeviceType.cpu
    local_h = _local_h_pseudo(local_only=True)
    proj_h = _projecting_h_pseudo()
    unmarked_h = _local_h_pseudo(local_only=False)
    cell = ((6.0, 0.2, 0.0), (0.0, 5.8, 0.15), (0.1, 0.0, 6.1))
    positions = ((1.2, 1.4, 1.1), (3.4, 2.9, 3.6))
    mesh = GammaCenteredGrid((1, 1, 1))
    cfg = _compact_scf_config()

    for label, pseudos, expect_local_only in (
        ("all_local", (local_h, local_h), True),
        ("mixed", (local_h, proj_h), False),
    ):
        system = PeriodicDFTSystem(cell, (10, 10, 10), positions, pseudopotentials=pseudos)
        scf = run_periodic_scf(system, cutoff_hartree=4.5, kpoint_mesh=mesh, config=cfg)
        assert scf.converged, label
        assert np.isfinite(scf.total_energy)
        for term in ("band", "hartree", "xc", "ion_ewald", "total"):
            assert np.isfinite(scf.energy_by_term[term])
        assert scf._retained_projector_cache is not None
        if expect_local_only:
            assert scf._retained_projector_cache.current_bytes == 0
            assert scf._retained_projector_cache.entry_count == 0
        else:
            assert scf._retained_projector_cache.current_bytes > 0
            assert scf._retained_projector_cache.entry_count > 0

        f_retained = periodic_scf_forces(system, scf)
        scf.release_runtime_caches()
        assert scf._retained_nonlocal_operators is None
        f_rebuilt = periodic_scf_forces(system, scf)
        np.testing.assert_allclose(
            np.asarray(f_retained.forces), np.asarray(f_rebuilt.forces), atol=1e-6, rtol=0.0
        )
        np.testing.assert_allclose(
            np.asarray(f_retained.nonlocal_force),
            np.asarray(f_rebuilt.nonlocal_force),
            atol=1e-7,
            rtol=0.0,
        )
        if expect_local_only:
            np.testing.assert_array_equal(
                np.asarray(f_retained.nonlocal_force), np.zeros((2, 3), dtype=np.float32)
            )
            assert f_retained.provenance["nonlocal_gth"] == "zero_declared_local_only"
        else:
            np.testing.assert_array_equal(
                np.asarray(f_retained.nonlocal_force)[0], np.zeros(3, dtype=np.float32)
            )
            assert float(np.max(np.abs(np.asarray(f_retained.nonlocal_force)[1]))) > 1e-4
            assert f_retained.provenance["nonlocal_gth"] == "analytic_projector_phase_derivative"

        # Multi-k band structure exercises padded compact lanes over the converged density.
        path = BandPath(
            (
                KPoint((0.0, 0.0, 0.0), coordinate_system="reduced"),
                KPoint((0.25, 0.0, 0.0), coordinate_system="reduced"),
                KPoint((0.25, 0.25, 0.0), coordinate_system="reduced"),
            )
        )
        bands = run_periodic_band_structure(system, scf, path, n_bands=2)
        assert len(bands.points) == 3
        for point in bands.points:
            assert np.all(np.isfinite(np.asarray(point.eigen.eigenvalues)))

        # Analytic stress matches controlled finite-difference stress.
        analytic = periodic_analytic_stress(
            system, cutoff_hartree=4.5, kpoint_mesh=mesh, scf_config=cfg, base_result=scf
        )
        fd = periodic_finite_difference_stress(
            system,
            cutoff_hartree=4.5,
            kpoint_mesh=mesh,
            config=PeriodicStressConfig(strain_step=1.0e-3),
            scf_config=cfg,
            base_result=scf,
        )
        np.testing.assert_allclose(
            np.asarray(analytic.stress, dtype=np.float64),
            np.asarray(fd.stress, dtype=np.float64),
            atol=1.0e-4,
            rtol=0.0,
        )

        # Unmarked empty GTH cannot reuse a marked result or execute SCF.
        if expect_local_only:
            unmarked_sys = PeriodicDFTSystem(cell, (10, 10, 10), positions, unmarked_h)
            with pytest.raises(ValueError, match="complete nonlocal channels"):
                run_periodic_scf(unmarked_sys, cutoff_hartree=4.5, kpoint_mesh=mesh, config=cfg)
            with pytest.raises(ValueError, match="does not match"):
                periodic_scf_forces(unmarked_sys, scf)
            with pytest.raises(ValueError, match="must match"):
                run_periodic_band_structure(unmarked_sys, scf, path, n_bands=2)
            with pytest.raises(ValueError, match="exact system"):
                periodic_analytic_stress(
                    unmarked_sys,
                    cutoff_hartree=4.5,
                    kpoint_mesh=mesh,
                    scf_config=cfg,
                    base_result=scf,
                )
            paused = run_periodic_scf(
                system, cutoff_hartree=4.5, kpoint_mesh=mesh, config=cfg, pause_after_iteration=1
            )
            assert paused.continuation is not None
            with pytest.raises(ValueError, match="calculation identity"):
                run_periodic_scf(
                    unmarked_sys,
                    cutoff_hartree=4.5,
                    kpoint_mesh=mesh,
                    config=cfg,
                    continue_from=paused.continuation,
                )


def test_gth_local_only_archive_three_ion_control_cpu():
    """Match independent dense NumPy + Libxc reference for local-only and projecting H."""

    assert mx.default_device().type == mx.DeviceType.cpu
    mesh = GammaCenteredGrid((1, 1, 1))
    cfg = _compact_scf_config(
        max_iterations=80,
        spin=PeriodicCollinearSpinConfig(
            mode="fixed_magnetization",
            magnetization=1.0,
            magnetization_mixing_beta=0.6,
        ),
    )

    local_sys = _archive_three_ion_system(_local_h_pseudo(local_only=True))
    res_local = run_periodic_scf(
        local_sys, cutoff_hartree=5.0, kpoint_mesh=mesh, n_bands=4, config=cfg
    )
    assert res_local.converged
    assert res_local._retained_projector_cache is not None
    assert res_local._retained_projector_cache.current_bytes == 0
    assert res_local._retained_projector_cache.entry_count == 0
    assert res_local.total_energy == pytest.approx(-1.6527642361400194, abs=5.0e-5, rel=0.0)
    f_local = periodic_scf_forces(local_sys, res_local)
    np.testing.assert_array_equal(
        np.asarray(f_local.nonlocal_force), np.zeros((3, 3), dtype=np.float32)
    )
    assert f_local.provenance["nonlocal_gth"] == "zero_declared_local_only"
    proj_local = float(
        np.sum(np.asarray(f_local.forces, dtype=np.float64) * _ARCHIVE_FORCE_DIRECTION)
    )
    assert proj_local == pytest.approx(-0.006846676373, abs=1.0e-4, rel=0.0)

    proj_sys = _archive_three_ion_system(_projecting_h_pseudo())
    res_proj = run_periodic_scf(
        proj_sys, cutoff_hartree=5.0, kpoint_mesh=mesh, n_bands=4, config=cfg
    )
    assert res_proj.converged
    assert res_proj._retained_projector_cache is not None
    assert res_proj._retained_projector_cache.current_bytes > 0
    assert res_proj.total_energy == pytest.approx(-1.4655560863123454, abs=5.0e-5, rel=0.0)
    f_proj = periodic_scf_forces(proj_sys, res_proj)
    assert float(np.max(np.abs(np.asarray(f_proj.nonlocal_force)))) > 1e-3
    proj_force = float(
        np.sum(np.asarray(f_proj.forces, dtype=np.float64) * _ARCHIVE_FORCE_DIRECTION)
    )
    assert proj_force == pytest.approx(-0.024923868992, abs=1.0e-4, rel=0.0)


@pytest.mark.gpu
def test_gth_local_only_and_mixed_metal_parity_and_dispatch(monkeypatch):
    """Verify real-Metal dispatch and CPU parity for all-local and mixed GTH systems."""

    if not mx.metal.is_available():
        pytest.skip("Metal backend unavailable")

    local_h = _local_h_pseudo(local_only=True)
    proj_h = _projecting_h_pseudo()
    mesh = GammaCenteredGrid((1, 1, 1))
    spin_cfg = _compact_scf_config(
        max_iterations=80,
        spin=PeriodicCollinearSpinConfig(
            mode="fixed_magnetization",
            magnetization=1.0,
            magnetization_mixing_beta=0.6,
        ),
    )
    local_sys = _archive_three_ion_system(local_h)
    mixed_sys = PeriodicDFTSystem(
        ((6.0, 0.2, 0.0), (0.0, 5.8, 0.15), (0.1, 0.0, 6.1)),
        (10, 10, 10),
        ((1.2, 1.4, 1.1), (3.4, 2.9, 3.6)),
        pseudopotentials=(local_h, proj_h),
    )
    mixed_cfg = _compact_scf_config()

    previous_device = mx.default_device()
    strict_cache_limit = 32 * 1024 * 1024
    previous_cache_limit: int | None = None
    try:
        mx.set_default_device(mx.cpu)
        cpu_local = run_periodic_scf(
            local_sys, cutoff_hartree=5.0, kpoint_mesh=mesh, n_bands=4, config=spin_cfg
        )
        cpu_local_f = periodic_scf_forces(local_sys, cpu_local)
        cpu_mixed = run_periodic_scf(
            mixed_sys, cutoff_hartree=4.5, kpoint_mesh=mesh, config=mixed_cfg
        )
        cpu_mixed_f = periodic_scf_forces(mixed_sys, cpu_mixed)

        monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "gpu")
        mx.set_default_device(mx.gpu)
        previous_cache_limit = mx.set_cache_limit(strict_cache_limit)

        hpsi_gpu = 0
        orig_hpsi = PeriodicKohnShamOperator._apply_compact_batch

        def _spy_hpsi(*args, **kwargs):
            nonlocal hpsi_gpu
            assert mx.default_device().type == mx.DeviceType.gpu
            assert mx.default_stream(mx.default_device()).device.type == mx.DeviceType.gpu
            hpsi_gpu += 1
            return orig_hpsi(*args, **kwargs)

        with monkeypatch.context() as scoped:
            scoped.setattr(
                PeriodicKohnShamOperator, "_apply_compact_batch", staticmethod(_spy_hpsi)
            )
            mx.reset_peak_memory()
            gpu_local = run_periodic_scf(
                local_sys, cutoff_hartree=5.0, kpoint_mesh=mesh, n_bands=4, config=spin_cfg
            )
            gpu_local_f = periodic_scf_forces(local_sys, gpu_local)
            gpu_mixed = run_periodic_scf(
                mixed_sys, cutoff_hartree=4.5, kpoint_mesh=mesh, config=mixed_cfg
            )
            gpu_mixed_f = periodic_scf_forces(mixed_sys, gpu_mixed)
            peak_bytes = mx.get_peak_memory()
            active_plus_cache = mx.get_active_memory() + mx.get_cache_memory()
            restored_cap = mx.set_cache_limit(strict_cache_limit)

        assert gpu_local.converged and gpu_mixed.converged
        assert hpsi_gpu > 0 and peak_bytes > 0 and active_plus_cache > 0
        assert restored_cap == strict_cache_limit
        assert gpu_local._retained_projector_cache is not None
        assert gpu_local._retained_projector_cache.current_bytes == 0
        assert gpu_local._retained_projector_cache.entry_count == 0
        assert gpu_local.total_energy == pytest.approx(-1.6527642361400194, abs=5.0e-5, rel=0.0)
        assert gpu_local.total_energy == pytest.approx(cpu_local.total_energy, abs=1.0e-5, rel=0.0)
        np.testing.assert_array_equal(
            np.asarray(gpu_local_f.nonlocal_force), np.zeros((3, 3), dtype=np.float32)
        )
        assert gpu_local_f.provenance["nonlocal_gth"] == "zero_declared_local_only"
        np.testing.assert_allclose(
            np.asarray(gpu_local_f.forces, dtype=np.float64),
            np.asarray(cpu_local_f.forces, dtype=np.float64),
            atol=1.0e-5,
            rtol=0.0,
        )
        gpu_proj = float(
            np.sum(np.asarray(gpu_local_f.forces, dtype=np.float64) * _ARCHIVE_FORCE_DIRECTION)
        )
        assert gpu_proj == pytest.approx(-0.006846676373, abs=1.0e-4, rel=0.0)

        assert gpu_mixed.total_energy == pytest.approx(cpu_mixed.total_energy, abs=1.0e-5, rel=0.0)
        np.testing.assert_array_equal(
            np.asarray(gpu_mixed_f.nonlocal_force)[0], np.zeros(3, dtype=np.float32)
        )
        np.testing.assert_allclose(
            np.asarray(gpu_mixed_f.forces, dtype=np.float64),
            np.asarray(cpu_mixed_f.forces, dtype=np.float64),
            atol=1.0e-5,
            rtol=0.0,
        )
    finally:
        if previous_cache_limit is not None:
            mx.set_cache_limit(previous_cache_limit)
        mx.set_default_device(previous_device)
