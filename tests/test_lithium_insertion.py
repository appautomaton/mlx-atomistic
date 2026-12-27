"""Zero-temperature lithium insertion voltage profile unit and boundary tests.

Independent numerical anchor values for Li_x TiO2 are taken directly from the
upstream pymatgen battery fixture and unit test (not vendored):
- Fixture: https://github.com/materialsproject/pymatgen/blob/349ab92fdd819c52a5f55a5226ab8dd958fe07af/test-files/apps/battery/LiTiO2_batt.json
- Test: https://github.com/materialsproject/pymatgen/blob/349ab92fdd819c52a5f55a5226ab8dd958fe07af/tests/apps/battery/test_insertion_battery.py#L17-L49
- Implementation: https://github.com/materialsproject/pymatgen/blob/349ab92fdd819c52a5f55a5226ab8dd958fe07af/src/pymatgen/apps/battery/insertion_battery.py#L442-L472
"""

from __future__ import annotations

import itertools
import math
import random
import subprocess
import sys

import numpy as np
import pytest

import mlx_atomistic
from mlx_atomistic.lithium_insertion import (
    HullVertex,
    InsertionCapacitySummary,
    LithiumInsertionProfile,
    MassConvention,
    PhaseEnergy,
    VoltagePlateau,
    compute_lithium_insertion_capacity,
    compute_lithium_insertion_profile,
)

# Source-tabulated Li_x TiO2 energies in eV per reduced TiO2 unit and Li metal
# energy in eV per Li atom from pymatgen commit 349ab92fdd819c52a5f55a5226ab8dd958fe07af.
LITIO2_CONVENTION = "pymatgen-LiTiO2_batt-corrected-eV"
LITIO2_MU_LI_EV = -1.90753119
LITIO2_E_X0_EV = -26.3840206625
LITIO2_E_X05_EV = -28.7307057625
LITIO2_E_X1_EV = -30.1329832625
LITIO2_STEP1_V = 2.78583901
LITIO2_STEP2_V = 0.89702381
LITIO2_MEAN_V = 1.84143141
LITIO2_OMITTED_LI_MEAN_V = 3.74896260


def _litio2_reference(li_count: int = 1) -> PhaseEnergy:
    return PhaseEnergy(
        phase_id="li-metal-bcc",
        total_energy_ev=li_count * LITIO2_MU_LI_EV,
        counts={"Li": li_count},
        energy_convention=LITIO2_CONVENTION,
    )


def _litio2_phases() -> list[PhaseEnergy]:
    return [
        PhaseEnergy(
            phase_id="tio2-ground",
            total_energy_ev=LITIO2_E_X0_EV,
            counts={"Ti": 1, "O": 2},
            energy_convention=LITIO2_CONVENTION,
        ),
        PhaseEnergy(
            phase_id="liti2o4",
            total_energy_ev=2.0 * LITIO2_E_X05_EV,
            counts={"Li": 1, "Ti": 2, "O": 4},
            energy_convention=LITIO2_CONVENTION,
        ),
        PhaseEnergy(
            phase_id="litio2",
            total_energy_ev=LITIO2_E_X1_EV,
            counts={"Li": 1, "Ti": 1, "O": 2},
            energy_convention=LITIO2_CONVENTION,
        ),
    ]


def test_litio2_anchor_reproduces_pymatgen_steps_and_mean_within_1e_7_v():
    ref = _litio2_reference(li_count=2)
    phases = _litio2_phases()
    profile = compute_lithium_insertion_profile(phases, lithium_reference=ref)

    assert isinstance(profile, LithiumInsertionProfile)
    assert profile.host_formula == {"O": 2, "Ti": 1}
    assert profile.reference is ref
    assert profile.energy_convention == LITIO2_CONVENTION
    assert profile.reference_energy_per_li_ev == pytest.approx(LITIO2_MU_LI_EV, abs=1e-15)
    assert (profile.min_loading, profile.max_loading, profile.delta_loading) == (0.0, 1.0, 1.0)

    assert [v.phase.phase_id for v in profile.hull] == ["tio2-ground", "liti2o4", "litio2"]
    assert all(isinstance(v, HullVertex) for v in profile.hull)
    assert [v.phase for v in profile.hull] == phases
    assert [v.host_formula_units for v in profile.hull] == [1, 2, 1]
    assert [v.loading for v in profile.hull] == [0.0, 0.5, 1.0]
    assert [v.normalized_energy_ev for v in profile.hull] == pytest.approx(
        [LITIO2_E_X0_EV, LITIO2_E_X05_EV, LITIO2_E_X1_EV], abs=1e-15
    )

    assert len(profile.plateaus) == 2
    step1, step2 = profile.plateaus
    assert isinstance(step1, VoltagePlateau)
    assert (step1.start.phase.phase_id, step1.end.phase.phase_id) == ("tio2-ground", "liti2o4")
    assert (step1.start.loading, step1.end.loading, step1.delta_loading) == (0.0, 0.5, 0.5)
    assert abs(step1.voltage_v - LITIO2_STEP1_V) < 1e-7

    assert (step2.start.phase.phase_id, step2.end.phase.phase_id) == ("liti2o4", "litio2")
    assert (step2.start.loading, step2.end.loading, step2.delta_loading) == (0.5, 1.0, 0.5)
    assert abs(step2.voltage_v - LITIO2_STEP2_V) < 1e-7

    assert abs(profile.mean_voltage_v - LITIO2_MEAN_V) < 1e-7
    assert step1.voltage_v > step2.voltage_v

    # Explicit zero Li count matches omitting "Li" at x = 0.
    explicit_zero = [
        PhaseEnergy(
            phase_id="tio2-ground",
            total_energy_ev=LITIO2_E_X0_EV,
            counts={"Li": 0, "Ti": 1, "O": 2},
            energy_convention=LITIO2_CONVENTION,
        ),
        *phases[1:],
    ]
    profile_zero = compute_lithium_insertion_profile(explicit_zero, lithium_reference=ref)
    assert [p.voltage_v for p in profile_zero.plateaus] == [p.voltage_v for p in profile.plateaus]
    assert profile_zero.mean_voltage_v == profile.mean_voltage_v


def test_omitting_li_metal_reference_energy_shifts_mean_to_known_discriminator():
    zero_li_ref = PhaseEnergy(
        phase_id="zero-li-sentinel",
        total_energy_ev=0.0,
        counts={"Li": 1},
        energy_convention=LITIO2_CONVENTION,
    )
    profile = compute_lithium_insertion_profile(_litio2_phases(), lithium_reference=zero_li_ref)
    assert abs(profile.mean_voltage_v - LITIO2_OMITTED_LI_MEAN_V) < 1e-7
    assert abs(profile.mean_voltage_v - LITIO2_MEAN_V) > 1.9


def test_scaled_supercells_and_common_elemental_energy_offset_are_invariant():
    baseline = compute_lithium_insertion_profile(
        _litio2_phases(), lithium_reference=_litio2_reference()
    )

    # Scale cells by 2, 3, and 4 (plus a 5-atom Li metal cell) and add an
    # arbitrary per-element energy shift to every element including Li metal.
    shifts = {"Li": 13.75, "Ti": -41.25, "O": 6.5}
    scales = [2, 3, 4]
    scaled_phases = []
    for phase, scale in zip(_litio2_phases(), scales, strict=True):
        counts = {el: count * scale for el, count in phase.counts.items()}
        shift_ev = sum(count * shifts[el] for el, count in counts.items())
        scaled_phases.append(
            PhaseEnergy(
                phase_id=phase.phase_id,
                total_energy_ev=scale * phase.total_energy_ev + shift_ev,
                counts=counts,
                energy_convention=LITIO2_CONVENTION,
            )
        )

    li_scale = 5
    shifted_ref = PhaseEnergy(
        phase_id="li-metal-5atoms",
        total_energy_ev=li_scale * (LITIO2_MU_LI_EV + shifts["Li"]),
        counts={"Li": li_scale},
        energy_convention=LITIO2_CONVENTION,
    )
    shifted = compute_lithium_insertion_profile(scaled_phases, lithium_reference=shifted_ref)

    assert shifted.host_formula == baseline.host_formula
    assert [v.phase.phase_id for v in shifted.hull] == [v.phase.phase_id for v in baseline.hull]
    assert [v.host_formula_units for v in shifted.hull] == [2, 6, 4]
    assert len(shifted.plateaus) == len(baseline.plateaus)
    for got, ref_step in zip(shifted.plateaus, baseline.plateaus, strict=True):
        assert got.delta_loading == pytest.approx(ref_step.delta_loading, abs=1e-15)
        assert abs(got.voltage_v - ref_step.voltage_v) < 1e-12
    assert abs(shifted.mean_voltage_v - baseline.mean_voltage_v) < 1e-12


def test_shuffled_inputs_and_generator_produce_identical_profile():
    ref = _litio2_reference()
    phases = [
        *_litio2_phases(),
        PhaseEnergy(
            phase_id="tio2-polymorph-high",
            total_energy_ev=2.0 * (LITIO2_E_X0_EV + 0.12),
            counts={"Ti": 2, "O": 4},
            energy_convention=LITIO2_CONVENTION,
        ),
        PhaseEnergy(
            phase_id="li025-metastable",
            total_energy_ev=4.0 * (-27.0),
            counts={"Li": 1, "Ti": 4, "O": 8},
            energy_convention=LITIO2_CONVENTION,
        ),
    ]
    baseline = compute_lithium_insertion_profile(phases, lithium_reference=ref)

    rng = random.Random(42)
    for _ in range(10):
        shuffled = list(phases)
        rng.shuffle(shuffled)
        candidate = compute_lithium_insertion_profile(
            (entry for entry in shuffled), lithium_reference=ref
        )
        assert candidate == baseline


def test_unequal_charge_intervals_independent_sign_normalization_weighting_discriminator():
    # Exact analytic system on reduced host MO2 with unequal charge intervals:
    #   x = 0   (M2O4,   n_host = 2): e(0)   = -10.0 eV/MO2 -> E_cell = -20.0 eV
    #   x = 1/4 (LiM4O8, n_host = 4): e(1/4) = -11.5 eV/MO2 -> E_cell = -46.0 eV
    #   x = 1   (Li3M3O6,n_host = 3): e(1)   = -14.5 eV/MO2 -> E_cell = -43.5 eV
    #   mu(Li) = -2.0 eV/Li (Li2 cell E_cell = -4.0 eV)
    #
    # Analytic expectations:
    #   V(0 -> 1/4) = -2.0 - (-11.5 - (-10.0)) / (1/4) = +4.0 V (weight dx = 1/4)
    #   V(1/4 -> 1) = -2.0 - (-14.5 - (-11.5)) / (3/4) = +2.0 V (weight dx = 3/4)
    #   Charge-weighted mean = (1/4 * 4.0 + 3/4 * 2.0) / 1 = 2.5 V
    #   Unweighted mean would be 3.0 V (0.5 V error)
    #   Sign error would give -2.5 V (5.0 V error)
    #   Skipping host-unit normalization would use E_cell = -20, -46, -43.5
    ref = PhaseEnergy(
        phase_id="li-ref",
        total_energy_ev=-4.0,
        counts={"Li": 2},
        energy_convention="analytic-exact",
    )
    phases = [
        PhaseEnergy("p-x1", -43.5, {"Li": 3, "M": 3, "O": 6}, "analytic-exact"),
        PhaseEnergy("p-x0", -20.0, {"M": 2, "O": 4}, "analytic-exact"),
        PhaseEnergy("p-x025", -46.0, {"Li": 1, "M": 4, "O": 8}, "analytic-exact"),
    ]
    profile = compute_lithium_insertion_profile(phases, lithium_reference=ref)

    assert profile.host_formula == {"M": 1, "O": 2}
    assert len(profile.plateaus) == 2
    assert profile.plateaus[0].delta_loading == pytest.approx(0.25, abs=1e-15)
    assert profile.plateaus[0].voltage_v == pytest.approx(4.0, abs=1e-15)
    assert profile.plateaus[1].delta_loading == pytest.approx(0.75, abs=1e-15)
    assert profile.plateaus[1].voltage_v == pytest.approx(2.0, abs=1e-15)

    unweighted_mean = 0.5 * (profile.plateaus[0].voltage_v + profile.plateaus[1].voltage_v)
    weighted_sum = (
        sum(p.delta_loading * p.voltage_v for p in profile.plateaus) / profile.delta_loading
    )
    assert profile.mean_voltage_v == pytest.approx(2.5, abs=1e-15)
    assert profile.mean_voltage_v == pytest.approx(weighted_sum, abs=1e-15)
    assert abs(profile.mean_voltage_v - unweighted_mean) == pytest.approx(0.5, abs=1e-15)


def test_partial_interval_above_zero_and_loading_above_one():
    # Spinel-like host Ti5O12 sampled only on x in [4, 7] (x_min > 0, x_max > 1).
    ref = PhaseEnergy("li-ref", -2.0, {"Li": 1}, "lto-exact")
    phases = [
        PhaseEnergy("li4ti5o12", -100.0, {"Li": 4, "Ti": 5, "O": 12}, "lto-exact"),
        PhaseEnergy("li5ti5o12", -104.0, {"Li": 5, "Ti": 5, "O": 12}, "lto-exact"),
        PhaseEnergy("li7ti5o12", -110.0, {"Li": 7, "Ti": 5, "O": 12}, "lto-exact"),
    ]
    profile = compute_lithium_insertion_profile(phases, lithium_reference=ref)

    assert profile.host_formula == {"O": 12, "Ti": 5}
    assert (profile.min_loading, profile.max_loading, profile.delta_loading) == (4.0, 7.0, 3.0)
    # V(4 -> 5) = -2 - (-4)/1 = 2.0 V (dx = 1), V(5 -> 7) = -2 - (-6)/2 = 1.0 V (dx = 2).
    assert [p.voltage_v for p in profile.plateaus] == pytest.approx([2.0, 1.0], abs=1e-15)
    assert profile.mean_voltage_v == pytest.approx(4.0 / 3.0, abs=1e-15)


def test_metastable_intermediates_and_multi_step_hull_backtrack():
    ref = PhaseEnergy("li-ref", -2.0, {"Li": 1}, "hull-test")
    # x = 0 (0.0), x = 1/4 (-1.0), x = 1/2 (-1.5) look locally convex, then
    # x = 1 (-6.0) forces both intermediate vertices off the lower envelope.
    phases = [
        PhaseEnergy("x0", 0.0, {"Ti": 1, "O": 2}, "hull-test"),
        PhaseEnergy("x025-meta", -4.0, {"Li": 1, "Ti": 4, "O": 8}, "hull-test"),
        PhaseEnergy("x050-meta", -3.0, {"Li": 1, "Ti": 2, "O": 4}, "hull-test"),
        PhaseEnergy("x1", -6.0, {"Li": 1, "Ti": 1, "O": 2}, "hull-test"),
    ]
    profile = compute_lithium_insertion_profile(phases, lithium_reference=ref)

    assert [v.phase.phase_id for v in profile.hull] == ["x0", "x1"]
    assert len(profile.plateaus) == 1
    assert profile.plateaus[0].voltage_v == pytest.approx(4.0, abs=1e-15)
    assert profile.mean_voltage_v == pytest.approx(4.0, abs=1e-15)


def test_duplicate_polymorphs_and_exact_tie_are_deterministic():
    ref = PhaseEnergy("li-ref", -2.0, {"Li": 1}, "tie-test")
    # Exact tie at x = 1/3 across differently scaled cells (-34/3 == -68/6),
    # plus higher-energy polymorphs at x = 0 and at a metastable loading x = 2/3.
    phases = [
        PhaseEnergy("x0-high", -19.0, {"Ti": 2, "O": 4}, "tie-test"),
        PhaseEnergy("x0-low", -10.0, {"Ti": 1, "O": 2}, "tie-test"),
        PhaseEnergy("zeta-tie", -68.0, {"Li": 2, "Ti": 6, "O": 12}, "tie-test"),
        PhaseEnergy("alpha-tie", -34.0, {"Li": 1, "Ti": 3, "O": 6}, "tie-test"),
        PhaseEnergy("x23-meta-high", -31.5, {"Li": 2, "Ti": 3, "O": 6}, "tie-test"),
        PhaseEnergy("x23-meta-low", -33.0, {"Li": 2, "Ti": 3, "O": 6}, "tie-test"),
        PhaseEnergy("x1", -12.0, {"Li": 1, "Ti": 1, "O": 2}, "tie-test"),
    ]

    p_fwd = compute_lithium_insertion_profile(phases, lithium_reference=ref)
    p_rev = compute_lithium_insertion_profile(list(reversed(phases)), lithium_reference=ref)
    assert p_fwd == p_rev

    # alpha-tie wins deterministically over zeta-tie regardless of input order.
    assert [v.phase.phase_id for v in p_fwd.hull] == ["x0-low", "alpha-tie", "x1"]
    assert len(p_fwd.plateaus) == 2
    # V(0 -> 1/3) = -2 - (-4/3)/(1/3) = +2.0 V, V(1/3 -> 1) = -2 - (-2/3)/(2/3) = -1.0 V.
    assert [p.voltage_v for p in p_fwd.plateaus] == pytest.approx([2.0, -1.0], abs=1e-14)
    assert p_fwd.mean_voltage_v == pytest.approx(0.0, abs=1e-15)


def test_collinear_intermediate_vertices_are_deterministic_and_merged():
    ref = PhaseEnergy("li-ref", -2.0, {"Li": 1}, "collinear-test")
    # Exact collinear vertices at x = 0, 1/4, 1/2, 3/4, 1 with slope -4 eV/Li.
    phases = [
        PhaseEnergy("x0", -10.0, {"Ti": 1, "O": 2}, "collinear-test"),
        PhaseEnergy("x025", -44.0, {"Li": 1, "Ti": 4, "O": 8}, "collinear-test"),
        PhaseEnergy("x050", -24.0, {"Li": 1, "Ti": 2, "O": 4}, "collinear-test"),
        PhaseEnergy("x075", -52.0, {"Li": 3, "Ti": 4, "O": 8}, "collinear-test"),
        PhaseEnergy("x1", -14.0, {"Li": 1, "Ti": 1, "O": 2}, "collinear-test"),
    ]
    baseline = compute_lithium_insertion_profile(phases, lithium_reference=ref)

    for perm in itertools.islice(itertools.permutations(phases), 24):
        assert compute_lithium_insertion_profile(perm, lithium_reference=ref) == baseline

    assert [v.phase.phase_id for v in baseline.hull] == ["x0", "x1"]
    assert len(baseline.plateaus) == 1
    assert baseline.plateaus[0].voltage_v == pytest.approx(2.0, abs=1e-15)
    assert baseline.mean_voltage_v == pytest.approx(2.0, abs=1e-15)


def test_negative_voltages_are_preserved_without_clamping():
    ref = PhaseEnergy("li-ref", -2.0, {"Li": 1}, "neg-v-test")
    # Mixed positive then negative plateau: +1.2 V and -0.4 V, mean +0.4 V.
    mixed = compute_lithium_insertion_profile(
        [
            PhaseEnergy("x0", -10.0, {"Ti": 1, "O": 2}, "neg-v-test"),
            PhaseEnergy("x05", -23.2, {"Li": 1, "Ti": 2, "O": 4}, "neg-v-test"),
            PhaseEnergy("x1", -12.4, {"Li": 1, "Ti": 1, "O": 2}, "neg-v-test"),
        ],
        lithium_reference=ref,
    )
    assert [p.voltage_v for p in mixed.plateaus] == pytest.approx([1.2, -0.4], abs=1e-13)
    assert mixed.mean_voltage_v == pytest.approx(0.4, abs=1e-13)

    # All-negative profile: -0.2 V and -1.0 V, mean -0.6 V.
    all_neg = compute_lithium_insertion_profile(
        [
            PhaseEnergy("x0", -10.0, {"Ti": 1, "O": 2}, "neg-v-test"),
            PhaseEnergy("x05", -21.8, {"Li": 1, "Ti": 2, "O": 4}, "neg-v-test"),
            PhaseEnergy("x1", -11.4, {"Li": 1, "Ti": 1, "O": 2}, "neg-v-test"),
        ],
        lithium_reference=ref,
    )
    assert [p.voltage_v for p in all_neg.plateaus] == pytest.approx([-0.2, -1.0], abs=1e-13)
    assert all_neg.mean_voltage_v == pytest.approx(-0.6, abs=1e-13)


def test_invalid_provenance_references_frameworks_ids_and_counts_are_rejected():
    ref = _litio2_reference()
    p0, p05, p1 = _litio2_phases()

    # Missing or wrong-type Li reference.
    with pytest.raises(TypeError, match="lithium_reference"):
        compute_lithium_insertion_profile([p0, p1])  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="PhaseEnergy"):
        compute_lithium_insertion_profile([p0, p1], lithium_reference=None)  # type: ignore[arg-type]

    # Non-pure-Li reference rejected.
    with pytest.raises(ValueError, match="only 'Li'"):
        compute_lithium_insertion_profile(
            [p0, p1],
            lithium_reference=PhaseEnergy("bad-ref", -2.0, {"Li": 1, "O": 1}, LITIO2_CONVENTION),
        )
    with pytest.raises(ValueError, match="only 'Li'"):
        compute_lithium_insertion_profile(
            [p0, p1],
            lithium_reference=PhaseEnergy("na-ref", -2.0, {"Na": 1}, LITIO2_CONVENTION),
        )

    # Mismatched energy convention across host phases or against Li reference.
    mismatched_conv = PhaseEnergy(
        "litio2-other-xc", LITIO2_E_X1_EV, {"Li": 1, "Ti": 1, "O": 2}, "different-functional"
    )
    with pytest.raises(ValueError, match="energy_convention"):
        compute_lithium_insertion_profile([p0, mismatched_conv], lithium_reference=ref)

    other_ref = PhaseEnergy("li-other", LITIO2_MU_LI_EV, {"Li": 1}, "different-functional")
    with pytest.raises(ValueError, match="energy_convention"):
        compute_lithium_insertion_profile([p0, p1], lithium_reference=other_ref)

    # Mismatched non-Li host frameworks and pure Li masquerading as a host phase.
    for bad_counts in (
        {"Li": 1, "Ti": 2, "O": 3},
        {"Li": 1, "V": 1, "O": 2},
        {"Li": 1, "Ti": 1, "O": 2, "F": 1},
    ):
        bad_phase = PhaseEnergy("bad-host", -25.0, bad_counts, LITIO2_CONVENTION)
        with pytest.raises(ValueError, match="reduced non-Li host framework"):
            compute_lithium_insertion_profile([p0, bad_phase], lithium_reference=ref)

    pure_li_host = PhaseEnergy("pure-li-host", -2.0, {"Li": 2}, LITIO2_CONVENTION)
    with pytest.raises(ValueError, match="non-Li atom"):
        compute_lithium_insertion_profile([p0, pure_li_host], lithium_reference=ref)

    # Duplicate and contradictory phase IDs, plus reference ID collision.
    with pytest.raises(ValueError, match="duplicate phase_id"):
        compute_lithium_insertion_profile([p0, p0, p1], lithium_reference=ref)
    contradictory = PhaseEnergy(
        p0.phase_id, p0.total_energy_ev - 1.0, {"Li": 1, "Ti": 1, "O": 2}, LITIO2_CONVENTION
    )
    with pytest.raises(ValueError, match="duplicate phase_id"):
        compute_lithium_insertion_profile([p0, contradictory], lithium_reference=ref)
    colliding = PhaseEnergy(
        ref.phase_id, LITIO2_E_X1_EV, {"Li": 1, "Ti": 1, "O": 2}, LITIO2_CONVENTION
    )
    with pytest.raises(ValueError, match="collides with lithium_reference"):
        compute_lithium_insertion_profile([p0, colliding], lithium_reference=ref)

    # Malformed PhaseEnergy counts, symbols, IDs, conventions, and energies.
    with pytest.raises(ValueError, match="non-empty"):
        PhaseEnergy("empty", -2.0, {}, LITIO2_CONVENTION)
    with pytest.raises(ValueError, match="at least one atom"):
        PhaseEnergy("zero-li-only", -2.0, {"Li": 0}, LITIO2_CONVENTION)
    with pytest.raises(TypeError, match="mapping"):
        PhaseEnergy("list-counts", -2.0, [("Ti", 1), ("O", 2)], LITIO2_CONVENTION)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="canonical element symbol 'Li'"):
        PhaseEnergy("lowercase-li", -25.0, {"li": 1, "Ti": 1, "O": 2}, LITIO2_CONVENTION)
    with pytest.raises(ValueError, match="canonical element symbol 'Li'"):
        PhaseEnergy("uppercase-li", -25.0, {"LI": 1, "Ti": 1, "O": 2}, LITIO2_CONVENTION)
    with pytest.raises(ValueError, match="invalid element symbol"):
        PhaseEnergy("bad-symbol", -25.0, {"O2": 1, "Ti": 1}, LITIO2_CONVENTION)
    with pytest.raises(ValueError, match="nonnegative integer"):
        PhaseEnergy("neg-li", -25.0, {"Li": -1, "Ti": 1, "O": 2}, LITIO2_CONVENTION)
    with pytest.raises(ValueError, match="positive integer"):
        PhaseEnergy("zero-ti", -25.0, {"Ti": 0, "O": 2}, LITIO2_CONVENTION)
    with pytest.raises(ValueError, match="positive integer"):
        PhaseEnergy("neg-o", -25.0, {"Ti": 1, "O": -2}, LITIO2_CONVENTION)
    with pytest.raises(TypeError, match="integer"):
        PhaseEnergy("float-li", -25.0, {"Li": 0.5, "Ti": 1, "O": 2}, LITIO2_CONVENTION)  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="integer"):
        PhaseEnergy("bool-ti", -25.0, {"Ti": True, "O": 2}, LITIO2_CONVENTION)
    with pytest.raises(TypeError, match="integer"):
        PhaseEnergy("np-bool", -2.0, {"Li": np.bool_(True)}, LITIO2_CONVENTION)  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="finite"):
        PhaseEnergy("nan-e", math.nan, {"Ti": 1, "O": 2}, LITIO2_CONVENTION)
    with pytest.raises(ValueError, match="finite"):
        PhaseEnergy("inf-e", math.inf, {"Ti": 1, "O": 2}, LITIO2_CONVENTION)
    with pytest.raises(TypeError, match="finite real"):
        PhaseEnergy("bool-e", False, {"Ti": 1, "O": 2}, LITIO2_CONVENTION)
    with pytest.raises(TypeError, match="finite real"):
        PhaseEnergy("complex-e", 1 + 0j, {"Ti": 1, "O": 2}, LITIO2_CONVENTION)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="phase_id"):
        PhaseEnergy("", -25.0, {"Ti": 1, "O": 2}, LITIO2_CONVENTION)
    with pytest.raises(ValueError, match="energy_convention"):
        PhaseEnergy("bad-conv", -25.0, {"Ti": 1, "O": 2}, " leading-space")

    # Insufficient distinct loadings and bad phases container types.
    with pytest.raises(ValueError, match="at least two"):
        compute_lithium_insertion_profile([], lithium_reference=ref)
    with pytest.raises(ValueError, match="at least two"):
        compute_lithium_insertion_profile([p0], lithium_reference=ref)
    same_loading = [
        p0,
        PhaseEnergy("tio2-super", 2.0 * LITIO2_E_X0_EV, {"Ti": 2, "O": 4}, LITIO2_CONVENTION),
        PhaseEnergy(
            "tio2-zero-li", 3.0 * LITIO2_E_X0_EV, {"Li": 0, "Ti": 3, "O": 6}, LITIO2_CONVENTION
        ),
    ]
    with pytest.raises(ValueError, match="two distinct Li loadings"):
        compute_lithium_insertion_profile(same_loading, lithium_reference=ref)

    with pytest.raises(TypeError, match="iterable"):
        compute_lithium_insertion_profile(p0, lithium_reference=ref)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="PhaseEnergy"):
        compute_lithium_insertion_profile([p0, p05, "not-a-phase"], lithium_reference=ref)  # type: ignore[list-item]

    # Float64 overflow in derived slope/voltage or huge integer counts is rejected explicitly.
    overflow_ref = PhaseEnergy("li-ref", 0.0, {"Li": 1}, "overflow")
    with pytest.raises(ValueError, match="overflowed float64"):
        compute_lithium_insertion_profile(
            [
                PhaseEnergy("a", 1e308, {"Ti": 1, "O": 2}, "overflow"),
                PhaseEnergy("b", -1e308, {"Li": 1, "Ti": 1, "O": 2}, "overflow"),
            ],
            lithium_reference=overflow_ref,
        )
    huge = 10**400
    with pytest.raises(ValueError, match="overflowed float64"):
        compute_lithium_insertion_profile(
            [
                PhaseEnergy("a", -1.0, {"Ti": huge, "O": 2 * huge}, "overflow"),
                PhaseEnergy("b", -2.0, {"Li": 1, "Ti": 1, "O": 2}, "overflow"),
            ],
            lithium_reference=overflow_ref,
        )
    with pytest.raises(ValueError, match="overflowed float64"):
        compute_lithium_insertion_profile(
            [p0, p1],
            lithium_reference=PhaseEnergy("huge-li", -1.0, {"Li": huge}, LITIO2_CONVENTION),
        )


def test_single_element_host_framework_normalizes_cleanly():
    # Graphite-like single-element host C2 (x=0) -> LiC6 (x=1/6).
    ref = PhaseEnergy("li-ref", -1.9, {"Li": 1}, "graphite-exact")
    profile = compute_lithium_insertion_profile(
        [
            PhaseEnergy("c2", -18.0, {"C": 2}, "graphite-exact"),
            PhaseEnergy("lic6", -56.0, {"Li": 1, "C": 6}, "graphite-exact"),
        ],
        lithium_reference=ref,
    )
    assert profile.host_formula == {"C": 1}
    # e(0) = -9.0 eV/C, e(1/6) = -56/6 eV/C -> slope = (-2/6)/(1/6) = -2.0 eV/Li -> V = +0.1 V.
    assert len(profile.plateaus) == 1
    assert profile.plateaus[0].voltage_v == pytest.approx(0.1, abs=1e-13)
    assert profile.mean_voltage_v == pytest.approx(0.1, abs=1e-13)


def test_inputs_and_outputs_are_immutable_and_accept_numpy_scalars():
    raw_ref_counts = {"Li": np.int64(2)}
    raw_phase0_counts = {"Ti": np.int64(1), "O": np.int64(2)}
    raw_phase1_counts = {"Li": np.int64(1), "Ti": np.int64(1), "O": np.int64(2)}

    ref = PhaseEnergy(
        phase_id="li-np",
        total_energy_ev=np.float64(2.0 * LITIO2_MU_LI_EV),  # type: ignore[arg-type]
        counts=raw_ref_counts,  # type: ignore[arg-type]
        energy_convention=LITIO2_CONVENTION,
    )
    p0 = PhaseEnergy(
        phase_id="p0",
        total_energy_ev=np.float64(LITIO2_E_X0_EV),  # type: ignore[arg-type]
        counts=raw_phase0_counts,  # type: ignore[arg-type]
        energy_convention=LITIO2_CONVENTION,
    )
    p1 = PhaseEnergy(
        phase_id="p1",
        total_energy_ev=np.float64(LITIO2_E_X1_EV),  # type: ignore[arg-type]
        counts=raw_phase1_counts,  # type: ignore[arg-type]
        energy_convention=LITIO2_CONVENTION,
    )

    # Mutating caller dicts after construction cannot corrupt frozen records.
    raw_ref_counts["Li"] = np.int64(999)
    raw_phase0_counts["Ti"] = np.int64(999)
    raw_phase1_counts["Li"] = np.int64(999)

    profile = compute_lithium_insertion_profile([p0, p1], lithium_reference=ref)
    assert abs(profile.mean_voltage_v - LITIO2_MEAN_V) < 1e-7
    assert abs(profile.reference_energy_per_li_ev - LITIO2_MU_LI_EV) < 1e-15

    with pytest.raises(TypeError):
        profile.host_formula["Ti"] = 99  # type: ignore[index]
    with pytest.raises(TypeError):
        profile.reference.counts["Li"] = 99  # type: ignore[index]
    with pytest.raises(TypeError):
        profile.hull[0].phase.counts["Ti"] = 99  # type: ignore[index]


def test_linear_hull_handles_hundreds_of_convex_and_metastable_phases():
    ref = PhaseEnergy("li-ref", -2.0, {"Li": 1}, "scale-check")
    n_grid = 200
    phases: list[PhaseEnergy] = []
    # Strictly convex parabola e(x) = x^2 - 4x on x = k / n_grid plus higher
    # energy duplicates at each loading.
    for k in range(n_grid + 1):
        x = k / n_grid
        e_hull = x * x - 4.0 * x
        phases.append(
            PhaseEnergy(
                phase_id=f"hull-{k:03d}",
                total_energy_ev=n_grid * e_hull,
                counts={"Li": k, "Ti": n_grid, "O": 2 * n_grid},
                energy_convention="scale-check",
            )
        )
        phases.append(
            PhaseEnergy(
                phase_id=f"meta-{k:03d}",
                total_energy_ev=n_grid * (e_hull + 0.1),
                counts={"Li": k, "Ti": n_grid, "O": 2 * n_grid},
                energy_convention="scale-check",
            )
        )

    profile = compute_lithium_insertion_profile(phases, lithium_reference=ref)
    assert len(profile.hull) == n_grid + 1
    assert len(profile.plateaus) == n_grid
    voltages = [p.voltage_v for p in profile.plateaus]
    assert all(left > right for left, right in zip(voltages, voltages[1:], strict=False))
    # Endpoint mean: mu_li - (e(1) - e(0)) / 1 = -2 - (-3 - 0) = +1.0 V.
    assert profile.mean_voltage_v == pytest.approx(1.0, abs=1e-12)


def test_direct_module_import_is_pure_cpu_without_runtime_or_top_level_reexport():
    # Module is imported directly like displacement, with no top-level re-exports.
    for name in (
        "HullVertex",
        "InsertionCapacitySummary",
        "LithiumInsertionProfile",
        "MassConvention",
        "PhaseEnergy",
        "VoltagePlateau",
        "compute_lithium_insertion_capacity",
        "compute_lithium_insertion_profile",
    ):
        assert name not in mlx_atomistic.__all__

    script = """
import sys
from mlx_atomistic.lithium_insertion import (
    PhaseEnergy,
    compute_lithium_insertion_capacity,
    compute_lithium_insertion_profile,
)

profile = compute_lithium_insertion_profile(
    [
        PhaseEnergy("x0", -26.3840206625, {"Ti": 1, "O": 2}, "pure-cpu"),
        PhaseEnergy("x1", -30.1329832625, {"Li": 1, "Ti": 1, "O": 2}, "pure-cpu"),
    ],
    lithium_reference=PhaseEnergy("li", -1.90753119, {"Li": 1}, "pure-cpu"),
)
assert abs(profile.mean_voltage_v - 1.84143141) < 1e-7
summary = compute_lithium_insertion_capacity(
    profile,
    molar_masses_g_per_mol={"Li": 6.941, "Ti": 47.867, "O": 15.9994},
    mass_convention="max_sampled_loading",
)
assert abs(summary.capacity_mah_per_g - 308.748637) < 1e-4

unexpected_internal = sorted(
    mod
    for mod in sys.modules
    if mod.startswith("mlx_atomistic.") and mod != "mlx_atomistic.lithium_insertion"
)
unexpected_external = sorted(
    mod
    for mod in sys.modules
    if mod in ("mlx", "numpy", "scipy", "pymatgen")
    or mod.startswith(("mlx.", "numpy.", "scipy.", "pymatgen."))
)
assert not unexpected_internal, f"unexpected internal imports: {unexpected_internal}"
assert not unexpected_external, f"unexpected external imports: {unexpected_external}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


LITIO2_MASSES = {"Li": 6.941, "Ti": 47.867, "O": 15.9994}


def test_litio2_capacity_and_specific_energy_match_independent_table_within_1e_7_rel():
    profile = compute_lithium_insertion_profile(
        _litio2_phases(), lithium_reference=_litio2_reference()
    )

    # Independent table from pymatgen LiTiO2_batt and exact 2019 SI constants.
    cases: tuple[
        tuple[
            MassConvention,
            tuple[float | None, float | None] | None,
            float,
            float,
            float,
            float,
            int,
        ],
        ...,
    ] = (
        ("max_sampled_loading", None, 86.8068, 1.0, 308.748636574, 568.539437, 2),
        ("max_sampled_loading", (1.0, 3.0), 86.8068, 0.5, 154.374318287, 430.061998, 1),
        ("selected_end_loading", (1.0, 3.0), 83.3363, 0.5, 160.803161951, 447.971722, 1),
        ("bare_host", (1.0, 3.0), 79.8658, 0.5, 167.790725763, 467.437950, 1),
    )
    for convention, window, exp_mass, exp_dx, exp_cap, exp_energy, exp_n in cases:
        res = compute_lithium_insertion_capacity(
            profile,
            molar_masses_g_per_mol=LITIO2_MASSES,
            mass_convention=convention,
            voltage_window_v=window,
        )
        assert isinstance(res, InsertionCapacitySummary)
        assert res.mass_convention == convention
        assert res.molar_mass_g_per_mol == pytest.approx(exp_mass, rel=1e-12)
        assert res.delta_loading == pytest.approx(exp_dx, abs=1e-15)
        assert res.plateau_count == exp_n
        assert res.capacity_mah_per_g == pytest.approx(exp_cap, rel=1e-7)
        assert res.specific_energy_wh_per_kg == pytest.approx(exp_energy, rel=1e-7)
        assert res.specific_energy_wh_per_kg == pytest.approx(
            res.capacity_mah_per_g * res.mean_voltage_v, rel=1e-14
        )
        assert res.voltage_window_v == ((None, None) if window is None else window)

    # Also match published pymatgen test anchors within 1e-7 relative.
    full = compute_lithium_insertion_capacity(
        profile, molar_masses_g_per_mol=LITIO2_MASSES, mass_convention="max_sampled_loading"
    )
    win_max = compute_lithium_insertion_capacity(
        profile,
        molar_masses_g_per_mol=LITIO2_MASSES,
        mass_convention="max_sampled_loading",
        voltage_window_v=(1.0, 3.0),
    )
    win_sel = compute_lithium_insertion_capacity(
        profile,
        molar_masses_g_per_mol=LITIO2_MASSES,
        mass_convention="selected_end_loading",
        voltage_window_v=(1.0, 3.0),
    )
    assert full.capacity_mah_per_g == pytest.approx(308.74865045, rel=1e-7)
    assert win_max.capacity_mah_per_g == pytest.approx(154.374325225, rel=1e-7)
    assert win_sel.capacity_mah_per_g == pytest.approx(160.803169506, rel=1e-7)

    # Bare host does not require "Li" in molar_masses_g_per_mol.
    bare_no_li = compute_lithium_insertion_capacity(
        profile,
        molar_masses_g_per_mol={"Ti": 47.867, "O": 15.9994},
        mass_convention="bare_host",
        voltage_window_v=(1.0, 3.0),
    )
    assert bare_no_li.capacity_mah_per_g == pytest.approx(167.790725763, rel=1e-7)


def test_capacity_unequal_steps_partial_profile_supercell_boundaries_and_signed_voltage():
    # 1. Unequal steps: dx = 0.25 at 4.0 V, dx = 0.75 at 2.0 V -> charge-weighted mean 2.5 V.
    ref = PhaseEnergy("li-ref", -4.0, {"Li": 2}, "analytic-exact")
    unequal_profile = compute_lithium_insertion_profile(
        [
            PhaseEnergy("p-x0", -20.0, {"M": 2, "O": 4}, "analytic-exact"),
            PhaseEnergy("p-x025", -46.0, {"Li": 1, "M": 4, "O": 8}, "analytic-exact"),
            PhaseEnergy("p-x1", -43.5, {"Li": 3, "M": 3, "O": 6}, "analytic-exact"),
        ],
        lithium_reference=ref,
    )
    unequal_masses = {"Li": 7.0, "M": 50.0, "O": 16.0}
    res_unequal = compute_lithium_insertion_capacity(
        unequal_profile,
        molar_masses_g_per_mol=unequal_masses,
        mass_convention="bare_host",
    )
    assert res_unequal.molar_mass_g_per_mol == pytest.approx(82.0, abs=1e-15)
    assert res_unequal.mean_voltage_v == pytest.approx(2.5, abs=1e-15)
    assert res_unequal.specific_energy_wh_per_kg == pytest.approx(
        2.5 * res_unequal.capacity_mah_per_g, rel=1e-14
    )
    # Unweighted average (3.0 V) would shift specific energy by 20%.
    assert abs(res_unequal.specific_energy_wh_per_kg - 3.0 * res_unequal.capacity_mah_per_g) > 100.0

    # 2. Partial profile starting above zero (Li4Ti5O12 -> Li5Ti5O12 -> Li7Ti5O12).
    lto_ref = PhaseEnergy("li-ref", -2.0, {"Li": 1}, "lto-exact")
    lto = compute_lithium_insertion_profile(
        [
            PhaseEnergy("li4", -100.0, {"Li": 4, "Ti": 5, "O": 12}, "lto-exact"),
            PhaseEnergy("li5", -104.0, {"Li": 5, "Ti": 5, "O": 12}, "lto-exact"),
            PhaseEnergy("li7", -110.0, {"Li": 7, "Ti": 5, "O": 12}, "lto-exact"),
        ],
        lithium_reference=lto_ref,
    )
    host_m = 5 * LITIO2_MASSES["Ti"] + 12 * LITIO2_MASSES["O"]
    lto_full_bare = compute_lithium_insertion_capacity(
        lto, molar_masses_g_per_mol=LITIO2_MASSES, mass_convention="bare_host"
    )
    lto_win_sel = compute_lithium_insertion_capacity(
        lto,
        molar_masses_g_per_mol=LITIO2_MASSES,
        mass_convention="selected_end_loading",
        voltage_window_v=(1.5, 2.5),
    )
    lto_win_max = compute_lithium_insertion_capacity(
        lto,
        molar_masses_g_per_mol=LITIO2_MASSES,
        mass_convention="max_sampled_loading",
        voltage_window_v=(1.5, 2.5),
    )
    assert (
        lto_full_bare.start_loading,
        lto_full_bare.end_loading,
        lto_full_bare.delta_loading,
    ) == (
        4.0,
        7.0,
        3.0,
    )
    assert lto_full_bare.molar_mass_g_per_mol == pytest.approx(host_m, rel=1e-14)
    assert (lto_win_sel.start_loading, lto_win_sel.end_loading, lto_win_sel.delta_loading) == (
        4.0,
        5.0,
        1.0,
    )
    assert lto_win_sel.molar_mass_g_per_mol == pytest.approx(
        host_m + 5.0 * LITIO2_MASSES["Li"], rel=1e-14
    )
    assert lto_win_max.molar_mass_g_per_mol == pytest.approx(
        host_m + 7.0 * LITIO2_MASSES["Li"], rel=1e-14
    )

    # 3. Scaled supercells produce identical gravimetric capacity and specific energy.
    base_litio2 = compute_lithium_insertion_profile(
        _litio2_phases(), lithium_reference=_litio2_reference()
    )
    scaled_litio2 = compute_lithium_insertion_profile(
        [
            PhaseEnergy(
                p.phase_id,
                scale * p.total_energy_ev,
                {el: count * scale for el, count in p.counts.items()},
                p.energy_convention,
            )
            for p, scale in zip(_litio2_phases(), (2, 3, 4), strict=True)
        ],
        lithium_reference=_litio2_reference(li_count=5),
    )
    cap_base = compute_lithium_insertion_capacity(
        base_litio2, molar_masses_g_per_mol=LITIO2_MASSES, mass_convention="max_sampled_loading"
    )
    cap_scaled = compute_lithium_insertion_capacity(
        scaled_litio2, molar_masses_g_per_mol=LITIO2_MASSES, mass_convention="max_sampled_loading"
    )
    assert cap_scaled.molar_mass_g_per_mol == cap_base.molar_mass_g_per_mol
    assert cap_scaled.delta_loading == cap_base.delta_loading
    assert cap_scaled.capacity_mah_per_g == cap_base.capacity_mah_per_g
    assert cap_scaled.mean_voltage_v == pytest.approx(cap_base.mean_voltage_v, rel=1e-13)
    assert cap_scaled.specific_energy_wh_per_kg == pytest.approx(
        cap_base.specific_energy_wh_per_kg, rel=1e-13
    )

    # 4. Closed voltage bounds include exact endpoints and one-sided bounds.
    v1 = base_litio2.plateaus[0].voltage_v
    v2 = base_litio2.plateaus[1].voltage_v
    exact_both = compute_lithium_insertion_capacity(
        base_litio2,
        molar_masses_g_per_mol=LITIO2_MASSES,
        mass_convention="bare_host",
        voltage_window_v=(v2, v1),
    )
    exact_step1 = compute_lithium_insertion_capacity(
        base_litio2,
        molar_masses_g_per_mol=LITIO2_MASSES,
        mass_convention="bare_host",
        voltage_window_v=(v1, v1),
    )
    upper_only = compute_lithium_insertion_capacity(
        base_litio2,
        molar_masses_g_per_mol=LITIO2_MASSES,
        mass_convention="bare_host",
        voltage_window_v=(None, v2),
    )
    lower_only = compute_lithium_insertion_capacity(
        base_litio2,
        molar_masses_g_per_mol=LITIO2_MASSES,
        mass_convention="bare_host",
        voltage_window_v=(v1, None),
    )
    assert exact_both.plateau_count == 2
    assert exact_step1.plateau_count == 1 and exact_step1.mean_voltage_v == pytest.approx(v1)
    assert upper_only.plateau_count == 1 and upper_only.mean_voltage_v == pytest.approx(v2)
    assert lower_only.plateau_count == 1 and lower_only.mean_voltage_v == pytest.approx(v1)

    # 5. Signed negative voltages keep capacity positive and specific energy signed.
    neg_profile = compute_lithium_insertion_profile(
        [
            PhaseEnergy("x0", -10.0, {"Ti": 1, "O": 2}, "neg-v"),
            PhaseEnergy("x05", -21.8, {"Li": 1, "Ti": 2, "O": 4}, "neg-v"),
            PhaseEnergy("x1", -11.4, {"Li": 1, "Ti": 1, "O": 2}, "neg-v"),
        ],
        lithium_reference=PhaseEnergy("li-ref", -2.0, {"Li": 1}, "neg-v"),
    )
    neg_cap = compute_lithium_insertion_capacity(
        neg_profile, molar_masses_g_per_mol=LITIO2_MASSES, mass_convention="bare_host"
    )
    assert neg_cap.capacity_mah_per_g > 0.0
    assert neg_cap.mean_voltage_v == pytest.approx(-0.6, abs=1e-13)
    assert neg_cap.specific_energy_wh_per_kg == pytest.approx(
        -0.6 * neg_cap.capacity_mah_per_g, rel=1e-13
    )
    assert neg_cap.specific_energy_wh_per_kg < 0.0


def test_capacity_rejects_invalid_inputs_bounds_masses_and_overflow():
    profile = compute_lithium_insertion_profile(
        _litio2_phases(), lithium_reference=_litio2_reference()
    )

    with pytest.raises(TypeError, match="LithiumInsertionProfile"):
        compute_lithium_insertion_capacity(
            None,  # type: ignore[arg-type]
            molar_masses_g_per_mol=LITIO2_MASSES,
            mass_convention="bare_host",
        )
    with pytest.raises(TypeError, match="mass_convention"):
        compute_lithium_insertion_capacity(
            profile,
            molar_masses_g_per_mol=LITIO2_MASSES,
            mass_convention=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="mass_convention"):
        compute_lithium_insertion_capacity(
            profile,
            molar_masses_g_per_mol=LITIO2_MASSES,
            mass_convention="full_cell",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="mapping"):
        compute_lithium_insertion_capacity(
            profile,
            molar_masses_g_per_mol=[6.941, 47.867, 15.9994],  # type: ignore[arg-type]
            mass_convention="bare_host",
        )

    # Missing, non-positive, non-finite, and bool masses.
    with pytest.raises(ValueError, match="missing molar mass for host element 'Ti'"):
        compute_lithium_insertion_capacity(
            profile, molar_masses_g_per_mol={"Li": 6.941, "O": 15.9994}, mass_convention="bare_host"
        )
    with pytest.raises(ValueError, match="missing molar mass for 'Li'"):
        compute_lithium_insertion_capacity(
            profile,
            molar_masses_g_per_mol={"Ti": 47.867, "O": 15.9994},
            mass_convention="max_sampled_loading",
        )
    for bad_mass in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="molar mass"):
            compute_lithium_insertion_capacity(
                profile,
                molar_masses_g_per_mol={**LITIO2_MASSES, "Ti": bad_mass},
                mass_convention="bare_host",
            )
    with pytest.raises(TypeError, match="molar mass"):
        compute_lithium_insertion_capacity(
            profile,
            molar_masses_g_per_mol={**LITIO2_MASSES, "Li": True},  # type: ignore[dict-item]
            mass_convention="bare_host",
        )

    # Invalid voltage window types, ordering, and empty selection.
    with pytest.raises(TypeError, match="2-tuple"):
        compute_lithium_insertion_capacity(
            profile,
            molar_masses_g_per_mol=LITIO2_MASSES,
            mass_convention="bare_host",
            voltage_window_v=[1.0, 3.0],  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="two bounds"):
        compute_lithium_insertion_capacity(
            profile,
            molar_masses_g_per_mol=LITIO2_MASSES,
            mass_convention="bare_host",
            voltage_window_v=(1.0,),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="lower bound must not exceed"):
        compute_lithium_insertion_capacity(
            profile,
            molar_masses_g_per_mol=LITIO2_MASSES,
            mass_convention="bare_host",
            voltage_window_v=(3.0, 1.0),
        )
    with pytest.raises(ValueError, match="selected no plateau"):
        compute_lithium_insertion_capacity(
            profile,
            molar_masses_g_per_mol=LITIO2_MASSES,
            mass_convention="bare_host",
            voltage_window_v=(3.5, 4.5),
        )
    v1 = profile.plateaus[0].voltage_v
    with pytest.raises(ValueError, match="selected no plateau"):
        compute_lithium_insertion_capacity(
            profile,
            molar_masses_g_per_mol=LITIO2_MASSES,
            mass_convention="bare_host",
            voltage_window_v=(math.nextafter(v1, math.inf), None),
        )

    # Unrepresentable float64 answers (underflow to 0 and overflow to inf).
    tiny_step = compute_lithium_insertion_profile(
        [
            PhaseEnergy("x0", 0.0, {"Ti": 1, "O": 2}, "tiny-dx"),
            PhaseEnergy("x1", -1.0, {"Li": 1, "Ti": 10**25, "O": 2 * 10**25}, "tiny-dx"),
        ],
        lithium_reference=PhaseEnergy("li", -2.0, {"Li": 1}, "tiny-dx"),
    )
    with pytest.raises(ValueError, match="cannot be represented"):
        compute_lithium_insertion_capacity(
            tiny_step,
            molar_masses_g_per_mol={"Li": 1.0, "Ti": 1e307, "O": 1e307},
            mass_convention="bare_host",
        )
    with pytest.raises(ValueError, match="overflowed float64"):
        compute_lithium_insertion_capacity(
            profile,
            molar_masses_g_per_mol={"Li": 1e308, "Ti": 1e308, "O": 1e308},
            mass_convention="bare_host",
        )
    with pytest.raises(ValueError, match="cannot be represented"):
        compute_lithium_insertion_capacity(
            profile,
            molar_masses_g_per_mol={"Li": 1e-308, "Ti": 1e-308, "O": 1e-308},
            mass_convention="bare_host",
        )

    # Non-monotone or non-contiguous manual profile is refused.
    bad_order = LithiumInsertionProfile(
        host_formula=profile.host_formula,
        reference=profile.reference,
        hull=profile.hull,
        plateaus=(
            VoltagePlateau(profile.hull[0], profile.hull[1], 1.0),
            VoltagePlateau(profile.hull[1], profile.hull[2], 2.0),
        ),
        mean_voltage_v=1.5,
    )
    with pytest.raises(ValueError, match="non-increasing voltage order"):
        compute_lithium_insertion_capacity(
            bad_order, molar_masses_g_per_mol=LITIO2_MASSES, mass_convention="bare_host"
        )
