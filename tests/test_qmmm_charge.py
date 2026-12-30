"""Setup-only checks for replacing MM partial charges with a QM molecular charge."""

import math
import warnings

import numpy as np
import pytest

from mlx_atomistic.prep import NestedQMRegionSpec, extract_nested_qm_regions


def _frame(charges, *, charge=0, spin=0):
    """Cut a C–C bond with one receiver on the host side and a distant MM group."""
    return dict(
        positions_angstrom=np.array(
            [[0, 0, 0], [-1, 0, 0], [1.5, 0, 0], [2.5, 0, 0], [12, 0, 0]], dtype=np.float64
        ),
        atom_elements=("C", "H", "C", "H", "O"),
        atom_names=("CB", "HB", "CA", "HA", "O"),
        residue_keys=(("A", 1),) * 4 + (("A", 2),),
        residue_names=("FRG",) * 4 + ("ION",),
        mm_charges=np.array(charges, dtype=np.float64),
        bonds=np.array([(0, 1), (0, 2), (2, 3)]),
        group_ids=np.array([1, 1, 1, 1, 2]),
        cutoff_angstrom=2.0,
        region_specs=(NestedQMRegionSpec("core", (0, 1), charge=charge, spin=spin),),
    )


def test_closed_mm_accounting_and_caller_balanced_input():
    frame = _frame([0.0282, 0, -0.0282, 0, 0])
    originals = {k: v.copy() for k, v in frame.items() if isinstance(v, np.ndarray)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        (region,) = extract_nested_qm_regions(**frame, charge_tolerance=0)
    assert region.charge_conservation_residual == 0
    assert region.total_frame_charge == 0
    assert region.qm_system.charge == 0
    assert region.qm_charge_delta == -0.0282
    assert region.full_model_charge == region.full_model_charge_delta == -0.0282
    assert region.selected_model_charge == -0.0282
    assert region.selection_charge_delta == 0
    assert region.point_charge_field is region.embedding_shell.field
    np.testing.assert_array_equal(region.point_charge_field.charges, [0, -0.0282])

    with pytest.raises(ValueError) as exc:
        extract_nested_qm_regions(**frame, max_full_model_charge_delta=0.001)
    for term in ("core", "-0.0282 e", "0.001", "QM=+0", "removed MM=+0.0282", "frame=+0"):
        assert term in str(exc.value)
    for key, original in originals.items():
        np.testing.assert_array_equal(frame[key], original)

    # An explicit caller transfer keeps the supplied frame sum unchanged.
    balanced = frame["mm_charges"].copy()
    balanced[3] += balanced[0]
    balanced[0] = 0
    (fixed,) = extract_nested_qm_regions(
        **{**frame, "mm_charges": balanced}, max_full_model_charge_delta=0
    )
    assert fixed.total_frame_charge == region.total_frame_charge
    assert fixed.qm_charge_delta == fixed.full_model_charge_delta == 0
    np.testing.assert_array_equal(fixed.point_charge_field.charges, [0, 0])
    np.testing.assert_array_equal(region.point_charge_field.charges, [0, -0.0282])


@pytest.mark.parametrize(("partial", "delta"), [(-1.25, 0.25), (-0.75, -0.25)])
def test_both_signs_and_inclusive_limit(partial, delta):
    frame = _frame([partial, 0, 0.375, -0.125, 1], charge=-1, spin=1)
    (region,) = extract_nested_qm_regions(**frame, max_full_model_charge_delta=np.float64(0.25))
    assert region.qm_charge_delta == region.full_model_charge_delta == delta
    assert region.full_model_charge == 0.25
    assert region.selected_model_charge == -0.75
    assert region.selection_charge_delta == -1
    with pytest.raises(ValueError) as exc:
        extract_nested_qm_regions(**frame, max_full_model_charge_delta=math.nextafter(0.25, 0))
    assert f"{delta:+} e" in str(exc.value)


def test_charge_inference_and_model_guard_are_independent():
    frame = _frame([0.0005, 0, 0, 0, 0], charge=None)
    (region,) = extract_nested_qm_regions(**frame)
    assert region.qm_system.charge == 0
    assert region.full_model_charge_delta == -0.0005
    with pytest.raises(ValueError, match="nearest integer"):
        extract_nested_qm_regions(**frame, charge_tolerance=0, max_full_model_charge_delta=1)
    with pytest.raises(ValueError, match="max_full_model_charge_delta"):
        extract_nested_qm_regions(**frame, max_full_model_charge_delta=0)


def test_required_groups_change_only_the_selected_total():
    frame = _frame([0, 0, 0.375, -0.125, 1], charge=None)
    (near,) = extract_nested_qm_regions(**frame, max_full_model_charge_delta=0)
    (both,) = extract_nested_qm_regions(
        **frame, required_groups=(2,), max_full_model_charge_delta=0
    )
    assert near.full_model_charge == both.full_model_charge == 1.25
    assert near.full_model_charge_delta == both.full_model_charge_delta == 0
    assert near.selected_model_charge == 0.25
    assert near.selection_charge_delta == -1
    assert both.selected_model_charge == 1.25
    assert both.selection_charge_delta == 0
    assert both.selected_mm_frame_indices == (2, 3, 4)


def test_cutoff_cannot_hide_a_full_model_change():
    frame = _frame([-0.25, 0, 0, 0, 0.25])
    (near,) = extract_nested_qm_regions(**frame)
    assert near.selected_model_charge == near.total_frame_charge == 0
    assert near.full_model_charge_delta == 0.25
    with pytest.raises(ValueError, match=r"\+0\.25 e"):
        extract_nested_qm_regions(**frame, max_full_model_charge_delta=0)


def test_shared_host_discard_can_cancel_the_replacement():
    frame = _frame([-0.25, 0, 0.25, 0.5, 0])
    frame.update(
        positions_angstrom=np.array(
            [[0, 0, 0], [3, 0, 0], [1.5, 0, 0], [1.5, 1, 0], [12, 0, 0]], dtype=np.float64
        ),
        atom_elements=("C", "C", "C", "H", "O"),
        atom_names=("C1", "C2", "CA", "HA", "O"),
        bonds=((0, 2), (1, 2), (2, 3)),
    )
    (dropped,) = extract_nested_qm_regions(
        **frame, charge_scheme="zero_host", max_full_model_charge_delta=0
    )
    (shifted,) = extract_nested_qm_regions(**frame)
    assert dropped.cut_bonds == shifted.cut_bonds == ((0, 2), (1, 2))
    assert dropped.qm_charge_delta == shifted.qm_charge_delta == 0.25
    assert dropped.zeroed_host_charge_sum == 0.25
    assert dropped.full_model_charge == dropped.total_frame_charge == 0.5
    assert dropped.full_model_charge_delta == 0
    assert shifted.full_model_charge == 0.75
    assert shifted.full_model_charge_delta == 0.25
    assert dropped.charge_conservation_residual == shifted.charge_conservation_residual == 0
    np.testing.assert_array_equal(dropped.point_charge_field.charges, [0, 0.5])
    np.testing.assert_array_equal(shifted.point_charge_field.charges, [0, 0.75])


def test_zero_host_alone_can_exceed_the_limit():
    frame = _frame([0, 0, 0.125, 0, 0])
    with pytest.raises(ValueError, match=r"-0\.125 e.*discarded hosts=\+0\.125"):
        extract_nested_qm_regions(**frame, charge_scheme="zero_host", max_full_model_charge_delta=0)


def test_strict_limit_applies_to_later_nested_region():
    frame = _frame([0, 0, 0.125, 0.125, 0])
    frame["region_specs"] += (NestedQMRegionSpec("larger", (0, 1, 2, 3), charge=0),)
    core, larger = extract_nested_qm_regions(**frame)
    assert core.full_model_charge_delta == 0
    assert larger.full_model_charge_delta == -0.25
    with pytest.raises(ValueError, match=r"larger.*-0\.25 e"):
        extract_nested_qm_regions(**frame, max_full_model_charge_delta=0)


def test_explicit_anion_with_zero_placeholder_charges_is_still_allowed():
    frame = _frame([0] * 5)
    frame.update(bonds=((0, 2),), region_specs=(NestedQMRegionSpec("Q0", (0,), charge=-1),))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        (region,) = extract_nested_qm_regions(**frame, charge_scheme="zero_host")
    assert region.full_model_charge_delta == region.selected_model_charge == -1
    assert region.charge_conservation_residual == 0


@pytest.mark.parametrize(
    "bad",
    [
        -1,
        True,
        np.bool_(False),
        np.nan,
        np.inf,
        -np.inf,
        1j,
        np.complex128(1),
        "0.1",
        np.array(0.1),
        [0.1],
        10**400,
    ],
)
def test_reject_malformed_charge_limit(bad):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="max_full_model_charge_delta"):
            extract_nested_qm_regions(**_frame([0] * 5), max_full_model_charge_delta=bad)


def test_charge_delta_preserves_small_change_against_large_background():
    frame = _frame([0, 0, 0, 0, 2**60], charge=2)
    (region,) = extract_nested_qm_regions(**frame)
    assert region.full_model_charge_delta == 2
    with pytest.raises(ValueError, match="max_full_model_charge_delta"):
        extract_nested_qm_regions(**frame, max_full_model_charge_delta=0)


def test_discarded_host_sum_handles_cancellation():
    frame = _frame([0, 0, 1e16, 1, -1e16])
    frame.update(
        positions_angstrom=np.array([[0, 0, 0], [-1, 0, 0], [1.5, 0, 0], [0, 1.5, 0], [0, 0, 1.5]]),
        atom_elements=("C", "H", "C", "C", "C"),
        atom_names=("C", "H", "C1", "C2", "C3"),
        bonds=((0, 1), (0, 2), (0, 3), (0, 4)),
    )
    (region,) = extract_nested_qm_regions(**frame, charge_scheme="zero_host")
    assert region.zeroed_host_charge_sum == region.total_frame_charge == 1
    assert region.charge_conservation_residual == 0
    assert region.full_model_charge_delta == -1


def test_reject_overflow_in_frame_or_selected_model():
    with pytest.raises(ValueError, match="finite"):
        extract_nested_qm_regions(**_frame([0, 0, 0, 1e308, 1e308]))
    # The full MM pool cancels, but combining just the near charge with Q overflows.
    with pytest.raises(ValueError, match="finite"):
        extract_nested_qm_regions(**_frame([0, 0, 0, -1e308, 1e308], charge=-(10**308)))
