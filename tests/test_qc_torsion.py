"""Rigid rotation to a dihedral angle, checked against coordinates written by hand."""

from __future__ import annotations

import itertools
import math
import tracemalloc
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic._dihedral_geometry import dihedral_angles_iupac
from mlx_atomistic.qc import (
    MolecularSystem,
    compute_d3bj_dispersion,
    rotate_to_dihedral,
    torsion,
)


def _peroxide(angle):
    """Return HOOH and dR/dphi when only the last atom moves.

    The first hydrogen points up (+y) and the O-O axis runs away from the viewer (+x), so +z
    is to the right. A clockwise turn from up goes to the right, which is a positive angle.
    """
    y, z = 1.8 * math.cos(angle), 1.8 * math.sin(angle)
    positions = [[-0.3, 1.7, 0.0], [0.0, 0.0, 0.0], [2.7, 0.0, 0.0], [3.1, y, z]]
    tangent = np.zeros((4, 3))
    tangent[3] = [0.0, -z, y]
    return MolecularSystem.from_positions(["H", "O", "O", "H"], positions), tangent


# Methylamine radical cation with mixed atom order. The three hydrogens of the methyl group
# move. No bond length or angle repeats.
_ATOMS, _MOVING = (2, 1, 3, 4), (6, 0, 4)


def _methylamine():
    symbols = ["H", "N", "H", "C", "H", "H", "H"]
    positions = np.array(
        [
            [3.4, -1.7, 0.9],
            [0.0, 0.0, 0.0],
            [-0.6, 1.6, 0.8],
            [2.75, 0.0, 0.0],
            [3.5, 1.8, 0.7],
            [-0.7, -1.5, 0.9],
            [3.3, 0.2, -2.0],
        ]
    )
    orientation, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
    orientation[:, 0] *= np.linalg.det(orientation)
    positions = positions @ orientation.T + [4.0, -7.0, 2.5]
    return MolecularSystem.from_positions(symbols, positions, charge=1, spin=1)


def _distances(positions):
    return np.linalg.norm(positions[:, None] - positions[None], axis=-1)


@pytest.mark.parametrize("target", [2.0, -1.1, 0.0, math.pi, -math.pi, math.pi / 2, 7.0])
def test_peroxide_matches_coordinates_in_the_iupac_sign_convention(target):
    start, _ = _peroxide(0.4)
    expected, expected_tangent = _peroxide(target)
    rotated, tangent = rotate_to_dihedral(start, (0, 1, 2, 3), [3], target)
    np.testing.assert_allclose(
        rotated.positions_bohr, expected.positions_bohr, rtol=0.0, atol=1e-14
    )
    np.testing.assert_allclose(tangent, expected_tangent, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("target", [-2.5, 0.0, math.pi])
def test_a_group_turns_as_a_rigid_body_in_any_orientation(target):
    start = _methylamine()
    before = np.array(start.positions_bohr)
    rotated, tangent = rotate_to_dihedral(start, _ATOMS, _MOVING, target)
    after = rotated.positions_bohr

    angle = dihedral_angles_iupac(mx.array(after, dtype=mx.float64), mx.array([_ATOMS])).item()
    assert math.remainder(angle - target, 2.0 * math.pi) == pytest.approx(0.0, abs=1e-13)
    assert (rotated.symbols, rotated.charge, rotated.spin) == (start.symbols, 1, 1)
    np.testing.assert_array_equal(start.positions_bohr, before)
    fixed = [index for index in range(start.n_atoms) if index not in _MOVING]
    np.testing.assert_array_equal(after[fixed], before[fixed])
    # The group keeps its shape and its place relative to both axis atoms.
    body = [*_MOVING, 1, 3]
    np.testing.assert_allclose(
        _distances(after[body]), _distances(before[body]), rtol=0.0, atol=1e-13
    )

    assert tangent.shape == before.shape and tangent.dtype == np.float64
    assert not tangent.flags.writeable and not tangent[fixed].any()
    # At pi the two displaced angles lie on both sides of the wrap.
    step = 1e-5
    ahead, behind = (
        rotate_to_dihedral(start, _ATOMS, _MOVING, target + shift)[0].positions_bohr
        for shift in (step, -step)
    )
    np.testing.assert_allclose(tangent, (ahead - behind) / (2.0 * step), rtol=0.0, atol=1e-9)


def test_the_tangent_turns_a_gradient_into_an_energy_slope_per_radian():
    def dispersion(angle):
        rotated, tangent = rotate_to_dihedral(_methylamine(), _ATOMS, _MOVING, angle)
        return compute_d3bj_dispersion(rotated), tangent

    angle, step = 0.7, 1e-4
    result, tangent = dispersion(angle)
    slope = (dispersion(angle + step)[0].energy - dispersion(angle - step)[0].energy) / (2 * step)
    # A slope per degree or the sign of a force would miss this by far more than 1e-12.
    assert abs(slope) > 1e-8
    assert np.sum(result.gradient * tangent) == pytest.approx(slope, rel=0.0, abs=1e-12)
    assert np.sum(result.forces * tangent) == pytest.approx(-slope, rel=0.0, abs=1e-12)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"system": "HOOH"}, "system must be a MolecularSystem"),
        ({"atoms": (0, 1, 2)}, "four indices"),
        ({"atoms": (0, 1, 1, 3)}, "atoms must not repeat an atom"),
        ({"atoms": (0, 1, 2, 4)}, "atoms must be between 0 and 3"),
        ({"atoms": (-1, 1, 2, 3)}, "atoms must be between 0 and 3"),
        ({"atoms": (0, 1, 2.0, 3)}, "atoms must be an integer"),
        ({"moving_atoms": []}, "must include the fourth atom"),
        ({"moving_atoms": [0]}, "must include the fourth atom"),
        ({"moving_atoms": [0, 3]}, "none of the first three"),
        ({"moving_atoms": [1, 3]}, "none of the first three"),
        ({"moving_atoms": [2, 3]}, "none of the first three"),
        ({"moving_atoms": [3, 3]}, "moving_atoms must not repeat an atom"),
        ({"moving_atoms": [3, 9]}, "moving_atoms must be between 0 and 3"),
        ({"moving_atoms": [False, False, False, True]}, "moving_atoms must be an integer"),
        ({"angle_rad": math.nan}, "finite real number"),
        ({"angle_rad": math.inf}, "finite real number"),
        ({"angle_rad": "1.0"}, "finite real number"),
        ({"angle_rad": True}, "finite real number"),
    ],
)
def test_invalid_input_is_rejected_before_the_rotation(monkeypatch, changes, message):
    monkeypatch.setattr(torsion, "replace", lambda *_, **__: pytest.fail("the molecule was turned"))
    inputs = {
        "system": _peroxide(0.4)[0],
        "atoms": (0, 1, 2, 3),
        "moving_atoms": [3],
        "angle_rad": 1.0,
        **changes,
    }
    with pytest.raises(ValueError, match=message):
        rotate_to_dihedral(**inputs)


@pytest.mark.parametrize("name", ["atoms", "moving_atoms"])
@pytest.mark.parametrize("values", [itertools.count, lambda: itertools.cycle(range(4))])
def test_a_lazy_index_source_is_read_only_until_the_first_invalid_value(name, values):
    consumed = []

    def source():
        for value in values():
            consumed.append(value)
            yield value

    inputs = {"atoms": (0, 1, 2, 3), "moving_atoms": [3], name: source()}
    with pytest.raises(ValueError, match=f"^{name} must"):
        rotate_to_dihedral(_peroxide(0.4)[0], **inputs, angle_rad=1.0)
    assert len(consumed) == 5


def test_memory_is_requested_once_before_the_molecule_is_rebuilt(monkeypatch):
    count, requests = 300, []
    positions = np.random.default_rng(7).uniform(0.0, 40.0, (count, 3))
    system = MolecularSystem.from_positions(["C"] * count, positions)
    inputs = system, (0, 1, 2, 3), range(3, count), 1.0
    monkeypatch.setattr(torsion, "_admission", SimpleNamespace(ensure_workspace=requests.append))
    tracemalloc.start()
    try:
        rotate_to_dihedral(*inputs)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(requests) == 1 and requests[0] / 2 < peak < requests[0]

    def refuse(_):
        raise MemoryError("refused")

    monkeypatch.setattr(torsion, "_admission", SimpleNamespace(ensure_workspace=refuse))
    monkeypatch.setattr(torsion, "replace", lambda *_, **__: pytest.fail("the molecule was turned"))
    with pytest.raises(MemoryError, match="refused"):
        rotate_to_dihedral(*inputs)


@pytest.mark.parametrize(
    ("atom", "position", "message"),
    [
        (0, [-1.8, 0.0, 0.0], "atom 0 lies on the rotation axis"),
        (3, [4.5, 1e-9, 0.0], "atom 3 lies on the rotation axis"),
        (2, [1e-9, 0.0, 0.0], "atoms 1 and 2 are too close"),
    ],
)
def test_an_undefined_dihedral_is_rejected(monkeypatch, atom, position, message):
    monkeypatch.setattr(torsion, "replace", lambda *_, **__: pytest.fail("the molecule was turned"))
    positions = np.array(_peroxide(0.4)[0].positions_bohr)
    positions[atom] = position
    system = MolecularSystem.from_positions(["H", "O", "O", "H"], positions)
    with pytest.raises(ValueError, match=message):
        rotate_to_dihedral(system, (0, 1, 2, 3), [3], 1.0)
