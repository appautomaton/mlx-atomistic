"""Order of the roots in supplied RI-CIS and RI-TDA results.

``state_index`` counts states by energy, so a reordered result would select another state.
Overlap tracking finds its state by the amplitudes and accepts any order.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pytest

from mlx_atomistic.qc.basis import load_basis
from mlx_atomistic.qc.excited import run_ri_cis
from mlx_atomistic.qc.excited_grad import run_ri_cis_gradient
from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.mol_ks import RKSConfig, run_ri_rks
from mlx_atomistic.qc.mol_tda_grad import run_ri_tda_gradient
from mlx_atomistic.qc.mol_tddft import run_ri_tda
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.rhf import RHFConfig, run_rhf

_TIGHT = {"energy_tol": 1e-12, "density_tol": 1e-10, "grad_tol": 1e-10, "backend": "cpu"}
_PER_ROOT = (
    "excitation_energies",
    "excitation_energies_ev",
    "wavelengths_nm",
    "amplitudes",
    "x_amplitudes",
    "y_amplitudes",
    "transition_dipoles",
    "oscillator_strengths",
    "excited_total_energies",
)


@dataclass(frozen=True)
class _Case:
    roots: Any
    gradient: Callable[..., Any]
    fp32_label: str


def _take(result: Any, *order: int, **changes: Any) -> Any:
    """Return the roots of a result in the given order, with every array of a root together."""

    arrays = {
        name: getattr(result, name)[list(order)]
        for name in _PER_ROOT
        if getattr(result, name, None) is not None
    }
    return replace(result, **arrays, **changes)


def _mix_s2_s3(result: Any, angle: float) -> Any:
    amps = np.array(result.amplitudes)
    second, third = amps[1].copy(), amps[2].copy()
    amps[1] = np.cos(angle) * second + np.sin(angle) * third
    amps[2] = np.cos(angle) * third - np.sin(angle) * second
    same = {"x_amplitudes": amps} if hasattr(result, "x_amplitudes") else {}
    return replace(result, amplitudes=amps, **same)


def _case(method: str, decimals: int, functional: str = "pbe0") -> _Case:
    """Solve four roots of rotated NH3. Rounding its coordinates splits S2 and S3 by 3e-5 Ha."""

    r_xy = 1.012 * np.sin(np.deg2rad(106.7) / 2) * 2 / np.sqrt(3)
    z_h = -np.sqrt(1.012**2 - r_xy**2)
    angles = 2 * np.pi * np.arange(3) / 3
    hydrogens = [[r_xy * np.cos(a), r_xy * np.sin(a), z_h] for a in angles]
    rotation, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))
    coords = np.round([[0.0, 0.0, 0.0], *hydrogens], decimals) @ rotation
    system = MolecularSystem.from_positions(["N", "H", "H", "H"], coords, unit="angstrom")
    basis = load_basis(system, "sto-3g")
    integrals = build_ri_integrals(system, basis)
    if method == "cis":
        rhf = run_rhf(integrals, config=RHFConfig(**_TIGHT))
        roots = run_ri_cis(rhf, integrals, n_roots=4, basis=basis, tol=1e-10, backend="cpu")

        def gradient(result: Any, **options: Any) -> Any:
            return run_ri_cis_gradient(
                system, basis, rhf_result=rhf, integrals=integrals, cis_result=result,
                backend="cpu", **options,
            )

        return _Case(roots, gradient, "metal")

    config = RKSConfig(functional=functional, grid_level="coarse", **_TIGHT)
    rks = run_ri_rks(system, basis, config=config)
    roots = run_ri_tda(rks, integrals, system=system, basis=basis, n_roots=4, tol=1e-10)

    def gradient(result: Any, **options: Any) -> Any:
        return run_ri_tda_gradient(
            system, basis, rks_result=rks, integrals=integrals, tda_result=result,
            backend="cpu", grid_backend="cpu", **options,
        )

    return _Case(roots, gradient, "mlx_fp32")


@pytest.fixture(scope="module", params=("cis", "tda"))
def case(request: pytest.FixtureRequest) -> _Case:
    result = _case(request.param, decimals=4)
    gaps = np.diff(result.roots.excitation_energies)
    assert gaps[0] > 1e-2
    assert 1e-6 < gaps[1] < 1e-3
    return result


@pytest.mark.parametrize(("order", "state"), (((3, 1, 2, 0), 1), ((0, 2, 1, 3), 2)))
def test_state_index_refuses_reordered_roots(
    order: tuple[int, ...], state: int, case: _Case
) -> None:
    """Verify far and close exchanges. Each root is exact, but it is not the requested state."""

    reordered = _take(case.roots, *order)
    with pytest.raises(ValueError, match="energies must not decrease.*reference_amplitudes"):
        case.gradient(reordered, state_index=state)

    # The reference has the opposite sign, which the tracked state takes over.
    tracked = case.gradient(reordered, reference_amplitudes=-case.roots.amplitudes[state - 1])
    exact = case.gradient(case.roots, state_index=state)
    assert tracked.state_index == order.index(state - 1) + 1
    np.testing.assert_allclose(tracked.gradient, exact.gradient, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(
        tracked.state_amplitudes, -exact.state_amplitudes, rtol=0.0, atol=1e-10
    )


def test_tracking_finds_neighbors_by_energy(case: _Case) -> None:
    """Verify the neighbor above a tracked root does not depend on the place in the arrays."""

    lowest, highest = case.roots.amplitudes[0], case.roots.amplitudes[3]
    last = case.gradient(_take(case.roots, 1, 2, 3, 0), reference_amplitudes=lowest)
    assert last.state_index == 4
    exact = case.gradient(case.roots, state_index=1)
    np.testing.assert_allclose(last.gradient, exact.gradient, rtol=0.0, atol=1e-10)

    with pytest.raises(ValueError, match="state 4 is the highest root in the supplied"):
        case.gradient(_take(case.roots, 3, 0, 1, 2), reference_amplitudes=highest)


@pytest.mark.parametrize("is_tracked", (False, True))
def test_wrong_supplied_roots_are_refused_for_both_selections(
    is_tracked: bool, case: _Case
) -> None:
    """Verify energies of the other root, and a close root that is left out."""

    if is_tracked:
        options = {"reference_amplitudes": case.roots.amplitudes[1]}
    else:
        options = {"state_index": 2}
    exchanged = replace(
        _take(case.roots, 0, 2, 1, 3), excitation_energies=case.roots.excitation_energies
    )
    with pytest.raises(ValueError, match="not an accurate eigenpair"):
        case.gradient(exchanged, **options)

    # The mixed S2 is within the FP32 limits, and nothing in the result shows that S3 is close.
    hidden = _take(_mix_s2_s3(case.roots, 3e-4), 0, 1, 3, backend_used=case.fp32_label)
    with pytest.raises(ValueError, match="is missing a root above root 2"):
        case.gradient(hidden, **options)


@pytest.mark.parametrize("method", ("cis", "tda"))
def test_tracking_does_not_hide_a_true_degeneracy(method: str) -> None:
    """Verify an exact pair in any order, and one whose reported energies were pulled apart."""

    exact = _case(method, decimals=14, functional="hf")
    options = {
        "reference_amplitudes": exact.roots.amplitudes[1], "allow_ambiguous_state_match": True,
    }
    reordered = _take(exact.roots, 0, 2, 1, 3)
    with pytest.raises(ValueError, match="is degenerate with state"):
        exact.gradient(reordered, **options)

    energies = np.array(reordered.excitation_energies)
    energies[1] += 5e-6
    with pytest.raises(ValueError, match="roots 3 and 2 are degenerate or their energies"):
        exact.gradient(replace(reordered, excitation_energies=energies), **options)


def test_tracked_fp32_cis_result_is_solved_again_in_any_order() -> None:
    """Verify the float64 rerun of a reordered FP32 result returns the tracked close root."""

    cis = _case("cis", decimals=4)
    exact = cis.gradient(cis.roots, state_index=2)
    supplied = _take(_mix_s2_s3(cis.roots, 2e-4), 3, 2, 1, 0, backend_used=cis.fp32_label)
    res = cis.gradient(supplied, reference_amplitudes=cis.roots.amplitudes[1])
    np.testing.assert_allclose(res.gradient, exact.gradient, rtol=0.0, atol=1e-9)
