"""Check that RI-CIS and RI-TDA gradients follow a state whatever orbitals its reference has."""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pytest

from mlx_atomistic.qc._ks_identity import KSModel
from mlx_atomistic.qc.basis import load_basis
from mlx_atomistic.qc.excited import run_ri_cis
from mlx_atomistic.qc.excited_grad import run_ri_cis_gradient
from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.mol_grids import build_molecular_grid
from mlx_atomistic.qc.mol_ks import RKSConfig, run_rks
from mlx_atomistic.qc.mol_tda_grad import TDAForceTerm, run_ri_tda_gradient
from mlx_atomistic.qc.mol_tddft import run_ri_tda
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.rhf import RHFConfig, run_rhf
from mlx_atomistic.qc.state_tracking import StateTrackingError, compute_cross_ao_overlap

_ATOMS = ["O", "H", "H"]
_START = np.array([[0.0, 0.0, 0.0], [0.0, 1.43, 1.108], [0.0, -1.43, 1.108]])
_NEXT = _START + np.array([[0.0, 0.0, 0.01], [0.0, 0.02, 0.0], [0.01, 0.0, 0.0]])
_N_OCC = 5
# Orbital signs decide between these two states, which mix the same two excitations.
_STATE, _PARTNER = 4, 5


def _water(positions: np.ndarray) -> MolecularSystem:
    return MolecularSystem.from_positions(_ATOMS, positions, unit="bohr")


@dataclass(frozen=True)
class _Case:
    """One method with its SCF and six singlets at a geometry."""

    scf_name: str
    system: MolecularSystem
    scf: Any
    roots: Any
    run: Callable[..., Any]

    def gradient(self, reference: Any, scf: Any = None, **options: Any) -> Any:
        """Follow ``state_index`` (default ``_STATE``) on the stored SCF and roots."""

        supplied = {f"{self.scf_name}_result": self.scf}
        supplied["cis_result" if self.scf_name == "rhf" else "tda_result"] = self.roots
        if self.scf_name == "rks":
            options.setdefault("grid_backend", "cpu")
        if scf is not None:
            options[f"reference_{self.scf_name}"] = scf
        return self.run(
            self.system,
            options.pop("basis", "sto-3g"),
            state_index=options.pop("state_index", _STATE),
            backend="cpu",
            reference_amplitudes=reference,
            **{**supplied, **options},
        )


def _solve(
    method: str,
    positions: np.ndarray,
    *,
    basis_name: str = "sto-3g",
    n_frozen: int = 0,
) -> _Case:
    system = _water(positions)
    basis = load_basis(system, basis_name)
    ints = build_ri_integrals(system, basis, eri_backend="cpu")
    if method == "cis":
        rhf = run_rhf(ints, config=RHFConfig(energy_tol=1e-12, density_tol=1e-10))
        roots = run_ri_cis(rhf, ints, n_roots=6, n_frozen=n_frozen, backend="cpu")
        return _Case("rhf", system, rhf, roots, run_ri_cis_gradient)
    grid = build_molecular_grid(system, level="coarse")
    rks = run_rks(ints, basis, grid, functional="pbe0", config=RKSConfig(backend="cpu"))
    roots = run_ri_tda(
        rks,
        ints,
        system=system,
        basis=basis,
        n_roots=6,
        n_frozen=n_frozen,
        backend="cpu",
        grid_backend="cpu",
    )
    return _Case("rks", system, rks, roots, run_ri_tda_gradient)


@pytest.fixture(scope="module", params=["cis", "tda"])
def cases(request) -> tuple[_Case, _Case, _Case]:
    """The same method at the first, next, and rigidly translated geometries."""

    return (
        _solve(request.param, _START),
        _solve(request.param, _NEXT),
        _solve(request.param, _START + 4.0),
    )


def _change_orbitals(case: _Case, order: list[int], signs: np.ndarray) -> tuple[Any, Any]:
    """Return an equally valid SCF result and its roots for reordered and signed orbitals."""

    amplitudes = case.roots.amplitudes * signs[:_N_OCC, None] * signs[_N_OCC:]
    virtual = [k - _N_OCC for k in order[_N_OCC:]]
    return (
        replace(case.scf, mo_coefficients=(case.scf.mo_coefficients * signs)[:, order]),
        replace(case.roots, amplitudes=amplitudes[:, order[:_N_OCC]][:, :, virtual]),
    )


def test_orbital_signs_and_order_of_the_reference_keep_the_state(cases) -> None:
    """Verify an occupied sign, then a virtual sign with reversed orbitals, after a move."""

    start, moved, _ = cases
    keep = list(range(_N_OCC + 2))
    occupied, virtual = (np.where(np.arange(7) == k, -1.0, 1.0) for k in (2, 5))
    for order, signs in ((keep, occupied), ([4, 3, 2, 1, 0, 6, 5], virtual)):
        scf, roots = _change_orbitals(start, order, signs)
        after = moved.gradient(roots.amplitudes, scf, reference_system=start.system)
        assert after.state_index == _STATE
        assert after.tracking_result.assigned_overlaps[_STATE - 1] > 0.99
    # The signs are only a test because they mislead a gradient that does not know the orbitals.
    _, roots = _change_orbitals(start, keep, occupied)
    with pytest.warns(RuntimeWarning, match=f"as reference_{start.scf_name}"):
        assert start.gradient(roots).state_index == _PARTNER


def test_reference_scf_does_not_change_energy_or_gradient(cases) -> None:
    """Verify that the reference orbitals only select the state."""

    start, moved, _ = cases
    # A basis object is centered on the current geometry and must also work for the reference.
    basis = load_basis(moved.system, "sto-3g")
    plain = moved.gradient(None, basis=basis)
    tracked = moved.gradient(start.roots, start.scf, reference_system=start.system, basis=basis)
    assert tracked.total_energy == plain.total_energy
    np.testing.assert_allclose(tracked.gradient, plain.gradient, rtol=0.0, atol=1e-13)


def test_warning_only_if_the_reference_can_have_other_orbitals(cases) -> None:
    """Verify which references need their SCF result and where warnings report."""

    start, moved, _ = cases
    order = [1, 0, 2, 3, 4, 5]
    reordered = replace(
        start.roots,
        amplitudes=-start.roots.amplitudes[order],
        excitation_energies=start.roots.excitation_energies[order],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        start.gradient(start.roots)
        start.gradient(reordered, state_index=1)
        moved.gradient(start.roots, start.scf, reference_system=start.system)
        start.gradient(start.roots.amplitudes)

    text = f"SCF result behind the amplitudes as reference_{start.scf_name}"
    with pytest.warns(RuntimeWarning, match=text) as record:
        moved.gradient(start.roots)
    assert record[0].filename == __file__

    # Same-energy flipped-orbital references emit a deferred warning on the caller line.
    keep = list(range(_N_OCC + 2))
    occupied = np.where(np.arange(7) == 2, -1.0, 1.0)
    _, flipped = _change_orbitals(start, keep, occupied)
    with pytest.warns(RuntimeWarning, match=text) as record:
        start.gradient(flipped)
    assert record[0].filename == __file__

    frame = inspect.currentframe()
    assert frame is not None
    with pytest.warns(RuntimeWarning, match=text) as record:
        before_direct = frame.f_lineno
        if start.scf_name == "rhf":
            direct = run_ri_cis_gradient(
                start.system,
                "sto-3g",
                state_index=_STATE,
                backend="cpu",
                rhf_result=start.scf,
                cis_result=start.roots,
                reference_amplitudes=flipped,
            )
        else:
            direct = run_ri_tda_gradient(
                start.system,
                "sto-3g",
                state_index=_STATE,
                backend="cpu",
                grid_backend="cpu",
                rks_result=start.scf,
                tda_result=start.roots,
                reference_amplitudes=flipped,
            )
        after_direct = frame.f_lineno
    assert direct.state_index == _PARTNER
    assert record[0].filename == __file__
    assert before_direct < record[0].lineno < after_direct

    # Bare amplitudes are trusted next to an SCF result, and warned when the gradient solves one.
    with pytest.warns(RuntimeWarning, match=text) as record:
        before_bare = frame.f_lineno
        if start.scf_name == "rhf":
            run_ri_cis_gradient(
                start.system,
                "sto-3g",
                state_index=_STATE,
                n_roots=6,
                backend="cpu",
                reference_amplitudes=start.roots.amplitudes,
            )
        else:
            run_ri_tda_gradient(
                start.system,
                "sto-3g",
                functional="pbe0",
                grid_level="coarse",
                state_index=_STATE,
                n_roots=6,
                backend="cpu",
                grid_backend="cpu",
                reference_amplitudes=start.roots.amplitudes,
            )
        after_bare = frame.f_lineno
    assert record[0].filename == __file__
    assert before_bare < record[0].lineno < after_bare


def test_reference_that_does_not_fit_is_refused(cases) -> None:
    """Verify wrong geometries, non-orthonormal MOs, wrong SCF results and missing arguments."""

    start, moved, far = cases
    name = f"reference_{start.scf_name}"
    with pytest.raises(ValueError, match=f"{name}.overlap_matrix disagrees with system"):
        moved.gradient(start.roots, start.scf)
    with pytest.raises(ValueError, match="overlap_matrix disagrees with reference_system"):
        moved.gradient(start.roots, start.scf, reference_system=moved.system)
    with pytest.raises(ValueError, match=f"{name}.mo_coefficients are not S-orthonormal"):
        start.gradient(
            start.roots,
            replace(start.scf, mo_coefficients=start.scf.mo_coefficients * 2.0),
        )
    with pytest.raises(ValueError, match=f"{name} orbital basis does not match basis at system"):
        start.gradient(start.roots, replace(start.scf, basis_fingerprint="0" * 64))
    with pytest.raises(ValueError, match=f"ground_energy does not match {name}.total_energy"):
        moved.gradient(start.roots, moved.scf)
    with pytest.raises(ValueError, match=f"{name} must be a converged"):
        start.gradient(start.roots, replace(start.scf, converged=False))
    with pytest.raises(ValueError, match=f"{name} must be an R"):
        start.gradient(start.roots, start.roots)
    with pytest.raises(ValueError, match=f"{name} requires reference_amplitudes"):
        start.gradient(None, start.scf)
    with pytest.raises(ValueError, match=f"reference_system requires {name}"):
        start.gradient(start.roots, reference_system=start.system)
    other = MolecularSystem.from_positions(["H", "O", "H"], _START, unit="bohr")
    with pytest.raises(ValueError, match="must have the atoms, charge and spin"):
        start.gradient(start.roots, start.scf, reference_system=other)

    # A rigid translation preserves overlap_matrix, so the geometry fingerprint must catch it.
    with pytest.raises(ValueError, match=f"{name} was solved at another geometry than reference"):
        start.gradient(start.roots, start.scf, reference_system=far.system)
    with pytest.raises(ValueError, match=f"{name} was solved at another geometry than system"):
        far.gradient(start.roots, start.scf)

    # Orbitals solved at a distant position do not overlap, so no state can be assigned.
    with pytest.raises(StateTrackingError):
        start.gradient(far.roots, far.scf, reference_system=far.system)


def test_reference_scf_must_use_the_functional_of_the_gradient() -> None:
    """Verify bare amplitudes, which carry no functional themselves."""

    case = _solve("tda", _START)
    model = case.scf.ks_model
    other = replace(model, functional=replace(model.functional, hf_exchange_alpha=0.5))
    with pytest.raises(ValueError, match="^reference_rks .* with other parameters"):
        case.gradient(case.roots.amplitudes, replace(case.scf, ks_model=other))


def test_reference_tda_must_match_reference_rks_scf_model() -> None:
    """Verify density_floor and grid mismatches between reference_amplitudes and reference_rks."""

    system = _water(_START)
    basis = load_basis(system, "sto-3g")
    ints = build_ri_integrals(system, basis, eri_backend="cpu")
    grid = build_molecular_grid(system, level="coarse")
    rks_a = run_rks(
        ints,
        basis,
        grid,
        functional="pbe0",
        config=RKSConfig(backend="cpu", density_floor=1e-12),
    )
    rks_b = run_rks(
        ints,
        basis,
        grid,
        functional="pbe0",
        config=RKSConfig(backend="cpu", density_floor=1e-14),
    )
    assert abs(rks_a.total_energy - rks_b.total_energy) < 1e-12
    tda_a = run_ri_tda(
        rks_a,
        ints,
        system=system,
        basis=basis,
        n_roots=4,
        backend="cpu",
        grid_backend="cpu",
    )

    other_grid = build_molecular_grid(system, level="coarse", n_radial=25, angular_degree=11)
    other_grid_model = KSModel.from_inputs(
        rks_a.ks_model.functional,
        rks_a.ks_model.density_floor,
        other_grid,
    ).without_grid()
    tda_other_grid = replace(tda_a, scf_model=other_grid_model)

    for bad_ref, ref_rks, detail in (
        (tda_a, rks_b, "density_floor"),
        (tda_other_grid, rks_a, "another grid"),
    ):
        with pytest.raises(
            ValueError,
            match=f"reference_amplitudes was not solved on reference_rks.*{detail}",
        ):
            run_ri_tda_gradient(
                system,
                "sto-3g",
                functional="pbe0",
                grid_level="coarse",
                state_index=1,
                backend="cpu",
                grid_backend="cpu",
                rks_result=rks_a,
                tda_result=tda_a,
                reference_amplitudes=bad_ref,
                reference_rks=ref_rks,
            )
        with pytest.raises(
            ValueError,
            match=f"initial_reference_amplitudes was not solved on initial_reference_rks.*{detail}",
        ):
            TDAForceTerm(
                _ATOMS,
                "sto-3g",
                functional="pbe0",
                grid_level="coarse",
                n_roots=4,
                unit="bohr",
                backend="cpu",
                grid_backend="cpu",
                track_state=True,
                initial_reference_amplitudes=bad_ref,
                initial_reference_rks=ref_rks,
                initial_reference_positions=_START,
            )

    # Without reference_rks, a differing SCF model warns even at equal ground energy.
    tda_b = run_ri_tda(
        rks_b,
        ints,
        system=system,
        basis=basis,
        n_roots=4,
        backend="cpu",
        grid_backend="cpu",
    )
    same_energy = replace(tda_a, ground_energy=rks_b.total_energy)
    with pytest.warns(RuntimeWarning, match="as reference_rks") as record:
        run_ri_tda_gradient(
            system,
            "sto-3g",
            functional="pbe0",
            grid_level="coarse",
            state_index=1,
            backend="cpu",
            grid_backend="cpu",
            rks_result=rks_b,
            tda_result=tda_b,
            reference_amplitudes=same_energy,
        )
    assert record[0].filename == __file__


@pytest.mark.parametrize("method", ["cis", "tda"])
def test_asymmetric_3d_rotation_translation_with_d_shells_and_frozen_core(method: str) -> None:
    """Verify cross-geometry transport with d shells, asymmetric S_cross, and n_frozen=1."""

    axis = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    axis /= float(np.linalg.norm(axis))
    theta = 0.15
    skew = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    rot = np.eye(3) + np.sin(theta) * skew + (1.0 - np.cos(theta)) * (skew @ skew)
    moved_pos = _START @ rot.T + np.array([0.05, -0.07, 0.04], dtype=np.float64)

    n_frozen = 1
    start = _solve(method, _START, basis_name="6-31g*", n_frozen=n_frozen)
    moved = _solve(method, moved_pos, basis_name="6-31g*", n_frozen=n_frozen)
    basis_start = load_basis(start.system, "6-31g*")
    basis_moved = load_basis(moved.system, "6-31g*")
    assert basis_start.max_l >= 2
    s_cross = compute_cross_ao_overlap(basis_start, basis_moved)
    assert float(np.max(np.abs(s_cross - s_cross.T))) > 0.1

    signs = np.ones(start.scf.n_mo, dtype=np.float64)
    signs[[2, 4, 6, 9]] = -1.0
    flipped_scf = replace(start.scf, mo_coefficients=start.scf.mo_coefficients * signs)
    flipped_amps = start.roots.amplitudes * signs[n_frozen:_N_OCC, None] * signs[_N_OCC:]
    flipped_roots = replace(start.roots, amplitudes=flipped_amps)

    plain = moved.gradient(None, basis="6-31g*", n_frozen=n_frozen)
    tracked = moved.gradient(
        flipped_roots,
        flipped_scf,
        reference_system=start.system,
        basis="6-31g*",
        n_frozen=n_frozen,
    )
    assert tracked.state_index == _STATE
    assert tracked.tracking_result is not None
    assert float(tracked.tracking_result.assigned_overlaps[_STATE - 1]) > 0.98
    assert tracked.total_energy == plain.total_energy
    np.testing.assert_allclose(tracked.gradient, plain.gradient, rtol=0.0, atol=1e-13)
