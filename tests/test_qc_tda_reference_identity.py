"""Check which functional a tracking reference of an RI-TDA gradient comes from."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mlx_atomistic.qc.basis import load_basis
from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.mol_grids import build_molecular_grid
from mlx_atomistic.qc.mol_ks import RKSConfig, RKSResult, run_rks
from mlx_atomistic.qc.mol_tda_grad import TDAForceTerm, run_ri_tda_gradient
from mlx_atomistic.qc.mol_tddft import TDDFTResult, run_ri_tda
from mlx_atomistic.qc.mol_xc import FunctionalSpec, resolve_functional
from mlx_atomistic.qc.molecule import MolecularSystem

_SYMBOLS = ["O", "H", "H"]
_START = np.array([[0.0, 0.0, 0.0], [0.0, 1.43, 1.108], [0.0, -1.43, 1.108]])
_NEXT = _START + np.array([[0.0, 0.0, 0.01], [0.0, 0.02, 0.0], [0.01, 0.0, 0.0]])
_PBE0 = resolve_functional("pbe0")
# The same name with other coefficients, and the same coefficients under another name.
_CHANGED = replace(_PBE0, hf_exchange_alpha=0.5, pbe_x_weight=0.5)
_RENAMED = replace(_PBE0, name="my-hybrid")


def _solve(functional: FunctionalSpec) -> tuple[RKSResult, TDDFTResult]:
    """Solve three singlets at the first geometry on a grid that the gradient does not use."""

    system = MolecularSystem.from_positions(_SYMBOLS, _START, unit="bohr")
    basis = load_basis(system, "sto-3g")
    ints = build_ri_integrals(system, basis, eri_backend="cpu")
    grid = build_molecular_grid(system, level="coarse", n_radial=25, angular_degree=11)
    rks = run_rks(ints, basis, grid, functional=functional, config=RKSConfig(backend="cpu"))
    tda = run_ri_tda(
        rks, ints, system=system, basis=basis, n_roots=3, backend="cpu", grid_backend="cpu"
    )
    return rks, tda


@pytest.fixture(scope="module")
def solved() -> dict[str, tuple[RKSResult, TDDFTResult]]:
    return {
        "same": _solve(_PBE0),
        "changed": _solve(_CHANGED),
        "renamed": _solve(_RENAMED),
    }


def _term(rks: RKSResult, amplitudes: TDDFTResult | np.ndarray, **options) -> TDAForceTerm:
    return TDAForceTerm(
        _SYMBOLS,
        "sto-3g",
        functional="pbe0",
        n_roots=3,
        grid_level="coarse",
        unit="bohr",
        backend="cpu",
        grid_backend="cpu",
        track_state=True,
        initial_reference_amplitudes=amplitudes,
        initial_reference_rks=rks,
        initial_reference_positions=_START,
        **options,
    )


def _gradient(reference: TDDFTResult | np.ndarray, **options):
    system = MolecularSystem.from_positions(_SYMBOLS, _START, unit="bohr")
    return run_ri_tda_gradient(
        system,
        "sto-3g",
        functional="pbe0",
        grid_level="coarse",
        n_roots=3,
        backend="cpu",
        grid_backend="cpu",
        reference_amplitudes=reference,
        **options,
    )


def test_reference_with_other_parameters_is_refused_despite_its_name(solved) -> None:
    """Verify the direct gradient and both reference results of the force term."""

    rks, tda = solved["changed"]
    assert tda.functional == rks.functional == "pbe0"
    with pytest.raises(ValueError, match="^reference_amplitudes .* with other parameters"):
        _gradient(tda)
    with pytest.raises(ValueError, match="^initial_reference_amplitudes .* other parameters"):
        _term(rks, tda)
    # Bare amplitudes carry no method, but the SCF that defines their orbitals does.
    with pytest.raises(ValueError, match="^initial_reference_rks .* with other parameters"):
        _term(rks, tda.amplitudes)


@pytest.mark.parametrize(("part", "text"), [("scf_model", "SCF"), ("response_model", "response")])
def test_either_calculation_behind_a_reference_can_refuse_it(solved, part: str, text: str) -> None:
    """Verify a response override and a range parameter that only one record contains."""

    _, tda = solved["same"]
    model = getattr(tda, part)
    other = replace(model, functional=replace(model.functional, range_sep_omega_bohr_inv=0.4))
    with pytest.raises(ValueError, match=f"its {text}.* with other parameters"):
        _gradient(replace(tda, **{part: other}))


def test_same_functional_under_another_name_tracks_the_same_state(solved) -> None:
    """Verify another geometry and another grid, which must both stay allowed."""

    rks, _ = solved["same"]
    energies = []
    for rks, tda in (solved["same"], solved["renamed"]):
        for amplitudes in (tda, tda.amplitudes):
            term = _term(rks, amplitudes, state_index=2)
            energies.append(float(term.energy_forces(_NEXT)[0]))
            assert term.last_result.state_index == 2
            assert float(term.last_tracking.assigned_overlaps[1]) > 0.99
            # The next step reads the state of this one.
            term.energy_forces(_START)
            assert term.last_result.state_index == 2
    assert rks.ks_model.grid_fingerprint != term.reference_rks.ks_model.grid_fingerprint
    np.testing.assert_allclose(energies, energies[0], rtol=0.0, atol=1e-6)


def test_results_without_a_record_are_compared_by_name(solved) -> None:
    """Verify results stored before models were recorded, bare arrays and an edited name."""

    def without_record(rks: RKSResult, tda: TDDFTResult) -> tuple[RKSResult, TDDFTResult]:
        return replace(rks, ks_model=None), replace(tda, scf_model=None, response_model=None)

    rks, tda = without_record(*solved["same"])
    assert _term(rks, tda).reference_rks is rks
    rks_renamed, tda_renamed = without_record(*solved["renamed"])
    with pytest.raises(ValueError, match=r"initial_reference_amplitudes\.functional"):
        _term(rks, tda_renamed)
    with pytest.raises(ValueError, match=r"initial_reference_rks\.functional"):
        _term(rks_renamed, tda)

    # The record of the SCF does not replace the missing one of the response kernel.
    scf_only = replace(solved["renamed"][1], response_model=None)
    with pytest.raises(ValueError, match=r"^reference_amplitudes\.functional"):
        _gradient(scf_only)
    assert _gradient(replace(solved["same"][1], response_model=None)).state_index == 1
    # The parameters of the kernel decide if only the SCF is unknown.
    assert _gradient(replace(solved["renamed"][1], scf_model=None)).state_index == 1
    with pytest.raises(ValueError, match="its response kernel .* other parameters"):
        _gradient(replace(solved["changed"][1], scf_model=None))

    # A name that contradicts the record is refused, even if it is the requested one.
    rks, tda = solved["renamed"]
    with pytest.raises(ValueError, match=r"reference_amplitudes\.functional .*response_model"):
        _gradient(replace(tda, functional="pbe0"))
    with pytest.raises(ValueError, match=r"initial_reference_rks\.functional"):
        _term(replace(rks, functional="pbe0"), tda)


def test_reordered_and_sign_flipped_references_still_select_by_overlap(solved) -> None:
    """Verify that only the functional is checked, not the order or the sign of the roots."""

    _, tda = solved["renamed"]
    order = [1, 0, 2]
    reordered = replace(
        tda,
        amplitudes=-tda.amplitudes[order],
        excitation_energies=tda.excitation_energies[order],
    )
    for reference in (reordered, reordered.amplitudes):
        assert _gradient(reference, state_index=1).state_index == 2
