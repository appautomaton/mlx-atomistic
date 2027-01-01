"""Scope and provenance of molecular SCF diagnostics, without file output."""

from dataclasses import replace

import pytest

from mlx_atomistic.qc import (
    MolecularSystem,
    RHFConfig,
    RKSConfig,
    ROHFConfig,
    UHFConfig,
    UKSConfig,
    build_molecular_grid,
    build_ri_integrals,
    load_basis,
    run_rhf,
    run_rks,
    run_rohf,
    run_uhf,
    run_uks,
    summarize_scf,
)


@pytest.fixture(scope="module")
def pair():
    system = MolecularSystem.from_positions(["H", "H"], [[0, 0, 0], [0, 0, 4]], unit="bohr")
    basis = load_basis(system, "sto-3g")
    ri = build_ri_integrals(system, basis, eri_backend="cpu")
    return system, basis, ri


def test_convergence_is_separate_from_channel_stability(pair):
    _, _, ri = pair
    state = run_rhf(ri, config=RHFConfig(backend="cpu"))
    plain = summarize_scf(state)
    assert plain.method == "rhf" and plain.converged
    assert plain.stability == "not_checked" and plain.channels == ()
    assert plain.n_alpha == plain.n_beta == 1
    assert plain.total_energy == state.total_energy
    assert plain.max_diis_error == state.max_diis_error
    assert plain.eri_precision == "fp64" and plain.backend_used == "cpu"
    assert plain.basis_fingerprint == ri.basis_fingerprint
    assert plain.core_hamiltonian_fingerprint == ri.core_hamiltonian_fingerprint
    assert summarize_scf(replace(state, eri_precision=None)).eri_precision is None

    tested = summarize_scf(state, check_stability_with=ri)
    assert tested.converged and tested.stability == "unstable"
    assert tested.stability_check == "davidson"
    assert dict(tested.channels) == {
        "rhf_internal_singlet": "no_instability_found",
        "rhf_to_uhf_triplet": "unstable",
    }
    assert summarize_scf(state) == plain
    unchecked = (("rhf_internal_singlet", "not_checked"),)
    assert replace(plain, channels=unchecked).stability == "not_checked"
    partial = unchecked + (("rhf_to_uhf_triplet", "no_instability_found"),)
    assert replace(plain, channels=partial).stability == "inconclusive"
    incomplete = replace(state, converged=False)
    assert not summarize_scf(incomplete).converged
    with pytest.raises(ValueError, match="converged"):
        summarize_scf(incomplete, check_stability_with=ri)
    with pytest.raises(ValueError, match="polarizable"):
        summarize_scf(replace(state, polarizable=True), check_stability_with=ri)


def test_open_shell_screen_and_full_analysis_are_distinct():
    h = MolecularSystem.from_positions(["H"], [[0, 0, 0]], spin=1, unit="bohr")
    ri = build_ri_integrals(h, "sto-3g", eri_backend="cpu")
    rohf = run_rohf(ri, spin=1, config=ROHFConfig(backend="cpu"))
    uhf = run_uhf(ri, spin=1, config=UHFConfig(backend="cpu"))
    assert summarize_scf(rohf).stability_check == "screen"
    assert summarize_scf(uhf).stability_check == "screen"
    for result, method in ((rohf, "rohf"), (uhf, "uhf")):
        report = summarize_scf(result, check_stability_with=ri)
        assert report.method == method
        assert (report.n_alpha, report.n_beta, report.s_squared) == (1, 0, 0.75)
        assert report.stability_check == "davidson"
        assert report.channels == ((method + "_internal", "no_instability_found"),)
        assert report.stability == "no_instability_found"


def test_ks_summary_preserves_model_identity_without_retaining_grid(pair):
    system, basis, ri = pair
    grid = build_molecular_grid(system, level="coarse")
    opts = dict(backend="cpu", grid_level="coarse")
    closed = run_rks(ri, basis, grid, functional="pbe0", config=RKSConfig(**opts))
    unrestricted = run_uks(ri, basis, grid, spin=0, functional="pbe0", config=UKSConfig(**opts))
    for result, method in ((closed, "rks"), (unrestricted, "uks")):
        report = summarize_scf(result)
        assert report.method == method and report.functional == "pbe0"
        assert report.eri_precision == "fp64" and report.grid_backend_used == "cpu"
        assert report.stability == "not_checked"
        assert report.ks_model == result.ks_model and report.ks_model.grid is None
        assert result.ks_model.grid is grid
        with pytest.raises(ValueError, match="not available"):
            summarize_scf(result, check_stability_with=ri)
    with pytest.raises(ValueError, match="ks_model"):
        summarize_scf(replace(closed, functional="pbe"))
    with pytest.raises(TypeError, match="molecular"):
        summarize_scf(None)
