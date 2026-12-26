"""Counterpoise energies with the basis functions, but not the nuclei, of the other fragment."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import numpy as np
import pytest

from mlx_atomistic.qc import (
    MolecularSystem,
    RKSConfig,
    build_molecular_grid,
    compute_nuclear_attraction,
    counterpoise,
    load_basis,
    resolve_functional,
    run_ri_rhf,
)
from mlx_atomistic.qc._ks_identity import KSModel
from mlx_atomistic.qc.counterpoise import compute_counterpoise_interaction

_AUX_BASIS = "def2-svp-jkfit"
_COARSE = RKSConfig(functional="b3lyp", grid_level="coarse")


def _helium(z=0.0, *, charge=0, spin=0):
    return MolecularSystem.from_positions(["He"], [[0.0, 0.0, z]], charge=charge, spin=spin)


def _helium_hydride(z):
    return MolecularSystem.from_positions(
        ["He", "H"], [[0.3, 0.0, z], [0.3, 0.4, z + 1.4]], charge=1
    )


def _joined(a, b):
    positions = np.vstack([a.positions_bohr, b.positions_bohr])
    return MolecularSystem.from_positions(
        a.symbols + b.symbols, positions, charge=a.charge + b.charge
    )


def test_fragments_share_the_ri_factor_and_keep_only_their_own_nuclei(monkeypatch):
    fragments = _helium(), _helium_hydride(4.0)
    dimer = _joined(*fragments)
    grid = build_molecular_grid(dimer, level="coarse", n_radial=12, angular_degree=7)
    builds, solves = [], []

    def record(store, function):
        def wrapper(*args, **kwargs):
            store.append((args, kwargs, function(*args, **kwargs)))
            return store[-1][-1]

        return wrapper

    for store, name in ((builds, "build_ri_integrals"), (solves, "run_rks")):
        monkeypatch.setattr(counterpoise, name, record(store, getattr(counterpoise, name)))
    result = compute_counterpoise_interaction(*fragments, "sto-3g", grid=grid, config=_COARSE)

    assert len(builds) == 1 and len(solves) == 3
    whole, *parts = [args[0] for args, _, _ in solves]
    assert whole is builds[0][-1]
    for args, kwargs, solved in solves:
        assert args[0].b_tensor is whole.b_tensor and args[2] is grid
        assert kwargs["config"].backend == solved.backend_used == solved.grid_backend_used == "cpu"
    for part, fragment in zip(parts, fragments, strict=True):
        assert part.n_electrons == fragment.n_electrons == 2
        assert part.nuclear_repulsion_energy == fragment.nuclear_repulsion_energy
        assert part.geometry_fingerprint is None and part.geometry_basis_fingerprint is None
    attraction = compute_nuclear_attraction(dimer, load_basis(dimer, "sto-3g"))
    np.testing.assert_allclose(parts[0].nuclear + parts[1].nuclear, attraction, atol=1e-12)
    assert np.abs(parts[0].nuclear - parts[1].nuclear).max() > 0.1

    energies = [solved.total_energy for *_, solved in solves]
    assert [result.dimer_energy, result.fragment_a_energy, result.fragment_b_energy] == energies
    assert result.interaction_energy == energies[0] - energies[1] - energies[2]
    assert result.fragment_atom_counts == (1, 2) and result.fragment_charges == (0, 1)
    assert result.geometry_fingerprint == whole.geometry_fingerprint
    assert (result.basis_name, result.aux_basis_name) == ("sto-3g", _AUX_BASIS)
    assert result.basis_fingerprint == whole.basis_fingerprint
    assert result.ks_model == solves[0][-1].ks_model and result.ks_model.grid is None
    assert not any(isinstance(value, np.ndarray) for value in vars(result).values())


def test_distant_fragments_keep_their_isolated_energies():
    # Exact exchange alone needs no grid. Density fitting conserves charge only approximately,
    # so its error falls as 1/R**2 in a fragment and as 1/R in the dimer. PySCF shows the same.
    fragments = _helium(), _helium_hydride(1000.0)
    result = compute_counterpoise_interaction(*fragments, "sto-3g", functional="hf", config=_COARSE)
    isolated = [run_ri_rhf(fragment, "sto-3g").total_energy for fragment in fragments]
    assert result.fragment_a_energy == pytest.approx(isolated[0], abs=1e-9)
    assert result.fragment_b_energy == pytest.approx(isolated[1], abs=1e-9)
    assert result.interaction_energy == pytest.approx(0.0, abs=1e-7)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"fragment_a": "He"}, "fragment_a must be a MolecularSystem"),
        ({"fragment_b": _helium(4.0, charge=1, spin=1)}, "fragment_b must be closed-shell"),
        ({"fragment_a": _helium(spin=2)}, "fragment_a must be closed-shell"),
        ({"fragment_b": _helium()}, "Coincident nuclei"),
        ({"functional": "cam-b3lyp"}, "range-separated"),
        ({"config": RKSConfig(backend="ozaki")}, "only on the CPU"),
        ({"config": RKSConfig(backend="mlx_fp32")}, "only on the CPU"),
        ({"config": RKSConfig(grid_backend="mlx_fp32")}, "only on the CPU"),
        ({"basis": load_basis(_helium(), "sto-3g")}, "does not cover all atoms"),
        ({"grid": "coarse"}, "grid must be a MolecularGrid"),
        ({"grid": build_molecular_grid(_helium(), n_radial=2, angular_degree=3)}, "grid was built"),
    ],
)
def test_unsupported_input_is_rejected_before_any_integral(monkeypatch, changes, message):
    monkeypatch.setattr(
        counterpoise, "build_ri_integrals", lambda *_, **__: pytest.fail("integrals were built")
    )
    inputs = {"fragment_a": _helium(), "fragment_b": _helium(4.0), "basis": "sto-3g", **changes}
    with pytest.raises(ValueError, match=message):
        compute_counterpoise_interaction(**inputs)


@pytest.mark.parametrize(
    ("failing", "label"), [(0, "the dimer"), (1, "fragment A"), (2, "fragment B")]
)
def test_an_unconverged_scf_gives_no_interaction_energy(monkeypatch, failing, label):
    calls = []

    def solve(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(
            converged=len(calls) != failing + 1,
            total_energy=-1.0,
            ks_model=KSModel(resolve_functional("hf")),
        )

    monkeypatch.setattr(counterpoise, "run_rks", solve)
    with pytest.raises(ValueError, match=f"SCF for {label} did not converge"):
        compute_counterpoise_interaction(
            _helium(), _helium(4.0), "sto-3g", functional="hf", config=_COARSE
        )
    assert len(calls) == failing + 1


@pytest.mark.reference
def test_water_lithium_ion_matches_pyscf_ghost_atoms(monkeypatch):
    """Compare all three energies with PySCF, which receives only geometry, names and grid."""
    pytest.importorskip("pyscf")
    dft, gto, lib, scf = (
        importlib.import_module(f"pyscf.{name}") for name in ("dft", "gto", "lib", "scf")
    )

    def refuse_file(*args, **kwargs):
        raise AssertionError("PySCF tried to create a temporary file")

    monkeypatch.setattr(scf.hf, "MUTE_CHKFILE", True)
    monkeypatch.setattr(lib, "H5TmpFile", refuse_file)
    monkeypatch.setattr(lib, "NamedTemporaryFile", refuse_file)

    # The fragments differ in size and charge, so exchanging them or their charges shows.
    water = MolecularSystem.from_positions(
        ["O", "H", "H"], [[0.0, 0.0, 0.0], [-1.1, 1.4, 0.2], [-0.9, -1.5, 0.3]]
    )
    lithium = MolecularSystem.from_positions(["Li"], [[3.4, 0.3, -0.5]], charge=1)
    dimer = _joined(water, lithium)
    grid = build_molecular_grid(dimer, level="coarse", n_radial=20, angular_degree=11)

    def solve_reference(ghosts, charge):
        atoms = [
            (f"ghost-{symbol}" if index in ghosts else symbol, position)
            for index, (symbol, position) in enumerate(
                zip(dimer.symbols, dimer.positions_bohr.tolist(), strict=True)
            )
        ]
        molecule = gto.M(atom=atoms, basis="def2-svp", unit="Bohr", charge=charge, verbose=0)
        mean_field = dft.RKS(molecule, xc="b3lyp5").density_fit(auxbasis=_AUX_BASIS)
        mean_field.grids.coords = np.array(grid.coords_bohr)
        mean_field.grids.weights = np.array(grid.weights)
        mean_field.conv_tol, mean_field.conv_tol_grad = 1e-11, 1e-8
        energy = mean_field.kernel()
        assert mean_field.converged
        return energy

    whole = solve_reference((), 1)
    part_a, part_b = solve_reference((3,), 0), solve_reference((0, 1, 2), 1)
    result = compute_counterpoise_interaction(
        water, lithium, "def2-svp", aux_basis=_AUX_BASIS, functional="b3lyp", grid=grid
    )
    # Each total energy is held to 1e-9 hartree, so their difference is held to 3e-9.
    assert result.dimer_energy == pytest.approx(whole, abs=1e-9)
    assert result.fragment_a_energy == pytest.approx(part_a, abs=1e-9)
    assert result.fragment_b_energy == pytest.approx(part_b, abs=1e-9)
    assert result.interaction_energy == pytest.approx(whole - part_a - part_b, abs=3e-9)
