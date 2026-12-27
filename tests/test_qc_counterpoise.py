"""Counterpoise energies with the basis functions, but not the nuclei, of the other fragment."""

from __future__ import annotations

import importlib
import subprocess
import sys
import tracemalloc
import weakref
from dataclasses import fields, replace
from types import SimpleNamespace

import numpy as np
import pytest

from mlx_atomistic.qc import (
    MolecularSystem,
    RKSConfig,
    build_molecular_grid,
    compute_d3bj_dispersion,
    compute_nuclear_attraction,
    counterpoise,
    load_basis,
    molecule,
    resolve_d3bj_params,
    resolve_functional,
    run_ri_rhf,
    run_ri_rks,
)
from mlx_atomistic.qc._gto_kernels import compute_eri_2c_matrix
from mlx_atomistic.qc._ks_identity import KSModel
from mlx_atomistic.qc._validation import compute_core_hamiltonian_fingerprint
from mlx_atomistic.qc.counterpoise import (
    CounterpoiseGradientResult,
    CounterpoiseTotalGradientResult,
    compute_counterpoise_gradient,
    compute_counterpoise_interaction,
    compute_counterpoise_total_gradient,
)
from mlx_atomistic.qc.grad import _factorize_metric_2c
from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.mol_ks import run_rks
from mlx_atomistic.qc.mol_ks_grad import _RIGradientModel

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


def _water_and_hydrogen_fluoride():
    water = MolecularSystem.from_positions(
        ["O", "H", "H"], [[0.0, 0.0, 0.0], [-1.107, 1.430, 0.0], [-1.107, -1.430, 0.0]]
    )
    return water, MolecularSystem.from_positions(["F", "H"], [[4.1, 0.0, 0.0], [2.367, 0.0, 0.0]])


def _replace_scf(monkeypatch, energies):
    """Replace each SCF by the next energy and return the list of functionals it received."""
    functionals = []

    def solve(*args, functional, **kwargs):
        functionals.append(functional)
        return SimpleNamespace(
            converged=True,
            total_energy=energies[(len(functionals) - 1) % len(energies)],
            ks_model=KSModel(functional),
        )

    monkeypatch.setattr(counterpoise, "run_rks", solve)
    return functionals


def _record_calls(monkeypatch, name):
    """Return a list that collects the arguments and result of each call to ``name``."""
    function, calls = getattr(counterpoise, name), []

    def wrapper(*args, **kwargs):
        calls.append((args, kwargs, function(*args, **kwargs)))
        return calls[-1][-1]

    monkeypatch.setattr(counterpoise, name, wrapper)
    return calls


def test_fragments_share_the_ri_factor_and_keep_only_their_own_nuclei(monkeypatch):
    fragments = _helium(), _helium_hydride(4.0)
    dimer = _joined(*fragments)
    grid = build_molecular_grid(dimer, level="coarse", n_radial=12, angular_degree=7)
    builds = _record_calls(monkeypatch, "build_ri_integrals")
    solves = _record_calls(monkeypatch, "run_rks")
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
        changed = {
            f.name for f in fields(part) if getattr(part, f.name) is not getattr(whole, f.name)
        }
        assert changed == {
            "nuclear",
            "nuclear_repulsion_energy",
            "n_electrons",
            "geometry_fingerprint",
            "geometry_basis_fingerprint",
            "core_hamiltonian_fingerprint",
            "_vacuum_core_fingerprint",
        }
        assert part.geometry_fingerprint is None and part.geometry_basis_fingerprint is None
        assert part._vacuum_core_fingerprint is None and not part.nuclear.flags.writeable
        assert part.core_hamiltonian_fingerprint == compute_core_hamiltonian_fingerprint(
            part.overlap, part.kinetic, part.nuclear
        )
    attraction = compute_nuclear_attraction(dimer, load_basis(dimer, "sto-3g"))
    np.testing.assert_allclose(parts[0].nuclear + parts[1].nuclear, attraction, atol=1e-12)
    assert np.abs(parts[0].nuclear - parts[1].nuclear).max() > 0.1
    assert whole.n_electrons == 4 and np.array_equal(whole.nuclear, attraction)

    energies = [solved.total_energy for *_, solved in solves]
    assert [result.dimer_energy, result.fragment_a_energy, result.fragment_b_energy] == energies
    assert result.interaction_energy == energies[0] - energies[1] - energies[2]
    assert result.fragment_atom_counts == (1, 2) and result.fragment_charges == (0, 1)
    assert result.geometry_fingerprint == whole.geometry_fingerprint
    assert (result.basis_name, result.aux_basis_name) == ("sto-3g", _AUX_BASIS)
    assert result.basis_fingerprint == whole.basis_fingerprint
    assert result.ks_model == solves[0][-1].ks_model and result.ks_model.grid is None
    assert not any(isinstance(value, np.ndarray) for value in vars(result).values())


def test_redundant_auxiliary_functions_keep_one_shared_factor_and_the_energies(monkeypatch):
    fragments = _helium(), _helium(6.0)
    dimer = _joined(*fragments)
    grid = build_molecular_grid(dimer, n_radial=2, angular_degree=3)
    aux = load_basis(dimer, _AUX_BASIS)
    repeated = aux.shells[0]
    redundant = replace(aux, shells=(*aux.shells, repeated), n_ao=aux.n_ao + repeated.n_functions)
    solves = _record_calls(monkeypatch, "run_rks")
    expected, result = (
        compute_counterpoise_interaction(
            *fragments, "sto-3g", aux_basis=basis, functional="hf", grid=grid
        )
        for basis in (aux, redundant)
    )

    # Dropping the repeated function leaves a factor that is a view of another array.
    factors = [args[0].b_tensor for args, _, _ in solves[3:]]
    assert factors[0].base is not None and factors[0].shape[0] == aux.n_ao
    assert all(factor is factors[0] for factor in factors)
    for name in ("dimer_energy", "fragment_a_energy", "fragment_b_energy"):
        assert getattr(result, name) == pytest.approx(getattr(expected, name), abs=1e-9)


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
    ("name", "between", "within"),
    [
        ("b3lyp", -0.00100950533704, 2.74093331e-6),
        ("pbe", -0.00063414832452, 1.71384461e-6),
        ("blyp", -0.00125753786969, 3.43491522e-6),
        ("pbe0", -0.00050861671902, 1.32041866e-6),
    ],
)
def test_dispersion_includes_the_changes_within_each_fragment(monkeypatch, name, between, within):
    # A scalar evaluation outside the package, with the same C6 table, gives the energy of the
    # pairs between the molecules and the change of the pairs within them. Leaving out the
    # second part is wrong by more than 1e-6 hartree here.
    fragments = _water_and_hydrogen_fluoride()
    grid, exchanged_grid = (
        build_molecular_grid(_joined(*pair), n_radial=2, angular_degree=3)
        for pair in (fragments, fragments[::-1])
    )
    builds = _record_calls(monkeypatch, "build_ri_integrals")
    functionals = _replace_scf(monkeypatch, [-176.0, -76.0, -99.75])
    # The name of a functional is free. Its weights select the damping.
    spec = replace(resolve_functional(name), name="unnamed")
    result = compute_counterpoise_interaction(
        *fragments, "sto-3g", functional=spec, grid=grid, dispersion="d3bj"
    )
    assert len(builds) == 1 and functionals == [spec] * 3
    assert result.interaction_energy == -0.25
    dispersion = result.dispersion_interaction_energy
    assert dispersion == pytest.approx(between + within, rel=0, abs=1e-11)
    assert abs(dispersion - between) > 1e-6
    assert result.dispersion_corrected_interaction_energy == -0.25 + dispersion
    assert result.dispersion_params == resolve_d3bj_params(name)
    assert result.dispersion_c6_table_sha256 == (
        "ddda8742dfce2e129cc92d3a912428a2d35bcc491786092ee7f693714d8cfd78"
    )

    monkeypatch.setattr(counterpoise, "build_ri_integrals", lambda *_, **__: builds[0][-1])
    monkeypatch.setattr(counterpoise, "_fragment_integrals", lambda *_: None)
    exchanged = compute_counterpoise_interaction(
        *fragments[::-1], "sto-3g", functional=spec, grid=exchanged_grid, dispersion="d3bj"
    )
    assert exchanged.dispersion_interaction_energy == pytest.approx(dispersion, rel=0, abs=1e-16)


def test_dispersion_is_off_by_default_and_never_changes_the_electronic_energies(monkeypatch):
    # Both calls run the actual SCF calculations.
    fragments = _helium(), _helium_hydride(4.0)
    grid = build_molecular_grid(_joined(*fragments), n_radial=12, angular_degree=7)
    inputs = {"basis": "sto-3g", "grid": grid, "config": _COARSE}
    corrected = compute_counterpoise_interaction(*fragments, **inputs, dispersion="d3bj")
    for name in ("compute_d3bj_dispersion", "resolve_d3bj_params"):
        monkeypatch.setattr(counterpoise, name, lambda *_, **__: pytest.fail("D3 was used"))
    requests = []
    monkeypatch.setattr(
        counterpoise,
        "_admission",
        SimpleNamespace(admit=lambda *, additional_bytes: requests.append(additional_bytes)),
    )
    default = compute_counterpoise_interaction(*fragments, **inputs)
    assert requests == [64 * 3**2]  # Only the dimer, without the tiles of D3.

    assert default.dispersion_interaction_energy is default.dispersion_params is None
    assert default.dispersion_c6_table_sha256 is None
    assert default.dispersion_corrected_interaction_energy is None
    for name in ("dimer_energy", "fragment_a_energy", "fragment_b_energy", "interaction_energy"):
        assert getattr(corrected, name) == pytest.approx(getattr(default, name), rel=0, abs=1e-12)
    assert corrected.ks_model == default.ks_model
    assert corrected.dispersion_interaction_energy < 0.0


def _traced_peak(function):
    tracemalloc.start()
    try:
        function()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_dispersion_forecast_covers_the_dimer_and_the_pair_arrays():
    # 300 atoms fill one whole D3 tile and start a second one. Larger sizes use the count only.
    count, symbols = 300, ["H", "C", "N", "O", "S", "H"] * 50
    for_gradient = {"with_gradient": True}
    positions = np.stack(np.unravel_index(np.arange(count), (7, 7, 7)), axis=1) * 3.0
    system = MolecularSystem.from_positions(symbols, positions)
    forecast = counterpoise._d3bj_workspace_bytes
    evaluation = _traced_peak(lambda: compute_d3bj_dispersion(system, compute_gradient=False))
    assert 4 << 20 < evaluation < forecast(count, 5)
    gradient = _traced_peak(lambda: compute_d3bj_dispersion(system, compute_gradient=True))
    assert evaluation < gradient < forecast(count, 5, **for_gradient)

    construction = _traced_peak(lambda: MolecularSystem.from_positions(symbols, positions))
    pair_bytes = construction / (count * (count - 1) / 2)
    assert 80 < pair_bytes < 128
    for atoms in (1_000, 100_000):
        pairs = pair_bytes * atoms * (atoms - 1) / 2
        assert forecast(atoms, 5) >= counterpoise._dimer_workspace_bytes(atoms) > pairs
    assert forecast(count, 36) - forecast(count, 1) == 8 * count * 5 * 35


@pytest.mark.parametrize(
    "compute",
    [
        compute_counterpoise_interaction,
        compute_counterpoise_gradient,
        compute_counterpoise_total_gradient,
    ],
)
@pytest.mark.parametrize("dispersion", [None, "d3bj"])
def test_memory_refusal_comes_before_the_dimer(monkeypatch, compute, dispersion):
    fragments, requests = _water_and_hydrogen_fluoride(), []

    def refuse(**kwargs):
        requests.append(kwargs)
        raise MemoryError("refused")

    def fail(*_, **__):
        pytest.fail("work was started")

    monkeypatch.setattr(counterpoise, "_admission", SimpleNamespace(admit=refuse))
    monkeypatch.setattr(molecule, "_pairwise_nuclear_repulsion", fail)
    for name in ("compute_d3bj_dispersion", "build_ri_integrals", "compute_eri_3c"):
        monkeypatch.setattr(counterpoise, name, fail)
    with pytest.raises(MemoryError, match="refused"):
        compute(*fragments, "sto-3g", functional="b3lyp", dispersion=dispersion)
    with_gradient = compute is not compute_counterpoise_interaction
    expected = (
        counterpoise._dimer_workspace_bytes(5)
        if dispersion is None
        else counterpoise._d3bj_workspace_bytes(5, 3, with_gradient)
    )
    assert requests == [{"additional_bytes": expected}]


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
        ({"dispersion": "d3"}, "dispersion must be 'd3bj' or None"),
        ({"dispersion": resolve_d3bj_params("b3lyp")}, "dispersion must be 'd3bj' or None"),
        ({"dispersion": "d3bj", "functional": "hf"}, "no D3.BJ. parameters match"),
        ({"dispersion": "d3bj", "functional": "lda"}, "no D3.BJ. parameters match"),
        ({"dispersion": "d3bj", "functional": "cam-b3lyp"}, "range-separated"),
        (
            {
                "dispersion": "d3bj",
                "functional": replace(resolve_functional("b3lyp"), hf_exchange_alpha=0.15),
            },
            "no D3.BJ. parameters match the weights of functional 'b3lyp'",
        ),
        (
            {
                "dispersion": "d3bj",
                "functional": "b3lyp",
                "fragment_b": MolecularSystem.from_positions(["Rb"], [[0, 0, 6]], charge=1),
            },
            "atomic numbers 1..36, got Z=37",
        ),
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


_TIGHT = RKSConfig(backend="cpu", energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)


def _component(fragments, which, functional, *, gradient=False):
    """Solve the dimer (0) or a fragment (1, 2) in the dimer basis and on a new dimer grid."""
    dimer = _joined(*fragments)
    basis = load_basis(dimer, "def2-svp")
    aux = load_basis(dimer, _AUX_BASIS)
    grid = build_molecular_grid(dimer, level="coarse", n_radial=14, angular_degree=9)
    integrals = build_ri_integrals(dimer, basis, aux_basis=aux, eri_backend="cpu")
    parts = (dimer, 0), (fragments[0], 0), (fragments[1], fragments[0].n_atoms)
    nuclei, first_site = parts[which]
    if which:
        integrals = counterpoise._fragment_integrals(integrals, nuclei, basis)
    result = run_rks(integrals, basis, grid, functional=functional, config=_TIGHT)
    assert result.converged
    if not gradient:
        return result.total_energy
    metric = _factorize_metric_2c(compute_eri_2c_matrix(aux), lindep=1e-12)
    ri = _RIGradientModel(basis, aux, integrals.overlap, integrals.b_tensor, metric)
    return counterpoise._component_gradient(dimer, nuclei, first_site, ri, grid, result)


def _displaced(fragments, step):
    """Move the sites of both fragments by ``step``, which has one row for each dimer site."""
    first = fragments[0].n_atoms
    return tuple(
        MolecularSystem.from_positions(
            part.symbols, part.positions_bohr + rows, charge=part.charge, unit="bohr"
        )
        for part, rows in zip(fragments, (step[:first], step[first:]), strict=True)
    )


@pytest.mark.parametrize("functional", ["hf", "b3lyp"])
@pytest.mark.parametrize("which", [0, 1, 2])
def test_component_gradient_moves_real_and_ghost_sites(functional, which):
    # Site 0 belongs to the first fragment, sites 1 and 2 to the second.
    fragments = _helium(), _helium_hydride(2.0)
    gradient = _component(fragments, which, functional, gradient=True)
    np.testing.assert_allclose(gradient.sum(axis=0), 0.0, atol=1e-10)
    for site in (0, 2):
        direction = np.zeros((3, 3))
        direction[site] = [0.36, -0.48, 0.8]
        ahead, behind = (
            _component(_displaced(fragments, h * direction), which, functional)
            for h in (3e-4, -3e-4)
        )
        slope = float(np.sum(gradient * direction))
        assert slope == pytest.approx((ahead - behind) / 6e-4, abs=2e-8)
        # A ghost has no nucleus, but the energy follows its functions.
        assert abs(slope) > 2e-5


def _dimer_grid(fragments):
    dimer = _joined(*fragments)
    return build_molecular_grid(dimer, level="coarse", n_radial=14, angular_degree=9)


def test_interaction_gradient_is_the_derivative_of_the_interaction_energy():
    fragments = _helium(), _helium_hydride(2.0)
    options = {"functional": "b3lyp", "dispersion": "d3bj"}
    result = compute_counterpoise_gradient(
        *fragments, "def2-svp", grid=_dimer_grid(fragments), **options
    )
    # Real and ghost atoms of both fragments move at once and by different amounts.
    direction = np.array([[0.3, -0.2, 0.5], [-0.4, 0.1, 0.2], [0.25, 0.35, -0.6]])
    ahead, behind = (
        compute_counterpoise_interaction(
            *moved, "def2-svp", grid=_dimer_grid(moved), config=_TIGHT, **options
        )
        for moved in (_displaced(fragments, h * direction) for h in (3e-4, -3e-4))
    )
    for gradient, name in (
        (result.interaction_gradient, "interaction_energy"),
        (result.dispersion_interaction_gradient, "dispersion_interaction_energy"),
        (
            result.dispersion_corrected_interaction_gradient,
            "dispersion_corrected_interaction_energy",
        ),
    ):
        slope = (getattr(ahead, name) - getattr(behind, name)) / 6e-4
        assert np.sum(gradient * direction) == pytest.approx(slope, abs=2e-8)
    np.testing.assert_array_equal(result.interaction_forces, -result.interaction_gradient)
    np.testing.assert_array_equal(
        result.dispersion_corrected_interaction_forces,
        -result.interaction_gradient - result.dispersion_interaction_gradient,
    )

    same = compute_counterpoise_interaction(
        *fragments, "def2-svp", grid=_dimer_grid(fragments), config=_TIGHT, **options
    )
    for name in ("dimer_energy", "fragment_a_energy", "fragment_b_energy"):
        assert getattr(result.energies, name) == pytest.approx(getattr(same, name), abs=1e-10)
    for name in ("ks_model", "geometry_fingerprint", "basis_fingerprint", "fragment_charges"):
        assert getattr(result.energies, name) == getattr(same, name)
    assert result.energies.dispersion_interaction_energy == same.dispersion_interaction_energy

    arrays = [getattr(result, f.name) for f in fields(result) if f.name != "energies"]
    arrays += [result.interaction_gradient, result.dispersion_corrected_interaction_forces]
    for array in arrays:
        assert array.shape == (3, 3) and array.dtype == np.float64 and not array.flags.writeable
        np.testing.assert_allclose(array.sum(axis=0), 0.0, atol=1e-10)

    # The same dimer with its fragments in the other order only permutes the rows.
    exchanged = compute_counterpoise_gradient(
        *fragments[::-1], "def2-svp", grid=_dimer_grid(fragments[::-1]), **options
    )
    order = [2, 0, 1]
    np.testing.assert_allclose(
        exchanged.interaction_gradient[order], result.interaction_gradient, atol=1e-9
    )
    np.testing.assert_allclose(
        exchanged.fragment_b_gradient[order], result.fragment_a_gradient, atol=1e-9
    )

    # The interaction weakens with distance. It need not vanish in a finite basis.
    apart = _helium(), _helium_hydride(5.0)
    far = compute_counterpoise_gradient(
        *apart, "def2-svp", grid=_dimer_grid(apart), functional="b3lyp"
    )
    assert far.dispersion_interaction_gradient is None
    assert far.dispersion_corrected_interaction_forces is None
    pull = [abs(found.interaction_gradient[0, 2]) for found in (result, far)]
    assert 0.0 < pull[1] < 0.1 * pull[0]


def test_gradient_builds_ri_once_and_keeps_one_state(monkeypatch):
    from mlx_atomistic.qc import mol_ks_grad

    fragments = _helium(), _helium_hydride(2.0)
    dimer = _joined(*fragments)
    basis, aux = load_basis(dimer, "def2-svp"), load_basis(dimer, _AUX_BASIS)
    grid = _dimer_grid(fragments)
    raw, gammas, states, live = [], [], [], []
    build, density, solve = (
        counterpoise.compute_eri_3c,
        mol_ks_grad._build_rks_2e_densities,
        counterpoise.run_rks,
    )

    def alive(references):
        return sum(reference() is not None for reference in references)

    def build_raw(*args, **kwargs):
        array = build(*args, **kwargs)
        raw.append(weakref.ref(array))
        return array

    def build_density(*args, **kwargs):
        assert alive(gammas) == 0
        gamma_3c, gamma_2c = density(*args, **kwargs)
        gammas.append(weakref.ref(gamma_3c))
        return gamma_3c, gamma_2c

    def solve_state(*args, **kwargs):
        live.append((alive(raw), alive(gammas), alive(states)))
        result = solve(*args, **kwargs)
        states.append(weakref.ref(result))
        return result

    monkeypatch.setattr(counterpoise, "compute_eri_3c", build_raw)
    monkeypatch.setattr(mol_ks_grad, "_build_rks_2e_densities", build_density)
    monkeypatch.setattr(counterpoise, "run_rks", solve_state)
    monkeypatch.setattr(
        counterpoise, "build_ri_integrals", lambda *_, **__: pytest.fail("built RI twice")
    )
    plain = compute_counterpoise_gradient(
        *fragments, basis, aux_basis=aux, functional="pbe0", grid=grid
    )
    # The raw integrals are gone before the first SCF, and each state before the next one.
    assert len(raw) == 1 and len(gammas) == len(states) == 3 and live == [(0, 0, 0)] * 3

    # A repeated function changes nothing but the rank. The projection keeps the raw integrals.
    def repeat(functions):
        first = functions.shells[0]
        return replace(
            functions,
            shells=(*functions.shells, first),
            n_ao=functions.n_ao + first.n_functions,
        )

    for bases, kept in (((basis, repeat(aux)), 1), ((repeat(basis), aux), 0)):
        for record in (raw, gammas, states, live):
            record.clear()
        redundant = compute_counterpoise_gradient(
            *fragments, bases[0], aux_basis=bases[1], functional="pbe0", grid=grid
        )
        assert len(raw) == 1 and live == [(kept, 0, 0)] * 3
        for name in ("dimer_gradient", "fragment_a_gradient", "fragment_b_gradient"):
            np.testing.assert_allclose(
                getattr(redundant, name), getattr(plain, name), rtol=0, atol=2e-8
            )


def test_gradient_refuses_unsupported_input_before_integrals(monkeypatch):
    fragments = _helium(), _helium(4.0)
    with pytest.raises(ValueError, match="n_electrons must be at least 1"):
        MolecularSystem.from_positions(["H"], [[0.0, 0.0, 4.0]], charge=1)
    grid = build_molecular_grid(_joined(*fragments), n_radial=2, angular_degree=3)
    unlabeled = replace(grid, atom_positions_bohr=None, atomic_numbers=None)
    with monkeypatch.context() as patch:
        for name in ("compute_eri_3c", "compute_eri_2c_matrix", "build_ri_integrals"):
            patch.setattr(counterpoise, name, lambda *_, **__: pytest.fail("integrals were built"))
        for changes, message in (
            ({"fragment_b": _helium(4.0, charge=1, spin=1)}, "must be closed-shell"),
            ({"grid": unlabeled}, "grid has no atom_positions_bohr"),
            ({"functional": "cam-b3lyp"}, "range-separated"),
            ({"config": RKSConfig(backend="mlx_fp32")}, "only on the CPU"),
            ({"dispersion": "d3bj", "functional": "lda"}, "no D3.BJ. parameters match"),
        ):
            inputs = {"fragment_a": fragments[0], "fragment_b": fragments[1], "basis": "sto-3g"}
            with pytest.raises(ValueError, match=message):
                compute_counterpoise_gradient(**(inputs | {"functional": "pbe"} | changes))

    # Exact exchange uses no grid, so its derivative does not depend on the labels of one.
    labels = (
        compute_counterpoise_gradient(*fragments, "sto-3g", functional="hf", grid=given)
        for given in (grid, unlabeled)
    )
    assert next(labels) == next(labels)

    # A dimer that does not converge stops the fragments and every derivative.
    solves = _record_calls(monkeypatch, "run_rks")
    monkeypatch.setattr(
        counterpoise, "_component_gradient", lambda *_: pytest.fail("used an unconverged state")
    )
    with pytest.raises(ValueError, match="SCF for the dimer did not converge"):
        compute_counterpoise_gradient(
            *fragments, "sto-3g", functional="hf", config=RKSConfig(max_iterations=1)
        )
    assert len(solves) == 1
    # Only the omitted config is tight.
    assert solves[0][1]["config"].energy_tol == RKSConfig().energy_tol


def test_gradient_result_checks_its_parts():
    fragments = _helium(), _helium(4.0)
    energies = compute_counterpoise_interaction(*fragments, "sto-3g", functional="hf")
    rows = np.arange(6.0).reshape(2, 3)
    result = CounterpoiseGradientResult(energies, rows, 0.5 * rows, 0.25 * rows)
    rows[0, 0] = 9.0
    assert result.dimer_gradient[0, 0] == 0.0 and result == replace(result)
    np.testing.assert_array_equal(result.interaction_gradient, 0.25 * result.dimer_gradient)
    assert result != replace(result, fragment_a_gradient=rows)
    with pytest.raises(ValueError, match="fragment_b_gradient must be a finite"):
        replace(result, fragment_b_gradient=rows[:1])
    with pytest.raises(ValueError, match="have to come together"):
        replace(result, dispersion_interaction_gradient=rows)


def test_energies_do_not_load_the_gradient_modules():
    code = """
import sys
from mlx_atomistic import qc

a, b = (qc.MolecularSystem.from_positions(["He"], [[0, 0, z]]) for z in (0.0, 4.0))
qc.compute_counterpoise_interaction(a, b, "sto-3g", functional="hf")
drivers = {"mlx_atomistic.qc.mol_ks_grad", "mlx_atomistic.qc.grad"}
assert not drivers & set(sys.modules), drivers & set(sys.modules)
qc.compute_counterpoise_gradient(a, b, "sto-3g", functional="hf")
assert drivers <= set(sys.modules)
"""
    done = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr


def _flexible_pair():
    hydrogen = MolecularSystem.from_positions(["H", "H"], [[0, 0, 0], [1.6, 0.2, 0]])
    return hydrogen, _helium_hydride(3.7)


def test_total_gradient_follows_a_five_energy_distortion_and_one_dimer_dispersion():
    fragments = _flexible_pair()
    cfg = replace(_TIGHT, functional="b3lyp", grid_level="coarse")

    def energies(pair):
        # Build fresh grids and integrals on both sides, without either gradient driver.
        shared = compute_counterpoise_interaction(*pair, "sto-3g", config=cfg)
        own = [run_ri_rks(part, "sto-3g", config=cfg, eri_backend="cpu") for part in pair]
        assert all(state.converged for state in own)
        electronic = (
            shared.dimer_energy
            - shared.fragment_a_energy
            - shared.fragment_b_energy
            + own[0].total_energy
            + own[1].total_energy
        )
        d3 = compute_d3bj_dispersion(_joined(*pair), "b3lyp", compute_gradient=False)
        return np.array([shared.interaction_energy, electronic, electronic + d3.energy])

    result = compute_counterpoise_total_gradient(
        *fragments, "sto-3g", config=cfg, dispersion="d3bj"
    )
    # Stretch both bonds. The interaction derivative alone has the wrong sign.
    direction = np.array([[0, 0, 0], [1, 0.125, 0], [0, 0, 0], [0, 0.1, 0.35]])
    h = 1e-4
    ahead, behind = (energies(_displaced(fragments, step * direction)) for step in (h, -h))
    interaction, electronic, total = (ahead - behind) / (2 * h)
    assert interaction < -1e-3 and total > 1e-3
    assert np.sum(result.electronic_gradient * direction) == pytest.approx(
        electronic, rel=0, abs=2e-6
    )
    assert np.sum(result.gradient * direction) == pytest.approx(total, rel=0, abs=2e-6)
    np.testing.assert_allclose(
        [result.interaction.interaction_energy, result.electronic_energy, result.total_energy],
        energies(fragments),
        rtol=0,
        atol=1e-10,
    )
    assert result.interaction.dispersion_interaction_energy is None
    assert result.dispersion == compute_d3bj_dispersion(_joined(*fragments), "b3lyp")
    assert result.dispersion.c6_model == "tabulated"
    interaction_d3 = compute_counterpoise_gradient(
        *fragments, "sto-3g", config=cfg, dispersion="d3bj"
    ).dispersion_interaction_gradient
    assert np.max(np.abs(result.dispersion.gradient - interaction_d3)) > 1e-4
    for array in (result.gradient, result.forces, result.electronic_gradient):
        assert array.shape == (4, 3) and array.dtype == np.float64 and not array.flags.writeable
        np.testing.assert_allclose(array.sum(axis=0), 0, atol=1e-10)
    np.testing.assert_array_equal(result.forces, -result.gradient)


def test_total_gradient_follows_fragment_exchange_and_rigid_motion():
    # HF has no angular grid error, so a rigid rotation preserves the objective.
    fragments = _helium(), _helium_hydride(2.0)
    rotation = np.array([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1.0]])
    moved = [
        MolecularSystem.from_positions(
            f.symbols, f.positions_bohr @ rotation + [1.0, -0.4, 0.3], charge=f.charge
        )
        for f in fragments[::-1]
    ]
    first, second = (
        compute_counterpoise_total_gradient(*pair, "sto-3g", functional="hf")
        for pair in (fragments, moved)
    )
    assert first.dispersion is None and first.total_energy == first.electronic_energy
    np.testing.assert_array_equal(first.gradient, first.electronic_gradient)
    assert first.total_energy == pytest.approx(second.total_energy, abs=1e-10, rel=0)
    np.testing.assert_allclose(
        second.gradient[[2, 0, 1]], first.gradient @ rotation, rtol=0, atol=1e-9
    )
    assert first == replace(first)
    with pytest.raises(ValueError, match="electronic_gradient must be a finite"):
        replace(first, electronic_gradient=np.zeros((1, 3)))
    with pytest.raises(ValueError, match="gradient for every dimer atom"):
        replace(first, dispersion=compute_d3bj_dispersion(fragments[0]))


def test_total_gradient_shares_the_model_and_releases_each_state(monkeypatch):
    from mlx_atomistic.qc import mol_ks_grad

    fragments = _helium(), _helium_hydride(2.0)
    custom = replace(resolve_functional("b3lyp"), name="my-hybrid", hf_exchange_alpha=0.15)
    cfg = replace(_TIGHT, grid_level="coarse", density_floor=1e-13)
    builds, states, factors = [], [], []

    def spy(build):
        def record(basis, aux, **kwargs):
            assert all(ref() is None for ref in factors)
            assert (kwargs["backend"], kwargs["precision"]) == ("cpu", "fp64")
            builds.append((basis.n_ao, aux.name))
            return build(basis, aux, **kwargs)

        return record

    def solve(integrals, basis, grid, **kwargs):
        assert all(ref() is None for ref in states)
        state = run_rks(integrals, basis, grid, **kwargs)
        assert state.ks_model.functional == custom
        assert state.ks_model.density_floor == cfg.density_floor
        assert state.ks_model.grid_level == "coarse"
        assert state.backend_used == state.grid_backend_used == "cpu"
        states.append(weakref.ref(state))
        factors.append(weakref.ref(integrals.b_tensor))
        return state

    monkeypatch.setattr(counterpoise, "compute_eri_3c", spy(counterpoise.compute_eri_3c))
    monkeypatch.setattr(
        mol_ks_grad, "compute_eri_3c_for_grad", spy(mol_ks_grad.compute_eri_3c_for_grad)
    )
    for driver in (counterpoise, mol_ks_grad):
        monkeypatch.setattr(driver, "run_rks", solve)
    result = compute_counterpoise_total_gradient(
        *fragments, "sto-3g", aux_basis=_AUX_BASIS, functional=custom, config=cfg
    )
    assert result.interaction.ks_model.functional == custom
    assert result.interaction.ks_model.grid is None
    assert builds == [(3, _AUX_BASIS), (1, _AUX_BASIS), (2, _AUX_BASIS)]
    assert len(states) == 5 and all(ref() is None for ref in states + factors)


def test_total_gradient_stops_on_a_failed_final_scf_and_only_computes_dimer_d3(monkeypatch):
    from mlx_atomistic.qc import mol_ks_grad

    fragments = _helium(), _helium_hydride(2.0)
    calls = _record_calls(monkeypatch, "compute_d3bj_dispersion")
    counts = []

    def solve(*args, **kwargs):
        cfg = kwargs["config"]
        assert (cfg.energy_tol, cfg.density_tol, cfg.grad_tol) == (1e-12, 1e-10, 1e-10)
        counts.append(args[0].n_ao)
        state = run_rks(*args, **kwargs)
        return replace(state, converged=False) if len(counts) == 2 else state

    monkeypatch.setattr(mol_ks_grad, "run_rks", solve)
    with pytest.raises(ValueError, match="fragment B in its own basis: RI-RKS failed to converge"):
        compute_counterpoise_total_gradient(*fragments, "sto-3g", dispersion="d3bj")
    assert counts == [1, 2]
    assert len(calls) == 1 and calls[0][0][0].n_atoms == 3
    assert calls[0][2].params == resolve_d3bj_params("pbe")


def test_total_gradient_requires_a_shared_recipe(monkeypatch):
    from mlx_atomistic import qc

    assert qc.compute_counterpoise_total_gradient is compute_counterpoise_total_gradient
    assert qc.CounterpoiseTotalGradientResult is CounterpoiseTotalGradientResult
    fragments = _helium(), _helium(3.0)
    dimer = _joined(*fragments)
    monkeypatch.setattr(counterpoise, "_build_shared_ri", lambda *_: pytest.fail("built RI"))
    for options, message in (
        ({"basis": load_basis(dimer, "sto-3g")}, "bundled basis"),
        ({"aux_basis": load_basis(dimer, _AUX_BASIS)}, "bundled basis"),
        ({"basis": _AUX_BASIS, "aux_basis": _AUX_BASIS}, "orbital basis"),
        ({"aux_basis": "sto-3g"}, "auxiliary basis"),
        ({"basis": "def2-tzvpd"}, "default auxiliary basis"),
        ({"functional": "cam-b3lyp"}, "range-separated"),
        ({"config": RKSConfig(backend="mlx_fp32")}, "only on the CPU"),
        ({"config": RKSConfig(grid_backend="mlx_fp32")}, "only on the CPU"),
        (
            {
                "dispersion": "d3bj",
                "functional": replace(resolve_functional("pbe0"), hf_exchange_alpha=0.2),
            },
            "no D3.BJ. parameters match",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            compute_counterpoise_total_gradient(*fragments, **({"basis": "sto-3g"} | options))
    with pytest.raises(TypeError, match="grid"):
        compute_counterpoise_total_gradient(*fragments, "sto-3g", grid=build_molecular_grid(dimer))
