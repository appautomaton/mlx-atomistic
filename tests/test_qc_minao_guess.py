"""Neutral-atom starting guesses: their data, density, exchange route and effect on the state."""

from __future__ import annotations

import gzip
import hashlib
import importlib
import json
import warnings
from dataclasses import replace
from importlib.resources import files

import numpy as np
import pytest
import scipy.linalg

from mlx_atomistic import qc
from mlx_atomistic.qc import _memory, mol_ks, rhf, uhf
from mlx_atomistic.qc import scf_guess as sg
from mlx_atomistic.qc._spherical import cart_to_sph_matrix
from tests.helpers.metal import metal_device

# SHA-256 digest of the compact JSON text, which changes only on purpose.
_DATA_DIGEST = "42113de9f2140b3a86c9fcffbcd637846b4f0f8d99e9ca8e67e3e9d4bc38d58b"
_SOLVERS = {"rhf": qc.run_rhf, "rks": qc.run_rks, "uhf": qc.run_uhf, "uks": qc.run_uks}
_CONFIGS = {"rhf": qc.RHFConfig, "rks": qc.RKSConfig, "uhf": qc.UHFConfig, "uks": qc.UKSConfig}
_MOLECULES = {
    "water": (["O", "H", "H"], [[0, 0, 0.22], [0, 1.43, -0.89], [0, -1.43, -0.89]], 0, 0),
    "hydroxide": (["O", "H"], [[0, 0, 0], [0.3, 0.2, 1.8]], -1, 0),
    "methyl": (["C", "H", "H", "H"], [[0, 0, 0], [2, 0, 0], [-1, 1.8, 0], [-1, -1.8, 0]], 0, 1),
    "water cation": (["O", "H", "H"], [[0, 0, 0.2], [0, 1.5, -0.9], [0, -1.5, -0.9]], 1, 1),
    "mercapto radical": (["S", "H"], [[0, 0, 0], [0, 0, 2.55]], 0, 1),
    "oxygen": (["O", "O"], [[0, 0, 0], [0, 0, 2.28]], 0, 2),
    "stretched fluorine": (["F", "F"], [[0, 0, 0], [0, 0, 3.78]], 0, 0),
    "iron oxide": (["Fe", "O"], [[0.1, 0.2, 0.0], [0.3, 0.9, 3.0]], 0, 4),
    "hydrogen ring": (
        ["H"] * 6,
        [[3 * np.cos(k * np.pi / 3), 3 * np.sin(k * np.pi / 3), 0] for k in range(6)],
        0,
        0,
    ),
}


def _molecule(name: str) -> qc.MolecularSystem:
    symbols, positions, charge, spin = _MOLECULES[name]
    return qc.MolecularSystem.from_positions(
        symbols, positions, unit="bohr", charge=charge, spin=spin
    )


class _Case:
    """Integrals, grid and guess of one molecule, shared by several solves."""

    def __init__(self, molecule: qc.MolecularSystem, basis: str, functional: str = "b3lyp") -> None:
        self.molecule = molecule
        self.basis = qc.load_basis(molecule, basis)
        aux = qc.load_basis(molecule, "def2-svp-jkfit")
        self.integrals = qc.build_ri_integrals(
            molecule, self.basis, aux_basis=aux, eri_backend="cpu"
        )
        self.functional = functional
        self.grid = qc.build_molecular_grid(
            molecule, level="coarse", n_radial=20, angular_degree=11
        )
        omega = qc.resolve_functional(functional).range_sep_omega_bohr_inv
        self.lr = qc.build_ri_b_lr_tensor(self.basis, aux, omega) if omega else None
        self.guess = qc.minao_scf_guess(molecule, self.basis, integrals=self.integrals)

    def solve(self, kind: str, *, config: dict | None = None, **start):
        config = {"backend": "cpu", **(config or {})}
        options = {"spin": self.molecule.spin} if kind[0] == "u" else {}
        if kind[1:] != "ks":
            return _SOLVERS[kind](
                self.integrals, config=_CONFIGS[kind](**config), **options, **start
            )
        return _SOLVERS[kind](
            self.integrals,
            self.basis,
            self.grid,
            config=_CONFIGS[kind](functional=self.functional, **config),
            b_tensor_lr=self.lr,
            **options,
            **start,
        )


def _focks(result) -> tuple[np.ndarray, ...]:
    if hasattr(result, "fock_matrix"):
        return (result.fock_matrix,)
    return result.fock_matrix_alpha, result.fock_matrix_beta


def _dense_start(case: _Case, kind: str):
    density = case.guess.initial_density
    return density if kind[0] == "r" else (0.5 * density, 0.5 * density)


def test_atomic_data_changes_only_on_purpose_and_fills_every_neutral_atom():
    resource = files("mlx_atomistic.qc").joinpath("data", "ano_rcc_occupied.json.gz")
    content = resource.read_bytes()
    text = gzip.decompress(content).decode()
    assert len(content) < 25_000
    assert hashlib.sha256(text.encode()).hexdigest() == _DATA_DIGEST
    assert not any(name in text.lower() for name in ("pyscf", "libcint", "vendors", "results"))
    elements = json.loads(text)["elements"]
    assert list(elements) == [str(z) for z in range(1, 37)]
    for z, shells in elements.items():
        assert sum(count for _, count, _ in shells) == int(z)
        for ang, count, rows in shells:
            assert {len(row) - 1 for row in rows} == {-(-count // (4 * ang + 2))}
    assert not any("ano" in name for name in qc.available_basis_sets())
    notices = files("mlx_atomistic.qc").joinpath("data", "BASIS_NOTICES.txt").read_text()
    assert "ano/ANO-RCC.1.json" in notices


@pytest.mark.parametrize(
    ("name", "basis", "loss"),
    [
        ("water", "def2-tzvp", 0.01),
        ("hydroxide", "def2-tzvpd", 0.001),
        ("iron oxide", "def2-tzvp", 0.01),
        ("iron oxide", "6-31g*", 0.1),
    ],
)
def test_density_holds_the_electrons_of_neutral_atoms(name, basis, loss):
    molecule = _molecule(name)
    orbital = qc.load_basis(molecule, basis)
    guess = qc.minao_scf_guess(molecule, orbital)
    density = guess.initial_density
    electrons = np.sum(density * qc.compute_overlap(orbital))
    neutral = sum(molecule.atomic_numbers)
    # A projection can only lose electrons. A larger basis loses fewer of them.
    assert neutral - loss < electrons <= neutral
    assert np.array_equal(density, density.T)
    assert not density.flags.writeable and not guess.occupied_coefficients[0].flags.writeable
    assert guess.is_atomic and guess.min_projected_weight > 1 - loss
    assert (guess.charge, guess.n_electrons) == (molecule.charge, molecule.n_electrons)


@pytest.mark.parametrize("spherical", [True, False])
def test_density_follows_a_rotated_molecule(spherical):
    molecule = _molecule("iron oxide")
    rotation = scipy.linalg.expm(np.cross(np.eye(3), [0.7, -1.1, 0.4]))
    turned = replace(molecule, positions_bohr=molecule.positions_bohr @ rotation.T)
    invariants = []
    for system in (molecule, turned):
        basis = qc.load_basis(system, "6-31g*", spherical=spherical)
        s = qc.compute_overlap(basis)
        p = qc.minao_scf_guess(system, basis).initial_density
        root = np.linalg.cholesky(s)
        iron = sum(shell.n_functions for shell in basis.shells if shell.atom_index == 0)
        occupations = np.linalg.eigvalsh(root.T @ p @ root)
        invariants.append([*occupations, np.sum((p * s)[:iron])])
    np.testing.assert_allclose(*invariants, rtol=0, atol=1e-10)


def test_cartesian_target_receives_five_d_functions_and_not_six():
    molecule = _molecule("iron oxide")
    atoms, electrons = sg._place_neutral_atoms(molecule)
    assert atoms.spherical and atoms.n_ao == electrons.size == 19
    assert electrons.sum() == pytest.approx(34)
    target = qc.load_basis(molecule, "6-31g*")
    assert not target.spherical
    cartesian = replace(
        atoms,
        spherical=False,
        shells=tuple(replace(shell, spherical=False) for shell in atoms.shells),
        n_ao=20,
    )
    # The d shell of iron follows its three s and two p shells.
    to_spherical = scipy.linalg.block_diag(np.eye(9), cart_to_sph_matrix(2).T, np.eye(5))
    np.testing.assert_allclose(
        sg._cross_ao_overlap(target, atoms),
        qc.compute_cross_ao_overlap(target, cartesian) @ to_spherical,
        rtol=0,
        atol=1e-14,
    )
    with pytest.raises(ValueError, match="same spherical convention"):
        qc.compute_cross_ao_overlap(target, atoms)


def test_refusals_name_the_problem():
    molecule = _molecule("water")
    case = _Case(molecule, "sto-3g")
    rubidium = qc.MolecularSystem.from_positions(["Rb"], [[0, 0, 0]], spin=1)
    shell = replace(case.basis.shells[0], center_bohr=np.zeros(3))
    custom = replace(case.basis, shells=(shell,), n_ao=1, max_l=0)
    with pytest.raises(ValueError, match=r"Z = 1\.\.36, got Z=37"):
        qc.minao_scf_guess(rubidium, custom)
    oxygen = qc.MolecularSystem.from_positions(["O"], [[0, 0, 0]], spin=2)
    with pytest.raises(ValueError, match="1 functions, but the neutral atoms occupy 5"):
        qc.minao_scf_guess(oxygen, custom)
    with pytest.raises(ValueError, match="orbital basis"):
        qc.minao_scf_guess(molecule, qc.load_basis(molecule, "def2-svp-jkfit"))
    moved = replace(molecule, positions_bohr=molecule.positions_bohr + 0.1)
    with pytest.raises(ValueError, match="integrals must match"):
        qc.minao_scf_guess(moved, qc.load_basis(moved, "sto-3g"), integrals=case.integrals)
    with pytest.raises(ValueError, match="full set of orbitals"):
        qc.run_rohf(case.integrals, initial_guess=case.guess)
    with pytest.raises(ValueError, match="no occupied orbitals"):
        case.guess.occupied_overlap(case.solve("rhf"))
    with pytest.raises(ValueError, match="only initial"):
        case.solve("rhf", initial_guess=case.guess, initial_density=case.guess.initial_density)
    with pytest.raises(ValueError, match="cutoff"):
        case.solve("rhf", initial_guess=case.guess, config={"lindep_ao": 1e-6})
    with pytest.raises(ValueError, match="electron count"):
        case.solve("rhf", initial_guess=replace(case.guess, n_electrons=8))
    broken = case.guess.occupied_coefficients[0].copy()
    broken[0, 0] = np.nan
    with pytest.raises(ValueError, match="density factor"):
        case.solve("rks", initial_guess=replace(case.guess, occupied_coefficients=(broken,)))


def test_admission_covers_the_projection_and_the_wider_first_exchange(monkeypatch):
    case = _Case(_molecule("water"), "sto-3g")

    def refuse(*, additional_bytes):
        assert additional_bytes >= sg._cross_overlap_bytes(
            case.basis, sg._place_neutral_atoms(case.molecule)[0]
        )
        raise MemoryError("denied")

    with monkeypatch.context() as patch:
        patch.setattr(sg._admission, "admit", refuse)
        patch.setattr(sg, "_cross_ao_overlap", lambda *_: pytest.fail("overlap built"))
        with pytest.raises(MemoryError, match="denied"):
            qc.minao_scf_guess(case.molecule, case.basis)

    columns = []
    admit = _memory.admit_scf

    def record(*args, exchange_columns, **kwargs):
        columns.append(exchange_columns)
        return admit(*args, exchange_columns=exchange_columns, **kwargs)

    monkeypatch.setattr(_memory, "admit_scf", record)
    for kind in _SOLVERS:
        case.solve(kind, initial_guess=case.guess)
        case.solve(kind)
    # Water has five occupied orbitals, while its neutral atoms occupy seven functions.
    assert columns == [7, 5] * 4


@pytest.mark.parametrize(
    ("kind", "name"), [("rhf", "water"), ("uhf", "methyl"), ("rks", "water"), ("uks", "methyl")]
)
def test_first_exchange_uses_the_low_rank_factor(kind, name, monkeypatch):
    case = _Case(_molecule(name), "6-31g*", "cam-b3lyp")
    # The dense route is the reference for the first Fock matrix.
    dense = case.solve(kind, config={"max_iterations": 1}, initial_density=_dense_start(case, kind))
    module = {"rhf": rhf, "uhf": uhf}.get(kind, mol_ks)
    names = {
        "rhf": ("_build_exchange_half",),
        "rks": ("_build_exchange_half", "_build_lr_exchange_from_mo"),
        "uhf": ("_build_spin_exchange_from_mo",),
        "uks": ("_build_spin_exchange_from_mo", "_build_lr_exchange_from_mo"),
    }[kind]
    widths = {name: [] for name in names}

    def recorder(name):
        build = getattr(module, name)

        def record(factor, c_occ, *args, **kwargs):
            widths[name].append(c_occ.shape[1])
            return build(factor, c_occ, *args, **kwargs)

        return record

    for builder in names:
        monkeypatch.setattr(module, builder, recorder(builder))
    for route in ("_build_exchange_half_from_density", "_build_spin_exchange_from_density"):
        if hasattr(module, route):
            monkeypatch.setattr(module, route, lambda *_: pytest.fail("dense exchange"))
    monkeypatch.setattr(mol_ks, "build_lr_exchange_matrix", lambda *_: pytest.fail("dense LR"))

    first = case.solve(kind, config={"max_iterations": 1}, initial_guess=case.guess)
    for ours, reference in zip(_focks(first), _focks(dense), strict=True):
        np.testing.assert_allclose(ours, reference, rtol=0, atol=1e-11)
    occupied = [first.n_occ] if kind[0] == "r" else [first.n_alpha, first.n_beta]
    atomic = case.guess.occupied_coefficients[0].shape[1]
    assert max(occupied) < atomic < case.basis.n_ao / 2
    for seen in widths.values():
        assert seen == [atomic] * len(occupied)
        seen.clear()
    solved = case.solve(kind, initial_guess=case.guess)
    assert solved.converged
    for seen in widths.values():
        assert seen == [atomic] * len(occupied) + occupied * (solved.iterations - 1)


def test_exchange_blocks_are_planned_for_both_widths(monkeypatch):
    case = _Case(_molecule("methyl"), "sto-3g", "cam-b3lyp")
    planned = []
    plan = rhf.plan_exchange

    def record(config, n_ao, n_aux, occupied, **kwargs):
        planned.append((occupied, kwargs["has_initial_density"]))
        return plan(config, n_ao, n_aux, occupied, **kwargs)

    for module in (rhf, uhf, mol_ks):
        monkeypatch.setattr(module, "plan_exchange", record)
    for kind in ("uhf", "uks"):
        case.solve(kind, initial_guess=case.guess)
        case.solve(kind)
        assert planned == [((5, 4, 8), False), ((5, 4), False)]
        planned.clear()


@pytest.mark.parametrize(
    ("name", "kinds"),
    [
        ("water", ("rhf", "rks", "uhf", "uks")),
        ("hydroxide", ("rhf", "rks")),
        ("stretched fluorine", ("rhf", "rks")),
        ("methyl", ("uhf", "uks")),
        ("water cation", ("uhf", "uks")),
        ("oxygen", ("uhf", "uks")),
    ],
)
def test_converged_state_matches_the_default_start(name, kinds):
    case = _Case(_molecule(name), "def2-svp")
    for kind in kinds:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ours = case.solve(kind, initial_guess=case.guess)
            default = case.solve(kind)
        assert ours.converged and default.converged
        assert ours.total_energy == pytest.approx(default.total_energy, rel=0, abs=1e-8)
        if kind[0] == "u":
            assert ours.s_squared == pytest.approx(default.s_squared, abs=1e-5)


def test_radical_avoids_the_saddle_point_of_the_default_start():
    """The default start of SH converges far above the state that the atoms lead to."""
    case = _Case(_molecule("mercapto radical"), "def2-svp")
    ours, default = case.solve("uhf", initial_guess=case.guess), case.solve("uhf")
    assert ours.converged and default.converged
    assert ours.total_energy < default.total_energy - 0.1
    assert qc.analyze_uhf_stability(ours, case.integrals).is_stable is True
    assert qc.analyze_uhf_stability(default, case.integrals).is_stable is False


def test_atoms_that_look_stationary_are_no_chosen_state():
    """With one function per atom the density of equal atoms commutes with its Fock matrix."""
    case = _Case(_molecule("hydrogen ring"), "sto-3g")
    for kind in _SOLVERS:
        # UHF reaches the closed-shell state of the ring, which is a saddle point from any start.
        config = {"stability": "off"} if kind == "uhf" else None
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ours = case.solve(kind, config=config, initial_guess=case.guess)
            default = case.solve(kind, config=config)
        assert ours.converged
        assert ours.total_energy == pytest.approx(default.total_energy, abs=1e-10)
    # The same density as an explicit start is a state that the caller asked to keep.
    with pytest.warns(RuntimeWarning, match="did not keep the stationary state"):
        case.solve("rks", initial_density=_dense_start(case, "rks"))


def test_uks_recovers_charge_transfer_from_an_atomic_start(monkeypatch):
    """The hole of He and Ne belongs on Ne, which the first SCF misses from either start."""
    molecule = qc.MolecularSystem.from_positions(
        ["He", "Ne"], [[0, 0, 0], [0, 0, 12.0]], unit="bohr", charge=1, spin=1
    )
    basis = qc.load_basis(molecule, "def2-svp")
    integrals = qc.build_ri_integrals(molecule, basis, eri_backend="cpu")
    guess = qc.minao_scf_guess(molecule, basis, integrals=integrals)
    solve = mol_ks._run_uks_scf
    stages = []

    def record(*args, **kwargs):
        assert not kwargs["is_start_chosen"]
        result, moved = solve(*args, **kwargs)
        stages.append((kwargs["initial_guess"], moved))
        return result, moved

    monkeypatch.setattr(mol_ks, "_run_uks_scf", record)
    with pytest.warns(RuntimeWarning, match="reported as not converged") as caught:
        result = qc.run_uks(
            integrals,
            basis,
            qc.build_molecular_grid(molecule, level="coarse"),
            spin=1,
            functional="pbe",
            config=qc.UKSConfig(backend="cpu"),
            initial_guess=guess,
        )
    assert len(caught) == 1
    assert [start for start, _ in stages] == [guess, None, None]
    assert stages[0][1] > 0.5
    assert result.charge_transfer_suspected and not result.converged


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("kind", "name"), [("rhf", "water"), ("uhf", "methyl"), ("rks", "water"), ("uks", "methyl")]
)
def test_metal_fp32_uploads_the_low_rank_factor(kind, name, monkeypatch):
    case = _Case(_molecule(name), "6-31g*", "cam-b3lyp")
    cpu = case.solve(kind)
    first = case.solve(kind, config={"max_iterations": 1}, initial_guess=case.guess)
    builder = {"rhf": rhf._MetalFP32RHFFockBuilder, "uhf": uhf._MetalFP32UHFFockBuilder}.get(
        kind, mol_ks._MetalFP32KSJKBuilder
    )
    upload = builder._upload_f32
    shapes = []

    def record(array):
        shapes.append(array.shape)
        return upload(array)

    monkeypatch.setattr(builder, "_upload_f32", staticmethod(record))
    config = {"backend": "mlx_fp32", "energy_tol": 1e-6, "density_tol": 1e-5, "grad_tol": 1e-5}
    with metal_device(monkeypatch):
        metal_first = case.solve(
            kind, config={**config, "max_iterations": 1}, initial_guess=case.guess
        )
        n_ao, atomic = case.guess.occupied_coefficients[0].shape
        # One upload for each spin and for each of the full and long-range factors.
        per_build = (1 if kind[0] == "r" else 2) * (2 if kind[1:] == "ks" else 1)
        assert shapes == [(n_ao, atomic)] * per_build
        solved = case.solve(kind, config=config, initial_guess=case.guess)
    assert solved.converged and solved.backend_used == "mlx_fp32"
    assert {info.route for info in solved.gemm_info} == {"gpu_fp32"}
    assert (n_ao, n_ao) not in shapes
    for ours, reference in zip(_focks(metal_first), _focks(first), strict=True):
        np.testing.assert_allclose(ours, reference, rtol=0, atol=2e-4)
    assert abs(solved.total_energy - cpu.total_energy) < 1e-4


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("kind", "name"), [("rhf", "water"), ("uhf", "methyl"), ("rks", "water"), ("uks", "methyl")]
)
def test_metal_float64_products_accept_the_low_rank_factor(kind, name, monkeypatch, ozaki_gpu):
    case = _Case(_molecule(name), "6-31g*", "cam-b3lyp")
    first = case.solve(kind, config={"max_iterations": 1}, initial_guess=case.guess)
    for module in (rhf, uhf, mol_ks):
        for route in (
            "_build_exchange_half_from_density_ozaki",
            "_build_spin_exchange_from_density_ozaki",
        ):
            if hasattr(module, route):
                monkeypatch.setattr(module, route, lambda *_, **__: pytest.fail("dense exchange"))
    plan = rhf.plan_exchange
    blocks = []

    def separate_blocks(config, n_ao, n_aux, occupied, **kwargs):
        # Give the wider first factor a block size of its own.
        backend, sizes = plan(config, n_ao, n_aux, occupied, **kwargs)
        return backend, (*(30 for _ in sizes[:-1]), 20)

    def recorder(build):
        def record(*args, p_blk, **kwargs):
            blocks.append((args[1].shape[1], p_blk))
            return build(*args, p_blk=p_blk, **kwargs)

        return record

    for module in (rhf, uhf, mol_ks):
        monkeypatch.setattr(module, "plan_exchange", separate_blocks, raising=False)
        for build in ("_build_exchange_half", "_build_spin_exchange_from_mo_ozaki"):
            if hasattr(module, build):
                monkeypatch.setattr(module, build, recorder(getattr(module, build)))
    config = {"backend": "ozaki", "ozaki_min_dim": 0, "ozaki_min_ops": 0}
    metal = case.solve(kind, config={**config, "max_iterations": 1}, initial_guess=case.guess)
    assert metal.backend_used == "ozaki"
    assert {info.route for info in metal.gemm_info} == {"gpu"}
    for ours, reference in zip(_focks(metal), _focks(first), strict=True):
        np.testing.assert_allclose(ours, reference, rtol=0, atol=1e-10)
    atomic = case.guess.occupied_coefficients[0].shape[1]
    assert set(blocks) == {(atomic, 20)}
    blocks.clear()
    solved = case.solve(kind, config=config, initial_guess=case.guess)
    assert solved.converged
    assert {width == atomic: size for width, size in blocks} == {True: 20, False: 30}
    monkeypatch.undo()
    assert solved.total_energy == pytest.approx(case.solve(kind).total_energy, rel=0, abs=1e-8)


def _reference_modules():
    pytest.importorskip("pyscf")
    return (
        importlib.import_module(f"pyscf.{name}")
        for name in ("gto", "scf", "data.elements", "scf.atom_hf")
    )


@pytest.mark.reference
@pytest.mark.parametrize("basis", ["sto-3g", "6-31g*", "def2-svp", "def2-tzvp"])
@pytest.mark.parametrize(
    "name", ["water", "hydroxide", "water cation", "oxygen", "iron oxide", "stretched fluorine"]
)
def test_density_agrees_with_pyscf(name, basis):
    gto, scf, _, _ = _reference_modules()
    molecule = _molecule(name)
    symbols, positions, charge, spin = _MOLECULES[name]
    ours = qc.load_basis(molecule, basis)
    theirs = gto.M(
        atom=list(zip(symbols, positions, strict=True)),
        basis=basis,
        charge=charge,
        spin=spin,
        unit="Bohr",
        cart=not ours.spherical,
        verbose=0,
    )
    # Equal overlaps show that both programs order and normalize the functions alike.
    overlap = theirs.intor("int1e_ovlp")
    np.testing.assert_allclose(qc.compute_overlap(ours), overlap, rtol=0, atol=1e-12)
    guess = qc.minao_scf_guess(molecule, ours)
    np.testing.assert_allclose(
        guess.initial_density, scf.hf.init_guess_by_minao(theirs), rtol=0, atol=1e-10
    )
    if spin:
        halves, _ = guess._start(2)
        np.testing.assert_allclose(
            halves, scf.uhf.init_guess_by_minao(theirs), rtol=0, atol=1e-10
        )


@pytest.mark.reference
def test_every_atom_has_the_functions_and_occupations_of_pyscf():
    gto, _, elements, atom_hf = _reference_modules()
    for z in range(1, 37):
        atom = qc.MolecularSystem.from_positions([z], [[0, 0, 0]], spin=z % 2)
        basis, electrons = sg._place_neutral_atoms(atom)
        table = {
            shell[0]: np.array(shell[1:])
            for shell in gto.basis.load("ano", elements.ELEMENTS[z])
        }
        expected = []
        for shell in basis.shells:
            momentum, contractions = shell.angular_momentum, shell.n_contractions
            full, partial = atom_hf.frac_occ(elements.ELEMENTS[z], momentum)
            occupations = [2.0] * full + [partial] * (partial > 0)
            assert len(occupations) == contractions
            expected.extend(np.repeat(occupations, 2 * momentum + 1))
            reference = qc.BasisShell.from_raw(
                atom_index=0,
                center_bohr=np.zeros(3),
                angular_momentum=momentum,
                exponents=table[momentum][:, 0],
                raw_coefficients=table[momentum][:, 1 : contractions + 1],
            )
            assert shell == reference
        np.testing.assert_allclose(electrons, expected, rtol=1e-15, atol=0)
