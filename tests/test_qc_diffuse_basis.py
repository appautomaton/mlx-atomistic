"""The bundled def2-TZVPD bases: their content, their choice by the user and their effect."""

from __future__ import annotations

import gzip
import hashlib
import importlib
import json
from collections import Counter
from importlib.resources import files
from itertools import product

import numpy as np
import pytest

from mlx_atomistic import qc

_ELEMENTS = range(1, 37)
_CALCIUM = 20

# SHA-256 digests of the compact JSON text of the bundle. The first covers the older basis sets.
_OTHER_BASES_DIGEST = "edeac98cc41520966497a694dd5c7a24259e4142c6ba7a5bd8eac903b0c094fe"
_DEF2_TZVPD_DIGEST = "842135a28ee3394bcdb503d8ee1e48d0eb34d3b0d68c594274c411bac7798f0c"
_DEF2_TZVPD_RI_DIGEST = "f598adb1eb043471eb42b8c0a61b0e1e12c3ec7274c4f47d4ea0b19a190a186a"

# Numerical Hartree-Fock energy of the fluoride ion in hartree, from table 5 of arXiv:1810.11651.
_FLUORIDE_LIMIT = -99.459453913

# MP2 correlation energy of the hydride ion in hartree, from four-center integrals of PySCF 2.15.1
# on def2-TZVPD orbitals that were fitted with def2-TZVP-JKFIT.
_HYDRIDE_CORRELATION = -0.02205713997622


def _atom(z: int) -> qc.MolecularSystem:
    return qc.MolecularSystem.from_positions([z], [[0.0, 0.0, 0.0]], spin=z % 2)


def _functions(shell: qc.BasisShell) -> tuple[object, ...]:
    """Identify a shell by its functions. One primitive has no free coefficient but its sign."""
    coefficients = shell.coefficients.tobytes() if shell.n_primitives > 1 else None
    return shell.angular_momentum, shell.exponents.tobytes(), coefficients


def _rhf_energy(system: qc.MolecularSystem, basis: str) -> float:
    integrals = qc.build_ri_integrals(system, basis, aux_basis="def2-tzvp-jkfit")
    state = qc.run_rhf(integrals, config=qc.RHFConfig(energy_tol=1e-11, grad_tol=1e-8))
    assert state.converged
    return state.total_energy


def test_bundled_basis_data_changes_only_on_purpose():
    resource = files("mlx_atomistic.qc").joinpath("data", "basis_bundle.json.gz")
    bases = json.loads(gzip.decompress(resource.read_bytes()))["bases"]
    entries = bases, bases.pop("def2-tzvpd"), bases.pop("def2-tzvpd-ri")
    digests = [
        hashlib.sha256(json.dumps(entry, separators=(",", ":")).encode()).hexdigest()
        for entry in entries
    ]
    assert digests == [_OTHER_BASES_DIGEST, _DEF2_TZVPD_DIGEST, _DEF2_TZVPD_RI_DIGEST]


@pytest.mark.parametrize(
    ("smaller_name", "larger_name", "added_by_momentum", "max_l", "smallest_overlap"),
    [
        ("def2-tzvp", "def2-tzvpd", {0: 18, 1: 26, 2: 18}, 3, 5e-3),
        ("def2-tzvp-ri", "def2-tzvpd-ri", {0: 35, 1: 35, 2: 35, 3: 18}, 5, 5e-5),
    ],
)
def test_each_diffuse_basis_adds_only_the_most_diffuse_shells(
    smaller_name, larger_name, added_by_momentum, max_l, smallest_overlap
):
    added_shells = Counter()
    largest_momentum = 0
    for z in _ELEMENTS:
        atom = _atom(z)
        smaller, larger = (qc.load_basis(atom, name) for name in (smaller_name, larger_name))
        added = {_functions(shell): shell for shell in larger.shells}
        assert len(added) == larger.n_shells
        for shell in smaller.shells:
            del added[_functions(shell)]
        assert bool(added) == (z != _CALCIUM)
        for shell in added.values():
            assert shell.n_primitives == shell.n_contractions == 1
            existing = (
                other.exponents.min()
                for other in smaller.shells
                if other.angular_momentum == shell.angular_momentum
            )
            # The fitting set of He has no d shell before this one.
            assert shell.exponents[0] < min(existing, default=np.inf)
            added_shells[shell.angular_momentum] += 1

        momenta = [shell.angular_momentum for shell in larger.shells]
        assert momenta == sorted(momenta)
        largest_momentum = max(largest_momentum, larger.max_l)
        overlap = qc.compute_overlap(larger)
        np.testing.assert_allclose(np.diag(overlap), 1.0, rtol=0.0, atol=1e-13)
        # The solver only drops orbital combinations with an eigenvalue below 1e-10.
        assert np.linalg.eigvalsh(overlap)[0] > smallest_overlap
    assert added_shells == added_by_momentum
    assert largest_momentum == max_l


def test_def2_tzvpd_matches_the_published_exponents_of_water():
    water = qc.MolecularSystem.from_positions(
        ["O", "H", "H"], [[0.0, 0.0, 0.0], [-1.107, 1.430, 0.0], [-1.107, -1.430, 0.0]]
    )
    basis = qc.load_basis(water, "def2-TZVPD")
    assert basis == qc.load_basis(water, "DEF2_tzvpd")
    assert (basis.name, basis.role, basis.spherical) == ("def2-tzvpd", "orbital", True)
    assert basis.n_ao == 40 + 9 + 9

    smallest = {}
    for shell in basis.shells:
        key = shell.atom_index, shell.angular_momentum
        smallest[key] = min(smallest.get(key, np.inf), shell.exponents.min())
    hydrogen = {0: 0.10307241, 1: 0.095774129632}
    oxygen = {0: 0.070288026270, 1: 0.051112745706, 2: 0.14696477366, 3: 1.428}
    assert smallest == {
        (atom, momentum): exponent
        for atom, exponents in enumerate((oxygen, hydrogen, hydrogen))
        for momentum, exponent in exponents.items()
    }


def test_the_matching_correlation_basis_has_two_spellings_and_its_published_exponents():
    hydroxide = qc.MolecularSystem.from_positions(
        ["O", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.82]], charge=-1
    )
    basis = qc.load_basis(hydroxide, "def2-TZVPD-RIFIT")
    assert basis == qc.load_basis(hydroxide, "DEF2_tzvpd_ri")
    assert (basis.name, basis.role, basis.spherical) == ("def2-tzvpd-ri", "rifit", True)
    assert basis.name in qc.available_basis_sets()

    exponents = {
        (shell.atom_index, shell.angular_momentum, exponent)
        for shell in basis.shells
        for exponent in shell.exponents
    }
    published = (0.0980545, 0.213654, 0.150934, 0.309925), (0.170287, 0.194691, 0.416309)
    for atom, diffuse in enumerate(published):
        for momentum, exponent in enumerate(diffuse):
            assert (atom, momentum, exponent) in exponents


def test_def2_tzvpd_never_chooses_a_fitting_basis_for_the_user():
    for role in ("jkfit", "rifit"):
        with pytest.raises(ValueError, match=f"'def2-tzvpd' has no default {role} basis"):
            qc.default_aux_basis("def2-TZVPD", role=role)
    with pytest.raises(ValueError, match="pass aux_basis explicitly"):
        qc.build_ri_integrals(_atom(2), "def2-tzvpd")
    for name in ("def2-tzvpd-jkfit", "def2-tzvppd"):
        with pytest.raises(ValueError, match="unsupported basis"):
            qc.load_basis(_atom(2), name)
    with pytest.raises(ValueError, match="Z=37"):
        qc.load_basis(_atom(37), "def2-tzvpd")


def test_diffuse_functions_bring_the_fluoride_ion_close_to_the_hartree_fock_limit():
    fluoride = qc.MolecularSystem.from_positions(["F"], [[0.0, 0.0, 0.0]], charge=-1)
    error = {
        name: _rhf_energy(fluoride, name) - _FLUORIDE_LIMIT for name in ("def2-tzvp", "def2-tzvpd")
    }
    assert error["def2-tzvp"] == pytest.approx(16.3e-3, abs=1e-4)
    assert error["def2-tzvpd"] == pytest.approx(3.6e-3, abs=1e-4)


def test_the_matching_correlation_basis_recovers_the_unfitted_mp2_energy_of_hydride():
    hydride = qc.MolecularSystem.from_positions(["H"], [[0.0, 0.0, 0.0]], charge=-1)
    results = {
        name: qc.run_ri_mp2(
            hydride,
            "def2-tzvpd",
            aux_basis="def2-tzvp-jkfit",
            aux_basis_mp2=name,
            rhf_config=qc.RHFConfig(energy_tol=1e-11, grad_tol=1e-8),
        )
        for name in (None, "def2-tzvp-jkfit", "def2-tzvp-ri", "def2-tzvpd-ri")
    }
    correlation = {name: result.correlation_energy for name, result in results.items()}
    assert correlation["def2-tzvpd-ri"] == pytest.approx(_HYDRIDE_CORRELATION, abs=6e-6)
    assert correlation["def2-tzvp-ri"] - _HYDRIDE_CORRELATION == pytest.approx(1.81e-3, abs=1e-5)
    # Without a second name, MP2 still reuses the basis of the Hartree-Fock step.
    assert correlation[None] == correlation["def2-tzvp-jkfit"]
    hartree_fock = [result.total_energy - result.correlation_energy for result in results.values()]
    np.testing.assert_allclose(hartree_fock, hartree_fock[0], rtol=0.0, atol=1e-12)


@pytest.mark.reference
def test_def2_tzvpd_agrees_with_an_independent_table_and_energy(monkeypatch):
    pytest.importorskip("pyscf")
    gto, scf, elements = (
        importlib.import_module(f"pyscf.{name}") for name in ("gto", "scf", "data.elements")
    )

    # Keep the reference calculation in memory.
    monkeypatch.setattr(scf.hf, "MUTE_CHKFILE", True)

    def order(shell):
        return shell.angular_momentum, -shell.n_primitives, -shell.exponents[0]

    for name, z in product(("def2-tzvpd", "def2-tzvpd-ri"), _ELEMENTS):
        atom = _atom(z)
        table = [
            qc.BasisShell.from_raw(
                atom_index=0,
                center_bohr=np.zeros(3),
                angular_momentum=momentum,
                exponents=np.array(rows)[:, 0],
                raw_coefficients=np.array(rows)[:, 1:],
            )
            for momentum, *rows in gto.basis.load(name, elements.ELEMENTS[z])
        ]
        native = sorted(qc.load_basis(atom, name).shells, key=order)
        for ours, theirs in zip(native, sorted(table, key=order), strict=True):
            assert ours.angular_momentum == theirs.angular_momentum
            np.testing.assert_array_equal(ours.exponents, theirs.exponents)
            if name == "def2-tzvpd-ri" and ours.n_primitives == 1:
                # This table keeps source coefficients that normalization reduces to a sign.
                np.testing.assert_allclose(
                    ours.coefficients, np.abs(theirs.coefficients), rtol=1e-14, atol=0.0
                )
                continue
            # PySCF rounds one contracted d shell of Mn after twelve decimals.
            rounded = name == "def2-tzvpd" and z == 25 and ours.n_primitives == 4
            rtol = 1e-9 if rounded else 0.0
            np.testing.assert_allclose(ours.coefficients, theirs.coefficients, rtol=rtol, atol=0.0)

    # Hydroxide needs diffuse functions on both elements.
    positions = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.82]]
    hydroxide = qc.MolecularSystem.from_positions(["O", "H"], positions, charge=-1, unit="bohr")
    molecule = gto.M(
        atom=list(zip(["O", "H"], positions, strict=True)),
        basis="def2-tzvpd",
        charge=-1,
        unit="Bohr",
        verbose=0,
    )
    np.testing.assert_allclose(
        np.linalg.eigvalsh(qc.compute_overlap(qc.load_basis(hydroxide, "def2-tzvpd"))),
        np.linalg.eigvalsh(molecule.intor("int1e_ovlp")),
        rtol=0.0,
        atol=1e-12,
    )
    mean_field = scf.RHF(molecule).density_fit(auxbasis="def2-tzvp-jkfit")
    mean_field.conv_tol, mean_field.conv_tol_grad = 1e-11, 1e-8
    reference = mean_field.kernel()
    assert mean_field.converged
    assert _rhf_energy(hydroxide, "def2-tzvpd") == pytest.approx(reference, abs=1e-9)
