"""The bundled def2-TZVPD basis: its content, its choice of fitting basis and its effect."""

from __future__ import annotations

import gzip
import hashlib
import importlib
import json
from collections import Counter
from importlib.resources import files

import numpy as np
import pytest

from mlx_atomistic import qc

_ELEMENTS = range(1, 37)
_CALCIUM = 20

# SHA-256 digests of the compact JSON text of the bundle. The first covers every other basis set.
_OTHER_BASES_DIGEST = "edeac98cc41520966497a694dd5c7a24259e4142c6ba7a5bd8eac903b0c094fe"
_DEF2_TZVPD_DIGEST = "842135a28ee3394bcdb503d8ee1e48d0eb34d3b0d68c594274c411bac7798f0c"

# Numerical Hartree-Fock energy of the fluoride ion in hartree, from table 5 of arXiv:1810.11651.
_FLUORIDE_LIMIT = -99.459453913


def _atom(z: int) -> qc.MolecularSystem:
    return qc.MolecularSystem.from_positions([z], [[0.0, 0.0, 0.0]], spin=z % 2)


def _rhf_energy(system: qc.MolecularSystem, basis: str) -> float:
    integrals = qc.build_ri_integrals(system, basis, aux_basis="def2-tzvp-jkfit")
    state = qc.run_rhf(integrals, config=qc.RHFConfig(energy_tol=1e-11, grad_tol=1e-8))
    assert state.converged
    return state.total_energy


def test_bundled_basis_data_changes_only_on_purpose():
    resource = files("mlx_atomistic.qc").joinpath("data", "basis_bundle.json.gz")
    bases = json.loads(gzip.decompress(resource.read_bytes()))["bases"]
    diffuse = bases.pop("def2-tzvpd")
    digests = [
        hashlib.sha256(json.dumps(entry, separators=(",", ":")).encode()).hexdigest()
        for entry in (bases, diffuse)
    ]
    assert digests == [_OTHER_BASES_DIGEST, _DEF2_TZVPD_DIGEST]


def test_def2_tzvpd_is_def2_tzvp_plus_the_most_diffuse_shells():
    added_shells = Counter()
    for z in _ELEMENTS:
        atom = _atom(z)
        smaller, larger = (qc.load_basis(atom, name) for name in ("def2-tzvp", "def2-tzvpd"))
        added = list(larger.shells)
        for shell in smaller.shells:
            added.remove(shell)
        assert bool(added) == (z != _CALCIUM)
        for shell in added:
            assert shell.n_primitives == shell.n_contractions == 1
            assert shell.exponents[0] < min(
                other.exponents.min()
                for other in smaller.shells
                if other.angular_momentum == shell.angular_momentum
            )
            added_shells[shell.angular_momentum] += 1

        momenta = [shell.angular_momentum for shell in larger.shells]
        assert momenta == sorted(momenta)
        overlap = qc.compute_overlap(larger)
        np.testing.assert_allclose(np.diag(overlap), 1.0, rtol=0.0, atol=1e-13)
        # The solver only drops orbital combinations with an eigenvalue below 1e-10.
        assert np.linalg.eigvalsh(overlap)[0] > 5e-3
    assert added_shells == {0: 18, 1: 26, 2: 18}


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


def test_def2_tzvpd_never_chooses_a_fitting_basis_for_the_user():
    for role in ("jkfit", "rifit"):
        with pytest.raises(ValueError, match=f"'def2-tzvpd' has no default {role} basis"):
            qc.default_aux_basis("def2-TZVPD", role=role)
    with pytest.raises(ValueError, match="pass aux_basis explicitly"):
        qc.build_ri_integrals(_atom(2), "def2-tzvpd")
    for name in ("def2-tzvpd-jkfit", "def2-tzvpd-ri", "def2-tzvppd"):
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

    for z in _ELEMENTS:
        atom = _atom(z)
        table = [
            qc.BasisShell.from_raw(
                atom_index=0,
                center_bohr=np.zeros(3),
                angular_momentum=momentum,
                exponents=np.array(rows)[:, 0],
                raw_coefficients=np.array(rows)[:, 1:],
            )
            for momentum, *rows in gto.basis.load("def2-tzvpd", elements.ELEMENTS[z])
        ]
        native = sorted(qc.load_basis(atom, "def2-tzvpd").shells, key=order)
        for ours, theirs in zip(native, sorted(table, key=order), strict=True):
            assert ours.angular_momentum == theirs.angular_momentum
            np.testing.assert_array_equal(ours.exponents, theirs.exponents)
            # PySCF rounds one contracted d shell of Mn after twelve decimals.
            rtol = 1e-9 if z == 25 and ours.n_primitives == 4 else 0.0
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
