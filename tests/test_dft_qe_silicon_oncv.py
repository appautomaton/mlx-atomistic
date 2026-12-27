"""Check the matched silicon ONCV inputs without running either program."""

from __future__ import annotations

import importlib.util
import itertools
import json
import sys
from hashlib import md5, sha256
from pathlib import Path

import numpy as np
import pytest
from scipy import constants

from mlx_atomistic.benchmarks import dft_silicon_oncv as oncv
from mlx_atomistic.benchmarks._reference_inputs import ReferenceInputIntegrityError
from mlx_atomistic.dft import (
    GammaCenteredGrid,
    LDAExchangeCorrelation,
    NonlocalProjectorData,
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicForceResult,
    PeriodicSCFConfig,
    PeriodicSCFResult,
    PeriodicStressConfig,
    PeriodicStressResult,
    ProductionPBEExchangeCorrelation,
    PseudopotentialData,
    PseudopotentialFormat,
    RadialGrid,
    periodic_analytic_stress,
    periodic_scf_calculation_contract,
    periodic_scf_forces,
    read_upf,
    recommend_fft_grid,
    run_periodic_scf,
)
from mlx_atomistic.dft._periodic_artifact_contracts import _calculation_fingerprint
from mlx_atomistic.dft._pseudopotential_identity import _pseudopotential_fingerprint
from mlx_atomistic.dft.periodic_electrostatics import periodic_ewald_energy, periodic_ewald_stress

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_qe_silicon_reference.py"
SPEC = importlib.util.spec_from_file_location("run_qe_silicon_reference_oncv", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
QE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = QE
SPEC.loader.exec_module(QE)

UPF_NAME = "Si_ONCV_PBE-1.1.upf"
UPF_SHA256 = "d66fa1bb73367f9a2fc34286ecd0876fa1c8c79b25f3b12b30b5b8dc2164148c"

KPOINT_AXIS = (-0.375, -0.125, 0.125, 0.375)
KPOINT_LINES = "\n".join(
    f"        k({index:5d}) = ({x:12.7f}{y:12.7f}{z:12.7f}), wk =   0.0312500"
    for index, (x, y, z) in enumerate(itertools.product(KPOINT_AXIS, repeat=3), start=1)
)

FUNCTIONAL = "     Exchange-correlation= PBE"
SECOND_SITE = "2        Si     tau(   2) = (   0.3535534"

# The layout, lattice rows and atom rows follow a real QE diamond-cell output.
# QE prints the functional twice because the rendered input sets input_dft.
# The first stress row pairs values that QE printed together in Ry/bohr^3 and kbar.
REFERENCE_OUTPUT = f"""
     Program PWSCF v.7.6 starts on  1Jan2026 at  0: 0: 0

     IMPORTANT: XC functional enforced from input :
     Exchange-correlation= PBE
                           (   1   4   3   4   0   0   0)
     Any further DFT definition will be discarded
     Please, verify this is what you really want

     bravais-lattice index     =            0
     lattice parameter (alat)  =       7.2478  a.u.
     unit-cell volume          =     269.2227 (a.u.)^3
     number of atoms/cell      =            2
     number of atomic types    =            1
     number of electrons       =         8.00
     number of Kohn-Sham states=            4
     kinetic-energy cutoff     =      40.0000  Ry
     charge density cutoff     =     160.0000  Ry
     scf convergence threshold =      1.0E-12
     Exchange-correlation= PBE
                           (   1   4   3   4   0   0   0)
     celldm(1)=   7.247845  celldm(2)=   0.000000  celldm(3)=   0.000000
     celldm(4)=   0.000000  celldm(5)=   0.000000  celldm(6)=   0.000000
     crystal axes: (cart. coord. in units of alat)
               a(1) = (   0.000000   0.707107   0.707107 )
               a(2) = (   0.707107   0.000000   0.707107 )
               a(3) = (   0.707107   0.707107   0.000000 )
     reciprocal axes: (cart. coord. in units 2 pi/alat)
               b(1) = ( -0.707107  0.707107  0.707107 )
     MD5 check sum: 8e512d7f7d6072c32a95e3e61f844fc4
     site n.     atom                  positions (alat units)
         1        Si     tau(   1) = (   0.0000000   0.0000000   0.0000000  )
         2        Si     tau(   2) = (   0.3535534   0.3535534   0.3535534  )
     site n.     atom                  positions (cryst. coord.)
         1        Si     tau(   1) = (  0.0000000  0.0000000  0.0000000  )
         2        Si     tau(   2) = (  0.2500000  0.2500000  0.2500000  )
     number of k points=    64
                       cart. coord. in units 2pi/alat
        k(    1) = (  -0.5303301  -0.5303301  -0.5303301), wk =   0.0312500
                       cryst. coord.
{KPOINT_LINES}
     Dense  grid:    11849 G-vectors     FFT dimensions: (  32,  32,  32)
     total energy              =     -14.90000000 Ry
     estimated scf accuracy    <       0.07000000 Ry
     End of self-consistent calculation
!    total energy              =     -15.00000000 Ry
     estimated scf accuracy    <          1.0E-13 Ry
     convergence has been achieved in   9 iterations
     Forces acting on atoms (cartesian axes, Ry/au):
     atom    1 type  1   force =     0.01000000   -0.02000000    0.03000000
     atom    2 type  1   force =    -0.01000000    0.02000000   -0.03000000
     The non-local contrib.  to forces
     atom    1 type  1   force =     0.70000000    0.70000000    0.70000000
     atom    2 type  1   force =     0.70000000    0.70000000    0.70000000
     The SCF correction term to forces
     atom    1 type  1   force =     0.00000001    0.00000001    0.00000001
     atom    2 type  1   force =     0.00000001    0.00000001    0.00000001
     Total force =     0.052915     Total SCF correction =     0.000000
          total   stress  (Ry/bohr**3)                   (kbar)     P=      -88.26
  -0.00132089   0.00010000  -0.00020000         -194.31       14.71      -29.42
   0.00010000   0.00040000   0.00030000           14.71       58.84       44.13
  -0.00020000   0.00030000  -0.00087911          -29.42       44.13     -129.32

     kinetic stress (kbar)   2140.00     10.00     20.00
                               10.00   2140.00     30.00
                               20.00     30.00   2140.00

     JOB DONE.
"""


def _pseudopotential(**changes) -> PseudopotentialData:
    radii = np.linspace(0.0, 6.0, 61)
    values = {
        "element": "Si",
        "format": PseudopotentialFormat.UPF,
        "valence_charge": 4.0,
        "local_grid": RadialGrid(
            radii,
            -4.0 / np.maximum(radii, 1.0),
            integration_weights=np.full_like(radii, 0.1),
        ),
        "nonlocal_projectors": (
            NonlocalProjectorData(angular_momentum=0, values=tuple(radii * np.exp(-radii))),
        ),
        "nonlocal_coupling_matrix": ((1.0,),),
        "metadata": {
            "pseudo_type": "NC",
            "relativistic": "scalar",
            "functional": "PBE",
            "is_ultrasoft": False,
            "is_paw": False,
            "has_so": False,
            "core_correction": False,
        },
    }
    metadata = {**values["metadata"], **changes.pop("metadata", {})}
    return PseudopotentialData(**{**values, **changes, "metadata": metadata})


def _render(case_id: str, monkeypatch) -> str:
    monkeypatch.setattr(QE, "silicon_oncv_upf_path", lambda _path: Path("/pinned") / UPF_NAME)
    return QE.render_silicon_oncv_input(case_id, scratch=Path("/scratch"))


def _rows(text: str, heading: str, count: int) -> np.ndarray:
    lines = text.splitlines()
    start = lines.index(heading) + 1
    rows = [line.removeprefix("Si ").split() for line in lines[start : start + count]]
    return np.asarray(rows, dtype=np.float64)


def test_reference_case_is_the_primitive_diamond_cell():
    case = oncv.silicon_oncv_case("reference")
    cell = case.cell_bohr

    assert case.positions_bohr.shape == (2, 3)
    np.testing.assert_allclose(np.linalg.det(cell), 10.25**3 / 4.0, rtol=1e-14)
    np.testing.assert_allclose(cell @ cell.T, 10.25**2 / 4.0 * (np.ones((3, 3)) + np.eye(3)))
    shifts = np.asarray(list(itertools.product(range(-2, 3), repeat=3))) @ cell
    distances = np.sort(np.linalg.norm(shifts + np.diff(case.positions_bohr, axis=0), axis=1))
    np.testing.assert_allclose(distances[:4], 10.25 * np.sqrt(3.0) / 4.0)
    assert distances[4] > 1.5 * distances[0]


def test_displacement_and_strain_change_only_what_they_name():
    reference, displaced, strained = map(oncv.silicon_oncv_case, oncv.CASE_IDS)

    np.testing.assert_array_equal(displaced.cell_bohr, reference.cell_bohr)
    np.testing.assert_array_equal(
        displaced.positions_bohr - reference.positions_bohr,
        [[0.0, 0.0, 0.0], [0.0625, -0.03125, 0.015625]],
    )
    # A symmetric strain moves every row vector and atom by the same linear map.
    deformation = np.asarray([[515, 1, -2], [1, 511, 2], [-2, 2, 513]]) / 512.0
    for before, after in (
        (reference.cell_bohr, strained.cell_bohr),
        (reference.positions_bohr, strained.positions_bohr),
    ):
        for old, new in zip(before, after, strict=True):
            np.testing.assert_allclose(new, deformation @ old, rtol=0.0, atol=1e-14)
    fractional = np.linalg.solve(strained.cell_bohr.T, strained.positions_bohr.T).T
    np.testing.assert_allclose(fractional, [[0.0] * 3, [0.25] * 3], atol=1e-14)


@pytest.mark.parametrize("case_id", oncv.CASE_IDS)
def test_rendered_input_and_native_system_hold_identical_values(case_id, monkeypatch):
    text = _render(case_id, monkeypatch)
    system = oncv.silicon_oncv_system(oncv.silicon_oncv_case(case_id), _pseudopotential())
    mesh = oncv.silicon_oncv_kpoint_mesh()

    np.testing.assert_array_equal(
        _rows(text, "CELL_PARAMETERS bohr", 3), np.asarray(system.grid.cell.matrix)
    )
    np.testing.assert_array_equal(_rows(text, "ATOMIC_POSITIONS bohr", 2), system.positions)
    kpoints = np.loadtxt(text.split("K_POINTS crystal\n64\n")[1].splitlines())
    np.testing.assert_array_equal(kpoints[:, :3], [point.vector for point in mesh.points])
    np.testing.assert_array_equal(kpoints[:, 3], [point.weight for point in mesh.points])
    assert {point.coordinate_system for point in mesh.points} == {"reduced"}
    grid = set(itertools.product(KPOINT_AXIS, repeat=3))
    assert {tuple(row) for row in kpoints[:, :3]} == grid
    assert kpoints[:, 3].sum() == 1.0

    assert system.electron_count == 8
    assert system.grid.shape == (32, 32, 32)
    for line in (
        "nat = 2,",
        "nbnd = 4,",
        "ecutwfc = 40,",
        "ecutrho = 160,",
        "nr1 = 32, nr2 = 32, nr3 = 32,",
        "nr1s = 32, nr2s = 32, nr3s = 32,",
        "nspin = 1,",
        "occupations = 'fixed',",
        "input_dft = 'PBE',",
        "nosym = .true.,",
        "noinv = .true.,",
        "tstress = .true.,",
        "pseudo_dir = '/pinned',",
    ):
        assert f"  {line}\n" in text
    assert f"Si 28.0855 {UPF_NAME}\n" in text


@pytest.mark.parametrize("case_id", oncv.CASE_IDS)
def test_fft_grid_holds_the_whole_density_sphere(case_id):
    cell = oncv.silicon_oncv_case(case_id).cell_bohr
    radius = 2.0 * np.sqrt(2.0 * oncv.CUTOFF_HARTREE)
    index = np.asarray(list(itertools.product(range(-18, 19), repeat=3)))
    vectors = index @ (2.0 * np.pi * np.linalg.inv(cell).T)
    inside = index[np.linalg.norm(vectors, axis=1) <= radius]

    assert np.all(2 * np.abs(inside).max(axis=0) + 1 <= oncv.FFT_SHAPE)
    assert np.all(np.asarray(recommend_fft_grid(cell, 20.0)) <= oncv.FFT_SHAPE)


def test_output_units_and_signs_match_independent_constants():
    parsed = QE.parse_silicon_oncv_output(REFERENCE_OUTPUT, case_id="reference")
    rydberg = constants.value("Rydberg constant times hc in J")
    hartree = constants.value("Hartree energy")
    bohr = constants.value("Bohr radius")
    printed = np.asarray(
        [
            [-0.00132089, 0.0001, -0.0002],
            [0.0001, 0.0004, 0.0003],
            [-0.0002, 0.0003, -0.00087911],
        ]
    )
    kbar = np.asarray([[-194.31, 14.71, -29.42], [14.71, 58.84, 44.13], [-29.42, 44.13, -129.32]])

    assert (parsed["target_id"], parsed["case_id"]) == (oncv.TARGET_ID, "reference")
    np.testing.assert_allclose(parsed["total_energy_hartree"], -15.0 * rydberg / hartree)
    # The total block is used, although other contributions follow it.
    np.testing.assert_allclose(
        parsed["forces_hartree_per_bohr"],
        np.asarray([[0.01, -0.02, 0.03], [-0.01, 0.02, -0.03]]) * rydberg / hartree,
    )
    np.testing.assert_allclose(
        parsed["stress_gpa"], printed * rydberg / bohr**3 / constants.giga, rtol=1e-6
    )
    np.testing.assert_allclose(parsed["stress_gpa"], kbar / 10.0, rtol=0.0, atol=6e-4)
    np.testing.assert_allclose(np.trace(parsed["stress_gpa"]) / 3.0, -8.826, atol=6e-4)


def test_native_stress_is_minus_the_strain_derivative_for_the_strained_case():
    case = oncv.silicon_oncv_case("strained")
    charges = (4.0, 4.0)
    volume = np.linalg.det(case.cell_bohr)
    fractional = np.asarray(oncv.FRACTIONAL_POSITIONS)

    def energy(strain):
        cell = case.cell_bohr @ (np.eye(3) + strain)
        return periodic_ewald_energy(charges, fractional @ cell, cell)

    step = 1e-4
    expected = np.zeros((3, 3))
    for row, column in itertools.product(range(3), repeat=2):
        strain = np.zeros((3, 3))
        strain[row, column] += step / 2.0
        strain[column, row] += step / 2.0
        expected[row, column] = -(energy(strain) - energy(-strain)) / (2.0 * step * volume)

    stress = periodic_ewald_stress(charges, case.positions_bohr, case.cell_bohr)
    np.testing.assert_allclose(stress, expected, atol=2e-8)
    assert np.abs(stress[np.triu_indices(3, 1)]).min() > 1e-5
    # Point charges scale as 1/length, so the pressure -dE/dV is E/(3V) and negative.
    np.testing.assert_allclose(np.trace(stress) / 3.0, energy(np.zeros((3, 3))) / (3.0 * volume))
    assert np.trace(stress) < 0.0


@pytest.mark.parametrize(
    ("old", "new", "name"),
    [
        ("8e512d7f", "00000000", "pseudopotential"),
        (f"input :\n{FUNCTIONAL}", f"input :\n{FUNCTIONAL}SOL", "functional"),
        (f"1.0E-12\n{FUNCTIONAL}", f"1.0E-12\n{FUNCTIONAL}SOL", "functional"),
        ("threshold =      1.0E-12", "threshold =      1.0E-08", "convergence threshold"),
        ("atoms/cell      =            2", "atoms/cell      =            8", "atom count"),
        ("=         8.00", "=        32.00", "electron count"),
        ("states=            4", "states=            8", "band count"),
        ("40.0000  Ry", "30.0000  Ry", "wavefunction cutoff"),
        ("160.0000  Ry", "320.0000  Ry", "density cutoff"),
        ("(  32,  32,  32)", "(  30,  30,  30)", "FFT grid"),
        ("k points=    64", "k points=    10", "k-point count or occupations"),
        ("k points=    64", "k points=    64  gaussian smearing", "k-point count or occupations"),
        ("k(    1) = (  -0.3750000", "k(    1) = (   0.0000000", "k points"),
        ("k(    2)", "k(    1)", "k points"),
        ("7.247845", "7.732372", "lattice scale"),
        ("a(3) = (   0.707107", "a(3) = (  -0.707107", "cell"),
        ("a(2) =", "a(1) =", "cell"),
        ("tau(   2) = (   0.3535534", "tau(   2) = (   0.3621767", "positions"),
        ("tau(   2) = (   0.3535534", "tau(   1) = (   0.3535534", "positions"),
        (SECOND_SITE, SECOND_SITE.replace("2        Si", "1        Si"), "positions"),
        (SECOND_SITE, SECOND_SITE.replace("Si", "C "), "species"),
        (SECOND_SITE, f"3  C  tau(   3) = ( 0.1 0.1 0.1 )\n{SECOND_SITE}", "species, positions"),
    ],
)
def test_output_from_another_calculation_is_refused(old, new, name):
    assert REFERENCE_OUTPUT.count(old) == 1
    with pytest.raises(ValueError, match=f"does not match ONCV case 'reference': {name}$"):
        QE.parse_silicon_oncv_output(REFERENCE_OUTPUT.replace(old, new), case_id="reference")


def test_cases_cannot_stand_in_for_each_other():
    with pytest.raises(ValueError, match="'displaced': positions$"):
        QE.parse_silicon_oncv_output(REFERENCE_OUTPUT, case_id="displaced")
    with pytest.raises(ValueError, match="'strained': lattice scale, cell, positions$"):
        QE.parse_silicon_oncv_output(REFERENCE_OUTPUT, case_id="strained")
    with pytest.raises(ValueError, match="unknown silicon ONCV case"):
        oncv.silicon_oncv_case("equilibrium")


def test_only_the_complete_total_force_block_is_accepted():
    heading = "     Forces acting on atoms (cartesian axes, Ry/au):\n"
    first = "     atom    1 type  1   force =     0.01000000   -0.02000000    0.03000000\n"
    second = "     atom    2 type  1   force =    -0.01000000    0.02000000   -0.03000000\n"
    total = heading + first + second
    assert REFERENCE_OUTPUT.count(total) == 1
    expected = QE.parse_qe_output(REFERENCE_OUTPUT, atom_count=2)

    spaced = REFERENCE_OUTPUT.replace(total, f"{heading}\n{first}{second}")
    assert QE.parse_qe_output(spaced, atom_count=2) == expected
    # The contributions stay in every output below and must never replace the total.
    for block, message in (
        (heading, "force array is missing"),
        (first + second, "force array is missing"),
        (heading + first, "force atom ordering"),
        (heading + second + first, "force atom ordering"),
        (heading + first + "\n" + second, "force atom ordering"),
        (total + second.replace("atom    2", "atom    3"), "force atom ordering"),
    ):
        with pytest.raises(ValueError, match=message):
            QE.parse_silicon_oncv_output(
                REFERENCE_OUTPUT.replace(total, block), case_id="reference"
            )


def _until(marker: str) -> str:
    assert REFERENCE_OUTPUT.count(marker) == 1
    return REFERENCE_OUTPUT.partition(marker)[0]


# Each text holds every required value, but not from one finished calculation.
@pytest.mark.parametrize(
    ("output", "message"),
    [
        (REFERENCE_OUTPUT + _until("     bravais"), "version appears 2 times"),
        (
            REFERENCE_OUTPUT + _until("     Forces acting").replace("-15.0", "-14.0"),
            "version appears 2 times",
        ),
        ("     JOB DONE.\n" + _until("     JOB DONE."), "completion marker is out of order"),
        (
            _until("     JOB DONE.") + REFERENCE_OUTPUT[len(_until("!    total energy")) :],
            "total energy appears 2 times",
        ),
    ],
    ids=["restarted", "restarted-to-energy", "earlier-job-end", "second-ionic-step"],
)
def test_only_one_finished_single_point_job_is_accepted(output, message):
    with pytest.raises(ValueError, match=message):
        QE.parse_qe_output(output, atom_count=2)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        # QE prints this with scf_must_converge = .false. after the last allowed iteration.
        ("<          1.0E-13 Ry", "<       0.00031000 Ry", "did not converge"),
        ("<          1.0E-13 Ry", "<         -1.0E-13 Ry", "did not converge"),
        ("<          1.0E-13 Ry", "<       -1.0E+999 Ry", "scf accuracy"),
        ("threshold =      1.0E-12", "threshold =     1.0E+999", "convergence threshold"),
        ("achieved in   9 iterations", "achieved in   0 iterations", "did not converge"),
        ("     estimated scf accuracy    <          1.0E-13 Ry\n", "", "scf accuracy"),
        ("<          1.0E-13 Ry", "<              NaN Ry", "scf accuracy"),
        ("     convergence has been achieved in   9 iterations\n", "", "convergence is missing"),
        ("achieved in   9 iterations", "achieved in   * iterations", "convergence is missing"),
        ("has been achieved in   9", "NOT achieved after 100", "did not converge"),
        ("-15.00000000 Ry", "***************** Ry", "total energy"),
        ("-15.00000000 Ry", "NaN Ry", "total energy"),
        ("atoms/cell      =            2", "atoms/cell      =            3", "2 atoms"),
    ],
)
def test_a_damaged_or_unconverged_job_is_refused(old, new, message):
    assert REFERENCE_OUTPUT.count(old) == 1
    with pytest.raises(ValueError, match=message):
        QE.parse_qe_output(REFERENCE_OUTPUT.replace(old, new), atom_count=2)


def test_fortran_exponents_are_read_and_a_zero_threshold_is_refused():
    assert REFERENCE_OUTPUT.count("1.0E-1") == 2
    fortran = REFERENCE_OUTPUT.replace("1.0E-1", "1.0D-1")
    expected = QE.parse_silicon_oncv_output(REFERENCE_OUTPUT, case_id="reference")
    assert QE.parse_silicon_oncv_output(fortran, case_id="reference") == expected
    with pytest.raises(ValueError, match="did not converge"):
        QE.parse_qe_output(REFERENCE_OUTPUT.replace("1.0E-1", "0.0E-1"), atom_count=2)


def test_only_the_complete_total_stress_block_is_accepted():
    head, _, tail = REFERENCE_OUTPUT.partition("P=      -88.26\n")
    rows, contributions = tail.split("\n\n", 1)
    first, second, third = rows.splitlines()
    assert contributions.lstrip().startswith("kinetic stress")
    for damaged in (
        [],
        [first, second],
        [first, second, "", third],
        [first.replace("0.00010000", "0.0001 0000"), second, third],
        [first.replace("-0.00020000", "-0.0002****"), second, third],
        [first.replace("-0.00020000", "        NaN"), second, third],
        ["   9.87654321" + first, second, third],
        [first, second, third, third],
    ):
        text = "\n".join([f"{head}P=      -88.26", *damaged, "", contributions])
        assert text != REFERENCE_OUTPUT
        with pytest.raises(ValueError, match="complete stress tensor is missing"):
            QE.parse_qe_output(text, atom_count=2)


def test_kpoint_weights_are_checked_with_their_vectors():
    lines = KPOINT_LINES.splitlines()
    lines[0] = lines[0].replace("0.0312500", "0.0412500")
    lines[1] = lines[1].replace("0.0312500", "0.0212500")
    unequal = REFERENCE_OUTPUT.replace(KPOINT_LINES, "\n".join(lines))
    # The native weights sum to 1, while QE prints a sum of 2.
    halved = REFERENCE_OUTPUT.replace("0.0312500", "0.0156250")
    for text in (unequal, halved):
        assert text != REFERENCE_OUTPUT
        with pytest.raises(ValueError, match="'reference': k points$"):
            QE.parse_silicon_oncv_output(text, case_id="reference")


@pytest.mark.parametrize(
    "changes",
    [
        {"format": PseudopotentialFormat.GTH},
        {"element": "C"},
        {"valence_charge": 12.0},
        {"metadata": {"functional": "LDA"}},
        {"metadata": {"core_correction": True}},
        {"metadata": {"relativistic": "full"}},
    ],
)
def test_native_system_refuses_another_pseudopotential(changes):
    case = oncv.silicon_oncv_case("reference")
    with pytest.raises(ValueError, match="scalar norm-conserving PBE silicon UPF"):
        oncv.silicon_oncv_system(case, _pseudopotential(**changes))


def test_input_refuses_a_file_with_other_bytes():
    with pytest.raises(ReferenceInputIntegrityError):
        QE.render_silicon_oncv_input("reference", scratch=Path("/scratch"), upf=SCRIPT)


def test_cli_prints_one_input_and_keeps_the_gth_arguments_separate(monkeypatch, capsys):
    text = _render("strained", monkeypatch)
    QE.main(["--oncv-case", "strained"])
    printed = capsys.readouterr().out
    assert printed.replace(str(Path("results/qe-silicon-oncv").resolve()), "/scratch") == text

    for arguments, message in (
        (["--oncv-case", "strained", "--manifest", "m.json"], "cannot be combined"),
        (["--upf", "other.upf"], "need --oncv-case"),
        (["--manifest", "m.json"], "arguments are required: --pw-x, --out"),
        (["--oncv-case", "equilibrium"], "invalid choice"),
    ):
        with pytest.raises(SystemExit):
            QE.main(arguments)
        assert message in capsys.readouterr().err


def test_cli_binds_the_printed_values_to_the_output_bytes(monkeypatch, capsys):
    content = REFERENCE_OUTPUT.encode()
    monkeypatch.setattr(Path, "read_bytes", lambda _self: content)
    QE.main(["--oncv-case", "reference", "--qe-output", "silicon.out"])
    printed = json.loads(capsys.readouterr().out)

    assert printed.pop("output_sha256") == sha256(content).hexdigest()
    assert printed == QE.parse_silicon_oncv_output(REFERENCE_OUTPUT, case_id="reference")


@pytest.mark.data
def test_pinned_upf_builds_every_native_case(monkeypatch):
    from dataclasses import replace

    path = oncv.silicon_oncv_upf_path()
    content = path.read_bytes()
    assert sha256(content).hexdigest() == UPF_SHA256
    assert md5(content).hexdigest() == oncv.UPF_MD5

    pseudopotential = read_upf(path)
    assert _pseudopotential_fingerprint(pseudopotential) == oncv.UPF_FINGERPRINT
    for case_id in oncv.CASE_IDS:
        system = oncv.silicon_oncv_system(oncv.silicon_oncv_case(case_id), pseudopotential)
        assert system.electron_count == 8
        assert system.fingerprint == oncv.CASE_SYSTEM_FINGERPRINTS[case_id]
        text = QE.render_silicon_oncv_input(case_id, scratch=Path("/scratch"))
        assert f"pseudo_dir = '{path.parent.resolve()}'" in text

    # Changing nonlocal_coupling_matrix by 1% is rejected even with the original SHA-256 string.
    perturbed_dij = tuple(
        tuple(1.01 * val for val in row) for row in pseudopotential.nonlocal_coupling_matrix
    )
    perturbed = replace(pseudopotential, nonlocal_coupling_matrix=perturbed_dij)
    ref_sys = oncv.silicon_oncv_system(oncv.silicon_oncv_case("reference"), perturbed)
    ref_scf = _lightweight_oncv_scf(ref_sys)
    monkeypatch.setattr(oncv, "periodic_scf_forces", lambda _s, _r: _lightweight_force("upf"))
    with pytest.raises(ValueError, match="pinned silicon ONCV UPF content"):
        oncv.silicon_oncv_native_case_record(
            "reference",
            system=ref_sys,
            scf_result=ref_scf,
            pseudopotential_sha256=oncv.UPF_SHA256,
            stress_result=_lightweight_stress(ref_scf),
        )


def _synthetic_qe_output(
    case_id: str,
    *,
    energy_ry: float,
    forces_ry_au: np.ndarray,
    stress_ry_bohr3: np.ndarray,
    qe_version: str = "7.6",
) -> bytes:
    """Format one synthetic QE output matching ``case_id`` geometry for parser controls."""

    case = oncv.silicon_oncv_case(case_id)
    alat = float(np.linalg.norm(case.cell_bohr[0]))
    axes = case.cell_bohr / alat
    sites = case.positions_bohr / alat
    stress_kbar = stress_ry_bohr3 * QE.RYDBERG_PER_BOHR3_TO_GPA * 10.0
    pressure_kbar = float(np.trace(stress_kbar) / 3.0)
    axis_lines = "\n".join(
        f"               a({i}) = ({row[0]:11.6f}{row[1]:11.6f}{row[2]:11.6f} )"
        for i, row in enumerate(axes, start=1)
    )
    site_lines = "\n".join(
        f"         {i}        Si     tau({i:4d}) = ({row[0]:12.7f}{row[1]:12.7f}{row[2]:12.7f}  )"
        for i, row in enumerate(sites, start=1)
    )
    force_lines = "\n".join(
        f"     atom{i:5d} type  1   force ={row[0]:15.8f}{row[1]:13.8f}{row[2]:13.8f}"
        for i, row in enumerate(forces_ry_au, start=1)
    )
    stress_lines = "\n".join(
        f"{ry[0]:13.8f}{ry[1]:12.8f}{ry[2]:12.8f}{kb[0]:16.2f}{kb[1]:12.2f}{kb[2]:12.2f}"
        for ry, kb in zip(stress_ry_bohr3, stress_kbar, strict=True)
    )
    text = f"""
     Program PWSCF v.{qe_version} starts on  1Jan2026 at  0: 0: 0
     Exchange-correlation= PBE
     bravais-lattice index     =            0
     number of atoms/cell      =            2
     number of atomic types    =            1
     number of electrons       =         8.00
     number of Kohn-Sham states=            4
     kinetic-energy cutoff     =      40.0000  Ry
     charge density cutoff     =     160.0000  Ry
     scf convergence threshold =      1.0E-12
     celldm(1)= {alat:10.6f}  celldm(2)=   0.000000  celldm(3)=   0.000000
     crystal axes: (cart. coord. in units of alat)
{axis_lines}
     MD5 check sum: {oncv.UPF_MD5}
     site n.     atom                  positions (alat units)
{site_lines}
     site n.     atom                  positions (cryst. coord.)
         1        Si     tau(   1) = (  0.0000000  0.0000000  0.0000000  )
         2        Si     tau(   2) = (  0.2500000  0.2500000  0.2500000  )
     number of k points=    64
                       cryst. coord.
{KPOINT_LINES}
     Dense  grid:    11849 G-vectors     FFT dimensions: (  32,  32,  32)
!    total energy              = {energy_ry:16.8f} Ry
     estimated scf accuracy    <          1.0E-13 Ry
     convergence has been achieved in   9 iterations
     Forces acting on atoms (cartesian axes, Ry/au):
{force_lines}
          total   stress  (Ry/bohr**3)                   (kbar)     P={pressure_kbar:12.2f}
{stress_lines}

     JOB DONE.
"""
    return text.encode()


def _matched_synthetic_suite() -> tuple[dict[str, dict], dict[str, dict]]:
    """Build synthetic comparator-only records (no SCF or QE parity claimed)."""

    qe_specs = {
        "reference": (
            -15.80000000,
            np.zeros((2, 3), dtype=np.float64),
            np.diag([-0.00020, -0.00020, -0.00020]),
        ),
        "displaced": (
            -15.79400000,
            np.array([[0.0120, -0.0060, 0.0030], [-0.0120, 0.0060, -0.0030]]),
            np.diag([-0.00018, -0.00019, -0.00021]),
        ),
        "strained": (
            -15.78800000,
            np.zeros((2, 3), dtype=np.float64),
            np.array(
                [
                    [-0.00040, 0.00015, -0.00010],
                    [0.00015, 0.00025, 0.00012],
                    [-0.00010, 0.00012, -0.00015],
                ]
            ),
        ),
    }
    qe_records: dict[str, dict] = {}
    native_records: dict[str, dict] = {}
    # Constant absolute energy zero offset cancels in relative energies.
    energy_offset_ha = 5.0
    small_drift_ha_bohr = np.array([2.0e-5, -1.0e-5, 1.0e-5])
    for case_id, (e_ry, f_ry, s_ry) in qe_specs.items():
        raw_bytes = _synthetic_qe_output(
            case_id, energy_ry=e_ry, forces_ry_au=f_ry, stress_ry_bohr3=s_ry
        )
        qe_rec = QE.parse_silicon_oncv_record(raw_bytes, case_id=case_id)
        qe_records[case_id] = qe_rec
        raw_forces = np.asarray(qe_rec["forces_hartree_per_bohr"], dtype=np.float64)
        if case_id == "displaced":
            raw_forces = raw_forces + small_drift_ha_bohr
        native_records[case_id] = {
            "schema_version": oncv.ONCV_NATIVE_RECORD_SCHEMA,
            "target_id": oncv.TARGET_ID,
            "case_id": case_id,
            "system_fingerprint": oncv.CASE_SYSTEM_FINGERPRINTS[case_id],
            "pseudopotential_fingerprint": oncv.UPF_FINGERPRINT,
            "settings": oncv.silicon_oncv_settings(),
            "pseudopotential_sha256": oncv.UPF_SHA256,
            "converged": True,
            "complete": True,
            "scf_status": "converged",
            "scf_functional_verified": True,
            "iterations": 8,
            "total_energy_hartree": qe_rec["total_energy_hartree"] + energy_offset_ha,
            "forces_hartree_per_bohr": raw_forces.tolist(),
            "net_force_hartree_per_bohr": np.sum(raw_forces, axis=0).tolist(),
            "force_pseudopotential_format": "upf",
            "stress_gpa": qe_rec["stress_gpa"],
            "stress_mode": "symmetric",
            "stress_sign_convention": "compression-positive",
            "force_convention": "unsubtracted",
        }
    return native_records, qe_records


def _lightweight_oncv_scf(
    system: PeriodicDFTSystem,
    *,
    cutoff_hartree: float = oncv.CUTOFF_HARTREE,
    band_count: int = oncv.OCCUPIED_BAND_COUNT,
    converged: object = True,
    status: str = "converged",
    iterations: object = 8,
    system_fingerprint: str | None = None,
    smearing_width_hartree: float | None = None,
    calculation_fingerprint: str | None = None,
) -> PeriodicSCFResult:
    from types import SimpleNamespace

    import mlx.core as mx

    basis_stub = SimpleNamespace(cutoff_hartree=cutoff_hartree, grid=system.grid)
    eigen_stub = SimpleNamespace(eigenvalues=mx.zeros((band_count,), dtype=mx.float32))
    kpoints = tuple(
        SimpleNamespace(
            reduced_kpoint=point.vector,
            weight=point.weight,
            basis=basis_stub,
            eigen=eigen_stub,
        )
        for point in oncv.silicon_oncv_kpoint_mesh().points
    )
    return PeriodicSCFResult(
        converged=converged,  # type: ignore[arg-type]
        status=status,
        iterations=iterations,  # type: ignore[arg-type]
        total_energy=-7.9,
        electron_count=float(oncv.ELECTRON_COUNT),
        density_residual=1.0e-9,
        energy_delta=1.0e-10,
        density=mx.zeros(system.grid.shape, dtype=mx.float32),
        kpoints=kpoints,  # type: ignore[arg-type]
        energy_by_term={},
        history=(),
        timings={},
        system_fingerprint=(
            system.fingerprint if system_fingerprint is None else system_fingerprint
        ),
        smearing_width_hartree=smearing_width_hartree,
        _artifact_calculation_fingerprint=calculation_fingerprint,
    )


def _lightweight_force(format_name: str = "upf") -> PeriodicForceResult:
    import mlx.core as mx

    zeros = mx.zeros((2, 3), dtype=mx.float32)
    return PeriodicForceResult(
        forces=zeros,
        local=zeros,
        nonlocal_force=zeros,
        ion_ewald=zeros,
        timings={},
        provenance={"pseudopotential_format": format_name},
    )


def _lightweight_stress(
    base_scf: PeriodicSCFResult, *, mode: str = "symmetric"
) -> PeriodicStressResult:
    return PeriodicStressResult(
        stress=np.zeros((3, 3), dtype=np.float64),
        pressure=0.0,
        base_scf=base_scf,
        samples=(),
        config=PeriodicStressConfig(mode=mode),  # type: ignore[arg-type]
        elapsed_ms=0.0,
        scf_evaluations=0,
        continuation_density_uses=0,
        method="analytic",
    )


def test_native_case_record_verifies_system_scf_mesh_and_derivative_binding(monkeypatch):
    pseudo = _pseudopotential()
    ref_sys = oncv.silicon_oncv_system(oncv.silicon_oncv_case("reference"), pseudo)
    disp_sys = oncv.silicon_oncv_system(oncv.silicon_oncv_case("displaced"), pseudo)
    ref_scf = _lightweight_oncv_scf(ref_sys)
    other_scf = _lightweight_oncv_scf(ref_sys)
    ref_stress = _lightweight_stress(ref_scf)

    monkeypatch.setattr(oncv, "periodic_scf_forces", lambda _s, _r: _lightweight_force("upf"))
    # Unpinned synthetic UPF is rejected even when given the pinned UPF SHA-256 string.
    with pytest.raises(ValueError, match="pinned silicon ONCV UPF content"):
        oncv.silicon_oncv_native_case_record(
            "reference",
            system=ref_sys,
            scf_result=ref_scf,
            pseudopotential_sha256=oncv.UPF_SHA256,
            stress_result=ref_stress,
        )

    # Pin the synthetic fixture identity only to isolate the downstream SCF/derivative gates.
    monkeypatch.setattr(oncv, "UPF_FINGERPRINT", _pseudopotential_fingerprint(pseudo))
    monkeypatch.setitem(oncv.CASE_SYSTEM_FINGERPRINTS, "reference", ref_sys.fingerprint)
    record = oncv.silicon_oncv_native_case_record(
        "reference",
        system=ref_sys,
        scf_result=ref_scf,
        pseudopotential_sha256=oncv.UPF_SHA256,
        stress_result=ref_stress,
    )
    assert record["system_fingerprint"] == ref_sys.fingerprint
    assert record["stress_mode"] == "symmetric"
    assert record["force_pseudopotential_format"] == "upf"
    assert record["scf_status"] == "converged"
    assert record["scf_functional_verified"] is False

    # Verified PBE calculation contract succeeds and rejects one-parameter config drift.
    cfg = PeriodicSCFConfig()
    contract = periodic_scf_calculation_contract(
        ref_sys,
        cutoff_hartree=oncv.CUTOFF_HARTREE,
        kpoint_mesh=oncv.silicon_oncv_kpoint_mesh(),
        n_bands=oncv.OCCUPIED_BAND_COUNT,
        config=cfg,
        xc_functional=ProductionPBEExchangeCorrelation(),
    )
    verified_scf = _lightweight_oncv_scf(
        ref_sys, calculation_fingerprint=_calculation_fingerprint(contract)
    )
    verified_record = oncv.silicon_oncv_native_case_record(
        "reference",
        system=ref_sys,
        scf_result=verified_scf,
        pseudopotential_sha256=oncv.UPF_SHA256,
        stress_result=_lightweight_stress(verified_scf),
        scf_config=cfg,
    )
    assert verified_record["scf_functional_verified"] is True

    drifted_cfg = PeriodicSCFConfig(mixing_beta=0.25)
    assert drifted_cfg.mixing_beta != cfg.mixing_beta
    with pytest.raises(ValueError, match="calculation fingerprint does not match"):
        oncv.silicon_oncv_native_case_record(
            "reference",
            system=ref_sys,
            scf_result=verified_scf,
            pseudopotential_sha256=oncv.UPF_SHA256,
            stress_result=_lightweight_stress(verified_scf),
            scf_config=drifted_cfg,
        )
    with pytest.raises(ValueError, match="calculation fingerprint does not match"):
        wrong_fp_scf = _lightweight_oncv_scf(ref_sys, calculation_fingerprint="0" * 64)
        oncv.silicon_oncv_native_case_record(
            "reference",
            system=ref_sys,
            scf_result=wrong_fp_scf,
            pseudopotential_sha256=oncv.UPF_SHA256,
            stress_result=_lightweight_stress(wrong_fp_scf),
            scf_config=cfg,
        )

    # Mismatched geometry, grid, fingerprint, status, convergence, mesh, functional, derivatives.
    with pytest.raises(ValueError, match="does not match silicon ONCV case"):
        oncv.silicon_oncv_native_case_record(
            "reference",
            system=disp_sys,
            scf_result=_lightweight_oncv_scf(disp_sys),
            pseudopotential_sha256=oncv.UPF_SHA256,
            stress_result=ref_stress,
        )
    small_grid = PeriodicDFTSystem(
        oncv.silicon_oncv_case("reference").cell_bohr,
        (24, 24, 24),
        oncv.silicon_oncv_case("reference").positions_bohr,
        pseudo,
        electron_count=oncv.ELECTRON_COUNT,
    )
    with pytest.raises(ValueError, match="does not match silicon ONCV case"):
        oncv.silicon_oncv_native_case_record(
            "reference",
            system=small_grid,
            scf_result=_lightweight_oncv_scf(small_grid),
            pseudopotential_sha256=oncv.UPF_SHA256,
        )
    with pytest.raises(ValueError, match="system fingerprint"):
        oncv.silicon_oncv_native_case_record(
            "reference",
            system=ref_sys,
            scf_result=_lightweight_oncv_scf(ref_sys, system_fingerprint="0" * 64),
            pseudopotential_sha256=oncv.UPF_SHA256,
        )
    with pytest.raises(TypeError, match="converged must be a bool"):
        oncv.silicon_oncv_native_case_record(
            "reference",
            system=ref_sys,
            scf_result=_lightweight_oncv_scf(ref_sys, converged="False"),
            pseudopotential_sha256=oncv.UPF_SHA256,
        )
    with pytest.raises(ValueError, match="status == 'converged'"):
        oncv.silicon_oncv_native_case_record(
            "reference",
            system=ref_sys,
            scf_result=_lightweight_oncv_scf(ref_sys, converged=True, status="paused"),
            pseudopotential_sha256=oncv.UPF_SHA256,
        )
    with pytest.raises(ValueError, match="positive integer"):
        oncv.silicon_oncv_native_case_record(
            "reference",
            system=ref_sys,
            scf_result=_lightweight_oncv_scf(ref_sys, iterations=float("nan")),
            pseudopotential_sha256=oncv.UPF_SHA256,
        )
    with pytest.raises(ValueError, match="CUTOFF_HARTREE"):
        oncv.silicon_oncv_native_case_record(
            "reference",
            system=ref_sys,
            scf_result=_lightweight_oncv_scf(ref_sys, cutoff_hartree=15.0),
            pseudopotential_sha256=oncv.UPF_SHA256,
        )
    with pytest.raises(ValueError, match="OCCUPIED_BAND_COUNT"):
        oncv.silicon_oncv_native_case_record(
            "reference",
            system=ref_sys,
            scf_result=_lightweight_oncv_scf(ref_sys, band_count=3),
            pseudopotential_sha256=oncv.UPF_SHA256,
        )
    with pytest.raises(ValueError, match="without smearing"):
        oncv.silicon_oncv_native_case_record(
            "reference",
            system=ref_sys,
            scf_result=_lightweight_oncv_scf(ref_sys, smearing_width_hartree=0.01),
            pseudopotential_sha256=oncv.UPF_SHA256,
        )
    with pytest.raises(ValueError, match="not bound to the supplied scf_result"):
        oncv.silicon_oncv_native_case_record(
            "reference",
            system=ref_sys,
            scf_result=ref_scf,
            pseudopotential_sha256=oncv.UPF_SHA256,
            stress_result=_lightweight_stress(other_scf),
        )
    with pytest.raises(ValueError, match="full symmetric stress"):
        oncv.silicon_oncv_native_case_record(
            "reference",
            system=ref_sys,
            scf_result=ref_scf,
            pseudopotential_sha256=oncv.UPF_SHA256,
            stress_result=_lightweight_stress(ref_scf, mode="isotropic"),
        )
    with pytest.raises(ValueError, match="PBE"):
        oncv.silicon_oncv_native_case_record(
            "reference",
            system=ref_sys,
            scf_result=ref_scf,
            pseudopotential_sha256=oncv.UPF_SHA256,
            stress_result=ref_stress,
            xc_functional=LDAExchangeCorrelation(),
        )
    with pytest.raises(ValueError, match="pseudopotential_sha256"):
        oncv.silicon_oncv_native_case_record(
            "reference",
            system=ref_sys,
            scf_result=ref_scf,
            pseudopotential_sha256="0" * 64,
            stress_result=ref_stress,
        )
    monkeypatch.setattr(oncv, "periodic_scf_forces", lambda _s, _r: _lightweight_force("gth"))
    with pytest.raises(ValueError, match="UPF force path"):
        oncv.silicon_oncv_native_case_record(
            "reference",
            system=ref_sys,
            scf_result=ref_scf,
            pseudopotential_sha256=oncv.UPF_SHA256,
            stress_result=ref_stress,
        )


def test_oncv_comparison_passes_with_energy_offset_net_force_and_full_stress():
    native, qe = _matched_synthetic_suite()
    report = oncv.compare_silicon_oncv_cases(native, qe)

    assert report["status"] == "passed"
    assert report["blockers"] == []
    assert report["schema_version"] == oncv.ONCV_COMPARISON_SCHEMA
    assert report["target_id"] == oncv.TARGET_ID
    assert report["stress_sign_conventions"] == oncv.ONCV_STRESS_SIGN_CONVENTIONS
    assert report["force_conventions"] == oncv.ONCV_FORCE_CONVENTIONS
    assert report["metrics"]["relative_energy"]["maximum_absolute_error_mev_per_atom"] == (
        pytest.approx(0.0, abs=1e-11)
    )
    # Absolute offset is reported transparently without failing relative-energy parity.
    offsets = [
        row["signed_offset_hartree"]
        for row in report["metrics"]["relative_energy"]["absolute_energies"]
    ]
    np.testing.assert_allclose(offsets, [5.0, 5.0, 5.0], atol=1e-12)
    # Mean-subtracted forces agree while raw native net force is preserved.
    assert report["metrics"]["forces"]["maximum_component_error_ev_per_angstrom"] == (
        pytest.approx(0.0, abs=1e-11)
    )
    displaced_force = next(
        row for row in report["metrics"]["forces"]["cases"] if row["case_id"] == "displaced"
    )
    np.testing.assert_allclose(
        displaced_force["native_raw_net_force_hartree_per_bohr"],
        [4.0e-5, -2.0e-5, 2.0e-5],
        atol=1e-12,
    )
    assert report["metrics"]["stress"]["maximum_component_error_gpa"] == pytest.approx(
        0.0, abs=1e-12
    )


def test_oncv_comparison_refuses_gth_target_identity_and_integrity_mismatches():
    def mutate_and_block(mutator, expected_blocker):
        native, qe = _matched_synthetic_suite()
        mutator(native, qe)
        report = oncv.compare_silicon_oncv_cases(native, qe)
        assert report["status"] == "blocked"
        assert expected_blocker in report["blockers"]

    # Eight-atom GTH record must never compare against two-atom ONCV.
    mutate_and_block(
        lambda n, _q: n["reference"].__setitem__("target_id", "silicon-diamond-pbe-8atom"),
        "native_target_id_mismatch:reference",
    )
    mutate_and_block(
        lambda _n, q: q["strained"].__setitem__("target_id", "silicon-diamond-pbe-8atom"),
        "qe_target_id_mismatch:strained",
    )
    mutate_and_block(lambda n, _q: n.pop("strained"), "native_case_set_mismatch")
    mutate_and_block(
        lambda n, _q: n["displaced"].__setitem__("case_id", "strained"),
        "native_case_id_mismatch:displaced",
    )
    mutate_and_block(
        lambda n, _q: n["reference"].__setitem__("pseudopotential_sha256", "0" * 64),
        "native_pseudopotential_sha256_mismatch:reference",
    )
    mutate_and_block(
        lambda _n, q: q["reference"].__setitem__("pseudopotential_md5", "0" * 32),
        "qe_pseudopotential_md5_mismatch:reference",
    )
    mutate_and_block(
        lambda _n, q: q["reference"].__setitem__("pseudopotential_sha256", "0" * 64),
        "qe_pseudopotential_sha256_mismatch:reference",
    )
    mutate_and_block(
        lambda n, _q: n["reference"].__setitem__("converged", "False"),
        "native_case_incomplete_or_unconverged:reference",
    )
    mutate_and_block(
        lambda n, _q: n["reference"].__setitem__("iterations", float("nan")),
        "native_iterations_invalid:reference",
    )
    mutate_and_block(
        lambda n, _q: n["reference"].__setitem__("net_force_hartree_per_bohr", [999.0, 0.0, 0.0]),
        "native_net_force_inconsistent:reference",
    )
    mutate_and_block(
        lambda n, _q: n["displaced"].__setitem__(
            "system_fingerprint", n["reference"]["system_fingerprint"]
        ),
        "native_system_fingerprint_mismatch:displaced",
    )
    mutate_and_block(
        lambda n, _q: n["reference"].__setitem__("system_fingerprint", "0" * 64),
        "native_system_fingerprint_mismatch:reference",
    )
    mutate_and_block(
        lambda n, _q: [
            n[cid].__setitem__("pseudopotential_fingerprint", "f" * 64) for cid in oncv.CASE_IDS
        ],
        "native_pseudopotential_fingerprint_mismatch:reference",
    )
    mutate_and_block(
        lambda n, _q: n["reference"].__setitem__("scf_status", "paused"),
        "native_case_incomplete_or_unconverged:reference",
    )
    mutate_and_block(
        lambda n, _q: n["reference"].__setitem__("scf_functional_verified", False),
        "native_scf_functional_unverified:reference",
    )
    mutate_and_block(
        lambda n, _q: n["reference"].pop("scf_functional_verified"),
        "native_scf_functional_unverified:reference",
    )
    unverified_native, unverified_qe = _matched_synthetic_suite()
    unverified_native["reference"]["scf_functional_verified"] = False
    unverified_report = oncv.compare_silicon_oncv_cases(unverified_native, unverified_qe)
    assert unverified_report["status"] == "blocked"
    assert unverified_report["guidance"]
    assert "scf_config" in unverified_report["guidance"][0]
    mutate_and_block(
        lambda n, _q: n["reference"].__setitem__("force_pseudopotential_format", "gth"),
        "native_force_format_mismatch:reference",
    )
    mutate_and_block(
        lambda n, _q: n["strained"].__setitem__("stress_mode", "isotropic"),
        "native_stress_mode_mismatch:strained",
    )
    mutate_and_block(
        lambda n, _q: n["reference"]["settings"].__setitem__("cutoff_hartree", 30.0),
        "native_settings_mismatch:reference",
    )
    mutate_and_block(
        lambda _n, q: q["displaced"].__setitem__("converged", False),
        "qe_case_incomplete_or_unconverged:displaced",
    )
    mutate_and_block(
        lambda n, _q: n["strained"].__setitem__("stress_sign_convention", "tension-positive"),
        "native_stress_sign_mismatch:strained",
    )
    mutate_and_block(
        lambda n, _q: n["strained"]["stress_gpa"][0].__setitem__(1, 99.0),
        "native_stress_asymmetric:strained",
    )
    mutate_and_block(
        lambda _n, q: q["displaced"].__setitem__(
            "forces_hartree_per_bohr", [[0.1, 0.0, 0.0], [0.1, 0.0, 0.0]]
        ),
        "qe_forces_not_mean_subtracted:displaced",
    )
    mutate_and_block(
        lambda _n, q: q["displaced"].__setitem__("output_sha256", q["reference"]["output_sha256"]),
        "qe_duplicate_output_sha256",
    )
    mutate_and_block(
        lambda _n, q: q["strained"].__setitem__("qe_version", "7.4"),
        "qe_version_mismatch_across_cases",
    )
    with pytest.raises(ValueError, match="finite positive"):
        oncv.SiliconOncvTolerances(stress_max_component_gpa=0.0)


def test_oncv_comparison_fails_on_relative_energy_net_force_and_stress_sign_or_shear():
    # 1. Relative energy error fails even if absolute energies stay near each other.
    native, qe = _matched_synthetic_suite()
    native["displaced"]["total_energy_hartree"] += 0.002
    rel = oncv.compare_silicon_oncv_cases(native, qe)
    assert rel["status"] == "failed"
    assert rel["blockers"] == ["relative_energy_tolerance_exceeded"]

    # 2. Large raw native net force fails even when mean-subtracted forces match QE exactly.
    native, qe = _matched_synthetic_suite()
    shifted = np.asarray(qe["displaced"]["forces_hartree_per_bohr"]) + np.array([0.01, 0.0, 0.0])
    native["displaced"]["forces_hartree_per_bohr"] = shifted.tolist()
    native["displaced"]["net_force_hartree_per_bohr"] = np.sum(shifted, axis=0).tolist()
    net = oncv.compare_silicon_oncv_cases(native, qe)
    assert net["status"] == "failed"
    assert net["metrics"]["forces"]["maximum_component_error_ev_per_angstrom"] == pytest.approx(
        0.0, abs=1e-11
    )
    assert net["blockers"] == ["native_net_force_tolerance_exceeded"]

    # 3. Negating compression-positive stress (tension-positive sign error) fails.
    native, qe = _matched_synthetic_suite()
    native["strained"]["stress_gpa"] = (-np.asarray(native["strained"]["stress_gpa"])).tolist()
    sign = oncv.compare_silicon_oncv_cases(native, qe)
    assert sign["status"] == "failed"
    assert sign["blockers"] == ["stress_tolerance_exceeded"]

    # 4. Flipping shear signs alone fails even when diagonal and hydrostatic pressure match.
    native, qe = _matched_synthetic_suite()
    s = np.asarray(native["strained"]["stress_gpa"], dtype=np.float64)
    flipped = np.diag(np.diag(s)) - (s - np.diag(np.diag(s)))
    native["strained"]["stress_gpa"] = flipped.tolist()
    shear = oncv.compare_silicon_oncv_cases(native, qe)
    assert shear["status"] == "failed"
    assert shear["blockers"] == ["stress_tolerance_exceeded"]
    strained_row = next(
        row for row in shear["metrics"]["stress"]["cases"] if row["case_id"] == "strained"
    )
    assert strained_row["maximum_diagonal_error_gpa"] == pytest.approx(0.0, abs=1e-12)
    assert strained_row["signed_pressure_error_gpa"] == pytest.approx(0.0, abs=1e-12)
    assert strained_row["maximum_shear_error_gpa"] > 2.0


# Pinned QE 7.5 fixed-cell relaxation fixture from aiidateam/aiida-quantumespresso
# commit 22f978c1008b1b1e25c84f154d3130c60da020ff:
# tests/parsers/fixtures/pw/relax_v75/data-file-schema.xml (lines 137 to 210),
# SHA-256 ebe36156442ebcc2c82b0f01f14f2626073505c38f8e70f8863e65c914e71ac7.
# XML Units="Hartree atomic units": cell and Cartesian positions in bohr,
# energies in Hartree, forces in Hartree/bohr, and compression-positive stress
# in Hartree/bohr^3. Uses the first two converged SCF steps only.
_DISPLACED_SILICON_CELL_BOHR = np.array(
    (
        (0.0, 5.130606428358965, 5.130606428358965),
        (5.130606428358965, 0.0, 5.130606428358965),
        (5.130606428358965, 5.130606428358965, 0.0),
    ),
    dtype=np.float64,
)
# Expanded from the six XML k-point representatives (weights sum to 2.0 on the 2^3 mesh).
_DISPLACED_SILICON_WEIGHTED_NPW = (410, 410, 410, 410, 411, 412, 412, 412)
_DISPLACED_SILICON_STEPS = (
    {
        "step": 1,
        "positions_bohr": np.array(
            (
                (0.0, 0.0, 0.0),
                (2.462691085612303, 2.565303214179483, 2.667915342746662),
            ),
            dtype=np.float64,
        ),
        "total_energy_ha": -7.784527607233387,
        "forces_ha_bohr": np.array(
            (
                (-1.865617972945712e-2, 2.170081069001012e-3, 1.865617972945712e-2),
                (1.865617972945712e-2, -2.170081069001012e-3, -1.865617972945712e-2),
            ),
            dtype=np.float64,
        ),
        "stress_ha_bohr3": np.array(
            (
                (3.511330534655229e-4, -8.392030932688020e-5, -8.125741736637122e-6),
                (-8.392030932688063e-5, 3.591028127398131e-4, 8.392030932688061e-5),
                (-8.125741736637122e-6, 8.392030932688017e-5, 3.511330534655229e-4),
            ),
            dtype=np.float64,
        ),
    },
    {
        "step": 2,
        "positions_bohr": np.array(
            (
                (-3.731235945891424e-2, 4.340162138002025e-3, 3.731235945891424e-2),
                (2.500003445071218, 2.560963052041482, 2.630602983287748),
            ),
            dtype=np.float64,
        ),
        "total_energy_ha": -7.786293113779472,
        "forces_ha_bohr": np.array(
            (
                (-5.029278436434188e-3, -1.414350311479170e-3, 5.029278436434188e-3),
                (5.029278436434188e-3, 1.414350311479170e-3, -5.029278436434188e-3),
            ),
            dtype=np.float64,
        ),
        "stress_ha_bohr3": np.array(
            (
                (3.466659418804915e-4, -2.252849392497402e-5, 6.403367564283097e-6),
                (-2.252849392497622e-5, 3.471983199032880e-4, 2.252849392497616e-5),
                (6.403367564283070e-6, 2.252849392497402e-5, 3.466659418804916e-4),
            ),
            dtype=np.float64,
        ),
    },
)
_DISPLACED_SILICON_ATOL_ENERGY_HA = 5.0e-5
_DISPLACED_SILICON_ATOL_DELTA_ENERGY_HA = 1.0e-5
_DISPLACED_SILICON_ATOL_FORCE_HA_BOHR = 1.0e-4
_DISPLACED_SILICON_ATOL_STRESS_HA_BOHR3 = 5.0e-6


def _assert_displaced_silicon_parity(
    measured_steps: tuple[dict[str, object], dict[str, object]],
) -> None:
    """Grade two displaced silicon SCF steps with absolute tolerances only."""

    for measured, reference in zip(measured_steps, _DISPLACED_SILICON_STEPS, strict=True):
        energy = float(measured["total_energy_ha"])
        forces = np.asarray(measured["forces_ha_bohr"], dtype=np.float64)
        stress = np.asarray(measured["stress_ha_bohr3"], dtype=np.float64)
        assert forces.shape == (2, 3)
        assert stress.shape == (3, 3)
        assert abs(energy - reference["total_energy_ha"]) <= _DISPLACED_SILICON_ATOL_ENERGY_HA
        np.testing.assert_allclose(
            forces,
            reference["forces_ha_bohr"],
            rtol=0.0,
            atol=_DISPLACED_SILICON_ATOL_FORCE_HA_BOHR,
        )
        np.testing.assert_allclose(
            stress,
            reference["stress_ha_bohr3"],
            rtol=0.0,
            atol=_DISPLACED_SILICON_ATOL_STRESS_HA_BOHR3,
        )

    measured_delta = float(measured_steps[1]["total_energy_ha"]) - float(
        measured_steps[0]["total_energy_ha"]
    )
    reference_delta = (
        _DISPLACED_SILICON_STEPS[1]["total_energy_ha"]
        - _DISPLACED_SILICON_STEPS[0]["total_energy_ha"]
    )
    assert abs(measured_delta - reference_delta) <= _DISPLACED_SILICON_ATOL_DELTA_ENERGY_HA

    step1_stress = np.asarray(measured_steps[0]["stress_ha_bohr3"], dtype=np.float64)
    step2_stress = np.asarray(measured_steps[1]["stress_ha_bohr3"], dtype=np.float64)
    assert step1_stress[0, 1] < 0.0 < step1_stress[1, 2]
    assert step2_stress[0, 1] < 0.0 < step2_stress[1, 2]
    assert step1_stress[0, 2] < 0.0 < step2_stress[0, 2]


def test_displaced_silicon_parity_screen_rejects_dropped_shear_and_reversed_force():
    recorded = tuple(
        {
            "total_energy_ha": step["total_energy_ha"],
            "forces_ha_bohr": step["forces_ha_bohr"].copy(),
            "stress_ha_bohr3": step["stress_ha_bohr3"].copy(),
        }
        for step in _DISPLACED_SILICON_STEPS
    )
    assert np.any(_DISPLACED_SILICON_STEPS[1]["positions_bohr"][0] != 0.0)
    _assert_displaced_silicon_parity(recorded)

    # Dropping off-diagonal shear fails even with exact diagonal stress and pressure.
    for idx in (0, 1):
        dropped_shear = tuple(dict(row) for row in recorded)
        dropped_shear[idx]["stress_ha_bohr3"] = np.diag(np.diag(recorded[idx]["stress_ha_bohr3"]))
        with pytest.raises(AssertionError):
            _assert_displaced_silicon_parity(dropped_shear)

    # Reversing atomic force sign fails on either step (both atoms or one atom).
    for idx in (0, 1):
        reversed_force = tuple(dict(row) for row in recorded)
        reversed_force[idx]["forces_ha_bohr"] = -recorded[idx]["forces_ha_bohr"]
        with pytest.raises(AssertionError):
            _assert_displaced_silicon_parity(reversed_force)

    single_reversed = tuple(dict(row) for row in recorded)
    mutated_forces = recorded[0]["forces_ha_bohr"].copy()
    mutated_forces[0] = -mutated_forces[0]
    single_reversed[0]["forces_ha_bohr"] = mutated_forces
    with pytest.raises(AssertionError):
        _assert_displaced_silicon_parity(single_reversed)

    # Flipping compression-positive stress sign fails even if magnitudes match.
    flipped_stress = tuple(dict(row) for row in recorded)
    flipped_stress[0]["stress_ha_bohr3"] = -recorded[0]["stress_ha_bohr3"]
    with pytest.raises(AssertionError):
        _assert_displaced_silicon_parity(flipped_stress)


@pytest.mark.data
def test_displaced_silicon_qe_relax_steps_match_forces_and_shear_stress():
    upf_path = oncv.silicon_oncv_upf_path()
    upf_bytes = upf_path.read_bytes()
    assert sha256(upf_bytes).hexdigest() == UPF_SHA256
    assert md5(upf_bytes).hexdigest() == oncv.UPF_MD5

    pseudopotential = read_upf(upf_path)
    assert _pseudopotential_fingerprint(pseudopotential) == oncv.UPF_FINGERPRINT

    kpoint_mesh = GammaCenteredGrid((2, 2, 2))
    xc_functional = ProductionPBEExchangeCorrelation()
    scf_config = PeriodicSCFConfig(
        max_iterations=20,
        density_tolerance=1.0e-5,
        energy_tolerance=1.0e-6,
        orbital_tolerance=1.0e-5,
        mixing_beta=0.65,
        mixer="diis",
        adaptive_eigensolver_tolerance=True,
        davidson=PeriodicDavidsonConfig(tolerance=1.0e-5, max_iterations=38),
    )

    measured_steps = []
    for reference in _DISPLACED_SILICON_STEPS:
        system = PeriodicDFTSystem(
            _DISPLACED_SILICON_CELL_BOHR,
            (24, 24, 24),
            reference["positions_bohr"],
            pseudopotential,
            electron_count=8,
        )
        scf = run_periodic_scf(
            system,
            cutoff_hartree=10.0,
            kpoint_mesh=kpoint_mesh,
            n_bands=4,
            config=scf_config,
            xc_functional=xc_functional,
        )

        # Verify weighted plane-wave basis counts match the expanded 2^3 QE mesh.
        total_weight = sum(kp.integration_weight for kp in scf.kpoints)
        assert total_weight == pytest.approx(1.0, abs=1.0e-12)
        weighted_npw: list[int] = []
        for kp in scf.kpoints:
            multiplicity = round(kp.integration_weight * 8.0)
            assert abs(kp.integration_weight * 8.0 - multiplicity) <= 1.0e-12
            assert multiplicity >= 1
            weighted_npw.extend([kp.basis.active_count] * multiplicity)
        assert tuple(sorted(weighted_npw)) == _DISPLACED_SILICON_WEIGHTED_NPW

        # Check SCF and per-k-point convergence with the same residual limits as NLCC Si.
        assert scf.converged is True
        assert scf.status == "converged"
        assert all(kp.eigen.converged for kp in scf.kpoints)
        max_orbital_residual = max(
            float(np.max(np.asarray(kp.eigen.residuals, dtype=np.float64))) for kp in scf.kpoints
        )
        assert scf.density_residual < 1.0e-5
        assert max_orbital_residual < 1.0e-5
        assert scf.energy_delta is not None and abs(scf.energy_delta) < 1.0e-6
        assert abs(scf.electron_count - 8.0) < 1.0e-4

        force_result = periodic_scf_forces(system, scf)
        stress_result = periodic_analytic_stress(
            system,
            cutoff_hartree=10.0,
            kpoint_mesh=kpoint_mesh,
            n_bands=4,
            config=PeriodicStressConfig(mode="symmetric"),
            scf_config=scf_config,
            xc_functional=xc_functional,
            base_result=scf,
        )
        assert stress_result.method == "analytic"
        assert stress_result.config.mode == "symmetric"
        assert stress_result.scf_evaluations == 0

        measured_steps.append(
            {
                "total_energy_ha": float(scf.total_energy),
                "forces_ha_bohr": np.asarray(force_result.forces, dtype=np.float64),
                "stress_ha_bohr3": np.asarray(stress_result.stress, dtype=np.float64),
            }
        )

    _assert_displaced_silicon_parity((measured_steps[0], measured_steps[1]))
