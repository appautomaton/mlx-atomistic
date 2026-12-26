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
    NonlocalProjectorData,
    PseudopotentialData,
    PseudopotentialFormat,
    RadialGrid,
    read_upf,
    recommend_fft_grid,
)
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
        "local_grid": RadialGrid(radii, -4.0 / np.maximum(radii, 1.0)),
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
def test_pinned_upf_builds_every_native_case():
    path = oncv.silicon_oncv_upf_path()
    content = path.read_bytes()
    assert sha256(content).hexdigest() == UPF_SHA256
    assert md5(content).hexdigest() == oncv.UPF_MD5

    pseudopotential = read_upf(path)
    for case_id in oncv.CASE_IDS:
        system = oncv.silicon_oncv_system(oncv.silicon_oncv_case(case_id), pseudopotential)
        assert system.electron_count == 8
        text = QE.render_silicon_oncv_input(case_id, scratch=Path("/scratch"))
        assert f"pseudo_dir = '{path.parent.resolve()}'" in text
