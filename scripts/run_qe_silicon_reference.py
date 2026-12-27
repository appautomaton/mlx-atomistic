"""Prepare or run reference-only Quantum ESPRESSO silicon calculations.

The default mode runs the eight-atom GTH workload from its manifest. With
``--oncv-case`` the script only prints the input for one two-atom ONCV case, or
checks a finished output for that case. The two workloads are not comparable.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from mlx_atomistic.benchmarks.dft_silicon import (
    ANGSTROM_TO_BOHR,
    fit_lattice_curve,
    inspect_workload,
)
from mlx_atomistic.benchmarks.dft_silicon_oncv import (
    CASE_IDS,
    CUTOFF_HARTREE,
    ELECTRON_COUNT,
    FFT_SHAPE,
    OCCUPIED_BAND_COUNT,
    ONCV_QE_RECORD_SCHEMA,
    TARGET_ID,
    UPF_MD5,
    UPF_SHA256,
    silicon_oncv_case,
    silicon_oncv_kpoint_mesh,
    silicon_oncv_settings,
    silicon_oncv_upf_path,
)
from mlx_atomistic.benchmarks.dft_silicon_parity import (
    NORMALIZED_UNITS,
    QE_REPORT_SCHEMA,
)

RYDBERG_TO_HARTREE = 0.5
RYDBERG_PER_BOHR3_TO_GPA = 14710.513242194795
ONCV_CONV_THR_RYDBERG = 1e-12
_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"
# One single-point job prints each of these lines once, in this order.
_JOB_LINES = {
    "version": r"Program\s+PWSCF\s+v\.(\S+)",
    "convergence threshold": r"(?:scf\s+)?convergence threshold\s*=(.*)",
    "total energy": r"!+\s+total energy\s*=(.*)",
    "SCF convergence": r"convergence has been achieved in\s+(\d+)\s+iterations?",
    "force array": r"Forces acting on atoms \(cartesian axes, Ry/au\):",
    "stress tensor": r"total\s+stress\s+\(Ry/bohr\*\*3\).*",
    "completion marker": r"JOB DONE\.",
}


def _canonical_json(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fortran_string(value: str | Path) -> str:
    return str(value).replace("'", "''")


def _float(value: str) -> float:
    return float(value.replace("D", "E").replace("d", "e"))


def qe_settings_from_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Return deterministic QE settings selected from the workload manifest.

    Args:
        manifest: Prepared silicon workload manifest.

    Returns:
        JSON-safe cutoff, FFT, k-point, SCF, and QE-unit settings.
    """

    numerics = manifest["numerics"]
    selected = numerics.get("selected", {})
    cutoff = float(selected.get("cutoff_hartree", numerics["kinetic_cutoff_candidates_hartree"][0]))
    fft_shape = [
        int(value) for value in selected.get("fft_shape", numerics["fft_shape_candidates"][0])
    ]
    kpoint_mesh = [
        int(value) for value in selected.get("kpoint_mesh", numerics["kpoint_mesh_candidates"][0])
    ]
    ecutwfc = 2.0 * cutoff
    return {
        "selection_status": "selected" if selected else "first_manifest_candidate",
        "cutoff_hartree": cutoff,
        "fft_shape": fft_shape,
        "kpoint_mesh": kpoint_mesh,
        "ecutwfc_rydberg": ecutwfc,
        "ecutrho_rydberg": 4.0 * ecutwfc,
        "conv_thr_rydberg": min(
            1e-10,
            2.0
            * float(numerics["scf"]["energy_tolerance_hartree_per_atom"])
            * int(manifest["system"]["atom_count"]),
        ),
        "electron_maxstep": int(numerics["scf"]["max_iterations"]),
        "mixing_beta": float(numerics["scf"]["mixing_beta"]),
        "occupations": "fixed",
        "input_dft": "PBE",
        "nosym": True,
        "noinv": True,
    }


def _kpoints(mesh: list[int]) -> list[tuple[float, float, float, float]]:
    total = math.prod(mesh)
    points = []
    for indices in itertools.product(*(range(count) for count in mesh)):
        vector = tuple(
            (index - (count - 1) / 2.0) / count for index, count in zip(indices, mesh, strict=True)
        )
        points.append((*vector, 1.0 / total))
    return points


def render_qe_input(
    *,
    manifest: dict[str, Any],
    settings: dict[str, Any],
    lattice_bohr: float,
    positions_bohr: np.ndarray,
    pseudopotential: Path,
    scratch: Path,
    prefix: str,
) -> str:
    """Render one deterministic QE PWscf input.

    Args:
        manifest: Prepared silicon workload manifest.
        settings: Normalized settings from :func:`qe_settings_from_manifest`.
        lattice_bohr: Cubic lattice constant in bohr.
        positions_bohr: Complete Cartesian atom positions in bohr.
        pseudopotential: Exact extracted GTH path.
        scratch: Caller-owned QE scratch directory.
        prefix: Filesystem-safe QE calculation prefix.

    Returns:
        Complete PWscf input text.
    """

    atom_count = int(manifest["system"]["atom_count"])
    positions = np.asarray(positions_bohr, dtype=np.float64)
    if positions.shape != (atom_count, 3) or not np.isfinite(positions).all():
        msg = f"positions must have finite shape ({atom_count}, 3)"
        raise ValueError(msg)
    return _render_pwscf_input(
        settings=settings,
        band_count=int(manifest["system"]["occupied_band_count"]),
        cell_lines=[
            f"{lattice_bohr:.15g} 0.0 0.0",
            f"0.0 {lattice_bohr:.15g} 0.0",
            f"0.0 0.0 {lattice_bohr:.15g}",
        ],
        positions=positions,
        kpoints=_kpoints(settings["kpoint_mesh"]),
        pseudopotential=pseudopotential,
        scratch=scratch,
        prefix=prefix,
    )


def _render_pwscf_input(
    *,
    settings: dict[str, Any],
    band_count: int,
    cell_lines: list[str],
    positions: np.ndarray,
    kpoints: list[tuple[float, float, float, float]],
    pseudopotential: Path,
    scratch: Path,
    prefix: str,
) -> str:
    fft = settings["fft_shape"]
    lines = [
        "&CONTROL",
        "  calculation = 'scf',",
        f"  prefix = '{_fortran_string(prefix)}',",
        f"  pseudo_dir = '{_fortran_string(pseudopotential.parent.resolve())}',",
        f"  outdir = '{_fortran_string(scratch.resolve())}',",
        "  restart_mode = 'from_scratch',",
        "  disk_io = 'none',",
        "  verbosity = 'high',",
        "  tprnfor = .true.,",
        "  tstress = .true.,",
        "/",
        "&SYSTEM",
        "  ibrav = 0,",
        f"  nat = {len(positions)},",
        "  ntyp = 1,",
        f"  nbnd = {band_count},",
        f"  ecutwfc = {settings['ecutwfc_rydberg']:.12g},",
        f"  ecutrho = {settings['ecutrho_rydberg']:.12g},",
        f"  nr1 = {fft[0]}, nr2 = {fft[1]}, nr3 = {fft[2]},",
        f"  nr1s = {fft[0]}, nr2s = {fft[1]}, nr3s = {fft[2]},",
        "  nspin = 1,",
        f"  occupations = '{settings['occupations']}',",
        f"  input_dft = '{settings['input_dft']}',",
        "  nosym = .true.,",
        "  noinv = .true.,",
        "/",
        "&ELECTRONS",
        f"  conv_thr = {settings['conv_thr_rydberg']:.12g},",
        f"  electron_maxstep = {settings['electron_maxstep']},",
        "  diagonalization = 'david',",
        "  mixing_mode = 'plain',",
        f"  mixing_beta = {settings['mixing_beta']:.12g},",
        "  startingpot = 'atomic',",
        "  startingwfc = 'random',",
        "/",
        "ATOMIC_SPECIES",
        f"Si 28.0855 {pseudopotential.name}",
        "CELL_PARAMETERS bohr",
        *cell_lines,
        "ATOMIC_POSITIONS bohr",
    ]
    lines.extend(f"Si {row[0]:.15g} {row[1]:.15g} {row[2]:.15g}" for row in positions)
    lines.extend(["K_POINTS crystal", str(len(kpoints))])
    lines.extend(f"{x:.15g} {y:.15g} {z:.15g} {weight:.15g}" for x, y, z, weight in kpoints)
    return "\n".join(lines) + "\n"


def render_silicon_oncv_input(
    case_id: str,
    *,
    scratch: Path,
    upf: str | Path | None = None,
) -> str:
    """Render the PWscf input for one matched two-atom ONCV case.

    Args:
        case_id: Case name from `CASE_IDS`.
        scratch: Directory that QE will use for temporary data. It is not
            created here.
        upf: Explicit UPF path. Defaults to the pinned reference input.

    Returns:
        Complete PWscf input text.

    Raises:
        ValueError: If the case is unknown or the UPF bytes differ from the
            pinned file.
        FileNotFoundError: If the UPF does not exist.
    """

    case = silicon_oncv_case(case_id)
    return _render_pwscf_input(
        settings={
            "fft_shape": FFT_SHAPE,
            "ecutwfc_rydberg": CUTOFF_HARTREE / RYDBERG_TO_HARTREE,
            "ecutrho_rydberg": 4.0 * CUTOFF_HARTREE / RYDBERG_TO_HARTREE,
            "conv_thr_rydberg": ONCV_CONV_THR_RYDBERG,
            "electron_maxstep": 100,
            "mixing_beta": 0.7,
            "occupations": "fixed",
            "input_dft": "PBE",
        },
        band_count=OCCUPIED_BAND_COUNT,
        cell_lines=[f"{x:.15g} {y:.15g} {z:.15g}" for x, y, z in case.cell_bohr],
        positions=case.positions_bohr,
        kpoints=[(*point.vector, point.weight) for point in silicon_oncv_kpoint_mesh().points],
        pseudopotential=silicon_oncv_upf_path(upf),
        scratch=scratch,
        prefix=f"si_oncv_{case_id}",
    )


def _job_lines(output: str) -> dict[str, re.Match[str]]:
    found: dict[str, re.Match[str]] = {}
    position = 0
    for name, pattern in _JOB_LINES.items():
        matches = list(re.finditer(rf"(?m)^[ \t]*{pattern}", output))
        if not matches:
            raise ValueError(f"QE {name} is missing")
        if len(matches) > 1:
            raise ValueError(f"QE {name} appears {len(matches)} times in a single-point output")
        if matches[0].start() < position:
            raise ValueError(f"QE {name} is out of order")
        position = matches[0].end()
        found[name] = matches[0]
    return found


def _printed_number(text: str, name: str, unit: str = "") -> float:
    match = re.fullmatch(rf"\s*({_NUMBER})\s*{unit}\s*", text)
    if match is None or not math.isfinite(_float(match[1])):
        raise ValueError(f"QE {name} is not a finite number")
    return _float(match[1])


def _rows_below(output: str, heading: re.Match[str], row: str) -> list[tuple[str, ...]]:
    # High verbosity prints every contribution after the total, so the first other line ends it.
    rows = []
    for line in output[heading.end() :].lstrip().splitlines():
        match = re.fullmatch(row, line)
        if match is None:
            break
        rows.append(match.groups())
    return rows


def parse_qe_output(output: str, *, atom_count: int) -> dict[str, Any]:
    """Parse the output of one complete PWscf single-point job into normalized units.

    Args:
        output: PWscf standard output text.
        atom_count: Exact expected atom count.

    Returns:
        Normalized version, convergence, energy, force, and stress payload.

    Raises:
        ValueError: If a required value is absent, damaged or non-finite, if the
            SCF did not reach its threshold, or if the text holds parts of
            several jobs or ionic steps.
    """

    if "convergence NOT achieved" in output:
        raise ValueError("QE SCF did not converge")
    job = _job_lines(output)
    declared_counts = re.findall(r"number of atoms/cell\s*=(.*)", output)
    if any(count.strip() != str(atom_count) for count in declared_counts):
        raise ValueError(f"QE output does not describe {atom_count} atoms")
    energy = _printed_number(job["total energy"][1], "total energy", "Ry")
    # The final accuracy follows the final energy. Earlier ones belong to other iterations.
    accuracies = re.findall(
        r"estimated scf accuracy\s*<(.*)",
        output[job["total energy"].end() : job["SCF convergence"].start()],
    )
    if len(accuracies) != 1:
        raise ValueError("QE final scf accuracy is missing")
    accuracy = _printed_number(accuracies[0], "final scf accuracy", "Ry")
    threshold = _printed_number(job["convergence threshold"][1], "convergence threshold")
    iterations = int(job["SCF convergence"][1])
    # With scf_must_converge = .false. QE reports convergence after any last iteration.
    if not (0.0 <= accuracy <= threshold and threshold > 0.0 and iterations > 0):
        raise ValueError("QE SCF did not converge to its own threshold")

    vector = r"\s+".join([f"({_NUMBER})"] * 3)
    force_row = rf"\s*atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*{vector}\s*"
    force_rows = _rows_below(output, job["force array"], force_row)
    if not force_rows:
        raise ValueError("QE complete force array is missing")
    if [int(row[0]) for row in force_rows] != list(range(1, atom_count + 1)):
        raise ValueError("QE force atom ordering is incomplete")
    forces = np.asarray([[_float(value) for value in row[1:]] for row in force_rows])
    # Each stress row holds three values in Ry/bohr^3 and the same three in kbar.
    stress_rows = _rows_below(output, job["stress tensor"], rf"\s*{vector}\s+{vector}\s*")
    if len(stress_rows) != 3:
        raise ValueError("QE complete stress tensor is missing")
    stress = np.asarray([[_float(value) for value in row[:3]] for row in stress_rows])
    energy_hartree = energy * RYDBERG_TO_HARTREE
    forces_hartree_per_bohr = forces * RYDBERG_TO_HARTREE
    stress_gpa = stress * RYDBERG_PER_BOHR3_TO_GPA
    if not (
        np.isfinite(energy_hartree)
        and np.isfinite(forces_hartree_per_bohr).all()
        and np.isfinite(stress_gpa).all()
    ):
        raise ValueError("QE output contains non-finite normalized values")
    return {
        "qe_version": job["version"][1],
        "converged": True,
        "complete": True,
        "iterations": iterations,
        "estimated_scf_accuracy_rydberg": accuracy,
        "total_energy_hartree": energy_hartree,
        "forces_hartree_per_bohr": forces_hartree_per_bohr.tolist(),
        "stress_gpa": stress_gpa.tolist(),
    }


def parse_silicon_oncv_output(output: str, *, case_id: str) -> dict[str, Any]:
    """Parse one PWscf output after checking that it belongs to an ONCV case.

    The stress keeps the QE sign, in which compression is positive. The native
    periodic stress uses the same sign. QE also subtracts the mean force from
    every atom, so remove the native net force before comparing.

    Args:
        output: PWscf standard output text from one single-point calculation.
        case_id: Case name from `CASE_IDS`.

    Returns:
        Payload from :func:`parse_qe_output` with its target and case names.

    Raises:
        ValueError: If the output is incomplete or describes another
            pseudopotential, geometry or numerical setting.
    """

    case = silicon_oncv_case(case_id)
    alat = float(np.linalg.norm(case.cell_bohr[0]))
    ecutwfc = CUTOFF_HARTREE / RYDBERG_TO_HARTREE
    vector = rf"\(\s*({_NUMBER})\s+({_NUMBER})\s+({_NUMBER})\s*\)"
    # The expected rows start with the numbers that QE prints for sites, axes and k points.
    # QE weights sum to 2 without spin polarization. The native weights sum to 1.
    kpoints = [
        (index, *point.vector, 2.0 * point.weight)
        for index, point in enumerate(silicon_oncv_kpoint_mesh().points, start=1)
    ]
    axes = [(index, *row) for index, row in enumerate(case.cell_bohr / alat, start=1)]
    sites = [(index, index, *row) for index, row in enumerate(case.positions_bohr / alat, start=1)]
    # Tolerances cover the printed digits only. Exact values use zero.
    checks = (
        ("atom count", r"atoms/cell\s*=\s*(\d+)", 2, 0.0),
        ("electron count", rf"number of electrons\s*=\s*({_NUMBER})", ELECTRON_COUNT, 0.0),
        ("band count", r"Kohn-Sham states\s*=\s*(\d+)", OCCUPIED_BAND_COUNT, 0.0),
        ("wavefunction cutoff", rf"kinetic-energy cutoff\s*=\s*({_NUMBER})", ecutwfc, 0.0),
        ("density cutoff", rf"density cutoff\s*=\s*({_NUMBER})", 4.0 * ecutwfc, 0.0),
        (
            "convergence threshold",
            rf"convergence threshold\s*=\s*({_NUMBER})",
            ONCV_CONV_THR_RYDBERG,
            0.0,
        ),
        (
            "FFT grid",
            r"FFT dimensions:\s*\(\s*(\d+),\s*(\d+),\s*(\d+)\)",
            FFT_SHAPE,
            0.0,
        ),
        # Smearing or tetrahedra would add text after the count.
        (
            "k-point count or occupations",
            r"(?m)number of k points=\s*(\d+)\s*$",
            len(kpoints),
            0.0,
        ),
        (
            "k points",
            rf"\bk\(\s*(\d+)\)\s*=\s*{vector},\s*wk\s*=\s*({_NUMBER})",
            kpoints,
            1e-7,
        ),
        ("lattice scale", rf"celldm\(1\)\s*=\s*({_NUMBER})", alat, 1e-6),
        ("cell", rf"\ba\((\d)\)\s*=\s*{vector}", axes, 1e-6),
        ("positions", rf"(\d+)\s+\S+\s+tau\(\s*(\d+)\)\s*=\s*{vector}", sites, 1e-7),
    )
    mismatches = []
    if re.findall(r"MD5 check sum:\s*([0-9a-f]{32})", output) != [UPF_MD5]:
        mismatches.append("pseudopotential")
    # QE prints the functional once more when the input sets input_dft.
    labels = re.findall(r"Exchange-correlation\s*=\s*(.+)", output)
    pbe = (["PBE"], ["SLA", "PW", "PBX", "PBC"])
    if not labels or any(label.split() not in pbe for label in labels):
        mismatches.append("functional")
    # High verbosity prints atoms and k points in Cartesian, then crystal coordinates.
    sections = {
        "positions": output.partition("cryst. coord.")[0],
        "k points": output.rpartition("cryst. coord.")[2],
    }
    if re.findall(r"(\S+)\s+tau\(", sections["positions"]) != ["Si", "Si"]:
        mismatches.append("species")
    for name, pattern, expected, tolerance in checks:
        matches = re.findall(pattern, sections.get(name, output))
        found = np.asarray([_float(value) for value in np.ravel(matches)])
        target = np.asarray(expected, dtype=np.float64).ravel()
        if found.shape != target.shape or np.max(np.abs(found - target)) > tolerance:
            mismatches.append(name)
    if mismatches:
        msg = f"QE output does not match ONCV case {case_id!r}: {', '.join(mismatches)}"
        raise ValueError(msg)
    return {
        **parse_qe_output(output, atom_count=2),
        "target_id": TARGET_ID,
        "case_id": case_id,
    }


def parse_silicon_oncv_record(output_bytes: bytes, *, case_id: str) -> dict[str, Any]:
    """Parse raw PWscf output bytes into a source-bound ONCV comparison record.

    Args:
        output_bytes: Exact raw bytes of one finished PWscf output file.
        case_id: Case name from `CASE_IDS`.

    Returns:
        Normalized QE ONCV case record with ``output_sha256``, pinned UPF
        digests, canonical settings, and force/stress conventions for
        `compare_silicon_oncv_cases`.

    Raises:
        ValueError: If the output fails any ONCV identity, geometry,
            convergence, force, or stress check.
    """

    parsed = parse_silicon_oncv_output(output_bytes.decode(), case_id=case_id)
    return {
        **parsed,
        "schema_version": ONCV_QE_RECORD_SCHEMA,
        "output_sha256": hashlib.sha256(output_bytes).hexdigest(),
        "pseudopotential_md5": UPF_MD5,
        "pseudopotential_sha256": UPF_SHA256,
        "settings": silicon_oncv_settings(),
        "stress_sign_convention": "compression-positive",
        "force_convention": "mean-subtracted",
    }


def _geometry_cases(manifest: dict[str, Any]) -> dict[str, Any]:
    fractional = np.asarray(manifest["system"]["fractional_positions"], dtype=np.float64)
    equilibrium_angstrom = float(manifest["system"]["lattice_constant_angstrom"])
    equilibrium_bohr = equilibrium_angstrom * ANGSTROM_TO_BOHR
    equilibrium_positions = equilibrium_bohr * fractional
    displaced = equilibrium_positions.copy()
    displaced_case = manifest["cases"]["displaced_atom"]
    displaced[int(displaced_case["atom_index"]), int(displaced_case["axis"])] += (
        float(displaced_case["offset_angstrom"]) * ANGSTROM_TO_BOHR
    )
    cases: dict[str, Any] = {
        "equilibrium": {
            "lattice_bohr": equilibrium_bohr,
            "positions_bohr": equilibrium_positions,
        },
        "displaced_atom": {
            "lattice_bohr": equilibrium_bohr,
            "positions_bohr": displaced,
        },
    }
    for case_id in ("strain_minus", "strain_plus"):
        strain = float(manifest["cases"][case_id]["isotropic_strain"])
        lattice = equilibrium_bohr * (1.0 + strain)
        cases[case_id] = {
            "lattice_bohr": lattice,
            "positions_bohr": lattice * fractional,
        }
    cases["volume_scan"] = [
        {
            "lattice_constant_angstrom": float(lattice_angstrom),
            "lattice_bohr": float(lattice_angstrom) * ANGSTROM_TO_BOHR,
            "positions_bohr": float(lattice_angstrom) * ANGSTROM_TO_BOHR * fractional,
        }
        for lattice_angstrom in manifest["cases"]["volume_scan"]["lattice_constants_angstrom"]
    ]
    return cases


def _resolve_executable(value: str | Path) -> Path | None:
    raw = str(value)
    candidate = Path(raw).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    resolved = shutil.which(raw)
    if resolved is None:
        return None
    return Path(resolved).resolve()


def _run_case(
    *,
    executable: Path,
    manifest: dict[str, Any],
    settings: dict[str, Any],
    pseudopotential: Path,
    case_root: Path,
    case_id: str,
    lattice_bohr: float,
    positions_bohr: np.ndarray,
    timeout_seconds: float,
) -> dict[str, Any]:
    case_root.mkdir(parents=True, exist_ok=True)
    scratch = case_root / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    input_path = case_root / "input.in"
    output_path = case_root / "output.out"
    prefix = re.sub(r"[^A-Za-z0-9_]", "_", f"si_{case_id}")
    input_text = render_qe_input(
        manifest=manifest,
        settings=settings,
        lattice_bohr=lattice_bohr,
        positions_bohr=positions_bohr,
        pseudopotential=pseudopotential,
        scratch=scratch,
        prefix=prefix,
    )
    input_path.write_text(input_text)
    command = [str(executable), "-in", str(input_path.resolve())]
    try:
        completed = subprocess.run(
            command,
            cwd=case_root,
            text=True,
            capture_output=True,
            check=False,
            timeout=timeout_seconds,
            env={**os.environ, "LC_ALL": "C"},
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return {
            "case_id": case_id,
            "status": "blocked",
            "complete": False,
            "blocker": f"qe_execution_error:{error}",
            "input": str(input_path),
            "input_sha256": _sha256(input_path),
            "output": str(output_path),
            "command": command,
        }
    output_path.write_text(completed.stdout + completed.stderr)
    if completed.returncode != 0:
        return {
            "case_id": case_id,
            "status": "blocked",
            "complete": False,
            "blocker": f"qe_returncode:{completed.returncode}",
            "input": str(input_path),
            "input_sha256": _sha256(input_path),
            "output": str(output_path),
            "output_sha256": _sha256(output_path),
            "command": command,
            "returncode": completed.returncode,
        }
    try:
        parsed = parse_qe_output(completed.stdout, atom_count=manifest["system"]["atom_count"])
    except ValueError as error:
        return {
            "case_id": case_id,
            "status": "blocked",
            "complete": False,
            "blocker": f"qe_parse_error:{error}",
            "input": str(input_path),
            "input_sha256": _sha256(input_path),
            "output": str(output_path),
            "output_sha256": _sha256(output_path),
            "command": command,
            "returncode": completed.returncode,
        }
    return {
        **parsed,
        "case_id": case_id,
        "status": "converged",
        "lattice_bohr": lattice_bohr,
        "positions_bohr": np.asarray(positions_bohr).tolist(),
        "input": str(input_path),
        "input_sha256": _sha256(input_path),
        "output": str(output_path),
        "output_sha256": _sha256(output_path),
        "command": command,
        "returncode": completed.returncode,
    }


def run_qe_reference(
    *,
    pw_x: str | Path,
    manifest_path: str | Path,
    out: str | Path,
    gth_path: str | Path | None = None,
    timeout_seconds: float = 3600.0,
) -> dict[str, Any]:
    """Run every canonical silicon case with caller-provided PWscf.

    Args:
        pw_x: Explicit PWscf executable path or command name.
        manifest_path: Canonical prepared silicon workload manifest.
        out: Caller-owned QE output directory.
        gth_path: Explicit extracted GTH path. Defaults to the manifest path.
        timeout_seconds: Per-case execution timeout. Defaults to one hour.

    Returns:
        Normalized fresh QE report, including concrete blockers when unavailable.
    """

    inspect_workload(manifest_path)
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    output_root = Path(out)
    output_root.mkdir(parents=True, exist_ok=True)
    report_path = output_root / "reference-report.json"
    pseudopotential = Path(
        manifest["pseudopotential"]["path"] if gth_path is None else gth_path
    ).expanduser()
    executable = _resolve_executable(pw_x)
    base = {
        "schema_version": QE_REPORT_SCHEMA,
        "target_id": manifest["target_id"],
        "manifest": str(manifest_path),
        "manifest_fingerprint": manifest["fingerprint_sha256"],
        "pseudopotential": str(pseudopotential),
        "pseudopotential_sha256": (_sha256(pseudopotential) if pseudopotential.is_file() else None),
        "normalized_units": dict(NORMALIZED_UNITS),
        "settings": qe_settings_from_manifest(manifest),
        "reference_engine": "quantum_espresso_pwscf",
        "reference_engine_role": "reference-only; never a product runtime dependency",
        "requested_pw_x": str(pw_x),
        "resolved_pw_x": str(executable) if executable is not None else None,
        "command": shlex.join(str(value) for value in sys.argv),
        "product_runtime_boundary": {
            "product_runtime": "mlx_atomistic",
            "qe_scope": "caller-run script only",
            "package_dependency": False,
        },
    }
    blockers = []
    if executable is None:
        blockers.append("pw_x_not_found")
    if not pseudopotential.is_file():
        blockers.append("gth_not_found")
    elif _sha256(pseudopotential) != manifest["pseudopotential"]["sha256"]:
        blockers.append("gth_hash_mismatch")
    if blockers:
        report = {
            **base,
            "status": "blocked",
            "complete": False,
            "blockers": blockers,
            "cases": {},
        }
        report_path.write_bytes(_canonical_json(report))
        return report

    assert executable is not None
    settings = base["settings"]
    geometries = _geometry_cases(manifest)
    cases = {}
    for case_id in ("equilibrium", "displaced_atom", "strain_minus", "strain_plus"):
        geometry = geometries[case_id]
        cases[case_id] = _run_case(
            executable=executable,
            manifest=manifest,
            settings=settings,
            pseudopotential=pseudopotential,
            case_root=output_root / case_id,
            case_id=case_id,
            lattice_bohr=geometry["lattice_bohr"],
            positions_bohr=geometry["positions_bohr"],
            timeout_seconds=timeout_seconds,
        )
        if cases[case_id]["complete"] is not True:
            blockers.append(f"case_blocked:{case_id}:{cases[case_id]['blocker']}")
            break

    if not blockers:
        volume_rows = []
        for index, geometry in enumerate(geometries["volume_scan"]):
            row = _run_case(
                executable=executable,
                manifest=manifest,
                settings=settings,
                pseudopotential=pseudopotential,
                case_root=output_root / "volume_scan" / f"point-{index:02d}",
                case_id=f"volume_scan_{index}",
                lattice_bohr=geometry["lattice_bohr"],
                positions_bohr=geometry["positions_bohr"],
                timeout_seconds=timeout_seconds,
            )
            row["lattice_constant_angstrom"] = geometry["lattice_constant_angstrom"]
            volume_rows.append(row)
            if row["complete"] is not True:
                blockers.append(f"case_blocked:volume_scan_{index}:{row['blocker']}")
                break
        if not blockers:
            lattice = [row["lattice_constant_angstrom"] for row in volume_rows]
            energies = [row["total_energy_hartree"] for row in volume_rows]
            fit = fit_lattice_curve(lattice, energies)
            cases["volume_scan"] = {
                "status": "complete" if fit["status"] == "ok" else "blocked",
                "complete": fit["status"] == "ok" and len(volume_rows) == 7,
                "rows": volume_rows,
                "lattice_constants_angstrom": lattice,
                "energies_hartree": energies,
                "fit": fit,
            }
            if cases["volume_scan"]["complete"] is not True:
                blockers.append("qe_lattice_fit_blocked")
        else:
            cases["volume_scan"] = {
                "status": "blocked",
                "complete": False,
                "rows": volume_rows,
            }

    versions = {
        case["qe_version"]
        for case in cases.values()
        if isinstance(case, dict) and "qe_version" in case
    }
    if "volume_scan" in cases:
        versions.update(
            row["qe_version"] for row in cases["volume_scan"].get("rows", []) if "qe_version" in row
        )
    if len(versions) > 1:
        blockers.append("qe_version_changed_within_run")
    report = {
        **base,
        "status": "ran" if not blockers else "blocked",
        "blockers": blockers,
        "qe_version": next(iter(versions)) if len(versions) == 1 else None,
        "pw_x_sha256": _sha256(executable),
        "cases": cases,
        "complete": not blockers and set(cases) == set(manifest["cases"]),
    }
    report_path.write_bytes(_canonical_json(report))
    return report


def main(argv: list[str] | None = None) -> None:
    """Run the GTH reference, or prepare and check one ONCV case.

    Args:
        argv: Optional argument vector. Defaults to process arguments.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pw-x")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--gth", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--timeout-seconds", type=float, default=3600.0)
    parser.add_argument("--json", action="store_true")
    oncv = parser.add_argument_group("two-atom ONCV preparation, runs nothing")
    oncv.add_argument("--oncv-case", choices=CASE_IDS, help="print the input for this case")
    oncv.add_argument("--upf", type=Path, help="UPF path, checked against the pinned SHA-256")
    oncv.add_argument(
        "--qe-output",
        type=Path,
        help="check this finished output for the case and print its values as JSON",
    )
    args = parser.parse_args(argv)
    gth_arguments = {"--pw-x": args.pw_x, "--manifest": args.manifest, "--out": args.out}
    if args.oncv_case is not None:
        gth_arguments["--gth"] = args.gth
        used = [name for name, value in gth_arguments.items() if value is not None]
        if used:
            parser.error(f"--oncv-case cannot be combined with {', '.join(used)}")
        if args.qe_output is not None:
            content = args.qe_output.read_bytes()
            payload = parse_silicon_oncv_output(content.decode(), case_id=args.oncv_case)
            payload["output_sha256"] = hashlib.sha256(content).hexdigest()
            print(json.dumps(payload, indent=2, sort_keys=True))
            return
        scratch = Path("results/qe-silicon-oncv")
        print(render_silicon_oncv_input(args.oncv_case, scratch=scratch, upf=args.upf), end="")
        return
    if args.upf is not None or args.qe_output is not None:
        parser.error("--upf and --qe-output need --oncv-case")
    missing = [name for name, value in gth_arguments.items() if value is None]
    if missing:
        parser.error(f"the following arguments are required: {', '.join(missing)}")
    payload = run_qe_reference(
        pw_x=args.pw_x,
        manifest_path=args.manifest,
        gth_path=args.gth,
        out=args.out,
        timeout_seconds=args.timeout_seconds,
    )
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    print(f"status={payload['status']} report={args.out / 'reference-report.json'}")


if __name__ == "__main__":
    main()
