"""Matched inputs for a two-atom silicon ONCV PBE comparison.

These cases define one primitive diamond cell for the native periodic solver
and for an external plane-wave reference. They prepare inputs only. The cutoff,
FFT grid and k-point mesh are starting values, and their convergence has not
been established.

The workload is separate from the eight-atom GTH silicon workload in
`dft_silicon`. The two use different cells and pseudopotentials, so their
energies, forces and stresses must never be compared with each other.

All lengths and strains are binary fractions. The float32 native cell, the
float64 positions and the decimal reference input therefore hold identical
values.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mlx_atomistic.benchmarks._reference_inputs import (
    resolve_reference_input,
    verify_file_against_asset,
)
from mlx_atomistic.benchmarks.dft_silicon_bands import silicon_primitive_cell
from mlx_atomistic.dft import (
    MonkhorstPackGrid,
    PBEExchangeCorrelation,
    PeriodicDFTSystem,
    PeriodicForceResult,
    PeriodicSCFConfig,
    PeriodicSCFResult,
    PeriodicStressResult,
    ProductionPBEExchangeCorrelation,
    PseudopotentialData,
    periodic_analytic_stress,
    periodic_scf_calculation_contract,
    periodic_scf_forces,
)
from mlx_atomistic.dft._periodic_artifact_contracts import _calculation_fingerprint
from mlx_atomistic.dft._pseudopotential_identity import _pseudopotential_fingerprint
from mlx_atomistic.dft.xc import ExchangeCorrelationFunctional

TARGET_ID = "silicon-primitive-diamond-oncv-pbe"
WORKLOAD_KIND = "two-atom-primitive-oncv-pbe"
UPF_ASSET_ID = "qe/7.5/Si_ONCV_PBE-1.1.upf"
UPF_SHA256 = "d66fa1bb73367f9a2fc34286ecd0876fa1c8c79b25f3b12b30b5b8dc2164148c"
UPF_MD5 = "8e512d7f7d6072c32a95e3e61f844fc4"
UPF_FINGERPRINT = "b2b7d0102583872a746964a94d2720c0d19f064d540448a02e95108b2dfd38f7"
CASE_SYSTEM_FINGERPRINTS: dict[str, str] = {
    "reference": "983554ac0a5a1440c1baf7c556b0784ce8ec50faeffed26f2a93585635e3d28f",
    "displaced": "bd43c3ab88fdc8da2bca0736ac2d54c116f81144061c22d8e4eaef72b8fdf4b6",
    "strained": "ae4c1c9ca7af8ff97970c76bc35f8b7441489c32f77eb26837385b4db8ca232e",
}
ONCV_NATIVE_RECORD_SCHEMA = "mlx-atomistic.dft-silicon-oncv-native-case.v1"
ONCV_QE_RECORD_SCHEMA = "mlx-atomistic.dft-silicon-oncv-qe-case.v1"
ONCV_COMPARISON_SCHEMA = "mlx-atomistic.dft-silicon-oncv-comparison.v1"

HARTREE_TO_EV = 27.211386245988
HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM = 51.422067476325886
HARTREE_PER_BOHR3_TO_GPA = 29421.02648438959
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_QE_MEAN_FORCE_LIMIT_EV_PER_ANGSTROM = 1.0e-3

ONCV_UNITS = {
    "total_energy": "hartree",
    "relative_energy": "mev/atom",
    "force": "hartree/bohr",
    "force_difference": "ev/angstrom",
    "stress": "gpa",
}
ONCV_STRESS_SIGN_CONVENTIONS = {
    "native": "compression-positive",
    "qe": "compression-positive",
    "comparison": "compression-positive",
}
ONCV_FORCE_CONVENTIONS = {
    "native_raw": "unsubtracted",
    "native_compared": "mean-subtracted",
    "qe": "mean-subtracted",
}

LATTICE_BOHR = 10.25
FRACTIONAL_POSITIONS = ((0.0, 0.0, 0.0), (0.25, 0.25, 0.25))
SECOND_ATOM_DISPLACEMENT_BOHR = (1.0 / 16.0, -1.0 / 32.0, 1.0 / 64.0)
SYMMETRIC_STRAIN = (
    (3.0 / 512.0, 1.0 / 512.0, -2.0 / 512.0),
    (1.0 / 512.0, -1.0 / 512.0, 2.0 / 512.0),
    (-2.0 / 512.0, 2.0 / 512.0, 1.0 / 512.0),
)

CUTOFF_HARTREE = 20.0
FFT_SHAPE = (32, 32, 32)
KPOINT_MESH = (4, 4, 4)
ELECTRON_COUNT = 8
OCCUPIED_BAND_COUNT = 4

CASE_IDS = ("reference", "displaced", "strained")


@dataclass(frozen=True)
class SiliconOncvCase:
    """Hold one matched two-atom geometry in bohr.

    Args:
        case_id: One value from `CASE_IDS`.
        cell_bohr: Direct lattice vectors as rows.
        positions_bohr: Cartesian positions with one row per atom.
    """

    case_id: str
    cell_bohr: np.ndarray
    positions_bohr: np.ndarray


def silicon_oncv_case(case_id: str) -> SiliconOncvCase:
    """Build one matched silicon geometry.

    Args:
        case_id: ``"reference"`` for the ideal crystal, ``"displaced"`` to move
            the second atom, or ``"strained"`` to apply a symmetric strain at
            fixed fractional coordinates.

    Returns:
        Cell rows and Cartesian positions in bohr.

    Raises:
        ValueError: If ``case_id`` is unknown.
    """

    if case_id not in CASE_IDS:
        msg = f"unknown silicon ONCV case {case_id!r}. Choose one of {', '.join(CASE_IDS)}"
        raise ValueError(msg)
    cell = silicon_primitive_cell(LATTICE_BOHR)
    if case_id == "strained":
        cell = cell @ (np.eye(3) + np.asarray(SYMMETRIC_STRAIN))
    positions = np.asarray(FRACTIONAL_POSITIONS) @ cell
    if case_id == "displaced":
        positions[1] += SECOND_ATOM_DISPLACEMENT_BOHR
    return SiliconOncvCase(case_id, cell, positions)


def silicon_oncv_kpoint_mesh() -> MonkhorstPackGrid:
    """Return the explicit full mesh shared by both programs.

    Returns:
        Reduced k points with equal weights and no symmetry reduction.
    """

    return MonkhorstPackGrid(KPOINT_MESH)


def silicon_oncv_upf_path(path: str | Path | None = None) -> Path:
    """Return the pinned UPF after checking its size and SHA-256.

    Args:
        path: Explicit file to check. Defaults to the materialized reference
            input.

    Returns:
        Path to the verified file.

    Raises:
        ReferenceInputMissingError: If the file does not exist.
        ReferenceInputIntegrityError: If the bytes differ from the pinned file.
    """

    if path is None:
        return resolve_reference_input(UPF_ASSET_ID)
    return verify_file_against_asset(path, UPF_ASSET_ID)


def silicon_oncv_system(
    case: SiliconOncvCase,
    pseudopotential: PseudopotentialData,
) -> PeriodicDFTSystem:
    """Build the native periodic system for one matched case.

    Args:
        case: Geometry from `silicon_oncv_case`.
        pseudopotential: Data read from the file that `silicon_oncv_upf_path`
            verified.

    Returns:
        Native system with the shared cell, positions, FFT grid and electrons.

    Raises:
        ValueError: If the pseudopotential is not a scalar norm-conserving PBE
            silicon UPF with four valence electrons and no core correction.
    """

    metadata = pseudopotential.metadata or {}
    if not (
        pseudopotential.periodic_upf_compatible
        and pseudopotential.element.strip() == "Si"
        and pseudopotential.valence_charge * len(case.positions_bohr) == ELECTRON_COUNT
        and str(metadata.get("functional", "")).strip().upper() == "PBE"
    ):
        msg = (
            "silicon ONCV cases need a scalar norm-conserving PBE silicon UPF with "
            "four valence electrons and no core correction"
        )
        raise ValueError(msg)
    return PeriodicDFTSystem(
        case.cell_bohr,
        FFT_SHAPE,
        case.positions_bohr,
        pseudopotential,
        electron_count=ELECTRON_COUNT,
    )


@dataclass(frozen=True)
class SiliconOncvTolerances:
    """Acceptance tolerances for matched two-atom silicon ONCV parity.

    Attributes:
        relative_energy_mev_per_atom: Maximum absolute error in relative
            energies ``E(case) - E(reference)`` per atom in meV/atom.
        force_rms_ev_per_angstrom: Maximum RMS error across mean-subtracted
            atomic force components in eV/Angstrom.
        force_max_component_ev_per_angstrom: Maximum absolute error across
            mean-subtracted atomic force components in eV/Angstrom.
        native_net_force_ev_per_angstrom: Maximum norm of the raw native net
            force in eV/Angstrom before matching QE's mean-force subtraction.
        stress_max_component_gpa: Maximum absolute error across all nine
            components of the compression-positive stress tensor in GPa.
        stress_symmetry_gpa: Maximum asymmetry ``max(|sigma - sigma.T|)`` in
            GPa accepted for either stress tensor.
    """

    relative_energy_mev_per_atom: float = 1.0
    force_rms_ev_per_angstrom: float = 0.02
    force_max_component_ev_per_angstrom: float = 0.05
    native_net_force_ev_per_angstrom: float = 0.05
    stress_max_component_gpa: float = 0.5
    stress_symmetry_gpa: float = 1.0e-3

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(float(value))
                or float(value) <= 0.0
            ):
                raise ValueError(f"{name} must be a finite positive real number")


def silicon_oncv_settings() -> dict[str, Any]:
    """Return canonical numerical settings for the two-atom ONCV workload.

    Returns:
        Dictionary identifying cell size, cutoffs, grid, k-mesh, functional,
        and pinned UPF digests for ``TARGET_ID``.
    """

    return {
        "target_id": TARGET_ID,
        "workload_kind": WORKLOAD_KIND,
        "atom_count": len(FRACTIONAL_POSITIONS),
        "electron_count": ELECTRON_COUNT,
        "occupied_band_count": OCCUPIED_BAND_COUNT,
        "cutoff_hartree": CUTOFF_HARTREE,
        "fft_shape": list(FFT_SHAPE),
        "kpoint_mesh": list(KPOINT_MESH),
        "functional": "PBE",
        "pseudopotential_asset_id": UPF_ASSET_ID,
        "pseudopotential_sha256": UPF_SHA256,
        "pseudopotential_md5": UPF_MD5,
    }


def _verify_oncv_scf_result(
    case_id: str,
    system: PeriodicDFTSystem,
    scf_result: PeriodicSCFResult,
    xc_functional: ExchangeCorrelationFunctional | None,
    scf_config: PeriodicSCFConfig | None,
) -> bool:
    if not isinstance(system, PeriodicDFTSystem):
        raise TypeError("system must be a PeriodicDFTSystem")
    if not isinstance(scf_result, PeriodicSCFResult):
        raise TypeError("scf_result must be a PeriodicSCFResult")
    if not system.is_homogeneous:
        raise ValueError("silicon ONCV cases require one shared silicon UPF across both ions")
    expected_system = silicon_oncv_system(silicon_oncv_case(case_id), system.pseudopotential)
    if system.fingerprint != expected_system.fingerprint:
        raise ValueError(f"system does not match silicon ONCV case {case_id!r}")
    if _pseudopotential_fingerprint(system.pseudopotential) != UPF_FINGERPRINT:
        raise ValueError("system pseudopotential does not match pinned silicon ONCV UPF content")
    if system.fingerprint != CASE_SYSTEM_FINGERPRINTS[case_id]:
        raise ValueError(f"system fingerprint does not match pinned ONCV case {case_id!r}")
    if xc_functional is not None and not isinstance(
        xc_functional, (PBEExchangeCorrelation, ProductionPBEExchangeCorrelation)
    ):
        raise ValueError("silicon ONCV cases require a PBE exchange-correlation functional")
    if type(scf_result.converged) is not bool:
        raise TypeError("scf_result.converged must be a bool")
    if not scf_result.converged:
        raise ValueError("silicon ONCV native record requires a converged SCF result")
    if scf_result.status != "converged":
        raise ValueError("silicon ONCV native record requires scf_result.status == 'converged'")
    if type(scf_result.iterations) is not int or scf_result.iterations <= 0:
        raise ValueError("scf_result.iterations must be a positive integer")
    if scf_result.system_fingerprint != system.fingerprint:
        raise ValueError("scf_result does not match the silicon ONCV system fingerprint")
    if scf_result.smearing_width_hartree is not None:
        raise ValueError("silicon ONCV cases require fixed occupations without smearing")
    if scf_result.spin_channels:
        raise ValueError("silicon ONCV cases require spin-unpolarized SCF")
    if scf_result.point_group_symmetry_reduced:
        raise ValueError("silicon ONCV cases require nosym (no point-group symmetry reduction)")
    if not np.isclose(scf_result.electron_count, ELECTRON_COUNT, rtol=0.0, atol=1.0e-4):
        raise ValueError("scf_result electron_count does not match silicon ONCV")
    if tuple(scf_result.density.shape) != FFT_SHAPE:
        raise ValueError("scf_result density shape does not match silicon ONCV FFT_SHAPE")
    expected_points = silicon_oncv_kpoint_mesh().points
    if len(scf_result.kpoints) != len(expected_points):
        raise ValueError("scf_result k-point count does not match silicon ONCV mesh")
    expected_cell = np.asarray(system.grid.cell.matrix, dtype=np.float64)
    for point, expected_point in zip(scf_result.kpoints, expected_points, strict=True):
        if not np.allclose(point.reduced_kpoint, expected_point.vector, atol=1.0e-12, rtol=0.0):
            raise ValueError("scf_result k-point vectors do not match silicon ONCV mesh")
        if not np.isclose(point.weight, expected_point.weight, atol=1.0e-12, rtol=0.0):
            raise ValueError("scf_result k-point weights do not match silicon ONCV mesh")
        if not np.isclose(point.basis.cutoff_hartree, CUTOFF_HARTREE, atol=1.0e-12, rtol=0.0):
            raise ValueError("scf_result cutoff does not match silicon ONCV CUTOFF_HARTREE")
        if tuple(point.basis.grid.shape) != FFT_SHAPE:
            raise ValueError("scf_result k-point FFT grid does not match silicon ONCV FFT_SHAPE")
        if not np.array_equal(
            np.asarray(point.basis.grid.cell.matrix, dtype=np.float64), expected_cell
        ):
            raise ValueError("scf_result k-point cell does not match silicon ONCV case")
        if int(point.eigen.eigenvalues.shape[0]) != OCCUPIED_BAND_COUNT:
            raise ValueError(
                "scf_result band count does not match silicon ONCV OCCUPIED_BAND_COUNT"
            )
    if scf_config is not None:
        if not isinstance(scf_config, PeriodicSCFConfig):
            raise TypeError("scf_config must be a PeriodicSCFConfig or None")
        if scf_config.spin is not None:
            raise ValueError("silicon ONCV cases require spin-unpolarized SCF")
        if scf_config.smearing is not None:
            raise ValueError("silicon ONCV cases require fixed occupations without smearing")
    calc_fp = scf_result._artifact_calculation_fingerprint
    if scf_config is not None and calc_fp is not None:
        pbe_xc = ProductionPBEExchangeCorrelation() if xc_functional is None else xc_functional
        expected_contract = periodic_scf_calculation_contract(
            system,
            cutoff_hartree=CUTOFF_HARTREE,
            kpoint_mesh=silicon_oncv_kpoint_mesh(),
            n_bands=OCCUPIED_BAND_COUNT,
            config=scf_config,
            xc_functional=pbe_xc,
        )
        if calc_fp != _calculation_fingerprint(expected_contract):
            raise ValueError("scf_result calculation fingerprint does not match PBE ONCV contract")
        return True
    return False


def silicon_oncv_native_case_record(
    case_id: str,
    *,
    system: PeriodicDFTSystem,
    scf_result: PeriodicSCFResult,
    pseudopotential_sha256: str,
    stress_result: PeriodicStressResult | None = None,
    xc_functional: ExchangeCorrelationFunctional | None = None,
    scf_config: PeriodicSCFConfig | None = None,
) -> dict[str, Any]:
    """Build a reference-bound native ONCV case record from one converged SCF state.

    Verifies that ``system`` and ``scf_result`` match the pinned geometry,
    parsed UPF content fingerprint, FFT grid, cutoff, k-point mesh, band count,
    spin/occupation settings, and UPF SHA-256 for ``case_id``. Forces are
    derived directly from ``(system, scf_result)`` via `periodic_scf_forces`.
    If ``stress_result`` is supplied, it must be a symmetric
    `PeriodicStressResult` bound to the exact same ``scf_result`` instance,
    otherwise it is derived via `periodic_analytic_stress`.

    A bare `PeriodicSCFResult` does not embed the exchange-correlation
    functional label. ``scf_functional_verified`` is therefore ``True`` only
    when ``scf_config`` and ``scf_result._artifact_calculation_fingerprint``
    are both supplied and match the PBE calculation contract.

    Args:
        case_id: Case name from `CASE_IDS`.
        system: Native periodic system built for ``case_id``.
        scf_result: Converged native periodic SCF result for ``system``.
        pseudopotential_sha256: Verified SHA-256 hex digest of the pinned UPF.
        stress_result: Optional symmetric `PeriodicStressResult` already
            computed from ``scf_result``.
        xc_functional: Optional PBE functional used for SCF and stress.
        scf_config: Optional `PeriodicSCFConfig` to verify
            ``scf_result._artifact_calculation_fingerprint`` against PBE.

    Returns:
        Normalized native case record for `compare_silicon_oncv_cases`.

    Raises:
        TypeError: If ``system``, ``scf_result``, ``stress_result``, or
            ``scf_result.converged`` has an invalid type.
        ValueError: If ``case_id``, ``pseudopotential_sha256``, parsed UPF
            content, geometry, mesh, cutoff, SCF status/identity, or derivative
            provenance does not match.
    """

    if not isinstance(pseudopotential_sha256, str) or pseudopotential_sha256 != UPF_SHA256:
        raise ValueError("pseudopotential_sha256 does not match pinned silicon ONCV UPF")
    scf_functional_verified = _verify_oncv_scf_result(
        case_id, system, scf_result, xc_functional, scf_config
    )
    force_result = periodic_scf_forces(system, scf_result)
    if not isinstance(force_result, PeriodicForceResult):
        raise TypeError("periodic_scf_forces did not return a PeriodicForceResult")
    if force_result.provenance.get("pseudopotential_format") != "upf":
        raise ValueError("native forces must originate from the UPF force path")
    if stress_result is None:
        stress_result = periodic_analytic_stress(
            system,
            scf_result,
            cutoff_hartree=CUTOFF_HARTREE,
            kpoint_mesh=silicon_oncv_kpoint_mesh(),
            xc_functional=xc_functional,
        )
    else:
        if not isinstance(stress_result, PeriodicStressResult):
            raise TypeError("stress_result must be a PeriodicStressResult or None")
        if stress_result.base_scf is not scf_result:
            raise ValueError("stress_result is not bound to the supplied scf_result")
        if stress_result.config.mode != "symmetric":
            raise ValueError("silicon ONCV comparison requires full symmetric stress")

    forces = _finite_array(force_result.forces, (2, 3), "native forces")
    stress_gpa = _finite_array(stress_result.stress_gpa, (3, 3), "native stress_gpa")
    energy = float(scf_result.total_energy)
    if not np.isfinite(energy):
        raise ValueError("native total_energy must be finite")
    net_force = np.sum(forces, axis=0)
    return {
        "schema_version": ONCV_NATIVE_RECORD_SCHEMA,
        "target_id": TARGET_ID,
        "case_id": case_id,
        "system_fingerprint": system.fingerprint,
        "pseudopotential_fingerprint": _pseudopotential_fingerprint(system.pseudopotential),
        "settings": silicon_oncv_settings(),
        "pseudopotential_sha256": pseudopotential_sha256,
        "converged": True,
        "complete": True,
        "scf_status": scf_result.status,
        "scf_functional_verified": scf_functional_verified,
        "iterations": scf_result.iterations,
        "total_energy_hartree": energy,
        "forces_hartree_per_bohr": forces.tolist(),
        "net_force_hartree_per_bohr": net_force.tolist(),
        "force_pseudopotential_format": "upf",
        "stress_gpa": stress_gpa.tolist(),
        "stress_mode": stress_result.config.mode,
        "stress_sign_convention": "compression-positive",
        "force_convention": "unsubtracted",
    }


def _finite_array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    array = raw.astype(np.float64, copy=False)
    if array.shape != shape:
        raise ValueError(f"{name} has shape {array.shape}, expected {shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def _canonical_settings_match(actual: Any, expected: Mapping[str, Any]) -> bool:
    if not isinstance(actual, Mapping):
        return False
    try:
        return (
            actual.get("target_id") == expected["target_id"]
            and actual.get("workload_kind") == expected["workload_kind"]
            and int(actual["atom_count"]) == int(expected["atom_count"])
            and int(actual["electron_count"]) == int(expected["electron_count"])
            and int(actual["occupied_band_count"]) == int(expected["occupied_band_count"])
            and float(actual["cutoff_hartree"]) == float(expected["cutoff_hartree"])
            and [int(v) for v in actual["fft_shape"]] == list(expected["fft_shape"])
            and [int(v) for v in actual["kpoint_mesh"]] == list(expected["kpoint_mesh"])
            and str(actual["functional"]).strip().upper() == expected["functional"]
            and actual.get("pseudopotential_asset_id") == expected["pseudopotential_asset_id"]
            and actual.get("pseudopotential_sha256") == expected["pseudopotential_sha256"]
            and actual.get("pseudopotential_md5") == expected["pseudopotential_md5"]
        )
    except (KeyError, TypeError, ValueError):
        return False


def _validate_case_records(
    native_cases: Mapping[str, Mapping[str, Any]],
    qe_cases: Mapping[str, Mapping[str, Any]],
    tolerances: SiliconOncvTolerances,
) -> tuple[list[str], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    blockers: list[str] = []
    expected_settings = silicon_oncv_settings()
    if set(native_cases) != set(CASE_IDS):
        blockers.append("native_case_set_mismatch")
    if set(qe_cases) != set(CASE_IDS):
        blockers.append("qe_case_set_mismatch")

    parsed_native: dict[str, dict[str, Any]] = {}
    parsed_qe: dict[str, dict[str, Any]] = {}
    qe_versions: set[str] = set()
    qe_digests: list[str] = []

    for case_id in CASE_IDS:
        native = native_cases.get(case_id)
        qe = qe_cases.get(case_id)
        if not isinstance(native, Mapping):
            blockers.append(f"native_case_missing:{case_id}")
        else:
            if native.get("schema_version") != ONCV_NATIVE_RECORD_SCHEMA:
                blockers.append(f"native_schema_mismatch:{case_id}")
            if native.get("target_id") != TARGET_ID:
                blockers.append(f"native_target_id_mismatch:{case_id}")
            if native.get("case_id") != case_id:
                blockers.append(f"native_case_id_mismatch:{case_id}")
            if native.get("system_fingerprint") != CASE_SYSTEM_FINGERPRINTS[case_id]:
                blockers.append(f"native_system_fingerprint_mismatch:{case_id}")
            if native.get("pseudopotential_fingerprint") != UPF_FINGERPRINT:
                blockers.append(f"native_pseudopotential_fingerprint_mismatch:{case_id}")
            if native.get("pseudopotential_sha256") != UPF_SHA256:
                blockers.append(f"native_pseudopotential_sha256_mismatch:{case_id}")
            if not _canonical_settings_match(native.get("settings"), expected_settings):
                blockers.append(f"native_settings_mismatch:{case_id}")
            if native.get("stress_sign_convention") != "compression-positive":
                blockers.append(f"native_stress_sign_mismatch:{case_id}")
            if native.get("stress_mode") != "symmetric":
                blockers.append(f"native_stress_mode_mismatch:{case_id}")
            if native.get("force_convention") != "unsubtracted":
                blockers.append(f"native_force_convention_mismatch:{case_id}")
            if native.get("force_pseudopotential_format") != "upf":
                blockers.append(f"native_force_format_mismatch:{case_id}")
            if (
                type(native.get("converged")) is not bool
                or not native["converged"]
                or type(native.get("complete")) is not bool
                or not native["complete"]
                or native.get("scf_status") != "converged"
            ):
                blockers.append(f"native_case_incomplete_or_unconverged:{case_id}")
            if (
                type(native.get("scf_functional_verified")) is not bool
                or not native["scf_functional_verified"]
            ):
                blockers.append(f"native_scf_functional_unverified:{case_id}")
            if type(native.get("iterations")) is not int or native["iterations"] <= 0:
                blockers.append(f"native_iterations_invalid:{case_id}")
            try:
                energy = float(native["total_energy_hartree"])
                if not np.isfinite(energy):
                    raise ValueError("native total_energy_hartree is not finite")
                forces = _finite_array(
                    native["forces_hartree_per_bohr"], (2, 3), f"native {case_id} forces"
                )
                if "net_force_hartree_per_bohr" in native:
                    declared_net = _finite_array(
                        native["net_force_hartree_per_bohr"],
                        (3,),
                        f"native {case_id} net_force",
                    )
                    if not np.allclose(declared_net, np.sum(forces, axis=0), atol=1.0e-5, rtol=0.0):
                        blockers.append(f"native_net_force_inconsistent:{case_id}")
                stress = _finite_array(
                    native["stress_gpa"], (3, 3), f"native {case_id} stress_gpa"
                )
                if float(np.max(np.abs(stress - stress.T))) > tolerances.stress_symmetry_gpa:
                    blockers.append(f"native_stress_asymmetric:{case_id}")
                parsed_native[case_id] = {
                    "energy": energy,
                    "forces": forces,
                    "stress": stress,
                }
            except (KeyError, TypeError, ValueError):
                blockers.append(f"native_payload_invalid:{case_id}")

        if not isinstance(qe, Mapping):
            blockers.append(f"qe_case_missing:{case_id}")
        else:
            if qe.get("schema_version") != ONCV_QE_RECORD_SCHEMA:
                blockers.append(f"qe_schema_mismatch:{case_id}")
            if qe.get("target_id") != TARGET_ID:
                blockers.append(f"qe_target_id_mismatch:{case_id}")
            if qe.get("case_id") != case_id:
                blockers.append(f"qe_case_id_mismatch:{case_id}")
            if qe.get("pseudopotential_md5") != UPF_MD5:
                blockers.append(f"qe_pseudopotential_md5_mismatch:{case_id}")
            if "pseudopotential_sha256" in qe and qe["pseudopotential_sha256"] != UPF_SHA256:
                blockers.append(f"qe_pseudopotential_sha256_mismatch:{case_id}")
            if not _canonical_settings_match(qe.get("settings"), expected_settings):
                blockers.append(f"qe_settings_mismatch:{case_id}")
            if qe.get("stress_sign_convention") != "compression-positive":
                blockers.append(f"qe_stress_sign_mismatch:{case_id}")
            if qe.get("force_convention") != "mean-subtracted":
                blockers.append(f"qe_force_convention_mismatch:{case_id}")
            if (
                type(qe.get("converged")) is not bool
                or not qe["converged"]
                or type(qe.get("complete")) is not bool
                or not qe["complete"]
            ):
                blockers.append(f"qe_case_incomplete_or_unconverged:{case_id}")
            if type(qe.get("iterations")) is not int or qe["iterations"] <= 0:
                blockers.append(f"qe_iterations_invalid:{case_id}")
            version = qe.get("qe_version")
            if not isinstance(version, str) or not version.strip():
                blockers.append(f"qe_version_missing:{case_id}")
            else:
                qe_versions.add(version.strip())
            digest = qe.get("output_sha256")
            if not isinstance(digest, str) or _SHA256_RE.fullmatch(digest) is None:
                blockers.append(f"qe_output_sha256_invalid:{case_id}")
            else:
                qe_digests.append(digest)
            try:
                energy = float(qe["total_energy_hartree"])
                if not np.isfinite(energy):
                    raise ValueError("QE total_energy_hartree is not finite")
                forces = _finite_array(
                    qe["forces_hartree_per_bohr"], (2, 3), f"QE {case_id} forces"
                )
                stress = _finite_array(qe["stress_gpa"], (3, 3), f"QE {case_id} stress_gpa")
                if float(np.max(np.abs(stress - stress.T))) > tolerances.stress_symmetry_gpa:
                    blockers.append(f"qe_stress_asymmetric:{case_id}")
                qe_net_ev = (
                    float(np.linalg.norm(np.sum(forces, axis=0)))
                    * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM
                )
                if qe_net_ev > _QE_MEAN_FORCE_LIMIT_EV_PER_ANGSTROM:
                    blockers.append(f"qe_forces_not_mean_subtracted:{case_id}")
                parsed_qe[case_id] = {
                    "energy": energy,
                    "forces": forces,
                    "stress": stress,
                    "output_sha256": digest,
                    "qe_version": version,
                }
            except (KeyError, TypeError, ValueError):
                blockers.append(f"qe_payload_invalid:{case_id}")

    if len(qe_versions) > 1:
        blockers.append("qe_version_mismatch_across_cases")
    if len(qe_digests) == len(CASE_IDS) and len(set(qe_digests)) != len(CASE_IDS):
        blockers.append("qe_duplicate_output_sha256")
    return sorted(set(blockers)), parsed_native, parsed_qe


def compare_silicon_oncv_cases(
    native_cases: Mapping[str, Mapping[str, Any]],
    qe_cases: Mapping[str, Mapping[str, Any]],
    *,
    tolerances: SiliconOncvTolerances | None = None,
) -> dict[str, Any]:
    """Compare matched two-atom primitive-Si ONCV native and QE case records.

    This comparator runs strictly in memory and separates the two-atom ONCV
    workload (``TARGET_ID``) from the eight-atom GTH workload. It compares:

    - Relative energies ``E(case) - E(reference)`` for ``displaced`` and
      ``strained`` in meV/atom while retaining raw absolute total energies.
    - All atomic forces across ``reference``, ``displaced``, and ``strained``
      in eV/Angstrom after matching QE's mean-force subtraction, while
      preserving and gating the raw native translational net force.
    - Full symmetric 3x3 compression-positive stress tensors (both diagonal and
      shear components) in GPa across all three cases without negating either
      side.

    Args:
        native_cases: Mapping from each case in `CASE_IDS` to a record built by
            `silicon_oncv_native_case_record`.
        qe_cases: Mapping from each case in `CASE_IDS` to a verified QE ONCV
            record bound to the raw output SHA-256 and pinned UPF MD5.
        tolerances: Optional `SiliconOncvTolerances`. Defaults to
            `SiliconOncvTolerances()`.

    Returns:
        Structured comparison dictionary with ``status`` in
        ``{"passed", "failed", "blocked"}``, explicit ``blockers``, units,
        sign and force conventions, provenance digests, and per-case metrics.
    """

    tol = SiliconOncvTolerances() if tolerances is None else tolerances
    if not isinstance(tol, SiliconOncvTolerances):
        raise TypeError("tolerances must be a SiliconOncvTolerances instance or None")
    blockers, parsed_native, parsed_qe = _validate_case_records(native_cases, qe_cases, tol)
    base: dict[str, Any] = {
        "schema_version": ONCV_COMPARISON_SCHEMA,
        "target_id": TARGET_ID,
        "workload_kind": WORKLOAD_KIND,
        "settings": silicon_oncv_settings(),
        "units": dict(ONCV_UNITS),
        "stress_sign_conventions": dict(ONCV_STRESS_SIGN_CONVENTIONS),
        "force_conventions": dict(ONCV_FORCE_CONVENTIONS),
        "tolerances": asdict(tol),
        "qe_provenance": {
            case_id: {
                "qe_version": qe_cases.get(case_id, {}).get("qe_version")
                if isinstance(qe_cases.get(case_id), Mapping)
                else None,
                "output_sha256": qe_cases.get(case_id, {}).get("output_sha256")
                if isinstance(qe_cases.get(case_id), Mapping)
                else None,
            }
            for case_id in CASE_IDS
        },
    }
    guidance: list[str] = []
    if any(item.startswith("native_scf_functional_unverified:") for item in blockers):
        guidance.append(
            "Pass scf_config and a PeriodicSCFResult carrying "
            "_artifact_calculation_fingerprint (from run_periodic_scf_checkpointed) "
            "to silicon_oncv_native_case_record so PBE functional provenance is "
            "verified before comparison."
        )
    if blockers:
        return {
            **base,
            "status": "blocked",
            "blockers": blockers,
            "guidance": guidance,
            "metrics": {},
        }

    atom_count = len(FRACTIONAL_POSITIONS)
    native_ref_e = parsed_native["reference"]["energy"]
    qe_ref_e = parsed_qe["reference"]["energy"]

    relative_energy_rows: list[dict[str, Any]] = []
    for case_id in ("displaced", "strained"):
        native_delta_ha = parsed_native[case_id]["energy"] - native_ref_e
        qe_delta_ha = parsed_qe[case_id]["energy"] - qe_ref_e
        signed_err_mev = (native_delta_ha - qe_delta_ha) * HARTREE_TO_EV * 1000.0 / atom_count
        relative_energy_rows.append(
            {
                "case_id": case_id,
                "native_delta_hartree": native_delta_ha,
                "qe_delta_hartree": qe_delta_ha,
                "signed_error_mev_per_atom": signed_err_mev,
                "absolute_error_mev_per_atom": abs(signed_err_mev),
            }
        )
    absolute_energy_rows = [
        {
            "case_id": case_id,
            "native_total_energy_hartree": parsed_native[case_id]["energy"],
            "qe_total_energy_hartree": parsed_qe[case_id]["energy"],
            "signed_offset_hartree": (
                parsed_native[case_id]["energy"] - parsed_qe[case_id]["energy"]
            ),
        }
        for case_id in CASE_IDS
    ]

    force_rows: list[dict[str, Any]] = []
    all_force_deltas: list[np.ndarray] = []
    for case_id in CASE_IDS:
        native_raw = parsed_native[case_id]["forces"]
        qe_forces = parsed_qe[case_id]["forces"]
        native_raw_net = np.sum(native_raw, axis=0)
        native_raw_net_norm_ev = (
            float(np.linalg.norm(native_raw_net)) * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM
        )
        qe_net = np.sum(qe_forces, axis=0)
        native_centered = native_raw - np.mean(native_raw, axis=0, keepdims=True)
        delta_ev = (native_centered - qe_forces) * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM
        all_force_deltas.append(delta_ev)
        force_rows.append(
            {
                "case_id": case_id,
                "native_raw_net_force_hartree_per_bohr": native_raw_net.tolist(),
                "native_raw_net_force_norm_ev_per_angstrom": native_raw_net_norm_ev,
                "qe_net_force_hartree_per_bohr": qe_net.tolist(),
                "native_mean_subtracted_forces_hartree_per_bohr": native_centered.tolist(),
                "qe_forces_hartree_per_bohr": qe_forces.tolist(),
                "rms_error_ev_per_angstrom": float(np.sqrt(np.mean(delta_ev * delta_ev))),
                "maximum_component_error_ev_per_angstrom": float(np.max(np.abs(delta_ev))),
            }
        )

    off_diag = ~np.eye(3, dtype=bool)
    stress_rows: list[dict[str, Any]] = []
    for case_id in CASE_IDS:
        native_stress = parsed_native[case_id]["stress"]
        qe_stress = parsed_qe[case_id]["stress"]
        diff_gpa = native_stress - qe_stress
        native_pressure = float(np.trace(native_stress) / 3.0)
        qe_pressure = float(np.trace(qe_stress) / 3.0)
        stress_rows.append(
            {
                "case_id": case_id,
                "native_stress_gpa": native_stress.tolist(),
                "qe_stress_gpa": qe_stress.tolist(),
                "native_pressure_gpa": native_pressure,
                "qe_pressure_gpa": qe_pressure,
                "signed_pressure_error_gpa": native_pressure - qe_pressure,
                "maximum_diagonal_error_gpa": float(np.max(np.abs(np.diag(diff_gpa)))),
                "maximum_shear_error_gpa": float(np.max(np.abs(diff_gpa[off_diag]))),
                "maximum_component_error_gpa": float(np.max(np.abs(diff_gpa))),
            }
        )

    stacked_force_delta = np.concatenate([delta.ravel() for delta in all_force_deltas])
    max_rel_energy = max(row["absolute_error_mev_per_atom"] for row in relative_energy_rows)
    overall_force_rms = float(np.sqrt(np.mean(stacked_force_delta * stacked_force_delta)))
    max_case_force_rms = max(row["rms_error_ev_per_angstrom"] for row in force_rows)
    max_force_component = max(row["maximum_component_error_ev_per_angstrom"] for row in force_rows)
    max_native_net_force = max(
        row["native_raw_net_force_norm_ev_per_angstrom"] for row in force_rows
    )
    max_stress_component = max(row["maximum_component_error_gpa"] for row in stress_rows)

    numerical_blockers: list[str] = []
    if max_rel_energy > tol.relative_energy_mev_per_atom:
        numerical_blockers.append("relative_energy_tolerance_exceeded")
    if max_case_force_rms > tol.force_rms_ev_per_angstrom:
        numerical_blockers.append("force_rms_tolerance_exceeded")
    if max_force_component > tol.force_max_component_ev_per_angstrom:
        numerical_blockers.append("force_max_component_tolerance_exceeded")
    if max_native_net_force > tol.native_net_force_ev_per_angstrom:
        numerical_blockers.append("native_net_force_tolerance_exceeded")
    if max_stress_component > tol.stress_max_component_gpa:
        numerical_blockers.append("stress_tolerance_exceeded")

    metrics = {
        "relative_energy": {
            "reference_case_id": "reference",
            "cases": relative_energy_rows,
            "absolute_energies": absolute_energy_rows,
            "maximum_absolute_error_mev_per_atom": max_rel_energy,
        },
        "forces": {
            "cases": force_rows,
            "overall_rms_error_ev_per_angstrom": overall_force_rms,
            "maximum_case_rms_error_ev_per_angstrom": max_case_force_rms,
            "maximum_component_error_ev_per_angstrom": max_force_component,
            "maximum_native_raw_net_force_norm_ev_per_angstrom": max_native_net_force,
            "component_count": int(stacked_force_delta.size),
        },
        "stress": {
            "cases": stress_rows,
            "maximum_component_error_gpa": max_stress_component,
        },
    }
    return {
        **base,
        "status": "passed" if not numerical_blockers else "failed",
        "blockers": numerical_blockers,
        "guidance": [],
        "metrics": metrics,
    }
