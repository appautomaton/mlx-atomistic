"""All-electron Gaussian-orbital RI quantum chemistry, excited states, SOC, and photophysics."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mlx_atomistic.qc._eri_metal import (
        can_use_metal_eri_3c,
        compute_aux_schwarz_bounds,
        compute_eri_3c_metal,
        compute_schwarz_shell_pair_bounds,
    )
    from mlx_atomistic.qc.basis import (
        BasisSet,
        BasisShell,
        available_basis_sets,
        default_aux_basis,
        load_basis,
    )
    from mlx_atomistic.qc.ccsd import (
        RICCSDConfig,
        RICCSDResult,
        compute_riccsd_triples,
        run_riccsd,
    )
    from mlx_atomistic.qc.embedding import (
        PointChargeField,
        compute_point_charge_attraction,
        contract_point_charge_gradients,
        nuclear_mm_repulsion_energy,
        nuclear_mm_repulsion_gradients,
    )
    from mlx_atomistic.qc.excited import (
        ADC2Result,
        CISDResult,
        CISResult,
        UADC2Result,
        UCISResult,
        compute_dipole_integrals,
        davidson_eigensolver,
        run_ri_adc2,
        run_ri_cis,
        run_ri_cis_d,
        run_ri_uadc2,
        run_ri_ucis,
    )
    from mlx_atomistic.qc.excited_grad import (
        CISForceTerm,
        RICISGradientResult,
        ri_cis_gradient,
        run_ri_cis_gradient,
    )
    from mlx_atomistic.qc.grad import (
        QCForceTerm,
        RHFGradientConfig,
        RHFGradientResult,
        RIMP2GradientConfig,
        RIMP2GradientResult,
        RIUMP2GradientConfig,
        RIUMP2GradientResult,
        UHFGradientConfig,
        UHFGradientResult,
        ri_mp2_gradient,
        ri_rhf_gradient,
        ri_uhf_gradient,
        ri_ump2_gradient,
        run_rhf_gradient,
        run_rimp2_gradient,
        run_riump2_gradient,
        run_uhf_gradient,
    )
    from mlx_atomistic.qc.integrals import (
        RIIntegrals,
        build_ri_b_tensor,
        build_ri_integrals,
        compute_eri_2c,
        compute_eri_3c,
        compute_kinetic,
        compute_nuclear_attraction,
        compute_overlap,
    )
    from mlx_atomistic.qc.molecule import MolecularSystem
    from mlx_atomistic.qc.mp2 import RIMP2Config, RIMP2Result, run_ri_mp2, run_rimp2
    from mlx_atomistic.qc.photophysics import (
        SIGMA_EV_CM2_PREFACTOR,
        STATE_LABELS_4STATE,
        STATE_LABELS_5STATE,
        KineticsResult,
        OADFGateResult,
        OpticalModulationResult,
        PhotophysicalRates,
        ProtocolSpectrumSummary,
        SAFIReFrequencyResult,
        SpectrumResult,
        broadened_spectrum,
        build_rate_matrix,
        compute_optical_modulation_curve,
        einstein_radiative_rate,
        evaluate_spectrum_at_protocol,
        marcus_jortner_isc_rate,
        simulate_oadf_gate,
        simulate_safire_frequency_response,
        solve_master_equation,
    )
    from mlx_atomistic.qc.rhf import RHFConfig, RHFResult, run_rhf, run_ri_rhf
    from mlx_atomistic.qc.soc import (
        FINE_STRUCTURE_ALPHA,
        HARTREE_TO_CM_INV,
        KOSEKI_EFFECTIVE_CHARGES,
        SOCResult,
        compute_cis_soc,
        compute_excited_soc,
        compute_s0_triplet_soc,
        compute_soc_1e_integrals,
        koseki_effective_charge,
    )
    from mlx_atomistic.qc.state_tracking import (
        StateTrackingError,
        StateTrackingResult,
        compute_cross_ao_overlap,
        match_excited_states,
        project_cis_amplitudes_across_geometries,
        resolve_tracked_root,
    )
    from mlx_atomistic.qc.uhf import UHFConfig, UHFResult, run_ri_uhf, run_uhf
    from mlx_atomistic.qc.ump2 import RIUMP2Config, RIUMP2Result, run_ri_ump2, run_riump2

_EXPORTS: dict[str, tuple[str, str]] = {
    "ADC2Result": ("mlx_atomistic.qc.excited", "ADC2Result"),
    "BasisSet": ("mlx_atomistic.qc.basis", "BasisSet"),
    "BasisShell": ("mlx_atomistic.qc.basis", "BasisShell"),
    "CISDResult": ("mlx_atomistic.qc.excited", "CISDResult"),
    "CISForceTerm": ("mlx_atomistic.qc.excited_grad", "CISForceTerm"),
    "CISResult": ("mlx_atomistic.qc.excited", "CISResult"),
    "FINE_STRUCTURE_ALPHA": ("mlx_atomistic.qc.soc", "FINE_STRUCTURE_ALPHA"),
    "HARTREE_TO_CM_INV": ("mlx_atomistic.qc.soc", "HARTREE_TO_CM_INV"),
    "KOSEKI_EFFECTIVE_CHARGES": ("mlx_atomistic.qc.soc", "KOSEKI_EFFECTIVE_CHARGES"),
    "KineticsResult": ("mlx_atomistic.qc.photophysics", "KineticsResult"),
    "MolecularSystem": ("mlx_atomistic.qc.molecule", "MolecularSystem"),
    "OADFGateResult": ("mlx_atomistic.qc.photophysics", "OADFGateResult"),
    "OpticalModulationResult": ("mlx_atomistic.qc.photophysics", "OpticalModulationResult"),
    "PhotophysicalRates": ("mlx_atomistic.qc.photophysics", "PhotophysicalRates"),
    "PointChargeField": ("mlx_atomistic.qc.embedding", "PointChargeField"),
    "ProtocolSpectrumSummary": ("mlx_atomistic.qc.photophysics", "ProtocolSpectrumSummary"),
    "QCForceTerm": ("mlx_atomistic.qc.grad", "QCForceTerm"),
    "RHFConfig": ("mlx_atomistic.qc.rhf", "RHFConfig"),
    "RHFGradientConfig": ("mlx_atomistic.qc.grad", "RHFGradientConfig"),
    "RHFGradientResult": ("mlx_atomistic.qc.grad", "RHFGradientResult"),
    "RHFResult": ("mlx_atomistic.qc.rhf", "RHFResult"),
    "RICCSDConfig": ("mlx_atomistic.qc.ccsd", "RICCSDConfig"),
    "RICCSDResult": ("mlx_atomistic.qc.ccsd", "RICCSDResult"),
    "RICISGradientResult": ("mlx_atomistic.qc.excited_grad", "RICISGradientResult"),
    "RIIntegrals": ("mlx_atomistic.qc.integrals", "RIIntegrals"),
    "RIMP2Config": ("mlx_atomistic.qc.mp2", "RIMP2Config"),
    "RIMP2GradientConfig": ("mlx_atomistic.qc.grad", "RIMP2GradientConfig"),
    "RIMP2GradientResult": ("mlx_atomistic.qc.grad", "RIMP2GradientResult"),
    "RIMP2Result": ("mlx_atomistic.qc.mp2", "RIMP2Result"),
    "RIUMP2Config": ("mlx_atomistic.qc.ump2", "RIUMP2Config"),
    "RIUMP2GradientConfig": ("mlx_atomistic.qc.grad", "RIUMP2GradientConfig"),
    "RIUMP2GradientResult": ("mlx_atomistic.qc.grad", "RIUMP2GradientResult"),
    "RIUMP2Result": ("mlx_atomistic.qc.ump2", "RIUMP2Result"),
    "SAFIReFrequencyResult": ("mlx_atomistic.qc.photophysics", "SAFIReFrequencyResult"),
    "SIGMA_EV_CM2_PREFACTOR": ("mlx_atomistic.qc.photophysics", "SIGMA_EV_CM2_PREFACTOR"),
    "SOCResult": ("mlx_atomistic.qc.soc", "SOCResult"),
    "STATE_LABELS_4STATE": ("mlx_atomistic.qc.photophysics", "STATE_LABELS_4STATE"),
    "STATE_LABELS_5STATE": ("mlx_atomistic.qc.photophysics", "STATE_LABELS_5STATE"),
    "SpectrumResult": ("mlx_atomistic.qc.photophysics", "SpectrumResult"),
    "StateTrackingError": ("mlx_atomistic.qc.state_tracking", "StateTrackingError"),
    "StateTrackingResult": ("mlx_atomistic.qc.state_tracking", "StateTrackingResult"),
    "UADC2Result": ("mlx_atomistic.qc.excited", "UADC2Result"),
    "UCISResult": ("mlx_atomistic.qc.excited", "UCISResult"),
    "UHFConfig": ("mlx_atomistic.qc.uhf", "UHFConfig"),
    "UHFGradientConfig": ("mlx_atomistic.qc.grad", "UHFGradientConfig"),
    "UHFGradientResult": ("mlx_atomistic.qc.grad", "UHFGradientResult"),
    "UHFResult": ("mlx_atomistic.qc.uhf", "UHFResult"),
    "available_basis_sets": ("mlx_atomistic.qc.basis", "available_basis_sets"),
    "broadened_spectrum": ("mlx_atomistic.qc.photophysics", "broadened_spectrum"),
    "build_rate_matrix": ("mlx_atomistic.qc.photophysics", "build_rate_matrix"),
    "build_ri_b_tensor": ("mlx_atomistic.qc.integrals", "build_ri_b_tensor"),
    "build_ri_integrals": ("mlx_atomistic.qc.integrals", "build_ri_integrals"),
    "can_use_metal_eri_3c": ("mlx_atomistic.qc._eri_metal", "can_use_metal_eri_3c"),
    "compute_aux_schwarz_bounds": (
        "mlx_atomistic.qc._eri_metal",
        "compute_aux_schwarz_bounds",
    ),
    "compute_cis_soc": ("mlx_atomistic.qc.soc", "compute_cis_soc"),
    "compute_cross_ao_overlap": (
        "mlx_atomistic.qc.state_tracking",
        "compute_cross_ao_overlap",
    ),
    "compute_dipole_integrals": ("mlx_atomistic.qc.excited", "compute_dipole_integrals"),
    "compute_eri_2c": ("mlx_atomistic.qc.integrals", "compute_eri_2c"),
    "compute_eri_3c": ("mlx_atomistic.qc.integrals", "compute_eri_3c"),
    "compute_eri_3c_metal": ("mlx_atomistic.qc._eri_metal", "compute_eri_3c_metal"),
    "compute_excited_soc": ("mlx_atomistic.qc.soc", "compute_excited_soc"),
    "compute_kinetic": ("mlx_atomistic.qc.integrals", "compute_kinetic"),
    "compute_nuclear_attraction": ("mlx_atomistic.qc.integrals", "compute_nuclear_attraction"),
    "compute_optical_modulation_curve": (
        "mlx_atomistic.qc.photophysics",
        "compute_optical_modulation_curve",
    ),
    "compute_overlap": ("mlx_atomistic.qc.integrals", "compute_overlap"),
    "compute_point_charge_attraction": (
        "mlx_atomistic.qc.embedding",
        "compute_point_charge_attraction",
    ),
    "compute_riccsd_triples": ("mlx_atomistic.qc.ccsd", "compute_riccsd_triples"),
    "compute_s0_triplet_soc": ("mlx_atomistic.qc.soc", "compute_s0_triplet_soc"),
    "compute_schwarz_shell_pair_bounds": (
        "mlx_atomistic.qc._eri_metal",
        "compute_schwarz_shell_pair_bounds",
    ),
    "compute_soc_1e_integrals": ("mlx_atomistic.qc.soc", "compute_soc_1e_integrals"),
    "contract_point_charge_gradients": (
        "mlx_atomistic.qc.embedding",
        "contract_point_charge_gradients",
    ),
    "davidson_eigensolver": ("mlx_atomistic.qc.excited", "davidson_eigensolver"),
    "default_aux_basis": ("mlx_atomistic.qc.basis", "default_aux_basis"),
    "einstein_radiative_rate": ("mlx_atomistic.qc.photophysics", "einstein_radiative_rate"),
    "evaluate_spectrum_at_protocol": (
        "mlx_atomistic.qc.photophysics",
        "evaluate_spectrum_at_protocol",
    ),
    "koseki_effective_charge": ("mlx_atomistic.qc.soc", "koseki_effective_charge"),
    "load_basis": ("mlx_atomistic.qc.basis", "load_basis"),
    "marcus_jortner_isc_rate": ("mlx_atomistic.qc.photophysics", "marcus_jortner_isc_rate"),
    "match_excited_states": ("mlx_atomistic.qc.state_tracking", "match_excited_states"),
    "nuclear_mm_repulsion_energy": (
        "mlx_atomistic.qc.embedding",
        "nuclear_mm_repulsion_energy",
    ),
    "nuclear_mm_repulsion_gradients": (
        "mlx_atomistic.qc.embedding",
        "nuclear_mm_repulsion_gradients",
    ),
    "project_cis_amplitudes_across_geometries": (
        "mlx_atomistic.qc.state_tracking",
        "project_cis_amplitudes_across_geometries",
    ),
    "resolve_tracked_root": ("mlx_atomistic.qc.state_tracking", "resolve_tracked_root"),
    "ri_cis_gradient": ("mlx_atomistic.qc.excited_grad", "ri_cis_gradient"),
    "ri_mp2_gradient": ("mlx_atomistic.qc.grad", "ri_mp2_gradient"),
    "ri_rhf_gradient": ("mlx_atomistic.qc.grad", "ri_rhf_gradient"),
    "ri_uhf_gradient": ("mlx_atomistic.qc.grad", "ri_uhf_gradient"),
    "ri_ump2_gradient": ("mlx_atomistic.qc.grad", "ri_ump2_gradient"),
    "run_rhf": ("mlx_atomistic.qc.rhf", "run_rhf"),
    "run_rhf_gradient": ("mlx_atomistic.qc.grad", "run_rhf_gradient"),
    "run_ri_adc2": ("mlx_atomistic.qc.excited", "run_ri_adc2"),
    "run_ri_cis": ("mlx_atomistic.qc.excited", "run_ri_cis"),
    "run_ri_cis_d": ("mlx_atomistic.qc.excited", "run_ri_cis_d"),
    "run_ri_cis_gradient": ("mlx_atomistic.qc.excited_grad", "run_ri_cis_gradient"),
    "run_ri_mp2": ("mlx_atomistic.qc.mp2", "run_ri_mp2"),
    "run_ri_rhf": ("mlx_atomistic.qc.rhf", "run_ri_rhf"),
    "run_ri_uadc2": ("mlx_atomistic.qc.excited", "run_ri_uadc2"),
    "run_ri_ucis": ("mlx_atomistic.qc.excited", "run_ri_ucis"),
    "run_ri_uhf": ("mlx_atomistic.qc.uhf", "run_ri_uhf"),
    "run_ri_ump2": ("mlx_atomistic.qc.ump2", "run_ri_ump2"),
    "run_riccsd": ("mlx_atomistic.qc.ccsd", "run_riccsd"),
    "run_rimp2": ("mlx_atomistic.qc.mp2", "run_rimp2"),
    "run_rimp2_gradient": ("mlx_atomistic.qc.grad", "run_rimp2_gradient"),
    "run_riump2": ("mlx_atomistic.qc.ump2", "run_riump2"),
    "run_riump2_gradient": ("mlx_atomistic.qc.grad", "run_riump2_gradient"),
    "run_uhf": ("mlx_atomistic.qc.uhf", "run_uhf"),
    "run_uhf_gradient": ("mlx_atomistic.qc.grad", "run_uhf_gradient"),
    "simulate_oadf_gate": ("mlx_atomistic.qc.photophysics", "simulate_oadf_gate"),
    "simulate_safire_frequency_response": (
        "mlx_atomistic.qc.photophysics",
        "simulate_safire_frequency_response",
    ),
    "solve_master_equation": ("mlx_atomistic.qc.photophysics", "solve_master_equation"),
}

_SUBMODULES: frozenset[str] = frozenset(
    module_name.rsplit(".", 1)[-1]
    for module_name, _ in _EXPORTS.values()
    if not module_name.rsplit(".", 1)[-1].startswith("_")
    and module_name.rsplit(".", 1)[-1] not in _EXPORTS
)

__all__ = [
    "ADC2Result",
    "BasisSet",
    "BasisShell",
    "CISDResult",
    "CISForceTerm",
    "CISResult",
    "FINE_STRUCTURE_ALPHA",
    "HARTREE_TO_CM_INV",
    "KOSEKI_EFFECTIVE_CHARGES",
    "KineticsResult",
    "MolecularSystem",
    "OADFGateResult",
    "OpticalModulationResult",
    "PhotophysicalRates",
    "PointChargeField",
    "ProtocolSpectrumSummary",
    "QCForceTerm",
    "RHFConfig",
    "RHFGradientConfig",
    "RHFGradientResult",
    "RHFResult",
    "RICCSDConfig",
    "RICCSDResult",
    "RICISGradientResult",
    "RIIntegrals",
    "RIMP2Config",
    "RIMP2GradientConfig",
    "RIMP2GradientResult",
    "RIMP2Result",
    "RIUMP2Config",
    "RIUMP2GradientConfig",
    "RIUMP2GradientResult",
    "RIUMP2Result",
    "SAFIReFrequencyResult",
    "SIGMA_EV_CM2_PREFACTOR",
    "SOCResult",
    "STATE_LABELS_4STATE",
    "STATE_LABELS_5STATE",
    "SpectrumResult",
    "StateTrackingError",
    "StateTrackingResult",
    "UADC2Result",
    "UCISResult",
    "UHFConfig",
    "UHFGradientConfig",
    "UHFGradientResult",
    "UHFResult",
    "available_basis_sets",
    "broadened_spectrum",
    "build_rate_matrix",
    "build_ri_b_tensor",
    "build_ri_integrals",
    "can_use_metal_eri_3c",
    "compute_aux_schwarz_bounds",
    "compute_cis_soc",
    "compute_cross_ao_overlap",
    "compute_dipole_integrals",
    "compute_eri_2c",
    "compute_eri_3c",
    "compute_eri_3c_metal",
    "compute_excited_soc",
    "compute_kinetic",
    "compute_nuclear_attraction",
    "compute_optical_modulation_curve",
    "compute_overlap",
    "compute_point_charge_attraction",
    "compute_riccsd_triples",
    "compute_s0_triplet_soc",
    "compute_schwarz_shell_pair_bounds",
    "compute_soc_1e_integrals",
    "contract_point_charge_gradients",
    "davidson_eigensolver",
    "default_aux_basis",
    "einstein_radiative_rate",
    "evaluate_spectrum_at_protocol",
    "koseki_effective_charge",
    "load_basis",
    "marcus_jortner_isc_rate",
    "match_excited_states",
    "nuclear_mm_repulsion_energy",
    "nuclear_mm_repulsion_gradients",
    "project_cis_amplitudes_across_geometries",
    "resolve_tracked_root",
    "ri_cis_gradient",
    "ri_mp2_gradient",
    "ri_rhf_gradient",
    "ri_uhf_gradient",
    "ri_ump2_gradient",
    "run_rhf",
    "run_rhf_gradient",
    "run_ri_adc2",
    "run_ri_cis",
    "run_ri_cis_d",
    "run_ri_cis_gradient",
    "run_ri_mp2",
    "run_ri_rhf",
    "run_ri_uadc2",
    "run_ri_ucis",
    "run_ri_uhf",
    "run_ri_ump2",
    "run_riccsd",
    "run_rimp2",
    "run_rimp2_gradient",
    "run_riump2",
    "run_riump2_gradient",
    "run_uhf",
    "run_uhf_gradient",
    "simulate_oadf_gate",
    "simulate_safire_frequency_response",
    "solve_master_equation",
]


def __getattr__(name: str) -> Any:
    """Resolve lazily exported quantum chemistry symbols and submodules."""

    target = _EXPORTS.get(name)
    if target is not None:
        module_name, attr_name = target
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def __dir__() -> list[str]:
    """Return module attributes including lazily exported public symbols."""

    return sorted(set(globals()) | set(__all__))
