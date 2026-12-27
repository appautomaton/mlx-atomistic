"""Format dispatch for production periodic pseudopotential operators."""

from __future__ import annotations

from collections.abc import Sequence

import mlx.core as mx

from mlx_atomistic.dft.gga import ProductionPBEExchangeCorrelation
from mlx_atomistic.dft.periodic_gth import (
    PeriodicGTHNonlocalOperator,
    _ProjectorCache,
    gth_local_potential_grid,
    periodic_gth_local_forces,
)
from mlx_atomistic.dft.periodic_upf import (
    PeriodicUPFNonlocalOperator,
    periodic_upf_local_forces,
    upf_local_potential_grid,
)
from mlx_atomistic.dft.plane_wave import PlaneWaveBasis
from mlx_atomistic.dft.pseudopotentials import (
    PseudopotentialData,
    PseudopotentialFormat,
)
from mlx_atomistic.dft.spin_gga import ProductionSpinPBEExchangeCorrelation

_PeriodicNonlocalOperator = PeriodicGTHNonlocalOperator | PeriodicUPFNonlocalOperator
_PERIODIC_NONLOCAL_TYPES = (
    PeriodicGTHNonlocalOperator,
    PeriodicUPFNonlocalOperator,
)


def _has_upf_nlcc(
    pseudopotentials: Sequence[PseudopotentialData],
) -> bool:
    """Return whether any ion declares or carries UPF nonlinear core correction."""

    return any(
        pseudopotential.format == PseudopotentialFormat.UPF
        and (
            (pseudopotential.metadata or {}).get("core_correction") is True
            or pseudopotential.core_charge_grid is not None
        )
        for pseudopotential in pseudopotentials
    )


def _periodic_pseudopotential_format(
    pseudopotentials: Sequence[PseudopotentialData],
    *,
    allow_nlcc: bool = False,
) -> PseudopotentialFormat:
    """Return the single executable format assigned to a periodic system."""

    formats = {pseudopotential.format for pseudopotential in pseudopotentials}
    if len(formats) != 1:
        raise ValueError(
            "periodic execution requires one pseudopotential format per system"
        )
    format_value = next(iter(formats))
    if format_value == PseudopotentialFormat.UPF:
        if allow_nlcc:
            if any(
                not (
                    pseudopotential.periodic_upf_compatible
                    or pseudopotential.periodic_upf_nlcc_compatible
                )
                for pseudopotential in pseudopotentials
            ):
                raise ValueError(
                    "periodic UPF execution requires scalar norm-conserving input "
                    "without augmentation or SOC and a matching PP_NLCC grid when "
                    "core_correction is enabled"
                )
            if (
                _has_upf_nlcc(pseudopotentials)
                and mx.default_device().type
                not in (mx.DeviceType.cpu, mx.DeviceType.gpu)
            ):
                raise ValueError(
                    "periodic UPF nonlinear core correction supports "
                    "CPU and Metal execution only"
                )
        elif any(
            not pseudopotential.periodic_upf_compatible
            for pseudopotential in pseudopotentials
        ):
            raise ValueError(
                "periodic UPF execution requires scalar norm-conserving input "
                "without augmentation, SOC, or nonlinear core correction"
            )
    return format_value


def _validate_periodic_upf_nlcc_execution(
    pseudopotentials: Sequence[PseudopotentialData],
    *,
    spin: object = None,
    smearing: object = None,
    xc_functional: object = None,
    xc_functional_name: str | None = None,
    require_xc_functional_name: bool = False,
    hpsi_precision: str = "standard",
    point_group_symmetry_reduced: bool = False,
    allow_gpu: bool = False,
    allow_fixed_collinear_spin_cpu: bool = False,
) -> bool:
    """Validate the supported scalar norm-conserving UPF NLCC route.

    Returns ``True`` when at least one ion uses a verified UPF nonlinear core
    correction and every route constraint holds, and ``False`` for non-NLCC
    systems after validating their format. Raises ``ValueError`` before large
    allocations whenever an NLCC system requests an unsupported route.
    """

    if not _has_upf_nlcc(pseudopotentials):
        _periodic_pseudopotential_format(pseudopotentials, allow_nlcc=False)
        return False
    _periodic_pseudopotential_format(pseudopotentials, allow_nlcc=True)
    device_type = mx.default_device().type
    spin_active = spin is not None and spin is not False
    if spin_active:
        if not allow_fixed_collinear_spin_cpu:
            raise ValueError(
                "periodic UPF nonlinear core correction currently supports "
                "spin-unpolarized calculations only"
            )
        if hasattr(spin, "mode") and spin.mode != "fixed_magnetization":
            raise ValueError(
                "periodic UPF nonlinear core correction with collinear spin "
                "supports fixed_magnetization mode only"
            )
        if device_type != mx.DeviceType.cpu:
            raise ValueError(
                "periodic UPF nonlinear core correction with collinear spin "
                "supports CPU execution only"
            )
    else:
        if not allow_gpu and device_type != mx.DeviceType.cpu:
            raise ValueError(
                "periodic UPF nonlinear core correction currently supports "
                "CPU execution only for this route"
            )
        if allow_gpu and device_type not in (mx.DeviceType.cpu, mx.DeviceType.gpu):
            raise ValueError(
                "periodic UPF nonlinear core correction supports CPU and Metal execution only"
            )
    if smearing is not None and smearing is not False:
        raise ValueError(
            "periodic UPF nonlinear core correction currently supports "
            "fixed occupations only"
        )
    if hpsi_precision != "standard":
        raise ValueError(
            "periodic UPF nonlinear core correction requires standard Hpsi precision"
        )
    if point_group_symmetry_reduced:
        raise ValueError(
            "periodic UPF nonlinear core correction does not support "
            "point-group-reduced k-point meshes"
        )
    expected_xc_type = (
        ProductionSpinPBEExchangeCorrelation
        if spin_active
        else ProductionPBEExchangeCorrelation
    )
    if xc_functional is not None and type(xc_functional) is not expected_xc_type:
        raise ValueError(
            "periodic UPF nonlinear core correction currently supports "
            f"{expected_xc_type.__name__} only"
        )
    if (
        (require_xc_functional_name and xc_functional_name is None)
        or (
            xc_functional_name is not None
            and xc_functional_name != expected_xc_type.name
        )
    ):
        raise ValueError(
            "periodic UPF nonlinear core correction currently supports "
            f"{expected_xc_type.__name__} only"
        )
    return True


def _periodic_nonlocal_operator(
    pseudopotentials: Sequence[PseudopotentialData],
    basis: PlaneWaveBasis,
    positions: Sequence[Sequence[float]],
    *,
    cache: _ProjectorCache,
    allow_nlcc: bool = False,
) -> _PeriodicNonlocalOperator:
    """Build the format-specific compact nonlocal operator."""

    format_value = _periodic_pseudopotential_format(
        pseudopotentials,
        allow_nlcc=allow_nlcc,
    )
    operator_type = (
        PeriodicGTHNonlocalOperator
        if format_value == PseudopotentialFormat.GTH
        else PeriodicUPFNonlocalOperator
    )
    return operator_type(pseudopotentials, basis, positions, cache=cache)


def _periodic_local_potential_grid(
    pseudopotentials: Sequence[PseudopotentialData],
    basis: PlaneWaveBasis,
    positions: Sequence[Sequence[float]],
    *,
    allow_nlcc: bool = False,
) -> mx.array:
    """Build the format-specific periodic local potential."""

    format_value = _periodic_pseudopotential_format(
        pseudopotentials,
        allow_nlcc=allow_nlcc,
    )
    if format_value == PseudopotentialFormat.GTH:
        return gth_local_potential_grid(pseudopotentials, basis, positions)
    return upf_local_potential_grid(pseudopotentials, basis, positions)


def _periodic_local_forces(
    density: mx.array,
    pseudopotentials: Sequence[PseudopotentialData],
    basis: PlaneWaveBasis,
    positions: Sequence[Sequence[float]],
    *,
    allow_nlcc: bool = False,
) -> mx.array:
    """Evaluate the format-specific analytic local ionic forces."""

    format_value = _periodic_pseudopotential_format(
        pseudopotentials,
        allow_nlcc=allow_nlcc,
    )
    if format_value == PseudopotentialFormat.GTH:
        return periodic_gth_local_forces(
            density,
            pseudopotentials,
            basis,
            positions,
        )
    return periodic_upf_local_forces(
        density,
        pseudopotentials,
        basis,
        positions,
    )
