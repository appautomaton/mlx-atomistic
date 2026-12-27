"""Pseudopotential and ion models for the DFT prototype."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from math import erf, pi, sqrt
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_atomistic.core import as_mx_array
from mlx_atomistic.dft.grids import RealSpaceGrid


class PseudopotentialFormat(StrEnum):
    """Supported pseudopotential file families."""

    UPF = "upf"
    GTH = "gth"


@dataclass(frozen=True)
class RadialGrid:
    """Radial samples and optional quadrature weights."""

    radii: np.ndarray
    values: np.ndarray
    integration_weights: np.ndarray | None

    def __init__(
        self,
        radii: Sequence[float],
        values: Sequence[float],
        *,
        integration_weights: Sequence[float] | None = None,
    ):
        radii_np = np.asarray(radii, dtype=np.float64)
        values_np = np.asarray(values, dtype=np.float64)
        if radii_np.ndim != 1 or values_np.ndim != 1:
            msg = "radial grid radii and values must be one-dimensional"
            raise ValueError(msg)
        if radii_np.shape != values_np.shape:
            msg = "radial grid radii and values must have matching shapes"
            raise ValueError(msg)
        if len(radii_np) < 2:
            msg = "radial grid requires at least two samples"
            raise ValueError(msg)
        if not np.isfinite(radii_np).all() or not np.isfinite(values_np).all():
            msg = "radial grid samples must be finite"
            raise ValueError(msg)
        if np.any(np.diff(radii_np) <= 0.0):
            msg = "radial grid radii must be strictly increasing"
            raise ValueError(msg)
        weights_np = None
        if integration_weights is not None:
            weights_np = np.asarray(integration_weights, dtype=np.float64)
            if weights_np.ndim != 1 or weights_np.shape != radii_np.shape:
                msg = "radial integration weights must match the radial grid"
                raise ValueError(msg)
            if not np.isfinite(weights_np).all() or np.any(weights_np <= 0.0):
                msg = "radial integration weights must be finite and positive"
                raise ValueError(msg)
        object.__setattr__(self, "radii", radii_np)
        object.__setattr__(self, "values", values_np)
        object.__setattr__(self, "integration_weights", weights_np)

    @property
    def size(self) -> int:
        """Number of radial samples."""

        return int(self.radii.size)

    def interpolate(self, r: np.ndarray, *, tail_charge: float | None = None) -> np.ndarray:
        """Interpolate values at radius ``r`` with a Coulomb tail fallback."""

        radius = np.asarray(r, dtype=np.float64)
        values = np.interp(
            radius,
            self.radii,
            self.values,
            left=self.values[0],
            right=self.values[-1],
        )
        if tail_charge is not None:
            mask = radius > self.radii[-1]
            values = np.where(mask, -tail_charge / np.maximum(radius, 1e-12), values)
        return values

    def derivative(self, r: np.ndarray, *, tail_charge: float | None = None) -> np.ndarray:
        """Interpolate ``dV/dr`` at radius ``r``."""

        derivatives = np.gradient(self.values, self.radii, edge_order=1)
        radius = np.asarray(r, dtype=np.float64)
        values = np.interp(
            radius,
            self.radii,
            derivatives,
            left=derivatives[0],
            right=derivatives[-1],
        )
        if tail_charge is not None:
            mask = radius > self.radii[-1]
            values = np.where(mask, tail_charge / np.maximum(radius, 1e-12) ** 2, values)
        return values


@dataclass(frozen=True)
class NonlocalProjectorData:
    """Parsed nonlocal projector metadata for ion-aware operator application."""

    angular_momentum: int
    values: tuple[float, ...] = ()
    radial_grid: RadialGrid | None = None
    cutoff_radius: float | None = None
    coefficients: tuple[float, ...] = ()
    coupling: float = 0.0
    metadata: dict[str, str | int | float] | None = None


@dataclass(frozen=True)
class PseudoWavefunctionData:
    """Parsed radial pseudo-wavefunction from a UPF ``<PP_PSWFC>`` section.

    Values follow the QE UPF ``r * R_nl(r)`` convention on the radial mesh.
    Any ``pseudo_energy`` read from UPF is converted from Rydberg to Hartree.
    """

    angular_momentum: int
    values: tuple[float, ...] = ()
    radial_grid: RadialGrid | None = None
    label: str = ""
    occupation: float | None = None
    pseudo_energy: float | None = None
    cutoff_radius: float | None = None
    index: int | None = None
    metadata: dict[str, str | int | float] | None = None


@dataclass(frozen=True)
class GTHProjectorChannel:
    """Complete GTH nonlocal channel with its symmetric coupling matrix."""

    angular_momentum: int
    radius: float
    coupling_matrix: tuple[tuple[float, ...], ...]

    def __init__(
        self,
        angular_momentum: int,
        radius: float,
        coupling_matrix: Sequence[Sequence[float]],
    ):
        if angular_momentum < 0:
            msg = "GTH angular momentum must be non-negative"
            raise ValueError(msg)
        if not np.isfinite(radius) or radius <= 0.0:
            msg = "GTH projector radius must be positive and finite"
            raise ValueError(msg)
        matrix = np.asarray(coupling_matrix, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
            msg = "GTH coupling matrix must be non-empty and square"
            raise ValueError(msg)
        if not np.all(np.isfinite(matrix)):
            msg = "GTH coupling matrix entries must be finite"
            raise ValueError(msg)
        if not np.allclose(matrix, matrix.T, atol=1e-12, rtol=0.0):
            msg = "GTH coupling matrix must be symmetric"
            raise ValueError(msg)
        object.__setattr__(self, "angular_momentum", int(angular_momentum))
        object.__setattr__(self, "radius", float(radius))
        object.__setattr__(
            self,
            "coupling_matrix",
            tuple(tuple(float(value) for value in row) for row in matrix),
        )

    @property
    def projector_count(self) -> int:
        """Number of radial projectors in this channel."""

        return len(self.coupling_matrix)


@dataclass(frozen=True)
class PseudopotentialData:
    """Parsed pseudopotential data used by ion-centered local fields."""

    element: str
    format: PseudopotentialFormat
    valence_charge: float
    local_grid: RadialGrid | None = None
    gth_rloc: float | None = None
    gth_coefficients: tuple[float, ...] = ()
    gth_channels: tuple[GTHProjectorChannel, ...] = ()
    nonlocal_projectors: tuple[NonlocalProjectorData, ...] = ()
    nonlocal_coupling_matrix: tuple[tuple[float, ...], ...] = ()
    metadata: dict[str, str | int | float | bool] | None = None
    pseudo_wavefunctions: tuple[PseudoWavefunctionData, ...] = ()
    core_charge_grid: RadialGrid | None = None
    gth_local_only: bool = False

    def __post_init__(self) -> None:
        if type(self.gth_local_only) is not bool:
            msg = "gth_local_only must be a boolean"
            raise TypeError(msg)
        if self.format == PseudopotentialFormat.GTH:
            if len(self.gth_coefficients) > _MAX_GTH_LOCAL_COEFFICIENTS:
                msg = f"GTH supports at most {_MAX_GTH_LOCAL_COEFFICIENTS} local coefficients"
                raise ValueError(msg)
            if any(not np.isfinite(float(value)) for value in self.gth_coefficients):
                msg = "GTH local coefficients must be finite"
                raise ValueError(msg)
            if self.gth_rloc is not None and (
                not np.isfinite(float(self.gth_rloc)) or float(self.gth_rloc) <= 0.0
            ):
                msg = "GTH local radius must be positive and finite"
                raise ValueError(msg)
        if self.gth_local_only:
            if self.format != PseudopotentialFormat.GTH:
                msg = "gth_local_only is valid only for GTH pseudopotentials"
                raise ValueError(msg)
            if not np.isfinite(float(self.valence_charge)) or float(self.valence_charge) <= 0.0:
                msg = "gth_local_only GTH pseudopotential requires positive finite valence charge"
                raise ValueError(msg)
            if (
                self.gth_channels
                or self.nonlocal_projectors
                or self.nonlocal_coupling_matrix
            ):
                msg = (
                    "gth_local_only GTH pseudopotential cannot carry nonlocal "
                    "channels or projectors"
                )
                raise ValueError(msg)

    @property
    def nonlocal_available(self) -> bool:
        """Whether the source file contained nonlocal projector metadata."""

        return bool(self.gth_channels or self.nonlocal_projectors)

    def _is_scalar_norm_conserving_upf(self) -> bool:
        if self.format != PseudopotentialFormat.UPF or self.metadata is None:
            return False
        relativistic = str(self.metadata.get("relativistic", "")).strip().lower()
        return (
            str(self.metadata.get("pseudo_type", "")).strip().upper() == "NC"
            and relativistic in {"", "no", "none", "scalar", "scalar-relativistic"}
            and self.metadata.get("is_ultrasoft") is False
            and self.metadata.get("is_paw") is False
            and self.metadata.get("has_so") is False
            and bool(self.nonlocal_projectors)
            and bool(self.nonlocal_coupling_matrix)
            and all(
                0 <= projector.angular_momentum <= 3
                for projector in self.nonlocal_projectors
            )
        )

    @property
    def periodic_upf_compatible(self) -> bool:
        """Whether this UPF is within the scalar norm-conserving core boundary."""

        return (
            self._is_scalar_norm_conserving_upf()
            and self.metadata is not None
            and self.metadata.get("core_correction") is False
            and self.core_charge_grid is None
        )

    @property
    def periodic_upf_nlcc_compatible(self) -> bool:
        """Whether this UPF is a scalar norm-conserving UPF with valid PP_NLCC."""

        if not self._is_scalar_norm_conserving_upf() or self.metadata is None:
            return False
        if self.metadata.get("core_correction") is not True:
            return False
        local = self.local_grid
        core = self.core_charge_grid
        if (
            local is None
            or core is None
            or local.integration_weights is None
            or core.integration_weights is None
        ):
            return False
        return (
            core.size == local.size
            and np.array_equal(core.radii, local.radii)
            and np.array_equal(core.integration_weights, local.integration_weights)
        )

    def local_potential(self, radius: np.ndarray) -> np.ndarray:
        """Evaluate the local potential in Hartree on radii in bohr."""

        radius_np = np.asarray(radius, dtype=np.float64)
        if self.format == PseudopotentialFormat.GTH:
            return _gth_local_potential(
                radius_np,
                valence_charge=self.valence_charge,
                rloc=_required(self.gth_rloc, "gth_rloc"),
                coefficients=self.gth_coefficients,
            )
        if self.local_grid is None:
            msg = "UPF pseudopotential is missing a local radial grid"
            raise ValueError(msg)
        return self.local_grid.interpolate(radius_np, tail_charge=self.valence_charge)

    def local_derivative(self, radius: np.ndarray) -> np.ndarray:
        """Evaluate ``dV_local/dr`` in Hartree/bohr."""

        radius_np = np.asarray(radius, dtype=np.float64)
        if self.format == PseudopotentialFormat.GTH:
            return _gth_local_derivative(
                radius_np,
                valence_charge=self.valence_charge,
                rloc=_required(self.gth_rloc, "gth_rloc"),
                coefficients=self.gth_coefficients,
            )
        if self.local_grid is None:
            msg = "UPF pseudopotential is missing a local radial grid"
            raise ValueError(msg)
        return self.local_grid.derivative(radius_np, tail_charge=self.valence_charge)


@dataclass(frozen=True)
class Ion:
    """Ion center with a parsed pseudopotential."""

    symbol: str
    position: mx.array
    pseudopotential: PseudopotentialData

    def __init__(
        self,
        symbol: str,
        position: Sequence[float],
        pseudopotential: PseudopotentialData,
    ):
        if len(position) != 3:
            msg = "ion position must have three coordinates"
            raise ValueError(msg)
        if symbol != pseudopotential.element:
            msg = "ion symbol must match pseudopotential element"
            raise ValueError(msg)
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "position", as_mx_array(position))
        object.__setattr__(self, "pseudopotential", pseudopotential)

    @property
    def charge(self) -> float:
        """Valence charge represented by this pseudopotential."""

        return self.pseudopotential.valence_charge


@dataclass(frozen=True)
class IonCollection:
    """Collection of ions and their pseudopotentials."""

    ions: tuple[Ion, ...]

    def __init__(self, ions: Sequence[Ion]):
        if not ions:
            msg = "IonCollection requires at least one ion"
            raise ValueError(msg)
        object.__setattr__(self, "ions", tuple(ions))

    @property
    def centers(self) -> mx.array:
        """Ion center coordinates."""

        return mx.stack([ion.position for ion in self.ions], axis=0)

    @property
    def charges(self) -> tuple[float, ...]:
        """Valence charges."""

        return tuple(float(ion.charge) for ion in self.ions)

    @property
    def symbols(self) -> tuple[str, ...]:
        """Ion symbols."""

        return tuple(ion.symbol for ion in self.ions)

    @property
    def valence_electron_count(self) -> float:
        """Neutral valence electron count."""

        return float(sum(self.charges))

    @property
    def nonlocal_available(self) -> bool:
        """Whether any ion has parsed nonlocal projectors."""

        return any(ion.pseudopotential.nonlocal_available for ion in self.ions)

    @property
    def formats(self) -> tuple[str, ...]:
        """Pseudopotential formats in ion order."""

        return tuple(str(ion.pseudopotential.format) for ion in self.ions)

    def with_positions(self, positions: Sequence[Sequence[float]]) -> IonCollection:
        """Return a copy with updated positions."""

        positions_np = np.asarray(positions, dtype=np.float64)
        if positions_np.shape != (len(self.ions), 3):
            msg = "positions must have shape (n_ions, 3)"
            raise ValueError(msg)
        return IonCollection(
            [
                Ion(ion.symbol, positions_np[index], ion.pseudopotential)
                for index, ion in enumerate(self.ions)
            ]
        )


@dataclass(frozen=True)
class LocalPseudopotentialField:
    """Real-space local potential generated by an `IonCollection`."""

    ions: IonCollection

    @property
    def centers(self) -> mx.array:
        """Ion center coordinates."""

        return self.ions.centers

    @property
    def nonlocal_available(self) -> bool:
        """Whether nonlocal metadata is present."""

        return self.ions.nonlocal_available

    def field(self, grid: RealSpaceGrid) -> mx.array:
        """Evaluate the total local ion potential on a real-space grid."""

        coordinates = np.array(grid.coordinates(), dtype=np.float64)
        potential = np.zeros(grid.shape, dtype=np.float64)
        for ion in self.ions.ions:
            center = np.array(ion.position, dtype=np.float64)
            displacement = np.array(grid.cell.minimum_image(coordinates - center), dtype=np.float64)
            radius = np.linalg.norm(displacement, axis=-1)
            potential += ion.pseudopotential.local_potential(radius)
        return mx.array(potential.astype(np.float32))

    __call__ = field

    def forces(self, density: mx.array, grid: RealSpaceGrid) -> mx.array:
        """Return local electron-ion forces from a density."""

        coordinates = np.array(grid.coordinates(), dtype=np.float64)
        rho = np.array(density, dtype=np.float64)
        forces = []
        for ion in self.ions.ions:
            center = np.array(ion.position, dtype=np.float64)
            displacement = np.array(grid.cell.minimum_image(coordinates - center), dtype=np.float64)
            radius = np.linalg.norm(displacement, axis=-1)
            derivative = ion.pseudopotential.local_derivative(radius)
            unit = np.divide(
                displacement,
                radius[..., None],
                out=np.zeros_like(displacement),
                where=radius[..., None] > 1e-12,
            )
            force = np.sum(rho[..., None] * derivative[..., None] * unit, axis=(0, 1, 2))
            forces.append(force * grid.dv)
        return mx.array(np.asarray(forces, dtype=np.float32))


def _parse_upf_xml(path: Path) -> ET.Element:
    """Parse UPF XML, tolerating raw Fortran namelists inside opaque PP_INFO."""

    raw_text = path.read_text(encoding="utf-8", errors="replace")
    try:
        return ET.fromstring(raw_text)
    except ET.ParseError as err:
        sanitized = re.sub(
            r"<PP_INFO\b[^>]*>.*?</PP_INFO>",
            "<PP_INFO/>",
            raw_text,
            count=1,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if sanitized != raw_text:
            try:
                return ET.fromstring(sanitized)
            except ET.ParseError:
                pass
        msg = f"failed to parse UPF file {path}"
        raise ValueError(msg) from err


def read_upf(path: str | Path) -> PseudopotentialData:
    """Read a UPF v2-style pseudopotential file."""

    root = _parse_upf_xml(Path(path))
    header = root.find("PP_HEADER")
    if header is None:
        msg = "UPF file is missing PP_HEADER"
        raise ValueError(msg)
    element = _required_str(header.attrib.get("element"), "UPF element")
    valence = float(_required_str(header.attrib.get("z_valence"), "UPF z_valence"))
    radii_node = root.find("./PP_MESH/PP_R")
    weights_node = root.find("./PP_MESH/PP_RAB")
    local_node = root.find("PP_LOCAL")
    if radii_node is None or weights_node is None or local_node is None:
        msg = "UPF file is missing PP_R, PP_RAB, or PP_LOCAL"
        raise ValueError(msg)
    radii = _numbers(radii_node.text)
    integration_weights = _numbers(weights_node.text)
    # QE UPF local potentials are conventionally stored in Ry; convert to Hartree.
    local = 0.5 * _numbers(local_node.text)
    if radii.shape != local.shape or radii.shape != integration_weights.shape:
        msg = "UPF PP_R, PP_RAB, and PP_LOCAL sizes do not match"
        raise ValueError(msg)
    radial_grid = RadialGrid(
        radii,
        local,
        integration_weights=integration_weights,
    )
    indexed_projectors: list[tuple[int, NonlocalProjectorData]] = []
    for node in root.iter():
        if not node.tag.startswith("PP_BETA"):
            continue
        angular = int(
            _required_str(node.attrib.get("angular_momentum"), "PP_BETA angular_momentum")
        )
        values_array = _numbers(node.text)
        if not 2 <= values_array.size <= radial_grid.size:
            raise ValueError("UPF PP_BETA size must lie within the radial grid")
        values = tuple(float(item) for item in values_array)
        index = int(node.attrib.get("index", len(indexed_projectors) + 1))
        metadata = {
            "index": index,
            "source": "upf",
        }
        cutoff = node.attrib.get("cutoff_radius")
        projector_grid = (
            radial_grid
            if values_array.size == radial_grid.size
            else RadialGrid(
                radial_grid.radii[: values_array.size],
                radial_grid.values[: values_array.size],
                integration_weights=integration_weights[: values_array.size],
            )
        )
        indexed_projectors.append(
            (
                index,
                NonlocalProjectorData(
                    angular_momentum=angular,
                    values=values,
                    radial_grid=projector_grid,
                    cutoff_radius=None if cutoff is None else float(cutoff),
                    metadata=metadata,
                ),
            )
        )
    indexed_projectors.sort(key=lambda item: item[0])
    if [index for index, _projector in indexed_projectors] != list(
        range(1, len(indexed_projectors) + 1)
    ):
        raise ValueError("UPF PP_BETA indices must be unique and contiguous")
    projectors = [projector for _index, projector in indexed_projectors]
    coupling_matrix: tuple[tuple[float, ...], ...] = ()
    if projectors:
        dij_node = root.find("./PP_NONLOCAL/PP_DIJ")
        if dij_node is None:
            raise ValueError("UPF nonlocal projectors require PP_DIJ")
        dij = 0.5 * _numbers(dij_node.text)
        count = len(projectors)
        if dij.size != count * count:
            raise ValueError("UPF PP_DIJ size must match the projector count")
        matrix = dij.reshape((count, count))
        if not np.isfinite(matrix).all() or not np.allclose(
            matrix,
            matrix.T,
            atol=1.0e-12,
            rtol=0.0,
        ):
            raise ValueError("UPF PP_DIJ must be finite and symmetric")
        coupling_matrix = tuple(
            tuple(float(value) for value in row)
            for row in matrix
        )
        projectors = [
            replace(
                projector,
                coupling=float(matrix[index, index]),
                coefficients=tuple(float(value) for value in matrix[index]),
                metadata={
                    **({} if projector.metadata is None else projector.metadata),
                    "radial_representation": "r_beta",
                    "dij_diagonal_hartree": float(matrix[index, index]),
                },
            )
            for index, projector in enumerate(projectors)
        ]
    pseudo_wavefunctions = _parse_upf_pseudo_wavefunctions(
        root,
        radial_grid,
        integration_weights,
    )
    core_correction = _upf_bool(
        header.attrib.get("core_correction"),
        default=False,
    )
    nlcc_node = root.find("PP_NLCC")
    if nlcc_node is None:
        nlcc_node = root.find("pp_nlcc")
    core_charge_grid: RadialGrid | None = None
    if nlcc_node is not None:
        nlcc_values = _strict_numbers(nlcc_node.text, "UPF PP_NLCC")
        if not np.isfinite(nlcc_values).all():
            raise ValueError("UPF PP_NLCC values must be finite")
        declared_size = nlcc_node.attrib.get("size")
        if declared_size is not None:
            try:
                expected_size = int(declared_size.strip())
            except ValueError as err:
                raise ValueError("UPF PP_NLCC size attribute must be an integer") from err
            if nlcc_values.size != expected_size:
                raise ValueError("UPF PP_NLCC value count does not match its size attribute")
        if not core_correction:
            if nlcc_values.size > 0 and np.any(nlcc_values != 0.0):
                raise ValueError(
                    "UPF PP_NLCC contains non-zero core density while core_correction is False"
                )
        else:
            if nlcc_values.shape != radii.shape:
                raise ValueError("UPF PP_NLCC size does not match PP_R")
            # QE PP_NLCC stores rho_c(r) directly in bohr^-3 on PP_R with PP_RAB weights.
            core_charge_grid = RadialGrid(
                radii,
                nlcc_values,
                integration_weights=integration_weights,
            )
    metadata: dict[str, str | int | float | bool] = {
        "source_path": str(path),
        "version": root.attrib.get("version", ""),
        "pseudo_type": header.attrib.get("pseudo_type", ""),
        "relativistic": header.attrib.get("relativistic", ""),
        "functional": header.attrib.get("functional", ""),
        "is_ultrasoft": _upf_bool(header.attrib.get("is_ultrasoft"), default=False),
        "is_paw": _upf_bool(header.attrib.get("is_paw"), default=False),
        "has_so": _upf_bool(header.attrib.get("has_so"), default=False),
        "core_correction": core_correction,
        "nonlocal_applied": False,
    }
    return PseudopotentialData(
        element=element,
        format=PseudopotentialFormat.UPF,
        valence_charge=valence,
        local_grid=radial_grid,
        nonlocal_projectors=tuple(projectors),
        nonlocal_coupling_matrix=coupling_matrix,
        metadata=metadata,
        pseudo_wavefunctions=pseudo_wavefunctions,
        core_charge_grid=core_charge_grid,
    )


def _parse_upf_pseudo_wavefunctions(
    root: ET.Element,
    radial_grid: RadialGrid,
    integration_weights: np.ndarray,
) -> tuple[PseudoWavefunctionData, ...]:
    """Parse optional UPF v2 ``<PP_PSWFC>`` / ``<PP_CHI.*>`` blocks."""

    pswfc_node = root.find("PP_PSWFC")
    candidates = list(pswfc_node) if pswfc_node is not None else list(root.iter())
    indexed: list[tuple[int, PseudoWavefunctionData]] = []
    for node in candidates:
        if not node.tag.startswith("PP_CHI"):
            continue
        angular_raw = node.attrib.get("l")
        if angular_raw is None:
            angular_raw = node.attrib.get("angular_momentum")
        angular = int(_required_str(angular_raw, "PP_CHI angular_momentum"))
        if angular < 0:
            raise ValueError("UPF PP_CHI angular momentum must be non-negative")
        values_array = _numbers(node.text)
        if not 2 <= values_array.size <= radial_grid.size:
            raise ValueError("UPF PP_CHI size must lie within the radial grid")
        if not np.isfinite(values_array).all():
            raise ValueError("UPF PP_CHI values must be finite")
        index = int(node.attrib.get("index", len(indexed) + 1))
        label = str(node.attrib.get("label", "")).strip()
        occupation = _optional_upf_float(node.attrib.get("occupation"), "PP_CHI occupation")
        pseudo_energy_ry = _optional_upf_float(
            node.attrib.get("pseudo_energy"),
            "PP_CHI pseudo_energy",
        )
        # QE UPF pseudo_energy attributes are stored in Rydberg, convert to Hartree.
        pseudo_energy = None if pseudo_energy_ry is None else 0.5 * pseudo_energy_ry
        cutoff_radius = _optional_upf_float(
            node.attrib.get("cutoff_radius"),
            "PP_CHI cutoff_radius",
        )
        wfc_grid = RadialGrid(
            radial_grid.radii[: values_array.size],
            values_array,
            integration_weights=integration_weights[: values_array.size],
        )
        wfc_metadata: dict[str, str | int | float] = {
            "index": index,
            "source": "upf",
            "radial_representation": "r_chi",
        }
        if "n" in node.attrib and node.attrib["n"].strip():
            try:
                principal_n = int(node.attrib["n"].strip())
            except ValueError as err:
                msg = "UPF PP_CHI n must be an integer >= 1"
                raise ValueError(msg) from err
            if principal_n < 1:
                msg = "UPF PP_CHI n must be an integer >= 1"
                raise ValueError(msg)
            wfc_metadata["n"] = principal_n
        jchi = _optional_upf_float(node.attrib.get("jchi"), "PP_CHI jchi")
        if jchi is not None:
            wfc_metadata["jchi"] = jchi
        indexed.append(
            (
                index,
                PseudoWavefunctionData(
                    angular_momentum=angular,
                    values=tuple(float(item) for item in values_array),
                    radial_grid=wfc_grid,
                    label=label,
                    occupation=occupation,
                    pseudo_energy=pseudo_energy,
                    cutoff_radius=cutoff_radius,
                    index=index,
                    metadata=wfc_metadata,
                ),
            )
        )
    if not indexed:
        return ()
    indexed.sort(key=lambda item: item[0])
    if [index for index, _wfc in indexed] != list(range(1, len(indexed) + 1)):
        raise ValueError("UPF PP_CHI indices must be unique and contiguous")
    return tuple(wfc for _index, wfc in indexed)


def _optional_upf_float(value: str | None, name: str) -> float | None:
    if value is None or not value.strip():
        return None
    parsed = float(value)
    if not np.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def read_gth(
    path_or_database: str | Path,
    *,
    element: str | None = None,
    name: str | None = None,
) -> PseudopotentialData:
    """Read a single GTH file or one entry from a CP2K-style GTH database."""

    path = Path(path_or_database)
    payload = _gth_payload(path.read_text().splitlines())
    if not payload:
        msg = "GTH source is empty"
        raise ValueError(msg)
    if payload[0].lower().startswith("goedecker"):
        (
            parsed_element,
            parsed_name,
            valence,
            functional,
            rloc,
            coefficients,
            channels,
            gth_local_only,
        ) = _parse_standalone_gth(path, payload, element=element)
    else:
        (
            parsed_element,
            parsed_name,
            valence,
            functional,
            rloc,
            coefficients,
            channels,
            gth_local_only,
        ) = _parse_database_gth(payload, element=element, name=name)
    projectors = tuple(
        NonlocalProjectorData(
            angular_momentum=channel.angular_momentum,
            cutoff_radius=channel.radius,
            coefficients=tuple(channel.coupling_matrix[index]),
            coupling=float(channel.coupling_matrix[index][index]),
            metadata={
                "source": "gth",
                "n_projectors": channel.projector_count,
                "projector_index": index,
            },
        )
        for channel in channels
        for index in range(channel.projector_count)
    )
    metadata: dict[str, str | int | float | bool] = {
        "source_path": str(path),
        "name": parsed_name,
        "functional": functional,
        "nonlocal_applied": False,
    }
    return PseudopotentialData(
        element=parsed_element,
        format=PseudopotentialFormat.GTH,
        valence_charge=valence,
        gth_rloc=rloc,
        gth_coefficients=coefficients,
        gth_channels=channels,
        nonlocal_projectors=projectors,
        metadata=metadata,
        gth_local_only=gth_local_only,
    )


def _gth_payload(lines: Sequence[str]) -> list[str]:
    return [
        line
        for raw in lines
        if (line := raw.split("#", 1)[0].strip())
    ]


_MAX_GTH_LOCAL_COEFFICIENTS = 4
_SUPPORTED_GTH_PROJECTOR_COUNTS = {0: 3, 1: 3, 2: 2, 3: 1}


def _parse_gth_float(token: str) -> float:
    normalized = re.sub(r"(?<=[0-9.])([Dd])(?=[+-]?[0-9])", "e", token)
    return float(normalized)


def _is_numeric_token(token: str) -> bool:
    try:
        _parse_gth_float(token)
    except ValueError:
        return False
    return True


def _parse_gth_int(token: str, field: str) -> int:
    try:
        return int(token)
    except ValueError as err:
        msg = f"GTH {field} must be an integer"
        raise ValueError(msg) from err


def _parse_nonlocal_channel_count(line: str) -> int:
    parts = line.split()
    if not parts:
        msg = "GTH nonlocal channel declaration is missing"
        raise ValueError(msg)
    count = _parse_gth_int(parts[0], "nonlocal channel count")
    if count < 0:
        msg = "GTH nonlocal channel count must be non-negative"
        raise ValueError(msg)
    if count > len(_SUPPORTED_GTH_PROJECTOR_COUNTS):
        msg = f"unsupported GTH nonlocal channel count {count}"
        raise ValueError(msg)
    if any(_is_numeric_token(token) for token in parts[1:]):
        msg = "GTH nonlocal channel declaration contains unexpected numeric data"
        raise ValueError(msg)
    return count


def _parse_upper_row(
    tokens: Sequence[str],
    *,
    expected: int,
    label: str,
) -> list[float]:
    values = _leading_floats(tokens)
    if len(values) != expected or any(
        _is_numeric_token(token) for token in tokens[len(values) :]
    ):
        msg = f"{label} row length does not match projector count"
        raise ValueError(msg)
    if not np.all(np.isfinite(values)):
        msg = f"{label} entries must be finite"
        raise ValueError(msg)
    return values


def _upper_matrix(
    first_tokens: Sequence[str],
    remaining_lines: Sequence[str],
    count: int,
) -> tuple[tuple[float, ...], ...]:
    rows = [_parse_upper_row(first_tokens, expected=count, label="GTH coupling matrix")]
    for row_index, line in enumerate(remaining_lines, start=1):
        rows.append(
            _parse_upper_row(
                line.split(),
                expected=count - row_index,
                label="GTH coupling matrix",
            )
        )
    matrix = np.zeros((count, count), dtype=np.float64)
    for row_index, values in enumerate(rows):
        matrix[row_index, row_index:] = values
        matrix[row_index:, row_index] = values
    return tuple(tuple(float(value) for value in row) for row in matrix)


def _parse_channels(
    payload: Sequence[str],
    cursor: int,
    count: int,
    *,
    standalone: bool,
) -> tuple[tuple[GTHProjectorChannel, ...], int]:
    if count < 0:
        msg = "GTH nonlocal channel count must be non-negative"
        raise ValueError(msg)
    if count > len(_SUPPORTED_GTH_PROJECTOR_COUNTS):
        msg = f"unsupported GTH nonlocal channel count {count}"
        raise ValueError(msg)
    channels: list[GTHProjectorChannel] = []
    for angular in range(count):
        if cursor >= len(payload):
            msg = "GTH nonlocal projector block is incomplete"
            raise ValueError(msg)
        parts = payload[cursor].split()
        cursor += 1
        if len(parts) < 2:
            msg = "GTH nonlocal projector line is incomplete"
            raise ValueError(msg)
        radius = _parse_gth_float(parts[0])
        if not np.isfinite(radius) or radius <= 0.0:
            msg = "GTH projector radius must be positive and finite"
            raise ValueError(msg)
        projector_count = _parse_gth_int(parts[1], "projector count")
        if projector_count < 0:
            msg = "GTH projector count must be non-negative"
            raise ValueError(msg)
        if projector_count == 0:
            if any(_is_numeric_token(token) for token in parts[2:]):
                msg = "GTH zero-projector channel cannot carry coupling values"
                raise ValueError(msg)
            continue
        max_supported = _SUPPORTED_GTH_PROJECTOR_COUNTS[angular]
        if projector_count > max_supported:
            msg = f"unsupported GTH projector count {projector_count} for l={angular}"
            raise ValueError(msg)
        if len(parts) < 3:
            msg = "GTH nonlocal projector line is incomplete"
            raise ValueError(msg)
        remaining = payload[cursor : cursor + projector_count - 1]
        if len(remaining) != projector_count - 1:
            msg = "GTH coupling matrix is incomplete"
            raise ValueError(msg)
        matrix = _upper_matrix(parts[2:], remaining, projector_count)
        cursor += projector_count - 1
        channels.append(GTHProjectorChannel(angular, radius, matrix))
        if standalone and angular > 0:
            # Standalone QE GTH files carry an additional spin-orbit coupling
            # matrix after h_ij. The selected scalar-relativistic path records
            # no spin-orbit operator, but the rows still have to be validated.
            so_lines = payload[cursor : cursor + projector_count]
            if len(so_lines) != projector_count:
                msg = "GTH spin-orbit coupling matrix is incomplete"
                raise ValueError(msg)
            for row_index, so_line in enumerate(so_lines):
                _parse_upper_row(
                    so_line.split(),
                    expected=projector_count - row_index,
                    label="GTH spin-orbit coupling matrix",
                )
            cursor += projector_count
    return tuple(channels), cursor


def _parse_gth_local_line(parts: Sequence[str], *, label: str) -> tuple[float, tuple[float, ...]]:
    if len(parts) < 2:
        msg = f"{label} local parameter line is incomplete"
        raise ValueError(msg)
    rloc = _parse_gth_float(parts[0])
    if not np.isfinite(rloc) or rloc <= 0.0:
        msg = "GTH local radius must be positive and finite"
        raise ValueError(msg)
    local_count = _parse_gth_int(parts[1], "local coefficient count")
    if local_count < 0:
        msg = "GTH local coefficient count must be non-negative"
        raise ValueError(msg)
    if local_count > _MAX_GTH_LOCAL_COEFFICIENTS:
        msg = f"GTH supports at most {_MAX_GTH_LOCAL_COEFFICIENTS} local coefficients"
        raise ValueError(msg)
    coefficients = tuple(_leading_floats(parts[2:]))
    if len(coefficients) != local_count or any(
        _is_numeric_token(token) for token in parts[2 + local_count :]
    ):
        msg = "GTH local coefficient count does not match its declaration"
        raise ValueError(msg)
    if not np.all(np.isfinite(coefficients)):
        msg = "GTH local coefficients must be finite"
        raise ValueError(msg)
    return rloc, coefficients


def _parse_standalone_gth(
    path: Path,
    payload: Sequence[str],
    *,
    element: str | None,
) -> tuple[str, str, float, str, float, tuple[float, ...], tuple[GTHProjectorChannel, ...], bool]:
    if len(payload) < 5:
        msg = "standalone GTH entry is incomplete"
        raise ValueError(msg)
    parsed_element = element or _element_from_filename(path)
    charge_parts = payload[1].split()
    if len(charge_parts) < 2:
        msg = "standalone GTH charge line is incomplete"
        raise ValueError(msg)
    zatom = _parse_gth_float(charge_parts[0])
    valence = _parse_gth_float(charge_parts[1])
    if not np.isfinite(zatom) or zatom <= 0.0 or not np.isfinite(valence) or valence <= 0.0:
        msg = "standalone GTH atomic and valence charges must be positive and finite"
        raise ValueError(msg)
    metadata_parts = payload[2].split()
    if len(metadata_parts) < 3:
        msg = "standalone GTH metadata line is incomplete"
        raise ValueError(msg)
    pspcod = _parse_gth_int(metadata_parts[0], "pspcod")
    if pspcod != 10:
        msg = f"unsupported standalone GTH pspcod {pspcod}"
        raise ValueError(msg)
    functional = {
        1: "PZ",
        7: "PW",
        11: "PBE",
        18: "BLYP",
        -101130: "PBE",
    }.get(_parse_gth_int(metadata_parts[1], "functional code"), "unknown")
    lmax = _parse_gth_int(metadata_parts[2], "lmax")
    if lmax < -1 or lmax >= len(_SUPPORTED_GTH_PROJECTOR_COUNTS):
        msg = f"unsupported standalone GTH lmax {lmax}"
        raise ValueError(msg)
    rloc, coefficients = _parse_gth_local_line(payload[3].split(), label="standalone GTH")
    channel_count = _parse_nonlocal_channel_count(payload[4])
    if channel_count != lmax + 1:
        msg = (
            f"standalone GTH nonlocal channel count {channel_count} does not match "
            f"header lmax {lmax}"
        )
        raise ValueError(msg)
    channels, next_cursor = _parse_channels(payload, 5, channel_count, standalone=True)
    if next_cursor < len(payload):
        msg = "standalone GTH entry contains unexpected trailing data after nonlocal block"
        raise ValueError(msg)
    return (
        parsed_element,
        path.name,
        valence,
        functional,
        rloc,
        coefficients,
        channels,
        channel_count == 0,
    )


def _parse_database_gth(
    payload: Sequence[str],
    *,
    element: str | None,
    name: str | None,
) -> tuple[str, str, float, str, float, tuple[float, ...], tuple[GTHProjectorChannel, ...], bool]:
    if element is None and name is None:
        msg = "element or name is required when reading a GTH database"
        raise ValueError(msg)
    for index, line in enumerate(payload):
        parts = line.split()
        if not parts or _is_numeric_token(parts[0]):
            continue
        if element is not None and parts[0] != element:
            continue
        if name is not None and name not in parts[1:]:
            continue
        cursor = index + 1
        if cursor + 3 > len(payload):
            msg = "GTH database entry is incomplete"
            raise ValueError(msg)
        charge_shells = tuple(
            _parse_gth_int(value, "valence shell count") for value in payload[cursor].split()
        )
        if (
            not charge_shells
            or any(shell < 0 for shell in charge_shells)
            or sum(charge_shells) <= 0
        ):
            msg = "GTH valence shell counts must be non-negative integers with positive sum"
            raise ValueError(msg)
        cursor += 1
        rloc, coefficients = _parse_gth_local_line(
            payload[cursor].split(), label="GTH database"
        )
        cursor += 1
        channel_count = _parse_nonlocal_channel_count(payload[cursor])
        cursor += 1
        channels, next_cursor = _parse_channels(payload, cursor, channel_count, standalone=False)
        if next_cursor < len(payload) and _is_numeric_token(payload[next_cursor].split()[0]):
            msg = "GTH database entry contains unexpected trailing numeric data"
            raise ValueError(msg)
        selected_name = name or (parts[1] if len(parts) > 1 else "unknown")
        upper_name = selected_name.upper()
        functional = (
            "PBE"
            if "PBE" in upper_name
            else "BLYP"
            if "BLYP" in upper_name
            else "PW"
            if "PADE" in upper_name or "LDA" in upper_name
            else "unknown"
        )
        return (
            parts[0],
            selected_name,
            float(sum(charge_shells)),
            functional,
            rloc,
            coefficients,
            channels,
            channel_count == 0,
        )
    msg = "requested GTH entry was not found"
    raise ValueError(msg)


def _gth_local_potential(
    radius: np.ndarray,
    *,
    valence_charge: float,
    rloc: float,
    coefficients: Sequence[float],
) -> np.ndarray:
    radius_np = np.asarray(radius, dtype=np.float64)
    x = radius_np / rloc
    erf_term = np.empty_like(radius_np)
    small = radius_np < 1e-10
    erf_term[small] = -valence_charge * sqrt(2.0 / pi) / rloc
    erf_term[~small] = (
        -valence_charge * np.vectorize(erf)(x[~small] / sqrt(2.0)) / radius_np[~small]
    )
    polynomial = np.zeros_like(radius_np)
    for power, coefficient in enumerate(coefficients):
        polynomial += float(coefficient) * x ** (2 * power)
    return erf_term + np.exp(-0.5 * x * x) * polynomial


def _gth_local_derivative(
    radius: np.ndarray,
    *,
    valence_charge: float,
    rloc: float,
    coefficients: Sequence[float],
) -> np.ndarray:
    radius_np = np.asarray(radius, dtype=np.float64)
    x = radius_np / rloc
    derivative = np.zeros_like(radius_np)
    small = radius_np < 1e-8
    large = ~small
    if np.any(large):
        r = radius_np[large]
        xl = x[large]
        erf_values = np.vectorize(erf)(xl / sqrt(2.0))
        gaussian = np.exp(-0.5 * xl * xl)
        coulomb = -valence_charge * (
            sqrt(2.0 / pi) * gaussian * r / rloc - erf_values
        ) / (r * r)
        polynomial = np.zeros_like(r)
        dpolynomial_dx = np.zeros_like(r)
        for power, coefficient in enumerate(coefficients):
            polynomial += float(coefficient) * xl ** (2 * power)
            if power > 0:
                dpolynomial_dx += float(coefficient) * (2 * power) * xl ** (2 * power - 1)
        local = gaussian * (dpolynomial_dx - xl * polynomial) / rloc
        derivative[large] = coulomb + local
    return derivative


def _numbers(text: str | None) -> np.ndarray:
    if text is None:
        return np.array([], dtype=np.float64)
    normalized = text.replace("D", "E").replace("d", "e")
    values = re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[Ee][-+]?\d+)?", normalized)
    return np.asarray([float(value) for value in values], dtype=np.float64)


def _strict_numbers(text: str | None, field: str) -> np.ndarray:
    if text is None:
        return np.array([], dtype=np.float64)
    tokens = text.split()
    values: list[float] = []
    for token in tokens:
        normalized = re.sub(r"(?<=[0-9.])([Dd])(?=[+-]?[0-9])", "e", token)
        try:
            values.append(float(normalized))
        except ValueError as err:
            raise ValueError(f"{field} contains non-numeric token {token!r}") from err
    return np.asarray(values, dtype=np.float64)


def _leading_floats(tokens: Sequence[str]) -> list[float]:
    values = []
    for token in tokens:
        try:
            values.append(_parse_gth_float(token))
        except ValueError:
            break
    return values


def _first_nonzero(values: Sequence[float], *, default: float) -> float:
    for value in values:
        if abs(value) > 1e-12:
            return float(value)
    return default


def _required(value: float | None, name: str) -> float:
    if value is None:
        msg = f"{name} is required"
        raise ValueError(msg)
    return value


def _required_str(value: str | None, name: str) -> str:
    if value is None or not value.strip():
        msg = f"{name} is required"
        raise ValueError(msg)
    return value.strip()


def _upf_bool(value: str | None, *, default: bool) -> bool:
    """Parse one UPF logical attribute without accepting ambiguous values."""

    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"t", "true", ".true.", "1"}:
        return True
    if normalized in {"f", "false", ".false.", "0"}:
        return False
    raise ValueError(f"invalid UPF logical value: {value!r}")


def _element_from_filename(path: Path) -> str:
    match = re.match(r"([A-Z][a-z]?)", path.name)
    if match is None:
        msg = "element is required for single GTH files without an element prefix"
        raise ValueError(msg)
    return match.group(1)
