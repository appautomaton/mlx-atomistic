"""Pure FP64 1D radial atomic Kohn-Sham and pseudopotential solver."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import pi
from types import MappingProxyType

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.dft._atomic_radial_numerics import (
    XCName,
    anderson_mix,
    build_pseudopotential_projectors,
    compute_radial_logarithmic_derivatives,
    evaluate_pseudopotential_local,
    evaluate_radial_xc,
    integrate_shifted_log,
    make_shifted_log_grid,
    normalize_xc_name,
    radial_hartree_potential,
    solve_radial_channel,
)
from mlx_atomistic.dft.pseudopotentials import (
    PseudopotentialData,
    PseudopotentialFormat,
)

_SCALAR_RELATIVISTIC_MODES = frozenset(
    {"", "no", "none", "scalar", "scalar-relativistic"}
)


def _validate_radial_pseudopotential(pseudo: PseudopotentialData) -> None:
    """Validate that ``pseudo`` is supported by the scalar norm-conserving solver."""

    if pseudo.format == PseudopotentialFormat.GTH:
        return
    if pseudo.format != PseudopotentialFormat.UPF:
        msg = f"unsupported pseudopotential format {pseudo.format!r}"
        raise ValueError(msg)
    if pseudo.local_grid is None:
        msg = "UPF pseudopotential is missing a local radial grid"
        raise ValueError(msg)
    metadata = pseudo.metadata
    if metadata is None:
        return

    reasons: list[str] = []
    pseudo_type = str(metadata.get("pseudo_type", "")).strip().upper()
    if (pseudo_type and pseudo_type != "NC") or (
        "source_path" in metadata and pseudo_type != "NC"
    ):
        reasons.append(f"pseudo_type={pseudo_type!r} (expected 'NC')")

    relativistic = str(metadata.get("relativistic", "")).strip().lower()
    if relativistic not in _SCALAR_RELATIVISTIC_MODES:
        reasons.append(f"relativistic={relativistic!r}")

    for flag in ("is_ultrasoft", "is_paw", "has_so", "core_correction"):
        value = metadata.get(flag)
        if value is True:
            reasons.append(f"{flag}=True")
        elif flag in metadata and value is not False:
            reasons.append(f"{flag}={value!r}")

    if reasons:
        details = ", ".join(reasons)
        msg = (
            "radial solver requires a scalar norm-conserving UPF without "
            f"ultrasoft, PAW, core_correction, or spin-orbit terms: {details}"
        )
        raise ValueError(msg)


def _readonly_float64(values: np.ndarray) -> np.ndarray:
    array = np.array(values, dtype=np.float64, copy=True)
    array.setflags(write=False)
    return array


def _validate_positive_int(value: object, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be an integer >= {minimum}"
        raise ValueError(msg)
    parsed = int(value)
    if parsed < minimum:
        msg = f"{name} must be an integer >= {minimum}"
        raise ValueError(msg)
    return parsed


def _validate_positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        msg = f"{name} must be finite and positive"
        raise ValueError(msg)
    parsed = float(value)
    if not np.isfinite(parsed) or parsed <= 0.0:
        msg = f"{name} must be finite and positive"
        raise ValueError(msg)
    return parsed


def _validate_occupations(
    occupations: Mapping[tuple[int, int], float],
) -> dict[tuple[int, int], float]:
    if not isinstance(occupations, Mapping) or not occupations:
        msg = "occupations must be a non-empty mapping of (n, l) to electron count"
        raise ValueError(msg)
    parsed: dict[tuple[int, int], float] = {}
    for key, value in occupations.items():
        if not isinstance(key, tuple) or len(key) != 2:
            msg = "occupation keys must be (n, l) integer pairs"
            raise ValueError(msg)
        n_q, l_q = key
        if (
            isinstance(n_q, bool)
            or isinstance(l_q, bool)
            or not isinstance(n_q, (int, np.integer))
            or not isinstance(l_q, (int, np.integer))
        ):
            msg = "occupation keys must be (n, l) integer pairs"
            raise ValueError(msg)
        n_int, l_int = int(n_q), int(l_q)
        if n_int < 1 or l_int < 0 or l_int >= n_int:
            msg = f"invalid quantum numbers (n={n_int}, l={l_int})"
            raise ValueError(msg)
        if isinstance(value, bool) or not isinstance(
            value,
            (int, float, np.integer, np.floating),
        ):
            msg = f"occupation for {(n_int, l_int)} must be a finite scalar"
            raise ValueError(msg)
        occ = float(value)
        max_occ = float(2 * (2 * l_int + 1))
        if not np.isfinite(occ) or occ < 0.0 or occ > max_occ + 1.0e-12:
            msg = f"occupation for {(n_int, l_int)} must lie in [0, {max_occ:g}]"
            raise ValueError(msg)
        parsed[(n_int, l_int)] = occ
    return parsed


@dataclass(frozen=True)
class RadialAtomResult:
    """Self-consistent spherical radial Kohn-Sham solution in atomic units.

    Radial wavefunctions store ``u_nl(r) = r * R_nl(r)`` normalized so that
    ``int_0^inf u_nl(r)^2 dr = 1``, using a deterministic sign convention in
    which the outer valence tail is positive. All output arrays are read-only
    float64 views on ``r_grid``.

    Attributes:
        r_grid: Strictly increasing radial coordinates in bohr (read-only float64).
        eigenvalues: Immutable mapping from ``(n, l)`` to orbital eigenvalue in
            Hartree.
        radial_wavefunctions: Immutable mapping from ``(n, l)`` to normalized
            ``u_nl(r) = r * R_nl(r)`` arrays (read-only float64).
        effective_potential: Local effective potential ``V_eff(r)`` in Hartree
            on ``r_grid`` (read-only float64). If the iteration limit was
            reached without convergence, this is the next mixed guess.
        total_energy: Total atomic Kohn-Sham energy in Hartree.
        converged: Whether the SCF potential residual met the target tolerance.
        iterations: Number of SCF iterations performed.
        pseudo: Optional pseudopotential attached when solved via
            `solve_pseudopotential_atom`, enabling direct nonlocal evaluation
            in `radial_logarithmic_derivative`.
    """

    r_grid: np.ndarray
    eigenvalues: Mapping[tuple[int, int], float]
    radial_wavefunctions: Mapping[tuple[int, int], np.ndarray]
    effective_potential: np.ndarray
    total_energy: float
    converged: bool
    iterations: int
    pseudo: PseudopotentialData | None = None

    def __post_init__(self) -> None:
        r_ro = _readonly_float64(self.r_grid)
        v_ro = _readonly_float64(self.effective_potential)
        evals_map = MappingProxyType(
            {tuple(key): float(val) for key, val in self.eigenvalues.items()}
        )
        wfcs_map = MappingProxyType(
            {
                tuple(key): _readonly_float64(val)
                for key, val in self.radial_wavefunctions.items()
            }
        )
        object.__setattr__(self, "r_grid", r_ro)
        object.__setattr__(self, "effective_potential", v_ro)
        object.__setattr__(self, "eigenvalues", evals_map)
        object.__setattr__(self, "radial_wavefunctions", wfcs_map)
        object.__setattr__(self, "total_energy", float(self.total_energy))
        object.__setattr__(self, "converged", bool(self.converged))
        object.__setattr__(self, "iterations", int(self.iterations))


def _run_radial_scf(
    *,
    v_ext: np.ndarray,
    r: np.ndarray,
    rp: np.ndarray,
    step: float,
    occupations: dict[tuple[int, int], float],
    xc_name: XCName,
    max_iterations: int,
    tolerance: float,
    mixing_beta: float,
    include_hartree: bool,
    all_electron_indexing: bool,
    nonlocal_by_l: Mapping[int, tuple[np.ndarray, np.ndarray]] | None,
    pseudo: PseudopotentialData | None,
) -> RadialAtomResult:
    by_l: dict[int, list[tuple[int, float]]] = {}
    for (n_q, l_q), occ in occupations.items():
        by_l.setdefault(l_q, []).append((n_q, occ))
    for l_q in by_l:
        by_l[l_q].sort()

    v_eff = np.array(v_ext, dtype=np.float64, copy=True)
    res_weight = r / (1.0 + r)
    v_history: list[np.ndarray] = []
    r_history: list[np.ndarray] = []

    converged = False
    iterations = 0
    evals_map: dict[tuple[int, int], float] = {}
    u_map: dict[tuple[int, int], np.ndarray] = {}
    q_rad = np.zeros_like(r)
    v_h = np.zeros_like(r)
    eps_xc = np.zeros_like(r)
    v_xc = np.zeros_like(r)

    for iteration in range(1, max_iterations + 1):
        iterations = iteration
        q_rad = np.zeros_like(r)
        evals_map = {}
        u_map = {}
        for l_q, states in sorted(by_l.items()):
            nl_channel = None if nonlocal_by_l is None else nonlocal_by_l.get(l_q)
            if all_electron_indexing:
                n_states = max(n_q - l_q for n_q, _occ in states)
            else:
                n_states = len(states)
            evals, wavefunctions = solve_radial_channel(
                r,
                rp,
                step,
                v_eff,
                angular_momentum=l_q,
                n_states=n_states,
                nonlocal_channel=nl_channel,
            )
            for pos_idx, (n_q, occ) in enumerate(states):
                eig_idx = (n_q - l_q - 1) if all_electron_indexing else pos_idx
                evals_map[(n_q, l_q)] = float(evals[eig_idx])
                u_state = wavefunctions[eig_idx]
                u_map[(n_q, l_q)] = u_state
                if occ > 0.0:
                    q_rad += occ * (u_state * u_state)
            # Sparse shell requests need intermediate states only during this solve.
            del wavefunctions

        has_density = bool(np.any(q_rad > 0.0))
        if include_hartree and has_density:
            v_h = radial_hartree_potential(r, rp, step, q_rad)
        else:
            v_h = np.zeros_like(r)
        if xc_name != "none" and has_density:
            n_elec = q_rad / (4.0 * pi * r * r)
            eps_xc, v_xc = evaluate_radial_xc(xc_name, n_elec, r, rp, step)
        else:
            eps_xc = np.zeros_like(r)
            v_xc = np.zeros_like(r)

        v_out = v_ext + v_h + v_xc
        residual = v_out - v_eff
        weighted_err = float(np.max(np.abs(residual * res_weight)))
        if weighted_err <= tolerance:
            converged = True
            v_eff = v_out
            break

        v_history.append(v_eff.copy())
        r_history.append(residual.copy())
        if len(v_history) > 8:
            v_history.pop(0)
            r_history.pop(0)
        v_eff = anderson_mix(v_history, r_history, beta=mixing_beta, weight=res_weight)

    e_eig = sum(occ * evals_map[key] for key, occ in occupations.items())
    e_hartree = 0.5 * integrate_shifted_log(q_rad * v_h, rp, step) if include_hartree else 0.0
    e_xc = integrate_shifted_log(q_rad * eps_xc, rp, step)
    v_xc_int = integrate_shifted_log(q_rad * v_xc, rp, step)
    total_energy = float(e_eig - e_hartree + e_xc - v_xc_int)
    return RadialAtomResult(
        r_grid=r,
        eigenvalues=evals_map,
        radial_wavefunctions=u_map,
        effective_potential=v_eff,
        total_energy=total_energy,
        converged=converged,
        iterations=iterations,
        pseudo=pseudo,
    )


def solve_all_electron_atom(
    atomic_number: int,
    occupations: Mapping[tuple[int, int], float],
    *,
    xc: str = "lda",
    r_max: float = 40.0,
    n_grid: int = 3000,
    grid_scale: float | None = None,
    max_iterations: int = 120,
    tolerance: float = 1.0e-10,
    mixing_beta: float = 0.35,
    include_hartree: bool = True,
) -> RadialAtomResult:
    """Solve the non-relativistic spherical all-electron Kohn-Sham equations.

    Uses a shifted logarithmic grid ``r_i = a * (exp(i * h) - 1)`` with exact
    Dirichlet boundary ``u(0) = 0``, symmetric tridiagonal eigensolves in
    float64, cubic-spline radial Poisson quadrature, and Anderson DIIS mixing.
    The default ``xc="lda"`` uses Dirac exchange plus Vosko-Wilk-Nusair (VWN)
    correlation, matching NIST SRD 141 spherical LDA tables.
    Check ``converged`` before using the solution. The SCF tolerance controls
    the potential residual on the chosen grid. Increase ``n_grid`` separately
    to check the total energy, especially for tightly bound core states.

    Args:
        atomic_number: Nuclear charge ``Z >= 1``.
        occupations: Mapping from ``(n, l)`` quantum numbers to shell electron
            occupations in ``[0, 2 * (2 * l + 1)]``.
        xc: Exchange-correlation functional (``"lda"`` / ``"lda_vwn"``,
            ``"lda_pz81"``, ``"lda_pw92"``, ``"pbe"``, or ``"none"``).
            Defaults to ``"lda"``.
        r_max: Outer radial boundary in bohr. Defaults to ``40.0``.
        n_grid: Number of interior radial grid points. Defaults to ``3000``.
            The second-order discretization gives a silicon LDA total
            energy error of about 2.2e-4 Hartree at this resolution and
            5.4e-5 Hartree at 6000 points against NIST SRD 141.
        grid_scale: Shifted-log scale parameter ``a`` in bohr. Defaults to
            ``0.01 / atomic_number``.
        max_iterations: Maximum SCF iterations. Defaults to ``120``.
        tolerance: Potential convergence threshold in Hartree. Defaults to
            ``1e-10``.
        mixing_beta: Linear damping factor inside Anderson DIIS mixing.
            Defaults to ``0.35``.
        include_hartree: Whether to include the Hartree electrostatic term.
            Set ``False`` with ``xc="none"`` for exact bare-Coulomb checks.
            Defaults to ``True``.

    Returns:
        A `RadialAtomResult` in atomic units (bohr and Hartree).

    Raises:
        ValueError: If atomic number, occupations, grid controls, or xc name
            are invalid.
    """

    z_val = _validate_positive_int(atomic_number, "atomic_number", minimum=1)
    parsed_occ = _validate_occupations(occupations)
    rmax = _validate_positive_float(r_max, "r_max")
    count = _validate_positive_int(n_grid, "n_grid", minimum=50)
    scale = (
        0.01 / float(z_val)
        if grid_scale is None
        else _validate_positive_float(grid_scale, "grid_scale")
    )
    max_iter = _validate_positive_int(max_iterations, "max_iterations", minimum=1)
    tol = _validate_positive_float(tolerance, "tolerance")
    beta = _validate_positive_float(mixing_beta, "mixing_beta")
    if beta > 1.0:
        msg = "mixing_beta must lie in (0, 1]"
        raise ValueError(msg)

    max_required = max(n_q - l_q for n_q, l_q in parsed_occ)
    if max_required > count:
        msg = (
            f"requested radial state count ({max_required}) exceeds "
            f"n_grid ({count})"
        )
        raise ValueError(msg)

    resolved_xc = normalize_xc_name(xc)
    # Include both rows of the shifted tridiagonal solve and possible work copies.
    _admission.admit(additional_bytes=8 * count * (36 + 2 * max_required + len(parsed_occ)))
    r, rp, step = make_shifted_log_grid(grid_scale=scale, r_max=rmax, n_grid=count)
    v_ext = -float(z_val) / r
    return _run_radial_scf(
        v_ext=v_ext,
        r=r,
        rp=rp,
        step=step,
        occupations=parsed_occ,
        xc_name=resolved_xc,
        max_iterations=max_iter,
        tolerance=tol,
        mixing_beta=beta,
        include_hartree=bool(include_hartree),
        all_electron_indexing=True,
        nonlocal_by_l=None,
        pseudo=None,
    )


def solve_pseudopotential_atom(
    pseudo: PseudopotentialData,
    valence_occupations: Mapping[tuple[int, int], float],
    *,
    xc: str = "lda",
    r_max: float = 40.0,
    n_grid: int = 600,
    grid_scale: float = 0.005,
    max_iterations: int = 120,
    tolerance: float = 1.0e-10,
    mixing_beta: float = 0.3,
) -> RadialAtomResult:
    """Solve the spherical radial Kohn-Sham equations for a GTH or UPF ion.

    Builds the local ionic potential and separable nonlocal radial projectors
    in Hartree and solves the valence eigenstates on a shifted logarithmic
    grid. Lowest eigenstates in each angular channel are assigned to the
    requested ``(n, l)`` shells in ascending ``n`` order, yielding nodeless
    pseudo-wavefunctions for ground-state valence configurations.

    Args:
        pseudo: Parsed `PseudopotentialData` in GTH or UPF format.
        valence_occupations: Mapping from valence ``(n, l)`` quantum numbers to
            electron occupations in ``[0, 2 * (2 * l + 1)]``.
        xc: Exchange-correlation functional (``"lda"`` / ``"lda_vwn"``,
            ``"lda_pz81"``, ``"lda_pw92"``, ``"pbe"``, or ``"none"``).
            Defaults to ``"lda"``.
        r_max: Outer radial boundary in bohr. Defaults to ``40.0``.
        n_grid: Number of interior radial grid points. Defaults to ``600``.
        grid_scale: Shifted-log scale parameter ``a`` in bohr. Defaults to
            ``0.005``.
        max_iterations: Maximum SCF iterations. Defaults to ``120``.
        tolerance: Potential convergence threshold in Hartree. Defaults to
            ``1e-10``.
        mixing_beta: Linear damping factor inside Anderson DIIS mixing.
            Defaults to ``0.3``.

    Returns:
        A `RadialAtomResult` with ``pseudo`` attached. Check ``converged``
        before using the state for nonlocal logarithmic-derivative analysis.

    Raises:
        TypeError: If ``pseudo`` is not a `PseudopotentialData`.
        ValueError: If valence occupations, grid controls, xc name, or
            pseudopotential projectors are invalid.
    """

    if not isinstance(pseudo, PseudopotentialData):
        msg = "pseudo must be a PseudopotentialData instance"
        raise TypeError(msg)
    _validate_radial_pseudopotential(pseudo)
    parsed_occ = _validate_occupations(valence_occupations)
    rmax = _validate_positive_float(r_max, "r_max")
    count = _validate_positive_int(n_grid, "n_grid", minimum=50)
    scale = _validate_positive_float(grid_scale, "grid_scale")
    max_iter = _validate_positive_int(max_iterations, "max_iterations", minimum=1)
    tol = _validate_positive_float(tolerance, "tolerance")
    beta = _validate_positive_float(mixing_beta, "mixing_beta")
    if beta > 1.0:
        msg = "mixing_beta must lie in (0, 1]"
        raise ValueError(msg)

    counts_by_l: dict[int, int] = {}
    for _n_q, l_q in parsed_occ:
        counts_by_l[l_q] = counts_by_l.get(l_q, 0) + 1
    max_required = max(counts_by_l.values())
    if max_required > count:
        msg = (
            f"requested radial state count ({max_required}) exceeds "
            f"n_grid ({count})"
        )
        raise ValueError(msg)

    resolved_xc = normalize_xc_name(xc)
    projector_count = (
        sum(channel.projector_count for channel in pseudo.gth_channels)
        + len(pseudo.nonlocal_projectors)
    )
    nonlocal_channels = {channel.angular_momentum for channel in pseudo.gth_channels}
    nonlocal_channels.update(projector.angular_momentum for projector in pseudo.nonlocal_projectors)
    workspace_bytes = 8 * count * (36 + 2 * max_required + len(parsed_occ) + projector_count)
    if nonlocal_channels.intersection(counts_by_l):
        # A nonlocal channel uses a dense float64 Hamiltonian and LAPACK work.
        workspace_bytes += 4 * 8 * count**2
    _admission.admit(additional_bytes=workspace_bytes)
    r, rp, step = make_shifted_log_grid(grid_scale=scale, r_max=rmax, n_grid=count)
    v_ext = evaluate_pseudopotential_local(pseudo, r)
    if not np.isfinite(v_ext).all():
        msg = "pseudopotential local potential produced non-finite values"
        raise ValueError(msg)
    nonlocal_by_l = build_pseudopotential_projectors(pseudo, r)
    return _run_radial_scf(
        v_ext=v_ext,
        r=r,
        rp=rp,
        step=step,
        occupations=parsed_occ,
        xc_name=resolved_xc,
        max_iterations=max_iter,
        tolerance=tol,
        mixing_beta=beta,
        include_hartree=True,
        all_electron_indexing=False,
        nonlocal_by_l=nonlocal_by_l,
        pseudo=pseudo,
    )


def radial_logarithmic_derivative(
    r_grid: Sequence[float] | np.ndarray,
    potential_or_pseudo: np.ndarray | RadialAtomResult | PseudopotentialData,
    *,
    l: int,  # noqa: E741
    r_match: float,
    energies_hartree: Sequence[float] | np.ndarray,
    screening_potential: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate ``r_match * u'_l(r_match, E) / u_l(r_match, E)`` across energies.

    Integrates the radial Schrodinger equation outward via 4th-order Numerov
    for both purely local effective potentials and separable nonlocal GTH/UPF
    pseudopotentials. Passing a `RadialAtomResult` from
    `solve_pseudopotential_atom` automatically combines its self-consistent
    screening potential with its nonlocal projectors.

    Args:
        r_grid: Strictly increasing radial grid in bohr.
        potential_or_pseudo: Local effective potential array on ``r_grid``, a
            `RadialAtomResult`, or a `PseudopotentialData`.
        l: Non-negative angular momentum quantum number.
        r_match: Matching radius in bohr strictly inside ``r_grid``.
        energies_hartree: One-dimensional sequence of scattering energies in
            Hartree.
        screening_potential: Optional Hartree plus XC screening potential added
            to ``pseudo.local_potential(r_grid)`` when ``potential_or_pseudo``
            is a raw `PseudopotentialData`. Defaults to ``None``.

    Returns:
        Float64 array of dimensionless logarithmic derivatives
        ``r_match * u'_l(r_match, E) / u_l(r_match, E)`` aligned with
        ``energies_hartree``.

    Raises:
        TypeError: If ``potential_or_pseudo`` has an unsupported type.
        ValueError: If ``r_grid``, ``l``, ``r_match``, ``energies_hartree``,
            or potential shapes are invalid.
    """

    r = np.asarray(r_grid, dtype=np.float64)
    if r.ndim != 1 or r.size < 4 or not np.isfinite(r).all():
        msg = "r_grid must be a finite 1D array with at least 4 points"
        raise ValueError(msg)
    if np.any(r < 0.0) or np.any(np.diff(r) <= 0.0):
        msg = "r_grid must be non-negative and strictly increasing"
        raise ValueError(msg)
    l_val = _validate_positive_int(l, "l", minimum=0)
    match_r = _validate_positive_float(r_match, "r_match")
    if match_r <= float(r[0]) or match_r >= float(r[-1]):
        msg = "r_match must lie strictly inside r_grid"
        raise ValueError(msg)

    energies = np.asarray(energies_hartree, dtype=np.float64)
    if energies.ndim != 1 or energies.size == 0 or not np.isfinite(energies).all():
        msg = "energies_hartree must be a non-empty finite 1D sequence"
        raise ValueError(msg)

    nonlocal_channel: tuple[np.ndarray, np.ndarray] | None = None
    if isinstance(potential_or_pseudo, RadialAtomResult):
        if screening_potential is not None:
            msg = "screening_potential cannot be combined with a RadialAtomResult"
            raise ValueError(msg)
        if potential_or_pseudo.r_grid.shape != r.shape or not np.allclose(
            potential_or_pseudo.r_grid,
            r,
            rtol=1.0e-12,
            atol=1.0e-12,
        ):
            msg = "r_grid must match RadialAtomResult.r_grid"
            raise ValueError(msg)
        v_eff = np.asarray(potential_or_pseudo.effective_potential, dtype=np.float64)
        if potential_or_pseudo.pseudo is not None:
            _validate_radial_pseudopotential(potential_or_pseudo.pseudo)
            nonlocal_channel = build_pseudopotential_projectors(
                potential_or_pseudo.pseudo,
                r,
            ).get(l_val)
    elif isinstance(potential_or_pseudo, PseudopotentialData):
        _validate_radial_pseudopotential(potential_or_pseudo)
        v_eff = evaluate_pseudopotential_local(potential_or_pseudo, r)
        if screening_potential is not None:
            screen = np.asarray(screening_potential, dtype=np.float64)
            if screen.shape != r.shape or not np.isfinite(screen).all():
                msg = "screening_potential must be finite with the same shape as r_grid"
                raise ValueError(msg)
            v_eff = v_eff + screen
        nonlocal_channel = build_pseudopotential_projectors(
            potential_or_pseudo,
            r,
        ).get(l_val)
    elif isinstance(potential_or_pseudo, (np.ndarray, Sequence)) and not isinstance(
        potential_or_pseudo,
        (str, bytes),
    ):
        if screening_potential is not None:
            msg = "screening_potential is only valid with PseudopotentialData"
            raise ValueError(msg)
        v_eff = np.asarray(potential_or_pseudo, dtype=np.float64)
        if v_eff.shape != r.shape or not np.isfinite(v_eff).all():
            msg = "potential must be finite with the same shape as r_grid"
            raise ValueError(msg)
    else:
        msg = (
            "potential_or_pseudo must be a potential array, RadialAtomResult, "
            "or PseudopotentialData"
        )
        raise TypeError(msg)

    return compute_radial_logarithmic_derivatives(
        r,
        v_eff,
        angular_momentum=l_val,
        r_match=match_r,
        energies_hartree=energies,
        nonlocal_channel=nonlocal_channel,
    )
