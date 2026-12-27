"""Small diagnostic summaries for MD results."""

from __future__ import annotations

from typing import Any

import numpy as np


def _as_1d_float(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float64).reshape(-1)


def _as_1d_int(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.int64).reshape(-1)


def _result_is_finite(
    result: Any,
    *,
    total_energy: np.ndarray,
    temperature: np.ndarray,
) -> bool:
    """Return whether all observed numeric diagnostics and final state arrays are finite."""

    arrays: list[np.ndarray] = [total_energy, temperature]
    for attr in ("potential_energy", "kinetic_energy", "constraint_max_error"):
        if hasattr(result, attr):
            raw = getattr(result, attr)
            if raw is not None:
                arrays.append(np.asarray(raw, dtype=np.float64))
    if getattr(result, "pressure_measured", True) and hasattr(result, "pressure"):
        raw_pressure = result.pressure
        if raw_pressure is not None:
            arrays.append(np.asarray(raw_pressure, dtype=np.float64))
    if hasattr(result, "potential_energy_by_term"):
        term_map = result.potential_energy_by_term
        if term_map:
            for series in term_map.values():
                arrays.append(np.asarray(series, dtype=np.float64))
    final_state = getattr(result, "final_state", None)
    if final_state is not None:
        for attr in ("positions", "velocities", "forces"):
            if hasattr(final_state, attr):
                raw = getattr(final_state, attr)
                if raw is not None:
                    arrays.append(np.asarray(raw, dtype=np.float64))
        if hasattr(final_state, "time") and final_state.time is not None:
            arrays.append(np.asarray([float(final_state.time)], dtype=np.float64))

    saw_any = False
    for arr in arrays:
        if arr.size == 0:
            continue
        saw_any = True
        if not np.all(np.isfinite(arr)):
            return False
    return saw_any


def _resolve_step_bounds(
    *,
    diag_steps: np.ndarray | None,
    samp_steps: np.ndarray | None,
    final_state_step: int | None,
    n_diag: int,
) -> tuple[int | None, int | None, int | None]:
    """Resolve verified ``(initial_step, final_step, steps)`` from existing metadata."""

    has_step_metadata = (
        diag_steps is not None
        or samp_steps is not None
        or final_state_step is not None
    )
    if not has_step_metadata:
        if n_diag >= 1:
            return 0, n_diag - 1, n_diag - 1
        return None, None, None

    if diag_steps is not None and diag_steps.size > 1 and np.any(np.diff(diag_steps) < 0):
        msg = "diagnostic_steps must be non-decreasing"
        raise ValueError(msg)
    if samp_steps is not None and samp_steps.size > 1 and np.any(np.diff(samp_steps) < 0):
        msg = "sampled_steps must be non-decreasing"
        raise ValueError(msg)

    if final_state_step is not None:
        final_step: int | None = final_state_step
    elif diag_steps is not None and diag_steps.size > 0:
        final_step = int(diag_steps[-1])
    elif samp_steps is not None and samp_steps.size > 0:
        final_step = int(samp_steps[-1])
    else:
        final_step = None

    start_candidates: list[int] = []
    if diag_steps is not None and diag_steps.size >= 2:
        start_candidates.append(int(diag_steps[0]))
    if samp_steps is not None and samp_steps.size >= 1:
        start_candidates.append(int(samp_steps[0]))

    if start_candidates:
        initial_step: int | None = min(start_candidates)
    elif final_step == 0:
        initial_step = 0
    else:
        initial_step = None

    if initial_step is not None and final_step is not None:
        if final_step < initial_step:
            msg = (
                f"final step {final_step} precedes initial step {initial_step} "
                "in MD result"
            )
            raise ValueError(msg)
        steps: int | None = final_step - initial_step
    else:
        steps = None
    return initial_step, final_step, steps


def _resolve_time_bounds(
    *,
    diag_steps: np.ndarray | None,
    diag_time: np.ndarray | None,
    samp_steps: np.ndarray | None,
    samp_time: np.ndarray | None,
    final_state_time: float | None,
    initial_step: int | None,
    final_step: int | None,
    has_final_diagnostic: bool,
) -> tuple[float | None, float | None, float | None]:
    """Resolve verified ``(initial_time, final_time, elapsed_time)`` when available."""

    if final_state_time is not None:
        final_time: float | None = final_state_time
    elif (
        has_final_diagnostic
        and diag_time is not None
        and diag_time.size > 0
    ):
        final_time = float(diag_time[-1])
    elif (
        samp_time is not None
        and samp_steps is not None
        and samp_time.size == samp_steps.size
        and samp_time.size > 0
        and (final_step is None or int(samp_steps[-1]) == final_step)
    ):
        final_time = float(samp_time[-1])
    else:
        final_time = None

    initial_time: float | None = None
    if initial_step is not None:
        if (
            diag_time is not None
            and diag_steps is not None
            and diag_time.size == diag_steps.size
            and diag_time.size > 0
            and int(diag_steps[0]) == initial_step
        ):
            initial_time = float(diag_time[0])
        elif (
            samp_time is not None
            and samp_steps is not None
            and samp_time.size == samp_steps.size
            and samp_time.size > 0
            and int(samp_steps[0]) == initial_step
        ):
            initial_time = float(samp_time[0])
        elif initial_step == final_step and final_time is not None:
            initial_time = final_time

    elapsed_time = (
        float(final_time - initial_time)
        if initial_time is not None and final_time is not None
        else None
    )
    return initial_time, final_time, elapsed_time


def summarize_md_result(
    result: Any,
    *,
    ensemble: str | None = None,
) -> dict[str, Any]:
    """Return notebook- and CLI-friendly scalar diagnostics for an MD result.

    Resolves elapsed steps from retained step metadata instead of counting
    retained energy samples, preserving nonzero resumed starting steps and
    sparse diagnostic strides. When initial or full diagnostic history is not
    retained (for example under ``retain_diagnostics=False`` or empty series),
    unavailable summary quantities such as ``steps``, ``initial_total_energy``,
    ``mean_temperature``, and ``max_energy_drift`` are reported explicitly as
    ``None`` rather than invented as zero or an unverified trajectory length.

    Args:
        result: MD result object such as `NVEResult`, `NVTResult`, `NPTResult`,
            or `SimulationResult`.
        ensemble: Optional ensemble label overriding inference from result
            attributes. Defaults to ``None``.

    Returns:
        Dictionary of Python scalars (or ``None`` where unavailable) describing
        step and time bounds, finiteness, temperature, total energy, drift, and
        optional neighbor, constraint, and per-term potential diagnostics.

    Raises:
        ValueError: If retained step metadata is non-monotonic, inconsistent in
            length with energy or temperature series, or has a final step
            preceding the initial step.
    """

    temperature = _as_1d_float(result.temperature)
    total_energy = _as_1d_float(result.total_energy)
    if temperature.size != total_energy.size:
        msg = (
            f"temperature length {temperature.size} does not match "
            f"total_energy length {total_energy.size}"
        )
        raise ValueError(msg)
    n_diag = int(total_energy.size)

    diag_steps = (
        _as_1d_int(result.diagnostic_steps)
        if hasattr(result, "diagnostic_steps") and result.diagnostic_steps is not None
        else None
    )
    if diag_steps is not None and diag_steps.size != n_diag:
        msg = (
            f"diagnostic_steps length {diag_steps.size} does not match "
            f"total_energy length {n_diag}"
        )
        raise ValueError(msg)
    diag_time = (
        _as_1d_float(result.diagnostic_time)
        if hasattr(result, "diagnostic_time") and result.diagnostic_time is not None
        else None
    )
    if diag_time is not None and diag_time.size != n_diag:
        msg = (
            f"diagnostic_time length {diag_time.size} does not match "
            f"total_energy length {n_diag}"
        )
        raise ValueError(msg)

    samp_steps = (
        _as_1d_int(result.sampled_steps)
        if hasattr(result, "sampled_steps") and result.sampled_steps is not None
        else None
    )
    samp_time = (
        _as_1d_float(result.sampled_time)
        if hasattr(result, "sampled_time") and result.sampled_time is not None
        else None
    )

    final_state = getattr(result, "final_state", None)
    final_state_step = (
        int(final_state.step)
        if final_state is not None and hasattr(final_state, "step")
        else None
    )
    final_state_time = (
        float(final_state.time)
        if final_state is not None
        and hasattr(final_state, "time")
        and final_state.time is not None
        else None
    )

    has_step_metadata = (
        diag_steps is not None
        or samp_steps is not None
        or final_state_step is not None
    )
    initial_step, final_step, steps = _resolve_step_bounds(
        diag_steps=diag_steps,
        samp_steps=samp_steps,
        final_state_step=final_state_step,
        n_diag=n_diag,
    )

    if not has_step_metadata:
        has_initial_diag = n_diag >= 1
        has_final_diag = n_diag >= 1
    else:
        has_initial_diag = (
            n_diag >= 1
            and initial_step is not None
            and diag_steps is not None
            and int(diag_steps[0]) == initial_step
        )
        has_final_diag = (
            n_diag >= 1
            and (
                final_step is None
                or diag_steps is None
                or int(diag_steps[-1]) == final_step
            )
        )
    has_full_diag_span = has_initial_diag and has_final_diag

    initial_time, final_time, elapsed_time = _resolve_time_bounds(
        diag_steps=diag_steps,
        diag_time=diag_time,
        samp_steps=samp_steps,
        samp_time=samp_time,
        final_state_time=final_state_time,
        initial_step=initial_step,
        final_step=final_step,
        has_final_diagnostic=has_final_diag,
    )

    if ensemble is not None:
        resolved_ensemble = ensemble
    elif hasattr(result, "target_pressure"):
        resolved_ensemble = "npt"
    elif hasattr(result, "target_temperature"):
        resolved_ensemble = "nvt"
    else:
        resolved_ensemble = "nve"

    finite = _result_is_finite(
        result,
        total_energy=total_energy,
        temperature=temperature,
    )

    initial_temperature = float(temperature[0]) if has_initial_diag else None
    final_temperature = float(temperature[-1]) if has_final_diag else None
    mean_temperature = float(np.mean(temperature)) if has_full_diag_span else None

    initial_total_energy = float(total_energy[0]) if has_initial_diag else None
    final_total_energy = float(total_energy[-1]) if has_final_diag else None
    if has_full_diag_span:
        max_energy_drift: float | None = float(
            np.max(np.abs(total_energy - total_energy[0]))
        )
    else:
        max_energy_drift = None

    summary: dict[str, Any] = {
        "ensemble": resolved_ensemble,
        "steps": steps,
        "initial_step": initial_step,
        "final_step": final_step,
        "diagnostic_samples": n_diag,
        "initial_time": initial_time,
        "final_time": final_time,
        "elapsed_time": elapsed_time,
        "finite": finite,
        "initial_temperature": initial_temperature,
        "final_temperature": final_temperature,
        "mean_temperature": mean_temperature,
        "initial_total_energy": initial_total_energy,
        "final_total_energy": final_total_energy,
        "max_energy_drift": max_energy_drift,
    }

    if hasattr(result, "target_temperature"):
        target_temperature = float(result.target_temperature)
        summary["target_temperature"] = target_temperature
        summary["final_temperature_error"] = (
            float(final_temperature - target_temperature)
            if final_temperature is not None
            else None
        )
        summary["mean_temperature_error"] = (
            float(mean_temperature - target_temperature)
            if mean_temperature is not None
            else None
        )

    if hasattr(result, "target_pressure"):
        summary["target_pressure"] = float(result.target_pressure)

    if hasattr(result, "pair_count"):
        pair_count = _as_1d_int(result.pair_count)
        summary["final_pair_count"] = (
            int(pair_count[-1]) if has_final_diag and pair_count.size > 0 else None
        )
    if hasattr(result, "rebuild_count"):
        rebuild_count = _as_1d_int(result.rebuild_count)
        summary["final_rebuild_count"] = (
            int(rebuild_count[-1]) if has_final_diag and rebuild_count.size > 0 else None
        )
    if hasattr(result, "constraint_max_error"):
        constraint_error = _as_1d_float(result.constraint_max_error)
        summary["final_constraint_max_error"] = (
            float(constraint_error[-1])
            if has_final_diag and constraint_error.size > 0
            else None
        )
        summary["max_constraint_error"] = (
            float(np.max(constraint_error))
            if has_full_diag_span and constraint_error.size > 0
            else None
        )
    if hasattr(result, "potential_energy_by_term"):
        final_terms: dict[str, float | None] = {}
        mean_terms: dict[str, float | None] = {}
        for name, series in result.potential_energy_by_term.items():
            values = _as_1d_float(series)
            final_terms[name] = (
                float(values[-1]) if has_final_diag and values.size > 0 else None
            )
            mean_terms[name] = (
                float(np.mean(values)) if has_full_diag_span and values.size > 0 else None
            )
        summary["final_potential_energy_by_term"] = final_terms
        summary["mean_potential_energy_by_term"] = mean_terms

    return summary
