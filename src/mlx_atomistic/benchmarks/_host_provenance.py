"""Read-only host and active-power provenance shared by timing harnesses."""

from __future__ import annotations

import platform
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence

READ_ONLY_HOST_COMMANDS = (
    ("system_profiler", "SPHardwareDataType"),
    ("sw_vers",),
    ("pmset", "-g", "batt"),
    ("pmset", "-g", "custom"),
    ("sysctl", "-n", "kern.thermal_pressure"),
)
POWER_MODE_KEYS = ("lowpowermode", "powermode")


def parse_current_power_source(output: str) -> str:
    """Parse the normalized current source from ``pmset -g batt`` output."""

    match = re.search(r"Now drawing from '([^']+)'", output)
    if match is None or match.group(1) not in {"AC Power", "Battery Power"}:
        msg = "current power source could not be parsed"
        raise ValueError(msg)
    return match.group(1)


def parse_power_profiles(output: str) -> dict[str, dict[str, int]]:
    """Parse named integer settings from ``pmset -g custom`` output."""

    profiles: dict[str, dict[str, int]] = {}
    current: str | None = None
    for raw in output.splitlines():
        stripped = raw.strip()
        if stripped.endswith(":") and stripped[:-1] in {"AC Power", "Battery Power"}:
            current = stripped[:-1]
            profiles.setdefault(current, {})
            continue
        if not stripped or current is None:
            continue
        parts = stripped.split()
        if len(parts) != 2:
            continue
        key, raw_value = parts
        try:
            value = int(raw_value)
        except ValueError:
            if key in POWER_MODE_KEYS:
                msg = f"active power profile has non-integer {key}"
                raise ValueError(msg) from None
            continue
        if key in profiles[current]:
            msg = f"power profile contains duplicate key {key}"
            raise ValueError(msg)
        profiles[current][key] = value
    return profiles


def _active_power_mode(profile: Mapping[str, object]) -> tuple[str | None, int | None]:
    observed = [
        (key, profile[key])
        for key in POWER_MODE_KEYS
        if key in profile
    ]
    if not observed:
        return None, None
    if any(type(value) is not int for _key, value in observed):
        msg = "active power profile has a non-integer power-mode value"
        raise ValueError(msg)
    values = {value for _key, value in observed}
    if len(values) != 1:
        msg = "active power profile has conflicting power-mode keys"
        raise ValueError(msg)
    return "+".join(key for key, _value in observed), int(observed[0][1])


HostRunner = Callable[[Sequence[str]], Mapping[str, object]]


def _run_host_command(command: Sequence[str]) -> dict[str, object]:
    requested = tuple(command)
    if requested not in READ_ONLY_HOST_COMMANDS:
        msg = f"host command is not in the read-only allowlist: {requested!r}"
        raise ValueError(msg)
    try:
        completed = subprocess.run(
            requested,
            capture_output=True,
            check=False,
            text=True,
            timeout=10.0,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"status": "blocked", "error": str(error), "command": list(requested)}
    return {
        "status": "ok" if completed.returncode == 0 else "blocked",
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "command": list(requested),
    }


def _query(runner: HostRunner, command: Sequence[str]) -> Mapping[str, object]:
    requested = tuple(command)
    if requested not in READ_ONLY_HOST_COMMANDS:
        msg = f"host command is not in the read-only allowlist: {requested!r}"
        raise ValueError(msg)
    return runner(requested)


def collect_host_provenance(runner: HostRunner | None = None) -> dict[str, object]:
    """Collect normalized read-only host and active-power provenance."""

    execute = _run_host_command if runner is None else runner
    results = {command: _query(execute, command) for command in READ_ONLY_HOST_COMMANDS}
    hardware = results[("system_profiler", "SPHardwareDataType")]
    battery = results[("pmset", "-g", "batt")]
    custom = results[("pmset", "-g", "custom")]
    operating_system = results[("sw_vers",)]
    thermal = results[("sysctl", "-n", "kern.thermal_pressure")]
    blockers: list[str] = []

    def query_stdout(result: Mapping[str, object], blocker: str) -> str:
        if result.get("status") != "ok":
            blockers.append(blocker)
            return ""
        return str(result.get("stdout", ""))

    hardware_text = query_stdout(hardware, "hardware_query_failed")
    battery_text = query_stdout(battery, "power_source_query_failed")
    custom_text = query_stdout(custom, "power_profiles_query_failed")
    os_text = query_stdout(operating_system, "os_query_failed")
    chip = _hardware_value(hardware_text, "Chip")
    model = _hardware_value(hardware_text, "Model Name")
    model_identifier = _hardware_value(hardware_text, "Model Identifier")
    memory = _hardware_value(hardware_text, "Memory")
    try:
        power_source = parse_current_power_source(battery_text)
    except ValueError:
        power_source = None
        if battery_text:
            blockers.append("power_source_unparsed")
    try:
        profiles = parse_power_profiles(custom_text)
    except ValueError:
        profiles = {}
        if custom_text:
            blockers.append("power_profiles_unparsed")
    active_profile = profiles.get(power_source, {}) if power_source is not None else {}
    try:
        power_mode_key, low_power_mode = _active_power_mode(active_profile)
    except ValueError:
        power_mode_key = None
        low_power_mode = None
        blockers.append("active_power_mode_conflict")
    return {
        "model": model,
        "model_identifier": model_identifier,
        "chip": chip,
        "memory": memory,
        "machine": platform.machine(),
        "macos": _parse_sw_vers(os_text),
        "power_source": power_source,
        "active_power_profile": dict(active_profile),
        "power_mode_key": power_mode_key,
        "low_power_mode": low_power_mode,
        "thermal_pressure": (
            str(thermal.get("stdout", "")).strip() if thermal.get("status") == "ok" else None
        ),
        "query_status": {
            "hardware": hardware.get("status"),
            "operating_system": operating_system.get("status"),
            "power_source": battery.get("status"),
            "power_profiles": custom.get("status"),
            "thermal_pressure": thermal.get("status"),
        },
        "blockers": sorted(set(blockers)),
        "inspection_policy": "read-only-getters-only",
    }


def _hardware_value(output: str, label: str) -> str | None:
    prefix = f"{label}:"
    return next(
        (
            line.split(":", maxsplit=1)[1].strip()
            for line in output.splitlines()
            if line.strip().startswith(prefix)
        ),
        None,
    )


def _parse_sw_vers(output: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in output.splitlines():
        if ":" in line:
            key, value = line.split(":", maxsplit=1)
            parsed[key.strip()] = value.strip()
    return parsed
