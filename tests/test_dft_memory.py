from __future__ import annotations

import pytest

from mlx_atomistic.dft import _memory


def test_bounded_dft_allocator_is_a_noop_on_cpu(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(_memory.mx, "default_device", lambda: "Device(cpu, 0)")
    monkeypatch.setattr(
        _memory.mx,
        "set_memory_limit",
        lambda value: calls.append(value),
    )

    with _memory._bounded_dft_allocator():
        pass

    assert calls == []


def test_bounded_dft_allocator_restores_caller_limits(monkeypatch):
    state = {"memory": 70_000_000_000, "cache": 12_000_000_000}
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(_memory.mx, "default_device", lambda: "Device(gpu, 0)")
    monkeypatch.setattr(_memory.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(
        _memory.mx,
        "device_info",
        lambda: {"max_recommended_working_set_size": 115_448_725_504},
        raising=False,
    )

    def set_limit(name, value):
        previous = state[name]
        state[name] = value
        calls.append((name, value))
        return previous

    monkeypatch.setattr(
        _memory.mx,
        "set_memory_limit",
        lambda value: set_limit("memory", value),
    )
    monkeypatch.setattr(
        _memory.mx,
        "set_cache_limit",
        lambda value: set_limit("cache", value),
    )

    with _memory._bounded_dft_allocator():
        assert state == {"memory": 40_000_000_000, "cache": 4_000_000_000}

    assert state == {"memory": 70_000_000_000, "cache": 12_000_000_000}
    assert calls == [
        ("memory", 40_000_000_000),
        ("cache", 4_000_000_000),
        ("cache", 12_000_000_000),
        ("memory", 70_000_000_000),
    ]


def test_bounded_dft_allocator_restores_limits_after_failure(monkeypatch):
    state = {"memory": 70_000_000_000, "cache": 12_000_000_000}
    monkeypatch.setattr(_memory.mx, "default_device", lambda: "Device(gpu, 0)")
    monkeypatch.setattr(_memory.mx, "get_active_memory", lambda: 0)

    def set_limit(name, value):
        previous = state[name]
        state[name] = value
        return previous

    monkeypatch.setattr(
        _memory.mx,
        "set_memory_limit",
        lambda value: set_limit("memory", value),
    )
    monkeypatch.setattr(
        _memory.mx,
        "set_cache_limit",
        lambda value: set_limit("cache", value),
    )

    with (
        pytest.raises(RuntimeError, match="injected SCF failure"),
        _memory._bounded_dft_allocator(),
    ):
        raise RuntimeError("injected SCF failure")

    assert state == {"memory": 70_000_000_000, "cache": 12_000_000_000}


@pytest.mark.parametrize(
    ("working_set", "expected_memory", "expected_cache"),
    [
        (16_000_000_000, 12_800_000_000, 2_000_000_000),
        (24_000_000_000, 19_200_000_000, 3_000_000_000),
        (115_448_725_504, 40_000_000_000, 4_000_000_000),
        (512_000_000, 2_000_000_000, 256_000_000),
    ],
)
def test_bounded_dft_allocator_scales_limits_to_working_set(
    monkeypatch,
    working_set: int,
    expected_memory: int,
    expected_cache: int,
):
    state = {"memory": 70_000_000_000, "cache": 12_000_000_000}
    monkeypatch.setattr(_memory.mx, "default_device", lambda: "Device(gpu, 0)")
    monkeypatch.setattr(_memory.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(
        _memory.mx,
        "device_info",
        lambda: {"max_recommended_working_set_size": working_set},
        raising=False,
    )

    def set_limit(name, value):
        previous = state[name]
        state[name] = value
        return previous

    monkeypatch.setattr(
        _memory.mx,
        "set_memory_limit",
        lambda value: set_limit("memory", value),
    )
    monkeypatch.setattr(
        _memory.mx,
        "set_cache_limit",
        lambda value: set_limit("cache", value),
    )

    with _memory._bounded_dft_allocator():
        assert state == {"memory": expected_memory, "cache": expected_cache}
        if working_set >= 2_000_000_000:
            assert state["memory"] < working_set
            assert state["cache"] < working_set

    assert state == {"memory": 70_000_000_000, "cache": 12_000_000_000}


def test_bounded_dft_allocator_falls_back_to_max_buffer_and_sysconf(monkeypatch):
    from mlx_atomistic import core

    monkeypatch.setattr(
        _memory.mx,
        "device_info",
        lambda: {"max_buffer_length": 20_000_000_000},
        raising=False,
    )
    assert _memory._effective_dft_allocator_limits() == (16_000_000_000, 2_500_000_000)

    def failing_device_info():
        raise RuntimeError("no metal device")

    monkeypatch.setattr(_memory.mx, "device_info", failing_device_info, raising=False)
    if hasattr(_memory.mx, "metal"):
        monkeypatch.setattr(_memory.mx.metal, "device_info", failing_device_info, raising=False)

    def fake_sysconf(name: str) -> int:
        if name == "SC_PHYS_PAGES":
            return 4_000_000
        if name == "SC_PAGE_SIZE":
            return 4_096
        raise ValueError(name)

    monkeypatch.setattr(core.os, "sysconf", fake_sysconf)
    working_set = 4_000_000 * 4_096
    assert _memory._effective_dft_allocator_limits() == (
        int(0.80 * working_set),
        int(0.125 * working_set),
    )


def test_nested_dft_operation_keeps_a_stricter_caller_budget(monkeypatch):
    state = {"memory": 700, "cache": 0}

    def setter(key):
        def set_limit(value):
            old, state[key] = state[key], value
            return old

        return set_limit

    monkeypatch.setattr(_memory.mx, "default_device", lambda: "gpu")
    monkeypatch.setattr(_memory.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(_memory.mx, "set_memory_limit", setter("memory"))
    monkeypatch.setattr(_memory.mx, "set_cache_limit", setter("cache"))
    monkeypatch.setattr(_memory, "_effective_dft_allocator_limits", lambda: (900, 100))
    with _memory._bounded_dft_allocator(), _memory._bounded_dft_allocator():
        assert state == {"memory": 700, "cache": 0}
    assert state == {"memory": 700, "cache": 0}
