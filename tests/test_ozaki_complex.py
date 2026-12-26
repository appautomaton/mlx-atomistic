"""CPU streaming, complex arithmetic and G10 checks, plus opt-in Metal gates."""

import importlib.util
import json
import math
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from time import monotonic

import numpy as np
import pytest

from mlx_atomistic._ozaki import gemm, metal, pack_words
from mlx_atomistic._ozaki.complex import Product, combine
from mlx_atomistic._ozaki.packing import Panel, centered_residues, scale_rows
from mlx_atomistic._ozaki.policy import MAX_WORKSPACE, MODULI, SLAB_K, Hardware
from mlx_atomistic._ozaki.reference import garner
from mlx_atomistic._ozaki.tiles import Geometry
from mlx_atomistic._ozaki.workspace import input_usage, plan_workspace, tile_usage

try:
    from scripts import benchmark_ozaki as bench
except ModuleNotFoundError:
    _bench_path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_ozaki.py"
    _bench_spec = importlib.util.spec_from_file_location("benchmark_ozaki", _bench_path)
    assert _bench_spec is not None and _bench_spec.loader is not None
    bench = importlib.util.module_from_spec(_bench_spec)
    sys.modules[_bench_spec.name] = bench
    _bench_spec.loader.exec_module(bench)

_HOST = Hardware("darwin", True, True, 27, 10, 32 << 30)


@pytest.mark.parametrize("prefixes", [(16,), (22,), (14, 16, 20, 18)])
def test_outer_plan_exact_cover_and_budget(prefixes):
    minimum = tile_usage(1, 1, 67, prefixes).peak_bytes
    plan = plan_workspace(129, 71, 67, prefixes, _HOST, minimum)
    assert (plan.m_tile, plan.n_tile, plan.tile_count) == (64, 32, 9)
    visits = np.zeros((129, 71), dtype=int)
    copies = 0
    for row, col in plan.tiles():
        visits[row, col] += 1
        tile = tile_usage(*visits[row, col].shape, 67, prefixes)
        assert tile.peak_bytes <= minimum
        copies += tile.copy_bytes
    assert (visits == 1).all()
    assert plan.usage.copy_bytes == copies - (6 * 48 if len(prefixes) == 1 else 0)
    assert plan.usage.peak_bytes == minimum
    with pytest.raises(MemoryError):
        plan_workspace(129, 71, 67, prefixes, _HOST, minimum - 1)
    constrained = replace(_HOST, recommended_bytes=10 * minimum)
    assert plan_workspace(129, 71, 67, prefixes, constrained, MAX_WORKSPACE).budget == minimum


def test_output_tile_accounting_excludes_resident_inputs():
    plan = plan_workspace(4096, 4096, 65536, (22,) * 4, _HOST, MAX_WORKSPACE * 10)
    assert plan.tile_count > 1
    assert plan.usage.peak_bytes <= plan.budget == MAX_WORKSPACE
    area = 64 * 32
    usage = tile_usage(3, 7, SLAB_K + 1, (16,))
    assert usage.peak_bytes == 16 * (96 * SLAB_K + 6 * area) + 112 + 8 * area + 400
    assert usage.copy_bytes == 2 * 112 + 400 + 3 * 7 * 8
    pair = tile_usage(3, 7, SLAB_K + 1, (16,) * 4)
    assert pair.peak_bytes == usage.peak_bytes + 16 * area + 788 - 400
    assert pair.copy_bytes == 4 * (usage.copy_bytes - 400 - 3 * 7 * 8) + 2 * (788 + 3 * 7 * 8)
    assert usage.peak_bytes == Geometry(3, 7, SLAB_K + 1, 16).scratch_bytes
    with pytest.raises(ValueError):
        plan_workspace(1, 1, 1, (15,), _HOST, MAX_WORKSPACE)
    with pytest.raises(ValueError):
        plan_workspace(1, 1, 1, (16,), _HOST, True)


def test_streaming_encoder_full_k_units_and_zero_padding():
    rng = np.random.default_rng(771)
    x = rng.standard_normal((4, SLAB_K + 3))
    x[0] = 0
    x[1, -1] = 2.0**-90
    x[2] = 0
    x[2, -2:] = [math.ldexp(1.0, -1074), -math.ldexp(3.0, -1074)]
    x[3, 2] = -0.0
    panel = Panel.inspect(x)
    exact = scale_rows(x)
    assert panel.exponents == exact.exponents and panel.width == exact.width
    for block in (slice(0, 4100), slice(SLAB_K, SLAB_K + 3)):
        planes = np.zeros((22, 5, 4160), dtype=np.int8)
        panel.encode(slice(1, 4), block, planes)
        width = block.stop - block.start
        assert not planes[:, 3:].any() and not planes[:, :, width:].any()
        for i, m in enumerate(MODULI):
            np.testing.assert_array_equal(
                planes[i, :3, :width], centered_residues(exact.integers[1:, block], m)
            )


def _dot(left, right):
    real = imag = Fraction()
    for x, y in zip(left, right, strict=True):
        a, b, c, d = map(Fraction, (x.real, x.imag, y.real, y.imag))
        real += a * c - b * d
        imag += a * d + b * c
    return complex(float(real), float(imag))


def _assert_samples(a, b, result, count=64):
    rng = np.random.default_rng(771)
    for index in rng.choice(result.size, size=min(count, result.size), replace=False):
        i, j = divmod(int(index), b.shape[1])
        value = _dot(a[i], b[:, j])
        assert result[i, j].real.hex() == value.real.hex()
        assert result[i, j].imag.hex() == value.imag.hex()


@pytest.mark.parametrize("sign", [-1, 1])
def test_alignment_with_distant_bits_and_exact_cancellation(sign):
    for x, ea, y, eb in [
        (2**53 + 1, -53, 1, -2148),
        (1, -1075, 1, -2148),
        (2**166 + 1, -166, 1, 0),
        (2**125 - 1, -125, 2**125 - 1, -125),
        (2**160 + 1, -1062, -(2**159), -1061),
    ]:
        first = Product(np.array([[x]], dtype=object), (ea,), (0,))
        second = Product(np.array([[y]], dtype=object), (0,), (eb,))
        expected = x * Fraction(2) ** ea + sign * y * Fraction(2) ** eb
        assert combine(first, second, sign).item().hex() == float(expected).hex()


@pytest.fixture
def cpu_buffers(monkeypatch):
    """Exercise the real launch wrappers with CPU stand-ins for the GPU kernels."""
    import mlx.core as mx

    def factory(spec):
        def run(**kwargs):
            inputs = [np.asarray(x) for x in kwargs["inputs"]]
            dims = inputs[-1]
            if spec in (metal.SCAN, metal.SCAN_COLUMNS, metal.PACK):
                count, k, parts, column = dims if spec is not metal.PACK else dims[[2, 3, 8, 7]]
                strided = column if spec is not metal.PACK else dims[10]
                data = inputs[0].view(np.float64)[: count * k * parts]
                shape = (k, count, parts) if strided else (count, k, parts)
                values = data.reshape(shape)
                if strided:
                    values = values.transpose(1, 0, 2)
                result = np.zeros(kwargs["output_shapes"][0], dtype=np.int32)
                if spec is not metal.PACK:
                    for part in range(parts):
                        panel = Panel.inspect(values[:, :, part])
                        offset = 3 * part * count
                        result[offset : offset + count] = panel.exponents
                        result[offset + count : offset + 2 * count] = panel.width
                else:
                    outer, start, stop = map(int, dims[4:7])
                    part = int(dims[9])
                    result = result.astype(np.int8)
                    dest = result.transpose(0, 2, 1) if column else result
                    panel = Panel.inspect(values[:, :, part] * (-1 if dims[11] else 1))
                    panel.encode(slice(outer, stop), slice(start, start + dest.shape[2]), dest)
            elif spec in metal.FUSED.values():
                mods = np.array(MODULI[: dims[3]])[:, None, None]
                raw = inputs[0].astype(np.int32) @ inputs[1].astype(np.int32)
                result = (raw % mods).astype(np.uint8)
            elif spec is metal.TILE:
                result = inputs[0].astype(np.int32) @ inputs[1].astype(np.int32)
            elif spec is metal.REDUCE:
                mods = np.array(MODULI[: dims[3]])[:, None, None]
                result = ((inputs[0] + inputs[1]) % mods).astype(np.uint8)
            else:
                assert spec in (metal.GARNER, metal.PAIR)
                count = 1 if spec is metal.GARNER else 2
                terms = []
                for i in range(count):
                    rows, cols = inputs[count + 2 * i : count + 2 * i + 2]
                    terms.append(
                        Product(garner(inputs[i]), tuple(map(int, rows)), tuple(map(int, cols)))
                    )
                result = pack_words(combine(*terms, sign=1 if count == 1 else int(dims[4])))
            assert result.shape == kwargs["output_shapes"][0]
            return (mx.array(result),)

        return run

    monkeypatch.setattr(metal, "kernel", factory)
    monkeypatch.setattr(metal, "hardware", lambda: _HOST)
    with mx.stream(mx.cpu):
        yield


def test_mixed_gram_views_never_attempt_borrowing(cpu_buffers, monkeypatch):
    import mlx.core as mx

    monkeypatch.setattr(metal, "_MIN_SHARED_INPUT_BYTES", 0)
    monkeypatch.setattr(mx, "asarray", lambda *a, **kw: pytest.fail("borrowed writable storage"))
    writable = np.eye(8)
    readonly = writable.view()
    readonly.flags.writeable = False
    for a, b in ((readonly, writable), (writable, readonly)):
        np.testing.assert_array_equal(gemm(a, b.T, backend="gpu"), writable)


def test_readonly_word_import_falls_back_to_a_snapshot(cpu_buffers, monkeypatch):
    import mlx.core as mx

    attempted = []

    def reject_buffer(words, *, copy):
        assert copy is False
        attempted.append(words.nbytes)
        raise ValueError("cannot import this buffer without a copy")

    monkeypatch.setattr(metal, "_MIN_SHARED_INPUT_BYTES", 0)
    monkeypatch.setattr(mx, "asarray", reject_buffer)
    a = np.empty(65, dtype=np.float64)[1:].reshape(8, 8)
    a[:] = np.eye(8)
    a.flags.writeable = False
    result, info = gemm(a, a.T, backend="gpu", return_info=True)
    assert attempted == [a.nbytes]
    inputs = input_usage(8, 8, 8, False, shared=True)
    assert info.copy_bytes == inputs.copy_bytes + tile_usage(8, 8, 8, info.prefixes).copy_bytes
    np.testing.assert_array_equal(result, a)


@pytest.mark.parametrize("complex_data", [False, True])
def test_outer_tiles_with_host_stand_ins(cpu_buffers, complex_data):
    rng = np.random.default_rng(771)
    a = rng.integers(-40, 40, (65, 7)).astype(np.float64)
    b = rng.integers(-40, 40, (7, 35)).astype(np.float64)
    if complex_data:
        a = a + 1j * rng.integers(-7, 7, a.shape) * 2**-30
        b = b + 1j * rng.integers(-7, 7, b.shape)
    inputs = input_usage(65, 35, 7, complex_data)
    budget = inputs.peak_bytes + tile_usage(1, 1, 7, (16,) * (4 if complex_data else 1)).peak_bytes
    out, info = gemm(
        a.conj().T,
        b.T,
        op_a="H",
        op_b="T",
        backend="gpu",
        workspace=budget,
        return_info=True,
        check_garner=True,
    )
    assert info.tiles == 4 and info.peak_bytes == budget
    plan = plan_workspace(65, 35, 7, info.prefixes, _HOST, budget - inputs.peak_bytes)
    assert info.copy_bytes == plan.usage.copy_bytes + inputs.copy_bytes
    _assert_samples(a, b, out)
    assert out.tobytes() == gemm(a, b, precision="certified").tobytes()


def _cancellation_cases():
    delta = 2.0**-52
    yield np.array([[complex(1 + delta, 1)]]), np.array([[complex(1 - delta, 1)]])
    # A product too small for binary64 decides which way a halfway result rounds.
    tiny = 2.0**-700
    for sign in (-1, 1):
        yield np.array([[complex(1 + delta, tiny)]]), np.array([[complex(1.5, sign * tiny)]])
    for d in (21, 30, 45):
        t = math.ldexp(float.fromhex("0x1.5555555555555p+0"), -d)
        u = t if d == 21 else float.fromhex("0x1.aaaaaaaaaaaabp+0")
        a = np.zeros((1, 256), dtype=np.complex128)
        b = np.zeros((256, 1), dtype=np.complex128)
        anchor = complex(1, 2**-30)
        a[0, :3] = (anchor, complex(t, -t * 2**-30), -anchor)
        b[:3, 0] = (anchor.conjugate(), complex(u, u * 2**-30), anchor.conjugate())
        yield a, b


def _over_capacity():
    # The imaginary anchors stay at unit scale while the middle terms drop by 51 bits.
    t = math.ldexp(float.fromhex("0x1.5555555555555p+0"), -21)
    a, b = np.zeros((2, 256), dtype=np.complex128)
    a[:3] = (1 + 1j, complex(t, -t * 2**-30), -1 - 1j)
    b[:3] = (1 - 1j, complex(t, t * 2**-30), 1 - 1j)
    return a[None], b[:, None]


def test_over_capacity_never_starts_a_partial_product(monkeypatch, cpu_buffers):
    monkeypatch.setattr(metal, "_planes", lambda *_: pytest.fail("unexpected product"))
    a, b = _over_capacity()
    with pytest.raises(OverflowError, match="capacity"):
        gemm(a, b, backend="gpu")
    result, info = gemm(a, b, precision="certified", return_info=True)
    assert info.route == "exact"
    _assert_samples(a, b, result)


def test_complex_cancellation_with_host_stand_ins(cpu_buffers):
    for a, b in _cancellation_cases():
        result = gemm(a, b, backend="gpu", check_garner=True)
        _assert_samples(a, b, result)


def _cli(*args):
    return subprocess.run(
        [sys.executable, "scripts/benchmark_ozaki.py", *args],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=20,
    )


def _assert_cpu_report(data, expected_cases):
    assert [c["name"] for c in data["cases"]] == expected_cases
    assert [m["case"] for m in data["measurements"]] == expected_cases
    assert not data["auto_enabled"] and not data["adjacent_qualifiers"]
    for measured in data["measurements"]:
        record = measured["cpu"]
        assert measured["status"] == "ok" and "gpu" not in measured
        assert len(record["samples_s"]) == 5 and record["cold_s"] > 0
        assert record["range_s"][0] <= record["median_s"] <= record["range_s"][1]
        assert record["peak_bytes"] == record["copy_bytes"] == 0
        assert record["process_peak_rss_bytes"] > 0


def test_g10_cli_dry_run_cpu_and_invalid_requests(monkeypatch, capsys):
    assert bench.main(["--backend", "gpu", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] and plan["measurements"] == []
    assert plan["timeout_s_per_shape"] == 240 and plan["timed_calls"] == 5
    assert {c["family"] for c in plan["cases"]} == {
        "square",
        "gram",
        "posthf",
        "reuse",
        "wide",
        "spread",
        "split-k",
        "complex",
    }

    worker_calls = []

    def fake_worker(cmd, **kwargs):
        assert 0 < kwargs["timeout"] <= 240
        case_name, route, workspace = cmd[3], cmd[4], int(cmd[5])
        worker_calls.append((case_name, route, workspace))
        payload = {
            "cold_s": 0.01,
            "median_s": 0.005,
            "range_s": [0.004, 0.006],
            "samples_s": [0.004, 0.005, 0.005, 0.005, 0.006],
            "peak_bytes": 0,
            "copy_bytes": 0,
            "process_peak_rss_bytes": 4096,
            "mlx_peak_bytes": None,
            "tiles": 1,
            "prefixes": None,
            "route": "blas",
            "slabs": 1,
            "relative_frobenius_error": None,
            "validation": ["0" * 64] * (bench.REPEATS + 2),
        }
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps(payload), stderr=""
        )

    monkeypatch.setattr(bench.subprocess, "run", fake_worker)
    assert bench.main(["--case", "square-512", "--case", "gram"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert worker_calls == [
        ("square-512", "cpu", MAX_WORKSPACE),
        ("gram", "cpu", MAX_WORKSPACE),
    ]
    assert data["evidence"] == "project-derived"
    _assert_cpu_report(data, ["square-512", "gram"])

    for bad_args in (
        ["--case", "made-up"],
        ["--case", "gram", "--case", "gram"],
        ["--workspace", "0"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            bench.main(bad_args)
        assert exc_info.value.code == 2
        capsys.readouterr()


def test_g10_cli_smoke_and_micro_measure(capsys, monkeypatch):
    grants = []
    monkeypatch.setattr(
        bench._admission, "admit", lambda *, additional_bytes: grants.append(additional_bytes)
    )
    assert bench.main(["--dry-run", "--case", "split-k"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True
    assert plan["evidence"] == "project-derived"
    assert [c["name"] for c in plan["cases"]] == ["split-k"]
    assert plan["measurements"] == []
    assert not grants

    micro = bench._measure(bench.Case("micro", "square", 8, 8, 8), "cpu", MAX_WORKSPACE)
    assert len(grants) == 1 and 3 * 8**3 <= grants[0] < 1 << 20
    assert micro["route"] == "blas"
    assert micro["mlx_peak_bytes"] is None
    assert micro["mlx_active_plus_cache_bytes"] is None
    assert len(micro["samples_s"]) == 5 and micro["cold_s"] > 0
    assert micro["range_s"][0] <= micro["median_s"] <= micro["range_s"][1]
    assert micro["peak_bytes"] == micro["copy_bytes"] == 0
    assert micro["process_peak_rss_bytes"] > 0
    assert len(micro["validation"]) == 7


def test_g10_evidence_gate_and_gpu_cache_limit_restoration(monkeypatch):
    import mlx.core as mx

    from mlx_atomistic._ozaki.reference import GemmInfo

    base_record = {
        "case": "square-512",
        "status": "ok",
        "accurate": True,
        "cpu": {"power_mode": "powermode 0"},
        "gpu": {"power_mode": "powermode 0"},
    }
    assert bench._evidence_label("cpu", [base_record]) == "project-derived"
    assert bench._evidence_label("gpu", []) == "project-derived"
    assert bench._evidence_label("gpu", [base_record]) == "current-verified"
    for bad_power in (None, "powermode 1", "lowpowermode 1", "unknown"):
        bad_record = {
            **base_record,
            "gpu": {"power_mode": bad_power},
        }
        assert bench._evidence_label("gpu", [bad_record]) == "project-derived"
    assert (
        bench._evidence_label("gpu", [{**base_record, "accurate": False}])
        == "project-derived"
    )

    cache_limit_state = {"current": 77 << 20}
    set_calls: list[int] = []
    clear_calls = {"count": 0}
    reset_calls = {"count": 0}

    def _spy_set_cache_limit(limit: int) -> int:
        prev = cache_limit_state["current"]
        cache_limit_state["current"] = limit
        set_calls.append(limit)
        return prev

    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "set_cache_limit", _spy_set_cache_limit)
    monkeypatch.setattr(
        mx,
        "clear_cache",
        lambda: clear_calls.__setitem__("count", clear_calls["count"] + 1),
    )
    monkeypatch.setattr(
        mx,
        "reset_peak_memory",
        lambda: reset_calls.__setitem__("count", reset_calls["count"] + 1),
    )
    monkeypatch.setattr(mx, "get_active_memory", lambda: 4096)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 8192)
    monkeypatch.setattr(mx, "get_peak_memory", lambda: 16384)
    monkeypatch.setattr(
        bench,
        "gemm",
        lambda a, b, **kw: (a @ b, GemmInfo("gpu", "stub", tiles=1, slabs=1, prefixes=(16,))),
    )

    measured = bench._measure(bench.Case("micro", "square", 8, 8, 8), "gpu", MAX_WORKSPACE)
    assert clear_calls["count"] == 1
    assert reset_calls["count"] == 1
    assert set_calls == [bench._CACHE_LIMIT_BYTES, 77 << 20]
    assert cache_limit_state["current"] == 77 << 20
    assert measured["mlx_peak_bytes"] == 16384
    assert measured["mlx_active_plus_cache_bytes"] == 12288

    # Cache limit is still restored when gemm raises inside the GPU worker loop.
    set_calls.clear()

    def _boom(*_args, **_kwargs):
        raise RuntimeError("injected ozaki failure")

    monkeypatch.setattr(bench, "gemm", _boom)
    with pytest.raises(RuntimeError, match="injected ozaki failure"):
        bench._measure(bench.Case("micro", "square", 8, 8, 8), "gpu", MAX_WORKSPACE)
    assert set_calls == [bench._CACHE_LIMIT_BYTES, 77 << 20]
    assert cache_limit_state["current"] == 77 << 20


@pytest.mark.perf
def test_g10_cli_timed_cpu_cases():
    cpu = _cli("--case", "square-512", "--case", "gram")
    assert cpu.returncode == 0, cpu.stderr
    data = json.loads(cpu.stdout)
    _assert_cpu_report(data, ["square-512", "gram"])


def test_g10_timeout_and_adjacent_admission(monkeypatch):
    def expire(*args, **kwargs):
        assert 0 < kwargs["timeout"] <= 240
        raise subprocess.TimeoutExpired("worker", 240)

    monkeypatch.setattr(subprocess, "run", expire)
    timeout = bench.run_case(bench.CASES[0], "cpu", MAX_WORKSPACE)
    assert timeout["status"] == "timeout" and timeout["qualifies"] is False
    a, b, c = [
        dict(case=case.name, status="ok", speedup=1.20, accurate=True) for case in bench.CASES[:3]
    ]
    assert bench.admission([a, c]) == []
    assert bench.admission([a, b]) == [["square-512", "square-1024"]]
    assert bench.admission([a, dict(b, speedup=1.199)]) == []
    assert bench.admission([a, b, dict(c, accurate=False)]) == []
    assert bench.admission([a, b, timeout]) == []


def _g4_complex_cases():
    rng = np.random.default_rng(771)
    for m, k, n, op_a, op_b in [
        (32, 32, 32, "N", "H"),
        (128, 128, 128, "T", "N"),
        (65, 257, 33, "H", "T"),
    ]:
        a = np.linalg.qr(rng.normal(size=(k, m)))[0].T
        b = np.linalg.qr(rng.normal(size=(k, n)))[0]
        a = a + 1j * rng.normal(size=a.shape) * 2**-30
        b = b + 1j * rng.normal(size=b.shape) * 2**-30
        left = {"N": a, "T": a.T, "H": a.conj().T}[op_a]
        right = {"N": b, "T": b.T, "H": b.conj().T}[op_b]
        yield a, b, left, right, op_a, op_b


def test_g4_inputs_and_operators_on_cpu(cpu_buffers):
    for a, b, left, right, op_a, op_b in _g4_complex_cases():
        result = gemm(left, right, backend="gpu", op_a=op_a, op_b=op_b)
        _assert_samples(a, b, result)


@pytest.mark.gpu
def test_g4_complex_zgemm_components(ozaki_gpu):
    start = monotonic()
    for a, b, left, right, op_a, op_b in _g4_complex_cases():
        result, info = gemm(
            left, right, backend="gpu", op_a=op_a, op_b=op_b, check_garner=True, return_info=True
        )
        assert info.route == "gpu" and len(info.prefixes) == 4
        expected = a @ b
        for part in ("real", "imag"):
            actual, target = getattr(result, part), getattr(expected, part)
            assert np.linalg.norm(actual - target) <= 5e-15 * np.linalg.norm(target)
        _assert_samples(a, b, result)
    assert monotonic() - start < 180


@pytest.mark.gpu
def test_g5_complex_cancellation(ozaki_gpu):
    start = monotonic()
    for a, b in _cancellation_cases():
        result, info = gemm(a, b, backend="gpu", check_garner=True, return_info=True)
        assert info.route == "gpu" and None not in info.prefixes
        _assert_samples(a, b, result)
    with pytest.raises(OverflowError, match="capacity"):
        gemm(*_over_capacity(), backend="gpu")
    assert monotonic() - start < 180


@pytest.mark.gpu
@pytest.mark.parametrize("complex_data", [False, True])
def test_outer_tiled_gpu_product(ozaki_gpu, complex_data):
    start = monotonic()
    rng = np.random.default_rng(771)
    a = rng.integers(-100, 100, (129, 67)).astype(float)
    b = rng.integers(-100, 100, (67, 71)).astype(float)
    if complex_data:
        a = a + 1j * a[::-1] * 2**-30
        b = b + 1j * b[:, ::-1]
    budget = (
        input_usage(129, 71, 67, complex_data).peak_bytes
        + tile_usage(1, 1, 67, (16,) * (4 if complex_data else 1)).peak_bytes
    )
    out, info = gemm(a, b, workspace=budget, backend="gpu", check_garner=True, return_info=True)
    assert info.tiles == 9 and info.peak_bytes <= budget
    assert out.tobytes() == gemm(a, b, precision="certified").tobytes()
    assert monotonic() - start < 180


def test_balanced_4096_plan_counts_resident_words_and_scan_readback():
    n = 4096
    inputs = input_usage(n, n, n, False)
    assert inputs.copy_bytes == 2 * n * n * 8 + 32 + 2 * n * 3 * 4
    plan = plan_workspace(n, n, n, (16,), _HOST, MAX_WORKSPACE - inputs.peak_bytes)
    assert (plan.m_tile, plan.n_tile, plan.tile_count) == (1024, 2048, 8)
    assert inputs.peak_bytes + plan.usage.peak_bytes == 520_204_448


@pytest.mark.parametrize(("n", "dtype"), [(4096, np.complex128), (8192, np.float64)])
def test_resident_input_limit_fails_before_upload(monkeypatch, n, dtype):
    monkeypatch.setattr(metal, "hardware", lambda: _HOST)
    monkeypatch.setattr(metal, "_scan", lambda *_: pytest.fail("unexpected upload"))
    operand = np.broadcast_to(np.array(1, dtype=dtype), (n, n))
    with pytest.raises(MemoryError, match="Resident"):
        gemm(operand, np.broadcast_to(np.array(2, dtype=dtype), (n, n)), backend="gpu")


def test_g10_general_binary64_inputs_and_independent_oracle():
    rng = np.random.default_rng(bench.SEED)
    a = bench._matrix(rng, (8, 1024), "binary64")
    b = bench._matrix(rng, (1024, 8), "binary64")
    assert Panel.inspect(a).width == Panel.inspect(b.T).width == 63
    result, info = gemm(a, b, precision="certified", return_info=True)
    assert info.prefixes == (18,) and bench._wide_matches(bench._sample(a, b, result), exact=True)
    result[0, 0] = np.nextafter(result[0, 0], math.inf)
    assert not bench._wide_matches(bench._sample(a, b, result), exact=True)


@pytest.mark.parametrize("stdout", ["extra text\n{}", "[]", '{"route":"blas"}'])
def test_g10_malformed_worker_is_an_error(monkeypatch, stdout):
    def malformed(*args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout, "")

    monkeypatch.setattr(subprocess, "run", malformed)
    record = bench.run_case(bench.CASES[0], "cpu", MAX_WORKSPACE)
    assert record["status"] == "error" and not record["qualifies"]


@pytest.mark.parametrize("status", ["error", "timeout", "accuracy_failure"])
def test_g10_failed_measurement_is_not_verified(monkeypatch, capsys, status):
    monkeypatch.setattr(sys, "argv", ["benchmark_ozaki.py", "--case", "gram"])
    monkeypatch.setattr(bench, "run_case", lambda *args, **kw: {"status": status})
    assert bench.main() == 1
    report = json.loads(capsys.readouterr().out)
    assert report["evidence"] == "project-derived" and report["adjacent_qualifiers"] == []


def test_g10_isolates_routes_with_one_deadline(monkeypatch):
    calls = []
    clock = iter([10.0, 10.0, 13.5])
    monkeypatch.setattr(bench, "perf_counter", lambda: next(clock))

    def measure(command, **kwargs):
        route = command[-2]
        calls.append((route, kwargs["timeout"]))
        data = {
            "route": "blas" if route == "cpu" else "gpu",
            "median_s": 2.0 if route == "cpu" else 1.0,
            "validation": ["x"] * 7,
        }
        return subprocess.CompletedProcess(command, 0, json.dumps(data), "")

    monkeypatch.setattr(subprocess, "run", measure)
    record = bench.run_case(bench.CASES[0], "gpu", MAX_WORKSPACE)
    assert record["qualifies"] and sorted(record["order"]) == ["cpu", "gpu"]
    assert calls == list(zip(record["order"], [240, 236.5], strict=True))


def _split_complex():
    # Both slabs matter. The second slab also needs a positive binary shift for 1j.
    k = SLAB_K + 3
    a = np.zeros((2, k), dtype=np.complex128)
    b = np.zeros((k, 33), dtype=np.complex128)
    indices = [0, SLAB_K - 1, SLAB_K, SLAB_K + 2]
    unit = complex(1 + 2**-52, 2**-71)
    a[:, indices] = [[unit, 1j, -1j, 1], [-1, -unit, 1j, unit]]
    b[indices, :] = np.array([1j, unit, 1, -unit])[:, None]
    b[SLAB_K, 1::2] *= -1
    b[SLAB_K + 2, -1] = 1j
    expected = np.array([[_dot(row, col) for col in b[indices, :].T] for row in a[:, indices]])
    return a, b, expected


@pytest.mark.gpu
def test_split_k_complex_wide_asymmetric_prefixes_and_outer_tiles(ozaki_gpu):
    a, b, expected = _split_complex()
    m, k, n = a.shape[0], a.shape[1], b.shape[1]
    prefixes = (16, 22, 20, 20)
    budget = input_usage(m, n, k, True).peak_bytes + tile_usage(m, 32, k, prefixes).peak_bytes
    result, info = gemm(a, b, backend="gpu", workspace=budget, check_garner=True, return_info=True)
    assert info.route == "gpu" and info.prefixes == prefixes
    assert info.slabs == 2 and info.tiles == 2 and info.peak_bytes <= budget
    assert result.tobytes() == expected.tobytes()


@pytest.mark.gpu
@pytest.mark.parametrize(("left", "right"), [(">f8", ">c16"), (">c8", ">f4"), ("c8", "f4")])
def test_mixed_strided_promoted_inputs(ozaki_gpu, left, right):
    rng = np.random.default_rng(771)
    a = rng.normal(size=(7, 19)).astype(left)
    b = rng.normal(size=(19, 11)).astype(right)
    for x in (a, b):
        if x.dtype.kind == "c":
            x.imag = rng.normal(size=x.shape) * 2**-30
    a, b = a[::-2, 1::2], b[1::2, ::-2]
    result, info = gemm(a, b, backend="gpu", check_garner=True, return_info=True)
    assert result.dtype == np.complex128 and info.route == "gpu"
    _assert_samples(a.astype(np.complex128), b.astype(np.complex128), result)


def test_host_panel_rejects_out_of_range_width():
    panel = Panel.inspect(np.array([[1.0, 2.0**168]]))
    with pytest.raises(OverflowError, match="power table"):
        panel.encode(slice(1), slice(2), np.zeros((22, 1, 2), np.int8))


def test_wide_validation_uses_unbounded_operands_and_checks_blas():
    a = np.array([[2.0**-90, 1.0, -1.0], [2.0**-71, 1.0, 1.0]])
    b = np.ones((3, 1))
    ref = np.array([[2.0**-90], [2.0]])
    assert bench._wide_matches(bench._sample(a, b, ref), exact=True)
    assert bench._wide_matches(bench._sample(a, b, a @ b), exact=False)
    for bad in (np.inf, 0.1):
        ref[1] = bad
        assert not bench._wide_matches(bench._sample(a, b, ref), exact=False)


@pytest.mark.parametrize("route", ["cpu", "gpu"])
def test_g10_rejects_failed_cpu_oracle(monkeypatch, route):
    def worker(command, **kwargs):
        cpu = command[-2] == "cpu"
        data = {"route": "blas" if cpu else "gpu", "validation": not cpu, "median_s": 1}
        return subprocess.CompletedProcess(command, 0, json.dumps(data), "")

    monkeypatch.setattr(subprocess, "run", worker)
    record = bench.run_case(bench.BY_NAME["wide-1024"], route, MAX_WORKSPACE)
    assert record["status"] == "accuracy_failure" and not record["qualifies"]


def test_outward_squared_norm_bound_covers_exact_rows():
    from mlx_atomistic._ozaki.packing import squared_norm_bound

    rng = np.random.default_rng(711)
    values = rng.normal(size=(17, 257))
    values[0] = 0
    values[1] = np.ldexp(values[1], -1019)
    values[2] = np.ldexp(values[2], 1019)
    values[3, :2] = [1.0, 2.0**-160]
    exact = scale_rows(values)
    norms = [sum(x * x for x in row) for row in exact.integers]
    widths = np.array([max(x.bit_length() for x in row) for row in exact.integers])
    for subset in (slice(None), slice(1, 3), slice(4, None), slice(1)):
        upper = squared_norm_bound(
            values[subset], np.array(exact.exponents)[subset], widths[subset]
        )
        assert max(norms[subset]) <= upper <= max(norms[subset]) * 1.00001


@pytest.mark.parametrize("dtype", [">f8", ">c16"])
def test_byte_swap_accounted_once_per_unique_operand(cpu_buffers, dtype):
    x = np.arange(15).reshape(3, 5).astype(dtype)
    native = x.astype(x.dtype.newbyteorder("="))
    for value, copies in [(x, 1), (native, 0)]:
        out, info = gemm(value, value.T, backend="gpu", return_info=True)
        np.testing.assert_array_equal(out, native @ native.T)
        inputs = input_usage(3, 3, 5, x.dtype.kind == "c", shared=True)
        tile = tile_usage(3, 3, 5, info.prefixes)
        assert info.copy_bytes == inputs.copy_bytes + tile.copy_bytes + copies * x.nbytes
        direct, details = metal.metal_product(
            value, value.T, allow_14=False, workspace=MAX_WORKSPACE, check_garner=False
        )
        assert direct.tobytes() == out.tobytes() and details.copy_bytes == info.copy_bytes


def test_planner_validates_selected_plane_strides(monkeypatch):
    from mlx_atomistic._ozaki import workspace

    # Model a future higher memory cap without allocating any buffers.
    cap = 8 << 30
    monkeypatch.setattr(workspace, "MAX_WORKSPACE", cap)
    host = replace(_HOST, recommended_bytes=cap * 10)
    with pytest.raises(OverflowError, match="Padded Metal index"):
        plan_workspace(16384, 16384, 64, (16,), host, cap)
