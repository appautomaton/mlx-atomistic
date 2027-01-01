"""CPU geometry checks and opt-in execution gates for the real Metal backend."""

import math
import mmap
from dataclasses import replace
from fractions import Fraction
from time import monotonic

import numpy as np
import pytest

from mlx_atomistic._ozaki import gemm, metal, unpack_words
from mlx_atomistic._ozaki.policy import MAX_WORKSPACE, MODULI, SLAB_K, Hardware
from mlx_atomistic._ozaki.tiles import GROUP, Geometry

_HOST = Hardware("darwin", True, True, 27, 32 << 30)


@pytest.mark.parametrize(
    ("shape", "padded", "grid", "depths"),
    [
        ((1, 1, 1), (64, 32), (128, 1, 16), [64]),
        ((64, 32, 64), (64, 32), (128, 1, 16), [64]),
        ((65, 33, 67), (128, 64), (256, 2, 16), [128]),
        ((129, 99, 65535), (192, 128), (512, 3, 16), [SLAB_K]),
        ((2, 3, 65536), (64, 32), (128, 1, 16), [SLAB_K]),
        ((2, 3, 65537), (64, 32), (128, 1, 16), [SLAB_K, 64]),
        ((2, 3, 133145), (64, 32), (128, 1, 16), [SLAB_K, SLAB_K, 2112]),
    ],
)
def test_physical_geometry(shape, padded, grid, depths):
    g = Geometry(*shape, 16)
    assert g.padded == padded
    assert g.grid == grid
    assert GROUP == (128, 1, 1)
    assert g.slab_count == len(depths)
    assert [d for _, d in g.slabs()] == depths
    end = 0
    for block, depth in g.slabs():
        assert block.start == end
        assert 0 <= depth - (block.stop - block.start) < 64
        assert g.dimensions(depth).tolist() == [*padded, depth, 16]
        end = block.stop
    assert end == shape[2]


def test_plane_layout_zero_padding_and_crop():
    g = Geometry(2, 3, 67, 22)
    a = np.arange(134, dtype=np.int64).reshape(2, 67) - 128
    b = np.arange(201, dtype=np.int64).reshape(3, 67) + 127
    left, right = g.pack_slab(a, b, slice(0, 67))
    assert left.shape == (22, 64, 128)
    assert right.shape == (22, 128, 32)
    assert left.dtype == right.dtype == np.int8
    assert not left[:, 2:, :].any() and not left[:, :, 67:].any()
    assert not right[:, 67:, :].any() and not right[:, :, 3:].any()
    for i, modulus in enumerate(MODULI):
        np.testing.assert_array_equal(left[i, :2, :67].astype(int) % modulus, a % modulus)
        np.testing.assert_array_equal(right[i, :67, :3].astype(int) % modulus, b.T % modulus)


def test_invalid_shapes_slabs_and_budget():
    for args in [(0, 3, 1, 16), (1, 1, 2, 23), (1, 1, -1, 16)]:
        with pytest.raises(ValueError):
            Geometry(*args)
    with pytest.raises(OverflowError):
        Geometry(4096, 4096, 65536, 16)
    g = Geometry(1, 2, 3, 16)
    for depth in (0, 1, 65, 128, SLAB_K + 64):
        with pytest.raises(ValueError):
            g.dimensions(depth)
    g.admit(_HOST, g.scratch_bytes)
    with pytest.raises(MemoryError):
        g.admit(_HOST, g.scratch_bytes - 1)
    with pytest.raises(MemoryError):
        g.admit(replace(_HOST, recommended_bytes=100), MAX_WORKSPACE)


@pytest.mark.parametrize(
    "changes",
    [
        {"system": "linux"},
        {"gpu_stream": False},
        {"metal": False},
        {"macos_major": 15},
        {"recommended_bytes": None},
    ],
)
def test_unsupported_host_cannot_reach_a_kernel(monkeypatch, changes):
    monkeypatch.setattr(metal, "hardware", lambda: replace(_HOST, **changes))
    monkeypatch.setattr(metal, "kernel", lambda *_: pytest.fail("unexpected GPU factory"))
    with pytest.raises(RuntimeError, match="GPU"):
        gemm(np.eye(2), np.eye(2), backend="gpu")


def test_auto_never_enters_metal(monkeypatch):
    monkeypatch.setattr(metal, "hardware", lambda: pytest.fail("unexpected GPU inspection"))
    monkeypatch.setattr(metal, "kernel", lambda *_: pytest.fail("unexpected GPU factory"))
    a = np.arange(64.0).reshape(8, 8)
    out, info = gemm(a, a.T, return_info=True)
    assert (info.route, info.reason) == ("blas", "Metal execution not validated")
    np.testing.assert_array_equal(out, a @ a.T)
    assert gemm(a, a.T, precision="certified", return_info=True)[1].route == "crt"
    with pytest.raises(ValueError, match="parity"):
        gemm(a, a, check_garner=True)


def test_gpu_rejects_insufficient_workspace_before_upload(monkeypatch):
    monkeypatch.setattr(metal, "hardware", lambda: _HOST)
    monkeypatch.setattr(metal, "kernel", lambda *_: pytest.fail("unexpected GPU factory"))
    with pytest.raises(MemoryError):
        gemm(np.eye(1), np.eye(1), workspace=0, backend="gpu")


def test_cached_kernel_sources_without_metal(monkeypatch):
    import mlx.core as mx

    seen = []

    def factory(**kwargs):
        seen.append(kwargs)
        return object()

    monkeypatch.setattr(mx.fast, "metal_kernel", factory, raising=False)
    metal.kernel.cache_clear()
    try:
        for spec in (metal.TILE, metal.REDUCE, metal.GARNER, metal.PAIR):
            assert metal.kernel(spec) is metal.kernel(spec)
        assert len(seen) == 4
        assert [entry["output_names"] for entry in seen] == [
            ["raw"],
            ["merged"],
            ["words"],
            ["words"],
        ]
        tile, reduce, garner, pair = (entry["source"] for entry in seen)
        assert "threadgroup_position_in_grid" in tile and "return" not in tile
        assert "execution_simdgroups<4>" in tile and "mode::multiply" in tile
        assert "64, 32, 64" in tile and "k += 64" in tile
        assert "mode::multiply_accumulate" in tile and "accumulate.run" in tile
        assert "raw[i] % m" in reduce and "previous[i]" in reduce
        assert "oz_round" in garner and "oz_add_product" in seen[2]["header"]
        assert "oz_combine" in pair and "oz_align" in seen[3]["header"]
        assert "uint w[6]" in seen[2]["header"]
        assert "double" not in seen[2]["header"]
        for spec in (metal.SCAN, metal.SCAN_COLUMNS, metal.PACK, *metal.FUSED.values()):
            assert metal.kernel(spec) is metal.kernel(spec)
        assert len(seen) == 10
        assert "metal::dynamic_extent" in metal.FUSED[128, 64].body
        assert "simd_min" in metal.SCAN.body and "simd_max" in metal.SCAN.body
        assert "oz_powers" in metal.PACK.body
        for i, inverse in enumerate(metal._INVERSES):
            assert math.prod(MODULI[:i]) * inverse % MODULI[i] == 1
    finally:
        metal.kernel.cache_clear()


def test_debug_parity_checks_exact_word_bits():
    planes = np.zeros((16, 1, 1), dtype=np.uint8)
    metal._check_words(np.zeros((1, 1)), planes, (0,), (0,))
    with pytest.raises(ArithmeticError, match="disagrees"):
        metal._check_words(np.array([[-0.0]]), planes, (0,), (0,))


def test_portable_product_preserves_kernel_contract():
    names = set()
    for spec in (metal.TILE, *metal.FUSED.values()):
        portable = metal.portable_product(spec)
        assert portable is metal.portable_product(spec)
        assert (portable.inputs, portable.output) == (spec.inputs, spec.output)
        assert portable.name != spec.name
        names.add(portable.name)
        source = portable.header + portable.body
        assert "OZ_" not in source and "metal_tensor" not in source
        assert "matmul2d" not in source and "float" not in source
        assert ("oz_mod" in source) == (spec.output == "merged")
    assert len(names) == 4
    with pytest.raises(ValueError, match="product"):
        metal.portable_product(metal.REDUCE)


def test_launch_contract_with_cpu_buffers_only(monkeypatch):
    import mlx.core as mx

    calls = []

    def capture(spec):
        def make_output(**kwargs):
            calls.append((spec.name, kwargs["grid"], kwargs["threadgroup"]))
            assert kwargs["stream"] == mx.gpu
            assert len(kwargs["inputs"]) == len(spec.inputs)
            shape, dtype = kwargs["output_shapes"][0], kwargs["output_dtypes"][0]
            return (mx.zeros(shape, dtype=dtype, stream=mx.cpu),)

        return make_output

    monkeypatch.setattr(metal, "kernel", capture)
    geometry = Geometry(65, 33, 67, 16)
    with mx.stream(mx.cpu):
        lhs = mx.zeros((16, 128, 128), dtype=mx.int8)
        rhs = mx.zeros((16, 128, 64), dtype=mx.int8)
        prior = mx.zeros((16, 128, 64), dtype=mx.uint8)
        raw, reduced = metal._multiply_slab(geometry, lhs, rhs, prior)
        assert raw.shape == reduced.shape == prior.shape
        assert raw.dtype == mx.int32 and reduced.dtype == mx.uint8
        words = metal._reconstruct(geometry, reduced, (0,) * 65, (0,) * 33)
        assert words.shape == (128, 64, 2) and words.dtype == mx.uint32
        with pytest.raises(ValueError, match="slab buffers"):
            metal._multiply_slab(geometry, lhs, rhs, raw)
        with pytest.raises(ValueError, match="residue planes"):
            metal._reconstruct(geometry, raw, (0,) * 65, (0,) * 33)
    assert calls == [
        ("ozaki_tile", (256, 2, 16), (128, 1, 1)),
        ("ozaki_reduce", (64, 128, 16), (32, 4, 1)),
        ("ozaki_garner", (64, 128, 1), (32, 4, 1)),
    ]


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("height", "width", "k", "fused"),
    [(64, 32, 1025, False), (64, 32, 67, True), (64, 64, 67, True), (128, 64, 1025, True)],
)
def test_portable_signed_product(ozaki_gpu, height, width, k, fused):
    # Exercise nonzero tile and plane offsets, padding, and both signs at full INT8 range.
    g = Geometry(2 * height - 1, 2 * width - 1, k, 3)
    rows, cols = g.padded
    ((_, depth),) = g.slabs()
    rng = np.random.default_rng(771)
    lhs = rng.integers(-128, 128, (g.planes, rows, depth), dtype=np.int8)
    rhs = rng.integers(-128, 128, (g.planes, depth, cols), dtype=np.int8)
    lhs[:, -1] = rhs[:, :, -1] = 0
    lhs[:, :, k:] = rhs[:, k:] = 0
    lhs[:, 0, :k] = rhs[:, :k, 0] = -128
    rhs[:, :k, 1] = 127
    # At k=1025 this makes the first dot odd and larger than 2**24.
    lhs[:, 0, k - 1] = rhs[:, k - 1, 0] = -127
    spec = metal.FUSED[height, width] if fused else metal.TILE
    (result,) = metal.kernel(metal.portable_product(spec))(
        inputs=[ozaki_gpu.array(lhs), ozaki_gpu.array(rhs), ozaki_gpu.array(g.dimensions(depth))],
        output_shapes=[(g.planes, rows, cols)],
        output_dtypes=[ozaki_gpu.uint8 if fused else ozaki_gpu.int32],
        grid=(GROUP[0] * (cols // width), rows // height, g.planes),
        threadgroup=GROUP,
        stream=ozaki_gpu.gpu,
    )
    ozaki_gpu.eval(result)
    expected = lhs.astype(np.int64) @ rhs.astype(np.int64)
    if fused:
        expected %= np.array(MODULI[: g.planes])[:, None, None]
    expected = expected.astype(np.uint8 if fused else np.int32)
    np.testing.assert_array_equal(np.asarray(result), expected, strict=True)


@pytest.mark.gpu
def test_g2_signed_tile_and_reduced_planes(ozaki_gpu):
    start = monotonic()
    rng = np.random.default_rng(771)
    for m, n, k in ((64, 32, 64), (65, 33, 67)):
        g = Geometry(m, n, k, 22)
        for _ in range(2):
            x = rng.integers(-9999, 10000, size=(m, k))
            y = rng.integers(-9999, 10000, size=(n, k))
            x[0] = y[0] = 0
            a, b = g.pack_slab(x, y, slice(0, k))
            prior = ozaki_gpu.array(np.zeros((g.planes, *g.padded), dtype=np.uint8))
            raw, reduced = metal._multiply_slab(g, ozaki_gpu.array(a), ozaki_gpu.array(b), prior)
            ozaki_gpu.eval(raw, reduced)
            expected = a.astype(np.int64) @ b.astype(np.int64)
            np.testing.assert_array_equal(np.asarray(raw), expected)
            np.testing.assert_array_equal(
                np.asarray(reduced), expected % np.array(MODULI)[:, None, None]
            )
    assert monotonic() - start < 120


@pytest.mark.gpu
def test_g3_extremes_across_slab_and_int32_boundaries(ozaki_gpu):
    start = monotonic()
    for center in (65536, 131071, 133144):
        for k in (center - 1, center, center + 1):
            g = Geometry(2, 2, k, 16)
            g.admit(metal.hardware(), MAX_WORKSPACE)
            x = np.broadcast_to(np.array([-128, -127])[:, None], (2, k))
            y = np.broadcast_to(np.array([-128, 127])[:, None], (2, k))
            merged = ozaki_gpu.array(np.zeros((16, *g.padded), dtype=np.uint8))
            count = 0
            for block, depth in g.slabs():
                count += 1
                a, b = g.pack_slab(x, y, block)
                assert depth <= SLAB_K
                raw, merged = metal._multiply_slab(
                    g, ozaki_gpu.array(a), ozaki_gpu.array(b), merged
                )
                ozaki_gpu.eval(raw, merged)
                expected = a[:, :2, 0, None].astype(np.int64) * b[:, 0, None, :]
                expected *= block.stop - block.start
                np.testing.assert_array_equal(np.asarray(raw)[:, :2], expected)
                del raw, a, b
            assert count == g.slab_count == (k + 65535) // 65536
            exact = x[:, :1] @ y[:, :1].T * k
            expected = exact % np.array(MODULI[:16])[:, None, None]
            np.testing.assert_array_equal(np.asarray(merged)[:, :2, :2], expected)
            words = metal._reconstruct(g, merged, (0, 0), (0, 0))
            ozaki_gpu.eval(words)
            np.testing.assert_array_equal(unpack_words(np.asarray(words))[:2, :2], exact)
    assert monotonic() - start < 150


def _gpu_product(a, b, **kwargs):
    out, info = gemm(
        a, b, backend="gpu", precision="certified", return_info=True, check_garner=True, **kwargs
    )
    assert info.route == "gpu"
    return out, info


@pytest.mark.gpu
def test_g4_real_dgemm(ozaki_gpu):
    start = monotonic()
    rng = np.random.default_rng(771)
    for m, k, n, op_a, op_b in [
        (32, 32, 32, "N", "N"),
        (128, 128, 128, "T", "H"),
        (65, 257, 33, "H", "N"),
    ]:
        a = np.linalg.qr(rng.normal(size=(k, m)))[0].T * np.linspace(1, 2, m)[:, None]
        b = np.linalg.qr(rng.normal(size=(k, n)))[0] * np.linspace(1, 2, n)
        out, _ = _gpu_product(
            a if op_a == "N" else a.T, b if op_b == "N" else b.T, op_a=op_a, op_b=op_b
        )
        expected = a @ b
        assert np.linalg.norm(out - expected) <= 5e-15 * np.linalg.norm(expected)
        for index in rng.choice(m * n, size=64, replace=False):
            i, j = divmod(int(index), n)
            exact = sum(Fraction(x) * Fraction(y) for x, y in zip(a[i], b[:, j], strict=True))
            assert out[i, j].hex() == float(exact).hex()
    assert monotonic() - start < 180


@pytest.mark.gpu
def test_g5_real_cancellation_and_rounding(ozaki_gpu):
    start = monotonic()
    rng = np.random.default_rng(771)
    for d, prefix in ((0, 16), (20, 18), (30, 20), (45, 22), (21, 22), (60, 22), (65, None)):
        t = math.ldexp(float.fromhex("0x1.5555555555555p+0"), -d)
        u = t if d == 21 else float.fromhex("0x1.aaaaaaaaaaaabp+0")
        a, b = np.zeros((2, 256))
        sign, other = rng.choice([-1, 1], size=2)
        a[:3], b[:3] = (1, sign * t, -1), (1, other * u, 1)
        if prefix is None:
            with pytest.raises(OverflowError, match="capacity"):
                _gpu_product(a[None], b[:, None])
            continue
        result, info = _gpu_product(a[None], b[:, None])
        assert info.prefixes == (prefix,)
        exact = Fraction(a[1]) * Fraction(b[1])
        assert result.item().hex() == float(exact).hex()
        assert abs(Fraction(result.item()) - exact) <= abs(exact) * Fraction(1, 10**15)
    tiny = math.ldexp(1.0, -1074)
    a = np.array([[-tiny], [3 * tiny], [0.0], [np.finfo(np.float64).max]])
    result, info = _gpu_product(a, np.array([[0.5, 2.0]]), allow_14=True)
    assert info.prefixes == (14,)
    assert result[:3, 0].tobytes() == np.array([-0.0, 2 * tiny, 0.0]).tobytes()
    assert result[3, 1] == math.inf
    assert monotonic() - start < 180


@pytest.mark.gpu
def test_gpu_scan_and_all_packed_planes(ozaki_gpu):
    from mlx_atomistic._ozaki.packing import centered_residues, scale_rows

    rng = np.random.default_rng(771)
    a = rng.standard_normal((7, 131))
    tiny = math.ldexp(1.0, -1074)
    a[0] = -0.0
    a[1] = rng.integers(-100, 100, size=131) * tiny
    a[2, :3] = [1.0, 2.0**-120, -3.0 * 2.0**-95]
    a[2, 3:] = 0
    a[3] = np.finfo(float).max
    a[4] = np.linspace(-65, 65, 131)
    a[5, :4] = [0, -128, 128, 255]
    a = a + 1j * a[::-1]
    g = Geometry(7, 7, 131, 22)
    for left, right in metal._panels(a, a.T):
        for panel in (left, right):
            values = (a.real, a.imag)[panel.part]
            expected = scale_rows(values)
            np.testing.assert_array_equal(panel.exponents, expected.exponents)
            assert panel.width == expected.width
            packed = panel.encode(slice(0, 7), slice(0, 131), 192, g)
            ozaki_gpu.eval(packed)
            actual = np.asarray(packed)
            if panel.column:
                actual = actual.transpose(0, 2, 1)
            assert not actual[:, 7:, :].any() and not actual[:, :, 131:].any()
            for i, m in enumerate(MODULI):
                np.testing.assert_array_equal(
                    actual[i, :7, :131], centered_residues(expected.integers, m)
                )


@pytest.mark.gpu
def test_gpu_rejects_nonfinite_before_packing(ozaki_gpu, monkeypatch):
    monkeypatch.setattr(metal, "_planes", lambda *_: pytest.fail("unexpected product"))
    for value in (math.nan, math.inf, -math.inf, complex(1, math.nan)):
        a = np.zeros((3, 259), dtype=np.result_type(value))
        a[-1, -1] = value
        for x, y in ((a, np.ones((259, 2))), (np.ones((2, 259)), a.T)):
            with pytest.raises(ValueError, match="NaN or infinity"):
                gemm(x, y, backend="gpu")


def _aligned_matrix(rows, cols):
    # An anonymous mapping starts at a page boundary on macOS.
    return np.ndarray((rows, cols), dtype=np.float64, buffer=mmap.mmap(-1, rows * cols * 8))


@pytest.mark.gpu
@pytest.mark.parametrize("readonly_left", [False, True])
@pytest.mark.parametrize("qc", [False, True])
def test_mixed_gram_views_take_one_snapshot(ozaki_gpu, monkeypatch, readonly_left, qc):
    from mlx_atomistic.qc._backend import qc_gemm

    monkeypatch.setattr(metal, "_MIN_SHARED_INPUT_BYTES", 0)
    writable = _aligned_matrix(64, 32)
    writable.fill(1.0)
    readonly = writable.view()
    readonly.flags.writeable = False
    left, right = (readonly, writable) if readonly_left else (writable, readonly)
    scan = metal._scan
    scans = []

    def capture(values, column):
        scans.append(values.shape)
        return scan(values, column)

    prefixes = metal._prefixes

    def mutate_after_scan(*args):
        # Both operands must use the same snapshot even after the caller writes.
        result = prefixes(*args)
        writable.fill(0.0)
        return result

    monkeypatch.setattr(metal, "_scan", capture)
    monkeypatch.setattr(metal, "_prefixes", mutate_after_scan)
    if qc:
        result, info = qc_gemm(
            left,
            right,
            op_b="T",
            backend="ozaki",
            pre_rounded=True,
            allow_cpu_fallback_for_small=False,
        )
    else:
        result, info = gemm(left, right.T, backend="gpu", return_info=True)
    assert info.route == "gpu" and scans == [writable.shape]
    assert np.all(result == 32.0)
    assert not readonly.flags.writeable and writable.flags.writeable


@pytest.mark.gpu
def test_gpu_readonly_gram_borrows_one_panel(ozaki_gpu, monkeypatch):
    a = _aligned_matrix(1024, 2048)
    a.fill(1.0)
    scan = metal._scan
    aliases = []

    def capture(values, column):
        scanned = scan(values, column)
        aliases.append(np.shares_memory(np.asarray(scanned[0]), a))
        return scanned

    monkeypatch.setattr(metal, "_scan", capture)
    copied, first = gemm(a, a.T, backend="gpu", return_info=True)
    a.flags.writeable = False
    shared, second = gemm(a, a.T, backend="gpu", return_info=True)
    assert first.route == second.route == "gpu"
    assert aliases == [False, True]
    assert first.copy_bytes - second.copy_bytes == a.nbytes
    assert first.peak_bytes == second.peak_bytes
    np.testing.assert_array_equal(copied, shared, strict=True)
    assert np.all(shared == a.shape[1])


@pytest.mark.gpu
def test_gpu_borrowed_panel_lifetime_and_layout(ozaki_gpu, monkeypatch):
    monkeypatch.setattr(metal, "_MIN_SHARED_INPUT_BYTES", 0)
    a = _aligned_matrix(64, 32)
    a.flat = np.arange(a.size)
    a.flags.writeable = False
    for matrix in (a, a.T):
        bits, metadata, _, shared_bytes = metal._scan(matrix, column=False)
        ozaki_gpu.eval(metadata)
        assert shared_bytes == a.nbytes and np.shares_memory(np.asarray(bits), a)
    # Packing a reversed view first requires a contiguous host allocation.
    packed, metadata, _, shared_bytes = metal._scan(a[:, ::-1], column=False)
    ozaki_gpu.eval(metadata)
    assert not np.shares_memory(np.asarray(packed), a) and shared_bytes == 0
    del a, matrix
    np.testing.assert_array_equal(np.asarray(bits).view(np.float64), np.arange(64 * 32))


@pytest.mark.gpu
@pytest.mark.parametrize(("m", "n", "shared"), [(64, 32, True), (63, 32, False), (64, 31, False)])
def test_gpu_result_reuses_only_a_complete_real_tile(ozaki_gpu, monkeypatch, m, n, shared):
    from mlx_atomistic._ozaki.workspace import input_usage, tile_usage

    outputs = []
    reconstruct = metal._reconstruct

    def record(*args):
        words = reconstruct(*args)
        outputs.append(words)
        return words

    monkeypatch.setattr(metal, "_reconstruct", record)
    a = np.arange(m * n, dtype=np.float64).reshape(m, n)
    b = np.eye(n)
    result, info = gemm(a, b, backend="gpu", return_info=True)
    assert info.route == "gpu" and info.tiles == len(outputs) == 1
    assert np.shares_memory(result, np.asarray(outputs.pop())) == shared
    assert result.flags.c_contiguous and result.flags.writeable
    assert not np.shares_memory(result, a) and not np.shares_memory(result, b)
    inputs = input_usage(m, n, n, False)
    tile = tile_usage(m, n, n, info.prefixes)
    assert info.copy_bytes == inputs.copy_bytes + tile.copy_bytes - (result.nbytes if shared else 0)
    # The first result must outlive its local MLX owner and later allocations.
    second = gemm(a, b, backend="gpu")
    np.testing.assert_array_equal(result, a, strict=True)
    result[0, 0] = -99.0
    assert a[0, 0] == second[0, 0] == 0.0


@pytest.mark.gpu
def test_gpu_word_upload_once_per_operand_and_split_k(ozaki_gpu, monkeypatch):
    from mlx_atomistic._ozaki.packing import Panel

    calls = []
    pack = metal.pack_words

    def upload(values):
        calls.append(values.shape)
        return pack(values)

    monkeypatch.setattr(metal, "pack_words", upload)
    monkeypatch.setattr(Panel, "encode", lambda *_: pytest.fail("host encoding"))
    monkeypatch.setattr(Panel, "inspect", lambda *_: pytest.fail("host scaling"))
    a = np.full((2, SLAB_K + 3), -128.0)
    a[0, 0] = 1
    a[1, -1] = 0.5
    b = a.T.copy()
    result, info = gemm(a, b, backend="gpu", check_garner=True, return_info=True)
    assert info.slabs == 2 and calls == [a.shape, b.shape]
    np.testing.assert_array_equal(result, a @ b)


@pytest.mark.gpu
@pytest.mark.parametrize("cols", [32, 64])
@pytest.mark.parametrize("k", [64, 257, SLAB_K])
def test_fused_residues_match_raw_accumulation(ozaki_gpu, cols, k):
    rng = np.random.default_rng(771)
    # The boundary cases need one physical tile. Keep the larger interior fixture.
    rows = 128 if k == 257 else 3
    g = Geometry(rows, cols, k, 22)
    left = rng.integers(-128, 128, (rows, k)).astype(np.float64)
    right = rng.integers(-128, 128, (k, cols)).astype(np.float64)
    left[:, 0] = right[0] = 1
    (pair,) = metal._panels(left, right)
    result = metal._planes(g, *pair, slice(0, rows), slice(0, cols))
    ozaki_gpu.eval(result)
    expected = left.astype(np.int64) @ right.astype(np.int64)
    actual = np.asarray(result)
    np.testing.assert_array_equal(actual[:, :rows], expected % np.array(MODULI)[:, None, None])
    assert not actual[:, rows:].any()


@pytest.mark.gpu
@pytest.mark.parametrize("width", [32, 33, 64, 65, 168])
def test_exact_packing_widths_and_negative_zero(ozaki_gpu, width):
    from mlx_atomistic._ozaki.packing import centered_residues, scale_rows

    # A normal mantissa occupies 53 bits. At width 168 its raw exponent shift is 115.
    values = np.array([[-0.0, -0.0, -0.0], [1.0, -(2.0 ** (width - 1)), 3.0]])
    expected = scale_rows(values)
    assert expected.width == width
    (pair,) = metal._panels(values, values.T)
    g = Geometry(2, 2, 3, 22)
    for panel in pair:
        assert panel.width == width
        planes = panel.encode(slice(0, 2), slice(0, 3), 64, g)
        ozaki_gpu.eval(planes)
        packed = np.asarray(planes)
        if panel.column:
            packed = packed.transpose(0, 2, 1)
        assert not packed[:, 0].any()
        for i, modulus in enumerate(MODULI):
            np.testing.assert_array_equal(
                packed[i, :2, :3], centered_residues(expected.integers, modulus)
            )
    if width < 168:
        result, _ = _gpu_product(values, values.T)
        assert result[0].tobytes() == np.zeros(2).tobytes()
    else:
        # Packing is defined at width 168, but the complete dot cannot fit.
        with pytest.raises(OverflowError, match="capacity"):
            _gpu_product(values, values.T)


@pytest.mark.gpu
@pytest.mark.parametrize("term", [None, 0, 1])
def test_midpoint_sentinel_reaches_host(ozaki_gpu, monkeypatch, term):
    calls = 0

    def midpoint(g, *_):
        nonlocal calls
        half = math.prod(MODULI[: g.planes]) // 2 if term in (None, calls) else 0
        calls += 1
        values = np.array([half % m for m in MODULI[: g.planes]], dtype=np.uint8)
        planes = np.broadcast_to(values[:, None, None], (g.planes, *g.padded))
        return ozaki_gpu.array(planes.copy())

    monkeypatch.setattr(metal, "_planes", midpoint)
    with pytest.raises(ArithmeticError, match="Ambiguous GPU CRT midpoint"):
        eye = np.eye(2, dtype=float if term is None else complex)
        _gpu_product(eye, eye)


def test_panel_rejects_partial_nonterminal_slab_before_launch(monkeypatch):
    monkeypatch.setattr(metal, "kernel", lambda *_: pytest.fail("unexpected kernel"))
    panel = metal._DevicePanel(
        None, None, 1, 131, 1, 0, False, 32, np.zeros(1, np.int32), False, False, np.array([32])
    )
    with pytest.raises(ValueError, match="complete physical"):
        panel.encode(slice(0, 1), slice(0, 65), 128, Geometry(1, 1, 131, 16))
    with pytest.raises(OverflowError, match="power table"):
        replace(panel, width=169).encode(slice(0, 1), slice(0, 131), 192, Geometry(1, 1, 131, 16))


def test_panels_require_matching_promoted_dtypes(monkeypatch):
    monkeypatch.setattr(metal, "_scan", lambda *_: pytest.fail("unexpected scan"))
    with pytest.raises(TypeError, match="matching"):
        metal._panels(np.eye(1), np.eye(1, dtype=complex))


@pytest.mark.gpu
def test_upper_word_subnormal_and_signed_zero_in_minimum_unit_row(ozaki_gpu):
    x = np.array([[2.0**-1040, -0.0, 2.0**-1074], [-(2.0**-1040), 0.0, -0.0]])
    for a, b in ((x, np.eye(3)), (np.eye(3), x.T.copy())):
        out, _ = _gpu_product(a, b)
        assert out.tobytes() == gemm(a, b, precision="certified").tobytes()


@pytest.mark.gpu
def test_column_scan_partial_group_and_strided_conjugates(ozaki_gpu):
    rng = np.random.default_rng(2)
    a = rng.normal(size=(73, 2081)) + 1j * rng.normal(size=(73, 2081))
    a[:, -2] = 0
    a[72, -1] = complex(2.0**-1040, -(2.0**-1074))
    for left, right in metal._panels(a.T, a.copy()):
        for panel in (left, right):
            from mlx_atomistic._ozaki.packing import scale_rows

            rows = (a.real, a.imag)[panel.part].T
            expected = scale_rows(rows)
            np.testing.assert_array_equal(panel.exponents, expected.exponents)
            np.testing.assert_array_equal(
                panel.widths, [max(int(v).bit_length() for v in row) for row in expected.integers]
            )
    a[-1, -1] = complex(1, math.nan)
    with pytest.raises(ValueError, match="NaN"):
        gemm(a.T, a, backend="gpu")


@pytest.mark.gpu
def test_strip_reuse_and_local_prefixes(ozaki_gpu, monkeypatch):
    from mlx_atomistic._ozaki.workspace import input_usage, tile_usage

    a = np.ones((129, 64))
    b = np.ones((64, 33))
    a[0, 1] = 2.0**-75
    b[1, 0] = 2.0**-61
    budget = input_usage(129, 33, 64, False).peak_bytes + tile_usage(1, 1, 64, (20,)).peak_bytes
    calls = []
    encode = metal._DevicePanel.encode

    def capture(panel, outer, block, depth, g):
        calls.append((panel.column, outer.start, g.planes))
        return encode(panel, outer, block, depth, g)

    monkeypatch.setattr(metal._DevicePanel, "encode", capture)
    out, info = _gpu_product(a, b, workspace=budget)
    assert info.tiles == 6 and info.prefixes == (20,) and info.peak_bytes <= budget
    assert [(start, p) for col, start, p in calls if col] == [(0, 20), (32, 16)]
    assert [p for col, _, p in calls if not col] == [20, 16, 16, 16, 16, 16]
    assert out.tobytes() == gemm(a, b, precision="certified").tobytes()


@pytest.mark.gpu
@pytest.mark.parametrize("op", ["H", "T"])
@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
def test_shared_gram_and_distinct_offset_views(ozaki_gpu, monkeypatch, op, dtype):
    calls = []
    scan = metal._scan

    def capture(values, column):
        calls.append(column)
        return scan(values, column)

    monkeypatch.setattr(metal, "_scan", capture)
    rng = np.random.default_rng(771)
    x = (rng.normal(size=(18, 21)) + 1j * rng.normal(size=(18, 21))).astype(dtype)
    for a, b, count in [(x, x, 1), (x[:-1], x[1:], 2), (x[:, ::-1], x[:, ::-1], 1)]:
        calls.clear()
        out, _ = _gpu_product(a, b, op_b=op)
        assert len(calls) == count
        assert out.tobytes() == gemm(a, b, op_b=op, precision="certified").tobytes()


@pytest.mark.gpu
def test_seed_one_standard_normal_lossless_capacity(ozaki_gpu):
    from scripts import benchmark_ozaki as bench

    rng = np.random.default_rng(1)
    a, b = (rng.standard_normal((4096, 4096)) for _ in range(2))
    result, info = gemm(a, b, backend="gpu", return_info=True, precision="certified")
    assert info.route == "gpu" and info.prefixes == (22,)
    assert info.peak_bytes <= MAX_WORKSPACE
    assert bench._wide_matches(bench._sample(a, b, result), exact=True)


@pytest.mark.gpu
@pytest.mark.parametrize("k", [1024, 1025, 4096])
def test_dynamic_k_uses_full_padded_depth(ozaki_gpu, k):
    rng = np.random.default_rng(29)
    a = rng.integers(-128, 128, (127, k), dtype=np.int8).astype(float)
    b = rng.integers(-128, 128, (k, 63), dtype=np.int8).astype(float)
    a[:, 0] = b[0] = 1
    a[0, 1:] = b[1:, 0] = -128
    g = Geometry(127, 63, k, 22)
    (pair,) = metal._panels(a, b)
    planes = metal._planes(g, *pair, slice(0, 127), slice(0, 63))
    ozaki_gpu.eval(planes)
    expected = a.astype(np.int64) @ b.astype(np.int64)
    np.testing.assert_array_equal(
        np.asarray(planes)[:, :127, :63], expected % np.array(MODULI)[:, None, None]
    )
    assert not np.asarray(planes)[:, 127:].any()
    assert not np.asarray(planes)[:, :, 63:].any()


@pytest.mark.gpu
def test_full_width_pack_at_first_m39_failure(ozaki_gpu):
    from mlx_atomistic._ozaki.packing import centered_residues

    values = np.array([[1.0, 2300233688.0, -4294967295.0]])
    (pair,) = metal._panels(values, values.T)
    a = pair[0]
    assert a.width == 32
    planes = a.encode(slice(0, 1), slice(0, 3), 64, Geometry(1, 1, 3, 22))
    ozaki_gpu.eval(planes)
    for i, m in enumerate(MODULI):
        expected = centered_residues(values.astype(np.int64), m)
        np.testing.assert_array_equal(np.asarray(planes)[i, :1, :3], expected)
