import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.core as core_module
from mlx_atomistic.core import Atoms, Cell


def test_as_mx_array_reuses_selected_cpu_stream(monkeypatch):
    monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "cpu")
    selected = mx.new_stream(mx.cpu)

    def unexpected_stream(*args, **kwargs):
        raise AssertionError("CPU conversion should reuse the selected stream")

    monkeypatch.setattr(mx, "new_stream", unexpected_stream)
    with mx.stream(selected):
        for j in range(5):
            result = core_module.as_mx_array([j])
            assert result.tolist() == [float(j)]
            assert mx.default_stream(mx.cpu) == selected


def test_as_mx_array_only_casts_existing_arrays_when_needed():
    value = mx.array([3.0], dtype=mx.float32)
    assert core_module.as_mx_array(value) is value
    converted = core_module.as_mx_array(value, dtype=mx.int32)
    assert converted.dtype == mx.int32
    assert converted.tolist() == [3]


_GRID = np.arange(24.0, dtype=np.float32).reshape(4, 6)
_REVERSED_VIEWS = {
    "reversed vector": _GRID[0][::-1],
    "reversed columns": _GRID[:, ::-1],
    "every axis": np.flip(_GRID),
    "negative step": _GRID[::-2],
    "one reversed row": _GRID[:1][::-1],
    "reversed transpose": _GRID.T[::-1],
}


@pytest.mark.parametrize("view", _REVERSED_VIEWS.values(), ids=_REVERSED_VIEWS)
@pytest.mark.parametrize("dtype", [mx.float32, mx.int32])
def test_as_mx_array_accepts_negative_strides(view, dtype):
    before = view.copy()
    assert min(view.strides) < 0
    result = core_module.as_mx_array(view, dtype=dtype)
    assert result.dtype == dtype
    assert result.shape == view.shape
    np.testing.assert_array_equal(np.asarray(result), view)
    np.testing.assert_array_equal(view, before)


def test_as_mx_array_accepts_a_reversed_memoryview():
    row = _GRID[0].copy()
    np.testing.assert_array_equal(core_module.as_mx_array(memoryview(row)[::-1]), row[::-1])


@pytest.mark.parametrize(
    "value",
    [_GRID, _GRID.T, _GRID[::2], _GRID[:, ::3], np.broadcast_to(_GRID[0], (3, 6)), np.array(3.0)],
    ids=["contiguous", "transpose", "row step", "column step", "broadcast", "scalar"],
)
def test_as_mx_array_does_not_copy_other_layouts_first(value):
    assert core_module._without_negative_strides(value) is value
    result = core_module.as_mx_array(value)
    assert result.shape == value.shape
    np.testing.assert_array_equal(np.asarray(result), value)


@pytest.mark.parametrize("force_cpu", [True, False])
def test_as_mx_array_selects_cpu_explicitly_or_on_missing_metal(monkeypatch, force_cpu):
    if force_cpu:
        monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "cpu")
    else:
        monkeypatch.delenv("MLX_ATOMISTIC_DEVICE", raising=False)
    attempts = []
    original_array = mx.array
    device = mx.gpu

    def set_device(selected):
        nonlocal device
        device = selected

    class Array:
        def __new__(cls, value, *, dtype):
            attempts.append(device)
            if device != mx.cpu:
                raise RuntimeError("No Metal device available")
            return original_array(value, dtype=dtype)

    monkeypatch.setattr(mx, "default_device", lambda: device)
    monkeypatch.setattr(mx, "set_default_device", set_device)
    monkeypatch.setattr(mx, "array", Array)
    selected = mx.default_stream(mx.cpu)
    result = core_module.as_mx_array(np.array([3]), dtype=mx.int32)
    assert result.tolist() == [3]
    assert result.dtype == mx.int32
    assert attempts == ([mx.cpu] if force_cpu else [mx.gpu, mx.cpu])
    assert mx.default_stream(mx.cpu) == selected


def test_wrap_is_exact_lattice_translation():
    # Wrapping must return the input modulo the box -- x minus an integer number
    # of box lengths -- so it performs no spurious work in periodic MD. The old
    # fractional round-trip ((x/L - floor(x/L)) * L) nudged boundary atoms by
    # ~1e-2 in float32, injecting energy every step (only visible over long runs).
    length = 8.5499
    cell = Cell.cubic(length)
    rng = np.random.default_rng(0)
    positions = rng.uniform(-2.0 * length, 3.0 * length, size=(200, 3)).astype(np.float32)
    wrapped = np.array(cell.wrap(positions), dtype=np.float64)

    assert wrapped.min() >= -1e-4
    assert wrapped.max() <= length + 1e-4
    multiples = (positions.astype(np.float64) - wrapped) / length
    np.testing.assert_allclose(multiples, np.round(multiples), atol=1e-4)
    # Wrapping an already-wrapped position is a no-op.
    rewrapped = np.array(cell.wrap(wrapped.astype(np.float32)), dtype=np.float64)
    np.testing.assert_allclose(rewrapped, wrapped, atol=1e-5)


def test_minimum_image_orthorhombic_cell():
    cell = Cell.orthorhombic([10.0, 20.0, 30.0])
    displacement = cell.minimum_image(np.array([[6.0, -11.0, 14.0]], dtype=np.float32))

    np.testing.assert_allclose(np.array(displacement), [[-4.0, 9.0, 14.0]], atol=1e-6)


def test_orthorhombic_fractional_round_trip_is_stable_for_large_batches():
    cell = Cell.orthorhombic([62.23, 62.23, 62.23])
    rng = np.random.default_rng(7)
    positions = rng.uniform(-8.0, 74.0, size=(7_024, 3)).astype(np.float32)

    reconstructed = cell.cartesian_coordinates(
        cell.fractional_coordinates(positions)
    )

    np.testing.assert_allclose(
        np.asarray(reconstructed),
        positions,
        rtol=0.0,
        atol=4.0e-6,
    )


def test_cell_wrap():
    cell = Cell.cubic(5.0)
    wrapped = cell.wrap(np.array([[5.5, -0.5, 2.0]], dtype=np.float32))

    np.testing.assert_allclose(np.array(wrapped), [[0.5, 4.5, 2.0]], atol=1e-6)


def test_atoms_from_sequences_defaults_masses():
    atoms = Atoms.from_sequences(["Ar", "Ar"], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    assert atoms.count == 2
    np.testing.assert_allclose(np.array(atoms.masses), [1.0, 1.0])


def test_1d_orthorhombic_cell_fast_path_skips_off_diagonal_matmul_and_preserves_grad(
    monkeypatch,
):
    cell_1d = Cell.orthorhombic([8.0, 9.5, 11.25])
    cell_3x3 = Cell(np.diag([8.0, 9.5, 11.25]).astype(np.float32))
    cell_tri = Cell.triclinic([[8.0, 0.0, 0.0], [1.0, 9.5, 0.0], [0.0, 0.0, 11.25]])

    assert cell_1d._from_1d is True
    assert cell_1d._lengths is not None
    assert cell_3x3._from_1d is False
    assert cell_3x3._lengths is not None
    assert cell_tri._from_1d is False
    assert cell_tri._lengths is None

    rng = np.random.default_rng(42)
    points = mx.array(rng.uniform(-15.0, 25.0, size=(64, 3)).astype(np.float32))
    ref_frac = np.asarray(cell_3x3.fractional_coordinates(points))
    ref_cart = np.asarray(cell_3x3.cartesian_coordinates(mx.array(ref_frac)))
    ref_wrap = np.asarray(cell_3x3.wrap(points))
    ref_min = np.asarray(cell_3x3.minimum_image(points))

    def fail_matmul(*args, **kwargs):
        raise AssertionError("1D orthorhombic Cell fast path must not call _matmul_3x3")

    monkeypatch.setattr(core_module, "_matmul_3x3", fail_matmul)
    np.testing.assert_array_equal(np.asarray(cell_1d.fractional_coordinates(points)), ref_frac)
    np.testing.assert_array_equal(
        np.asarray(cell_1d.cartesian_coordinates(mx.array(ref_frac))),
        ref_cart,
    )
    np.testing.assert_array_equal(np.asarray(cell_1d.wrap(points)), ref_wrap)
    np.testing.assert_array_equal(np.asarray(cell_1d.minimum_image(points)), ref_min)

    # Verify exact mx.grad with respect to 1D box lengths matches 3x3 diagonal
    # gradients across all 4 methods.
    monkeypatch.undo()
    lengths = mx.array([8.0, 9.5, 11.25], dtype=mx.float32)
    sample = mx.array([[5.2, -6.1, 7.3], [-4.8, 12.4, -13.1]], dtype=mx.float32)

    for method_name in (
        "fractional_coordinates",
        "cartesian_coordinates",
        "wrap",
        "minimum_image",
    ):
        def objective_1d(box_lengths: mx.array, name: str = method_name) -> mx.array:
            out = getattr(Cell(box_lengths), name)(sample)
            return mx.sum(out * out)

        def objective_3x3(box_matrix: mx.array, name: str = method_name) -> mx.array:
            out = getattr(Cell(box_matrix), name)(sample)
            return mx.sum(out * out)

        grad_1d = np.asarray(mx.grad(objective_1d)(lengths), dtype=np.float64)
        grad_3x3_diag = np.diag(
            np.asarray(mx.grad(objective_3x3)(mx.diag(lengths)), dtype=np.float64)
        )
        np.testing.assert_allclose(grad_1d, grad_3x3_diag, rtol=1e-6, atol=1e-6)
