"""CIS(D) roots that lie on a doubles pole."""

import re
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest

import mlx_atomistic.qc.excited as excited
from mlx_atomistic.qc import (
    MolecularSystem,
    RHFConfig,
    build_ri_integrals,
    run_rhf,
    run_ri_adc2,
    run_ri_cis,
    run_ri_cis_d,
)
from tests.helpers.metal import metal_device

_GAP = excited._POLE_SAFETY_GAP
# Bond lengths in bohr where the root meets a double it couples to within 1e-7 Ha.
_LIH = (["Li", "H"], 3.1972763061523435, "singlet", 6)
_H2 = (["H", "H"], 1.2006460189819335, "triplet", 9)


def _molecule(symbols, bond, spin, root):
    system = MolecularSystem.from_positions(symbols, [[0, 0, 0], [0, 0, bond]], unit="bohr")
    ri = build_ri_integrals(system, "def2-svp", aux_basis="def2-svp-jkfit")
    config = RHFConfig(max_iterations=200, energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)
    rhf = run_rhf(ri, config=config)
    return rhf, ri, run_ri_cis(rhf, ri, n_roots=root, spin_state=spin, tol=1e-10)


def _model(spin="singlet", seed=4):
    """Return random factors for three occupied and four virtual orbitals."""

    rng = np.random.default_rng(seed)
    b_oo, b_vv = rng.normal(scale=0.2, size=(5, 3, 3)), rng.normal(scale=0.2, size=(5, 4, 4))
    ctx = SimpleNamespace(
        eps_act=np.array([-1.13, -0.74, -0.51]), eps_vir=np.array([0.12, 0.31, 0.57, 0.98]),
        b_oo=b_oo + b_oo.transpose(0, 2, 1), b_vv=b_vv + b_vv.transpose(0, 2, 1),
        b_ov=rng.normal(scale=0.2, size=(5, 3, 4)), spin_state=spin, n_occ_act=3, n_virt=4,
        spin_sign=1.0 if spin == "singlet" else -1.0, n_aux=5, n_frozen=2, d2_min=0.0,
    )  # fmt: skip
    x = rng.normal(size=(3, 4))
    return ctx, x / np.linalg.norm(x)


def _large_model(spin, n_occ=6, n_vir=16):
    """Return random factors with all occupied and all virtual energies degenerate."""

    rng = np.random.default_rng(9)
    b_oo = rng.normal(scale=0.1, size=(5, n_occ, n_occ))
    b_vv = rng.normal(scale=0.1, size=(5, n_vir, n_vir))
    ctx = SimpleNamespace(
        eps_act=np.full(n_occ, -0.5), eps_vir=np.full(n_vir, 0.1), spin_state=spin,
        b_oo=b_oo + b_oo.transpose(0, 2, 1), b_vv=b_vv + b_vv.transpose(0, 2, 1),
        b_ov=rng.normal(scale=0.1, size=(5, n_occ, n_vir)), n_occ_act=n_occ, n_virt=n_vir,
        spin_sign=1.0 if spin == "singlet" else -1.0, n_aux=5, n_frozen=2, d2_min=0.0,
    )  # fmt: skip
    x = rng.normal(size=(n_occ, n_vir))
    return ctx, x / np.linalg.norm(x)


def _dense(ctx, x, omega):
    """Return all squared couplings and denominators from four-index arrays."""

    dressed = np.einsum("ib,qba->qia", x, ctx.b_vv) - np.einsum("qij,ja->qia", ctx.b_oo, x)
    w = np.einsum("qia,qjb->ijab", dressed, ctx.b_ov)
    same = w - w.transpose(0, 1, 3, 2) - w.transpose(1, 0, 2, 3) + w.transpose(1, 0, 3, 2)
    mixed = w + ctx.spin_sign * w.transpose(1, 0, 3, 2)
    eo, ev = ctx.eps_act, ctx.eps_vir
    pairs = ev[:, None] + ev - eo[:, None, None, None] - eo[:, None, None]
    return 0.25 * same**2 + 0.5 * mixed**2, pairs - omega


@pytest.mark.parametrize("spin", ["singlet", "triplet"])
def test_every_pole_matches_a_dense_reference(spin) -> None:
    ctx, x = _model(spin)
    zeros = 0
    for i, j in zip(*np.triu_indices(3), strict=True):
        for a, b in zip(*np.triu_indices(4), strict=True):
            omega = ctx.eps_vir[a] + ctx.eps_vir[b] - ctx.eps_act[i] - ctx.eps_act[j]
            squares, denominators = _dense(ctx, x, omega)
            coupling = np.sqrt(np.sum(squares[np.abs(denominators) <= _GAP]))
            if coupling <= _GAP:
                # Equal spatial orbitals on both sides cannot form a triplet double.
                assert spin == "triplet" and i == j and a == b and coupling < 1e-15
                excited._require_unmasked_doubles(ctx, x[None], np.array([omega]))
                zeros += 1
                continue
            with pytest.raises(ValueError, match="doubles pole") as error:
                excited._require_unmasked_doubles(ctx, x[None], np.array([omega]))
            text = str(error.value)
            assert f"{spin} root 1 at {omega:.6f} Ha" in text and "n_roots" not in text
            assert f"({i + 3}, {j + 3}) to ({a + 6}, {b + 6})" in text
            reported = float(re.search(r"them by (\S+) Ha", text)[1])
            assert reported == pytest.approx(coupling, rel=6e-3)
    assert zeros == (12 if spin == "triplet" else 0)


@pytest.mark.parametrize("spin", ["singlet", "triplet"])
def test_a_fully_degenerate_pole_is_scanned_in_bounded_batches(monkeypatch, spin) -> None:
    """All doubles on one pole must not be listed at once."""

    ctx, x = _large_model(spin)
    omega = 2.0 * (ctx.eps_vir[0] - ctx.eps_act[0])
    squares, denominators = _dense(ctx, x, omega)
    assert np.all(np.abs(denominators) <= _GAP)
    n_hits = (6 * 7 // 2) * (16 * 17 // 2)
    messages = []
    for batch, half in ((1 << 16, 64 << 20), (97, 1), (1, 64 << 20)):
        with monkeypatch.context() as patch:
            patch.setattr(excited, "_POLE_SCAN_BATCH", batch)
            patch.setattr(excited, "_HALF_TRANSFORM_CAP_BYTES", half)
            forecasts, sizes, seen = [], [], []
            patch.setattr(excited._admission, "ensure_workspace", forecasts.append)
            coupling_sq = excited._doubles_coupling_sq

            def spy(
                context, vector, channels, rows, inner=coupling_sq, sizes=sizes, seen=seen
            ):
                sizes.append((channels.shape[1], rows))
                seen.append(channels.copy())
                return inner(context, vector, channels, rows)

            patch.setattr(excited, "_doubles_coupling_sq", spy)
            with pytest.raises(ValueError, match="doubles pole") as error:
                excited._require_unmasked_doubles(ctx, x[None], np.array([omega]))
        messages.append(str(error.value))
        assert len(forecasts) == 1 and sum(n for n, _ in sizes) == n_hits
        assert max(n for n, _ in sizes) <= batch
        if half == 1:
            assert {rows for _, rows in sizes} == {1}
        # Every unordered double appears exactly once.
        i, j, a, b = np.concatenate(seen, axis=1)
        assert np.all(i <= j)
        keys = np.stack([i, j, np.minimum(a, b), np.maximum(a, b)])
        assert np.unique(keys, axis=1).shape[1] == n_hits
    assert messages[0] == messages[1] == messages[2]
    reported = float(re.search(r"them by (\S+) Ha", messages[0])[1])
    assert reported == pytest.approx(float(np.sqrt(np.sum(squares))), rel=6e-3)
    # Group the ordered couplings into unordered doubles and find the strongest one.
    grouped = squares + squares.transpose(1, 0, 2, 3)
    grouped = grouped + grouped.transpose(0, 1, 3, 2)
    grouped[np.arange(6), np.arange(6)] /= 2.0
    grouped[:, :, np.arange(16), np.arange(16)] /= 2.0
    i, j, a, b = np.unravel_index(int(np.argmax(np.round(grouped, 14))), grouped.shape)
    (i, j), (a, b) = sorted((i, j)), sorted((a, b))
    assert f"({i + 3}, {j + 3}) to ({a + 9}, {b + 9})" in messages[0]


def test_scan_memory_stays_within_its_forecast(monkeypatch) -> None:
    """Peak scratch follows the forecast and not the number of degenerate doubles."""

    peaks, forecasts = {}, {}
    for batch in (64, 1 << 16):
        ctx, x = _large_model("singlet", n_occ=12, n_vir=40)
        omega = 2.0 * (ctx.eps_vir[0] - ctx.eps_act[0])
        monkeypatch.setattr(excited, "_POLE_SCAN_BATCH", batch)
        monkeypatch.setattr(excited, "_HALF_TRANSFORM_CAP_BYTES", 1 << 16)
        monkeypatch.setattr(
            excited._admission, "ensure_workspace", lambda n, key=batch: forecasts.update({key: n})
        )
        tracemalloc.start()
        try:
            base = tracemalloc.get_traced_memory()[0]
            with pytest.raises(ValueError, match="doubles pole"):
                excited._require_unmasked_doubles(ctx, x[None], np.array([omega]))
            peaks[batch] = tracemalloc.get_traced_memory()[1] - base
        finally:
            tracemalloc.stop()
        assert peaks[batch] <= forecasts[batch] + (64 << 10)
    # Listing all 63,960 doubles with four indices alone takes 2 MB.
    assert peaks[64] < 32 * 63_960 / 4


def test_coupling_limit_equals_the_mask_width() -> None:
    ctx, x = _model()
    omega = 2.0 * (ctx.eps_vir[0] - ctx.eps_act[2])
    squares, denominators = _dense(ctx, x, omega)
    size = np.sqrt(np.sum(squares[np.abs(denominators) <= _GAP]))
    bare = ctx.b_ov
    for scale, refused in ((1e-9, False), (0.9 * _GAP, False), (1.1 * _GAP, True)):
        ctx.b_ov = bare * scale / size
        if refused:
            with pytest.raises(ValueError, match="doubles pole"):
                excited._require_unmasked_doubles(ctx, x[None], np.array([omega]))
        else:
            excited._require_unmasked_doubles(ctx, x[None], np.array([omega]))


def test_nonfinite_coupling_cannot_pass_as_an_uncoupled_pole(monkeypatch) -> None:
    ctx, x = _model()
    omega = 2 * (ctx.eps_vir[0] - ctx.eps_act[-1])
    monkeypatch.setattr(excited, "_doubles_coupling_sq", lambda *args: np.array([np.nan]))
    with pytest.raises(ValueError, match="nonfinite doubles coupling"):
        excited._require_unmasked_doubles(ctx, x[None], np.array([omega]))


def test_opposite_energy_terms_do_not_hide_a_pole() -> None:
    """Two doubles 8e-6 Ha above and below the root cancel in energy, not in coupling."""

    ctx, _ = _model()
    ctx.eps_vir = np.array([0.12, 0.12 + 8e-6, 0.57, 0.98])
    ctx.b_oo, ctx.b_vv, ctx.b_ov = (np.zeros_like(b) for b in (ctx.b_oo, ctx.b_vv, ctx.b_ov))
    ctx.b_ov[0, 2, 0] = ctx.b_ov[1, 2, 1] = 0.3
    ctx.b_vv[0, 2, 0] = ctx.b_vv[1, 2, 1] = 0.3
    x = np.zeros((3, 4))
    x[2, 2] = 1.0
    omega = float(ctx.eps_vir[0] + ctx.eps_vir[1] - 2.0 * ctx.eps_act[2])
    squares, denominators = _dense(ctx, x, omega)
    near = (np.abs(denominators) <= _GAP) & (squares > 0.0)
    terms = squares[near] / denominators[near]
    assert terms.size == 2 and np.min(np.abs(terms)) > 1e3 and abs(np.sum(terms)) < 1e-3
    with pytest.raises(ValueError, match="doubles pole"):
        excited._require_unmasked_doubles(ctx, x[None], np.array([omega]))


def test_window_covers_float32_denominators() -> None:
    """A denominator just outside the float64 mask can fall inside the Metal mask."""

    ctx, x = _model()
    rng = np.random.default_rng(8)
    found = 0
    for _ in range(400):
        virtual, occupied = rng.uniform(0.1, 0.3), rng.uniform(-3.0, -0.52)
        omega = 2.0 * (virtual - occupied) - _GAP - 1e-7
        pair = np.float32(virtual) + np.float32(virtual)
        single = np.float32(pair - np.float32(occupied)) - np.float32(occupied) - np.float32(omega)
        if not 0.0 < single <= np.float32(_GAP):
            continue
        found += 1
        ctx.eps_vir[0], ctx.eps_act[0] = virtual, occupied
        assert 2.0 * (virtual - occupied) - omega > _GAP
        with pytest.raises(ValueError, match="doubles pole"):
            excited._require_unmasked_doubles(ctx, x[None], np.array([omega]))
    assert found > 10


@pytest.mark.parametrize("streamed", [False, True], ids=["dense", "streamed"])
def test_real_poles_are_refused_and_lower_roots_are_unchanged(monkeypatch, streamed) -> None:
    if streamed:
        monkeypatch.setattr(excited, "_DENSE_4INDEX_CAP_BYTES", 1)
    for case in (_LIH, _H2):
        rhf, ri, cis = _molecule(*case)
        *_, spin, root = case
        options = dict(spin_state=spin, cis_result=cis, backend="cpu")
        with pytest.raises(ValueError, match=f"{spin} root {root} at") as error:
            run_ri_cis_d(rhf, ri, n_roots=root, **options)
        assert f"Use n_roots={root - 1}" in str(error.value)
        assert abs(float(re.search(r"denominator (\S+) Ha", str(error.value))[1])) < 1e-6

        lower = run_ri_cis_d(rhf, ri, n_roots=root - 1, **options)
        with monkeypatch.context() as patch:
            patch.setattr(excited, "_require_unmasked_doubles", lambda *args: None)
            before = run_ri_cis_d(rhf, ri, n_roots=root - 1, **options)
            hidden = run_ri_cis_d(rhf, ri, n_roots=root, **options)
        assert lower.converged and lower == before
        # Without the check the dropped double leaves an ordinary looking result.
        assert hidden.converged and abs(hidden.doubles_direct_corrections[-1]) < 0.1


def test_roots_below_the_lowest_pole_need_no_extra_work(monkeypatch) -> None:
    rhf, ri, cis = _molecule(*_LIH)
    calls = []
    monkeypatch.setattr(excited, "_doubles_coupling_sq", lambda *args: calls.append(args))
    monkeypatch.setattr(excited, "_doubles_near", lambda *args: calls.append(args))
    result = run_ri_cis_d(rhf, ri, n_roots=5, cis_result=cis, backend="cpu")
    assert result.converged and calls == []


def test_neighbouring_geometry_and_adc2_keep_their_behavior() -> None:
    symbols, bond, spin, root = _LIH
    rhf, ri, cis = _molecule(symbols, bond + 3e-4, spin, root)
    near = run_ri_cis_d(rhf, ri, n_roots=root, cis_result=cis, backend="cpu")
    assert near.converged and near.doubles_direct_corrections[-1] > 0.5

    rhf, ri, _ = _molecule(*_LIH)
    adc = run_ri_adc2(rhf, ri, n_roots=root, tol=1e-7, backend="cpu")
    assert not adc.converged
    below = run_ri_adc2(rhf, ri, n_roots=4, tol=1e-7, backend="cpu")
    assert below.converged
    np.testing.assert_allclose(
        adc.excitation_energies[:4], below.excitation_energies, rtol=0, atol=1e-7
    )


@pytest.mark.gpu
def test_metal_makes_the_same_decision(monkeypatch) -> None:
    prepared = [(case, _molecule(*case)) for case in (_LIH, _H2)]
    with metal_device(monkeypatch):
        calls = []
        folded = excited.ClosedShellADC2MetalOps.apply_folded_doubles

        def spy(self, *args, **kwargs):
            calls.append(args)
            return folded(self, *args, **kwargs)

        monkeypatch.setattr(excited.ClosedShellADC2MetalOps, "apply_folded_doubles", spy)
        for (*_, spin, root), (rhf, ri, cis) in prepared:
            options = dict(spin_state=spin, cis_result=cis)
            calls.clear()
            messages = []
            for backend in ("cpu", "metal"):
                with pytest.raises(ValueError, match="doubles pole") as error:
                    run_ri_cis_d(rhf, ri, n_roots=root, backend=backend, **options)
                messages.append(str(error.value))
            # The same root, double and coupling, before any Metal doubles work.
            assert messages[0] == messages[1] and calls == []
            # A root solved in float32 on Metal has a slightly different energy.
            with pytest.raises(ValueError, match=f"{spin} root {root} at .* doubles pole"):
                run_ri_cis_d(rhf, ri, n_roots=root, spin_state=spin, backend="metal")
            assert calls == []
            low = [
                run_ri_cis_d(rhf, ri, n_roots=root - 1, backend=backend, **options)
                for backend in ("cpu", "metal")
            ]
            assert len(calls) == root - 1
            np.testing.assert_allclose(
                low[1].excitation_energies, low[0].excitation_energies, rtol=0, atol=2e-5
            )
