"""Compare blocked closed-shell gradient densities with full index contractions."""

import numpy as np
import pytest

from mlx_atomistic.qc import grad


@pytest.mark.parametrize("drop", [False, True])
@pytest.mark.parametrize(("n_occ", "width"), [(1, 1), (3, 3), (3, 20)])
def test_closed_shell_density_products(monkeypatch, drop, n_occ, width):
    rng = np.random.default_rng(4401)
    n_aux, n_ao = 8, 7
    rotation, _ = np.linalg.qr(rng.normal(size=(n_aux, n_aux)))
    spectrum = np.linspace(1, 3, n_aux)
    if drop:
        spectrum[0] = 0
    metric = (rotation * spectrum) @ rotation.T
    factor = grad._factorize_metric_2c(metric, lindep=1e-10)
    assert factor.has_dropped == drop

    # Asymmetric auxiliary slices expose accidental transposes. Occupied
    # columns have a non-unit stride and the last auxiliary block can be short.
    raw = rng.normal(size=(n_aux, n_ao, n_ao))
    b = factor.apply_inv_sqrt(raw.reshape(n_aux, -1)).reshape(-1, n_ao, n_ao)
    c = rng.normal(scale=1 / np.sqrt(n_ao), size=(n_ao, 2 * n_occ))[:, ::2]
    assert c.strides[1] == 2 * c.itemsize
    d = 2 * c @ c.T
    p = rng.normal(size=d.shape)
    p = (p + p.T) / 2
    for array in (raw, b, c, d, p):
        array.flags.writeable = False

    # Apply the pseudoinverse directly, independently of the blocked transforms.
    inv = np.linalg.pinv(metric, rcond=1e-10)
    a = np.einsum("pq,quv->puv", inv, raw)
    hd = np.einsum("puv,uv->p", a, d)
    hp = np.einsum("puv,uv->p", a, p)
    ij = np.einsum("ui,puv,vj->pij", c, a, c)
    exchange = np.einsum("ui,pij,vj->puv", c, ij, c)
    rhf3 = hd[:, None, None] * d - (exchange + exchange.swapaxes(1, 2))
    rhf2 = np.outer(hd, hd) / 2 - np.einsum("pij,qij->pq", ij, ij)
    ui = np.einsum("puv,vi->pui", a, c)
    m = np.einsum("uv,pvi->pui", p, ui)
    exchange = np.einsum("ui,pvi->puv", c, m)
    sep3 = hd[:, None, None] * p + hp[:, None, None] * d
    sep3 -= exchange + exchange.swapaxes(1, 2)
    sep2 = np.outer(hd, hp) - np.einsum("pui,qui->pq", ui, m)
    sep2 = (sep2 + sep2.T) / 2
    if drop:
        rd = np.einsum("puv,uv->p", raw, d)
        rp = np.einsum("puv,uv->p", raw, p)
        rij = np.einsum("ui,puv,vj->pij", c, raw, c)
        rui = np.einsum("puv,vi->pui", raw, c)
        rm = np.einsum("uv,pvi->pui", p, rui)
        rhf2 += factor.dropped_2c_correction(rd, rd, coeff=0.5)
        rhf2 += factor.dropped_2c_correction(rij, rij, coeff=-1)
        sep2 += factor.dropped_2c_correction(rd, rp, coeff=1)
        sep2 += factor.dropped_2c_correction(rui, rm, coeff=-1)

    monkeypatch.setattr(grad, "_GRAD_HOST_BUFFER_CAP_BYTES", 8 * width * n_ao * n_occ)
    kw = {"eri_3c_scf_raw": raw if drop else None}
    rhf = grad._build_rhf_2e_densities(b, factor, c, d, **kw)
    sep = grad._build_mp2_separable_scf_densities(b, factor, c, d, p, **kw)
    for actual, expected in zip((*rhf, *sep), (rhf3, rhf2, sep3, sep2), strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12, strict=True)
