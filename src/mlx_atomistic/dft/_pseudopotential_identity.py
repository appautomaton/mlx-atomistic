"""Stable identities for DFT pseudopotential data."""

from __future__ import annotations

import struct
from hashlib import sha256

import numpy as np

from mlx_atomistic.dft.pseudopotentials import PseudopotentialData, RadialGrid

_UPF_METADATA_FIELDS = (
    "version",
    "pseudo_type",
    "relativistic",
    "functional",
    "is_ultrasoft",
    "is_paw",
    "has_so",
    "core_correction",
)


def _update_bytes(digest, payload: bytes) -> None:
    digest.update(struct.pack("<Q", len(payload)))
    digest.update(payload)


def _update_f64_array(digest, values: object) -> None:
    array = np.ascontiguousarray(values, dtype="<f8")
    digest.update(struct.pack("<Q", array.ndim))
    for extent in array.shape:
        digest.update(struct.pack("<Q", extent))
    digest.update(array.tobytes())


def _radial_quadrature_digest(grid: RadialGrid) -> bytes:
    sub = sha256(b"mlx-atomistic.upf-radial-quadrature.v1\0")
    _update_f64_array(sub, grid.radii)
    weights = grid.integration_weights
    if weights is None:
        sub.update(b"\x00")
    else:
        sub.update(b"\x01")
        _update_f64_array(sub, weights)
    return sub.digest()


def _pseudopotential_fingerprint(pseudopotential: PseudopotentialData) -> str:
    """Return the canonical fingerprint for one parsed pseudopotential."""

    digest = sha256()
    if str(pseudopotential.format) == "upf":
        # v2 length-frames variable fields and hashes each projector's radial
        # quadrature (radii and integration weights) so unverifiable v1 digests
        # cannot silently match a different projector grid. When PP_NLCC core
        # charge data is attached, use an explicit NLCC-tagged digest that also
        # hashes the core radial density and quadrature while keeping non-NLCC
        # v2 digests byte-identical.
        core_grid = pseudopotential.core_charge_grid
        if core_grid is None:
            digest.update(b"mlx-atomistic.upf-nonlocal.v2\0")
        else:
            if core_grid.integration_weights is None:
                raise ValueError("UPF NLCC identity requires radial weights")
            digest.update(b"mlx-atomistic.upf-nonlocal-nlcc.v1\0")
        _update_bytes(digest, pseudopotential.element.encode("utf-8"))
        _update_bytes(digest, str(pseudopotential.format).encode("utf-8"))
        digest.update(struct.pack("<d", float(pseudopotential.valence_charge)))
        local = pseudopotential.local_grid
        if local is None:
            raise ValueError("UPF pseudopotential identity requires a local radial grid")
        if local.integration_weights is None:
            raise ValueError("UPF pseudopotential identity requires radial weights")
        local_quad = _radial_quadrature_digest(local)
        quadrature_digests = {id(local): local_quad}
        digest.update(local_quad)
        _update_f64_array(digest, local.values)
        projectors = pseudopotential.nonlocal_projectors
        digest.update(struct.pack("<Q", len(projectors)))
        for projector in projectors:
            digest.update(struct.pack("<q", int(projector.angular_momentum)))
            _update_f64_array(digest, projector.values)
            projector_grid = projector.radial_grid
            if projector_grid is None:
                digest.update(b"\x00")
            else:
                digest.update(b"\x01")
                grid_key = id(projector_grid)
                grid_digest = quadrature_digests.get(grid_key)
                if grid_digest is None:
                    grid_digest = _radial_quadrature_digest(projector_grid)
                    quadrature_digests[grid_key] = grid_digest
                digest.update(grid_digest)
            has_cutoff = projector.cutoff_radius is not None
            digest.update(b"\x01" if has_cutoff else b"\x00")
            digest.update(
                struct.pack(
                    "<dd",
                    0.0 if not has_cutoff else float(projector.cutoff_radius),
                    float(projector.coupling),
                )
            )
            _update_f64_array(digest, projector.coefficients)
        _update_f64_array(digest, pseudopotential.nonlocal_coupling_matrix)
        metadata = pseudopotential.metadata or {}
        for name in _UPF_METADATA_FIELDS:
            _update_bytes(digest, name.encode("ascii"))
            _update_bytes(digest, repr(metadata.get(name)).encode("utf-8"))
        if core_grid is not None:
            core_key = id(core_grid)
            core_digest = quadrature_digests.get(core_key)
            if core_digest is None:
                core_digest = _radial_quadrature_digest(core_grid)
                quadrature_digests[core_key] = core_digest
            digest.update(core_digest)
            _update_f64_array(digest, core_grid.values)
        return digest.hexdigest()

    if pseudopotential.gth_rloc is None:
        raise ValueError("GTH local radius is missing")
    digest.update(
        b"mlx-atomistic.gth-local-only.v1\0"
        if pseudopotential.gth_local_only
        else b"mlx-atomistic.gth-nonlocal.v1\0"
    )
    digest.update(pseudopotential.element.encode("utf-8"))
    digest.update(str(pseudopotential.format).encode("utf-8"))
    digest.update(
        np.asarray(
            [
                pseudopotential.valence_charge,
                float(pseudopotential.gth_rloc),
                *pseudopotential.gth_coefficients,
            ],
            dtype=np.float64,
        ).tobytes()
    )
    for channel in pseudopotential.gth_channels:
        digest.update(np.asarray([channel.angular_momentum], dtype=np.int64).tobytes())
        digest.update(np.asarray([channel.radius], dtype=np.float64).tobytes())
        digest.update(np.asarray(channel.coupling_matrix, dtype=np.float64).tobytes())
    return digest.hexdigest()
