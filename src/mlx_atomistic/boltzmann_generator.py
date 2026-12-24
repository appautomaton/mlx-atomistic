"""Pure-MLX RealNVP Boltzmann generator, training loop, and FP64 reweighting."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map

from mlx_atomistic._boltzmann_reweight import (
    _as_finite_float64,
    _compute_reweight_bundle,
    _contains_bool,
    _freeze_array,
    _validate_float,
    _validate_int,
    _validate_periodic_mask,
)
from mlx_atomistic._metal_precision import linear_fp32

__all__ = [
    "BoltzmannReweightResult",
    "BoltzmannTrainingResult",
    "RealNVPFlow",
    "reweight_boltzmann_samples",
    "train_boltzmann_generator",
]

_LOG_TWO_PI: float = math.log(2.0 * math.pi)
_MAX_SCALE_CLIP: float = 20.0
_PI_F32: float = float(np.float32(math.pi))
_PI_F32_IN: float = float(np.nextafter(np.float32(math.pi), np.float32(0.0)))


def _wrap_pi(angles: mx.array) -> mx.array:
    """Wrap angles onto ``[-pi, pi)`` in float32 with unit derivative everywhere."""
    raw = mx.arctan2(mx.sin(angles), mx.cos(angles))
    wrapped = mx.where(
        raw >= _PI_F32,
        -_PI_F32_IN,
        mx.where(raw < -_PI_F32_IN, -_PI_F32_IN, raw),
    )
    return raw + mx.stop_gradient(wrapped - raw)


class _ExactFP32Linear(nn.Module):
    """Affine layer routed through ``linear_fp32`` so Metal avoids TF32 rounding."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rng: np.random.Generator,
        gain: float = 1.0,
    ) -> None:
        super().__init__()
        std = math.sqrt(2.0 / float(in_features + out_features)) * gain
        weight_np = rng.normal(0.0, std, size=(out_features, in_features)).astype(np.float32)
        self.weight = mx.array(weight_np, dtype=mx.float32)
        self.bias = mx.zeros((out_features,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        x_2d = mx.reshape(x, (-1, x.shape[-1]))
        if x_2d.shape[0] == 1:
            # Exact FP32 broadcast contraction avoids MLX 0.33.0's missing
            # Metal gemv_t_outmask backward kernel when batch size is 1.
            out_2d = mx.sum(x_2d[:, None, :] * self.weight[None, :, :], axis=-1) + self.bias
            return mx.reshape(out_2d, (*x.shape[:-1], self.weight.shape[0]))
        return linear_fp32(x, self.weight) + self.bias


class _RealNVPCouplingLayer(nn.Module):
    """Single RealNVP coupling layer supporting Euclidean and circular coordinates."""

    def __init__(
        self,
        dim: int,
        layer_index: int,
        hidden_dim: int,
        periodic_mask: tuple[bool, ...],
        scale_clip: float,
        rng: np.random.Generator,
    ) -> None:
        super().__init__()
        parity = layer_index % 2
        passive = tuple(d for d in range(dim) if (d % 2) == parity)
        active = tuple(d for d in range(dim) if (d % 2) != parity)
        active_euclid = tuple(d for d in active if not periodic_mask[d])
        active_periodic = tuple(d for d in active if periodic_mask[d])

        self._dim = dim
        self._scale_clip = scale_clip
        self._passive_indices = passive
        self._passive_is_periodic = tuple(periodic_mask[d] for d in passive)
        self._active_euclid_indices = active_euclid
        self._active_periodic_indices = active_periodic
        self._n_active_euclid = len(active_euclid)
        self._n_active_periodic = len(active_periodic)
        self._n_active = len(active)

        self._passive_idx_mx = mx.array(passive, dtype=mx.int32)
        self._active_euclid_idx_mx = (
            mx.array(active_euclid, dtype=mx.int32) if active_euclid else None
        )
        self._active_periodic_idx_mx = (
            mx.array(active_periodic, dtype=mx.int32) if active_periodic else None
        )

        combined_order = list(passive) + list(active_euclid) + list(active_periodic)
        inv_order = [0] * dim
        for pos, orig_dim in enumerate(combined_order):
            inv_order[orig_dim] = pos
        self._inv_order_mx = mx.array(inv_order, dtype=mx.int32)

        in_dim = sum(2 if is_p else 1 for is_p in self._passive_is_periodic)
        out_dim = self._n_active + self._n_active_euclid

        self.fc1 = _ExactFP32Linear(in_dim, hidden_dim, rng=rng, gain=1.0)
        self.fc2 = _ExactFP32Linear(hidden_dim, hidden_dim, rng=rng, gain=1.0)
        self.fc3 = _ExactFP32Linear(hidden_dim, out_dim, rng=rng, gain=0.05)

    def _conditioner_params(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """Compute translations and clamped log-scales from passive coordinates."""
        features: list[mx.array] = []
        for idx, is_periodic in zip(
            self._passive_indices, self._passive_is_periodic, strict=True
        ):
            col = x[:, idx : idx + 1]
            if is_periodic:
                features.append(mx.cos(col))
                features.append(mx.sin(col))
            else:
                features.append(col)
        cond_in = mx.concatenate(features, axis=-1)
        h = mx.tanh(self.fc1(cond_in))
        h = mx.tanh(self.fc2(h))
        raw = self.fc3(h)
        trans = raw[:, : self._n_active]
        if self._n_active_euclid > 0:
            scale = self._scale_clip * mx.tanh(raw[:, self._n_active :])
        else:
            scale = mx.zeros((x.shape[0], 0), dtype=mx.float32)
        return scale, trans

    def forward_and_log_det(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """Apply forward coupling ``x -> z`` and return ``(z, log|det dz/dx|)``."""
        scale, trans = self._conditioner_params(x)
        parts: list[mx.array] = [mx.take(x, self._passive_idx_mx, axis=-1)]
        log_det = mx.zeros((x.shape[0],), dtype=mx.float32)

        if self._active_euclid_idx_mx is not None:
            x_ae = mx.take(x, self._active_euclid_idx_mx, axis=-1)
            t_ae = trans[:, : self._n_active_euclid]
            z_ae = x_ae * mx.exp(scale) + t_ae
            parts.append(z_ae)
            log_det = log_det + mx.sum(scale, axis=-1)

        if self._active_periodic_idx_mx is not None:
            x_ap = mx.take(x, self._active_periodic_idx_mx, axis=-1)
            t_ap = trans[:, self._n_active_euclid :]
            z_ap = _wrap_pi(x_ap + t_ap)
            parts.append(z_ap)

        z = mx.take(mx.concatenate(parts, axis=-1), self._inv_order_mx, axis=-1)
        return z, log_det

    def inverse_and_log_det(self, z: mx.array) -> tuple[mx.array, mx.array]:
        """Apply inverse coupling ``z -> x`` and return ``(x, log|det dx/dz|)``."""
        scale, trans = self._conditioner_params(z)
        parts: list[mx.array] = [mx.take(z, self._passive_idx_mx, axis=-1)]
        log_det_inv = mx.zeros((z.shape[0],), dtype=mx.float32)

        if self._active_euclid_idx_mx is not None:
            z_ae = mx.take(z, self._active_euclid_idx_mx, axis=-1)
            t_ae = trans[:, : self._n_active_euclid]
            x_ae = (z_ae - t_ae) * mx.exp(-scale)
            parts.append(x_ae)
            log_det_inv = log_det_inv - mx.sum(scale, axis=-1)

        if self._active_periodic_idx_mx is not None:
            z_ap = mx.take(z, self._active_periodic_idx_mx, axis=-1)
            t_ap = trans[:, self._n_active_euclid :]
            x_ap = _wrap_pi(z_ap - t_ap)
            parts.append(x_ap)

        x = mx.take(mx.concatenate(parts, axis=-1), self._inv_order_mx, axis=-1)
        return x, log_det_inv


class RealNVPFlow(nn.Module):
    """Pure-MLX RealNVP normalizing flow on Euclidean and circular torus spaces.

    Alternating checkerboard coupling layers transform Euclidean dimensions with
    clamped affine maps and periodic dimensions with volume-preserving circular
    shifts on ``[-pi, pi)``. Periodic passive coordinates enter each conditioner
    through ``(cos, sin)`` features so the learned density is smooth and
    ``2 * pi``-periodic across ``+-pi``.

    Args:
        dim: Coordinate dimension (must be ``>= 2``).
        n_layers: Number of alternating RealNVP coupling layers (must be ``>= 1``).
        hidden_dim: Hidden width of each two-hidden-layer conditioner MLP.
        periodic_mask: Optional length-``dim`` sequence of booleans marking
            periodic coordinates on ``[-pi, pi)``. Defaults to all Euclidean.
        scale_clip: Positive maximum magnitude of Euclidean log-scale outputs
            enforced via ``scale_clip * tanh(...)`` (must be in ``(0, 20]``).
        seed: Deterministic NumPy seed for conditioner weight initialization.
    """

    def __init__(
        self,
        dim: int,
        *,
        n_layers: int = 8,
        hidden_dim: int = 128,
        periodic_mask: Sequence[bool] | None = None,
        scale_clip: float = 2.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self._dim = _validate_int(dim, "dim", min_value=2)
        self._n_layers = _validate_int(n_layers, "n_layers", min_value=1)
        self._hidden_dim = _validate_int(hidden_dim, "hidden_dim", min_value=1)
        self._periodic_mask = _validate_periodic_mask(periodic_mask, self._dim)
        self._scale_clip = _validate_float(
            scale_clip,
            "scale_clip",
            min_value=0.0,
            strict_min=True,
            max_value=_MAX_SCALE_CLIP,
        )
        seed_int = _validate_int(seed, "seed")

        self._euclid_indices = tuple(
            d for d, is_p in enumerate(self._periodic_mask) if not is_p
        )
        self._periodic_indices = tuple(
            d for d, is_p in enumerate(self._periodic_mask) if is_p
        )
        self._euclid_idx_mx = (
            mx.array(self._euclid_indices, dtype=mx.int32) if self._euclid_indices else None
        )
        self._periodic_idx_mx = (
            mx.array(self._periodic_indices, dtype=mx.int32) if self._periodic_indices else None
        )
        self._periodic_mask_mx = mx.array(self._periodic_mask, dtype=mx.bool_)
        self._has_periodic = len(self._periodic_indices) > 0

        rng = np.random.default_rng(seed_int)
        self.layers = [
            _RealNVPCouplingLayer(
                self._dim,
                layer_idx,
                self._hidden_dim,
                self._periodic_mask,
                self._scale_clip,
                rng,
            )
            for layer_idx in range(self._n_layers)
        ]

    @property
    def dim(self) -> int:
        """Coordinate dimension of the flow."""
        return self._dim

    @property
    def n_layers(self) -> int:
        """Number of alternating coupling layers."""
        return self._n_layers

    @property
    def hidden_dim(self) -> int:
        """Hidden width of each conditioner MLP."""
        return self._hidden_dim

    @property
    def periodic_mask(self) -> tuple[bool, ...]:
        """Tuple marking which coordinates are periodic on ``[-pi, pi)``."""
        return self._periodic_mask

    @property
    def scale_clip(self) -> float:
        """Maximum Euclidean log-scale magnitude per coupling layer."""
        return self._scale_clip

    def _prepare_batch(self, value: mx.array, name: str) -> tuple[mx.array, bool]:
        """Validate shape ``(dim,)`` or ``(B, dim)`` and promote to float32 2D."""
        if _contains_bool(value):
            raise ValueError(f"{name} must contain real numbers, not booleans.")
        arr = value if isinstance(value, mx.array) else mx.array(np.asarray(value))
        arr = arr.astype(mx.float32)
        if arr.ndim == 1:
            if arr.shape[0] != self._dim:
                raise ValueError(f"{name} last dimension must be {self._dim}, got {arr.shape[0]}.")
            return arr[None, :], True
        if arr.ndim == 2:
            if arr.shape[1] != self._dim:
                raise ValueError(f"{name} last dimension must be {self._dim}, got {arr.shape[1]}.")
            return arr, False
        raise ValueError(f"{name} must have shape (dim,) or (B, dim), got {arr.shape}.")

    def _wrap_periodic_coords(self, x: mx.array) -> mx.array:
        """Wrap periodic coordinates onto ``[-pi, pi]`` while leaving Euclidean dims exact."""
        if not self._has_periodic:
            return x
        return mx.where(self._periodic_mask_mx[None, :], _wrap_pi(x), x)

    def base_log_prob(self, z: mx.array) -> mx.array:
        """Evaluate the base density log-probability ``log p_0(z)``.

        Euclidean coordinates follow a standard normal ``N(0, 1)`` and periodic
        coordinates follow ``Uniform(-pi, pi)``.

        Args:
            z: Latent coordinates of shape ``(dim,)`` or ``(B, dim)``.

        Returns:
            Base log-density of shape ``()`` for 1D input or ``(B,)`` for 2D input.
        """
        z_2d, squeezed = self._prepare_batch(z, "z")
        batch_size = z_2d.shape[0]
        total = mx.zeros((batch_size,), dtype=mx.float32)
        if self._euclid_idx_mx is not None:
            z_e = mx.take(z_2d, self._euclid_idx_mx, axis=-1)
            total = total + mx.sum(-0.5 * (z_e * z_e + _LOG_TWO_PI), axis=-1)
        if self._periodic_indices:
            total = total - float(len(self._periodic_indices) * _LOG_TWO_PI)
        return total[0] if squeezed else total

    def forward_and_log_det(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """Map data coordinates ``x`` to latent ``z`` and return ``log|det dz/dx|``.

        Args:
            x: Data coordinates of shape ``(dim,)`` or ``(B, dim)``.

        Returns:
            Tuple ``(z, log_det)`` where ``z`` matches ``x.shape`` and
            ``log_det`` has shape ``()`` or ``(B,)``.
        """
        h, squeezed = self._prepare_batch(x, "x")
        total_log_det = mx.zeros((h.shape[0],), dtype=mx.float32)
        for layer in self.layers:
            h, layer_ld = layer.forward_and_log_det(h)
            total_log_det = total_log_det + layer_ld
        h = self._wrap_periodic_coords(h)
        if squeezed:
            return h[0], total_log_det[0]
        return h, total_log_det

    def inverse_and_log_det(self, z: mx.array) -> tuple[mx.array, mx.array]:
        """Map latent ``z`` to data coordinates ``x`` and return ``log|det dx/dz|``.

        Args:
            z: Latent coordinates of shape ``(dim,)`` or ``(B, dim)``.

        Returns:
            Tuple ``(x, log_det_inv)`` where ``x`` matches ``z.shape`` and
            ``log_det_inv = log|det dx/dz| = -log|det dz/dx|``.
        """
        h, squeezed = self._prepare_batch(z, "z")
        total_log_det_inv = mx.zeros((h.shape[0],), dtype=mx.float32)
        for layer in reversed(self.layers):
            h, layer_ld_inv = layer.inverse_and_log_det(h)
            total_log_det_inv = total_log_det_inv + layer_ld_inv
        h = self._wrap_periodic_coords(h)
        if squeezed:
            return h[0], total_log_det_inv[0]
        return h, total_log_det_inv

    def log_prob(self, x: mx.array) -> mx.array:
        """Evaluate exact flow log-density ``log q(x)``.

        Args:
            x: Data coordinates of shape ``(dim,)`` or ``(B, dim)``.

        Returns:
            Exact model log-density of shape ``()`` or ``(B,)``.
        """
        z, log_det = self.forward_and_log_det(x)
        return self.base_log_prob(z) + log_det

    def _sample_base_np(self, n_samples: int, rng: np.random.Generator) -> mx.array:
        """Draw deterministic base-distribution samples from a NumPy generator."""
        z_np = np.empty((n_samples, self._dim), dtype=np.float32)
        if self._euclid_indices:
            z_np[:, list(self._euclid_indices)] = rng.standard_normal(
                (n_samples, len(self._euclid_indices)), dtype=np.float32
            )
        if self._periodic_indices:
            z_np[:, list(self._periodic_indices)] = rng.uniform(
                -_PI_F32_IN,
                _PI_F32_IN,
                size=(n_samples, len(self._periodic_indices)),
            ).astype(np.float32)
        return mx.array(z_np, dtype=mx.float32)

    def sample_with_log_prob(
        self,
        n_samples: int,
        seed: int = 0,
    ) -> tuple[mx.array, mx.array]:
        """Draw independent samples from ``q(x)`` together with their exact log-densities.

        Args:
            n_samples: Number of samples to generate (must be ``>= 1``).
            seed: Deterministic NumPy seed for base latent draws.

        Returns:
            Tuple ``(samples, log_q)`` with shapes ``(n_samples, dim)`` and
            ``(n_samples,)`` satisfying ``log_q == self.log_prob(samples)``.
        """
        n_valid = _validate_int(n_samples, "n_samples", min_value=1)
        seed_valid = _validate_int(seed, "seed")
        rng = np.random.default_rng(seed_valid)
        z = self._sample_base_np(n_valid, rng)
        x, log_det_inv = self.inverse_and_log_det(z)
        log_q = self.base_log_prob(z) - log_det_inv
        return x, log_q

    def __call__(self, x: mx.array) -> mx.array:
        """Evaluate ``self.log_prob(x)``."""
        return self.log_prob(x)


@dataclass(frozen=True)
class BoltzmannTrainingResult:
    """Per-epoch training diagnostics from ``train_boltzmann_generator``.

    Args:
        loss_history: Read-only float64 total objective history, shape ``(epochs,)``.
        mle_loss_history: Read-only float64 forward-KL (MLE) loss history,
            shape ``(epochs,)``.
        kl_loss_history: Read-only float64 reverse-KL loss history, shape
            ``(epochs,)``.
        epochs: Total number of training epochs executed.
        final_loss: Final epoch mean total loss.
    """

    loss_history: np.ndarray
    mle_loss_history: np.ndarray
    kl_loss_history: np.ndarray
    epochs: int
    final_loss: float

    def __post_init__(self) -> None:
        for name in ("loss_history", "mle_loss_history", "kl_loss_history"):
            object.__setattr__(self, name, _freeze_array(getattr(self, name), dtype=np.float64))
        object.__setattr__(self, "epochs", int(self.epochs))
        object.__setattr__(self, "final_loss", float(self.final_loss))


@dataclass(frozen=True)
class BoltzmannReweightResult:
    """FP64 importance reweighting diagnostics and 1D/2D free-energy surfaces.

    Bootstrap uncertainties are computed by resampling ``(samples, log_weights)``
    with replacement and shifting each replicate to the full-sample minimum
    free-energy reference bin when occupied (falling back to the replicate
    minimum otherwise), returning the ``ddof=1`` standard deviation across
    valid replicates. Empty bins are strictly ``NaN`` and the reference bin
    uncertainty is ``0.0``.

    Args:
        log_weights: Read-only normalized float64 log importance weights of
            shape ``(N,)`` satisfying ``logsumexp(log_weights) == 0.0``.
        weights: Read-only normalized float64 importance weights of shape
            ``(N,)`` summing to ``1.0``.
        ess: Kish effective sample size ``1 / sum(w ** 2)``.
        ess_fraction: Normalized effective sample size ``ess / N``.
        edges: Tuple of read-only float64 bin edge arrays (length 1 or 2).
        centers: Tuple of read-only float64 bin center arrays (length 1 or 2).
        reweighted_free_energy: Read-only float64 reweighted free energy shifted
            so its minimum occupied bin is ``0.0`` and empty bins are ``NaN``.
        unweighted_free_energy: Read-only float64 unweighted free energy shifted
            so its minimum occupied bin is ``0.0`` and empty bins are ``NaN``.
        reweighted_uncertainty: Read-only float64 bootstrap 1-sigma standard
            errors of ``reweighted_free_energy`` (empty bins ``NaN``).
        unweighted_uncertainty: Read-only float64 bootstrap 1-sigma standard
            errors of ``unweighted_free_energy`` (empty bins ``NaN``).
        counts: Read-only int64 raw sample counts per histogram bin.
        kbt: Thermal energy ``k_B * T`` used to compute free energies.
    """

    log_weights: np.ndarray
    weights: np.ndarray
    ess: float
    ess_fraction: float
    edges: tuple[np.ndarray, ...]
    centers: tuple[np.ndarray, ...]
    reweighted_free_energy: np.ndarray
    unweighted_free_energy: np.ndarray
    reweighted_uncertainty: np.ndarray
    unweighted_uncertainty: np.ndarray
    counts: np.ndarray
    kbt: float

    def __post_init__(self) -> None:
        float_fields = (
            "log_weights",
            "weights",
            "reweighted_free_energy",
            "unweighted_free_energy",
            "reweighted_uncertainty",
            "unweighted_uncertainty",
        )
        for name in float_fields:
            object.__setattr__(self, name, _freeze_array(getattr(self, name), dtype=np.float64))
        object.__setattr__(
            self, "edges", tuple(_freeze_array(edge, dtype=np.float64) for edge in self.edges)
        )
        object.__setattr__(
            self,
            "centers",
            tuple(_freeze_array(center, dtype=np.float64) for center in self.centers),
        )
        object.__setattr__(self, "counts", _freeze_array(self.counts, dtype=np.int64))
        object.__setattr__(self, "ess", float(self.ess))
        object.__setattr__(self, "ess_fraction", float(self.ess_fraction))
        object.__setattr__(self, "kbt", float(self.kbt))


def _clip_and_validate_grads(
    grads: dict,
    max_norm: float | None,
) -> tuple[dict, bool]:
    """Verify every gradient leaf is finite and optionally clip global L2 norm."""
    leaves = [leaf for _, leaf in tree_flatten(grads)]
    if not leaves:
        return grads, True
    max_abs = mx.array(0.0, dtype=mx.float32)
    all_finite = mx.array(True, dtype=mx.bool_)
    for leaf in leaves:
        leaf_f32 = leaf.astype(mx.float32)
        all_finite = mx.logical_and(all_finite, mx.all(mx.isfinite(leaf_f32)))
        max_abs = mx.maximum(max_abs, mx.max(mx.abs(leaf_f32)))
    mx.eval(all_finite, max_abs)
    max_abs_val = float(max_abs.item())
    if not bool(all_finite.item()) or not math.isfinite(max_abs_val):
        return grads, False
    if max_norm is not None and max_abs_val > 0.0:
        total_elements = sum(int(leaf.size) for leaf in leaves)
        if max_abs_val * math.sqrt(float(max(total_elements, 1))) <= max_norm:
            return grads, True
        scale_mx = mx.array(max_abs_val, dtype=mx.float32)
        sq_scaled = mx.array(0.0, dtype=mx.float32)
        for leaf in leaves:
            scaled_leaf = leaf.astype(mx.float32) / scale_mx
            sq_scaled = sq_scaled + mx.sum(scaled_leaf * scaled_leaf)
        mx.eval(sq_scaled)
        norm_scaled = math.sqrt(max(float(sq_scaled.item()), 0.0))
        total_norm = max_abs_val * norm_scaled
        if not math.isfinite(total_norm) or norm_scaled <= 0.0:
            return grads, False
        if total_norm > max_norm:
            factor = max_norm / total_norm
            if factor < 1.0e-35:
                # Divide by max_abs first so extreme finite gradients (e.g. 3e38)
                # never underflow the scalar multiplier into float32 subnormals.
                post_scale = mx.array(max_norm / norm_scaled, dtype=mx.float32)
                grads = tree_map(
                    lambda leaf: (leaf.astype(mx.float32) / scale_mx) * post_scale,
                    grads,
                )
            else:
                scale = mx.array(factor, dtype=mx.float32)
                grads = tree_map(lambda leaf: leaf * scale, grads)
    return grads, True


def train_boltzmann_generator(
    flow: RealNVPFlow,
    *,
    data_samples: mx.array | np.ndarray | None = None,
    energy_fn: Callable[[mx.array], mx.array] | None = None,
    kbt: float = 1.0,
    kl_weight: float = 0.0,
    mle_weight: float = 1.0,
    max_energy_clip: float = 1e4,
    lr: float = 1e-3,
    epochs: int = 200,
    batch_size: int = 128,
    n_kl_samples: int | None = None,
    grad_clip_norm: float | None = 10.0,
    seed: int = 0,
) -> BoltzmannTrainingResult:
    """Train a ``RealNVPFlow`` by forward-KL (MLE), reverse-KL, or mixed objectives.

    Forward-KL maximizes ``E_data[log q(x)]``. Reverse-KL minimizes
    ``E_{z ~ p_0}[clip(U(g(z)) / kbt) + log q(g(z))]`` through the
    reparameterization trick with reduced-energy clipping and non-finite
    gradient guards.

    Args:
        flow: ``RealNVPFlow`` instance updated in place during training.
        data_samples: Training coordinates of shape ``(N, flow.dim)``. Required
            whenever ``mle_weight > 0``.
        energy_fn: Differentiable potential energy function mapping MLX
            coordinates of shape ``(B, flow.dim)`` to energies of shape ``(B,)``.
            Required whenever ``kl_weight > 0``.
        kbt: Positive thermal energy ``k_B * T`` scaling ``energy_fn``.
        kl_weight: Non-negative weight on the reverse-KL objective.
        mle_weight: Non-negative weight on the forward-KL (MLE) objective.
        max_energy_clip: Positive clip magnitude applied to ``U(x) / kbt``
            during reverse-KL updates.
        lr: Positive Adam learning rate.
        epochs: Number of training epochs (must be ``>= 1``).
        batch_size: Minibatch size for forward-KL epochs (and default latent
            sample count for reverse-KL when ``n_kl_samples`` is ``None``).
        n_kl_samples: Optional latent batch size per reverse-KL step. Defaults
            to ``batch_size``.
        grad_clip_norm: Optional positive global L2 gradient clip threshold.
            Pass ``None`` to disable norm clipping.
        seed: Deterministic NumPy seed for minibatch shuffling and latent draws.

    Returns:
        ``BoltzmannTrainingResult`` with per-epoch total, MLE, and KL losses.

    Raises:
        ValueError: If arguments, array shapes, or objective requirements are invalid.
    """
    if not isinstance(flow, RealNVPFlow):
        raise ValueError(f"flow must be a RealNVPFlow instance, got {type(flow).__name__}.")
    kbt_val = _validate_float(kbt, "kbt", min_value=0.0, strict_min=True)
    kl_w = _validate_float(kl_weight, "kl_weight", min_value=0.0, strict_min=False)
    mle_w = _validate_float(mle_weight, "mle_weight", min_value=0.0, strict_min=False)
    if kl_w + mle_w <= 0.0:
        raise ValueError("At least one of mle_weight or kl_weight must be positive.")
    clip_val = _validate_float(max_energy_clip, "max_energy_clip", min_value=0.0, strict_min=True)
    lr_val = _validate_float(lr, "lr", min_value=0.0, strict_min=True)
    n_epochs = _validate_int(epochs, "epochs", min_value=1)
    bs = _validate_int(batch_size, "batch_size", min_value=1)
    kl_batch = (
        bs
        if n_kl_samples is None
        else _validate_int(n_kl_samples, "n_kl_samples", min_value=1)
    )
    clip_norm = (
        None
        if grad_clip_norm is None
        else _validate_float(grad_clip_norm, "grad_clip_norm", min_value=0.0, strict_min=True)
    )
    seed_val = _validate_int(seed, "seed")

    data_np: np.ndarray | None = None
    if mle_w > 0.0:
        if data_samples is None:
            raise ValueError("data_samples is required when mle_weight > 0.")
        data_f64 = _as_finite_float64(data_samples, "data_samples")
        if data_f64.ndim != 2 or data_f64.shape[0] < 1 or data_f64.shape[1] != flow.dim:
            raise ValueError(
                f"data_samples must have shape (N, {flow.dim}) with N >= 1, got {data_f64.shape}."
            )
        data_np = data_f64.astype(np.float32)

    if kl_w > 0.0 and not callable(energy_fn):
        raise ValueError("energy_fn must be callable when kl_weight > 0.")

    optimizer = optim.Adam(learning_rate=lr_val)
    rng = np.random.default_rng(seed_val)
    inv_kbt = 1.0 / kbt_val

    def _loss_fn(
        model: RealNVPFlow,
        x_batch: mx.array | None,
        z_batch: mx.array | None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        mle_loss = mx.array(0.0, dtype=mx.float32)
        kl_loss = mx.array(0.0, dtype=mx.float32)
        if mle_w > 0.0:
            assert x_batch is not None
            mle_loss = -mx.mean(model.log_prob(x_batch))
        if kl_w > 0.0:
            assert z_batch is not None and energy_fn is not None
            x_gen, log_det_inv = model.inverse_and_log_det(z_batch)
            log_q = model.base_log_prob(z_batch) - log_det_inv
            energies = energy_fn(x_gen)
            if _contains_bool(energies):
                raise ValueError("energy_fn must return real numeric energies, not booleans.")
            if not isinstance(energies, mx.array):
                energies = mx.array(np.asarray(energies), dtype=mx.float32)
            energies = energies.astype(mx.float32)
            if energies.ndim == 2 and energies.shape[1] == 1:
                energies = energies[:, 0]
            if energies.ndim != 1 or energies.shape[0] != z_batch.shape[0]:
                raise ValueError(
                    f"energy_fn must return shape ({z_batch.shape[0]},), got {energies.shape}."
                )
            reduced_u = mx.clip(energies * inv_kbt, -clip_val, clip_val)
            kl_loss = mx.mean(reduced_u + log_q)
        total = mle_w * mle_loss + kl_w * kl_loss
        return total, (mle_loss, kl_loss)

    value_and_grad = nn.value_and_grad(flow, _loss_fn)

    loss_history = np.empty((n_epochs,), dtype=np.float64)
    mle_history = np.empty((n_epochs,), dtype=np.float64)
    kl_history = np.empty((n_epochs,), dtype=np.float64)

    for epoch in range(n_epochs):
        epoch_losses: list[float] = []
        epoch_mles: list[float] = []
        epoch_kls: list[float] = []

        if data_np is not None:
            n_data = data_np.shape[0]
            perm = rng.permutation(n_data)
            step_slices = [
                perm[start : min(start + bs, n_data)]
                for start in range(0, n_data, bs)
            ]
        else:
            step_slices = [None]

        for batch_indices in step_slices:
            x_batch = (
                mx.array(data_np[batch_indices], dtype=mx.float32)
                if data_np is not None and batch_indices is not None
                else None
            )
            z_batch = flow._sample_base_np(kl_batch, rng) if kl_w > 0.0 else None

            (total_loss, (mle_loss, kl_loss)), grads = value_and_grad(flow, x_batch, z_batch)
            mx.eval(total_loss, mle_loss, kl_loss)
            total_val = float(total_loss.item())
            mle_val = float(mle_loss.item())
            kl_val = float(kl_loss.item())

            if math.isfinite(total_val):
                clipped_grads, grads_ok = _clip_and_validate_grads(grads, clip_norm)
                if grads_ok:
                    optimizer.update(flow, clipped_grads)
                    mx.eval(flow.parameters(), optimizer.state)

            epoch_losses.append(total_val)
            epoch_mles.append(mle_val)
            epoch_kls.append(kl_val)

        loss_history[epoch] = float(np.mean(epoch_losses))
        mle_history[epoch] = float(np.mean(epoch_mles))
        kl_history[epoch] = float(np.mean(epoch_kls))

    return BoltzmannTrainingResult(
        loss_history=loss_history,
        mle_loss_history=mle_history,
        kl_loss_history=kl_history,
        epochs=n_epochs,
        final_loss=float(loss_history[-1]),
    )


def reweight_boltzmann_samples(
    samples: np.ndarray | mx.array,
    log_q: np.ndarray | mx.array,
    potential_energies: np.ndarray | mx.array,
    *,
    kbt: float = 1.0,
    bins: int | tuple[int, int] = 40,
    ranges: tuple[float, float] | tuple[tuple[float, float], tuple[float, float]] | None = None,
    n_bootstrap: int = 200,
    seed: int = 0,
) -> BoltzmannReweightResult:
    """Reweight generator samples to the exact Boltzmann distribution in FP64.

    Computes normalized importance weights
    ``log w_i = -U(x_i) / kbt - log q(x_i) - logsumexp(...)``, Kish effective
    sample size, 1D or 2D reweighted and unweighted free-energy profiles shifted
    to zero minimum, and seeded bootstrap 1-sigma uncertainties.

    Args:
        samples: Sampled coordinates with shape ``(N,)``, ``(N, 1)``, or
            ``(N, 2)``.
        log_q: Exact model log-densities ``log q(x_i)`` with shape ``(N,)``.
        potential_energies: Target potential energies ``U(x_i)`` with shape
            ``(N,)`` in the same energy units as ``kbt``.
        kbt: Positive thermal energy ``k_B * T``.
        bins: Positive integer bin count (applied to both axes in 2D) or
            ``(nx, ny)`` tuple for 2D coordinates.
        ranges: Optional histogram bounds ``(low, high)`` in 1D or
            ``((low_x, high_x), (low_y, high_y))`` in 2D. Defaults to sample
            minima and maxima.
        n_bootstrap: Number of bootstrap replicates for 1-sigma uncertainty
            estimation (must be ``>= 2``).
        seed: Deterministic NumPy seed for bootstrap resampling.

    Returns:
        ``BoltzmannReweightResult`` with read-only FP64 arrays and diagnostics.

    Raises:
        ValueError: If inputs have invalid shapes, types, bounds, or non-finite
            values.
    """
    bundle = _compute_reweight_bundle(
        samples,
        log_q,
        potential_energies,
        kbt=kbt,
        bins=bins,
        ranges=ranges,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    return BoltzmannReweightResult(**bundle)  # type: ignore[arg-type]
