"""PET (Point Edge Transformer) interatomic potential for MLX.

This module holds the model settings. Every size and cutoff of a PET model comes from the
settings stored in its checkpoint, so one implementation serves all model sizes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

# Settings that select the equations. Another value needs a different forward pass.
_FIXED_SETTINGS: dict[str, Any] = {
    "normalization": "RMSNorm",
    "activation": "SwiGLU",
    "transformer_type": "PreLN",
    "featurizer_type": "feedforward",
    "cutoff_function": "Bump",
    "adaptive_cutoff_method": "solver",
    "zbl": False,
    "system_conditioning": False,
}
# Settings of features that are switched off. They have no effect.
_INACTIVE_SETTINGS = frozenset({"max_charge", "max_spin_multiplicity"})
_LONG_RANGE_SETTINGS = frozenset(
    {"enable", "use_ewald", "smearing", "kspace_resolution", "interpolation_nodes"}
)


@dataclass(frozen=True)
class PETConfig:
    """Sizes and cutoffs of one PET model.

    No field has a default, so a missing setting is always an error. Lengths are in
    Angstrom.

    Attributes:
        cutoff: Largest neighbor distance.
        cutoff_width: Width of the taper that switches edges off.
        cutoff_width_adaptive: Width of the taper that counts neighbors in the search for
            the cutoff of each atom.
        num_neighbors_adaptive: Neighbor count that the cutoff of each atom aims for.
        d_pet: Width of edge features and attention tokens.
        d_node: Width of node features.
        d_head: Hidden width of the readout heads.
        d_feedforward: Hidden width of the edge feed-forward block.
        num_heads: Number of attention heads.
        num_gnn_layers: Number of message-passing layers.
        num_attention_layers: Number of attention layers in each message-passing layer.
        attention_temperature: Extra divisor of the attention scores.
        atomic_types: Supported atomic numbers in increasing order. The position of an
            element is its row in the embedding tables.
    """

    cutoff: float
    cutoff_width: float
    cutoff_width_adaptive: float
    num_neighbors_adaptive: int
    d_pet: int
    d_node: int
    d_head: int
    d_feedforward: int
    num_heads: int
    num_gnn_layers: int
    num_attention_layers: int
    attention_temperature: float
    atomic_types: tuple[int, ...]

    def __post_init__(self) -> None:
        """Check types, ranges, and the relations between sizes."""

        for field in fields(self):
            value = getattr(self, field.name)
            if field.type == "int":
                valid = isinstance(value, int) and not isinstance(value, bool) and value > 0
            elif field.type == "float":
                valid = isinstance(value, float) and math.isfinite(value) and value > 0
            else:
                continue
            if not valid:
                raise ValueError(f"{field.name} must be a positive {field.type}, got {value!r}")
        if max(self.cutoff_width, self.cutoff_width_adaptive) >= self.cutoff:
            raise ValueError("cutoff widths must be smaller than the cutoff")
        if self.d_pet % self.num_heads:
            raise ValueError("d_pet must be divisible by num_heads")
        if self.d_node == self.d_pet:
            # Upstream then leaves out four modules of each attention layer.
            raise ValueError("d_node equal to d_pet is not supported")
        types = self.atomic_types
        if (
            not isinstance(types, tuple)
            or not types
            or any(not isinstance(z, int) or isinstance(z, bool) for z in types)
            or list(types) != sorted(set(types))
            or types[0] < 1
            or types[-1] > 118
        ):
            raise ValueError("atomic_types must be increasing atomic numbers in [1, 118]")

    @property
    def head_width(self) -> int:
        """Return the width of one attention head."""

        return self.d_pet // self.num_heads

    @property
    def attention_scale(self) -> float:
        """Return the factor that multiplies the attention scores."""

        return 1.0 / (math.sqrt(self.head_width) * self.attention_temperature)

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any], atomic_types: Sequence[int]) -> PETConfig:
        """Build the configuration from the settings stored in a checkpoint.

        Args:
            settings: The ``model_hypers`` mapping of the checkpoint. It must hold exactly
                the known settings.
            atomic_types: Atomic numbers that the checkpoint supports.

        Returns:
            The validated configuration.

        Raises:
            ValueError: If a setting is missing, unknown, out of range, or selects an
                equation that this implementation does not have.
        """

        if not isinstance(settings, Mapping):
            raise ValueError("settings must be a mapping")
        names = {field.name for field in fields(cls)} - {"atomic_types"}
        known = names | _FIXED_SETTINGS.keys() | _INACTIVE_SETTINGS | {"long_range"}
        _require_names("settings", settings, known)
        for name, expected in _FIXED_SETTINGS.items():
            value = settings[name]
            if type(value) is not type(expected) or value != expected:
                raise ValueError(f"setting {name} must be {expected!r}, got {value!r}")
        long_range = settings["long_range"]
        if not isinstance(long_range, Mapping):
            raise ValueError("setting long_range must be a mapping")
        _require_names("long_range settings", long_range, _LONG_RANGE_SETTINGS)
        if long_range["enable"] is not False:
            raise ValueError("long-range electrostatics are not supported")
        return cls(**{name: settings[name] for name in names}, atomic_types=tuple(atomic_types))


def _require_names(label: str, values: Mapping[str, Any], known: frozenset[str] | set[str]) -> None:
    missing, unknown = sorted(known - values.keys()), sorted(map(str, values.keys() - known))
    if missing or unknown:
        raise ValueError(f"{label} do not match: missing {missing}, unknown {unknown}")
