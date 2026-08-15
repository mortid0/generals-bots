"""Exact ABI and cost ledger for the Patch49 adaptive-role ablation.

The frozen LG-45 v2 specification remains authoritative for the complete
base subtree.  This module describes a separate Python-only experiment that
changes only the content of the four belief/scratch token positions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from training.lg45.spec import DEFAULT_SPEC, LG45Spec


ADAPTIVE_ROLE_WEIGHT_ABI_VERSION = 3
ADAPTIVE_ROLE_MODEL_FORMAT = "generals-bots.lg45-adaptive-role"
ADAPTIVE_ROLE_COUNT = 4


@dataclass(frozen=True)
class AdaptiveRoleSpec:
    """Frozen dimensions for the cheap high-resolution role-token probe."""

    base: LG45Spec = field(default_factory=lambda: DEFAULT_SPEC)
    role_tokens: int = ADAPTIVE_ROLE_COUNT
    role_layer_scale_init: float = 0.02
    collapse_mass_fraction: float = 0.02

    def __post_init__(self) -> None:
        if not isinstance(self.base, LG45Spec):
            raise TypeError("base must be an LG45Spec")
        if (
            self.base.board_size != 21
            or self.base.input_planes != 57
            or self.base.patch_size != 3
            or self.base.patch_tokens != 49
            or self.base.tokens != 57
        ):
            raise ValueError(
                "adaptive roles preserve the 57-plane/49-patch/57-token ABI"
            )
        if (
            self.base.history_series != 2
            or self.base.history_input_width != 2400
        ):
            raise ValueError("adaptive roles preserve the 2x2400 history ABI")
        if self.base.global_blocks != 11:
            raise ValueError("adaptive-role trees contain eleven global blocks")
        if (
            self.role_tokens != ADAPTIVE_ROLE_COUNT
            or self.base.belief_tokens != self.role_tokens
            or self.base.special_tokens != self.role_tokens + 2
        ):
            raise ValueError(
                "adaptive roles replace exactly four scratch-token positions"
            )
        if self.role_layer_scale_init != 0.02:
            raise ValueError("random-from-scratch role LayerScale is fixed at 0.02")
        if not 0.0 < self.collapse_mass_fraction < 0.25:
            raise ValueError("collapse_mass_fraction must be in (0, 0.25)")

    @property
    def board_size(self) -> int:
        return self.base.board_size

    @property
    def input_planes(self) -> int:
        return self.base.input_planes

    @property
    def cells(self) -> int:
        return self.base.cells

    @property
    def local_width(self) -> int:
        return self.base.local_width

    @property
    def model_width(self) -> int:
        return self.base.model_width

    @property
    def patch_tokens(self) -> int:
        return self.base.patch_tokens

    @property
    def tokens(self) -> int:
        return self.base.tokens

    @property
    def role_parameter_count(self) -> int:
        c = self.local_width
        d = self.model_width
        r = self.role_tokens
        return c * r + r + d * c + 3 * d

    @property
    def role_mac_count(self) -> int:
        n = self.cells
        c = self.local_width
        d = self.model_width
        r = self.role_tokens
        return 2 * n * c * r + r * c * d

    def parameter_ledger(
        self, *, global_blocks: int | None = None
    ) -> dict[str, int]:
        ledger = dict(self.base.parameter_ledger(global_blocks=global_blocks))
        c = self.local_width
        d = self.model_width
        r = self.role_tokens
        ledger.update(
            {
                "adaptive_role_assignment": c * r + r,
                "adaptive_role_projection": d * c + 3 * d,
            }
        )
        return ledger

    def parameter_count(self, *, global_blocks: int | None = None) -> int:
        return sum(self.parameter_ledger(global_blocks=global_blocks).values())

    def mac_ledger(
        self, *, global_blocks: int | None = None
    ) -> dict[str, int]:
        ledger = dict(self.base.mac_ledger(global_blocks=global_blocks))
        n = self.cells
        c = self.local_width
        d = self.model_width
        r = self.role_tokens
        ledger.update(
            {
                "adaptive_role_assignment": n * c * r,
                "adaptive_role_pool": n * c * r,
                "adaptive_role_projection": r * c * d,
            }
        )
        return ledger

    def mac_count(self, *, global_blocks: int | None = None) -> int:
        return sum(self.mac_ledger(global_blocks=global_blocks).values())

    def to_dict(self) -> dict[str, object]:
        base = asdict(self.base)
        base["aggregate_history_windows"] = [
            list(window) for window in self.base.aggregate_history_windows
        ]
        return {
            "format": ADAPTIVE_ROLE_MODEL_FORMAT,
            "weight_abi_version": ADAPTIVE_ROLE_WEIGHT_ABI_VERSION,
            "base_weight_abi_version": 2,
            "base": base,
            "role_tokens": self.role_tokens,
            "role_layer_scale_init": self.role_layer_scale_init,
            "collapse_mass_fraction": self.collapse_mass_fraction,
            "patch_tokens": self.patch_tokens,
            "tokens": self.tokens,
            "base_parameter_count": self.base.parameter_count(),
            "role_parameter_count": self.role_parameter_count,
            "parameter_count": self.parameter_count(),
            "base_mac_count": self.base.mac_count(),
            "role_mac_count": self.role_mac_count,
            "mac_count": self.mac_count(),
        }


ADAPTIVE_ROLE_DEFAULT_SPEC = AdaptiveRoleSpec()

assert ADAPTIVE_ROLE_DEFAULT_SPEC.role_parameter_count == 100_612
assert ADAPTIVE_ROLE_DEFAULT_SPEC.parameter_count() == 46_034_195
assert ADAPTIVE_ROLE_DEFAULT_SPEC.role_mac_count == 1_070_592
assert ADAPTIVE_ROLE_DEFAULT_SPEC.mac_count() == 3_327_568_704
