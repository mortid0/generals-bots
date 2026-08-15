"""Python-only ABI-v3 specification for the LG-45 Cell-Region prototype.

This module is deliberately separate from :mod:`training.lg45.spec`.  It
does not alter the frozen patch-model contract, checkpoint, exporter, or
native runtime.  The counts here describe an experimental JAX actor only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace


CELL_REGION_WEIGHT_ABI_VERSION = 3
CELL_REGION_MODEL_FORMAT = "generals-bots.lg45-cell-region"
SUPPORTED_REGION_COUNTS = (24, 32, 40)
SUPPORTED_POOLING_MODES = ("three_stat", "mean_only")
SUPPORTED_ACTIVE_DEPTHS = (3, 7, 9, 11)


@dataclass(frozen=True)
class CellRegionSpec:
    """Frozen dimensions and exact ledger for one Cell-Region experiment."""

    board_size: int = 21
    input_planes: int = 57

    local_width: int = 192
    local_expansion: int = 384
    local_kernel: int = 5
    local_encoder_blocks: int = 4
    # The patch control has three decoder blocks.  The audited prototype adds
    # three post-unpool blocks, for six total.
    local_decoder_blocks: int = 6

    # K32 is the initial prototype target.  K40 is retained as the
    # higher-token, matched-compute/capacity ablation.
    region_count: int = 32
    pooling_mode: str = "three_stat"
    smoothmax_tau: float = 1.0
    # Cell centroids are divided by three before RoPE so its spatial scale
    # starts in the same range as the control's 7x7 patch-grid coordinates.
    centroid_rope_scale: float = 1.0 / 3.0
    # Relative-bias interpolation deliberately uses raw cell-coordinate
    # deltas, exploiting all 41 entries of the inherited table shape.  This
    # differs semantically from v2 patch offsets, so that table is not copied
    # by the partial-initialization utility.
    relative_bias_centroid_scale: float = 1.0

    model_width: int = 512
    attention_heads: int = 8
    global_blocks: int = 11
    global_ffn: int = 1792

    history_series: int = 2
    history_window: int = 1200
    history_features_per_token: int = 2
    history_hidden: int = 192
    belief_tokens: int = 4

    direction_width: int = 32
    edge_hidden: int = 128
    build_hidden: int = 64
    type_hidden: int = 256
    action_types: int = 3
    value_bins: int = 128

    def __post_init__(self) -> None:
        if self.board_size != 21 or self.input_planes != 57:
            raise ValueError("Cell-Region preserves the 57x21x21 public ABI")
        if self.region_count not in SUPPORTED_REGION_COUNTS:
            raise ValueError(
                f"region_count must be one of {SUPPORTED_REGION_COUNTS}"
            )
        if self.pooling_mode not in SUPPORTED_POOLING_MODES:
            raise ValueError(
                f"pooling_mode must be one of {SUPPORTED_POOLING_MODES}"
            )
        if self.smoothmax_tau <= 0.0:
            raise ValueError("smoothmax_tau must be positive")
        if self.centroid_rope_scale <= 0.0:
            raise ValueError("centroid_rope_scale must be positive")
        if self.relative_bias_centroid_scale <= 0.0:
            raise ValueError("relative_bias_centroid_scale must be positive")
        if self.local_kernel <= 0 or self.local_kernel % 2 != 1:
            raise ValueError("local_kernel must be a positive odd number")
        if self.local_encoder_blocks < 0 or self.local_decoder_blocks < 0:
            raise ValueError("local block counts must be nonnegative")
        if self.model_width % self.attention_heads:
            raise ValueError("model_width must be divisible by attention_heads")
        head_width = self.model_width // self.attention_heads
        if head_width % 4:
            raise ValueError(
                "continuous 2-D RoPE requires head width divisible by four"
            )
        if self.global_blocks != 11:
            raise ValueError("Cell-Region checkpoints contain eleven blocks")
        if (
            self.history_series != 2
            or self.history_window != 1200
            or self.history_features_per_token != 2
        ):
            raise ValueError("Cell-Region preserves the 2x2400 history ABI")
        if self.belief_tokens != 4 or self.special_tokens != 6:
            raise ValueError(
                "Cell-Region requires policy/value plus four belief tokens"
            )
        if self.action_types != 3:
            raise ValueError("Cell-Region requires move/build/pass action types")

    @property
    def cells(self) -> int:
        return self.board_size * self.board_size

    @property
    def history_input_width(self) -> int:
        return self.history_window * self.history_features_per_token

    @property
    def special_tokens(self) -> int:
        return 2 + self.belief_tokens

    @property
    def nonspatial_tokens(self) -> int:
        return self.history_series + self.special_tokens

    @property
    def patch_tokens(self) -> int:
        """Compatibility name used only by the unchanged policy-head helper."""

        return self.region_count

    @property
    def tokens(self) -> int:
        return self.region_count + self.nonspatial_tokens

    @property
    def local_block_parameters(self) -> int:
        c = self.local_width
        e = self.local_expansion
        return c + c * self.local_kernel**2 + c + 3 * c * e + c

    @property
    def global_block_parameters(self) -> int:
        d = self.model_width
        f = self.global_ffn
        return 4 * d * d + 3 * d * f + 4 * d

    def parameter_ledger(
        self, *, global_blocks: int | None = None
    ) -> dict[str, int]:
        """Return every deployed prototype parameter exactly once."""

        blocks = self.global_blocks if global_blocks is None else global_blocks
        if not 1 <= blocks <= self.global_blocks:
            raise ValueError("global_blocks is outside the full tree")
        c = self.local_width
        d = self.model_width
        k = self.region_count
        if self.pooling_mode == "three_stat":
            region_projection = 2 * c * d + 3 * d
        else:
            region_projection = c * d + 2 * d
        return {
            "local_stem": self.input_planes * c * 3 * 3 + c + c,
            "local_encoder": (
                self.local_encoder_blocks * self.local_block_parameters
            ),
            "region_assignment": c * k + k,
            "region_projection": region_projection,
            "global_trunk": blocks * self.global_block_parameters,
            "history_encoders": self.history_series
            * (
                self.history_input_width * self.history_hidden
                + self.history_hidden
                + self.history_hidden * d
                + d
                + d
            ),
            "region_unpool": d * c,
            "local_decoder": (
                self.local_decoder_blocks * self.local_block_parameters
            ),
            "edge_head": (
                (2 * c + self.direction_width) * self.edge_hidden
                + self.edge_hidden
                + self.edge_hidden
                + self.edge_hidden * 2
                + 2
            ),
            "build_head": (
                c * self.build_hidden
                + self.build_hidden
                + self.build_hidden
                + 1
            ),
            "type_head": (
                d * self.type_hidden
                + self.type_hidden
                + self.type_hidden * self.action_types
                + self.action_types
            ),
            "value_head": d * self.value_bins + self.value_bins,
            "learned_tokens": self.special_tokens * d,
            "token_type_embeddings": 8 * d,
            "relative_position_bias": (
                2 * (2 * self.board_size - 1) * self.attention_heads
            ),
            "final_global_norm": d,
            "final_local_norm": c,
            "input_plane_gains": self.input_planes,
        }

    def parameter_count(self, *, global_blocks: int | None = None) -> int:
        return sum(self.parameter_ledger(global_blocks=global_blocks).values())

    def mac_ledger(
        self, *, global_blocks: int | None = None
    ) -> dict[str, int]:
        """Return the control-compatible dense worst-case MAC ledger."""

        blocks = self.global_blocks if global_blocks is None else global_blocks
        if not 1 <= blocks <= self.global_blocks:
            raise ValueError("global_blocks is outside the full tree")
        cells = self.cells
        c = self.local_width
        e = self.local_expansion
        d = self.model_width
        f = self.global_ffn
        k = self.region_count
        n = self.tokens
        region_projection = (
            k * (2 * c * d + d)
            if self.pooling_mode == "three_stat"
            else k * c * d
        )
        return {
            "local_stem": cells * self.input_planes * c * 3 * 3,
            "local_blocks": (
                self.local_encoder_blocks + self.local_decoder_blocks
            )
            * cells
            * (c * self.local_kernel**2 + 3 * c * e),
            "region_assignment": cells * c * k,
            "region_mean_pool": cells * c * k,
            "region_smooth_pool": (
                cells * c * k
                if self.pooling_mode == "three_stat"
                else 0
            ),
            "region_projection": region_projection,
            "global_linear": (
                n * blocks * (4 * d * d + 3 * d * f)
            ),
            "global_attention": 2 * blocks * n * n * d,
            "history_encoders": self.history_series
            * (
                self.history_input_width * self.history_hidden
                + self.history_hidden * d
            ),
            "region_unpool_projection": k * d * c,
            "region_unpool_mix": cells * k * c,
            "edge_head": cells
            * 4
            * (
                (2 * c + self.direction_width) * self.edge_hidden
                + self.edge_hidden * 2
            ),
            "build_head": cells * (
                c * self.build_hidden + self.build_hidden
            ),
            "global_heads": (
                d * self.type_hidden
                + self.type_hidden * self.action_types
                + d * self.value_bins
            ),
        }

    def mac_count(self, *, global_blocks: int | None = None) -> int:
        return sum(self.mac_ledger(global_blocks=global_blocks).values())

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result.update(
            {
                "format": CELL_REGION_MODEL_FORMAT,
                "weight_abi_version": CELL_REGION_WEIGHT_ABI_VERSION,
                "tokens": self.tokens,
                "history_input_width": self.history_input_width,
                "parameter_count": self.parameter_count(),
                "mac_count": self.mac_count(),
            }
        )
        return result

    def with_region_count(self, region_count: int) -> "CellRegionSpec":
        return replace(self, region_count=region_count)

    def with_pooling_mode(self, pooling_mode: str) -> "CellRegionSpec":
        return replace(self, pooling_mode=pooling_mode)


CELL_REGION_DEFAULT_SPEC = CellRegionSpec()
CELL_REGION_K24_SPEC = CellRegionSpec(region_count=24)
CELL_REGION_K32_SPEC = CELL_REGION_DEFAULT_SPEC
CELL_REGION_K40_SPEC = CellRegionSpec(region_count=40)

assert CELL_REGION_K24_SPEC.parameter_count() == 45_893_223
assert CELL_REGION_K24_SPEC.mac_count() == 2_505_906_048
assert CELL_REGION_K32_SPEC.parameter_count() == 45_894_767
assert CELL_REGION_K32_SPEC.mac_count() == 2_851_962_752
assert CELL_REGION_K40_SPEC.parameter_count() == 45_896_311
assert CELL_REGION_K40_SPEC.mac_count() == 3_199_461_248
assert (
    CELL_REGION_K32_SPEC.with_pooling_mode("mean_only").parameter_count()
    == 45_795_951
)
assert (
    CELL_REGION_K32_SPEC.with_pooling_mode("mean_only").mac_count()
    == 2_846_091_136
)
assert (
    CELL_REGION_K40_SPEC.with_pooling_mode("mean_only").parameter_count()
    == 45_797_495
)
assert (
    CELL_REGION_K40_SPEC.with_pooling_mode("mean_only").mac_count()
    == 3_192_121_728
)
