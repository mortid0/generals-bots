"""Authoritative parameter and inference-cost contract for LG-45.

This module intentionally contains no JAX dependency.  It describes the
stateless local-global family selected for the next campaign and prevents the
implementation, exporter, and native runtime from silently drifting apart.

The count includes every deployed trainable scalar.  Training-only privileged
critic and auxiliary heads are excluded because they are not exported.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LG45Spec:
    """Frozen dimensions for the progressively grown LG model family."""

    board_size: int = 21
    input_planes: int = 57
    # The network sees twelve derived delta planes per player, while the
    # deterministic public carry retains every delta in a complete game.
    history_size: int = 12
    spatial_history_turns: int = 1200
    recent_history_planes: int = 4
    aggregate_history_windows: tuple[tuple[int, int], ...] = (
        (4, 8),
        (8, 16),
        (16, 32),
        (32, 64),
        (64, 128),
        (128, 256),
        (256, 512),
        (512, 1200),
    )

    local_width: int = 192
    local_expansion: int = 384
    local_kernel: int = 5
    local_encoder_blocks: int = 4
    local_decoder_blocks: int = 3

    patch_size: int = 3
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
        if self.board_size % self.patch_size:
            raise ValueError("board_size must be divisible by patch_size")
        if self.model_width % self.attention_heads:
            raise ValueError("model_width must be divisible by attention_heads")
        if (
            self.history_size <= 0
            or self.spatial_history_turns <= 0
            or self.history_window <= 0
            or self.history_features_per_token <= 0
        ):
            raise ValueError("history dimensions must be positive")
        if self.history_window != self.spatial_history_turns:
            raise ValueError("spatial and scoreboard histories must cover one game")
        if self.recent_history_planes < 0:
            raise ValueError("recent history plane count must be nonnegative")
        if (
            self.recent_history_planes + len(self.aggregate_history_windows)
            != self.history_size
        ):
            raise ValueError(
                "recent and aggregate history planes must match history_size"
            )
        expected_start = self.recent_history_planes
        for start, stop in self.aggregate_history_windows:
            if start != expected_start or stop <= start:
                raise ValueError("aggregate history windows must be contiguous")
            expected_start = stop
        if expected_start != self.spatial_history_turns:
            raise ValueError(
                "history planes must partition the complete game horizon"
            )
        if self.global_blocks < 1:
            raise ValueError("global_blocks must be positive")

    @property
    def history_input_width(self) -> int:
        """Grouped scoreboard width: own and opponent values for one metric."""

        return self.history_features_per_token * self.history_window

    @property
    def cells(self) -> int:
        return self.board_size * self.board_size

    @property
    def patch_tokens(self) -> int:
        side = self.board_size // self.patch_size
        return side * side

    @property
    def special_tokens(self) -> int:
        # One policy token, one value token, and belief_tokens scratch tokens.
        return 2 + self.belief_tokens

    @property
    def tokens(self) -> int:
        return self.patch_tokens + self.history_series + self.special_tokens

    @property
    def local_block_parameters(self) -> int:
        # RMSNorm + biased depthwise convolution + bias-free SwiGLU + LayerScale.
        c = self.local_width
        e = self.local_expansion
        return c + c * self.local_kernel**2 + c + 3 * c * e + c

    @property
    def global_block_parameters(self) -> int:
        # Q/K/V/output + SwiGLU + two RMSNorms + two LayerScales.
        d = self.model_width
        f = self.global_ffn
        return 4 * d * d + 3 * d * f + 4 * d

    def parameter_ledger(self, *, global_blocks: int | None = None) -> dict[str, int]:
        """Return exact deployed counts for a chosen progressive depth."""

        blocks = self.global_blocks if global_blocks is None else global_blocks
        if not 1 <= blocks <= self.global_blocks:
            raise ValueError("global_blocks is outside the frozen family")

        c = self.local_width
        d = self.model_width
        ledger = {
            "local_stem": self.input_planes * c * 3 * 3 + c + c,
            "local_encoder": self.local_encoder_blocks * self.local_block_parameters,
            "patch_projection": c * d * self.patch_size**2 + d + d,
            "global_trunk": blocks * self.global_block_parameters,
            "history_encoders": self.history_series
            * (
                self.history_input_width * self.history_hidden
                + self.history_hidden
                + self.history_hidden * d
                + d
                + d
            ),
            "local_fusion": d * c + c * c + c,
            "local_decoder": self.local_decoder_blocks * self.local_block_parameters,
            "edge_head": (
                (2 * c + self.direction_width) * self.edge_hidden
                + self.edge_hidden
                + self.edge_hidden
                + self.edge_hidden * 2
                + 2
            ),
            "build_head": c * self.build_hidden + self.build_hidden + self.build_hidden + 1,
            "type_head": (
                d * self.type_hidden
                + self.type_hidden
                + self.type_hidden * self.action_types
                + self.action_types
            ),
            "value_head": d * self.value_bins + self.value_bins,
            "learned_tokens": self.special_tokens * d,
            "token_type_embeddings": 8 * d,
            "relative_position_bias": 2 * (2 * self.board_size - 1) * self.attention_heads,
            "final_global_norm": d,
            "final_local_norm": c,
            "input_plane_gains": self.input_planes,
        }
        return ledger

    def parameter_count(self, *, global_blocks: int | None = None) -> int:
        return sum(self.parameter_ledger(global_blocks=global_blocks).values())

    def mac_ledger(self, *, global_blocks: int | None = None) -> dict[str, int]:
        """Return dense worst-case multiply-accumulates for one reply.

        Masks may skip a little work in a tuned runtime, but submission
        feasibility must use the full 21x21 board and all directed edges.
        """

        blocks = self.global_blocks if global_blocks is None else global_blocks
        if not 1 <= blocks <= self.global_blocks:
            raise ValueError("global_blocks is outside the frozen family")

        cells = self.cells
        patches = self.patch_tokens
        c = self.local_width
        e = self.local_expansion
        d = self.model_width
        f = self.global_ffn
        n = self.tokens
        return {
            "local_stem": cells * self.input_planes * c * 3 * 3,
            "local_blocks": (
                self.local_encoder_blocks + self.local_decoder_blocks
            )
            * cells
            * (c * self.local_kernel**2 + 3 * c * e),
            "patch_projection": patches * c * d * self.patch_size**2,
            "global_linear": n * blocks * (4 * d * d + 3 * d * f),
            "global_attention": 2 * blocks * n * n * d,
            "history_encoders": self.history_series
            * (
                self.history_input_width * self.history_hidden
                + self.history_hidden * d
            ),
            "local_fusion": patches * d * c + cells * c * c,
            "edge_head": cells
            * 4
            * ((2 * c + self.direction_width) * self.edge_hidden + self.edge_hidden * 2),
            "build_head": cells * (c * self.build_hidden + self.build_hidden),
            "global_heads": d * self.type_hidden + self.type_hidden * self.action_types + d * self.value_bins,
        }

    def mac_count(self, *, global_blocks: int | None = None) -> int:
        return sum(self.mac_ledger(global_blocks=global_blocks).values())

    def history_state_bytes(self) -> int:
        """Exact heap payload of the current int32 public-history contract."""

        return (
            2 * self.spatial_history_turns * self.cells * 4
            + 2 * self.cells * 4
            + 4 * self.history_window * 4
            + self.history_window
        )

    def full_spatial_delta_ring_bytes(self, *, turns: int = 1200) -> int:
        """Bytes for lossless int32 own/enemy army deltas for a whole game."""

        if turns <= 0:
            raise ValueError("turns must be positive")
        return 2 * turns * self.cells * 4

    def raw_public_frame_history_bytes(self, *, turns: int = 1200) -> int:
        """Conservative int32 wire-frame storage, including five scalars/frame."""

        if turns <= 0:
            raise ValueError("turns must be positive")
        return turns * (3 * self.cells + 5) * 4

    def parameter_count_for_history_size(self, history_size: int) -> int:
        """Count when only the exposed own/enemy delta-plane count changes."""

        if history_size <= 0:
            raise ValueError("history_size must be positive")
        extra_planes = 2 * (history_size - self.history_size)
        # Each extra plane adds one learned input gain as well as its stem
        # kernel slice.
        return self.parameter_count() + extra_planes * (
            self.local_width * 3 * 3 + 1
        )

    def mac_count_for_history_size(self, history_size: int) -> int:
        """Worst-case MACs when only the exposed delta-plane count changes."""

        if history_size <= 0:
            raise ValueError("history_size must be positive")
        extra_planes = 2 * (history_size - self.history_size)
        return self.mac_count() + self.cells * extra_planes * self.local_width * 3 * 3

    def full_scoreboard_history_variant(
        self, *, hidden: int = 192, turns: int = 1200
    ) -> tuple[int, int]:
        """Params/MACs for two grouped encoders over both players' metrics.

        This remains useful for auditing alternate widths even though the
        1200/192 variant is the default v2 contract.
        """

        if hidden <= 0 or turns <= 0:
            raise ValueError("hidden and turns must be positive")
        old_params = self.parameter_ledger()["history_encoders"]
        old_macs = self.mac_ledger()["history_encoders"]
        new_params = 2 * (
            2 * turns * hidden
            + hidden
            + hidden * self.model_width
            + self.model_width
            + self.model_width
        )
        new_macs = 2 * (2 * turns * hidden + hidden * self.model_width)
        return (
            self.parameter_count() - old_params + new_params,
            self.mac_count() - old_macs + new_macs,
        )


DEFAULT_SPEC = LG45Spec()

# These assertions are deliberately import-time invariants: changing a field
# requires an explicit ABI/count update rather than an accidental silent drift.
assert DEFAULT_SPEC.parameter_count() == 45_933_583
assert DEFAULT_SPEC.mac_count() == 3_326_498_112
