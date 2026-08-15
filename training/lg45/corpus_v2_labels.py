"""Versioned public tags and privileged targets for the LG-45 plan-v2 corpus.

This module is deliberately NumPy-only.  It is safe to import in spawned CPU
workers after the accelerator producer has initialized JAX/CUDA.  Public labels
consume only the public wire/action stream, public grid dimensions, and a typed
public carry.  Privileged labels are a separate API and require simulator truth.

The ABI is streaming.  A shard may be labeled identically to an uninterrupted
episode when the preceding :class:`PublicTagCarry` and one authenticated next
public frame are supplied.  Capture horizons similarly require up to 31 future
step outcomes.  A production publisher must fail closed when a validity mask is
false; silently treating an unavailable future as a negative label is forbidden.

``latest_recoverable_tick`` is intentionally not inferred from route-distance
heuristics.  It accepts certificates from a separately versioned bounded
counterfactual continuation oracle.  This keeps useful exact route metrics in
this module without allowing them to masquerade as counterfactual search.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import heapq
import re
from typing import Any, Mapping

import numpy as np


LABEL_ABI_VERSION = 2
SCHEMA_PROFILE = "lg45-plan-v2-labels-v2"
SCHEMA_FORMAT = "lg45-plan-v2-label-schema"
PUBLIC_CARRY_PREFIX = "v2_public_tag_carry_v2_"
DEATHTOUCH_TURN = 800
EPISODE_HORIZON = 1200
CAPTURE_HORIZONS = (4, 8, 16, 32)
BANKING_WINDOW = 8
BANKING_MIN_ARMY_GAIN = 4
ACTIONABLE_CONTACT_MIN_ARMY = 2

TYPE_FOG = 0
TYPE_PLAIN = 1
TYPE_MOUNTAIN = 2
TYPE_CASTLE = 3
TYPE_GENERAL = 4
TYPE_STRUCTURE_IN_FOG = 5
OWNER_NEUTRAL = 0
OWNER_ME = 1
OWNER_OPP = 2

KIND_MOVE = 0
KIND_PASS = 1
KIND_BUILD = 2
DIRS = np.asarray(((-1, 0), (1, 0), (0, -1), (0, 1)), dtype=np.int16)

OWNER_CLASS_NEUTRAL = 0
OWNER_CLASS_ME = 1
OWNER_CLASS_OPP = 2
OWNER_CLASS_FOG = 3
OWNER_CLASS_MOUNTAIN = 4
OWNER_CLASS_OUTSIDE = 5

DISTANCE_UNREACHABLE = np.uint16(65535)
DISCOVERY_UNKNOWN = np.uint16(65535)
ARRIVAL_UNKNOWN = np.int16(32767)
RECOVERABLE_UNKNOWN = np.uint16(65535)


PUBLIC_LABEL_DTYPES: Mapping[str, np.dtype[Any]] = {
    "territory_contact": np.dtype(np.uint8),
    "first_contact": np.dtype(np.uint8),
    "recontact": np.dtype(np.uint8),
    "phase": np.dtype(np.uint8),
    "deathtouch": np.dtype(np.uint8),
    "hard_draw": np.dtype(np.uint8),
    "security_opponent_banking_signal": np.dtype(np.uint8),
    "security_first_visible_approach": np.dtype(np.uint8),
    "security_min_visible_threat_distance": np.dtype(np.uint16),
    "security_effective_visible_attack_margin": np.dtype(np.int32),
    "security_returnable_friendly_mass": np.dtype(np.int32),
    "security_redirects_reserve_home": np.dtype(np.uint8),
    "conversion_same_stack_length": np.dtype(np.uint16),
    "conversion_source_owner_class": np.dtype(np.uint8),
    "conversion_destination_owner_class": np.dtype(np.uint8),
    "conversion_mass_collected_or_lost": np.dtype(np.int32),
    "conversion_mass_outcome_valid": np.dtype(np.uint8),
    "conversion_target_discovery_age": np.dtype(np.uint16),
    "conversion_arrival_order": np.dtype(np.int16),
    "conversion_continues": np.dtype(np.uint8),
    "conversion_reroutes": np.dtype(np.uint8),
    "conversion_splits": np.dtype(np.uint8),
    "conversion_intercepts": np.dtype(np.uint8),
    "conversion_recalls": np.dtype(np.uint8),
}

PRIVILEGED_LABEL_DTYPES: Mapping[str, np.dtype[Any]] = {
    **{
        f"capture_within_{h}": np.dtype(np.uint8)
        for h in CAPTURE_HORIZONS
    },
    **{
        f"capture_within_{h}_valid": np.dtype(np.uint8)
        for h in CAPTURE_HORIZONS
    },
    "terrain_aware_hostile_arrival": np.dtype(np.uint16),
    "attack_mass_after_attrition": np.dtype(np.int32),
    "friendly_first_arrival_mass": np.dtype(np.int32),
    "latest_recoverable_tick": np.dtype(np.uint16),
    "latest_recoverable_tick_valid": np.dtype(np.uint8),
}

PUBLIC_CARRY_DTYPES: Mapping[str, np.dtype[Any]] = {
    "initialized": np.dtype(np.bool_),
    "episode_sequence": np.dtype(np.uint32),
    "mountains": np.dtype(np.bool_),
    "contact_seen": np.dtype(np.bool_),
    "contact_previous": np.dtype(np.bool_),
    "approach_seen": np.dtype(np.bool_),
    "previous_threat_distance": np.dtype(np.uint16),
    "first_seen_turn": np.dtype(np.int32),
    "previous_move": np.dtype(np.bool_),
    "previous_destination": np.dtype(np.int16),
    "previous_direction": np.dtype(np.int8),
    "continuation_length": np.dtype(np.uint16),
    "scoreboard_army": np.dtype(np.int32),
    "scoreboard_land": np.dtype(np.int32),
    "scoreboard_cursor": np.dtype(np.uint8),
    "scoreboard_count": np.dtype(np.uint8),
}

PUBLIC_CARRY_SHAPES: Mapping[str, tuple[str | int, ...]] = {
    "initialized": ("lane",),
    "episode_sequence": ("lane",),
    "mountains": ("lane", "height", "width"),
    "contact_seen": ("lane", 2),
    "contact_previous": ("lane", 2),
    "approach_seen": ("lane", 2),
    "previous_threat_distance": ("lane", 2),
    "first_seen_turn": ("lane", 2, "height", "width"),
    "previous_move": ("lane", 2),
    "previous_destination": ("lane", 2, 2),
    "previous_direction": ("lane", 2),
    "continuation_length": ("lane", 2),
    "scoreboard_army": ("lane", 2, BANKING_WINDOW),
    "scoreboard_land": ("lane", 2, BANKING_WINDOW),
    "scoreboard_cursor": ("lane", 2),
    "scoreboard_count": ("lane", 2),
}

PUBLIC_LABEL_SEMANTICS = {
    "contact": (
        "actionable contact is any currently visible opponent-owned movable stack "
        "with army >=2; first_contact is the first false-to-true actionable-contact "
        "run and recontact starts every later run"
    ),
    "territory_contact": (
        "any currently visible opponent-owned cell, retained explicitly from label "
        "ABI v1; it is not used to derive actionable first_contact/recontact"
    ),
    "phase": "0:[0,50), 1:[50,200), 2:[200,500), 3:[500,800), 4:[800,1200]",
    "hard_draw": "the exact environment truncation boundary, not an inferred draw",
    "banking": (
        "opponent public army gains at least 4 while opponent land does not grow "
        "over the preceding 8 same-episode public frames"
    ),
    "threat": (
        "visible opponent cells with army>=2; distances use the complete public "
        "frame-zero mountain mask and the active rectangle"
    ),
    "attack_margin": (
        "max visible hostile army minus one-per-edge route attrition minus the "
        "currently visible own-general garrison"
    ),
    "returnable_mass": (
        "sum max(0, army-distance) for own non-general cells able to reach the "
        "general strictly before the closest visible hostile source"
    ),
    "mass_outcome": (
        "next public own army at the commanded destination (zero if not owned) "
        "minus commanded moved mass; valid only when that next destination is "
        "publicly visible in the same episode"
    ),
    "arrival_order": (
        "nearest movable friendly ETA minus nearest visible hostile ETA to the "
        "commanded destination; negative means friendly-first"
    ),
}

PRIVILEGED_LABEL_SEMANTICS = {
    "capture": (
        "opponent terminal win occurs in the next h selected-action transitions; "
        "valid only with h-step lookahead or an earlier authenticated boundary"
    ),
    "hostile_arrival": (
        "minimum passable hop distance from any opponent-owned army>=2 to the "
        "actor general"
    ),
    "attack_mass": (
        "maximum single hostile stack residual after one unit per traversed edge "
        "and live friendly defender armies on a minimum-cost route; the general "
        "garrison is free to touch at/after turn 800"
    ),
    "friendly_mass": (
        "sum max(0,army-distance) over friendly non-general stacks that can reach "
        "the general strictly before hostile arrival"
    ),
    "recoverability": (
        "latest tick certified recoverable by the manifest-bound bounded "
        "counterfactual oracle; no route heuristic is accepted as a certificate"
    ),
}


class LabelContractError(ValueError):
    """A v2 label input or payload violates the pinned ABI."""


@dataclass
class PublicTagCarry:
    """Public-only state required for exact chunk-boundary tag parity."""

    initialized: np.ndarray
    episode_sequence: np.ndarray
    mountains: np.ndarray
    contact_seen: np.ndarray
    contact_previous: np.ndarray
    approach_seen: np.ndarray
    previous_threat_distance: np.ndarray
    first_seen_turn: np.ndarray
    previous_move: np.ndarray
    previous_destination: np.ndarray
    previous_direction: np.ndarray
    continuation_length: np.ndarray
    scoreboard_army: np.ndarray
    scoreboard_land: np.ndarray
    scoreboard_cursor: np.ndarray
    scoreboard_count: np.ndarray

    @classmethod
    def empty(cls, lanes: int, height: int, width: int) -> "PublicTagCarry":
        if type(lanes) is not int or lanes <= 0:
            raise LabelContractError("lanes must be a positive integer")
        if type(height) is not int or type(width) is not int or min(height, width) <= 0:
            raise LabelContractError("spatial dimensions must be positive integers")
        return cls(
            initialized=np.zeros((lanes,), dtype=bool),
            episode_sequence=np.zeros((lanes,), dtype=np.uint32),
            mountains=np.zeros((lanes, height, width), dtype=bool),
            contact_seen=np.zeros((lanes, 2), dtype=bool),
            contact_previous=np.zeros((lanes, 2), dtype=bool),
            approach_seen=np.zeros((lanes, 2), dtype=bool),
            previous_threat_distance=np.full(
                (lanes, 2), DISTANCE_UNREACHABLE, dtype=np.uint16
            ),
            first_seen_turn=np.full((lanes, 2, height, width), -1, dtype=np.int32),
            previous_move=np.zeros((lanes, 2), dtype=bool),
            previous_destination=np.full((lanes, 2, 2), -1, dtype=np.int16),
            previous_direction=np.full((lanes, 2), -1, dtype=np.int8),
            continuation_length=np.zeros((lanes, 2), dtype=np.uint16),
            scoreboard_army=np.zeros((lanes, 2, BANKING_WINDOW), dtype=np.int32),
            scoreboard_land=np.zeros((lanes, 2, BANKING_WINDOW), dtype=np.int32),
            scoreboard_cursor=np.zeros((lanes, 2), dtype=np.uint8),
            scoreboard_count=np.zeros((lanes, 2), dtype=np.uint8),
        )


def _validate_public_carry(carry: PublicTagCarry) -> tuple[int, int, int]:
    if not isinstance(carry, PublicTagCarry):
        raise LabelContractError("public carry must be a PublicTagCarry")
    declared = tuple(field.name for field in fields(PublicTagCarry))
    if set(declared) != set(PUBLIC_CARRY_DTYPES) or set(declared) != set(PUBLIC_CARRY_SHAPES):
        raise RuntimeError("public carry schema does not match its dataclass")
    initialized = np.asarray(carry.initialized)
    mountains = np.asarray(carry.mountains)
    if initialized.ndim != 1 or initialized.shape[0] <= 0:
        raise LabelContractError("public carry initialized must have shape (B,) with B>0")
    if mountains.ndim != 3 or mountains.shape[0] != initialized.shape[0] or min(mountains.shape[1:]) <= 0:
        raise LabelContractError("public carry mountains must have shape (B,H,W)")
    lanes, height, width = mountains.shape
    dimensions: Mapping[str, int] = {"lane": lanes, "height": height, "width": width}
    for name in declared:
        value = getattr(carry, name)
        if not isinstance(value, np.ndarray):
            raise LabelContractError(f"public carry {name} must be a NumPy array")
        expected_dtype = PUBLIC_CARRY_DTYPES[name]
        if value.dtype != expected_dtype:
            raise LabelContractError(
                f"public carry {name} must use {expected_dtype}, got {value.dtype}"
            )
        expected_shape = tuple(
            dimensions[item] if isinstance(item, str) else item
            for item in PUBLIC_CARRY_SHAPES[name]
        )
        if value.shape != expected_shape:
            raise LabelContractError(
                f"public carry {name} must have shape {expected_shape}, got {value.shape}"
            )
    if np.any(carry.scoreboard_cursor >= BANKING_WINDOW):
        raise LabelContractError("public carry scoreboard cursor is out of range")
    if np.any(carry.scoreboard_count > BANKING_WINDOW):
        raise LabelContractError("public carry scoreboard count is out of range")
    if np.any((carry.previous_direction < -1) | (carry.previous_direction >= 4)):
        raise LabelContractError("public carry previous direction is out of range")
    return lanes, height, width


def public_carry_arrays(
    carry: PublicTagCarry, *, prefix: str = PUBLIC_CARRY_PREFIX
) -> dict[str, np.ndarray]:
    """Detach an exact, typed public-tag continuation for durable storage."""

    _validate_public_carry(carry)
    if not isinstance(prefix, str) or not prefix or not prefix.isascii():
        raise LabelContractError("public carry prefix must be a nonempty ASCII string")
    return {
        f"{prefix}{field.name}": np.ascontiguousarray(
            np.asarray(getattr(carry, field.name)).copy()
        )
        for field in fields(PublicTagCarry)
    }


def public_carry_from_arrays(
    arrays: Mapping[str, Any], *, prefix: str = PUBLIC_CARRY_PREFIX
) -> PublicTagCarry:
    """Restore a detached carry, rejecting missing or unknown prefixed members."""

    if not isinstance(prefix, str) or not prefix or not prefix.isascii():
        raise LabelContractError("public carry prefix must be a nonempty ASCII string")
    prefixed = {name for name in arrays if isinstance(name, str) and name.startswith(prefix)}
    expected = {f"{prefix}{name}" for name in PUBLIC_CARRY_DTYPES}
    if prefixed != expected:
        raise LabelContractError(
            "public carry members mismatch; "
            f"missing={sorted(expected - prefixed)}, extra={sorted(prefixed - expected)}"
        )
    values: dict[str, np.ndarray] = {}
    for field in fields(PublicTagCarry):
        name = field.name
        value = np.asarray(arrays[f"{prefix}{name}"])
        if value.dtype != PUBLIC_CARRY_DTYPES[name]:
            raise LabelContractError(
                f"public carry {name} must use {PUBLIC_CARRY_DTYPES[name]}, got {value.dtype}"
            )
        values[name] = np.ascontiguousarray(value.copy())
    carry = PublicTagCarry(**values)
    _validate_public_carry(carry)
    return carry


def label_schema_manifest() -> dict[str, Any]:
    """Return the stable, JSON-native plan-v2 label component contract."""

    dtype_name = lambda dtype: np.dtype(dtype).newbyteorder("<").str
    return {
        "format": SCHEMA_FORMAT,
        "version": LABEL_ABI_VERSION,
        "schema_profile": SCHEMA_PROFILE,
        "component_only": True,
        "production_admissible_by_itself": False,
        "label_axis_order": ["time", "lane", "seat"],
        "public_labels": {
            name: dtype_name(dtype) for name, dtype in PUBLIC_LABEL_DTYPES.items()
        },
        "privileged_labels": {
            name: dtype_name(dtype) for name, dtype in PRIVILEGED_LABEL_DTYPES.items()
        },
        "public_carry": {
            "prefix": PUBLIC_CARRY_PREFIX,
            "fields": [
                {
                    "name": field.name,
                    "dtype": dtype_name(PUBLIC_CARRY_DTYPES[field.name]),
                    "shape": list(PUBLIC_CARRY_SHAPES[field.name]),
                }
                for field in fields(PublicTagCarry)
            ],
        },
        "capture_horizons": list(CAPTURE_HORIZONS),
        "capture_max_future_transitions": max(CAPTURE_HORIZONS) - 1,
        "contact": {
            "actionable_min_army": ACTIONABLE_CONTACT_MIN_ARMY,
            "actionable_requires_opponent_ownership": True,
            "actionable_requires_public_visibility": True,
            "territory_contact_preserves_label_abi_v1_signal": True,
        },
        "sentinels": {
            "distance_unreachable": int(DISTANCE_UNREACHABLE),
            "discovery_unknown": int(DISCOVERY_UNKNOWN),
            "arrival_unknown": int(ARRIVAL_UNKNOWN),
            "recoverable_unknown": int(RECOVERABLE_UNKNOWN),
        },
        "requirements": {
            "mid_episode_public_carry_required": True,
            "capture_future_or_boundary_required": True,
            "recoverability_manifest_bound_oracle_id_required": True,
            "recoverability_complete_suffix_required": True,
            "privileged_sidecar_separate_and_authenticated": True,
        },
    }


def _phase(turn: int) -> int:
    if turn < 50:
        return 0
    if turn < 200:
        return 1
    if turn < 500:
        return 2
    if turn < 800:
        return 3
    return 4


def _visible(type_grid: np.ndarray) -> np.ndarray:
    return (type_grid != TYPE_FOG) & (type_grid != TYPE_STRUCTURE_IN_FOG)


def _active(height: int, width: int, canvas: tuple[int, int]) -> np.ndarray:
    out = np.zeros(canvas, dtype=bool)
    out[:height, :width] = True
    return out


def _distance_map(
    sources: np.ndarray,
    passable: np.ndarray,
) -> np.ndarray:
    """Unweighted four-neighbour distances; -1 means unreachable."""

    if sources.shape != passable.shape or sources.ndim != 2:
        raise LabelContractError("distance sources/passable must be matching 2-D masks")
    height, width = sources.shape
    distance = np.full((height, width), -1, dtype=np.int32)
    queue: list[tuple[int, int]] = []
    for row, column in np.argwhere(sources & passable):
        row_i, column_i = int(row), int(column)
        distance[row_i, column_i] = 0
        queue.append((row_i, column_i))
    cursor = 0
    while cursor < len(queue):
        row, column = queue[cursor]
        cursor += 1
        candidate = int(distance[row, column]) + 1
        for dr, dc in DIRS:
            nr, nc = row + int(dr), column + int(dc)
            if (
                0 <= nr < height
                and 0 <= nc < width
                and passable[nr, nc]
                and distance[nr, nc] < 0
            ):
                distance[nr, nc] = candidate
                queue.append((nr, nc))
    return distance


def _minimum_distance(distance: np.ndarray, sources: np.ndarray) -> int:
    values = distance[sources & (distance >= 0)]
    return int(values.min()) if values.size else int(DISTANCE_UNREACHABLE)


def _owner_class(type_grid: np.ndarray, owner_grid: np.ndarray, row: int, column: int) -> int:
    height, width = type_grid.shape
    if not (0 <= row < height and 0 <= column < width):
        return OWNER_CLASS_OUTSIDE
    cell_type = int(type_grid[row, column])
    if cell_type in (TYPE_FOG, TYPE_STRUCTURE_IN_FOG):
        return OWNER_CLASS_FOG
    if cell_type == TYPE_MOUNTAIN:
        return OWNER_CLASS_MOUNTAIN
    owner = int(owner_grid[row, column])
    if owner == OWNER_ME:
        return OWNER_CLASS_ME
    if owner == OWNER_OPP:
        return OWNER_CLASS_OPP
    return OWNER_CLASS_NEUTRAL


def _move(action: np.ndarray, army: np.ndarray, active: np.ndarray) -> tuple[bool, tuple[int, int], tuple[int, int], int]:
    kind, row, column, direction, split = (int(x) for x in action)
    height, width = army.shape
    if kind != KIND_MOVE or not (0 <= direction < 4):
        return False, (row, column), (-1, -1), 0
    if not (0 <= row < height and 0 <= column < width and active[row, column]):
        return False, (row, column), (-1, -1), 0
    dr, dc = DIRS[direction]
    destination = (row + int(dr), column + int(dc))
    if not (
        0 <= destination[0] < height
        and 0 <= destination[1] < width
        and active[destination]
    ):
        return False, (row, column), destination, 0
    source_army = int(army[row, column])
    moved = source_army // 2 if split == 1 else source_army - 1
    moved = max(0, min(moved, source_army - 1))
    return moved > 0, (row, column), destination, moved


def _validate_public_inputs(arrays: Mapping[str, Any], grid_dims: Any) -> tuple[int, int, int, int]:
    required = {
        "wire_type", "wire_owner", "wire_army", "wire_turn", "wire_opp_land",
        "wire_opp_army", "actions", "episode_sequence", "episode_step", "truncated",
    }
    missing = required - set(arrays)
    if missing:
        raise LabelContractError(f"public tag input is missing {sorted(missing)}")
    wire_type = np.asarray(arrays["wire_type"])
    if wire_type.ndim != 5 or wire_type.shape[2] != 2:
        raise LabelContractError("wire_type must have shape (T,B,2,H,W)")
    time_steps, lanes, _, height, width = wire_type.shape
    for name in ("wire_owner", "wire_army"):
        if np.asarray(arrays[name]).shape != wire_type.shape:
            raise LabelContractError(f"{name} shape must equal wire_type")
    scalar = (time_steps, lanes, 2)
    for name in ("wire_turn", "wire_opp_land", "wire_opp_army"):
        if np.asarray(arrays[name]).shape != scalar:
            raise LabelContractError(f"{name} must have shape {scalar}")
    if np.asarray(arrays["actions"]).shape != scalar + (5,):
        raise LabelContractError("actions must have shape (T,B,2,5)")
    for name in ("episode_sequence", "episode_step", "truncated"):
        if np.asarray(arrays[name]).shape != (time_steps, lanes):
            raise LabelContractError(f"{name} must have shape {(time_steps, lanes)}")
    dims = np.asarray(grid_dims)
    if dims.shape not in ((lanes, 2), (time_steps, lanes, 2)):
        raise LabelContractError("grid_dims must have shape (B,2) or (T,B,2)")
    return time_steps, lanes, height, width


def _next_frame(
    arrays: Mapping[str, Any],
    tick: int,
    lane: int,
    next_public: Mapping[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
    time_steps = np.asarray(arrays["wire_type"]).shape[0]
    if tick + 1 < time_steps:
        return (
            np.asarray(arrays["wire_type"])[tick + 1, lane],
            np.asarray(arrays["wire_owner"])[tick + 1, lane],
            np.asarray(arrays["wire_army"])[tick + 1, lane],
            int(np.asarray(arrays["episode_sequence"])[tick + 1, lane]),
        )
    if next_public is None:
        return None
    required = {"wire_type", "wire_owner", "wire_army", "episode_sequence"}
    if required - set(next_public):
        raise LabelContractError("next_public is missing the authenticated next frame")
    return (
        np.asarray(next_public["wire_type"])[lane],
        np.asarray(next_public["wire_owner"])[lane],
        np.asarray(next_public["wire_army"])[lane],
        int(np.asarray(next_public["episode_sequence"])[lane]),
    )


def label_public_chunk(
    arrays: Mapping[str, Any],
    grid_dims: Any,
    *,
    carry: PublicTagCarry | None = None,
    next_public: Mapping[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], PublicTagCarry]:
    """Label one chronological public shard without privileged inputs.

    ``next_public`` contains exactly the first frame of the following shard and
    exists solely to label the current shard's final mass outcome.  It must be
    authenticated by the caller as part of the same episode stream.
    """

    time_steps, lanes, canvas_h, canvas_w = _validate_public_inputs(arrays, grid_dims)
    dims = np.asarray(grid_dims, dtype=np.int16)
    if carry is None:
        carry = PublicTagCarry.empty(lanes, canvas_h, canvas_w)
    carry_lanes, carry_h, carry_w = _validate_public_carry(carry)
    if (carry_lanes, carry_h, carry_w) != (lanes, canvas_h, canvas_w):
        raise LabelContractError("public carry shape does not match the shard")

    shape = (time_steps, lanes, 2)
    labels = {
        name: np.zeros(shape, dtype=dtype)
        for name, dtype in PUBLIC_LABEL_DTYPES.items()
    }
    labels["security_min_visible_threat_distance"].fill(DISTANCE_UNREACHABLE)
    labels["conversion_target_discovery_age"].fill(DISCOVERY_UNKNOWN)
    labels["conversion_arrival_order"].fill(ARRIVAL_UNKNOWN)

    wire_type = np.asarray(arrays["wire_type"])
    wire_owner = np.asarray(arrays["wire_owner"])
    wire_army = np.asarray(arrays["wire_army"])
    wire_turn = np.asarray(arrays["wire_turn"])
    opp_land = np.asarray(arrays["wire_opp_land"])
    opp_army = np.asarray(arrays["wire_opp_army"])
    actions = np.asarray(arrays["actions"])
    sequences = np.asarray(arrays["episode_sequence"])
    steps = np.asarray(arrays["episode_step"])
    truncated = np.asarray(arrays["truncated"], dtype=bool)

    for tick in range(time_steps):
        for lane in range(lanes):
            sequence = int(sequences[tick, lane])
            episode_step = int(steps[tick, lane])
            if not bool(carry.initialized[lane]) and episode_step != 0:
                raise LabelContractError(
                    "an uninitialized public carry must begin at episode step zero"
                )
            if (
                bool(carry.initialized[lane])
                and int(carry.episode_sequence[lane]) != sequence
                and episode_step != 0
            ):
                raise LabelContractError(
                    "a public episode-sequence change must begin at episode step zero"
                )
            reset = (
                not bool(carry.initialized[lane])
                or int(carry.episode_sequence[lane]) != sequence
                or episode_step == 0
            )
            if reset:
                carry.initialized[lane] = True
                carry.episode_sequence[lane] = np.uint32(sequence)
                # Competition frame zero exposes the complete mountain mask in
                # both perspectives.  Union is defensive and remains public.
                carry.mountains[lane] = np.any(
                    (wire_type[tick, lane] == TYPE_MOUNTAIN)
                    | (wire_type[tick, lane] == TYPE_STRUCTURE_IN_FOG),
                    axis=0,
                )
                carry.contact_seen[lane].fill(False)
                carry.contact_previous[lane].fill(False)
                carry.approach_seen[lane].fill(False)
                carry.previous_threat_distance[lane].fill(DISTANCE_UNREACHABLE)
                carry.first_seen_turn[lane].fill(-1)
                carry.previous_move[lane].fill(False)
                carry.previous_destination[lane].fill(-1)
                carry.previous_direction[lane].fill(-1)
                carry.continuation_length[lane].fill(0)
                carry.scoreboard_army[lane].fill(0)
                carry.scoreboard_land[lane].fill(0)
                carry.scoreboard_cursor[lane].fill(0)
                carry.scoreboard_count[lane].fill(0)

            height, width = (
                (int(dims[lane, 0]), int(dims[lane, 1]))
                if dims.ndim == 2
                else (int(dims[tick, lane, 0]), int(dims[tick, lane, 1]))
            )
            if not (0 < height <= canvas_h and 0 < width <= canvas_w):
                raise LabelContractError("grid_dims leaves the wire canvas")
            active = _active(height, width, (canvas_h, canvas_w))
            passable = active & ~carry.mountains[lane]

            for seat in range(2):
                turn = int(wire_turn[tick, lane, seat])
                type_grid = wire_type[tick, lane, seat]
                owner_grid = wire_owner[tick, lane, seat]
                army_grid = wire_army[tick, lane, seat]
                visible = _visible(type_grid) & active
                newly_seen = visible & (carry.first_seen_turn[lane, seat] < 0)
                carry.first_seen_turn[lane, seat][newly_seen] = turn

                territory_contact = bool(
                    np.any((owner_grid == OWNER_OPP) & visible)
                )
                contact = bool(
                    np.any(
                        (owner_grid == OWNER_OPP)
                        & visible
                        & (army_grid >= ACTIONABLE_CONTACT_MIN_ARMY)
                    )
                )
                labels["territory_contact"][tick, lane, seat] = np.uint8(
                    territory_contact
                )
                labels["first_contact"][tick, lane, seat] = np.uint8(
                    contact and not carry.contact_seen[lane, seat]
                )
                labels["recontact"][tick, lane, seat] = np.uint8(
                    contact
                    and carry.contact_seen[lane, seat]
                    and not carry.contact_previous[lane, seat]
                )
                carry.contact_seen[lane, seat] |= contact
                carry.contact_previous[lane, seat] = contact

                labels["phase"][tick, lane, seat] = np.uint8(_phase(turn))
                labels["deathtouch"][tick, lane, seat] = np.uint8(
                    turn >= DEATHTOUCH_TURN
                )
                labels["hard_draw"][tick, lane, seat] = np.uint8(
                    truncated[tick, lane]
                )

                cursor = int(carry.scoreboard_cursor[lane, seat])
                count = int(carry.scoreboard_count[lane, seat])
                if count == BANKING_WINDOW:
                    army_gain = int(opp_army[tick, lane, seat]) - int(
                        carry.scoreboard_army[lane, seat, cursor]
                    )
                    land_gain = int(opp_land[tick, lane, seat]) - int(
                        carry.scoreboard_land[lane, seat, cursor]
                    )
                    labels["security_opponent_banking_signal"][tick, lane, seat] = np.uint8(
                        army_gain >= BANKING_MIN_ARMY_GAIN and land_gain <= 0
                    )
                carry.scoreboard_army[lane, seat, cursor] = int(
                    opp_army[tick, lane, seat]
                )
                carry.scoreboard_land[lane, seat, cursor] = int(
                    opp_land[tick, lane, seat]
                )
                carry.scoreboard_cursor[lane, seat] = np.uint8(
                    (cursor + 1) % BANKING_WINDOW
                )
                carry.scoreboard_count[lane, seat] = np.uint8(
                    min(BANKING_WINDOW, count + 1)
                )

                own_general = (
                    (type_grid == TYPE_GENERAL) & (owner_grid == OWNER_ME) & active
                )
                if np.count_nonzero(own_general) != 1:
                    raise LabelContractError("each public frame must expose exactly one own general")
                distance_home = _distance_map(own_general, passable)
                visible_threat = (
                    visible & (owner_grid == OWNER_OPP) & (army_grid >= 2)
                )
                threat_distance = _minimum_distance(distance_home, visible_threat)
                labels["security_min_visible_threat_distance"][tick, lane, seat] = np.uint16(
                    threat_distance
                )
                previous_distance = int(carry.previous_threat_distance[lane, seat])
                approaching = threat_distance < previous_distance
                labels["security_first_visible_approach"][tick, lane, seat] = np.uint8(
                    approaching and not carry.approach_seen[lane, seat]
                )
                carry.approach_seen[lane, seat] |= approaching
                carry.previous_threat_distance[lane, seat] = np.uint16(threat_distance)

                general_row, general_column = (int(x) for x in np.argwhere(own_general)[0])
                general_army = int(army_grid[general_row, general_column])
                margin = 0
                if threat_distance != int(DISTANCE_UNREACHABLE):
                    candidates = np.argwhere(visible_threat & (distance_home >= 0))
                    if candidates.size:
                        margin = max(
                            int(army_grid[row, column])
                            - int(distance_home[row, column])
                            - general_army
                            for row, column in candidates
                        )
                    returnable = 0
                    own_reserves = (
                        (owner_grid == OWNER_ME)
                        & (army_grid >= 2)
                        & active
                        & ~own_general
                        & (distance_home >= 0)
                        & (distance_home < threat_distance)
                    )
                    for row, column in np.argwhere(own_reserves):
                        returnable += max(
                            0,
                            int(army_grid[row, column])
                            - int(distance_home[row, column]),
                        )
                    labels["security_returnable_friendly_mass"][tick, lane, seat] = np.int32(
                        returnable
                    )
                labels["security_effective_visible_attack_margin"][tick, lane, seat] = np.int32(
                    margin
                )

                action = actions[tick, lane, seat]
                is_move, source, destination, moved = _move(action, army_grid, active)
                direction = int(action[3])
                labels["conversion_source_owner_class"][tick, lane, seat] = np.uint8(
                    _owner_class(type_grid, owner_grid, *source)
                )
                labels["conversion_destination_owner_class"][tick, lane, seat] = np.uint8(
                    _owner_class(type_grid, owner_grid, *destination)
                )
                same_stack = bool(
                    is_move
                    and carry.previous_move[lane, seat]
                    and tuple(int(x) for x in carry.previous_destination[lane, seat])
                    == source
                )
                length = (
                    min(65535, int(carry.continuation_length[lane, seat]) + 1)
                    if same_stack
                    else (1 if is_move else 0)
                )
                labels["conversion_same_stack_length"][tick, lane, seat] = np.uint16(length)
                labels["conversion_continues"][tick, lane, seat] = np.uint8(same_stack)
                labels["conversion_reroutes"][tick, lane, seat] = np.uint8(
                    same_stack and direction != int(carry.previous_direction[lane, seat])
                )
                labels["conversion_splits"][tick, lane, seat] = np.uint8(
                    is_move and int(action[4]) == 1
                )

                if is_move:
                    sr, sc = source
                    dr, dc = destination
                    source_home = int(distance_home[sr, sc])
                    destination_home = int(distance_home[dr, dc])
                    recall = (
                        source_home >= 0
                        and destination_home >= 0
                        and destination_home < source_home
                        and threat_distance != int(DISTANCE_UNREACHABLE)
                    )
                    labels["conversion_recalls"][tick, lane, seat] = np.uint8(recall)
                    labels["security_redirects_reserve_home"][tick, lane, seat] = np.uint8(
                        recall and not own_general[sr, sc]
                    )

                    threat_distance_map = _distance_map(visible_threat, passable)
                    intercept = (
                        threat_distance_map[sr, sc] >= 0
                        and threat_distance_map[dr, dc] >= 0
                        and threat_distance_map[dr, dc] < threat_distance_map[sr, sc]
                    ) or bool(visible_threat[dr, dc])
                    labels["conversion_intercepts"][tick, lane, seat] = np.uint8(intercept)

                    first_seen = int(carry.first_seen_turn[lane, seat, dr, dc])
                    if first_seen >= 0:
                        labels["conversion_target_discovery_age"][tick, lane, seat] = np.uint16(
                            min(65534, max(0, turn - first_seen))
                        )
                    own_sources = (
                        (owner_grid == OWNER_ME) & (army_grid >= 2) & active
                    )
                    own_eta_map = _distance_map(own_sources, passable)
                    enemy_eta_map = _distance_map(visible_threat, passable)
                    own_eta = int(own_eta_map[dr, dc])
                    enemy_eta = int(enemy_eta_map[dr, dc])
                    if own_eta >= 0 and enemy_eta >= 0:
                        labels["conversion_arrival_order"][tick, lane, seat] = np.int16(
                            np.clip(own_eta - enemy_eta, -32768, 32766)
                        )

                    following = _next_frame(arrays, tick, lane, next_public)
                    if following is not None and following[3] == sequence:
                        next_type, next_owner, next_army, _ = following
                        next_visible = _visible(next_type[seat])
                        if bool(next_visible[dr, dc]):
                            remaining = (
                                int(next_army[seat, dr, dc])
                                if int(next_owner[seat, dr, dc]) == OWNER_ME
                                else 0
                            )
                            labels["conversion_mass_collected_or_lost"][tick, lane, seat] = np.int32(
                                remaining - moved
                            )
                            labels["conversion_mass_outcome_valid"][tick, lane, seat] = np.uint8(1)

                carry.previous_move[lane, seat] = is_move
                carry.previous_destination[lane, seat] = np.asarray(
                    destination if is_move else (-1, -1), dtype=np.int16
                )
                carry.previous_direction[lane, seat] = np.int8(direction if is_move else -1)
                carry.continuation_length[lane, seat] = np.uint16(length)

    validate_public_labels(labels, shape)
    _validate_public_carry(carry)
    return labels, carry


def _weighted_route_cost(
    target: tuple[int, int],
    passable: np.ndarray,
    defender_cost: np.ndarray,
) -> np.ndarray:
    """Minimum edge-plus-defender cost for entering ``target``."""

    height, width = passable.shape
    costs = np.full((height, width), np.iinfo(np.int32).max, dtype=np.int32)
    if not passable[target]:
        return costs
    costs[target] = 0
    queue: list[tuple[int, int, int]] = [(0, target[0], target[1])]
    # Reverse Dijkstra: moving source->current pays 1+defender(current).
    while queue:
        value, row, column = heapq.heappop(queue)
        if value != int(costs[row, column]):
            continue
        enter_current = 1 + int(defender_cost[row, column])
        for dr, dc in DIRS:
            nr, nc = row + int(dr), column + int(dc)
            if 0 <= nr < height and 0 <= nc < width and passable[nr, nc]:
                candidate = value + enter_current
                if candidate < int(costs[nr, nc]):
                    costs[nr, nc] = candidate
                    heapq.heappush(queue, (candidate, nr, nc))
    return costs


def route_truth_labels(
    armies: Any,
    ownership: Any,
    mountains: Any,
    general_positions: Any,
    grid_dims: Any,
    state_time: Any,
) -> dict[str, np.ndarray]:
    """Compute exact-topology privileged route metrics for ``(T,B)`` states."""

    armies = np.asarray(armies, dtype=np.int32)
    ownership = np.asarray(ownership)
    mountains = np.asarray(mountains, dtype=bool)
    generals = np.asarray(general_positions, dtype=np.int16)
    dims = np.asarray(grid_dims, dtype=np.int16)
    times = np.asarray(state_time, dtype=np.int32)
    if armies.ndim != 4:
        raise LabelContractError("armies must have shape (T,B,H,W)")
    time_steps, lanes, height, width = armies.shape
    if ownership.shape != (time_steps, lanes, 2, height, width):
        raise LabelContractError("ownership must have shape (T,B,2,H,W)")
    if mountains.shape not in ((lanes, height, width), armies.shape):
        raise LabelContractError("mountains must have shape (B,H,W) or (T,B,H,W)")
    if generals.shape not in ((lanes, 2, 2), (time_steps, lanes, 2, 2)):
        raise LabelContractError("general_positions has the wrong shape")
    if dims.shape not in ((lanes, 2), (time_steps, lanes, 2)):
        raise LabelContractError("grid_dims has the wrong shape")
    if times.shape != (time_steps, lanes):
        raise LabelContractError("state_time must have shape (T,B)")
    shape = (time_steps, lanes, 2)
    arrival = np.full(shape, DISTANCE_UNREACHABLE, dtype=np.uint16)
    attack = np.zeros(shape, dtype=np.int32)
    friendly = np.zeros(shape, dtype=np.int32)

    for tick in range(time_steps):
        for lane in range(lanes):
            mountain = mountains[lane] if mountains.ndim == 3 else mountains[tick, lane]
            general_pair = generals[lane] if generals.ndim == 3 else generals[tick, lane]
            dimension = dims[lane] if dims.ndim == 2 else dims[tick, lane]
            active = _active(int(dimension[0]), int(dimension[1]), (height, width))
            passable = active & ~mountain
            for seat in range(2):
                target = tuple(int(x) for x in general_pair[seat])
                if not (
                    0 <= target[0] < height
                    and 0 <= target[1] < width
                    and passable[target]
                ):
                    raise LabelContractError("privileged own general is outside passable terrain")
                home = np.zeros((height, width), dtype=bool)
                home[target] = True
                distance = _distance_map(home, passable)
                hostile = ownership[tick, lane, 1 - seat].astype(bool) & (armies[tick, lane] >= 2)
                eta = _minimum_distance(distance, hostile)
                arrival[tick, lane, seat] = np.uint16(eta)

                defender_cost = np.where(
                    ownership[tick, lane, seat], armies[tick, lane], 0
                ).astype(np.int32)
                if int(times[tick, lane]) >= DEATHTOUCH_TURN:
                    defender_cost = defender_cost.copy()
                    defender_cost[target] = 0
                route_cost = _weighted_route_cost(target, passable, defender_cost)
                residual = 0
                for row, column in np.argwhere(hostile):
                    cost = int(route_cost[row, column])
                    if cost != np.iinfo(np.int32).max:
                        residual = max(residual, int(armies[tick, lane, row, column]) - cost)
                attack[tick, lane, seat] = np.int32(max(0, residual))

                if eta != int(DISTANCE_UNREACHABLE):
                    reserves = (
                        ownership[tick, lane, seat].astype(bool)
                        & (armies[tick, lane] >= 2)
                        & (distance >= 0)
                        & (distance < eta)
                    )
                    reserves[target] = False
                    mass = 0
                    for row, column in np.argwhere(reserves):
                        mass += max(
                            0,
                            int(armies[tick, lane, row, column])
                            - int(distance[row, column]),
                        )
                    friendly[tick, lane, seat] = np.int32(mass)
    return {
        "terrain_aware_hostile_arrival": arrival,
        "attack_mass_after_attrition": attack,
        "friendly_first_arrival_mass": friendly,
    }


def capture_horizon_labels(
    episode_sequence: Any,
    winner: Any,
    terminated: Any,
    truncated: Any,
    *,
    future: Mapping[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Compute actual future capture labels with explicit lookahead validity."""

    sequences = np.asarray(episode_sequence)
    winners = np.asarray(winner, dtype=np.int8)
    terminated = np.asarray(terminated, dtype=bool)
    truncated = np.asarray(truncated, dtype=bool)
    if sequences.ndim != 2 or winners.shape != sequences.shape:
        raise LabelContractError("episode_sequence/winner must have shape (T,B)")
    if terminated.shape != sequences.shape or truncated.shape != sequences.shape:
        raise LabelContractError("terminal flags must have shape (T,B)")
    if np.any(terminated & truncated):
        raise LabelContractError("a transition cannot terminate and truncate")
    time_steps, lanes = sequences.shape
    if future is None:
        future_sequence = np.zeros((0, lanes), dtype=sequences.dtype)
        future_winner = np.zeros((0, lanes), dtype=np.int8)
        future_terminated = np.zeros((0, lanes), dtype=bool)
        future_truncated = np.zeros((0, lanes), dtype=bool)
    else:
        required = {"episode_sequence", "winner", "terminated", "truncated"}
        if required - set(future):
            raise LabelContractError("future capture context is incomplete")
        future_sequence = np.asarray(future["episode_sequence"])
        future_winner = np.asarray(future["winner"], dtype=np.int8)
        future_terminated = np.asarray(future["terminated"], dtype=bool)
        future_truncated = np.asarray(future["truncated"], dtype=bool)
        if future_sequence.ndim != 2 or future_sequence.shape[1] != lanes:
            raise LabelContractError("future context must have shape (F,B)")
        for value in (future_winner, future_terminated, future_truncated):
            if value.shape != future_sequence.shape:
                raise LabelContractError("future context arrays must share shape")
    all_sequence = np.concatenate((sequences, future_sequence), axis=0)
    all_winner = np.concatenate((winners, future_winner), axis=0)
    all_terminated = np.concatenate((terminated, future_terminated), axis=0)
    all_truncated = np.concatenate((truncated, future_truncated), axis=0)
    result: dict[str, np.ndarray] = {}
    for horizon in CAPTURE_HORIZONS:
        label = np.zeros((time_steps, lanes, 2), dtype=np.uint8)
        valid = np.zeros_like(label)
        for tick in range(time_steps):
            for lane in range(lanes):
                sequence = int(sequences[tick, lane])
                observed = 0
                boundary = False
                terminal_winner = -1
                for offset in range(horizon):
                    index = tick + offset
                    if index >= all_sequence.shape[0] or int(all_sequence[index, lane]) != sequence:
                        break
                    observed += 1
                    if all_terminated[index, lane] or all_truncated[index, lane]:
                        boundary = True
                        terminal_winner = int(all_winner[index, lane])
                        break
                horizon_valid = boundary or observed == horizon
                if horizon_valid:
                    valid[tick, lane].fill(1)
                    if boundary and terminal_winner in (0, 1):
                        label[tick, lane, 1 - terminal_winner] = 1
        result[f"capture_within_{horizon}"] = label
        result[f"capture_within_{horizon}_valid"] = valid
    return result


def recoverability_labels(
    episode_sequence: Any,
    state_time: Any,
    recoverable: Any,
    recoverable_valid: Any,
    episode_boundary: Any,
    *,
    oracle_id: str,
) -> dict[str, np.ndarray]:
    """Reduce manifest-bound counterfactual certificates to latest ticks.

    For each prefix, the target is the latest valid recoverable tick at or
    after that prefix in the same supplied episode window.  The production
    caller supplies full episodes (or a 32-step suffix plus an authenticated
    carry) from a separately tested oracle.  An empty/placeholder oracle ID is
    rejected so distance metrics cannot be relabeled as search results.
    """

    if not isinstance(oracle_id, str) or re.fullmatch(
        r"[a-z0-9][a-z0-9._-]*:[0-9a-f]{64}", oracle_id
    ) is None:
        raise LabelContractError(
            "recoverability requires a versioned manifest-bound oracle_id"
        )
    sequences = np.asarray(episode_sequence)
    times = np.asarray(state_time)
    recoverable = np.asarray(recoverable, dtype=bool)
    valid = np.asarray(recoverable_valid, dtype=bool)
    boundaries = np.asarray(episode_boundary, dtype=bool)
    if sequences.ndim != 2 or times.shape != sequences.shape:
        raise LabelContractError("recoverability episode/time arrays must have shape (T,B)")
    if boundaries.shape != sequences.shape:
        raise LabelContractError("recoverability episode_boundary must have shape (T,B)")
    expected = sequences.shape + (2,)
    if recoverable.shape != expected or valid.shape != expected:
        raise LabelContractError(f"recoverability certificates must have shape {expected}")
    output = np.full(expected, RECOVERABLE_UNKNOWN, dtype=np.uint16)
    output_valid = np.zeros(expected, dtype=np.uint8)
    time_steps, lanes = sequences.shape
    for lane in range(lanes):
        run_start = 0
        while run_start < time_steps:
            sequence = int(sequences[run_start, lane])
            run_end = run_start + 1
            while run_end < time_steps and int(sequences[run_end, lane]) == sequence:
                run_end += 1
            run_boundaries = np.flatnonzero(boundaries[run_start:run_end, lane])
            if run_boundaries.size > 1:
                raise LabelContractError("recoverability episode run has multiple boundaries")
            if run_boundaries.size == 1:
                boundary_tick = run_start + int(run_boundaries[0])
                if boundary_tick != run_end - 1:
                    raise LabelContractError(
                        "recoverability episode boundary must be the final tick of its run"
                    )
                for seat in range(2):
                    latest: int | None = None
                    suffix_valid = True
                    for tick in range(run_end - 1, run_start - 1, -1):
                        certificate_valid = bool(valid[tick, lane, seat])
                        suffix_valid = suffix_valid and certificate_valid
                        if not suffix_valid:
                            continue
                        if recoverable[tick, lane, seat]:
                            candidate = int(times[tick, lane])
                            latest = candidate if latest is None else max(latest, candidate)
                        output_valid[tick, lane, seat] = 1
                        if latest is not None:
                            output[tick, lane, seat] = np.uint16(min(65534, latest))
            run_start = run_end
    return {
        "latest_recoverable_tick": output,
        "latest_recoverable_tick_valid": output_valid,
    }


def validate_public_labels(labels: Mapping[str, Any], shape: tuple[int, int, int]) -> None:
    _validate_labels(labels, PUBLIC_LABEL_DTYPES, shape, "public")


def validate_privileged_labels(labels: Mapping[str, Any], shape: tuple[int, int, int]) -> None:
    _validate_labels(labels, PRIVILEGED_LABEL_DTYPES, shape, "privileged")
    for horizon in CAPTURE_HORIZONS:
        label = np.asarray(labels[f"capture_within_{horizon}"])
        valid = np.asarray(labels[f"capture_within_{horizon}_valid"], dtype=bool)
        if np.any(label.astype(bool) & ~valid):
            raise LabelContractError("capture labels cannot be positive where lookahead is invalid")
    recoverable = np.asarray(labels["latest_recoverable_tick"])
    recoverable_valid = np.asarray(labels["latest_recoverable_tick_valid"], dtype=bool)
    if np.any((recoverable != RECOVERABLE_UNKNOWN) & ~recoverable_valid):
        raise LabelContractError("recoverability values require valid oracle certificates")


def _validate_labels(
    labels: Mapping[str, Any],
    schema: Mapping[str, np.dtype[Any]],
    shape: tuple[int, int, int],
    kind: str,
) -> None:
    if set(labels) != set(schema):
        missing = sorted(set(schema) - set(labels))
        extra = sorted(set(labels) - set(schema))
        raise LabelContractError(f"{kind} label members mismatch; missing={missing}, extra={extra}")
    for name, dtype in schema.items():
        value = np.asarray(labels[name])
        if value.shape != shape:
            raise LabelContractError(f"{name} must have shape {shape}")
        if value.dtype != dtype:
            raise LabelContractError(f"{name} must use {dtype}, got {value.dtype}")


def assemble_privileged_labels(
    capture: Mapping[str, Any],
    routes: Mapping[str, Any],
    recoverability: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Combine the three independently authenticated privileged label families."""

    combined = {
        **{name: np.asarray(value) for name, value in capture.items()},
        **{name: np.asarray(value) for name, value in routes.items()},
        **{name: np.asarray(value) for name, value in recoverability.items()},
    }
    if not combined:
        raise LabelContractError("privileged label families cannot be empty")
    shape = np.asarray(next(iter(combined.values()))).shape
    if len(shape) != 3:
        raise LabelContractError("privileged labels must use (T,B,2) axes")
    validate_privileged_labels(combined, shape)
    return combined
