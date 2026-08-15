"""Privileged auxiliary supervision targets for LG-45 supervised training.

The compact trajectory is omniscient, so every plan-required auxiliary head
(hidden-owner/army-bin/enemy-general belief, opponent-next-action,
next-public-observation, own-general-capture-horizon, hostile-arrival-time
and effective-margin, returnable-friendly-mass, same-stack-continuation, and
attack-versus-defense-arrival) can be labeled in numpy at materialization
time.  Targets are stored in the canonical (untransformed) orientation; D4
augmentation is applied on-device together with the actor inputs.

These labels are training-only sidecar data.  They never enter the deployed
input planes, the export ABI, or the corpus attestation chain beyond the
version constant bound into the canonical-store contract.
"""

from __future__ import annotations

from typing import Any, Mapping, NamedTuple, Sequence

import numpy as np

from training import policy as P


AUX_LABELS_VERSION = 1
BOARD = 21
CELLS = BOARD * BOARD

HORIZON_BINS = 16
MARGIN_BINS = 16
MASS_BINS = 16
HIDDEN_ARMY_BINS = 8
NEXT_ARMY_DELTA_BINS = 5
NEXT_OWNER_CLASSES = 4
HIDDEN_OWNER_CLASSES = 3
ATTACK_DEFENSE_CLASSES = 3

# Turn thresholds for the 15 finite horizon bins; anything beyond the last
# edge, and "never", share the final bin.
HORIZON_BIN_EDGES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192)
UNREACHABLE = 1_000_000

_DIRS = np.asarray(((-1, 0), (1, 0), (0, -1), (0, 1)), dtype=np.int32)

# Storage schema for one canonical sample; the leading per-tick axis is added
# by the canonical store.  int8/bool keep the sidecar around 2.5 KB/sample.
AUX_TARGET_FIELDS: dict[str, tuple[tuple[int, ...], np.dtype]] = {
    "aux_hidden_owner": ((BOARD, BOARD), np.dtype(np.int8)),
    "aux_hidden_army": ((BOARD, BOARD), np.dtype(np.int8)),
    "aux_hidden_mask": ((BOARD, BOARD), np.dtype(bool)),
    "aux_enemy_general": ((BOARD, BOARD), np.dtype(bool)),
    "aux_opponent_cell": ((BOARD, BOARD), np.dtype(bool)),
    "aux_opponent_cell_valid": ((), np.dtype(bool)),
    "aux_opponent_type": ((), np.dtype(np.int8)),
    "aux_next_owner": ((BOARD, BOARD), np.dtype(np.int8)),
    "aux_next_army_delta": ((BOARD, BOARD), np.dtype(np.int8)),
    "aux_next_army_delta_mask": ((BOARD, BOARD), np.dtype(bool)),
    "aux_capture_horizon": ((), np.dtype(np.int8)),
    "aux_hostile_arrival": ((), np.dtype(np.int8)),
    "aux_attack_margin": ((), np.dtype(np.int8)),
    "aux_returnable_mass": ((), np.dtype(np.int8)),
    "aux_stack_continuation": ((), np.dtype(np.int8)),
    "aux_stack_continuation_valid": ((), np.dtype(bool)),
    "aux_attack_defense": ((), np.dtype(np.int8)),
}

# Spatial fields rotate/flip with the board under D4; scalars are invariant.
AUX_SPATIAL_FIELDS = (
    "aux_hidden_owner",
    "aux_hidden_army",
    "aux_hidden_mask",
    "aux_enemy_general",
    "aux_opponent_cell",
    "aux_next_owner",
    "aux_next_army_delta",
    "aux_next_army_delta_mask",
)


class AuxLabelError(ValueError):
    """A compact trajectory violated the auxiliary labeling contract."""


def _visible(mine: np.ndarray) -> np.ndarray:
    """Exact numpy replica of the engine's 3x3 visibility dilation."""

    padded = np.pad(mine.astype(bool), 1, mode="constant", constant_values=False)
    height, width = mine.shape
    result = np.zeros_like(mine, dtype=bool)
    for row_delta in (0, 1, 2):
        for col_delta in (0, 1, 2):
            result |= padded[
                row_delta : row_delta + height,
                col_delta : col_delta + width,
            ]
    return result


def _distance_from(source: np.ndarray, passable: np.ndarray) -> np.ndarray:
    """Four-neighbor BFS distance; unreachable cells stay at UNREACHABLE."""

    if source.shape != passable.shape:
        raise AuxLabelError("distance source/passable shape mismatch")
    distance = np.full(source.shape, UNREACHABLE, np.int32)
    frontier = source & passable
    step = 0
    while frontier.any():
        distance[frontier] = step
        reached = distance != UNREACHABLE
        spread = np.zeros_like(frontier)
        spread[1:, :] |= frontier[:-1, :]
        spread[:-1, :] |= frontier[1:, :]
        spread[:, 1:] |= frontier[:, :-1]
        spread[:, :-1] |= frontier[:, 1:]
        frontier = spread & passable & ~reached
        step += 1
    return distance


def _horizon_bin(turns: int) -> int:
    """Bin a nonnegative arrival/capture horizon; UNREACHABLE shares bin 15."""

    if turns >= UNREACHABLE:
        return HORIZON_BINS - 1
    return int(np.searchsorted(HORIZON_BIN_EDGES, turns, side="left"))


def _signed_margin_bin(margin: int) -> int:
    """Symmetric signed log2 bins with bin 8 reserved for an exact zero."""

    if margin == 0:
        return MARGIN_BINS // 2
    magnitude = min(7, int(np.ceil(np.log2(abs(margin) + 1))))
    return int(np.clip(MARGIN_BINS // 2 + np.sign(margin) * magnitude, 0, MARGIN_BINS - 1))


def _mass_bin(mass: int) -> int:
    if mass <= 0:
        return 0
    return min(MASS_BINS - 1, int(np.ceil(np.log2(mass + 1))))


def _engine_kind_to_type(kind: int) -> int:
    if kind == P.ENGINE_KIND_MOVE:
        return P.TYPE_MOVE
    if kind == P.ENGINE_KIND_BUILD:
        return P.TYPE_BUILD
    return P.TYPE_PASS


def _empty_targets(count: int) -> dict[str, np.ndarray]:
    return {
        name: np.zeros((count, *tail), dtype)
        for name, (tail, dtype) in AUX_TARGET_FIELDS.items()
    }


def compute_aux_targets(
    compact: Mapping[str, Any],
    seat: int,
    ticks: Sequence[int],
) -> dict[str, np.ndarray]:
    """Label every requested pre-terminal tick from the omniscient compact.

    Distance semantics: four-neighbor BFS over non-mountain cells, one turn
    per step.  Structures are treated as passable, so arrival times are exact
    for open terrain and a lower bound through uncaptured castles; both
    attacker and defender quantities use the same metric.
    """

    if seat not in (0, 1):
        raise AuxLabelError("seat must be zero or one")
    selected = [int(tick) for tick in ticks]
    total = len(compact["armies"])
    if not selected:
        raise AuxLabelError("aux ticks must not be empty")
    if min(selected) < 0 or max(selected) >= total - 1:
        raise AuxLabelError("aux ticks must precede the terminal state")

    armies = np.asarray(compact["armies"], np.int32)
    owners = np.asarray(compact["owners"], np.int32)
    mountains = np.asarray(compact["mountains"], bool)
    actions = np.asarray(compact["actions"], np.int32)
    # Both seats record their real engine action at every pre-terminal tick;
    # only the terminal row is undefined, and no read below touches it.
    if actions.shape[0] != total:
        raise AuxLabelError("compact actions must cover every recorded state")
    generals = np.asarray(compact["generals"], np.int32)
    if generals.shape != (2, 2):
        raise AuxLabelError("compact generals must give one cell per seat")
    height, width = mountains.shape
    if height > BOARD or width > BOARD:
        raise AuxLabelError("auxiliary labels require boards within the 21x21 canvas")
    # Native-board geometry; spatial targets are written into the top-left of
    # the 21x21 canvas, matching the bottom/right actor-input padding, and
    # padded cells stay excluded through their False masks.
    passable = ~mountains
    opponent = 1 - seat
    own_general = (int(generals[seat][0]), int(generals[seat][1]))
    enemy_general = (int(generals[opponent][0]), int(generals[opponent][1]))

    own_general_source = np.zeros((height, width), bool)
    own_general_source[own_general] = True
    distance_to_own_general = _distance_from(own_general_source, passable)
    enemy_general_source = np.zeros((height, width), bool)
    enemy_general_source[enemy_general] = True
    distance_to_enemy_general = _distance_from(enemy_general_source, passable)

    # First future tick at which the own general cell stops being owned by
    # this seat; UNREACHABLE when that never happens in the recorded game.
    general_owner_series = owners[:, own_general[0], own_general[1]]
    targets = _empty_targets(len(selected))

    for index, tick in enumerate(selected):
        owner_now = owners[tick]
        army_now = armies[tick]
        owner_next = owners[tick + 1]
        army_next = armies[tick + 1]
        mine_now = owner_now == seat
        mine_next = owner_next == seat
        enemy_now = owner_now == opponent
        visible_now = _visible(mine_now)
        visible_next = _visible(mine_next)

        hidden = ~visible_now & passable
        hidden_owner = np.zeros((height, width), np.int8)
        hidden_owner[owner_now == seat] = 1
        hidden_owner[owner_now == opponent] = 2
        targets["aux_hidden_owner"][index, :height, :width] = hidden_owner
        army_bins = np.minimum(
            HIDDEN_ARMY_BINS - 1,
            np.ceil(np.log2(np.maximum(army_now, 0) + 1.0)).astype(np.int64),
        ).astype(np.int8)
        targets["aux_hidden_army"][index, :height, :width] = np.where(
            hidden, army_bins, 0
        )
        targets["aux_hidden_mask"][index, :height, :width] = hidden

        targets["aux_enemy_general"][index][enemy_general] = True

        opponent_action = actions[tick, opponent]
        opponent_kind = int(opponent_action[0])
        targets["aux_opponent_type"][index] = _engine_kind_to_type(opponent_kind)
        if opponent_kind in (P.ENGINE_KIND_MOVE, P.ENGINE_KIND_BUILD):
            row, col = int(opponent_action[1]), int(opponent_action[2])
            if 0 <= row < height and 0 <= col < width:
                targets["aux_opponent_cell"][index][row, col] = True
                targets["aux_opponent_cell_valid"][index] = True

        next_owner = np.zeros((height, width), np.int8)
        next_owner[visible_next & (owner_next == seat)] = 2
        next_owner[visible_next & (owner_next == opponent)] = 3
        next_owner[visible_next & (owner_next < 0)] = 1
        targets["aux_next_owner"][index, :height, :width] = next_owner
        delta_mask = visible_now & visible_next
        difference = army_next.astype(np.int64) - army_now.astype(np.int64)
        delta_bins = np.select(
            (
                difference <= -8,
                difference < 0,
                difference == 0,
                difference < 8,
            ),
            (0, 1, 2, 3),
            default=4,
        ).astype(np.int8)
        targets["aux_next_army_delta"][index, :height, :width] = np.where(
            delta_mask, delta_bins, 0
        )
        targets["aux_next_army_delta_mask"][index, :height, :width] = delta_mask

        future = general_owner_series[tick + 1 :] != seat
        capture_offsets = np.flatnonzero(future)
        capture_horizon = (
            int(capture_offsets[0]) + 1 if capture_offsets.size else UNREACHABLE
        )
        targets["aux_capture_horizon"][index] = _horizon_bin(capture_horizon)

        mobile_enemy = enemy_now & (army_now >= 2)
        if mobile_enemy.any():
            hostile_arrival = int(distance_to_own_general[mobile_enemy].min())
        else:
            hostile_arrival = UNREACHABLE
        targets["aux_hostile_arrival"][index] = _horizon_bin(hostile_arrival)

        own_mass = np.where(mine_now, np.maximum(army_now - 1, 0), 0)
        returnable = int(
            own_mass[distance_to_own_general < hostile_arrival].sum()
        )
        targets["aux_returnable_mass"][index] = _mass_bin(returnable)

        if hostile_arrival >= UNREACHABLE:
            attack_mass = 0
        else:
            window = mobile_enemy & (
                distance_to_own_general <= hostile_arrival + 2
            )
            attack_mass = int((army_now[window] - 1).max()) if window.any() else 0
        margin = attack_mass - returnable
        targets["aux_attack_margin"][index] = _signed_margin_bin(margin)

        mobile_own = mine_now & (army_now >= 2)
        if mobile_own.any():
            own_arrival = int(distance_to_enemy_general[mobile_own].min())
        else:
            own_arrival = UNREACHABLE
        if own_arrival < hostile_arrival:
            attack_defense = 0
        elif own_arrival == hostile_arrival:
            attack_defense = 1
        else:
            attack_defense = 2
        targets["aux_attack_defense"][index] = attack_defense

        own_action = actions[tick, seat]
        # The successor row must itself be pre-terminal: the terminal compact
        # state records no action, and a zero-filled row would decode as
        # "move at (0, 0)" because ENGINE_KIND_MOVE == 0.
        if int(own_action[0]) == P.ENGINE_KIND_MOVE and tick + 1 < total - 1:
            row, col, direction = (
                int(own_action[1]),
                int(own_action[2]),
                int(own_action[3]),
            )
            if 0 <= direction < len(_DIRS):
                destination = (
                    row + int(_DIRS[direction][0]),
                    col + int(_DIRS[direction][1]),
                )
                next_action = actions[tick + 1, seat]
                continues = (
                    int(next_action[0]) == P.ENGINE_KIND_MOVE
                    and int(next_action[1]) == destination[0]
                    and int(next_action[2]) == destination[1]
                )
                targets["aux_stack_continuation"][index] = int(continues)
                targets["aux_stack_continuation_valid"][index] = True

    return targets


def validate_aux_targets(targets: Mapping[str, np.ndarray], count: int) -> None:
    """Reject shape/dtype/range drift before targets enter a store shard."""

    if set(targets) != set(AUX_TARGET_FIELDS):
        raise AuxLabelError("aux target fields mismatch")
    limits = {
        "aux_hidden_owner": HIDDEN_OWNER_CLASSES,
        "aux_hidden_army": HIDDEN_ARMY_BINS,
        "aux_opponent_type": len(P.TYPE_NAMES),
        "aux_next_owner": NEXT_OWNER_CLASSES,
        "aux_next_army_delta": NEXT_ARMY_DELTA_BINS,
        "aux_capture_horizon": HORIZON_BINS,
        "aux_hostile_arrival": HORIZON_BINS,
        "aux_attack_margin": MARGIN_BINS,
        "aux_returnable_mass": MASS_BINS,
        "aux_stack_continuation": 2,
        "aux_attack_defense": ATTACK_DEFENSE_CLASSES,
    }
    for name, (tail, dtype) in AUX_TARGET_FIELDS.items():
        value = np.asarray(targets[name])
        if value.shape != (count, *tail):
            raise AuxLabelError(f"aux target {name} shape mismatch")
        if value.dtype != dtype:
            raise AuxLabelError(f"aux target {name} dtype mismatch")
        limit = limits.get(name)
        if limit is not None and (value.min() < 0 or value.max() >= limit):
            raise AuxLabelError(f"aux target {name} exceeds its class range")


class AuxTargets(NamedTuple):
    """One device batch of auxiliary targets in plan (canonical+D4) order."""

    hidden_owner: Any
    hidden_army: Any
    hidden_mask: Any
    enemy_general: Any
    opponent_cell: Any
    opponent_cell_valid: Any
    opponent_type: Any
    next_owner: Any
    next_army_delta: Any
    next_army_delta_mask: Any
    capture_horizon: Any
    hostile_arrival: Any
    attack_margin: Any
    returnable_mass: Any
    stack_continuation: Any
    stack_continuation_valid: Any
    attack_defense: Any


_FIELD_TO_MEMBER = {
    "aux_hidden_owner": "hidden_owner",
    "aux_hidden_army": "hidden_army",
    "aux_hidden_mask": "hidden_mask",
    "aux_enemy_general": "enemy_general",
    "aux_opponent_cell": "opponent_cell",
    "aux_opponent_cell_valid": "opponent_cell_valid",
    "aux_opponent_type": "opponent_type",
    "aux_next_owner": "next_owner",
    "aux_next_army_delta": "next_army_delta",
    "aux_next_army_delta_mask": "next_army_delta_mask",
    "aux_capture_horizon": "capture_horizon",
    "aux_hostile_arrival": "hostile_arrival",
    "aux_attack_margin": "attack_margin",
    "aux_returnable_mass": "returnable_mass",
    "aux_stack_continuation": "stack_continuation",
    "aux_stack_continuation_valid": "stack_continuation_valid",
    "aux_attack_defense": "attack_defense",
}


def aux_targets_member_name(field: str) -> str:
    return _FIELD_TO_MEMBER[field]


__all__ = [
    "AUX_LABELS_VERSION",
    "AUX_SPATIAL_FIELDS",
    "AUX_TARGET_FIELDS",
    "ATTACK_DEFENSE_CLASSES",
    "AuxLabelError",
    "AuxTargets",
    "HIDDEN_ARMY_BINS",
    "HIDDEN_OWNER_CLASSES",
    "HORIZON_BINS",
    "HORIZON_BIN_EDGES",
    "MARGIN_BINS",
    "MASS_BINS",
    "NEXT_ARMY_DELTA_BINS",
    "NEXT_OWNER_CLASSES",
    "UNREACHABLE",
    "aux_targets_member_name",
    "compute_aux_targets",
    "validate_aux_targets",
]
