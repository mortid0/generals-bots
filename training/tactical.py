"""Exact one-tick tactical oracle for the competition rules.

The tactical layer is deliberately small and bounded.  For each seat it
considers only actions that can change an immediate general outcome:

* a legal move onto the enemy general;
* a legal chase onto the source of such a move;
* before deathtouch, a legal reinforcement of a threatened general;
* pass; and
* the actor's proposed action (so a quiet position is left alone).

There are at most 49 rule actions per seat (pass, eight general attacks,
32 source chases, and eight general reinforcements), plus the actor fallback.
Every opponent response in that set is evaluated and actions are ranked by
their worst result as required by Stage 9::

    forced win > game continues > forced draw > forced loss

The public oracle consumes an exact :class:`generals.core.game.GameState`.
That is intentional: it is the JAX/Python semantic reference for engine
parity and the later C++ port, not permission for a deployed actor to inspect
fog.  ``known_mask`` and ``enemy_general_known`` form the deployment boundary.
A wire actor must set ``known_mask`` only for cells whose current army and
owner are known (normally visible cells), and must only expose the remembered
enemy-general position after discovery.  Immediate sources around either
general are visible under the competition fog rules, so no stale army value is
needed.  If no *known* immediate finish exists, the legal actor fallback is
preserved.

Builds are legal actor fallbacks but are rewritten to canonical passes for
tactical outcome evaluation, matching modifier composition.  Applying the
build cost is unnecessary for this terminal-only oracle: a builder cannot
also move, cannot build on a general, and changing a non-general garrison
cannot create or prevent a general touch/capture by the sole remaining move.
The engine-parity tests nevertheless compare build joints against the full
build-then-deathtouch transition.

This module does not account for an environment truncation horizon.  It ranks
the deathtouch/base-engine result of the current tick and is intended for
ongoing competition states around the turn-800 tactical regime.
"""
from __future__ import annotations

from functools import lru_cache, partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from generals.core import game
from generals.modifiers import build_castles as bc
from training.tactical_version import TACTICAL_VERSION


ENGINE_KIND_MOVE = 0
ENGINE_KIND_PASS = 1
ENGINE_KIND_BUILD = 2
DEATHTOUCH_TURN = 800

LOSS = 0
DRAW = 1
CONTINUE = 2
WIN = 3

PASS = jnp.array([ENGINE_KIND_PASS, 0, 0, 0, 0], dtype=jnp.int32)

# Four adjacent sources, two split modes, for each relevant destination.
MAX_GENERAL_MOVES = 4 * 2
MAX_SOURCE_CHASES = 4 * MAX_GENERAL_MOVES
MAX_GENERAL_REINFORCEMENTS = 4 * 2
MAX_LOCAL_RULE_ACTIONS = (
    1 + MAX_GENERAL_MOVES + MAX_SOURCE_CHASES + MAX_GENERAL_REINFORCEMENTS
)
MAX_LOCAL_ACTIONS = MAX_LOCAL_RULE_ACTIONS + 1  # actor fallback


class LegalActionSet(NamedTuple):
    """Fixed-shape board action enumeration and its exact legality mask."""

    actions: jnp.ndarray  # (1 + 8*H*W [+ H*W], 5), canonical int32
    legal: jnp.ndarray  # matching leading dimension, bool


class LocalActionSet(NamedTuple):
    """Bounded tactical candidates for one seat."""

    actions: jnp.ndarray  # (MAX_LOCAL_ACTIONS, 5)
    valid: jnp.ndarray  # candidate slot is populated and legal/known
    finishes_if_unopposed: jnp.ndarray  # direct capture/touch candidate
    is_fallback: jnp.ndarray  # final slot when the fallback was unique/legal
    count: jnp.ndarray  # scalar int32
    overflow: jnp.ndarray  # defensive assertion; must always be false


class TacticalPrediction(NamedTuple):
    """Terminal prediction for one legal joint action."""

    winner: jnp.ndarray  # absolute seat, -1 for draw/continue
    is_done: jnp.ndarray  # distinguishes draw from continuing
    outcome: jnp.ndarray  # LOSS/DRAW/CONTINUE/WIN for ``perspective``
    touches: jnp.ndarray  # (2,) successful post-threshold touches
    captures: jnp.ndarray  # (2,) ordinary general captures this tick
    first_player: jnp.ndarray  # absolute seat resolved first


class TacticalDecision(NamedTuple):
    """Resolver result and compact diagnostics."""

    action: jnp.ndarray  # canonical, exact-legal engine action
    worst_outcome: jnp.ndarray  # minimax LOSS/DRAW/CONTINUE/WIN
    engaged: jnp.ndarray  # at least one locally known immediate finish exists
    overrode_fallback: jnp.ndarray
    own_candidate_count: jnp.ndarray
    opponent_candidate_count: jnp.ndarray


def _check_action_shape(action: jnp.ndarray) -> jnp.ndarray:
    action = jnp.asarray(action)
    if action.shape != (5,):
        raise ValueError(f"action must have shape (5,), got {action.shape}")
    if not jnp.issubdtype(action.dtype, jnp.integer):
        raise ValueError(f"action must have integer dtype, got {action.dtype}")
    return action.astype(jnp.int32)


def _check_actions_shape(actions: jnp.ndarray) -> jnp.ndarray:
    actions = jnp.asarray(actions)
    if actions.shape != (2, 5):
        raise ValueError(f"joint actions must have shape (2, 5), got {actions.shape}")
    if not jnp.issubdtype(actions.dtype, jnp.integer):
        raise ValueError(f"actions must have integer dtype, got {actions.dtype}")
    return actions.astype(jnp.int32)


def canonicalize_action(action: jnp.ndarray) -> jnp.ndarray:
    """Canonicalize ignored fields without turning malformed input legal."""
    action = _check_action_shape(action)
    kind, row, col, direction, split = action
    move = jnp.stack([jnp.int32(0), row, col, direction, split])
    build = jnp.stack(
        [jnp.int32(2), row, col, jnp.int32(0), jnp.int32(0)]
    )
    return jnp.where(
        kind == ENGINE_KIND_PASS,
        PASS,
        jnp.where(kind == ENGINE_KIND_BUILD, build, move),
    ).astype(jnp.int32)


def _action_legality(
    state: game.GameState,
    seat,
    actions: jnp.ndarray,
    build_legal: jnp.ndarray,
    *,
    build_enabled: bool,
) -> jnp.ndarray:
    """Vectorized structural and live-board legality for ``(..., 5)``."""
    actions = jnp.asarray(actions, dtype=jnp.int32)
    height, width = state.armies.shape
    kind = actions[..., 0]
    row = actions[..., 1]
    col = actions[..., 2]
    direction = actions[..., 3]
    split = actions[..., 4]

    source_in_bounds = (
        (row >= 0) & (row < height) & (col >= 0) & (col < width)
    )
    direction_ok = (direction >= 0) & (direction < 4)
    split_ok = (split >= 0) & (split < 2)
    safe_row = jnp.clip(row, 0, height - 1)
    safe_col = jnp.clip(col, 0, width - 1)
    safe_direction = jnp.clip(direction, 0, 3)
    destination = jnp.stack([safe_row, safe_col], axis=-1) + game.DIRECTIONS[
        safe_direction
    ]
    dest_row, dest_col = destination[..., 0], destination[..., 1]
    destination_in_bounds = (
        (dest_row >= 0)
        & (dest_row < height)
        & (dest_col >= 0)
        & (dest_col < width)
    )
    safe_dest_row = jnp.clip(dest_row, 0, height - 1)
    safe_dest_col = jnp.clip(dest_col, 0, width - 1)

    source_army = state.armies[safe_row, safe_col]
    moved = jnp.where(split == 1, source_army // 2, source_army - 1)
    moved = jnp.maximum(0, jnp.minimum(moved, source_army - 1))
    move_legal = (
        (kind == ENGINE_KIND_MOVE)
        & source_in_bounds
        & direction_ok
        & split_ok
        & destination_in_bounds
        & state.ownership[seat, safe_row, safe_col]
        & (moved > 0)
        & state.passable[safe_dest_row, safe_dest_col]
        & (state.winner < 0)
    )

    build_ok = (
        (kind == ENGINE_KIND_BUILD)
        & source_in_bounds
        & build_legal[safe_row, safe_col]
        & jnp.asarray(build_enabled, dtype=jnp.bool_)
    )
    return (kind == ENGINE_KIND_PASS) | move_legal | build_ok


def is_action_legal(
    state: game.GameState,
    seat,
    action: jnp.ndarray,
    *,
    build_enabled: bool = True,
) -> jnp.ndarray:
    """Return exact competition legality for one actor action.

    Pass ignores auxiliary fields, build ignores direction/split, and moves
    require the declared wire ranges as well as the live engine predicate.
    """
    action = _check_action_shape(action)
    build_legal = (
        bc.legal_build_mask(state, seat)
        if build_enabled
        else jnp.zeros_like(state.armies, dtype=jnp.bool_)
    )
    return _action_legality(
        state, seat, action, build_legal, build_enabled=build_enabled
    )


@lru_cache(maxsize=None)
def _canonical_candidates(
    height: int, width: int, include_builds: bool
) -> tuple[tuple[int, int, int, int, int], ...]:
    """Return immutable host values so the cache never retains a JAX tracer."""
    actions: list[list[int]] = [[ENGINE_KIND_PASS, 0, 0, 0, 0]]
    for split in range(2):
        for direction in range(4):
            for row in range(height):
                for col in range(width):
                    actions.append(
                        [ENGINE_KIND_MOVE, row, col, direction, split]
                    )
    if include_builds:
        for row in range(height):
            for col in range(width):
                actions.append([ENGINE_KIND_BUILD, row, col, 0, 0])
    return tuple(tuple(action) for action in actions)


def enumerate_legal_actions(
    state: game.GameState,
    seat,
    *,
    include_builds: bool = True,
) -> LegalActionSet:
    """Enumerate pass and every canonical engine-legal move/build action."""
    height, width = state.armies.shape
    actions = jnp.asarray(
        _canonical_candidates(height, width, include_builds),
        dtype=jnp.int32,
    )
    build_legal = (
        bc.legal_build_mask(state, seat)
        if include_builds
        else jnp.zeros_like(state.armies, dtype=jnp.bool_)
    )
    legal = _action_legality(
        state,
        seat,
        actions,
        build_legal,
        build_enabled=include_builds,
    )
    return LegalActionSet(actions=actions, legal=legal)


def _rewrite_builds_as_pass(
    actions: jnp.ndarray, *, build_enabled: bool
) -> jnp.ndarray:
    if not build_enabled:
        return actions
    builds = (actions[:, 0] == ENGINE_KIND_BUILD)[:, None]
    return jnp.where(builds, PASS[None, :], actions)


def _executes_onto_enemy_general(
    state: game.GameState, seat, action: jnp.ndarray
) -> jnp.ndarray:
    """Independent mirror of the deathtouch move-validity event."""
    height, width = state.armies.shape
    kind, row, col, direction, split = action
    source_in_bounds = (
        (row >= 0) & (row < height) & (col >= 0) & (col < width)
    )
    safe_row = jnp.clip(row, 0, height - 1)
    safe_col = jnp.clip(col, 0, width - 1)
    safe_direction = jnp.clip(direction, 0, 3)
    direction_ok = (direction >= 0) & (direction < 4)
    split_ok = (split >= 0) & (split < 2)
    dest = jnp.stack([safe_row, safe_col]) + game.DIRECTIONS[safe_direction]
    dest_row, dest_col = dest
    dest_in_bounds = (
        (dest_row >= 0)
        & (dest_row < height)
        & (dest_col >= 0)
        & (dest_col < width)
    )
    safe_dest_row = jnp.clip(dest_row, 0, height - 1)
    safe_dest_col = jnp.clip(dest_col, 0, width - 1)
    source_army = state.armies[safe_row, safe_col]
    moved = jnp.where(split == 1, source_army // 2, source_army - 1)
    moved = jnp.maximum(0, jnp.minimum(moved, source_army - 1))
    enemy_general = state.general_positions[1 - seat]
    valid = (
        (kind == ENGINE_KIND_MOVE)
        & source_in_bounds
        & direction_ok
        & split_ok
        & dest_in_bounds
        & state.ownership[seat, safe_row, safe_col]
        & (moved > 0)
        & state.passable[safe_dest_row, safe_dest_col]
    )
    return (
        valid
        & (dest_row == enemy_general[0])
        & (dest_col == enemy_general[1])
    )


@partial(jax.jit, static_argnames=("deathtouch_turn", "build_enabled"))
def predict_joint_outcome(
    state: game.GameState,
    actions: jnp.ndarray,
    perspective,
    *,
    deathtouch_turn: int = DEATHTOUCH_TURN,
    build_enabled: bool = True,
) -> TacticalPrediction:
    """Predict the exact terminal result of one locally legal joint action.

    The transition sequencing is independent of ``deathtouch.step``: it
    rewrites builds, evaluates/executes the first mover, then evaluates and
    executes the second mover.  It shares only the base engine's action
    execution and move-order primitives, which are the mechanics the tactical
    C++ port must mirror.
    """
    actions = _check_actions_shape(actions)
    actions = _rewrite_builds_as_pass(actions, build_enabled=build_enabled)
    active = (state.winner < 0) & (state.time >= deathtouch_turn)

    first = game._determine_move_order(state, actions)
    second = 1 - first
    first_touch = _executes_onto_enemy_general(
        state, first, actions[first]
    ) & active
    middle = game.execute_action(state, first, actions[first])
    second_touch = _executes_onto_enemy_general(
        middle, second, actions[second]
    ) & active
    final = game.execute_action(middle, second, actions[second])

    first_capture = (
        (state.winner < 0)
        & (middle.winner == first)
        & (middle.winner != state.winner)
    )
    second_capture = (
        (state.winner < 0)
        & (final.winner == second)
        & (final.winner != middle.winner)
    )

    touches = jnp.zeros((2,), dtype=jnp.bool_).at[first].set(first_touch)
    touches = touches.at[second].set(second_touch)
    captures = jnp.zeros((2,), dtype=jnp.bool_).at[first].set(first_capture)
    captures = captures.at[second].set(second_capture)

    both = jnp.all(touches) | jnp.all(captures)
    exactly_one_touch = jnp.logical_xor(touches[0], touches[1]) & ~jnp.all(
        captures
    )
    toucher = jnp.where(touches[0], jnp.int32(0), jnp.int32(1))
    winner = jnp.where(
        both,
        jnp.int32(-1),
        jnp.where(exactly_one_touch, toucher, final.winner),
    ).astype(jnp.int32)
    is_done = both | (winner >= 0)
    outcome = jnp.where(
        ~is_done,
        jnp.int32(CONTINUE),
        jnp.where(
            winner < 0,
            jnp.int32(DRAW),
            jnp.where(
                winner == perspective, jnp.int32(WIN), jnp.int32(LOSS)
            ),
        ),
    )
    return TacticalPrediction(
        winner=winner,
        is_done=is_done,
        outcome=outcome,
        touches=touches,
        captures=captures,
        first_player=first.astype(jnp.int32),
    )


def _move_metadata(state: game.GameState, actions: jnp.ndarray):
    height, width = state.armies.shape
    row = actions[:, 1]
    col = actions[:, 2]
    direction = actions[:, 3]
    split = actions[:, 4]
    safe_row = jnp.clip(row, 0, height - 1)
    safe_col = jnp.clip(col, 0, width - 1)
    safe_direction = jnp.clip(direction, 0, 3)
    destination = jnp.stack([safe_row, safe_col], axis=-1) + game.DIRECTIONS[
        safe_direction
    ]
    safe_dest_row = jnp.clip(destination[:, 0], 0, height - 1)
    safe_dest_col = jnp.clip(destination[:, 1], 0, width - 1)
    source_army = state.armies[safe_row, safe_col]
    moved = jnp.where(split == 1, source_army // 2, source_army - 1)
    moved = jnp.maximum(0, jnp.minimum(moved, source_army - 1))
    return (
        safe_row,
        safe_col,
        destination,
        safe_dest_row,
        safe_dest_col,
        moved,
    )


def _finishing_source_mask(
    state: game.GameState,
    attacker,
    known_mask: jnp.ndarray,
    *,
    deathtouch_turn: int,
) -> jnp.ndarray:
    """Known sources with an all-but-one immediate general finish."""
    height, width = state.armies.shape
    defender = 1 - attacker
    target = state.general_positions[defender]
    rows = jnp.arange(height, dtype=jnp.int32)[:, None]
    cols = jnp.arange(width, dtype=jnp.int32)[None, :]
    adjacent = (jnp.abs(rows - target[0]) + jnp.abs(cols - target[1])) == 1
    target_row = jnp.clip(target[0], 0, height - 1)
    target_col = jnp.clip(target[1], 0, width - 1)
    target_known = known_mask[target_row, target_col]
    can_finish = (state.time >= deathtouch_turn) | (
        (state.armies - 1) > state.armies[target_row, target_col]
    )
    return (
        state.ownership[attacker]
        & (state.armies > 1)
        & adjacent
        & known_mask
        & target_known
        & can_finish
        & (state.winner < 0)
    )


def enumerate_local_actions(
    state: game.GameState,
    seat,
    fallback_action: jnp.ndarray = PASS,
    *,
    known_mask: jnp.ndarray | None = None,
    enemy_general_known=True,
    deathtouch_turn: int = DEATHTOUCH_TURN,
    build_enabled: bool = True,
) -> LocalActionSet:
    """Build the bounded, known tactical action set for one seat."""
    fallback_action = _check_action_shape(fallback_action)
    height, width = state.armies.shape
    if known_mask is None:
        known_mask = jnp.ones((height, width), dtype=jnp.bool_)
    else:
        known_mask = jnp.asarray(known_mask, dtype=jnp.bool_)
        if known_mask.shape != (height, width):
            raise ValueError(
                "known_mask must match the board shape; "
                f"got {known_mask.shape} and {(height, width)}"
            )

    full = enumerate_legal_actions(state, seat, include_builds=False)
    actions = full.actions
    is_move = actions[:, 0] == ENGINE_KIND_MOVE
    (
        source_row,
        source_col,
        destination,
        dest_row,
        dest_col,
        moved,
    ) = _move_metadata(state, actions)
    source_known = known_mask[source_row, source_col]
    destination_known = known_mask[dest_row, dest_col]
    known_move = is_move & source_known & destination_known

    enemy_general = state.general_positions[1 - seat]
    own_general = state.general_positions[seat]
    direct = (
        known_move
        & jnp.asarray(enemy_general_known, dtype=jnp.bool_)
        & (destination[:, 0] == enemy_general[0])
        & (destination[:, 1] == enemy_general[1])
    )
    enemy_sources = _finishing_source_mask(
        state,
        1 - seat,
        known_mask,
        deathtouch_turn=deathtouch_turn,
    )
    chase = known_move & enemy_sources[dest_row, dest_col]
    reinforce = (
        known_move
        & (state.time < deathtouch_turn)
        & jnp.any(enemy_sources)
        & (destination[:, 0] == own_general[0])
        & (destination[:, 1] == own_general[1])
    )

    enemy_row = jnp.clip(enemy_general[0], 0, height - 1)
    enemy_col = jnp.clip(enemy_general[1], 0, width - 1)
    direct_finish = direct & (
        (state.time >= deathtouch_turn)
        | (moved > state.armies[enemy_row, enemy_col])
    )
    rule_mask = full.legal & (
        (actions[:, 0] == ENGINE_KIND_PASS)
        | direct_finish
        | chase
        | reinforce
    )
    rule_count = jnp.sum(rule_mask, dtype=jnp.int32)
    overflow = rule_count > MAX_LOCAL_RULE_ACTIONS
    indices = jnp.nonzero(
        rule_mask, size=MAX_LOCAL_RULE_ACTIONS, fill_value=0
    )[0]
    slots = jnp.arange(MAX_LOCAL_RULE_ACTIONS, dtype=jnp.int32)
    rule_valid = slots < rule_count
    packed_actions = actions[indices]
    packed_finish = direct_finish[indices] & rule_valid

    canonical_fallback = canonicalize_action(fallback_action)
    fallback_legal = is_action_legal(
        state, seat, fallback_action, build_enabled=build_enabled
    )
    safe_fallback = jnp.where(fallback_legal, canonical_fallback, PASS)
    duplicate = jnp.any(
        rule_valid
        & jnp.all(packed_actions == safe_fallback[None, :], axis=1)
    )
    add_fallback = fallback_legal & ~duplicate

    out_actions = jnp.concatenate(
        [packed_actions, safe_fallback[None, :]], axis=0
    )
    out_valid = jnp.concatenate([rule_valid, add_fallback[None]], axis=0)
    out_finish = jnp.concatenate(
        [packed_finish, jnp.zeros((1,), dtype=jnp.bool_)], axis=0
    )
    is_fallback = jnp.concatenate(
        [
            jnp.zeros((MAX_LOCAL_RULE_ACTIONS,), dtype=jnp.bool_),
            add_fallback[None],
        ],
        axis=0,
    )
    return LocalActionSet(
        actions=out_actions,
        valid=out_valid,
        finishes_if_unopposed=out_finish,
        is_fallback=is_fallback,
        count=rule_count + add_fallback.astype(jnp.int32),
        overflow=overflow,
    )


@partial(jax.jit, static_argnames=("deathtouch_turn", "build_enabled"))
def resolve_tactical_action(
    state: game.GameState,
    seat,
    fallback_action: jnp.ndarray,
    *,
    known_mask: jnp.ndarray | None = None,
    enemy_general_known=True,
    deathtouch_turn: int = DEATHTOUCH_TURN,
    build_enabled: bool = True,
) -> TacticalDecision:
    """Return the exact-legal one-tick minimax action for ``seat``.

    Ties prefer a direct finish, then the actor fallback, then the first
    canonical rule action.  The direct-finish preference implements the plan's
    "touch when it secures the best available outcome" rule without allowing
    it to outrank a defense whose worst case is survival rather than a draw.
    """
    fallback_action = _check_action_shape(fallback_action)
    if known_mask is None:
        known_mask = jnp.ones_like(state.armies, dtype=jnp.bool_)
    own = enumerate_local_actions(
        state,
        seat,
        fallback_action,
        known_mask=known_mask,
        enemy_general_known=enemy_general_known,
        deathtouch_turn=deathtouch_turn,
        build_enabled=build_enabled,
    )
    opponent = enumerate_local_actions(
        state,
        1 - seat,
        PASS,
        known_mask=known_mask,
        enemy_general_known=True,
        deathtouch_turn=deathtouch_turn,
        build_enabled=build_enabled,
    )

    def score_pair(own_action, opponent_action):
        joint = jnp.where(
            seat == 0,
            jnp.stack([own_action, opponent_action]),
            jnp.stack([opponent_action, own_action]),
        )
        return predict_joint_outcome(
            state,
            joint,
            seat,
            deathtouch_turn=deathtouch_turn,
            build_enabled=build_enabled,
        ).outcome

    outcomes = jax.vmap(
        lambda own_action: jax.vmap(
            lambda opponent_action: score_pair(own_action, opponent_action)
        )(opponent.actions)
    )(own.actions)
    # Invalid padded opponent slots are not responses; setting them to WIN
    # makes them neutral under the worst-case minimum.
    outcomes = jnp.where(opponent.valid[None, :], outcomes, jnp.int32(WIN))
    worst = jnp.min(outcomes, axis=1)
    worst = jnp.where(own.valid, worst, jnp.int32(-1))
    best = jnp.max(worst)
    best_mask = own.valid & (worst == best)

    preferred_finish = best_mask & own.finishes_if_unopposed
    preferred_fallback = best_mask & own.is_fallback
    choose_pool = jnp.where(
        jnp.any(preferred_finish),
        preferred_finish,
        jnp.where(jnp.any(preferred_fallback), preferred_fallback, best_mask),
    )
    chosen_index = jnp.argmax(choose_pool)

    fallback_legal = is_action_legal(
        state, seat, fallback_action, build_enabled=build_enabled
    )
    safe_fallback = jnp.where(
        fallback_legal, canonicalize_action(fallback_action), PASS
    )
    own_finish_exists = jnp.any(
        own.valid & own.finishes_if_unopposed
    )
    opponent_finish_exists = jnp.any(
        opponent.valid & opponent.finishes_if_unopposed
    )
    engaged = (
        (state.winner < 0)
        & (own_finish_exists | opponent_finish_exists)
        & ~own.overflow
        & ~opponent.overflow
    )
    chosen = jnp.where(engaged, own.actions[chosen_index], safe_fallback)
    chosen_worst = jnp.where(engaged, worst[chosen_index], jnp.int32(CONTINUE))
    return TacticalDecision(
        action=chosen.astype(jnp.int32),
        worst_outcome=chosen_worst.astype(jnp.int32),
        engaged=engaged,
        overrode_fallback=engaged & jnp.any(chosen != safe_fallback),
        own_candidate_count=own.count,
        opponent_candidate_count=opponent.count,
    )
