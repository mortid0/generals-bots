"""Focused parity and decision tests for the Stage 9 tactical oracle."""
from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from generals.core import game
from generals.core.env import GeneralsEnv
from generals.modifiers import build_castles as bc
from generals.modifiers import deathtouch as dt
from training import tactical as tactical


UP, DOWN, LEFT, RIGHT = range(4)
PASS = jnp.array([1, 0, 0, 0, 0], dtype=jnp.int32)


def move(row, col, direction, split=0):
    return jnp.array([0, row, col, direction, split], dtype=jnp.int32)


def build(row, col):
    return jnp.array([2, row, col, 0, 0], dtype=jnp.int32)


def board(time=800, size=6):
    grid = jnp.zeros((size, size), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[0, size - 1].set(2)
    return game.create_initial_state(grid)._replace(time=jnp.int32(time))


def give(state, seat, site, army):
    row, col = site
    ownership = state.ownership.at[:, row, col].set(False)
    ownership = ownership.at[seat, row, col].set(True)
    return state._replace(
        armies=state.armies.at[row, col].set(army),
        ownership=ownership,
        ownership_neutral=state.ownership_neutral.at[row, col].set(False),
    )


def composed_engine(state, actions):
    built, rewritten = bc.apply_build_actions(state, actions)
    return dt.step(built, rewritten, tactical.DEATHTOUCH_TURN)


def assert_prediction_matches_engine(state, actions, perspective=0):
    prediction = tactical.predict_joint_outcome(state, actions, perspective)
    _, info = composed_engine(state, actions)
    assert int(prediction.winner) == int(info.winner)
    assert bool(prediction.is_done) == bool(info.is_done)
    expected = (
        tactical.CONTINUE
        if not bool(info.is_done)
        else tactical.DRAW
        if int(info.winner) < 0
        else tactical.WIN
        if int(info.winner) == perspective
        else tactical.LOSS
    )
    assert int(prediction.outcome) == expected


def test_outcome_order_is_the_stage9_contract():
    assert (
        tactical.WIN
        > tactical.CONTINUE
        > tactical.DRAW
        > tactical.LOSS
    )


@pytest.mark.parametrize("time, expected", [(799, tactical.CONTINUE), (800, tactical.WIN)])
def test_touch_boundary_ignores_defending_general_army(time, expected):
    state = board(time=time)
    state = give(state, 0, (0, 4), 5)
    state = state._replace(armies=state.armies.at[0, 5].set(50))
    actions = jnp.stack([move(0, 4, RIGHT), PASS])
    prediction = tactical.predict_joint_outcome(state, actions, 0)
    assert int(prediction.outcome) == expected
    assert_prediction_matches_engine(state, actions)


@pytest.mark.parametrize(
    "defender_army, expected",
    [(10, tactical.CONTINUE), (5, tactical.CONTINUE), (3, tactical.WIN)],
)
def test_chase_source_capture_exact_one_and_two_survivors(
    defender_army, expected
):
    state = give(board(), 0, (0, 4), 5)
    state = give(state, 1, (1, 4), defender_army)
    actions = jnp.stack([move(0, 4, RIGHT), move(1, 4, UP)])
    prediction = tactical.predict_joint_outcome(state, actions, 0)
    assert int(prediction.outcome) == expected
    assert_prediction_matches_engine(state, actions)


@pytest.mark.parametrize("defender", [0, 1])
def test_head_on_exact_army_tie_obeys_seat_order(defender):
    """An exact mutual-chase tie goes to absolute seat zero first."""
    state = board(time=900)
    if defender == 0:
        state = state._replace(armies=state.armies.at[0, 0].set(10))
        state = give(state, 1, (0, 1), 10)
        actions = jnp.stack([move(0, 0, RIGHT), move(0, 1, LEFT)])
        expected_winner = -1  # defender P0 strips source to one first
    else:
        state = state._replace(armies=state.armies.at[0, 5].set(10))
        state = give(state, 0, (0, 4), 10)
        actions = jnp.stack([move(0, 4, RIGHT), move(0, 5, LEFT)])
        expected_winner = 0  # attacker P0 touches first
    prediction = tactical.predict_joint_outcome(state, actions, defender)
    assert int(prediction.winner) == expected_winner
    assert_prediction_matches_engine(state, actions, defender)


@pytest.mark.parametrize("time", [5, 799, 800, 900])
def test_mutual_general_capture_or_touch_is_a_draw(time):
    state = board(time=time)
    state = give(state, 0, (0, 4), 40)
    state = give(state, 1, (1, 0), 40)
    actions = jnp.stack([move(0, 4, RIGHT), move(1, 0, UP)])
    prediction = tactical.predict_joint_outcome(state, actions, 0)
    assert bool(prediction.is_done)
    assert int(prediction.outcome) == tactical.DRAW
    assert_prediction_matches_engine(state, actions)


def test_build_is_rewritten_to_pass_not_misread_as_touch():
    state = give(board(time=900), 0, (0, 4), 80)
    actions = jnp.stack([build(0, 4), PASS])
    prediction = tactical.predict_joint_outcome(state, actions, 0)
    assert int(prediction.outcome) == tactical.CONTINUE
    assert not bool(prediction.touches[0])
    assert_prediction_matches_engine(state, actions)


@pytest.mark.parametrize("time", [799, 800])
@pytest.mark.parametrize("attacker", [0, 1])
def test_single_normal_general_capture_matches_engine_for_both_seats(
    time, attacker
):
    """A real capture remains a win on either side of the touch boundary."""
    state = board(time=time)
    if attacker == 0:
        state = give(state, 0, (0, 4), 100)
        state = state._replace(armies=state.armies.at[0, 5].set(3))
        actions = jnp.stack([move(0, 4, RIGHT), PASS])
    else:
        state = give(state, 1, (0, 1), 100)
        state = state._replace(armies=state.armies.at[0, 0].set(3))
        actions = jnp.stack([PASS, move(0, 1, LEFT)])
    prediction = tactical.predict_joint_outcome(state, actions, attacker)
    assert bool(prediction.is_done)
    assert int(prediction.winner) == attacker
    assert int(prediction.outcome) == tactical.WIN
    assert_prediction_matches_engine(state, actions, attacker)


@pytest.mark.parametrize("attacker", [0, 1])
@pytest.mark.parametrize("invalidity", ["one_army", "wrong_owner"])
def test_invalid_general_moves_never_become_touches(attacker, invalidity):
    """Mirror both invalid-source cases from ``test_deathtouch.py``."""
    state = board(time=900)
    if attacker == 0:
        source = (0, 4)
        action = move(0, 4, RIGHT)
    else:
        source = (0, 1)
        action = move(0, 1, LEFT)
    owner = attacker if invalidity == "one_army" else 1 - attacker
    army = 1 if invalidity == "one_army" else 9
    state = give(state, owner, source, army)
    actions = (
        jnp.stack([action, PASS])
        if attacker == 0
        else jnp.stack([PASS, action])
    )

    prediction = tactical.predict_joint_outcome(state, actions, attacker)
    assert not bool(prediction.touches[attacker])
    assert int(prediction.outcome) == tactical.CONTINUE
    assert_prediction_matches_engine(state, actions, attacker)


@pytest.mark.parametrize("time", [799, 800])
def test_quiet_contested_cell_uses_the_engine_smaller_army_order(time):
    """Mirror the nonterminal move-order edge at the tactical boundary."""
    state = board(time=time)
    state = give(state, 0, (2, 1), 25)
    state = give(state, 1, (2, 3), 40)
    state = state._replace(armies=state.armies.at[2, 2].set(20))
    actions = jnp.stack([move(2, 1, RIGHT), move(2, 3, LEFT)])

    prediction = tactical.predict_joint_outcome(state, actions, 0)
    final, info = composed_engine(state, actions)
    assert int(prediction.first_player) == 0
    assert int(prediction.outcome) == tactical.CONTINUE
    assert not bool(info.is_done)
    assert bool(final.ownership[1, 2, 2])
    # A 799 action advances to production turn 800 and adds one to the winner.
    assert int(final.armies[2, 2]) == 35 + int(time == 799)
    assert_prediction_matches_engine(state, actions)


@pytest.mark.parametrize("attacker", [0, 1])
def test_resolver_takes_an_unopposed_forced_touch_for_both_seats(attacker):
    state = board(time=800)
    if attacker == 0:
        state = give(state, 0, (0, 4), 5)
        expected = (0, 0, 4, RIGHT, 0)
    else:
        state = give(state, 1, (0, 1), 5)
        expected = (0, 0, 1, LEFT, 0)
    decision = tactical.resolve_tactical_action(state, attacker, PASS)
    assert bool(decision.engaged)
    assert int(decision.worst_outcome) == tactical.WIN
    assert tuple(map(int, decision.action)) == expected
    assert bool(tactical.is_action_legal(state, attacker, decision.action))


def test_direct_finish_wins_a_continue_tie_over_the_actor_fallback():
    """Pin the deliberately aggressive post-threshold tie-break."""
    state = give(board(time=800), 0, (0, 4), 5)
    state = give(state, 1, (1, 4), 10)
    state = give(state, 0, (3, 3), 80)
    fallback = build(3, 3)
    opponent = tactical.enumerate_local_actions(state, 1, PASS)
    outcomes = jax.vmap(
        lambda response: tactical.predict_joint_outcome(
            state, jnp.stack([fallback, response]), 0
        ).outcome
    )(opponent.actions)
    fallback_worst = jnp.min(
        jnp.where(opponent.valid, outcomes, tactical.WIN)
    )

    decision = tactical.resolve_tactical_action(state, 0, fallback)

    assert int(fallback_worst) == tactical.CONTINUE
    assert bool(decision.engaged)
    assert int(decision.worst_outcome) == tactical.CONTINUE
    assert tuple(map(int, decision.action)) == (0, 0, 4, RIGHT, 0)
    assert bool(decision.overrode_fallback)


@pytest.mark.parametrize("defender", [0, 1])
def test_third_cell_defense_beats_a_mutual_touch_draw_for_both_seats(
    defender,
):
    state = board(time=800)
    state = give(state, 0, (0, 4), 5)  # P0 can touch P1
    state = give(state, 1, (0, 1), 5)  # P1 can touch P0
    p0_touch = move(0, 4, RIGHT)
    p1_touch = move(0, 1, LEFT)
    if defender == 0:
        state = give(state, 0, (1, 1), 10)  # pure chase defense
        fallback = p0_touch
        expected = (0, 1, 1, UP, 0)
    else:
        state = give(state, 1, (1, 4), 10)  # mirrored pure chase
        fallback = p1_touch
        expected = (0, 1, 4, UP, 0)

    decision = tactical.resolve_tactical_action(state, defender, fallback)
    assert bool(decision.engaged)
    assert int(decision.worst_outcome) == tactical.CONTINUE
    assert tuple(map(int, decision.action)) == expected

    mutual = jnp.stack([p0_touch, p1_touch])
    defended = mutual.at[defender].set(decision.action)
    assert (
        int(tactical.predict_joint_outcome(state, mutual, defender).outcome)
        == tactical.DRAW
    )
    assert (
        int(tactical.predict_joint_outcome(state, defended, defender).outcome)
        == tactical.CONTINUE
    )


def test_quiet_position_preserves_legal_actor_build_and_sanitizes_illegal_fallback():
    state = give(board(time=800), 0, (3, 3), 80)
    legal_build = build(3, 3)
    quiet = tactical.resolve_tactical_action(state, 0, legal_build)
    assert not bool(quiet.engaged)
    assert jnp.array_equal(quiet.action, legal_build)
    assert bool(tactical.is_action_legal(state, 0, quiet.action))

    illegal = jnp.array([0, -5, 99, 8, 7], dtype=jnp.int32)
    safe = tactical.resolve_tactical_action(state, 0, illegal)
    assert not bool(safe.engaged)
    assert jnp.array_equal(safe.action, PASS)
    assert bool(tactical.is_action_legal(state, 0, safe.action))


def test_unknown_enemy_general_does_not_authorize_a_privileged_override():
    state = give(board(time=800), 0, (0, 4), 5)
    state = state._replace(armies=state.armies.at[0, 0].set(5))
    fallback = move(0, 0, DOWN)
    decision = tactical.resolve_tactical_action(
        state, 0, fallback, enemy_general_known=False
    )
    assert not bool(decision.engaged)
    assert jnp.array_equal(decision.action, fallback)


def test_legal_enumerator_is_exact_and_resolver_never_emits_illegal_action():
    state = board(time=800)
    state = give(state, 0, (0, 4), 5)
    state = give(state, 1, (0, 1), 5)
    state = give(state, 0, (1, 1), 10)
    state = give(state, 1, (1, 4), 10)
    state = give(state, 0, (3, 3), 80)

    for seat in (0, 1):
        enumerated = tactical.enumerate_legal_actions(state, seat)
        for action, legal in zip(enumerated.actions, enumerated.legal):
            assert bool(legal) == bool(
                tactical.is_action_legal(state, seat, action)
            )
        local = tactical.enumerate_local_actions(state, seat)
        assert not bool(local.overflow)
        decision = tactical.resolve_tactical_action(
            state,
            seat,
            jnp.array([9, -1, -1, -1, -1], dtype=jnp.int32),
        )
        assert bool(tactical.is_action_legal(state, seat, decision.action))


def _bounded_local_state(time, general_army, touch_army, defense_army):
    """One symmetric local state with every Stage 9 response family present."""
    state = board(time=time)
    state = state._replace(
        armies=state.armies.at[0, 0].set(general_army)
        .at[0, 5]
        .set(general_army)
    )
    # Each seat can finish directly and can launch its general head-on.
    state = give(state, 0, (0, 4), touch_army)
    state = give(state, 1, (0, 1), touch_army)
    # Pure third-cell chases onto the two immediate finish sources.
    state = give(state, 0, (1, 1), defense_army)
    state = give(state, 1, (1, 4), defense_army)
    # Pre-threshold reinforcement sources for both generals.
    state = give(state, 0, (1, 0), defense_army)
    state = give(state, 1, (1, 5), defense_army)
    # Exact-legal actor build fallbacks; their costs cannot affect a one-tick
    # general outcome and must therefore agree with canonical pass rewriting.
    state = give(state, 0, (3, 1), 80)
    state = give(state, 1, (3, 4), 80)
    return state


def _bounded_local_domain():
    """Return the single declared 54-state Stage 9 tactical domain."""
    values = tuple(
        itertools.product(
            (799, 800),
            (1, 2, 4),
            (1, 2, 4),
            (1, 2, 4),
        )
    )
    states = tuple(_bounded_local_state(*item) for item in values)
    assert len(states) == 54
    return values, states


def test_exhaustive_bounded_local_candidate_pairs_match_composed_engine():
    """Exhaust every resolver candidate pair on a declared finite domain.

    The 54 states are the complete product of turns ``{799, 800}`` and general,
    immediate-touch-source, and third-cell/reinforcement stacks ``{1, 2, 4}``.
    Both seats simultaneously have direct, head-on, pure-chase, reinforcement,
    pass, and valid-build-fallback opportunities.  For each state the test
    compares *every valid pair* emitted by ``enumerate_local_actions`` with the
    composed build-then-deathtouch engine.  Thus army ties, full/split moves,
    source capture/one-survivor/two-plus-survivor, mutual capture/touch, and both
    absolute seats are covered without a hand-picked action sample.
    """
    domain, states = _bounded_local_domain()
    batched_state = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
    build_fallback_0 = build(3, 1)
    build_fallback_1 = build(3, 4)

    @jax.jit
    def enumerate_both(batch):
        seat_0 = jax.vmap(
            lambda state: tactical.enumerate_local_actions(
                state, 0, build_fallback_0
            )
        )(batch)
        seat_1 = jax.vmap(
            lambda state: tactical.enumerate_local_actions(
                state, 1, build_fallback_1
            )
        )(batch)
        return seat_0, seat_1

    local_0, local_1 = enumerate_both(batched_state)
    assert not bool(jnp.any(local_0.overflow))
    assert not bool(jnp.any(local_1.overflow))

    def compare_pair(state, action_0, action_1):
        actions = jnp.stack([action_0, action_1])
        prediction = tactical.predict_joint_outcome(state, actions, 0)
        _, info = composed_engine(state, actions)
        return (
            prediction.winner,
            prediction.is_done,
            prediction.touches,
            prediction.captures,
            info.winner,
            info.is_done,
        )

    def compare_state(state, actions_0, actions_1):
        return jax.vmap(
            lambda action_0: jax.vmap(
                lambda action_1: compare_pair(state, action_0, action_1)
            )(actions_1)
        )(actions_0)

    results = jax.jit(jax.vmap(compare_state))(
        batched_state, local_0.actions, local_1.actions
    )
    jax.block_until_ready(results)
    (
        predicted_winner,
        predicted_done,
        touches,
        captures,
        engine_winner,
        engine_done,
    ) = map(np.asarray, results)
    valid = np.asarray(
        local_0.valid[:, :, None] & local_1.valid[:, None, :]
    )
    checked = int(np.count_nonzero(valid))
    assert checked == 1_283
    np.testing.assert_array_equal(
        predicted_winner[valid], engine_winner[valid]
    )
    np.testing.assert_array_equal(predicted_done[valid], engine_done[valid])

    turns = np.asarray([values[0] for values in domain], dtype=np.int32)
    assert np.any(
        valid
        & np.all(touches, axis=-1)
        & (turns[:, None, None] == 800)
    )
    assert np.any(
        valid & np.all(captures, axis=-1) & (turns[:, None, None] == 799)
    )
    action_kinds_0 = np.asarray(local_0.actions[:, :, 0])
    action_kinds_1 = np.asarray(local_1.actions[:, :, 0])
    build_pair = (
        (action_kinds_0[:, :, None] == tactical.ENGINE_KIND_BUILD)
        | (action_kinds_1[:, None, :] == tactical.ENGINE_KIND_BUILD)
    )
    assert np.any(valid & build_pair)


def test_bounded_opponent_candidates_are_minimax_complete():
    """Prove the bounded response set has the exact exhaustive worst case.

    This is deliberately not another predictor-parity check.  For both actor
    seats on every state in the declared 54-state domain, it runs the composed
    build-then-deathtouch engine for every exact-legal actor action crossed
    with every exact-legal opponent action.  The actor axis therefore covers
    every possible legal policy fallback, including pass, moves, and builds.
    It then proves that restricting only the opponent axis to the bounded
    local candidates preserves the worst engine outcome for every fallback.

    Together with the separate bounded-pair predictor parity test, this is the
    load-bearing completeness argument for the resolver's exact minimax.
    """
    _, states = _bounded_local_domain()
    scenario_states = states + states
    batched_state = jax.tree.map(
        lambda *xs: jnp.stack(xs), *scenario_states
    )
    seats = jnp.concatenate(
        [
            jnp.zeros((len(states),), dtype=jnp.int32),
            jnp.ones((len(states),), dtype=jnp.int32),
        ]
    )

    @jax.jit
    def enumerate_scenarios(batch, actor_seats):
        actor = jax.vmap(
            lambda state, seat: tactical.enumerate_legal_actions(state, seat)
        )(batch, actor_seats)
        opponent = jax.vmap(
            lambda state, seat: tactical.enumerate_legal_actions(
                state, 1 - seat
            )
        )(batch, actor_seats)
        bounded_opponent = jax.vmap(
            lambda state, seat: tactical.enumerate_local_actions(
                state, 1 - seat, PASS
            )
        )(batch, actor_seats)
        return actor, opponent, bounded_opponent

    actor, opponent, bounded_opponent = enumerate_scenarios(
        batched_state, seats
    )
    assert not bool(jnp.any(bounded_opponent.overflow))

    actor_counts = np.asarray(jnp.sum(actor.legal, axis=1), dtype=np.int32)
    opponent_counts = np.asarray(
        jnp.sum(opponent.legal, axis=1), dtype=np.int32
    )
    max_actor = int(np.max(actor_counts))
    max_opponent = int(np.max(opponent_counts))

    def pack_legal(action_set, counts, packed_size):
        indices = jax.jit(
            jax.vmap(
                lambda legal: jnp.nonzero(
                    legal, size=packed_size, fill_value=0
                )[0]
            )
        )(action_set.legal)
        actions = jax.vmap(lambda xs, take: xs[take])(
            action_set.actions, indices
        )
        valid = (
            jnp.arange(packed_size, dtype=jnp.int32)[None, :]
            < jnp.asarray(counts)[:, None]
        )
        return actions, valid

    actor_actions, actor_valid = pack_legal(
        actor, actor_counts, max_actor
    )
    opponent_actions, opponent_valid = pack_legal(
        opponent, opponent_counts, max_opponent
    )

    # Each exhaustive side really contains every wire-action family in every
    # scenario.  In particular, omitted opponent builds are tested rather than
    # assumed equivalent to the bounded set's canonical pass.
    for actions, valid in (
        (actor_actions, actor_valid),
        (opponent_actions, opponent_valid),
    ):
        kinds = np.asarray(actions[:, :, 0])
        valid_host = np.asarray(valid)
        for kind in (
            tactical.ENGINE_KIND_MOVE,
            tactical.ENGINE_KIND_PASS,
            tactical.ENGINE_KIND_BUILD,
        ):
            assert np.all(np.any(valid_host & (kinds == kind), axis=1))

    def engine_outcome(state, seat, actor_action, opponent_action):
        joint = jnp.where(
            seat == 0,
            jnp.stack([actor_action, opponent_action]),
            jnp.stack([opponent_action, actor_action]),
        )
        _, info = composed_engine(state, joint)
        return jnp.where(
            ~info.is_done,
            jnp.int32(tactical.CONTINUE),
            jnp.where(
                info.winner < 0,
                jnp.int32(tactical.DRAW),
                jnp.where(
                    info.winner == seat,
                    jnp.int32(tactical.WIN),
                    jnp.int32(tactical.LOSS),
                ),
            ),
        )

    def evaluate_scenario(inputs):
        state, seat, all_actor_actions, all_opponent_actions = inputs
        return jax.vmap(
            lambda actor_action: jax.vmap(
                lambda opponent_action: engine_outcome(
                    state, seat, actor_action, opponent_action
                )
            )(all_opponent_actions)
        )(all_actor_actions)

    @jax.jit
    def evaluate_all(batch, actor_seats, actor_batch, opponent_batch):
        # Sequential scenario mapping bounds peak memory while each scenario's
        # exact action cross-product remains vectorized on CPU.
        return jax.lax.map(
            evaluate_scenario,
            (batch, actor_seats, actor_batch, opponent_batch),
        )

    exhaustive_outcomes = evaluate_all(
        batched_state, seats, actor_actions, opponent_actions
    )
    jax.block_until_ready(exhaustive_outcomes)

    # Every bounded response must be one of the exact-legal responses.  Gather
    # its already-computed engine outcome from the exhaustive matrix so the
    # assertion compares response spaces, not two transition implementations.
    bounded_matches = (
        jnp.all(
            bounded_opponent.actions[:, :, None, :]
            == opponent_actions[:, None, :, :],
            axis=-1,
        )
        & opponent_valid[:, None, :]
    )
    match_counts = np.asarray(jnp.sum(bounded_matches, axis=-1))
    bounded_valid_host = np.asarray(bounded_opponent.valid)
    assert np.all(match_counts[bounded_valid_host] == 1)
    bounded_indices = jnp.argmax(bounded_matches, axis=-1)
    bounded_outcomes = jax.vmap(
        lambda outcomes, indices: outcomes[:, indices]
    )(exhaustive_outcomes, bounded_indices)

    exhaustive_worst = jnp.min(
        jnp.where(
            opponent_valid[:, None, :],
            exhaustive_outcomes,
            jnp.int32(tactical.WIN),
        ),
        axis=-1,
    )
    bounded_worst = jnp.min(
        jnp.where(
            bounded_opponent.valid[:, None, :],
            bounded_outcomes,
            jnp.int32(tactical.WIN),
        ),
        axis=-1,
    )
    actor_valid_host = np.asarray(actor_valid)
    np.testing.assert_array_equal(
        np.asarray(bounded_worst)[actor_valid_host],
        np.asarray(exhaustive_worst)[actor_valid_host],
    )

    checked = int(
        np.count_nonzero(
            actor_valid_host[:, :, None]
            & np.asarray(opponent_valid)[:, None, :]
        )
    )
    assert checked == 78_960


_FUZZ_STRATA = (
    "opening",
    "adjacent",
    "edge",
    "mountain",
    "castle",
    "random",
    "random",
    "random",
)
_FUZZ_VARIANTS_PER_TOPOLOGY = len(_FUZZ_STRATA)
_FUZZ_ACTIONS_PER_STATE = 96
_FUZZ_UNIFORM_ACTIONS = _FUZZ_ACTIONS_PER_STATE // 2
_FUZZ_TURNS = (0, 799, 800, 801, 798, 850, 49, 900)


def _fuzz_neighbors(site, passable, height, width):
    row, col = site
    return tuple(
        (next_row, next_col)
        for next_row, next_col in (
            (row - 1, col),
            (row + 1, col),
            (row, col - 1),
            (row, col + 1),
        )
        if (
            0 <= next_row < height
            and 0 <= next_col < width
            and passable[next_row, next_col]
        )
    )


def _fuzz_layout(base, rng, variant):
    """Choose generals and two disjoint finishing sources for each side."""
    height, width = map(int, base.grid_dims)
    passable = np.asarray(base.passable, dtype=bool)
    mountains = np.asarray(base.mountains, dtype=bool)
    eligible = tuple(
        (row, col)
        for row in range(height)
        for col in range(width)
        if (
            passable[row, col]
            and len(
                _fuzz_neighbors(
                    (row, col), passable, height, width
                )
            )
            >= 2
        )
    )
    eligible_set = set(eligible)

    def sources_for_pair(pair):
        general_0, general_1 = pair
        if general_0 == general_1:
            return None
        choices_0 = tuple(
            itertools.combinations(
                _fuzz_neighbors(
                    general_0, passable, height, width
                ),
                2,
            )
        )
        choices_1 = tuple(
            itertools.combinations(
                _fuzz_neighbors(
                    general_1, passable, height, width
                ),
                2,
            )
        )
        compatible = tuple(
            (sources_0, sources_1)
            for sources_0 in choices_0
            for sources_1 in choices_1
            if set(sources_0).isdisjoint(sources_1)
        )
        if not compatible:
            return None
        selected = compatible[int(rng.integers(len(compatible)))]
        return pair, selected[0], selected[1]

    stratum = _FUZZ_STRATA[variant]
    if stratum == "opening":
        original = tuple(
            tuple(map(int, position))
            for position in np.asarray(base.general_positions)
        )
        selected = sources_for_pair(original)
        if selected is not None:
            return selected, stratum

    if stratum == "adjacent":
        candidates = [
            (site, neighbor)
            for site in eligible
            for neighbor in _fuzz_neighbors(
                site, passable, height, width
            )
            if neighbor in eligible_set and site < neighbor
        ]
    elif stratum == "edge":
        edge = [
            site
            for site in eligible
            if (
                site[0] in (0, height - 1)
                or site[1] in (0, width - 1)
            )
        ]
        candidates = list(itertools.combinations(edge, 2))
    elif stratum == "mountain":
        beside_mountain = [
            site
            for site in eligible
            if any(
                mountains[neighbor]
                for neighbor in (
                    (site[0] - 1, site[1]),
                    (site[0] + 1, site[1]),
                    (site[0], site[1] - 1),
                    (site[0], site[1] + 1),
                )
                if (
                    0 <= neighbor[0] < height
                    and 0 <= neighbor[1] < width
                )
            )
        ]
        candidates = list(
            itertools.combinations(beside_mountain, 2)
        )
    else:
        candidates = [
            tuple(
                eligible[index]
                for index in rng.choice(
                    len(eligible), size=2, replace=False
                )
            )
            for _ in range(4096)
        ]

    rng.shuffle(candidates)
    for pair in candidates:
        selected = sources_for_pair(pair)
        if selected is not None:
            return selected, stratum
    raise AssertionError(
        f"generated competition topology has no {stratum} fuzz layout"
    )


def _randomized_competition_state(base, rng, variant, turn):
    """Randomize valid live fields without changing generated terrain."""
    (generals_pair, sources_0, sources_1), stratum = (
        _fuzz_layout(base, rng, variant)
    )
    general_0, general_1 = generals_pair
    passable = np.asarray(base.passable, dtype=bool).copy()
    mountains = np.asarray(base.mountains, dtype=bool).copy()
    height, width = map(int, base.grid_dims)

    owner_code = rng.choice(
        3, size=passable.shape, p=(0.36, 0.36, 0.28)
    )
    ownership = np.stack(
        [
            (owner_code == 0) & passable,
            (owner_code == 1) & passable,
        ]
    )

    def force_owner(site, seat):
        ownership[:, site[0], site[1]] = False
        ownership[seat, site[0], site[1]] = True

    force_owner(general_0, 0)
    force_owner(general_1, 1)
    for source in sources_0:
        force_owner(source, 1)
    for source in sources_1:
        force_owner(source, 0)

    generals = np.zeros_like(passable)
    generals[general_0] = True
    generals[general_1] = True
    owned = np.any(ownership, axis=0)
    castles = (
        (rng.random(passable.shape) < 0.035)
        & owned
        & ~generals
    )
    if stratum == "castle":
        for source_group in (sources_0, sources_1):
            castle_site = next(
                site
                for site in source_group
                if site not in generals_pair
            )
            castles[castle_site] = True

    army_values = np.asarray(
        (1, 1, 2, 2, 3, 4, 5, 8, 13, 34, 35, 47, 64, 127),
        dtype=np.int32,
    )
    armies = np.zeros(passable.shape, dtype=np.int32)
    armies[owned] = rng.choice(
        army_values, size=int(np.count_nonzero(owned))
    )
    armies[general_0] = np.int32(rng.integers(1, 5))
    armies[general_1] = np.int32(rng.integers(1, 5))
    source_armies = np.asarray((8, 16, 32, 64), dtype=np.int32)
    for source in sources_0 + sources_1:
        armies[source] = rng.choice(source_armies)

    # Guarantee that both seats contribute legal build actions to the
    # exhaustive action distribution, even on a castle-dense randomization.
    for seat in (0, 1):
        build_sites = np.argwhere(
            ownership[seat] & ~generals & ~castles
        )
        assert build_sites.size
        build_site = tuple(
            map(
                int,
                build_sites[int(rng.integers(len(build_sites)))],
            )
        )
        armies[build_site] = np.int32(10_000)

    return game.GameState(
        armies=jnp.asarray(armies),
        ownership=jnp.asarray(ownership),
        ownership_neutral=jnp.asarray(
            passable & ~np.any(ownership, axis=0)
        ),
        generals=jnp.asarray(generals),
        castles=jnp.asarray(castles),
        mountains=jnp.asarray(mountains),
        passable=jnp.asarray(passable),
        general_positions=jnp.asarray(
            generals_pair, dtype=jnp.int32
        ),
        grid_dims=jnp.asarray((height, width), dtype=jnp.int32),
        time=jnp.int32(turn),
        winner=jnp.int32(-1),
        pool_idx=jnp.int32(0),
    )


def _randomized_competition_state_batch():
    env = GeneralsEnv(mode="competition", pool_size=16)
    pool, _ = env.reset(jax.random.PRNGKey(20260804))
    pool = jax.device_get(pool)
    assert not bool(np.any(pool.castles))

    rng = np.random.default_rng(20260804)
    states = []
    for topology_index in range(16):
        base = jax.tree.map(
            lambda leaf: np.asarray(leaf[topology_index]), pool
        )
        states.extend(
            _randomized_competition_state(
                base,
                rng,
                variant,
                _FUZZ_TURNS[
                    (variant + topology_index) % len(_FUZZ_TURNS)
                ],
            )
            for variant in range(_FUZZ_VARIANTS_PER_TOPOLOGY)
        )
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *states)


def test_randomized_competition_differential_fuzz_matches_composed_engine():
    """Compare 12,288 seeded legal joints on generated competition terrain."""
    states = _randomized_competition_state_batch()
    state_count = int(states.armies.shape[0])
    assert state_count == 16 * _FUZZ_VARIANTS_PER_TOPOLOGY

    dimensions, dimension_counts = np.unique(
        np.asarray(states.grid_dims), axis=0, return_counts=True
    )
    np.testing.assert_array_equal(
        dimensions,
        np.asarray(tuple(itertools.product(range(18, 22), repeat=2))),
    )
    np.testing.assert_array_equal(
        dimension_counts,
        np.full((16,), _FUZZ_VARIANTS_PER_TOPOLOGY),
    )
    turns_by_topology = np.asarray(states.time).reshape(
        16, _FUZZ_VARIANTS_PER_TOPOLOGY
    )
    expected_stratum_turns = np.sort(np.tile(_FUZZ_TURNS, 2))
    for variant, stratum in enumerate(_FUZZ_STRATA):
        np.testing.assert_array_equal(
            np.sort(turns_by_topology[:, variant]),
            expected_stratum_turns,
            err_msg=f"turn coverage for fuzz stratum {stratum!r}",
        )

    general_positions = np.asarray(states.general_positions)
    mountains = np.asarray(states.mountains)
    castles = np.asarray(states.castles)
    ownership = np.asarray(states.ownership)
    armies = np.asarray(states.armies)
    edge_general = np.zeros((state_count, 2), dtype=bool)
    mountain_beside_general = np.zeros_like(edge_general)
    castle_beside_general = np.zeros_like(edge_general)
    adjacent_generals = np.zeros((state_count,), dtype=bool)
    finish_source_counts = np.zeros(
        (state_count, 2), dtype=np.int32
    )
    for state_index in range(state_count):
        height, width = map(
            int, np.asarray(states.grid_dims[state_index])
        )
        general_0, general_1 = map(
            tuple, general_positions[state_index]
        )
        adjacent_generals[state_index] = (
            abs(general_0[0] - general_1[0])
            + abs(general_0[1] - general_1[1])
            == 1
        )
        passable = np.asarray(states.passable[state_index])
        for seat, general_site in enumerate((general_0, general_1)):
            edge_general[state_index, seat] = (
                general_site[0] in (0, height - 1)
                or general_site[1] in (0, width - 1)
            )
            neighbors = _fuzz_neighbors(
                general_site, passable, height, width
            )
            mountain_beside_general[state_index, seat] = any(
                mountains[state_index, neighbor[0], neighbor[1]]
                for neighbor in (
                    (general_site[0] - 1, general_site[1]),
                    (general_site[0] + 1, general_site[1]),
                    (general_site[0], general_site[1] - 1),
                    (general_site[0], general_site[1] + 1),
                )
                if (
                    0 <= neighbor[0] < height
                    and 0 <= neighbor[1] < width
                )
            )
            castle_beside_general[state_index, seat] = any(
                castles[state_index, neighbor[0], neighbor[1]]
                for neighbor in neighbors
            )
            attacker = 1 - seat
            finish_source_counts[state_index, attacker] = sum(
                ownership[state_index, attacker, neighbor[0], neighbor[1]]
                and armies[state_index, neighbor[0], neighbor[1]] >= 2
                for neighbor in neighbors
            )

    assert int(np.count_nonzero(adjacent_generals)) >= 16
    assert np.all(np.any(edge_general, axis=0))
    assert np.all(np.any(mountain_beside_general, axis=0))
    assert np.all(np.any(castle_beside_general, axis=0))
    assert np.all(finish_source_counts >= 2)

    @jax.jit
    def sample_joint_actions(batch, keys):
        def draw(actions, valid, key):
            logits = jnp.where(valid, 0.0, -jnp.inf)
            indices = jax.random.categorical(
                key,
                logits,
                shape=(_FUZZ_UNIFORM_ACTIONS,),
            )
            return actions[indices], valid[indices]

        def sample_one(state, key):
            key_0, key_1, key_2, key_3 = jax.random.split(key, 4)
            legal_0 = tactical.enumerate_legal_actions(state, 0)
            legal_1 = tactical.enumerate_legal_actions(state, 1)
            local_0 = tactical.enumerate_local_actions(state, 0)
            local_1 = tactical.enumerate_local_actions(state, 1)
            uniform_0, uniform_valid_0 = draw(
                legal_0.actions, legal_0.legal, key_0
            )
            uniform_1, uniform_valid_1 = draw(
                legal_1.actions, legal_1.legal, key_1
            )
            local_0_actions, local_valid_0 = draw(
                local_0.actions, local_0.valid, key_2
            )
            local_1_actions, local_valid_1 = draw(
                local_1.actions, local_1.valid, key_3
            )
            actions = jnp.concatenate(
                [
                    jnp.stack([uniform_0, uniform_1], axis=1),
                    jnp.stack(
                        [local_0_actions, local_1_actions], axis=1
                    ),
                ],
                axis=0,
            )
            valid = jnp.concatenate(
                [
                    jnp.stack(
                        [uniform_valid_0, uniform_valid_1], axis=1
                    ),
                    jnp.stack(
                        [local_valid_0, local_valid_1], axis=1
                    ),
                ],
                axis=0,
            )
            return actions, valid, jnp.stack(
                [local_0.overflow, local_1.overflow]
            )

        return jax.vmap(sample_one)(batch, keys)

    keys = jax.random.split(
        jax.random.PRNGKey(0xD1FF), state_count
    )
    joint_actions, sampled_legal, local_overflow = (
        sample_joint_actions(states, keys)
    )
    jax.block_until_ready(joint_actions)
    assert not bool(jnp.any(local_overflow))
    assert bool(jnp.all(sampled_legal))
    assert joint_actions.shape == (
        state_count,
        _FUZZ_ACTIONS_PER_STATE,
        2,
        5,
    )
    action_kinds = np.asarray(joint_actions[..., 0])
    assert set(np.unique(action_kinds)) == {
        tactical.ENGINE_KIND_MOVE,
        tactical.ENGINE_KIND_PASS,
        tactical.ENGINE_KIND_BUILD,
    }

    perspectives = (
        jnp.arange(_FUZZ_ACTIONS_PER_STATE)[None, :]
        + jnp.arange(state_count)[:, None]
    ) % 2

    def compare_case(state, actions, perspective):
        prediction = tactical.predict_joint_outcome(
            state, actions, perspective
        )
        _, info = composed_engine(state, actions)
        engine_outcome = jnp.where(
            ~info.is_done,
            jnp.int32(tactical.CONTINUE),
            jnp.where(
                info.winner < 0,
                jnp.int32(tactical.DRAW),
                jnp.where(
                    info.winner == perspective,
                    jnp.int32(tactical.WIN),
                    jnp.int32(tactical.LOSS),
                ),
            ),
        )
        return (
            prediction.winner,
            prediction.is_done,
            prediction.outcome,
            prediction.touches,
            prediction.captures,
            info.winner,
            info.is_done,
            engine_outcome,
        )

    @jax.jit
    def compare_all(batch, actions, actor_perspectives):
        def compare_state(inputs):
            state, state_actions, state_perspectives = inputs
            return jax.vmap(
                lambda joint, perspective: compare_case(
                    state, joint, perspective
                )
            )(state_actions, state_perspectives)

        return jax.lax.map(
            compare_state, (batch, actions, actor_perspectives)
        )

    results = compare_all(states, joint_actions, perspectives)
    jax.block_until_ready(results)
    (
        predicted_winner,
        predicted_done,
        predicted_outcome,
        touches,
        captures,
        engine_winner,
        engine_done,
        engine_outcome,
    ) = map(np.asarray, results)

    checked = state_count * _FUZZ_ACTIONS_PER_STATE
    assert checked == 12_288
    np.testing.assert_array_equal(predicted_winner, engine_winner)
    np.testing.assert_array_equal(predicted_done, engine_done)
    np.testing.assert_array_equal(predicted_outcome, engine_outcome)

    turns = np.broadcast_to(
        np.asarray(states.time)[:, None], predicted_done.shape
    )
    assert np.any(np.all(touches, axis=-1) & (turns >= 800))
    assert np.any(np.all(captures, axis=-1) & (turns < 800))


def test_predictor_and_resolver_are_jittable():
    state = give(board(time=800), 0, (0, 4), 5)
    actions = jnp.stack([move(0, 4, RIGHT), PASS])
    prediction = jax.jit(tactical.predict_joint_outcome)(state, actions, 0)
    decision = jax.jit(tactical.resolve_tactical_action)(state, 0, PASS)
    assert int(prediction.outcome) == tactical.WIN
    assert bool(decision.engaged)
    assert bool(tactical.is_action_legal(state, 0, decision.action))
