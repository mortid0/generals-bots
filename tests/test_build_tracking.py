"""Stage 8 tests for durable build-event attribution."""

import jax
import jax.numpy as jnp
import numpy as np

from generals.core import game
from generals.modifiers import build_castles as BC
from training import build_tracking as BT


PASS = jnp.array([1, 0, 0, 0, 0], dtype=jnp.int32)


def _state(size: int = 8):
    grid = jnp.zeros((size, size), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[size - 1, size - 1].set(2)
    return game.create_initial_state(grid)


def _give_cell(state, player: int, site: tuple[int, int], army: int):
    row, col = site
    return state._replace(
        armies=state.armies.at[row, col].set(army),
        ownership=state.ownership.at[player, row, col].set(True),
        ownership_neutral=state.ownership_neutral.at[row, col].set(False),
    )


def _give_castle(state, player: int, site: tuple[int, int], army: int = 1):
    return _give_cell(state, player, site, army)._replace(
        castles=state.castles.at[site].set(True)
    )


def _build(site: tuple[int, int]):
    return jnp.array([BC.BUILD, site[0], site[1], 0, 0], dtype=jnp.int32)


def _move(site: tuple[int, int], direction: int):
    return jnp.array([0, site[0], site[1], direction, 0], dtype=jnp.int32)


def _actions(player_zero=PASS, player_one=PASS):
    return jnp.stack([player_zero, player_one])


def _lane_tracker():
    return jax.tree.map(lambda value: value[0], BT.init_tracker(1))


def _eligibility(state):
    masks = jnp.stack(
        [BC.legal_build_mask(state, player) for player in range(BT.NUM_PLAYERS)]
    )
    counts = masks.reshape(BT.NUM_PLAYERS, -1).sum(axis=-1, dtype=jnp.int32)
    return counts > 0, counts


def _track(
    tracker,
    current,
    successor,
    actions,
    *,
    reset=False,
    terminated=False,
    winner=-1,
    build_enabled=True,
    eligible=None,
    legal_site_count=None,
):
    if eligible is None or legal_site_count is None:
        eligible, legal_site_count = _eligibility(current)
    return BT.update_one_game(
        tracker,
        current,
        successor,
        actions,
        eligible,
        legal_site_count,
        jnp.asarray(reset, dtype=jnp.bool_),
        jnp.asarray(terminated, dtype=jnp.bool_),
        jnp.asarray(winner, dtype=jnp.int32),
        build_enabled=build_enabled,
    )


def test_execution_uses_authoritative_pre_move_price_and_remainder():
    site = (0, 1)
    current = _give_cell(_state(), 0, site, 60)._replace(time=jnp.int32(1))
    actions = _actions(_build(site))
    expected_cost = int(BC.build_cost_grid(current, 0)[site])
    successor, _ = BC.step(current, actions)

    tracker, step = _track(_lane_tracker(), current, successor, actions)

    assert expected_cost == 47
    np.testing.assert_array_equal(step.eligible, [True, False])
    np.testing.assert_array_equal(step.legal_site_count, [1, 0])
    np.testing.assert_array_equal(step.selected, [True, False])
    np.testing.assert_array_equal(step.executed, [True, False])
    np.testing.assert_array_equal(step.cost, [expected_cost, 0])
    np.testing.assert_array_equal(step.post_build_army, [13, 0])
    np.testing.assert_array_equal(step.distance_to_general, [1, 0])
    np.testing.assert_array_equal(step.frontier_neighbors, [2, 0])

    # The successor is an even tick, so the new castle has already produced.
    # Attribution must retain the exact pre-production post-build remainder.
    assert int(successor.armies[site]) == 14
    assert bool(tracker.occupied[0, 0])
    assert int(tracker.start_turn[0, 0]) == 1
    assert int(tracker.cost[0, 0]) == expected_cost
    assert int(tracker.post_build_army[0, 0]) == 13
    assert int(tracker.production[0, 0]) == 1


def test_lifecycle_survives_calls_then_attributes_capture_production_and_outcome():
    site = (4, 4)
    enemy_source = (4, 5)
    current = _give_cell(_state(), 0, site, 35)
    current = _give_cell(current, 1, enemy_source, 3)

    build_actions = _actions(_build(site))
    after_build, _ = BC.step(current, build_actions)
    tracker, build_step = _track(
        _lane_tracker(), current, after_build, build_actions
    )
    assert bool(build_step.executed[0])
    assert not bool(build_step.finalized.any())
    assert int(tracker.production[0, 0]) == 0

    # A separate call models a rollout chunk boundary.  The castle produces at
    # successor tick 2 and the tracker retains the live event.
    pass_actions = _actions()
    after_production, _ = BC.step(after_build, pass_actions)
    tracker, production_step = _track(
        tracker, after_build, after_production, pass_actions
    )
    assert not bool(production_step.finalized.any())
    assert int(tracker.production[0, 0]) == 1
    assert bool(tracker.owned[0, 0])

    capture_actions = _actions(PASS, _move(enemy_source, 2))  # LEFT
    after_capture, _ = BC.step(after_production, capture_actions)
    tracker, capture_step = _track(
        tracker, after_production, after_capture, capture_actions
    )
    assert not bool(capture_step.finalized.any())
    assert bool(after_capture.castles[site])
    assert bool(after_capture.ownership[1, site[0], site[1]])
    assert not bool(tracker.owned[0, 0])
    assert int(tracker.capture_turn[0, 0]) == 3

    # Enemy production on the captured structure must not be credited to the
    # builder, and attribution is deliberately delayed until episode reset.
    after_enemy_production, _ = BC.step(after_capture, pass_actions)
    tracker, _ = _track(
        tracker, after_capture, after_enemy_production, pass_actions
    )
    assert int(after_enemy_production.time) == 4
    assert int(tracker.production[0, 0]) == 1

    terminal, _ = BC.step(after_enemy_production, pass_actions)
    terminal = terminal._replace(winner=jnp.int32(1))
    tracker, final = _track(
        tracker,
        after_enemy_production,
        terminal,
        pass_actions,
        reset=True,
        terminated=True,
        winner=1,
    )

    assert bool(final.finalized[0, 0])
    assert bool(final.finalized_captured[0, 0])
    assert int(final.finalized_start_turn[0, 0]) == 0
    assert int(final.finalized_survival_turns[0, 0]) == 3
    assert int(final.finalized_cost[0, 0]) == 35
    assert int(final.finalized_post_build_army[0, 0]) == 0
    assert int(final.finalized_production[0, 0]) == 1
    assert int(final.finalized_outcome[0, 0]) == -1
    assert not bool(tracker.occupied.any())
    assert not bool(tracker.owned.any())
    np.testing.assert_array_equal(tracker.site_row, -1)
    np.testing.assert_array_equal(tracker.capture_turn, -1)


def test_overflow_is_explicit_and_reported_when_episode_resets():
    existing_site = (4, 4)
    new_site = (0, 1)
    current = _give_castle(_state(), 0, existing_site)
    current = _give_cell(current, 0, new_site, 100)._replace(
        time=jnp.int32(10)
    )
    tracker = _lane_tracker()._replace(
        occupied=_lane_tracker().occupied.at[0].set(True),
        owned=_lane_tracker().owned.at[0].set(True),
        site_row=_lane_tracker().site_row.at[0].set(existing_site[0]),
        site_col=_lane_tracker().site_col.at[0].set(existing_site[1]),
        start_turn=_lane_tracker().start_turn.at[0].set(7),
    )

    actions = _actions(_build(new_site))
    successor, _ = BC.step(current, actions)
    tracker, overflow_step = _track(tracker, current, successor, actions)

    assert bool(overflow_step.executed[0])
    assert int(tracker.occupied[0].sum()) == BT.MAX_TRACKED_BUILDS
    np.testing.assert_array_equal(tracker.overflow, [1, 0])
    np.testing.assert_array_equal(overflow_step.tracker_overflow, [0, 0])

    terminal, _ = BC.step(successor, _actions())
    terminal = terminal._replace(winner=jnp.int32(0))
    tracker, final = _track(
        tracker,
        successor,
        terminal,
        _actions(),
        reset=True,
        terminated=True,
        winner=0,
    )

    assert int(final.finalized[0].sum()) == BT.MAX_TRACKED_BUILDS
    np.testing.assert_array_equal(
        final.finalized_outcome[0],
        np.ones((BT.MAX_TRACKED_BUILDS,), dtype=np.int32),
    )
    np.testing.assert_array_equal(final.tracker_overflow, [1, 0])
    assert not bool(tracker.occupied.any())
    np.testing.assert_array_equal(tracker.overflow, [0, 0])
    np.testing.assert_array_equal(tracker.site_col, -1)


def test_build_unavailable_never_executes_or_creates_tracker_state():
    site = (0, 1)
    current = _give_cell(_state(), 0, site, 100)
    actions = _actions(_build(site))
    successor, _ = game.step(current, _actions())
    tracker, step = _track(
        _lane_tracker(),
        current,
        successor,
        actions,
        build_enabled=False,
        eligible=jnp.zeros((BT.NUM_PLAYERS,), dtype=jnp.bool_),
        legal_site_count=jnp.zeros((BT.NUM_PLAYERS,), dtype=jnp.int32),
    )

    np.testing.assert_array_equal(step.eligible, [False, False])
    np.testing.assert_array_equal(step.legal_site_count, [0, 0])
    np.testing.assert_array_equal(step.selected, [True, False])
    np.testing.assert_array_equal(step.executed, [False, False])
    np.testing.assert_array_equal(step.cost, [0, 0])
    np.testing.assert_array_equal(step.post_build_army, [0, 0])
    assert not bool(tracker.occupied.any())
    np.testing.assert_array_equal(tracker.overflow, [0, 0])
