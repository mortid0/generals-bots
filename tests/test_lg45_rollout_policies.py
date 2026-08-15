"""Focused exact-rule tests for LG-45 scripted rollout curricula."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from generals.core import game
from generals.core.env import GeneralsEnv
from generals.core.game import create_initial_state
from generals.modifiers import deathtouch
from training import memory as M
from training import policy as P
from training import wire as W
from training.lg45 import corpus_pipeline as CP
from training.lg45 import corpus_rollout as CR


PASS = jnp.array([P.ENGINE_KIND_PASS, 0, 0, 0, 0], dtype=jnp.int32)


def _state(*, size: int = 21, time: int = 0):
    grid = jnp.zeros((size, size), dtype=jnp.int32)
    grid = grid.at[1, 1].set(1).at[size - 2, size - 2].set(2)
    return create_initial_state(grid)._replace(time=jnp.int32(time))


def _give(state, player: int, cell: tuple[int, int], army: int):
    row, col = cell
    return state._replace(
        armies=state.armies.at[row, col].set(army),
        ownership=state.ownership.at[player, row, col].set(True),
        ownership_neutral=state.ownership_neutral.at[row, col].set(False),
    )


def _inputs(state, player: int = 0, memory=None):
    frame = W.encode_wire(game.get_observation(state, player))
    if memory is None:
        memory = M.init_from_frame(frame._replace(turn=jnp.int32(0)))
    return CR._script_inputs_one(frame, memory, jnp.asarray(state.grid_dims))


def _script_state(**changes):
    return CR.initial_script_state(())._replace(**changes)


def _destination(action):
    direction = int(action[3])
    return (
        int(action[1]) + int(game.DIRECTIONS[direction, 0]),
        int(action[2]) + int(game.DIRECTIONS[direction, 1]),
    )


def test_collector_falls_back_to_expansion_and_persists_frontier_baton():
    state = _give(_state(), 0, (1, 1), 9)
    inputs = _inputs(state)
    first, persisted = CR.scripted_transition(
        CR.SCRIPT_ROUTES["collector"], inputs, _script_state(), jax.random.PRNGKey(1)
    )
    assert int(first[0]) == P.ENGINE_KIND_MOVE

    baton = _destination(first)
    continued = _give(state, 0, baton, 12)
    continued_inputs = _inputs(continued, memory=inputs.memory)
    second, persisted_again = jax.jit(CR.scripted_transition)(
        CR.SCRIPT_ROUTES["collector"], continued_inputs, persisted, jax.random.PRNGKey(2)
    )
    assert int(second[0]) == P.ENGINE_KIND_MOVE
    assert tuple(map(int, second[1:3])) == baton
    assert (int(persisted_again.baton_row), int(persisted_again.baton_col)) == _destination(second)


def test_builder_seed_builds_safe_distance_6_to_9_in_turn_window():
    state = _state(time=120)
    for cell in ((1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8), (2, 8)):
        state = _give(state, 0, cell, 2)
    state = _give(state, 0, (1, 8), 80)
    inputs = _inputs(state)
    script = _script_state(next_build_turn=jnp.int32(110))
    action, next_script = jax.jit(CR.scripted_transition)(
        CR.SCRIPT_ROUTES["builder_seed"], inputs, script, jax.random.PRNGKey(3)
    )
    assert action.tolist() == [P.ENGINE_KIND_BUILD, 1, 8, 0, 0]
    assert int(next_script.build_count) == 1
    assert 140 <= int(next_script.next_build_turn) <= 180

    early_action, _ = CR.scripted_transition(
        CR.SCRIPT_ROUTES["builder_seed"],
        _inputs(state._replace(time=jnp.int32(100)), memory=inputs.memory),
        script,
        jax.random.PRNGKey(4),
    )
    assert int(early_action[0]) == P.ENGINE_KIND_MOVE

    distance_five = _script_state(
        next_build_turn=jnp.int32(110), target_row=jnp.int32(1), target_col=jnp.int32(6)
    )
    short_action, _ = CR.scripted_transition(
        CR.SCRIPT_ROUTES["builder_seed"], inputs, distance_five, jax.random.PRNGKey(5)
    )
    assert short_action.tolist() == action.tolist()


def test_builder_chain_obeys_20_to_60_cadence_and_resumes_motion():
    state = _state(time=149)
    for cell in ((1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8), (2, 8)):
        state = _give(state, 0, cell, 3)
    state = _give(state, 0, (1, 8), 90)
    inputs = _inputs(state)
    script = _script_state(build_count=jnp.int32(1), next_build_turn=jnp.int32(150))
    moving, unchanged = CR.scripted_transition(
        CR.SCRIPT_ROUTES["builder_chain"], inputs, script, jax.random.PRNGKey(6)
    )
    assert int(moving[0]) == P.ENGINE_KIND_MOVE
    assert int(unchanged.build_count) == 1

    due_inputs = _inputs(state._replace(time=jnp.int32(150)), memory=inputs.memory)
    built, after_build = CR.scripted_transition(
        CR.SCRIPT_ROUTES["builder_chain"], due_inputs, script, jax.random.PRNGKey(7)
    )
    assert int(built[0]) == P.ENGINE_KIND_BUILD
    assert int(after_build.build_count) == 2
    assert 170 <= int(after_build.next_build_turn) <= 210

    resumed, _ = CR.scripted_transition(
        CR.SCRIPT_ROUTES["builder_chain"],
        _inputs(state._replace(time=jnp.int32(151)), memory=inputs.memory),
        after_build,
        jax.random.PRNGKey(8),
    )
    assert int(resumed[0]) == P.ENGINE_KIND_MOVE


def test_touch_finisher_uses_visible_general_without_margin_only_post_800():
    def scenario(turn: int, source_army: int):
        state = _state(time=turn)
        state = _give(state, 0, (19, 18), source_army)
        return state._replace(armies=state.armies.at[19, 19].set(100))

    post = scenario(800, 2)
    post_action, _ = CR.scripted_transition(
        CR.SCRIPT_ROUTES["touch_finisher"], _inputs(post), _script_state(), jax.random.PRNGKey(9)
    )
    assert tuple(map(int, post_action[1:4])) == (19, 18, 3)
    _, info = deathtouch.step(post, jnp.stack((post_action, PASS)))
    assert bool(info.is_done) and int(info.winner) == 0

    pre = scenario(799, 2)
    pre_action, _ = CR.scripted_transition(
        CR.SCRIPT_ROUTES["touch_finisher"], _inputs(pre), _script_state(), jax.random.PRNGKey(10)
    )
    assert _destination(pre_action) != (19, 19)

    force = scenario(799, 102)
    force_action, _ = CR.scripted_transition(
        CR.SCRIPT_ROUTES["touch_finisher"], _inputs(force), _script_state(), jax.random.PRNGKey(11)
    )
    assert _destination(force_action) == (19, 19)


def test_stress_adapters_bank_recall_and_capture_using_public_targets():
    bank_state = _state(time=50)
    bank_state = _give(bank_state, 0, (1, 2), 2)
    bank_state = _give(bank_state, 0, (1, 3), 20)
    bank, _ = CR.scripted_transition(
        CR.SCRIPT_ROUTES["banker"],
        _inputs(bank_state),
        _script_state(),
        jax.random.PRNGKey(21),
    )
    bank_source = tuple(map(int, bank[1:3]))
    bank_destination = _destination(bank)
    assert sum(abs(value - target) for value, target in zip(bank_destination, (1, 1))) < sum(
        abs(value - target) for value, target in zip(bank_source, (1, 1))
    )

    threat = _give(bank_state._replace(time=jnp.int32(80)), 1, (1, 4), 1)
    feint, _ = CR.scripted_transition(
        CR.SCRIPT_ROUTES["feint_rush"],
        _inputs(threat),
        _script_state(),
        jax.random.PRNGKey(22),
    )
    feint_source = tuple(map(int, feint[1:3]))
    feint_destination = _destination(feint)
    assert sum(abs(value - target) for value, target in zip(feint_destination, (1, 1))) < sum(
        abs(value - target) for value, target in zip(feint_source, (1, 1))
    )

    castle = threat._replace(
        time=jnp.int32(180), castles=threat.castles.at[1, 4].set(True)
    )
    capture, _ = CR.scripted_transition(
        CR.SCRIPT_ROUTES["castle_hub_capture"],
        _inputs(castle),
        _script_state(),
        jax.random.PRNGKey(23),
    )
    assert tuple(map(int, capture[1:3])) == (1, 3)
    assert _destination(capture) == (1, 4)


def test_castle_hub_defender_seeds_a_public_distance_banded_hub():
    state = _state(time=120)
    for cell in ((1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8), (2, 8)):
        state = _give(state, 0, cell, 2)
    state = _give(state, 0, (1, 8), 80)
    action, script = jax.jit(CR.scripted_transition)(
        CR.SCRIPT_ROUTES["castle_hub_defender"],
        _inputs(state),
        _script_state(next_build_turn=jnp.int32(110)),
        jax.random.PRNGKey(24),
    )
    assert action.tolist() == [P.ENGINE_KIND_BUILD, 1, 8, 0, 0]
    assert int(script.build_count) == 1
    assert (int(script.target_row), int(script.target_col)) == (-1, -1)


def test_late_reserve_waits_for_a_visible_movable_threat_before_recall():
    state = _state(time=650)
    state = _give(state, 0, (1, 2), 2)
    state = _give(state, 0, (1, 3), 20)
    quiet, _ = CR.scripted_transition(
        CR.SCRIPT_ROUTES["late_reserve"],
        _inputs(state),
        _script_state(),
        jax.random.PRNGKey(25),
    )
    quiet_source = tuple(map(int, quiet[1:3]))
    quiet_destination = _destination(quiet)
    assert sum(abs(value - target) for value, target in zip(quiet_destination, (1, 1))) >= sum(
        abs(value - target) for value, target in zip(quiet_source, (1, 1))
    )

    threatened = _give(state, 1, (1, 4), 8)
    recall, _ = CR.scripted_transition(
        CR.SCRIPT_ROUTES["late_reserve"],
        _inputs(threatened),
        _script_state(),
        jax.random.PRNGKey(26),
    )
    recall_source = tuple(map(int, recall[1:3]))
    recall_destination = _destination(recall)
    assert sum(abs(value - target) for value, target in zip(recall_destination, (1, 1))) < sum(
        abs(value - target) for value, target in zip(recall_source, (1, 1))
    )


def test_committed_rush_and_quiet_late_reserve_advance_to_public_center():
    state = _state(time=450)
    state = _give(state, 0, (1, 2), 2)
    state = _give(state, 0, (1, 3), 30)
    center = (10, 10)
    for route, key in (("committed_rush", 27), ("late_reserve", 28)):
        action, _ = CR.scripted_transition(
            CR.SCRIPT_ROUTES[route],
            _inputs(state),
            _script_state(),
            jax.random.PRNGKey(key),
        )
        source = tuple(map(int, action[1:3]))
        destination = _destination(action)
        assert int(action[0]) == P.ENGINE_KIND_MOVE
        assert sum(abs(x - y) for x, y in zip(destination, center)) < sum(
            abs(x - y) for x, y in zip(source, center)
        )


def test_castle_raider_delays_for_hub_and_never_targets_visible_general():
    state = _state(time=179)
    state = _give(state, 0, (1, 3), 30)
    state = _give(state, 1, (1, 4), 5)
    state = state._replace(castles=state.castles.at[1, 4].set(True))
    early, _ = CR.scripted_transition(
        CR.SCRIPT_ROUTES["castle_hub_capture"],
        _inputs(state),
        _script_state(),
        jax.random.PRNGKey(29),
    )
    assert _destination(early) != (1, 4)

    due, _ = CR.scripted_transition(
        CR.SCRIPT_ROUTES["castle_hub_capture"],
        _inputs(state._replace(time=jnp.int32(180))),
        _script_state(),
        jax.random.PRNGKey(30),
    )
    assert _destination(due) == (1, 4)

    general = _state(time=400)
    general = _give(general, 0, (19, 18), 30)
    no_castle, _ = CR.scripted_transition(
        CR.SCRIPT_ROUTES["castle_hub_capture"],
        _inputs(general),
        _script_state(),
        jax.random.PRNGKey(31),
    )
    assert _destination(no_castle) != (19, 19)


def test_all_routes_jit_and_vmap_and_actor_has_no_hidden_general_input():
    state = _give(_state(time=120), 0, (1, 1), 60)
    inputs = _inputs(state)
    routes = jnp.arange(1, len(CR.SCRIPT_NAMES) + 1, dtype=jnp.int32)
    batch_inputs = jax.tree.map(
        lambda value: jnp.broadcast_to(value, (len(routes),) + value.shape), inputs
    )
    states = CR.initial_script_state((len(routes),))
    keys = jax.random.split(jax.random.PRNGKey(12), len(routes))
    actions, _ = jax.jit(jax.vmap(CR.scripted_transition))(
        routes, batch_inputs, states, keys
    )
    assert actions.shape == (len(CR.SCRIPT_NAMES), P.ACTION_SIZE)
    assert np.all(np.isin(np.asarray(actions[:, 0]), [0, 1, 2]))
    assert "general_positions" not in CR.ScriptInputs._fields


def test_rollout_reset_and_pipeline_roundtrip_script_state():
    first = _state()
    pool = jax.tree.map(lambda value: jnp.stack((value, value)), first)
    env = GeneralsEnv(mode="competition", pool_size=2)
    spec = CR.ProducerSpec(num_envs=1, rollout_length=1, episode_horizon=1)
    carry = CR.initialize_from_pool(pool, jax.random.PRNGKey(13), num_envs=1)
    carry = carry._replace(
        script_states=carry.script_states._replace(
            build_count=jnp.ones((1, 2), dtype=jnp.int32) * 7,
            baton_row=jnp.ones((1, 2), dtype=jnp.int32) * 4,
        )
    )
    routes = jnp.full((1, 2), CR.SCRIPT_ROUTES["pass"], dtype=jnp.int32)
    chunk = CR.make_rollout_producer(env, spec)(carry, pool, routes)
    expected = CR.initial_script_state((1, 2))
    for name in CR.ScriptState._fields:
        np.testing.assert_array_equal(
            getattr(chunk.final_carry.script_states, name), getattr(expected, name)
        )

    arrays = CP._raw_chunk_arrays(chunk, contract_sha256="a" * 64, sequence=0)
    recovered = CP._carry_from_arrays(arrays)
    for name in CR.ScriptState._fields:
        np.testing.assert_array_equal(
            getattr(recovered.script_states, name),
            getattr(chunk.final_carry.script_states, name),
        )
