from types import SimpleNamespace

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from generals.agents.harvester_agent import harvester_action
from generals.agents.hunter_agent import HunterAgent
from generals.core import game
from generals.core.env import GeneralsEnv
from scripts import stage7_evaluate as S7
from training import collector as R
from training import critic as C
from training import critic_features as CF
from training import features as F
from training import learner as L
from training import memory as M
from training import policy as P
from training import population_collector as PC
from training import wire as W


PASS = jnp.array([P.ENGINE_KIND_PASS, 0, 0, 0, 0], dtype=jnp.int32)


def _assert_trees_equal(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for actual_leaf, expected_leaf in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        np.testing.assert_array_equal(actual_leaf, expected_leaf)


def _actor_inputs(*, move_sites=()):
    side = 3
    planes = jnp.zeros((len(F.CHANNELS), side, side), dtype=jnp.float32)
    planes = planes.at[F.CHANNELS.index("active")].set(1.0)
    move_mask = jnp.zeros((P.NUM_MOVE_CHANNELS, side, side), dtype=jnp.bool_)
    for channel, row, column in move_sites:
        move_mask = move_mask.at[channel, row, column].set(True)
    return F.ActorInputs(
        planes=planes,
        scalars=jnp.zeros((len(F.SCALARS),), dtype=jnp.float32),
        move_mask8=move_mask,
        build_mask=jnp.zeros((side, side), dtype=jnp.bool_),
        active=jnp.ones((side, side), dtype=jnp.bool_),
    )


def _assert_legal_for_inputs(action, inputs):
    decoded = P.decode_action(
        action, inputs.build_mask.shape[0], inputs.build_mask.shape[1]
    )
    assert bool(decoded.valid)
    if int(decoded.action_type) == P.TYPE_MOVE:
        assert bool(inputs.move_mask8.reshape(-1)[decoded.conditional_index])
    else:
        assert int(decoded.action_type) == P.TYPE_PASS


def test_actor_parameter_stacks_have_only_a_two_seat_axis_and_correct_order():
    learner = {
        "scalar": jnp.float32(1.0),
        "vector": jnp.array([2.0, 3.0], dtype=jnp.float32),
    }
    opponent = {
        "scalar": jnp.float32(10.0),
        "vector": jnp.array([20.0, 30.0], dtype=jnp.float32),
    }

    seat0 = PC.stack_actor_params(learner, opponent, learner_seat=0)
    seat1 = PC.stack_actor_params(learner, opponent, learner_seat=1)

    np.testing.assert_array_equal(seat0["scalar"], [1.0, 10.0])
    np.testing.assert_array_equal(seat1["scalar"], [10.0, 1.0])
    np.testing.assert_array_equal(seat0["vector"], [[2.0, 3.0], [20.0, 30.0]])
    np.testing.assert_array_equal(seat1["vector"], [[20.0, 30.0], [2.0, 3.0]])
    for original, stacked in zip(
        jax.tree.leaves(learner), jax.tree.leaves(seat0), strict=True
    ):
        assert stacked.shape == (R.NUM_PLAYERS, *original.shape)

    with pytest.raises(ValueError, match="learner_seat"):
        PC.stack_actor_params(learner, opponent, learner_seat=2)
    with pytest.raises(TypeError, match="trees must match"):
        PC.stack_actor_params(learner, {"other": jnp.float32(1)}, 0)
    with pytest.raises(ValueError, match="identical shapes"):
        PC.stack_actor_params(
            learner,
            {
                "scalar": jnp.float32(10.0),
                "vector": jnp.array([20.0], dtype=jnp.float32),
            },
            0,
        )
    with pytest.raises(TypeError, match="identical dtypes"):
        PC.stack_actor_params(
            learner,
            {
                "scalar": jnp.int32(10),
                "vector": jnp.array([20, 30], dtype=jnp.int32),
            },
            0,
        )


def test_routed_script_params_put_the_script_on_only_the_opponent_seat():
    learner = {"tag": jnp.array([4.0, 5.0], dtype=jnp.float32)}
    for script, route in PC.SCRIPT_NAMES.items():
        learner0 = PC.routed_script_params(learner, 0, script)
        learner1 = PC.routed_script_params(learner, 1, script)
        np.testing.assert_array_equal(learner0.route, [0, route])
        np.testing.assert_array_equal(learner1.route, [route, 0])
        np.testing.assert_array_equal(
            learner0.actor_params["tag"], [[4.0, 5.0], [4.0, 5.0]]
        )
        assert learner0.actor_params["tag"].shape == (2, 2)

    with pytest.raises(ValueError, match="unknown scripted opponent"):
        PC.routed_script_params(learner, 0, "unknown")


def test_script_catalog_and_provenance_include_strong_repository_agents():
    assert PC.POPULATION_COLLECTOR_VERSION == 2
    assert PC.SCRIPT_POLICY_VERSION == 2
    assert PC.SCRIPT_NAMES == {
        "expander": 1,
        "random": 2,
        "pass": 3,
        "hunter": 4,
        "harvester": 5,
    }


def test_host_selected_script_does_not_trace_unrelated_agents(monkeypatch):
    inputs = _actor_inputs()

    def forbidden(*_args):
        raise AssertionError("static expander dispatch traced a BFS policy")

    monkeypatch.setattr(PC, "_hunter_action", forbidden)
    monkeypatch.setattr(PC, "_harvester_action", forbidden)
    apply = jax.jit(
        lambda actor_inputs, key: PC.scripted_action_by_name(
            "expander", actor_inputs, key
        )
    )
    action, log_prob, valid = apply(inputs, jrandom.PRNGKey(11))
    np.testing.assert_array_equal(action, PASS)
    assert float(log_prob) == 0.0
    assert bool(valid)


def test_grouped_collector_builds_one_lazy_executable_per_script():
    env = GeneralsEnv(grid_dims=(3, 3), pool_size=1)
    executables = PC.make_grouped_collector(
        env,
        1,
        L.PPOConfig(rollout_length=1),
    )
    assert set(executables.per_seat_scripted) == set(PC.SCRIPT_NAMES)
    assert len(
        {id(value) for value in executables.per_seat_scripted.values()}
    ) == len(PC.SCRIPT_NAMES)


def _expander_inputs_from_frame(frame):
    height, width = frame.type_grid.shape
    side = F.ACTOR_BOARD_SIZE
    types = np.asarray(frame.type_grid)
    owners = np.asarray(frame.owner_grid)
    armies = np.asarray(frame.army_grid)
    planes = np.zeros((len(F.CHANNELS), side, side), dtype=np.float32)
    active = np.zeros((side, side), dtype=bool)
    active[:height, :width] = True
    planes[F.CHANNELS.index("active")] = active
    planes[F.CHANNELS.index("owner_me"), :height, :width] = (
        owners == W.OWNER_ME
    )
    planes[F.CHANNELS.index("owner_opp_visible"), :height, :width] = (
        owners == W.OWNER_OPP
    )
    planes[F.CHANNELS.index("neutral_visible"), :height, :width] = (
        (owners == W.OWNER_NEUTRAL)
        & (types != W.TYPE_FOG)
        & (types != W.TYPE_STRUCTURE_IN_FOG)
    )
    planes[F.CHANNELS.index("structure_in_fog"), :height, :width] = (
        types == W.TYPE_STRUCTURE_IN_FOG
    )
    planes[F.CHANNELS.index("army_log"), :height, :width] = (
        np.log1p(armies.astype(np.float32)) / np.log(np.float32(500.0))
    )

    move_mask = np.zeros((P.NUM_MOVE_CHANNELS, side, side), dtype=bool)
    for row in range(height):
        for column in range(width):
            if owners[row, column] != W.OWNER_ME or armies[row, column] <= 1:
                continue
            for direction, (delta_row, delta_column) in enumerate(
                ((-1, 0), (1, 0), (0, -1), (0, 1))
            ):
                next_row = row + delta_row
                next_column = column + delta_column
                if not (0 <= next_row < height and 0 <= next_column < width):
                    continue
                if types[next_row, next_column] in (
                    W.TYPE_MOUNTAIN,
                    W.TYPE_STRUCTURE_IN_FOG,
                ):
                    continue
                move_mask[direction, row, column] = True

    return F.ActorInputs(
        planes=jnp.asarray(planes),
        scalars=jnp.zeros((len(F.SCALARS),), dtype=jnp.float32),
        move_mask8=jnp.asarray(move_mask),
        build_mask=jnp.zeros((side, side), dtype=bool),
        active=jnp.asarray(active),
    )


def _random_wire_frame(rng, frame_index):
    height = int(rng.integers(2, F.ACTOR_BOARD_SIZE + 1))
    width = int(rng.integers(2, F.ACTOR_BOARD_SIZE + 1))
    types = rng.integers(0, 6, size=(height, width), dtype=np.int32)
    owners = rng.integers(0, 3, size=(height, width), dtype=np.int32)
    armies = rng.integers(0, 600, size=(height, width), dtype=np.int32)
    if frame_index % 23 == 0:
        owners.fill(W.OWNER_NEUTRAL)
    elif frame_index % 29 == 0:
        armies[owners == W.OWNER_ME] = 1
    return W.WireFrame(
        type_grid=jnp.asarray(types),
        owner_grid=jnp.asarray(owners),
        army_grid=jnp.asarray(armies),
        turn=jnp.int32(frame_index),
        my_land=jnp.int32(np.sum(owners == W.OWNER_ME)),
        my_army=jnp.int32(np.sum(armies[owners == W.OWNER_ME])),
        opp_land=jnp.int32(np.sum(owners == W.OWNER_OPP)),
        opp_army=jnp.int32(np.sum(armies[owners == W.OWNER_OPP])),
    )


def test_expander_matches_stage7_bundled_contract_over_random_wire_frames():
    rng = np.random.default_rng(20260805)
    frames = tuple(_random_wire_frame(rng, index) for index in range(512))
    inputs = tuple(_expander_inputs_from_frame(frame) for frame in frames)
    batched_inputs = jax.tree.map(lambda *values: jnp.stack(values), *inputs)
    actual, _ = jax.jit(jax.vmap(PC._expander_action))(batched_inputs)
    expected = jnp.stack(
        [
            S7._bundled_expander_action(
                frame, jnp.asarray(frame.type_grid.shape, dtype=jnp.int32)
            )
            for frame in frames
        ]
    )
    np.testing.assert_array_equal(actual, expected)


def test_expander_uses_row_major_ties_fallback_and_integer_capture_threshold():
    types = np.full((3, 3), W.TYPE_PLAIN, dtype=np.int32)
    types[1, 0] = W.TYPE_MOUNTAIN
    owners = np.full((3, 3), W.OWNER_NEUTRAL, dtype=np.int32)
    owners[0, 0] = W.OWNER_ME
    owners[1, 1] = W.OWNER_ME

    def frame(armies):
        return W.WireFrame(
            type_grid=jnp.asarray(types),
            owner_grid=jnp.asarray(owners),
            army_grid=jnp.asarray(armies, dtype=jnp.int32),
            turn=jnp.int32(0),
            my_land=jnp.int32(2),
            my_army=jnp.int32(armies[0, 0] + armies[1, 1]),
            opp_land=jnp.int32(0),
            opp_army=jnp.int32(0),
        )

    capture_tie = np.zeros((3, 3), dtype=np.int32)
    capture_tie[0, 0] = capture_tie[1, 1] = 5
    no_capture = np.full((3, 3), 4, dtype=np.int32)
    no_capture[0, 0] = no_capture[1, 1] = 5
    threshold = np.full((3, 3), 9, dtype=np.int32)
    threshold[0, 0] = 242
    threshold[0, 1] = 241
    threshold[1, 1] = 10
    threshold[2, 1] = 0

    cases = (
        (capture_tie, [0, 0, 0, 3, 0]),
        (no_capture, [0, 0, 0, 3, 0]),
        (threshold, [0, 1, 1, 1, 0]),
    )
    for armies, expected in cases:
        wire_frame = frame(armies)
        action, _ = PC._expander_action(
            _expander_inputs_from_frame(wire_frame)
        )
        np.testing.assert_array_equal(action, expected)
        np.testing.assert_array_equal(
            action,
            S7._bundled_expander_action(
                wire_frame, jnp.asarray((3, 3), dtype=jnp.int32)
            ),
        )


def test_expander_integer_decode_round_trip_is_exact_through_599():
    armies = jnp.arange(600, dtype=jnp.float32).reshape(20, 30)
    inputs = F.ActorInputs(
        planes=jnp.zeros((len(F.CHANNELS), 20, 30), dtype=jnp.float32).at[
            F.CHANNELS.index("army_log")
        ].set(jnp.log1p(armies) / jnp.log(jnp.float32(500.0))),
        scalars=jnp.zeros((len(F.SCALARS),), dtype=jnp.float32),
        move_mask8=jnp.zeros((P.NUM_MOVE_CHANNELS, 20, 30), dtype=bool),
        build_mask=jnp.zeros((20, 30), dtype=bool),
        active=jnp.ones((20, 30), dtype=bool),
    )
    assert PC._decoded_armies(inputs).dtype == jnp.int32
    np.testing.assert_array_equal(PC._decoded_armies(inputs), armies)


def test_hunter_and_harvester_use_wire_inputs_and_stay_inside_active_board():
    state = _state(3)
    engine_observation = game.get_observation(state, 0)
    frame = W.encode_wire(engine_observation)
    inputs = F.actor_inputs(
        frame,
        M.init_from_frame(frame),
        jnp.int32(0),
        state.grid_dims,
    )
    observation = PC._observation_from_inputs(inputs)
    assert bool(jnp.all(observation.mountains[~inputs.active]))

    key = jrandom.PRNGKey(7)
    expected = {
        "hunter": HunterAgent("test-hunter").act(engine_observation, key),
        "harvester": harvester_action(key, engine_observation),
    }
    for name in ("hunter", "harvester"):
        action, log_prob, valid = PC.scripted_action(
            PC.SCRIPT_NAMES[name], inputs, key
        )
        assert bool(valid)
        assert float(log_prob) == 0.0
        np.testing.assert_array_equal(action, [0, 0, 0, 1, 1])
        np.testing.assert_array_equal(action, expected[name])
        _assert_legal_for_inputs(action, inputs)


def test_script_legality_boundary_reports_failure_and_returns_canonical_pass():
    inputs = _actor_inputs()
    illegal = jnp.asarray([0, 1, 1, 3, 0], dtype=jnp.int32)
    action, valid = PC._checked_script_action(illegal, inputs)
    assert not bool(valid)
    np.testing.assert_array_equal(action, PASS)

    noncanonical_pass = jnp.asarray([1, 2, 2, 3, 1], dtype=jnp.int32)
    action, valid = PC._checked_script_action(noncanonical_pass, inputs)
    assert bool(valid)
    np.testing.assert_array_equal(action, PASS)

    for route in (0, len(PC.SCRIPT_NAMES) + 1, 999):
        action, log_prob, valid = PC.scripted_action(
            route, inputs, jrandom.PRNGKey(8)
        )
        assert not bool(valid)
        assert float(log_prob) == 0.0
        np.testing.assert_array_equal(action, PASS)

    with pytest.raises(ValueError, match="scalar"):
        PC.scripted_action(
            jnp.asarray([PC.SCRIPT_EXPANDER]),
            inputs,
            jrandom.PRNGKey(9),
        )
    with pytest.raises(TypeError, match="integer dtype"):
        PC.scripted_action(1.0, inputs, jrandom.PRNGKey(10))


def test_expander_random_and_pass_scripts_emit_legal_actions_or_pass():
    inputs = _actor_inputs(move_sites=((P.DIRECTION_NAMES.index("right"), 1, 1),))
    planes = inputs.planes
    planes = planes.at[F.CHANNELS.index("owner_me"), 1, 1].set(1.0)
    planes = planes.at[F.CHANNELS.index("neutral_visible"), 1, 2].set(1.0)
    planes = planes.at[F.CHANNELS.index("army_log"), 1, 1].set(
        jnp.log1p(jnp.float32(5.0)) / jnp.log(jnp.float32(500.0))
    )
    inputs = inputs._replace(planes=planes)

    expanded, expander_log_prob = PC._expander_action(inputs)
    np.testing.assert_array_equal(expanded, [0, 1, 1, 3, 0])
    assert float(expander_log_prob) == 0.0
    _assert_legal_for_inputs(expanded, inputs)

    random_action, random_log_prob = PC._random_action(
        inputs, jrandom.PRNGKey(1)
    )
    _assert_legal_for_inputs(random_action, inputs)
    assert float(random_log_prob) == 0.0

    two_moves = inputs._replace(
        move_mask8=inputs.move_mask8.at[0, 1, 1].set(True)
    )
    random_action, random_log_prob = PC._random_action(
        two_moves, jrandom.PRNGKey(2)
    )
    _assert_legal_for_inputs(random_action, two_moves)
    assert float(random_log_prob) == pytest.approx(-np.log(2.0))

    passed, pass_log_prob = PC._pass_action(inputs)
    np.testing.assert_array_equal(passed, PASS)
    assert float(pass_log_prob) == 0.0

    no_moves = _actor_inputs()
    for action, log_prob in (
        PC._expander_action(no_moves),
        PC._random_action(no_moves, jrandom.PRNGKey(3)),
        PC._pass_action(no_moves),
    ):
        np.testing.assert_array_equal(action, PASS)
        assert float(log_prob) == 0.0
        _assert_legal_for_inputs(action, no_moves)


def _state(tag):
    grid = jnp.zeros((4, 4), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[3, 3].set(2)
    state = game.create_initial_state(grid)
    return state._replace(
        armies=state.armies.at[0, 0].set(jnp.int32(5 + tag)),
    )


def _pool(size=8):
    return jax.tree.map(
        lambda *leaves: jnp.stack(leaves),
        *(_state(tag) for tag in range(size)),
    )


def _tagged_network_policy(params, _inputs, _key):
    return PASS, jnp.asarray(params, dtype=jnp.float32)


def _tagged_script_policy(params, _inputs, _key):
    log_prob = jnp.where(
        params.route == 0,
        params.actor_params,
        jnp.float32(100.0) + params.route.astype(jnp.float32),
    )
    return PASS, log_prob


def _tagged_critic(params, inputs):
    turn = jnp.rint(
        inputs.scalars[CF.SCALARS.index("turn_frac")]
        * jnp.float32(F.TOTAL_TURNS)
    )
    seat = inputs.scalars[CF.SCALARS.index("learner_seat")]
    value = jnp.asarray(params, dtype=jnp.float32) + turn + seat / 4.0
    return C.CriticOutputs(full_value=value, opening_value=-value)


def _collector_case():
    pool = _pool()
    env = GeneralsEnv(
        grid_dims=(4, 4),
        pool_size=8,
        truncation=20,
        build_castles=False,
        deathtouch_turn=None,
    )
    state = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(19),
        num_envs=6,
        symmetries=jnp.zeros((6,), dtype=jnp.int32),
    )
    common = {"critic_apply": _tagged_critic}
    scripted_collect = R.make_rollout_chunk(
        env,
        1,
        policy_apply=_tagged_script_policy,
        actor_params_mode=R.ACTOR_PARAMS_PER_SEAT,
        **common,
    )
    executables = PC.GroupedCollectorExecutables(
        shared_network=R.make_rollout_chunk(
            env,
            1,
            policy_apply=_tagged_network_policy,
            actor_params_mode=R.ACTOR_PARAMS_SHARED,
            **common,
        ),
        per_seat_network=R.make_rollout_chunk(
            env,
            1,
            policy_apply=_tagged_network_policy,
            actor_params_mode=R.ACTOR_PARAMS_PER_SEAT,
            **common,
        ),
        per_seat_scripted={
            script: scripted_collect for script in PC.SCRIPT_NAMES
        },
    )
    groups = (
        SimpleNamespace(
            kind=PC.KIND_LATEST,
            opponent_id="latest",
            lane_indices=(4, 1),
        ),
        SimpleNamespace(
            kind=PC.KIND_HISTORICAL,
            opponent_id="history-seat0",
            learner_seat=0,
            lane_indices=(5,),
        ),
        SimpleNamespace(
            kind=PC.KIND_HISTORICAL,
            opponent_id="history-seat1",
            learner_seat=1,
            lane_indices=(0,),
        ),
        SimpleNamespace(
            kind=PC.KIND_SCRIPTED,
            opponent_id="script:expander",
            learner_seat=0,
            lane_indices=(3,),
        ),
        SimpleNamespace(
            kind=PC.KIND_SCRIPTED,
            opponent_id="script:pass",
            learner_seat=1,
            lane_indices=(2,),
        ),
    )
    return env, pool, state, executables, groups


def test_grouped_collection_restores_original_noncontiguous_lane_order():
    _, pool, state, executables, groups = _collector_case()
    rollout = PC.collect_population_rollout(
        executables,
        groups,
        learner_params=jnp.float32(10.0),
        archived_params={
            "history-seat0": jnp.float32(20.0),
            "history-seat1": jnp.float32(30.0),
        },
        critic_params=jnp.float32(7.0),
        collector_state=state,
        pool=pool,
    )
    jax.block_until_ready(rollout.chunk)

    # These tags pin shared routing, both historical seat orders, both script
    # seat orders, and scatter back to the original global lane indices.
    np.testing.assert_array_equal(
        rollout.chunk.steps.behavior_log_probs[0],
        [
            [30.0, 10.0],
            [10.0, 10.0],
            [103.0, 10.0],
            [10.0, 101.0],
            [10.0, 10.0],
            [10.0, 20.0],
        ],
    )
    np.testing.assert_array_equal(
        rollout.actor_training_mask,
        [
            [False, True],
            [True, True],
            [False, True],
            [True, False],
            [True, True],
            [True, False],
        ],
    )
    np.testing.assert_array_equal(rollout.learner_seats, [1, -1, 1, 0, -1, 0])
    assert rollout.opponent_ids == (
        "history-seat1",
        "latest",
        "script:pass",
        "script:expander",
        "latest",
        "history-seat0",
    )
    assert rollout.groups == (
        {
            "kind": PC.KIND_LATEST,
            "opponent_id": "latest",
            "learner_seat": -1,
            "lanes": 2,
        },
        {
            "kind": PC.KIND_HISTORICAL,
            "opponent_id": "history-seat0",
            "learner_seat": 0,
            "lanes": 1,
        },
        {
            "kind": PC.KIND_HISTORICAL,
            "opponent_id": "history-seat1",
            "learner_seat": 1,
            "lanes": 1,
        },
        {
            "kind": PC.KIND_SCRIPTED,
            "opponent_id": "script:expander",
            "learner_seat": 0,
            "lanes": 1,
        },
        {
            "kind": PC.KIND_SCRIPTED,
            "opponent_id": "script:pass",
            "learner_seat": 1,
            "lanes": 1,
        },
    )

    # Every route emitted the same pass action, so an independent whole-batch
    # collection is an exact oracle for every physical and continuation leaf.
    baseline = executables.shared_network(
        jnp.float32(10.0),
        jnp.float32(7.0),
        state,
        pool,
        None,
    )
    jax.block_until_ready(baseline)
    _assert_trees_equal(rollout.chunk.final_state, baseline.final_state)
    _assert_trees_equal(rollout.chunk.final_values, baseline.final_values)
    _assert_trees_equal(
        rollout.chunk.steps._replace(
            behavior_log_probs=baseline.steps.behavior_log_probs
        ),
        baseline.steps,
    )


def test_grouped_collection_rejects_overlap_gap_and_missing_archive_actor():
    _, pool, state, executables, groups = _collector_case()
    kwargs = {
        "learner_params": jnp.float32(10.0),
        "archived_params": {
            "history-seat0": jnp.float32(20.0),
            "history-seat1": jnp.float32(30.0),
        },
        "critic_params": jnp.float32(7.0),
        "collector_state": state,
        "pool": pool,
    }

    overlap = (
        groups[0],
        SimpleNamespace(
            kind=PC.KIND_HISTORICAL,
            opponent_id="history-seat0",
            learner_seat=0,
            lane_indices=(1,),
        ),
    )
    with pytest.raises(ValueError, match="must not overlap"):
        PC.collect_population_rollout(executables, overlap, **kwargs)

    with pytest.raises(ValueError, match="partition every collector lane"):
        PC.collect_population_rollout(executables, groups[:-1], **kwargs)

    missing = (
        SimpleNamespace(
            kind=PC.KIND_HISTORICAL,
            opponent_id="not-loaded",
            learner_seat=0,
            lane_indices=tuple(range(6)),
        ),
    )
    with pytest.raises(KeyError, match="archived actor parameters missing"):
        PC.collect_population_rollout(executables, missing, **kwargs)
