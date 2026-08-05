"""Stage 4 asymmetric centralized-critic acceptance tests."""

import itertools
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from training import critic as C
from training import critic_features as CF
from training import features as F
from training import memory as M
from training import network as N
from training import symmetry as S
from training.golden import load_golden
from training.wire import OWNER_ME, OWNER_NEUTRAL, OWNER_OPP
from tests.test_memory_automaton import board, frame, give


STAGE1_GOLDEN = Path(__file__).parent / "goldens" / "stage1_memory_v1.txt"


def memories_for(state):
    frames = []
    memories = []
    for player in (0, 1):
        wire = frame(state, player)
        frames.append(wire)
        # Synthetic continuation fixtures may set a later physical time. The
        # frame-zero copy satisfies the mountain-inference precondition.
        memories.append(M.init_from_frame(wire._replace(turn=jnp.int32(0))))
    return CF.stack_observed_memories(
        frames[0], memories[0], frames[1], memories[1]
    )


def critic_inputs_for(state, learner_seat=0):
    return CF.critic_inputs(state, memories_for(state), learner_seat)


def fresh_params(seed=0):
    return C.init_critic(jrandom.PRNGKey(seed))


def test_critic_versions_architecture_and_parameter_tree_are_separate():
    assert CF.CRITIC_INPUT_ABI_VERSION == 1
    assert C.CRITIC_MODEL_VERSION == 1
    assert C.CRITIC_INITIALIZATION_VERSION == 1
    assert len(CF.CHANNELS) == C.NUM_INPUT_PLANES == 31
    assert len(CF.SCALARS) == C.NUM_INPUT_SCALARS == 16
    expected_truth = (
        "active",
        "passable_true",
        "mountains_true",
        "owner_learner_true",
        "owner_opponent_true",
        "owner_neutral_true",
        "general_learner_true",
        "general_opponent_true",
        "castle_learner_true",
        "castle_opponent_true",
        "castle_neutral_true",
        "army_log_true",
        "army_linear_true",
    )
    expected_memory = (
        "initial_mountains",
        "known_castles",
        "enemy_general",
        "last_owner_me",
        "last_owner_opp",
        "last_owner_neutral",
        "last_army_log",
        "staleness",
        "never_seen",
    )
    assert CF.TRUTH_CHANNELS == expected_truth
    assert CF.MEMORY_CHANNELS == expected_memory
    assert CF.CHANNELS == (
        expected_truth
        + tuple(f"learner_memory_{name}" for name in expected_memory)
        + tuple(f"opponent_memory_{name}" for name in expected_memory)
    )
    assert CF.SCALARS == (
        "turn_frac",
        "turns_left_frac",
        "structure_parity",
        "land_tick_phase",
        "deathtouch_countdown",
        "deathtouch_active",
        "learner_seat",
        "active_frac",
        "learner_land_frac_true",
        "opponent_land_frac_true",
        "learner_army_log_true",
        "opponent_army_log_true",
        "land_diff_frac_true",
        "army_diff_log_true",
        "learner_castle_frac_true",
        "opponent_castle_frac_true",
    )
    assert CF.TRUTH_SLICE == slice(0, 13)
    assert CF.LEARNER_MEMORY_SLICE == slice(13, 22)
    assert CF.OPPONENT_MEMORY_SLICE == slice(22, 31)
    assert C.BOARD_SIZE == F.ACTOR_BOARD_SIZE == 21
    assert C.CHANNELS == 48
    assert C.DILATIONS == (1, 2, 4, 3)
    assert C.POOL_BLOCKS == (1, 3)
    assert C.RECEPTIVE_FIELD_RADIUS == 21
    assert C.RECEPTIVE_FIELD_SIZE == 43
    assert C.RECEPTIVE_FIELD_SIZE >= 2 * C.BOARD_SIZE - 1
    assert C.SCALAR_HIDDEN == 64
    assert C.SCALAR_EMBED == 32
    assert C.VALUE_HIDDEN == 64
    assert C.RESIDUAL_CONV2_INIT_SCALE == pytest.approx(1.0 / np.sqrt(8.0))

    params = fresh_params()
    assert params["stem"]["w"].shape == (48, 31, 3, 3)
    assert params["scalar_mlp"]["hidden"]["w"].shape == (64, 16)
    assert params["scalar_mlp"]["out"]["w"].shape == (32, 64)
    assert len(params["blocks"]) == 4
    for index, block_params in enumerate(params["blocks"]):
        assert block_params["conv1"]["w"].shape == (48, 48, 3, 3)
        assert block_params["conv2"]["w"].shape == (48, 48, 3, 3)
        assert block_params["film"]["w"].shape == (96, 32)
        assert ("pool" in block_params) is (index in C.POOL_BLOCKS)
        if "pool" in block_params:
            assert block_params["pool"]["w"].shape == (48, 96)
    assert set(params["heads"]) == {"full", "opening"}
    for head in params["heads"].values():
        assert head["hidden"]["w"].shape == (64, 128)
        assert head["out"]["w"].shape == (1, 64)
    assert sum(int(value.size) for value in jax.tree.leaves(params)) == 221_506
    assert all(
        np.asarray(value).dtype == np.float32
        for value in jax.tree.leaves(params)
    )

    actor_params = N.init_actor(jrandom.PRNGKey(0))
    assert set(params) != set(actor_params)
    assert len(params["blocks"]) != len(actor_params["blocks"])
    assert "heads" in params and "heads" not in actor_params


def test_critic_inputs_and_forward_cover_all_competition_dimensions():
    dimensions = tuple(itertools.product(range(18, 22), repeat=2))
    samples = [
        critic_inputs_for(give(board((height, width)), 0, (1, 1), 7))
        for height, width in dimensions
    ]
    batch = jax.tree.map(lambda *values: jnp.stack(values), *samples)
    params = fresh_params(3)
    outputs = jax.jit(jax.vmap(C.critic_forward, in_axes=(None, 0)))(
        params, batch
    )

    assert batch.planes.shape == (16, 31, 21, 21)
    assert batch.scalars.shape == (16, 16)
    assert batch.active.shape == (16, 21, 21)
    assert batch.planes.dtype == jnp.float32
    assert batch.scalars.dtype == jnp.float32
    assert batch.active.dtype == jnp.bool_
    np.testing.assert_array_equal(
        np.asarray(batch.active.sum(axis=(1, 2))),
        np.asarray([height * width for height, width in dimensions]),
    )
    assert outputs.full_value.shape == (16,)
    assert outputs.opening_value.shape == (16,)
    assert bool(jnp.all(jnp.isfinite(outputs.full_value)))
    assert bool(jnp.all(jnp.isfinite(outputs.opening_value)))
    inactive = ~batch.active
    assert bool(jnp.all(jnp.where(inactive[:, None], batch.planes, 0.0) == 0.0))

    def loss(critic_params):
        output = C.critic_forward(critic_params, samples[0])
        return jnp.square(output.full_value - 0.5) + jnp.square(
            output.opening_value + 0.25
        )

    value, gradients = jax.jit(jax.value_and_grad(loss))(params)
    assert bool(jnp.isfinite(value))
    assert all(
        bool(jnp.all(jnp.isfinite(gradient)))
        for gradient in jax.tree.leaves(gradients)
    )
    assert float(jnp.max(jnp.abs(gradients["stem"]["w"]))) > 0.0
    for name in ("full", "opening"):
        assert float(
            jnp.max(jnp.abs(gradients["heads"][name]["out"]["w"]))
        ) > 0.0


def test_privileged_channels_and_memories_follow_learner_perspective():
    state = board(
        (8, 9), mountains=[(2, 3)], castles=[(4, 4, 7)]
    )
    state = give(give(state, 0, (1, 1), 11), 1, (6, 7), 13)
    state = state._replace(
        ownership=state.ownership.at[0, 4, 4].set(True),
        ownership_neutral=state.ownership_neutral.at[4, 4].set(False),
    )
    frame0, frame1 = (frame(state, player) for player in (0, 1))
    memory0 = M.init_from_frame(frame0)
    memory1 = M.init_from_frame(frame1)
    memory0 = memory0._replace(
        known_castles=memory0.known_castles.at[1, 2].set(True)
    )
    memory1 = memory1._replace(
        known_castles=memory1.known_castles.at[2, 1].set(True)
    )
    memories = CF.stack_observed_memories(
        frame0, memory0, frame1, memory1
    )
    p0 = CF.critic_inputs(state, memories, 0)
    p1 = CF.critic_inputs(state, memories, 1)

    own = CF.CHANNELS.index("owner_learner_true")
    other = CF.CHANNELS.index("owner_opponent_true")
    own_general = CF.CHANNELS.index("general_learner_true")
    other_general = CF.CHANNELS.index("general_opponent_true")
    own_known = CF.CHANNELS.index("learner_memory_known_castles")
    other_known = CF.CHANNELS.index("opponent_memory_known_castles")
    np.testing.assert_array_equal(p0.planes[own, :8, :9], state.ownership[0])
    np.testing.assert_array_equal(p0.planes[other, :8, :9], state.ownership[1])
    np.testing.assert_array_equal(p1.planes[own, :8, :9], state.ownership[1])
    np.testing.assert_array_equal(p1.planes[other, :8, :9], state.ownership[0])
    assert float(p0.planes[own_general, 0, 0]) == 1.0
    assert float(p0.planes[other_general, 7, 8]) == 1.0
    assert float(p1.planes[own_general, 7, 8]) == 1.0
    assert float(p1.planes[other_general, 0, 0]) == 1.0
    assert float(p0.planes[own_known, 1, 2]) == 1.0
    assert float(p0.planes[other_known, 2, 1]) == 1.0
    assert float(p1.planes[own_known, 2, 1]) == 1.0
    assert float(p1.planes[other_known, 1, 2]) == 1.0
    assert float(p0.scalars[CF.SCALARS.index("learner_seat")]) == 0.0
    assert float(p1.scalars[CF.SCALARS.index("learner_seat")]) == 1.0

    transferred = state._replace(
        ownership=jnp.stack(
            [
                state.ownership[0] | state.ownership[1],
                jnp.zeros_like(state.ownership[1]),
            ]
        ),
        winner=jnp.int32(0),
    )
    terminal = CF.critic_inputs(transferred, memories, 0)
    assert float(terminal.planes[own_general, 0, 0]) == 1.0
    assert float(terminal.planes[other_general, 7, 8]) == 1.0


def test_hidden_truth_cannot_change_actor_but_can_change_critic_value():
    state = give(
        give(board(8, mountains=[(3, 2)]), 1, (3, 3), 4),
        1,
        (5, 2),
        12,
    )
    hidden_swap = state._replace(
        armies=state.armies.at[3, 3].set(12).at[5, 2].set(4)
    )
    wire0 = frame(state, 0)
    swapped_wire0 = frame(hidden_swap, 0)
    for left, right in zip(wire0, swapped_wire0):
        np.testing.assert_array_equal(left, right)
    memory0 = M.init_from_frame(wire0)
    swapped_memory0 = M.init_from_frame(swapped_wire0)
    actor0 = F.actor_inputs(wire0, memory0, seat=0)
    swapped_actor0 = F.actor_inputs(swapped_wire0, swapped_memory0, seat=0)
    for left, right in zip(actor0, swapped_actor0):
        np.testing.assert_array_equal(left, right)
    actor_params = N.init_actor(jrandom.PRNGKey(17))
    for left, right in zip(
        N.actor_forward(actor_params, actor0),
        N.actor_forward(actor_params, swapped_actor0),
    ):
        np.testing.assert_array_equal(left, right)

    fixed_memories = memories_for(state)
    critic0 = CF.critic_inputs(state, fixed_memories, 0)
    swapped_critic0 = CF.critic_inputs(hidden_swap, fixed_memories, 0)
    assert not bool(jnp.array_equal(critic0.planes, swapped_critic0.planes))
    np.testing.assert_array_equal(critic0.scalars, swapped_critic0.scalars)

    params = jax.tree.map(jnp.zeros_like, fresh_params(5))
    army_linear = CF.CHANNELS.index("army_linear_true")
    mountain = CF.CHANNELS.index("mountains_true")
    params["stem"]["w"] = (
        params["stem"]["w"]
        .at[0, army_linear, 1, 1]
        .set(1.0)
        .at[0, mountain, 1, 0]
        .set(10.0)
    )
    params["stem"]["b"] = params["stem"]["b"].at[0].set(-10.0)
    params["heads"]["full"]["hidden"]["w"] = params["heads"][
        "full"
    ]["hidden"]["w"].at[0, 0].set(1.0)
    params["heads"]["full"]["out"]["w"] = params["heads"]["full"][
        "out"
    ]["w"].at[0, 0].set(1.0)
    value = C.critic_forward(params, critic0).full_value
    swapped_value = C.critic_forward(params, swapped_critic0).full_value
    assert float(value) > 0.0
    assert float(swapped_value) > float(value)


def test_terminal_targets_distinguish_outcomes_and_nonterminal_boundaries():
    cases = (
        (True, 0, 0, 1.0, True),
        (True, 0, 1, -1.0, True),
        (True, 1, 0, -1.0, True),
        (True, 1, 1, 1.0, True),
        (True, -1, 0, 0.0, True),
        (True, -1, 1, 0.0, True),
        (False, -1, 0, 0.0, False),
        (False, -1, 1, 0.0, False),
    )
    for terminated, winner, seat, expected_value, expected_valid in cases:
        target = C.terminal_target(terminated, winner, seat)
        assert float(target.value) == expected_value
        assert bool(target.valid) is expected_valid
    values = jnp.asarray([0.75, -0.25], dtype=jnp.float32)
    np.testing.assert_array_equal(
        C.transform_value_perspective(values, 0, 0), values
    )
    np.testing.assert_array_equal(
        C.transform_value_perspective(values, 0, 1), -values
    )


def test_full_and_opening_heads_and_losses_are_independently_addressable():
    inputs = critic_inputs_for(give(board((18, 21)), 0, (1, 1), 5))
    params = fresh_params(8)
    original = C.critic_forward(params, inputs)

    full_changed = jax.tree.map(lambda value: value, params)
    full_changed["heads"]["full"]["out"]["b"] = full_changed["heads"][
        "full"
    ]["out"]["b"].at[0].add(1.0)
    output = C.critic_forward(full_changed, inputs)
    assert float(output.full_value) == pytest.approx(
        float(original.full_value) + 1.0
    )
    np.testing.assert_array_equal(output.opening_value, original.opening_value)

    opening_changed = jax.tree.map(lambda value: value, params)
    opening_changed["heads"]["opening"]["out"]["b"] = opening_changed[
        "heads"
    ]["opening"]["out"]["b"].at[0].add(2.0)
    output = C.critic_forward(opening_changed, inputs)
    np.testing.assert_array_equal(output.full_value, original.full_value)
    assert float(output.opening_value) == pytest.approx(
        float(original.opening_value) + 2.0
    )

    outputs = C.CriticOutputs(
        full_value=jnp.asarray([1.0, -1.0], dtype=jnp.float32),
        opening_value=jnp.asarray([2.0, 4.0], dtype=jnp.float32),
    )
    targets = C.CriticTargets(
        full_value=jnp.asarray([0.0, -1.0], dtype=jnp.float32),
        opening_value=jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        full_mask=jnp.asarray([True, True]),
        opening_mask=jnp.asarray([True, False]),
    )
    losses = C.critic_loss(outputs, targets)
    assert float(losses.full) == pytest.approx(0.25)
    assert float(losses.opening) == pytest.approx(2.0)
    assert float(losses.total) == pytest.approx(2.25)
    losses = C.critic_loss(
        outputs,
        targets._replace(opening_mask=jnp.asarray([False, False])),
    )
    assert float(losses.opening) == 0.0
    assert bool(jnp.isfinite(losses.total))

    assert float(
        C.zero_sum_consistency_loss(
            jnp.asarray([0.5, -0.25]), jnp.asarray([-0.5, 0.25])
        )
    ) == 0.0
    assert float(
        C.zero_sum_consistency_loss(
            jnp.asarray([0.5]), jnp.asarray([0.25])
        )
    ) == pytest.approx(0.75**2)


def test_critic_inputs_transform_as_spatial_bundle_and_round_trip():
    inputs = critic_inputs_for(give(board((18, 21)), 0, (1, 1), 5))
    scalar_offsets = jnp.arange(3, dtype=jnp.float32)[:, None] * 10.0
    batch = C.CriticInputs(
        planes=jnp.stack([inputs.planes] * 3),
        scalars=inputs.scalars[None, :] + scalar_offsets,
        active=jnp.stack([inputs.active] * 3),
    )

    for symmetry in range(S.NUM_SYMS):
        transformed = S.transform_spatial_tree(batch, symmetry)
        np.testing.assert_array_equal(
            transformed.planes, S.transform_plane(batch.planes, symmetry)
        )
        np.testing.assert_array_equal(
            transformed.active, S.transform_plane(batch.active, symmetry)
        )
        assert transformed.scalars.shape == (3, C.NUM_INPUT_SCALARS)
        np.testing.assert_array_equal(transformed.scalars, batch.scalars)

        restored = S.transform_spatial_tree(
            transformed, S.INVERSE[symmetry]
        )
        for left, right in zip(batch, restored):
            np.testing.assert_array_equal(left, right)

    assert not bool(
        jnp.array_equal(
            S.transform_spatial_tree(batch, 1).active,
            batch.active,
        )
    )


def test_critic_memory_planes_cover_all_committed_stage1_histories():
    scenarios = {
        scenario.scenario_id: scenario
        for scenario in load_golden(STAGE1_GOLDEN)
    }
    steps = [
        step
        for scenario in scenarios.values()
        for step in scenario.steps
    ]
    assert len(steps) == 180
    assert len(scenarios["competition_engine_18x21"].steps) == 43
    assert len(scenarios["competition_contact_18x21"].steps) == 123

    for step in steps:
        memory = step.expected
        ever_seen = memory.ever_seen
        last_army = jnp.where(
            ever_seen, jnp.maximum(memory.last_army, 0), 0
        ).astype(jnp.float32)
        expected = jnp.stack(
            [
                memory.initial_mountains.astype(jnp.float32),
                memory.known_castles.astype(jnp.float32),
                memory.enemy_general.astype(jnp.float32),
                (ever_seen & (memory.last_owner == OWNER_ME)).astype(
                    jnp.float32
                ),
                (ever_seen & (memory.last_owner == OWNER_OPP)).astype(
                    jnp.float32
                ),
                (ever_seen & (memory.last_owner == OWNER_NEUTRAL)).astype(
                    jnp.float32
                ),
                jnp.log1p(last_army) / jnp.log(jnp.float32(500.0)),
                jnp.minimum(memory.turns_since_seen, 64).astype(jnp.float32)
                / 64.0,
                (~ever_seen).astype(jnp.float32),
            ]
        )
        actual = jnp.stack(CF.memory_planes(memory))
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)

    competition = scenarios["competition_engine_18x21"].steps
    finite_ages = [
        step.expected.turns_since_seen[
            (step.expected.turns_since_seen > 0)
            & (step.expected.turns_since_seen < M.NEVER_SEEN)
        ]
        for step in competition
    ]
    assert max(
        int(age)
        for ages in finite_ages
        for age in np.asarray(ages)
    ) == 15
    assert any(bool(step.expected.known_castles.any()) for step in steps)
    assert any(bool(step.expected.enemy_general.any()) for step in steps)


def test_observed_memory_turn_alignment_is_enforced_eager_and_under_jit():
    state_t = board((18, 21))
    memories_t = memories_for(state_t)
    assert tuple(int(turn) for turn in memories_t.observed_turns) == (0, 0)
    state_t1 = state_t._replace(time=jnp.int32(1))

    with pytest.raises(
        ValueError,
        match="observed memory turns must both equal state time",
    ):
        CF.critic_inputs(state_t1, memories_t, 0)

    compiled = jax.jit(CF.critic_inputs)(state_t1, memories_t, jnp.int32(0))
    assert bool(jnp.all(jnp.isnan(compiled.planes)))
    assert bool(jnp.all(jnp.isnan(compiled.scalars)))
    np.testing.assert_array_equal(
        compiled.active, F.active_mask_from_dims(state_t1.grid_dims)
    )


def test_critic_dilated_spatial_path_has_corner_to_corner_influence(
    monkeypatch,
):
    params = jax.tree.map(jnp.zeros_like, fresh_params(9))
    params["stem"]["w"] = params["stem"]["w"].at[0, 0, 1, 1].set(1.0)
    for block in params["blocks"]:
        block["conv1"]["w"] = block["conv1"]["w"].at[
            0, 0, 0, 0
        ].set(1.0)
        block["conv2"]["w"] = block["conv2"]["w"].at[
            0, 0, 0, 0
        ].set(1.0)

    recorded = []
    masked_pool_stats = C._masked_pool_stats

    def record_pool_input(x, active):
        recorded.append(x)
        return masked_pool_stats(x, active)

    monkeypatch.setattr(C, "_masked_pool_stats", record_pool_input)
    inputs = C.CriticInputs(
        planes=jnp.zeros(
            (C.NUM_INPUT_PLANES, C.BOARD_SIZE, C.BOARD_SIZE),
            dtype=jnp.float32,
        ).at[0, 0, 0].set(1.0),
        scalars=jnp.zeros((C.NUM_INPUT_SCALARS,), dtype=jnp.float32),
        active=jnp.ones((C.BOARD_SIZE, C.BOARD_SIZE), dtype=bool),
    )
    C.critic_forward(params, inputs)

    # Pool projections are zero; this value reached the far corner only
    # through the four direct dilated-convolution paths.
    assert len(recorded) == 3
    assert float(recorded[-1][0, 20, 20]) > 0.0


def test_actor_and_critic_reject_wrong_side_of_privileged_boundary():
    state = board((18, 21))
    with pytest.raises(TypeError, match="ActorInputs"):
        N.actor_forward(N.init_actor(jrandom.PRNGKey(0)), state)
    critic_params = fresh_params()
    wire = frame(state, 0)
    memory = M.init_from_frame(wire)
    actor_inputs = F.actor_inputs(wire, memory, seat=0)
    with pytest.raises(TypeError, match="CriticInputs"):
        C.critic_forward(critic_params, actor_inputs)
    with pytest.raises(TypeError, match="ObservedMemories"):
        CF.critic_inputs(state, memory, 0)
    with pytest.raises(ValueError, match="learner_seat"):
        CF.critic_inputs(state, memories_for(state), 2)


@pytest.mark.parametrize(
    "field",
    (
        "armies",
        "ownership",
        "ownership_neutral",
        "generals",
        "castles",
        "mountains",
        "passable",
        "general_positions",
        "grid_dims",
        "time",
        "winner",
        "pool_idx",
    ),
)
def test_critic_inputs_reject_state_dtype_drift(field):
    state = board((18, 21))
    memories = memories_for(state)
    value = getattr(state, field)
    expected_dtype = value.dtype
    drift_dtype = jnp.int32 if expected_dtype == jnp.bool_ else jnp.float32
    drifted = state._replace(**{field: value.astype(drift_dtype)})
    with pytest.raises(
        TypeError,
        match=rf"state {field}.*{expected_dtype}.*{jnp.dtype(drift_dtype)}",
    ):
        CF.critic_inputs(drifted, memories, 0)


@pytest.mark.parametrize(
    "field",
    (
        "initial_mountains",
        "known_castles",
        "enemy_general",
        "last_owner",
        "last_army",
        "turns_since_seen",
        "ever_seen",
    ),
)
def test_critic_inputs_reject_stacked_memory_dtype_drift(field):
    state = board((18, 21))
    memories = memories_for(state)
    value = getattr(memories.memory, field)
    expected_dtype = value.dtype
    drift_dtype = jnp.int32 if expected_dtype == jnp.bool_ else jnp.float32
    drifted_memory = memories.memory._replace(
        **{field: value.astype(drift_dtype)}
    )
    drifted = memories._replace(memory=drifted_memory)
    with pytest.raises(
        TypeError,
        match=rf"memory {field}.*{expected_dtype}.*{jnp.dtype(drift_dtype)}",
    ):
        CF.critic_inputs(state, drifted, 0)


def test_unseen_memory_army_is_zeroed_in_memory_plane():
    state = board((18, 21))
    memories = memories_for(state)
    memory = memories.memory._replace(
        ever_seen=memories.memory.ever_seen.at[0, 10, 10].set(False),
        last_army=memories.memory.last_army.at[0, 10, 10].set(37),
    )
    memories = memories._replace(memory=memory)
    inputs = CF.critic_inputs(state, memories, 0)
    channel = CF.CHANNELS.index("learner_memory_last_army_log")
    assert float(inputs.planes[channel, 10, 10]) == 0.0


@pytest.mark.parametrize("seat", (-1, 2))
def test_jitted_invalid_seat_returns_nan_features_and_valid_active(seat):
    state = board((18, 21))
    memories = memories_for(state)
    compiled = jax.jit(CF.critic_inputs)(
        state, memories, jnp.asarray(seat, dtype=jnp.int32)
    )
    assert bool(jnp.all(jnp.isnan(compiled.planes)))
    assert bool(jnp.all(jnp.isnan(compiled.scalars)))
    np.testing.assert_array_equal(
        compiled.active, F.active_mask_from_dims(state.grid_dims)
    )


def test_batched_critic_feature_construction_matches_eager_results():
    state0 = give(board((18, 21)), 0, (1, 1), 9)
    state1 = give(board((18, 21)), 1, (16, 19), 13)
    memories0 = memories_for(state0)
    memories1 = memories_for(state1)
    states = jax.tree.map(lambda a, b: jnp.stack([a, b]), state0, state1)
    memories = jax.tree.map(
        lambda a, b: jnp.stack([a, b]), memories0, memories1
    )
    seats = jnp.asarray([0, 1], dtype=jnp.int32)

    compiled = jax.jit(jax.vmap(CF.critic_inputs))(
        states, memories, seats
    )
    eager = jax.tree.map(
        lambda a, b: jnp.stack([a, b]),
        CF.critic_inputs(state0, memories0, 0),
        CF.critic_inputs(state1, memories1, 1),
    )
    np.testing.assert_array_equal(eager.planes, compiled.planes)
    np.testing.assert_allclose(
        eager.scalars, compiled.scalars, rtol=1e-6, atol=1e-7
    )
    np.testing.assert_array_equal(eager.active, compiled.active)


def test_critic_feature_construction_is_jittable():
    state = give(board((18, 21)), 0, (1, 1), 9)
    memories = memories_for(state)
    eager = CF.critic_inputs(state, memories, 1)
    compiled = jax.jit(CF.critic_inputs)(state, memories, jnp.int32(1))
    np.testing.assert_array_equal(eager.planes, compiled.planes)
    np.testing.assert_allclose(
        eager.scalars, compiled.scalars, rtol=1e-6, atol=1e-7
    )
    np.testing.assert_array_equal(eager.active, compiled.active)
