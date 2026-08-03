"""Stage 3 dense-CNN actor acceptance tests."""

import itertools

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from training import features as F
from training import memory as M
from training import network as N
from training import policy as P
from tests.test_memory_automaton import board, frame, give


def actor_inputs(state, player=0, seat=0):
    wire = frame(state, player)
    memory = M.init_from_frame(wire)
    return F.actor_inputs(wire, memory, seat=seat)


def fresh_params(seed=0):
    return N.init_actor(
        jrandom.PRNGKey(seed), len(F.CHANNELS), len(F.SCALARS)
    )


def state_with_army(height, width, army):
    return give(board((height, width)), 0, (1, 1), army)


def make_dist(params, inputs):
    output = N.actor_forward(params, inputs)
    return P.make_dist(output, inputs.move_mask8, inputs.build_mask)


def first_legal_action(inputs, action_type):
    if action_type == P.TYPE_MOVE:
        indices = np.flatnonzero(np.asarray(inputs.move_mask8).reshape(-1))
    elif action_type == P.TYPE_BUILD:
        indices = np.flatnonzero(np.asarray(inputs.build_mask).reshape(-1))
    else:
        return P.encode_action(P.TYPE_PASS, 0, N.BOARD_SIZE, N.BOARD_SIZE)
    assert indices.size
    return P.encode_action(
        action_type, int(indices[0]), N.BOARD_SIZE, N.BOARD_SIZE
    )


def test_weight_abi_and_parameter_tree_are_frozen():
    assert N.WEIGHT_ABI_VERSION == 1
    assert N.INITIALIZATION_VERSION == 2
    assert N.NUM_INPUT_PLANES == len(F.CHANNELS) == 31
    assert N.NUM_INPUT_SCALARS == len(F.SCALARS) == 16
    assert N.BOARD_SIZE == F.ACTOR_BOARD_SIZE == 21
    assert N.CHANNELS == 48
    assert N.DILATIONS == (1, 2, 4, 1, 2, 4)
    assert N.POOL_BLOCKS == (1, 3, 5)
    assert N.SCALAR_HIDDEN == 64
    assert N.SCALAR_EMBED == 32
    assert N.TYPE_HIDDEN == 64
    assert N.NUM_HEAD_SUMMARIES == 8
    assert N.INIT_TYPE_PRIOR == (0.90, 0.025, 0.075)
    assert N.RESIDUAL_CONV2_INIT_SCALE == pytest.approx(1.0 / np.sqrt(12.0))

    params = fresh_params()
    assert params["stem"]["w"].shape == (48, 31, 3, 3)
    assert params["scalar_mlp"]["hidden"]["w"].shape == (64, 16)
    assert params["scalar_mlp"]["out"]["w"].shape == (32, 64)
    assert len(params["blocks"]) == 6
    for index, block in enumerate(params["blocks"]):
        assert block["conv1"]["w"].shape == (48, 48, 3, 3)
        assert block["conv2"]["w"].shape == (48, 48, 3, 3)
        assert block["film"]["w"].shape == (96, 32)
        assert ("pool" in block) is (index in N.POOL_BLOCKS)
        if "pool" in block:
            assert block["pool"]["w"].shape == (48, 96)
    assert params["move_head"]["w"].shape == (8, 48, 1, 1)
    assert params["build_head"]["w"].shape == (1, 48, 1, 1)
    assert params["type_mlp"]["hidden"]["w"].shape == (64, 136)
    assert params["type_mlp"]["out"]["w"].shape == (3, 64)

    expected_manifest = []
    for index in range(6):
        for layer in ("conv1", "conv2"):
            expected_manifest.extend(
                [
                    (f"blocks.{index}.{layer}.b", (48,)),
                    (f"blocks.{index}.{layer}.w", (48, 48, 3, 3)),
                ]
            )
        expected_manifest.extend(
            [
                (f"blocks.{index}.film.b", (96,)),
                (f"blocks.{index}.film.w", (96, 32)),
            ]
        )
        if index in N.POOL_BLOCKS:
            expected_manifest.extend(
                [
                    (f"blocks.{index}.pool.b", (48,)),
                    (f"blocks.{index}.pool.w", (48, 96)),
                ]
            )
    expected_manifest.extend(
        [
            ("build_head.b", (1,)),
            ("build_head.w", (1, 48, 1, 1)),
            ("move_head.b", (8,)),
            ("move_head.w", (8, 48, 1, 1)),
            ("scalar_mlp.hidden.b", (64,)),
            ("scalar_mlp.hidden.w", (64, 16)),
            ("scalar_mlp.out.b", (32,)),
            ("scalar_mlp.out.w", (32, 64)),
            ("stem.b", (48,)),
            ("stem.w", (48, 31, 3, 3)),
            ("type_mlp.hidden.b", (64,)),
            ("type_mlp.hidden.w", (64, 136)),
            ("type_mlp.out.b", (3,)),
            ("type_mlp.out.w", (3, 64)),
        ]
    )
    named = N.named_parameters(params)
    assert len(named) == 56
    assert tuple(
        (name, tuple(value.shape)) for name, value in named
    ) == tuple(expected_manifest)
    assert all(np.asarray(value).dtype == np.float32 for _, value in named)
    assert sum(int(value.size) for _, value in named) == 308_396

    split_keys = jrandom.split(jrandom.PRNGKey(0), 64)
    expected_conv1 = N._conv_init(split_keys[5], 48, 48, 3)
    expected_conv2 = N._conv_init(
        split_keys[6],
        48,
        48,
        3,
        scale=N.RESIDUAL_CONV2_INIT_SCALE,
    )
    np.testing.assert_array_equal(
        params["blocks"][0]["conv1"]["w"], expected_conv1["w"]
    )
    np.testing.assert_array_equal(
        params["blocks"][0]["conv2"]["w"], expected_conv2["w"]
    )


def test_actor_rejects_incompatible_input_abis():
    with pytest.raises(ValueError, match="input planes"):
        N.init_actor(jrandom.PRNGKey(0), 30, 16)
    with pytest.raises(ValueError, match="scalars"):
        N.init_actor(jrandom.PRNGKey(0), 31, 15)

    inputs = actor_inputs(state_with_army(18, 21, 3))
    with pytest.raises(TypeError, match="ActorInputs"):
        N.actor_forward(fresh_params(), tuple(inputs))
    bad = inputs._replace(
        planes=jnp.zeros((30, 21, 21), dtype=jnp.float32)
    )
    with pytest.raises(ValueError, match="planes"):
        N.actor_forward(fresh_params(), bad)
    bad = inputs._replace(active=inputs.active.astype(jnp.int32))
    with pytest.raises(TypeError, match="active"):
        N.actor_forward(fresh_params(), bad)


def test_active_masked_pooling_ignores_shifted_padding_and_is_finite_empty():
    active = jnp.zeros((21, 21), dtype=bool).at[3:, 1:].set(True)
    rows = jnp.arange(21, dtype=jnp.float32)[:, None]
    cols = jnp.arange(21, dtype=jnp.float32)[None, :]
    channel0 = rows + 2.0 * cols
    channel1 = 100.0 - 3.0 * rows + cols
    x = jnp.stack([channel0, channel1])
    inactive_sentinels = jnp.stack(
        [
            jnp.full((21, 21), 1e30, dtype=jnp.float32),
            jnp.full((21, 21), -1e30, dtype=jnp.float32),
        ]
    )
    x = jnp.where(active[None], x, inactive_sentinels)

    actual = N._masked_pool_stats(x, active)
    values0 = np.asarray(channel0)[np.asarray(active)]
    values1 = np.asarray(channel1)[np.asarray(active)]
    expected = np.array(
        [values0.mean(), values1.mean(), values0.max(), values1.max()],
        dtype=np.float32,
    )
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)

    empty = N._masked_pool_stats(x, jnp.zeros_like(active))
    np.testing.assert_array_equal(empty, np.zeros(4, dtype=np.float32))
    assert bool(jnp.all(jnp.isfinite(empty)))


def test_actor_forward_uses_active_pooling_at_every_injection_and_type_head():
    params = jax.tree.map(jnp.zeros_like, fresh_params(11))
    params["stem"]["w"] = params["stem"]["w"].at[0, 0, 1, 1].set(1.0)
    for index in N.POOL_BLOCKS:
        params["blocks"][index]["pool"]["w"] = params["blocks"][index][
            "pool"
        ]["w"].at[0, 0].set(1.0)
    params["type_mlp"]["hidden"]["w"] = params["type_mlp"]["hidden"][
        "w"
    ].at[0, 0].set(1.0)
    params["type_mlp"]["out"]["w"] = params["type_mlp"]["out"]["w"].at[
        0, 0
    ].set(1.0)

    active = jnp.zeros((21, 21), dtype=bool).at[3:, 1:].set(True)
    inputs = F.ActorInputs(
        planes=jnp.zeros((31, 21, 21), dtype=jnp.float32).at[0].set(
            active.astype(jnp.float32)
        ),
        scalars=jnp.zeros((16,), dtype=jnp.float32),
        move_mask8=jnp.zeros((8, 21, 21), dtype=bool),
        build_mask=jnp.zeros((21, 21), dtype=bool),
        active=active,
    )
    output = N.actor_forward(params, inputs)
    # Channel 0 begins at one on active cells. Each of the three active-masked
    # pool injections adds its current active mean: 1 -> 2 -> 4 -> 8. The type
    # head then reads the active-masked final mean.
    np.testing.assert_allclose(output.type_logits, [8.0, 0.0, 0.0], atol=1e-6)


def test_head_summaries_include_both_availability_flags_and_true_masked_max():
    move_logits = jnp.full((8, 21, 21), -2e9, dtype=jnp.float32)
    build_logits = jnp.arange(21 * 21, dtype=jnp.float32).reshape(21, 21)
    move_mask = jnp.zeros_like(move_logits, dtype=bool).at[5, 4, 3].set(True)
    build_mask = (
        jnp.zeros_like(build_logits, dtype=bool)
        .at[2, 1].set(True)
        .at[6, 7].set(True)
    )
    summaries = N._masked_summaries(
        move_logits, build_logits, move_mask, build_mask
    )
    assert summaries.shape == (8,)
    assert float(summaries[0]) == -2e9
    assert float(summaries[1]) == -2e9
    assert float(summaries[2]) == pytest.approx(
        np.log(2.0) / np.log(N.COUNT_LOG_DENOMINATOR)
    )
    assert float(summaries[3]) == 1.0
    expected_build = np.array([43.0, 133.0], dtype=np.float32)
    assert float(summaries[4]) == expected_build.max()
    assert float(summaries[5]) == expected_build.mean()
    assert float(summaries[6]) == pytest.approx(
        np.log(3.0) / np.log(N.COUNT_LOG_DENOMINATOR)
    )
    assert float(summaries[7]) == 1.0

    empty = N._masked_summaries(
        move_logits,
        build_logits,
        jnp.zeros_like(move_mask),
        jnp.zeros_like(build_mask),
    )
    np.testing.assert_array_equal(empty, np.zeros(8, dtype=np.float32))


def test_forward_policy_and_sampling_are_stable_for_all_competition_sizes():
    dimensions = tuple(itertools.product(range(18, 22), repeat=2))
    samples = [
        actor_inputs(state_with_army(height, width, 90))
        for height, width in dimensions
    ]
    batch = jax.tree.map(lambda *values: jnp.stack(values), *samples)
    keys = jrandom.split(jrandom.PRNGKey(20260803), len(samples))
    params = fresh_params(1)

    def evaluate_one(inputs, key):
        output = N.actor_forward(params, inputs)
        dist = P.make_dist(
            output, inputs.move_mask8, inputs.build_mask
        )
        action, sampled_logp = P.sample(key, dist)
        return (
            output,
            action,
            sampled_logp,
            P.log_prob(dist, action),
            P.entropies(dist),
            jnp.exp(dist.type_logp[P.TYPE_BUILD]),
        )

    output, actions, sampled, recomputed, entropies, build_prob = jax.jit(
        jax.vmap(evaluate_one)
    )(batch, keys)
    assert output.move_logits.shape == (16, 8, 21, 21)
    assert output.build_logits.shape == (16, 21, 21)
    assert output.type_logits.shape == (16, 3)
    assert actions.shape == (16, 5)
    for leaf in output:
        assert bool(jnp.all(jnp.isfinite(leaf)))
    assert bool(jnp.all(jnp.isfinite(sampled)))
    assert bool(jnp.allclose(sampled, recomputed, atol=1e-5))
    assert bool(jnp.all(jnp.isfinite(entropies)))
    assert bool(jnp.all(entropies >= -1e-6))
    assert bool(jnp.all((build_prob >= 0.02) & (build_prob <= 0.03)))
    np.testing.assert_array_equal(
        np.asarray(batch.active.sum(axis=(1, 2))),
        np.asarray([height * width for height, width in dimensions]),
    )


def test_build_prior_is_tightly_controlled_across_initializations():
    inputs = actor_inputs(state_with_army(21, 21, 90))
    assert bool(inputs.move_mask8.any())
    assert bool(inputs.build_mask.any())
    parameter_batch = jax.tree.map(
        lambda *values: jnp.stack(values),
        *[fresh_params(seed) for seed in range(12)],
    )

    def build_probability(params):
        dist = make_dist(params, inputs)
        return jnp.exp(dist.type_logp[P.TYPE_BUILD])

    probabilities = jax.jit(jax.vmap(build_probability))(parameter_batch)
    assert bool(jnp.all((probabilities >= 0.02) & (probabilities <= 0.03)))


def test_gradients_are_finite_for_ordinary_no_move_and_build_eligible_inputs():
    scenarios = [
        (
            "ordinary",
            actor_inputs(state_with_army(18, 21, 3)),
            P.TYPE_MOVE,
        ),
        (
            "no_move",
            actor_inputs(board((21, 18))),
            P.TYPE_PASS,
        ),
        (
            "build_eligible",
            actor_inputs(state_with_army(21, 21, 90)),
            P.TYPE_BUILD,
        ),
    ]
    expected_mask_counts = {
        "ordinary": (8, 0),
        "no_move": (0, 0),
        "build_eligible": (8, 1),
    }
    params = fresh_params(7)

    def loss(actor_params, inputs, action):
        output = N.actor_forward(actor_params, inputs)
        dist = P.make_dist(
            output, inputs.move_mask8, inputs.build_mask
        )
        entropy = P.entropies(dist)
        return -P.log_prob(dist, action) - 0.01 * entropy.sum()

    value_and_grad = jax.jit(jax.value_and_grad(loss))
    build_grads = None
    for name, inputs, action_type in scenarios:
        actual_counts = (
            int(inputs.move_mask8.sum()),
            int(inputs.build_mask.sum()),
        )
        assert actual_counts == expected_mask_counts[name]
        action = first_legal_action(inputs, action_type)
        value, grads = value_and_grad(params, inputs, action)
        assert bool(jnp.isfinite(value)), name
        for index, gradient in enumerate(jax.tree.leaves(grads)):
            assert bool(jnp.all(jnp.isfinite(gradient))), (name, index)
        if name == "build_eligible":
            build_grads = grads

    selected = {
        "stem": build_grads["stem"]["w"],
        "scalar_mlp": build_grads["scalar_mlp"]["hidden"]["w"],
        "block0.conv1": build_grads["blocks"][0]["conv1"]["w"],
        "block5.conv2": build_grads["blocks"][5]["conv2"]["w"],
        "film0": build_grads["blocks"][0]["film"]["w"],
        "pool1": build_grads["blocks"][1]["pool"]["w"],
        "move_head": build_grads["move_head"]["w"],
        "build_head": build_grads["build_head"]["w"],
        "type_hidden": build_grads["type_mlp"]["hidden"]["w"],
    }
    for name, gradient in selected.items():
        assert float(jnp.max(jnp.abs(gradient))) > 0.0, name


def test_no_builds_are_sampled_when_none_are_affordable():
    inputs = actor_inputs(state_with_army(21, 21, 3))
    assert not bool(inputs.build_mask.any())
    dist = make_dist(fresh_params(2), inputs)
    assert not bool(dist.build_any)
    keys = jrandom.split(jrandom.PRNGKey(0), 256)
    actions, log_probs = jax.vmap(lambda key: P.sample(key, dist))(keys)
    assert not bool((actions[:, 0] == P.ENGINE_KIND_BUILD).any())
    assert bool(jnp.all(jnp.isfinite(log_probs)))


def test_shared_scalar_embedding_drives_film_and_type_heads():
    params = fresh_params(6)
    inputs = actor_inputs(state_with_army(21, 21, 90))
    bumped = jax.tree.map(lambda value: value, params)
    bumped["blocks"][0]["film"]["w"] = (
        params["blocks"][0]["film"]["w"] + jnp.float32(0.01)
    )
    zero_scalars = inputs._replace(scalars=jnp.zeros_like(inputs.scalars))
    changed_scalars = inputs._replace(
        scalars=jnp.linspace(-1.0, 1.0, inputs.scalars.size, dtype=jnp.float32)
    )
    output0 = N.actor_forward(bumped, zero_scalars)
    output1 = N.actor_forward(bumped, changed_scalars)
    assert not bool(jnp.allclose(output0.move_logits, output1.move_logits))
    assert not bool(jnp.allclose(output0.type_logits, output1.type_logits))


def test_dilated_spatial_path_has_corner_to_corner_influence():
    assert N.RECEPTIVE_FIELD_RADIUS == 29
    assert N.RECEPTIVE_FIELD_SIZE == 59
    assert N.RECEPTIVE_FIELD_SIZE >= 2 * N.BOARD_SIZE - 1

    params = jax.tree.map(jnp.zeros_like, fresh_params(9))
    params["stem"]["w"] = params["stem"]["w"].at[0, 0, 1, 1].set(1.0)
    shifted_blocks = {1, 2, 5}  # 2*2 + 2*4 + 2*4 = 20 cells
    for index, block in enumerate(params["blocks"]):
        kernel_index = 0 if index in shifted_blocks else 1
        block["conv1"]["w"] = block["conv1"]["w"].at[
            0, 0, kernel_index, kernel_index
        ].set(1.0)
        block["conv2"]["w"] = block["conv2"]["w"].at[
            0, 0, kernel_index, kernel_index
        ].set(1.0)
    params["move_head"]["w"] = params["move_head"]["w"].at[
        0, 0, 0, 0
    ].set(1.0)

    active = jnp.ones((21, 21), dtype=bool)
    planes = jnp.zeros((31, 21, 21), dtype=jnp.float32).at[
        0, 0, 0
    ].set(1.0)
    inputs = F.ActorInputs(
        planes=planes,
        scalars=jnp.zeros((16,), dtype=jnp.float32),
        move_mask8=jnp.zeros((8, 21, 21), dtype=bool).at[0, 0, 0].set(True),
        build_mask=jnp.zeros((21, 21), dtype=bool),
        active=active,
    )
    opposite_corner = N.actor_forward(params, inputs).move_logits[0, 20, 20]
    assert float(opposite_corner) > 0.0
