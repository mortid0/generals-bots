"""Stage 2 action ABI and exact hierarchical-policy acceptance tests."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from training import network as N
from training import policy as P


class Logits(NamedTuple):
    move_logits: jnp.ndarray
    build_logits: jnp.ndarray
    type_logits: jnp.ndarray


def synthetic_dist(
    H=3,
    W=4,
    *,
    move_indices=(),
    build_indices=(),
    move_logits=None,
    build_logits=None,
    type_logits=None,
):
    move_mask = jnp.zeros((P.NUM_MOVE_CHANNELS * H * W,), dtype=bool)
    build_mask = jnp.zeros((H * W,), dtype=bool)
    if move_indices:
        move_mask = move_mask.at[jnp.asarray(move_indices)].set(True)
    if build_indices:
        build_mask = build_mask.at[jnp.asarray(build_indices)].set(True)
    if move_logits is None:
        move_logits = jnp.zeros((P.NUM_MOVE_CHANNELS, H, W), jnp.float32)
    if build_logits is None:
        build_logits = jnp.zeros((H, W), jnp.float32)
    if type_logits is None:
        type_logits = jnp.zeros((len(P.TYPE_NAMES),), jnp.float32)
    out = Logits(move_logits, build_logits, type_logits)
    return P.make_dist(
        out,
        move_mask.reshape(P.NUM_MOVE_CHANNELS, H, W),
        build_mask.reshape(H, W),
    )


def joint_logsumexp(dist, move_available, build_available):
    parts = [dist.type_logp[P.TYPE_PASS][None]]
    if move_available:
        parts.append(
            dist.type_logp[P.TYPE_MOVE]
            + dist.move_site_logp[dist.move_mask_flat]
        )
    if build_available:
        parts.append(
            dist.type_logp[P.TYPE_BUILD]
            + dist.build_site_logp[dist.build_mask_flat]
        )
    return jax.nn.logsumexp(jnp.concatenate(parts))


def test_action_abi_constants_and_network_compatibility_export():
    assert P.ACTION_ABI_VERSION == 1
    assert P.ACTION_FIELDS == ("kind", "row", "col", "direction", "split")
    assert P.TYPE_NAMES == ("move", "build", "pass")
    assert P.DIRECTION_NAMES == ("up", "down", "left", "right")
    assert P.MOVE_CHANNELS == (
        "all_but_one_up",
        "all_but_one_down",
        "all_but_one_left",
        "all_but_one_right",
        "half_up",
        "half_down",
        "half_left",
        "half_right",
    )
    assert P.MOVE_FLATTEN_ORDER == ("channel", "row", "col")
    assert (P.ENGINE_KIND_MOVE, P.ENGINE_KIND_PASS, P.ENGINE_KIND_BUILD) == (0, 1, 2)
    assert (P.TYPE_MOVE, P.TYPE_BUILD, P.TYPE_PASS) == (0, 1, 2)
    assert N.NUM_MOVE_CHANNELS == len(P.MOVE_CHANNELS)
    assert N.move_mask_to_channels is P.move_mask_to_channels

    mask = (
        jnp.zeros((2, 3, 4), dtype=bool)
        .at[0, 1, 2].set(True)
        .at[1, 2, 3].set(True)
    )
    armies = jnp.zeros((2, 3), dtype=jnp.int32).at[0, 1].set(3).at[1, 2].set(2)
    channels = P.move_mask_to_channels(mask, armies)
    assert channels.shape == (8, 2, 3)
    assert bool(channels[2, 0, 1]) and bool(channels[6, 0, 1])
    assert bool(channels[3, 1, 2]) and not bool(channels[7, 1, 2])
    with pytest.raises(ValueError, match="army grid"):
        P.move_mask_to_channels(mask, jnp.zeros((2, 2), dtype=jnp.int32))


@pytest.mark.parametrize(
    ("move_available", "build_available"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_every_availability_combination_normalises_and_samples_legally(
    move_available, build_available
):
    move_indices = (7,) if move_available else ()
    build_indices = (5,) if build_available else ()
    dist = synthetic_dist(move_indices=move_indices, build_indices=build_indices)

    assert bool(dist.move_any) is move_available
    assert bool(dist.build_any) is build_available
    assert abs(float(joint_logsumexp(dist, move_available, build_available))) < 1e-6
    assert bool(jnp.all(jnp.isfinite(P.entropies(dist))))

    if move_available:
        assert bool(jnp.isneginf(dist.move_site_logp[~dist.move_mask_flat]).all())
    else:
        assert bool(jnp.array_equal(dist.move_site_logp, jnp.zeros_like(dist.move_site_logp)))
        assert float(P.entropies(dist)[1]) == 0.0
    if build_available:
        assert bool(jnp.isneginf(dist.build_site_logp[~dist.build_mask_flat]).all())
    else:
        assert bool(jnp.array_equal(dist.build_site_logp, jnp.zeros_like(dist.build_site_logp)))
        assert float(P.entropies(dist)[2]) == 0.0

    keys = jrandom.split(jrandom.PRNGKey(11), 256)
    actions, sampled_logp = jax.vmap(lambda key: P.sample(key, dist))(keys)
    decoded = jax.vmap(lambda action: P.decode_action(action, 3, 4))(actions)
    recomputed = jax.vmap(lambda action: P.log_prob(dist, action))(actions)
    assert bool(decoded.valid.all())
    assert bool(jnp.isfinite(sampled_logp).all())
    assert bool(jnp.allclose(sampled_logp, recomputed))

    allowed_types = {P.TYPE_PASS}
    if move_available:
        allowed_types.add(P.TYPE_MOVE)
    if build_available:
        allowed_types.add(P.TYPE_BUILD)
    assert set(np.asarray(decoded.action_type).tolist()) <= allowed_types
    # Sampling emits canonical ignored fields even though decoding accepts aliases.
    for action in np.asarray(actions):
        if action[0] == P.ENGINE_KIND_PASS:
            assert tuple(action) == (1, 0, 0, 0, 0)
        elif action[0] == P.ENGINE_KIND_BUILD:
            assert tuple(action[3:]) == (0, 0)


def test_exact_masks_defeat_extreme_finite_logits():
    H, W = 2, 3
    legal_move = 4
    move_logits = jnp.full((P.NUM_MOVE_CHANNELS * H * W,), 2.0e9, jnp.float32)
    move_logits = move_logits.at[legal_move].set(-2.0e9).reshape(P.NUM_MOVE_CHANNELS, H, W)
    type_logits = jnp.array([-2.0e9, 2.0e9, -2.0e9], jnp.float32)
    dist = synthetic_dist(
        H,
        W,
        move_indices=(legal_move,),
        move_logits=move_logits,
        type_logits=type_logits,
    )

    assert bool(jnp.isneginf(dist.type_logp[P.TYPE_BUILD]))
    assert bool(jnp.isneginf(dist.move_site_logp[~dist.move_mask_flat]).all())
    assert bool(jnp.array_equal(P.greedy(dist), P.encode_action(P.TYPE_MOVE, legal_move, H, W)))

    keys = jrandom.split(jrandom.PRNGKey(12), 1024)
    actions, _ = jax.vmap(lambda key: P.sample(key, dist))(keys)
    decoded = jax.vmap(lambda action: P.decode_action(action, H, W))(actions)
    assert not bool((decoded.action_type == P.TYPE_BUILD).any())
    move_actions = decoded.action_type == P.TYPE_MOVE
    assert bool((decoded.conditional_index[move_actions] == legal_move).all())


@pytest.mark.parametrize("H,W", [(18, 21), (21, 18), (21, 21)])
def test_exhaustive_action_codec_round_trip(H, W):
    move_indices = jnp.arange(P.NUM_MOVE_CHANNELS * H * W, dtype=jnp.int32)
    move_actions = jax.vmap(lambda idx: P.encode_action(P.TYPE_MOVE, idx, H, W))(
        move_indices
    )
    move_decoded = jax.vmap(lambda action: P.decode_action(action, H, W))(
        move_actions
    )
    assert bool(move_decoded.valid.all())
    assert bool((move_decoded.action_type == P.TYPE_MOVE).all())
    assert bool(jnp.array_equal(move_decoded.conditional_index, move_indices))
    assert bool((move_actions[:, 0] == P.ENGINE_KIND_MOVE).all())
    assert bool((move_actions[:, 3] == (move_indices // (H * W)) % 4).all())
    assert bool((move_actions[:, 4] == move_indices // (4 * H * W)).all())

    build_indices = jnp.arange(H * W, dtype=jnp.int32)
    build_actions = jax.vmap(lambda idx: P.encode_action(P.TYPE_BUILD, idx, H, W))(
        build_indices
    )
    build_decoded = jax.vmap(lambda action: P.decode_action(action, H, W))(
        build_actions
    )
    assert bool(build_decoded.valid.all())
    assert bool((build_decoded.action_type == P.TYPE_BUILD).all())
    assert bool(jnp.array_equal(build_decoded.conditional_index, build_indices))
    assert bool((build_actions[:, 3:] == 0).all())

    passed = P.encode_action(P.TYPE_PASS, 123456, H, W)
    assert bool(jnp.array_equal(passed, jnp.array([1, 0, 0, 0, 0], jnp.int32)))
    pass_decoded = P.decode_action(passed, H, W)
    assert bool(pass_decoded.valid)
    assert int(pass_decoded.action_type) == P.TYPE_PASS
    assert int(pass_decoded.conditional_index) == 0


@pytest.mark.parametrize(
    ("action_type", "conditional_index"),
    [
        (P.TYPE_MOVE, -1),
        (P.TYPE_MOVE, P.NUM_MOVE_CHANNELS * 12),
        (P.TYPE_BUILD, -1),
        (P.TYPE_BUILD, 12),
        (-1, 0),
        (len(P.TYPE_NAMES), 0),
    ],
)
def test_invalid_semantic_encode_uses_wire_safe_pass_sentinel(
    action_type, conditional_index
):
    encoded = P.encode_action(action_type, conditional_index, 3, 4)
    np.testing.assert_array_equal(encoded, [P.ENGINE_KIND_PASS, 0, 0, 0, 0])


def test_protocol_semantic_pass_and_build_aliases_decode():
    H, W = 18, 21
    build_alias = jnp.array([2, H - 1, W - 1, 2**31 - 1, -(2**31)], jnp.int32)
    decoded_build = P.decode_action(build_alias, H, W)
    assert bool(decoded_build.valid)
    assert int(decoded_build.action_type) == P.TYPE_BUILD
    assert int(decoded_build.conditional_index) == H * W - 1

    pass_alias = jnp.array([1, -(2**31), 2**31 - 1, -99, 99], jnp.int32)
    decoded_pass = P.decode_action(pass_alias, H, W)
    assert bool(decoded_pass.valid)
    assert int(decoded_pass.action_type) == P.TYPE_PASS
    assert int(decoded_pass.conditional_index) == 0


def test_malformed_and_illegal_actions_fail_closed_under_jit_vmap():
    H, W = 3, 4
    legal_move = 0
    legal_build = H * W - 1
    dist = synthetic_dist(
        H, W, move_indices=(legal_move,), build_indices=(legal_build,)
    )
    malformed = jnp.array(
        [
            [-1, 0, 0, 0, 0],
            [3, 0, 0, 0, 0],
            [0, -1, 0, 0, 0],
            [0, H, 0, 0, 0],
            [0, 0, -1, 0, 0],
            [0, 0, W, 0, 0],
            [0, 0, 0, -1, 0],
            [0, 0, 0, 4, 0],
            [0, 0, 0, 0, -1],
            [0, 0, 0, 0, 2],
            [0, 0, 1, 0, 0],  # structurally valid, board-illegal move
            [2, -1, 0, 0, 0],
            [2, H, 0, 0, 0],
            [0, 2**31 - 1, -(2**31), 2**31 - 1, -(2**31)],
        ],
        dtype=jnp.int32,
    )
    evaluate = jax.jit(jax.vmap(lambda action: P.log_prob(dist, action)))
    assert bool(jnp.isneginf(evaluate(malformed)).all())

    aliases = jnp.array(
        [
            [1, -(2**31), 2**31 - 1, -7, 8],
            [2, H - 1, W - 1, -7, 8],
        ],
        dtype=jnp.int32,
    )
    alias_logp = evaluate(aliases)
    assert bool(jnp.isfinite(alias_logp).all())
    assert float(alias_logp[0]) == float(dist.type_logp[P.TYPE_PASS])
    assert float(alias_logp[1]) == float(
        dist.type_logp[P.TYPE_BUILD] + dist.build_site_logp[legal_build]
    )


def test_make_dist_shape_checks_fail_closed():
    H, W = 3, 4
    good = Logits(
        jnp.zeros((8, H, W)), jnp.zeros((H, W)), jnp.zeros((3,))
    )
    move_mask = jnp.zeros((8, H, W), dtype=bool)
    build_mask = jnp.zeros((H, W), dtype=bool)
    with pytest.raises(ValueError, match="move logits"):
        P.make_dist(good._replace(move_logits=jnp.zeros((7, H, W))), move_mask, build_mask)
    with pytest.raises(ValueError, match="type logits"):
        P.make_dist(good._replace(type_logits=jnp.zeros((4,))), move_mask, build_mask)
    with pytest.raises(ValueError, match="move mask"):
        P.make_dist(good, jnp.zeros((8, H, W - 1), dtype=bool), build_mask)
    with pytest.raises(ValueError, match="build mask"):
        P.make_dist(good, move_mask, jnp.zeros((H, W - 1), dtype=bool))


def test_greedy_freezes_first_type_and_conditional_index_ties():
    H, W = 2, 3
    # One move and one build means equal type logits produce an exact three-way
    # joint tie; policy type order chooses move before build before pass.
    three_way = synthetic_dist(H, W, move_indices=(5,), build_indices=(4,))
    assert bool(
        jnp.array_equal(P.greedy(three_way), P.encode_action(P.TYPE_MOVE, 5, H, W))
    )

    # Without a move, the equal build/pass tie chooses build.
    build_pass = synthetic_dist(H, W, build_indices=(4,))
    assert bool(
        jnp.array_equal(P.greedy(build_pass), P.encode_action(P.TYPE_BUILD, 4, H, W))
    )

    # Equal move-site logits choose the first flat legal index, independent of
    # the order in which mask bits were set.
    site_tie = synthetic_dist(
        H,
        W,
        move_indices=(17, 3),
        type_logits=jnp.array([0.0, 0.0, -100.0]),
    )
    assert bool(
        jnp.array_equal(P.greedy(site_tie), P.encode_action(P.TYPE_MOVE, 3, H, W))
    )
