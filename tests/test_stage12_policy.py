from dataclasses import FrozenInstanceError

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from training import deployed_policy as DP
from training import features as F
from training import memory as M
from training import network as N
from training import policy as P
from training import symmetry as S
from training import tactical as T
from training import wire as W


CANVAS = F.ACTOR_BOARD_SIZE


def _inputs(offset=0.0):
    coords = jnp.arange(CANVAS * CANVAS, dtype=jnp.float32).reshape(CANVAS, CANVAS)
    planes = jnp.zeros((N.NUM_INPUT_PLANES, CANVAS, CANVAS), dtype=jnp.float32)
    planes = planes.at[0].set(coords / 441.0 + jnp.float32(offset))
    move = jnp.zeros((P.NUM_MOVE_CHANNELS, CANVAS, CANVAS), dtype=jnp.bool_)
    move = move.at[0, 1, 1].set(True).at[3, 2, 3].set(True)
    build = jnp.zeros((CANVAS, CANVAS), dtype=jnp.bool_).at[4, 5].set(True)
    return F.ActorInputs(
        planes=planes,
        scalars=jnp.zeros((N.NUM_INPUT_SCALARS,), dtype=jnp.float32),
        move_mask8=move,
        build_mask=build,
        active=jnp.ones((CANVAS, CANVAS), dtype=jnp.bool_),
    )


def _fake_forward(_params, inputs):
    coords = jnp.arange(CANVAS * CANVAS, dtype=jnp.float32).reshape(CANVAS, CANVAS)
    move = jnp.stack(
        [inputs.planes[0] + coords * 0.001 + channel for channel in range(8)]
    )
    build = inputs.planes[0] - coords * 0.002
    # Full policy chooses build; the no-build mask must force a different type.
    type_logits = jnp.asarray((0.0, 20.0, -2.0), dtype=jnp.float32)
    return N.ActorOutputs(move, build, type_logits)


def _reference_distribution(inputs, ensemble, build_enabled=True):
    type_logp = []
    move_logp = []
    build_logp = []
    for symmetry in DP.ensemble_symmetries(ensemble):
        transformed = S.transform_spatial_tree(inputs, symmetry)
        outputs = _fake_forward(None, transformed)
        build_mask = (
            transformed.build_mask
            if build_enabled
            else jnp.zeros_like(transformed.build_mask)
        )
        dist = P.make_dist(outputs, transformed.move_mask8, build_mask)
        move, build = S.inverse_transform_conditional_log_probs(
            dist.move_site_logp,
            dist.build_site_logp,
            symmetry,
            CANVAS,
            CANVAS,
        )
        type_logp.append(dist.type_logp)
        move_logp.append(move)
        build_logp.append(build)
    return tuple(
        jnp.mean(jnp.stack(values), axis=0)
        for values in (type_logp, move_logp, build_logp)
    )


def _assert_logp_equal(actual, expected):
    np.testing.assert_array_equal(
        np.isneginf(np.asarray(actual)), np.isneginf(np.asarray(expected))
    )
    finite = np.isfinite(np.asarray(expected))
    np.testing.assert_allclose(
        np.asarray(actual)[finite], np.asarray(expected)[finite], atol=0, rtol=0
    )


def _wire_frame():
    types = jnp.full((3, 3), W.TYPE_PLAIN, dtype=jnp.int32)
    owners = jnp.full((3, 3), W.OWNER_NEUTRAL, dtype=jnp.int32)
    armies = jnp.zeros((3, 3), dtype=jnp.int32)
    types = types.at[1, 1].set(W.TYPE_GENERAL)
    owners = owners.at[1, 1].set(W.OWNER_ME).at[1, 2].set(W.OWNER_ME)
    armies = armies.at[1, 1].set(10).at[1, 2].set(100)
    return W.WireFrame(
        type_grid=types,
        owner_grid=owners,
        army_grid=armies,
        turn=jnp.int32(100),
        my_land=jnp.int32(2),
        my_army=jnp.int32(110),
        opp_land=jnp.int32(1),
        opp_army=jnp.int32(1),
    )


def test_variants_and_cpp_symmetry_subgroups_are_frozen():
    assert DP.ensemble_symmetries(1) == (0,)
    assert DP.ensemble_symmetries(2) == (0, 4)
    assert DP.ensemble_symmetries(4) == (0, 1, 2, 3)
    assert DP.ensemble_symmetries(8) == tuple(range(8))
    assert tuple(DP.VARIANTS) == ("full", "no_build", "no_tactical", "no_ensemble")
    assert DP.FULL == DP.DeployedPolicyVariant("full", 8, True, True)
    with pytest.raises((TypeError, ValueError)):
        DP.ensemble_symmetries(True)
    with pytest.raises(ValueError):
        DP.ensemble_symmetries(3)
    with pytest.raises(FrozenInstanceError):
        DP.FULL.ensemble = 1
    with pytest.raises(TypeError):
        DP.VARIANTS["other"] = DP.FULL


@pytest.mark.parametrize("ensemble", (1, 2, 4, 8))
def test_ensemble_matches_shipping_log_probability_aggregation(monkeypatch, ensemble):
    monkeypatch.setattr(DP.N, "actor_forward", _fake_forward)
    inputs = _inputs()
    actual, finite = DP._ensemble_distribution(
        None, inputs, ensemble=ensemble, build_enabled=True
    )
    expected = _reference_distribution(inputs, ensemble)
    assert bool(finite)
    _assert_logp_equal(actual.type_logp, expected[0])
    _assert_logp_equal(actual.move_site_logp, expected[1])
    _assert_logp_equal(actual.build_site_logp, expected[2])
    assert bool(DP.distribution_is_valid(actual))


def test_no_build_masks_before_distribution_and_cannot_build(monkeypatch):
    monkeypatch.setattr(DP.N, "actor_forward", _fake_forward)
    inputs = _inputs()
    full = DP.deployed_policy_distribution(None, inputs, DP.FULL)
    no_build = DP.deployed_policy_distribution(None, inputs, "no_build")
    assert int(P.greedy(full)[0]) == P.ENGINE_KIND_BUILD
    assert not bool(no_build.build_any)
    assert not bool(no_build.build_mask_flat.any())
    assert bool(jnp.isneginf(no_build.type_logp[P.TYPE_BUILD]))
    assert bool(jnp.all(no_build.build_site_logp == 0))
    assert int(P.greedy(no_build)[0]) != P.ENGINE_KIND_BUILD
    assert bool(DP.distribution_is_valid(no_build))


def test_no_tactical_bypasses_only_wire_resolver(monkeypatch):
    monkeypatch.setattr(DP.N, "actor_forward", _fake_forward)
    frame = _wire_frame()
    memory = M.init_from_frame(frame)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("no_tactical called the deployment resolver")

    monkeypatch.setattr(DP.D, "resolve_wire_tactical_action", forbidden)
    decision = DP.deployed_policy_decision(
        None, frame, memory, 0, (3, 3), DP.NO_TACTICAL
    )
    np.testing.assert_array_equal(decision.final_action, decision.network_action)
    assert not bool(decision.tactical_applied)
    assert not bool(decision.tactical.engaged)
    assert bool(decision.valid)


def test_distribution_finiteness_is_jittable_and_vmappable(monkeypatch):
    monkeypatch.setattr(DP.N, "actor_forward", _fake_forward)
    batched = jax.tree.map(
        lambda value: jnp.stack((value, value)), _inputs()
    )

    def one(inputs):
        dist, finite = DP._ensemble_distribution(
            None, inputs, ensemble=2, build_enabled=True
        )
        return dist.type_logp, DP.distribution_is_valid(dist), finite

    type_logp, valid, finite = jax.jit(jax.vmap(one))(batched)
    assert type_logp.shape == (2, 3)
    np.testing.assert_array_equal(valid, np.ones(2, dtype=bool))
    np.testing.assert_array_equal(finite, np.ones(2, dtype=bool))
