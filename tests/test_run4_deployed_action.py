"""Run4 public-wire deployed-action composition tests."""

import jax
import jax.numpy as jnp
import numpy as np

from training import memory as M
from training import policy as P
from training import tactical as T
from training import wire as W
from training.run4 import deployed_action as A
from training.run4 import history as H
from training.run4 import network as N
from training.run4.config import Run4ModelConfig


def _config():
    return Run4ModelConfig(
        history_size=1,
        temporal_window=4,
        depth=1,
        embed_dim=16,
        num_heads=4,
        ff_factor=1,
        temporal_hidden=4,
        value_bins=3,
        use_bfloat16=False,
    )


def _contact_frame(turn=T.DEATHTOUCH_TURN):
    types = np.full((5, 5), W.TYPE_PLAIN, dtype=np.int32)
    owners = np.full((5, 5), W.OWNER_NEUTRAL, dtype=np.int32)
    armies = np.zeros((5, 5), dtype=np.int32)
    types[2, 2] = W.TYPE_GENERAL
    owners[2, 2] = W.OWNER_ME
    armies[2, 2] = 7
    owners[2, 3] = W.OWNER_ME
    armies[2, 3] = 2
    types[2, 4] = W.TYPE_GENERAL
    owners[2, 4] = W.OWNER_OPP
    armies[2, 4] = 50
    return W.WireFrame(
        type_grid=jnp.asarray(types),
        owner_grid=jnp.asarray(owners),
        army_grid=jnp.asarray(armies),
        turn=jnp.int32(turn),
        my_land=jnp.int32(2),
        my_army=jnp.int32(9),
        opp_land=jnp.int32(1),
        opp_army=jnp.int32(50),
    )


def _memory_and_history(frame, config):
    initial = frame._replace(turn=jnp.int32(0))
    memory = M.update(M.init_from_frame(initial), frame)
    history = H.update(H.init_from_frame(initial, config), frame)
    return memory, history


def _pass_outputs(_params, inputs, config, compute_dtype=None):
    del config, compute_dtype
    size = inputs.build_mask.shape[0]
    return N.Run4Outputs(
        move_logits=jnp.zeros((P.NUM_MOVE_CHANNELS, size, size)),
        build_logits=jnp.zeros((size, size)),
        type_logits=jnp.asarray((-20.0, -20.0, 20.0)),
        value_logits=jnp.zeros((3,)),
        value=jnp.float32(0.0),
    )


def test_deployed_wrapper_keeps_raw_action_and_applies_public_tactical(monkeypatch):
    monkeypatch.setattr(A.network, "actor_forward", _pass_outputs)
    config = _config()
    frame = _contact_frame()
    memory, history = _memory_and_history(frame, config)

    decision = A.deployed_policy_decision(
        None, frame, memory, history, 0, (5, 5), config
    )

    np.testing.assert_array_equal(decision.raw_action, [1, 0, 0, 0, 0])
    np.testing.assert_array_equal(decision.final_action, [0, 2, 3, 3, 0])
    assert bool(decision.tactical_applied)
    assert bool(decision.tactical.engaged)
    assert bool(decision.tactical.overrode_fallback)
    assert int(decision.tactical.worst_outcome) == T.WIN
    assert bool(decision.valid)


def test_raw_diagnostic_mode_is_explicit_and_does_not_apply_tactical(monkeypatch):
    monkeypatch.setattr(A.network, "actor_forward", _pass_outputs)
    config = _config()
    frame = _contact_frame()
    memory, history = _memory_and_history(frame, config)

    decision = A.deployed_policy_decision(
        None,
        frame,
        memory,
        history,
        0,
        (5, 5),
        config,
        tactical_enabled=False,
    )

    np.testing.assert_array_equal(decision.final_action, decision.raw_action)
    assert not bool(decision.tactical_applied)
    assert not bool(decision.tactical.engaged)
    assert bool(decision.valid)


def test_hidden_memory_armies_cannot_change_deployed_tactical_action(monkeypatch):
    monkeypatch.setattr(A.network, "actor_forward", _pass_outputs)
    config = _config()
    frame = _contact_frame()
    memory, history = _memory_and_history(frame, config)
    # These remote cells are not visible and are deliberately absurd.  The
    # deployment adapter must not reconstruct tactical state from them.
    hidden = memory._replace(
        last_owner=memory.last_owner.at[0, 0].set(W.OWNER_OPP),
        last_army=memory.last_army.at[0, 0].set(2_000_000),
        turns_since_seen=memory.turns_since_seen.at[0, 0].set(999),
        ever_seen=memory.ever_seen.at[0, 0].set(True),
    )

    baseline = A.deployed_policy_decision(
        None, frame, memory, history, 0, (5, 5), config
    )
    mutated = A.deployed_policy_decision(
        None, frame, hidden, history, 0, (5, 5), config
    )
    np.testing.assert_array_equal(baseline.final_action, mutated.final_action)
    for left, right in zip(
        jax.tree.leaves(baseline.tactical),
        jax.tree.leaves(mutated.tactical),
        strict=True,
    ):
        np.testing.assert_array_equal(left, right)


def test_wrapper_is_jittable_with_actor_parameters(monkeypatch):
    monkeypatch.setattr(A.network, "actor_forward", _pass_outputs)
    config = _config()
    frame = _contact_frame()
    memory, history = _memory_and_history(frame, config)
    compiled = jax.jit(
        lambda: A.deployed_policy_decision(
            None, frame, memory, history, 0, (5, 5), config
        )
    )
    decision = compiled()
    assert bool(decision.valid)
