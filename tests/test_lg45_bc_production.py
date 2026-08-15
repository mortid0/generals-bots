from __future__ import annotations

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from training import policy as P
from training.lg45 import bc_aux_labels as AL
from training.lg45 import bc_production as BP
from training.lg45 import checkpoint as K
from training.lg45 import history as H
from training.lg45 import network as N
from training.lg45 import network_exits as NX
from training.lg45.spec import LG45Spec


# The D4 transform path regenerates the deployed 57-plane/21-canvas layout,
# so test specs shrink widths only, never the board or plane count.
SPEC = LG45Spec(
    local_width=16,
    local_expansion=32,
    model_width=32,
    global_ffn=48,
    history_hidden=8,
    direction_width=8,
    edge_hidden=16,
    build_hidden=8,
    type_hidden=16,
    value_bins=16,
)
BOARD = SPEC.board_size


def _config(**overrides) -> BP.ProductionBCConfig:
    base = dict(
        active_depth=3,
        batch_size=4,
        plan_samples=16,
        warmup_steps=2,
        schedule_steps=10,
        exit_depths=(3,),
        exit_weights=(1.0,),
    )
    base.update(overrides)
    return BP.ProductionBCConfig(**base)


def _aux_targets(batch: int, rng) -> AL.AuxTargets:
    def one_hot_planes():
        cells = rng.integers(0, BOARD * BOARD, batch)
        return jnp.asarray(
            np.eye(BOARD * BOARD, dtype=bool)[cells].reshape(batch, BOARD, BOARD)
        )

    return AL.AuxTargets(
        hidden_owner=jnp.asarray(rng.integers(0, 3, (batch, BOARD, BOARD)), jnp.int8),
        hidden_army=jnp.asarray(rng.integers(0, 8, (batch, BOARD, BOARD)), jnp.int8),
        hidden_mask=jnp.asarray(rng.integers(0, 2, (batch, BOARD, BOARD)).astype(bool)),
        enemy_general=one_hot_planes(),
        opponent_cell=one_hot_planes(),
        opponent_cell_valid=jnp.asarray(rng.integers(0, 2, batch).astype(bool)),
        opponent_type=jnp.asarray(rng.integers(0, 3, batch), jnp.int8),
        next_owner=jnp.asarray(rng.integers(0, 4, (batch, BOARD, BOARD)), jnp.int8),
        next_army_delta=jnp.asarray(rng.integers(0, 5, (batch, BOARD, BOARD)), jnp.int8),
        next_army_delta_mask=jnp.asarray(
            rng.integers(0, 2, (batch, BOARD, BOARD)).astype(bool)
        ),
        capture_horizon=jnp.asarray(rng.integers(0, 16, batch), jnp.int8),
        hostile_arrival=jnp.asarray(rng.integers(0, 16, batch), jnp.int8),
        attack_margin=jnp.asarray(rng.integers(0, 16, batch), jnp.int8),
        returnable_mass=jnp.asarray(rng.integers(0, 16, batch), jnp.int8),
        stack_continuation=jnp.asarray(rng.integers(0, 2, batch), jnp.int8),
        stack_continuation_valid=jnp.asarray(rng.integers(0, 2, batch).astype(bool)),
        attack_defense=jnp.asarray(rng.integers(0, 3, batch), jnp.int8),
    )


def _batch(batch: int, seed: int, *, illegal_row: int | None = None) -> BP.ProductionBatch:
    rng = np.random.default_rng(seed)
    move = np.zeros((batch, 8, BOARD, BOARD), bool)
    build = np.zeros((batch, BOARD, BOARD), bool)
    move[:, 0, 1, 1] = True
    move[:, 1, 1, 1] = True
    build[:, 2, 2] = True
    actions = np.zeros((batch, P.ACTION_SIZE), np.int32)
    actions[:, 0] = P.ENGINE_KIND_MOVE
    actions[:, 1] = 1
    actions[:, 2] = 1
    actions[0, 0] = P.ENGINE_KIND_PASS
    if illegal_row is not None:
        actions[illegal_row] = [P.ENGINE_KIND_MOVE, 5, 5, 0, 0]
    inputs = H.LG45ActorInputs(
        planes=jnp.asarray(
            rng.standard_normal((batch, SPEC.input_planes, BOARD, BOARD)), jnp.float32
        ),
        history=jnp.asarray(rng.standard_normal((batch, 2, 2400)), jnp.float32),
        move_mask8=jnp.asarray(move),
        build_mask=jnp.asarray(build),
        active=jnp.ones((batch, BOARD, BOARD), jnp.bool_),
    )
    return BP.ProductionBatch(
        inputs=inputs,
        actions=jnp.asarray(actions),
        outcomes=jnp.asarray(np.linspace(-1.0, 1.0, batch), jnp.float32),
        symmetries=jnp.asarray(rng.integers(0, 8, batch), jnp.int32),
        aux=_aux_targets(batch, rng),
    )


def _tree_equal(left, right) -> None:
    left_leaves = jax.tree.leaves(left)
    right_leaves = jax.tree.leaves(right)
    assert len(left_leaves) == len(right_leaves)
    for a, b in zip(left_leaves, right_leaves, strict=True):
        a = np.asarray(jax.device_get(a))
        b = np.asarray(jax.device_get(b))
        assert a.dtype == b.dtype
        assert np.array_equal(a, b)


def test_config_roundtrip_digest_and_exit_validation():
    config = _config(exit_depths=(3,), exit_weights=(1.0,))
    assert BP.ProductionBCConfig.from_dict(config.to_dict()) == config
    assert config.sha256 == BP.ProductionBCConfig.from_dict(config.to_dict()).sha256
    with pytest.raises(ValueError, match="deepest exit"):
        _config(exit_depths=(3, 7), exit_weights=(0.5, 1.0))
    with pytest.raises(ValueError, match="strictly increasing"):
        _config(active_depth=7, exit_depths=(7, 3), exit_weights=(1.0, 1.0))
    with pytest.raises(ValueError, match="positive"):
        _config(exit_weights=(0.0,))
    with pytest.raises(ValueError, match="warmup_steps"):
        _config(warmup_steps=10, schedule_steps=10)


def test_learning_rate_schedule_warmup_cosine_floor():
    config = _config(
        base_learning_rate=1.0e-3,
        warmup_steps=10,
        schedule_steps=110,
        final_learning_rate_fraction=0.1,
    )
    first = float(BP.learning_rate_for_step(config, 0))
    assert first == pytest.approx(1.0e-3 / 10.0, rel=1e-5)
    peak = float(BP.learning_rate_for_step(config, 10))
    assert peak == pytest.approx(1.0e-3, rel=1e-5)
    halfway = float(BP.learning_rate_for_step(config, 60))
    assert halfway == pytest.approx(1.0e-3 * 0.55, rel=1e-4)
    floor = float(BP.learning_rate_for_step(config, 110))
    assert floor == pytest.approx(1.0e-4, rel=1e-4)
    beyond = float(BP.learning_rate_for_step(config, 100_000))
    assert beyond == pytest.approx(1.0e-4, rel=1e-4)
    values = [
        float(BP.learning_rate_for_step(config, step)) for step in range(0, 111, 5)
    ]
    assert all(value > 0.0 for value in values)


def test_illegal_label_yields_finite_masked_loss():
    config = _config()
    checkpoint = BP.init_state(jax.random.PRNGKey(0), config, SPEC)
    batch = _batch(4, seed=3, illegal_row=2)
    loss = BP.production_loss(
        checkpoint.state.params, checkpoint.state.aux_params, batch, config, SPEC
    )
    assert np.isfinite(float(loss.total))
    deepest = loss.exits[-1]
    assert int(deepest.illegal_count) == 1
    # The illegal row is a move, so exactly one legal move row remains from
    # the four-row batch (one pass, one legal move duplicated per seed).
    assert int(deepest.move_count) == int(
        jnp.sum(
            (batch.actions[:, 0] == P.ENGINE_KIND_MOVE).astype(jnp.int32)
        )
    ) - 1


def test_single_exit_matches_sealed_actor_forward_bitwise():
    config = _config()
    checkpoint = BP.init_state(jax.random.PRNGKey(1), config, SPEC)
    batch = _batch(2, seed=5)
    forward = jax.vmap(
        lambda sample: NX.actor_forward_exits(
            checkpoint.state.params,
            sample,
            SPEC,
            exit_depths=(3,),
            compute_dtype=jnp.bfloat16,
        )
    )(batch.inputs)
    reference = jax.vmap(
        lambda sample: N.actor_forward(
            checkpoint.state.params,
            sample,
            SPEC,
            active_depth=3,
            compute_dtype=jnp.bfloat16,
        )
    )(batch.inputs)
    for a, b in zip(forward.outputs[0], reference, strict=True):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_zero_aux_coefficients_do_not_touch_actor_gradients():
    zero = {name: 0.0 for name in (
        "aux_hidden_owner_coefficient",
        "aux_hidden_army_coefficient",
        "aux_enemy_general_coefficient",
        "aux_opponent_action_coefficient",
        "aux_next_observation_coefficient",
        "aux_capture_horizon_coefficient",
        "aux_hostile_arrival_coefficient",
        "aux_attack_margin_coefficient",
        "aux_returnable_mass_coefficient",
        "aux_stack_continuation_coefficient",
        "aux_attack_defense_coefficient",
    )}
    config = _config(**zero)
    checkpoint = BP.init_state(jax.random.PRNGKey(2), config, SPEC)
    batch = _batch(4, seed=7)

    total_grads = jax.grad(
        lambda params: BP.production_loss(
            params, checkpoint.state.aux_params, batch, config, SPEC
        ).total
    )(checkpoint.state.params)
    supervised_grads = jax.grad(
        lambda params: BP.production_loss(
            params, checkpoint.state.aux_params, batch, config, SPEC
        ).supervised
    )(checkpoint.state.params)
    for a, b in zip(
        jax.tree.leaves(total_grads), jax.tree.leaves(supervised_grads), strict=True
    ):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_ema_update_matches_closed_form():
    config = _config(ema_decay=0.5)
    checkpoint = BP.init_state(jax.random.PRNGKey(3), config, SPEC)
    step = jax.jit(BP.train_step, static_argnums=(2, 3))
    next_state, _ = step(checkpoint.state, _batch(4, seed=11), config, SPEC)
    expected = jax.tree.map(
        lambda ema, params: ema * 0.5 + params * 0.5,
        checkpoint.state.ema_params,
        next_state.params,
    )
    for a, b in zip(
        jax.tree.leaves(next_state.ema_params), jax.tree.leaves(expected), strict=True
    ):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_host_clock_never_wraps_past_uint32():
    config = _config(batch_size=1 << 20, plan_samples=1 << 24)
    clock = BP.SamplerClock(epoch=511, cursor=(1 << 24) - (1 << 20), examples_seen=(1 << 33) - (1 << 20))
    advanced = BP.advance_clock(clock, config)
    assert advanced == BP.SamplerClock(epoch=512, cursor=0, examples_seen=1 << 33)
    assert advanced.examples_seen > (1 << 32)


def test_validate_state_accepts_beyond_uint32_examples():
    config = _config(batch_size=1 << 20, plan_samples=1 << 24)
    checkpoint = BP.init_state(
        jax.random.PRNGKey(4), _config(), SPEC
    )
    step = 1 << 13
    state = checkpoint.state._replace(
        step=jnp.asarray(step, jnp.int32),
        optimizer=checkpoint.state.optimizer._replace(
            count=jnp.asarray(step, jnp.int32)
        ),
        aux_optimizer=checkpoint.state.aux_optimizer._replace(
            count=jnp.asarray(step, jnp.int32)
        ),
    )
    clock = BP.SamplerClock(epoch=512, cursor=0, examples_seen=step << 20)
    summary = BP.validate_production_state(
        BP.ProductionCheckpointState(state=state, clock=clock), config, SPEC
    )
    assert summary["examples_seen"] == step << 20
    assert summary["examples_seen"] > (1 << 32)


def test_lineage_validation_and_cross_stage_identities():
    with pytest.raises(ValueError, match="fields mismatch"):
        BP.validate_lineage({"parent_step": 1})
    lineage = {
        "parent_contract_sha256": "0" * 64,
        "parent_checkpoint_sha256": "1" * 64,
        "parent_step": 100,
        "parent_examples_seen": 12_800,
        "previous_active_depth": 3,
    }
    assert BP.validate_lineage(lineage) == lineage
    assert BP.lineage_offsets(lineage) == (100, 12_800)
    assert BP.lineage_offsets(None) == (0, 0)

    # A continued stage with a DIFFERENT batch size must still validate.
    config = _config(batch_size=8, plan_samples=16)
    checkpoint = BP.init_state(jax.random.PRNGKey(5), _config(), SPEC)
    step = 104
    state = checkpoint.state._replace(
        step=jnp.asarray(step, jnp.int32),
        optimizer=checkpoint.state.optimizer._replace(
            count=jnp.asarray(step, jnp.int32)
        ),
        aux_optimizer=checkpoint.state.aux_optimizer._replace(
            count=jnp.asarray(step, jnp.int32)
        ),
    )
    clock = BP.SamplerClock(epoch=2, cursor=0, examples_seen=12_800 + 4 * 8)
    summary = BP.validate_production_state(
        BP.ProductionCheckpointState(state=state, clock=clock),
        config,
        SPEC,
        lineage=lineage,
    )
    assert summary["step"] == 104
    with pytest.raises(ValueError, match="disagree"):
        BP.validate_production_state(
            BP.ProductionCheckpointState(
                state=state,
                clock=BP.SamplerClock(epoch=2, cursor=0, examples_seen=12_800 + 5 * 8),
            ),
            config,
            SPEC,
            lineage=lineage,
        )


def test_depth_transition_preserves_prefix_and_detects_tampering():
    config = _config()
    checkpoint = BP.init_state(jax.random.PRNGKey(6), config, SPEC)
    step = jax.jit(BP.train_step, static_argnums=(2, 3))
    state, _ = step(checkpoint.state, _batch(4, seed=13), config, SPEC)
    trained = BP.ProductionCheckpointState(
        state=state, clock=BP.advance_clock(checkpoint.clock, config)
    )
    grown = BP.transition_state(trained, 3, 7, SPEC)
    for index in range(3, 7):
        block = grown.state.params["global_blocks"][index]
        assert not np.any(np.asarray(block["attention_scale"]))
        assert not np.any(np.asarray(block["ffn_scale"]))
    probes = _batch(2, seed=17).inputs
    for dtype in (jnp.bfloat16, jnp.float32):
        BP.verify_depth_transition(
            trained.state.params, grown.state.params, 3, 7, probes, SPEC,
            compute_dtype=dtype,
        )
        BP.verify_depth_transition(
            trained.state.ema_params, grown.state.ema_params, 3, 7, probes, SPEC,
            compute_dtype=dtype,
        )
    assert grown.clock == BP.SamplerClock(
        epoch=0, cursor=0, examples_seen=trained.clock.examples_seen
    )
    # A perturbed newly exposed block must be caught by the proof.
    tampered = jax.tree.map(lambda value: value, grown.state.params)
    blocks = list(tampered["global_blocks"])
    block = dict(blocks[4])
    block["attention_scale"] = block["attention_scale"] + jnp.float32(0.001)
    blocks[4] = block
    tampered = dict(tampered)
    tampered["global_blocks"] = blocks
    with pytest.raises(ValueError, match="prefix preservation"):
        BP.verify_depth_transition(
            trained.state.params, tampered, 3, 7, probes, SPEC
        )


def test_interrupted_resume_is_bitwise_equal_to_uninterrupted(tmp_path):
    """N straight steps == k steps + checkpoint + load + (N-k) steps, bitwise."""

    config = _config(batch_size=4, plan_samples=16)
    contract = K.bind_run_contract(
        {
            "format": K.RUN_CONTRACT_FORMAT,
            "version": K.RUN_CONTRACT_VERSION,
            "purpose": "resume-equivalence-test",
        }
    )
    batches = [_batch(4, seed=100 + index) for index in range(4)]
    step = jax.jit(BP.train_step, static_argnums=(2, 3))

    straight = BP.init_state(jax.random.PRNGKey(9), config, SPEC)
    state, clock = straight.state, straight.clock
    for batch in batches:
        state, _ = step(state, batch, config, SPEC)
        clock = BP.advance_clock(clock, config)
    uninterrupted = BP.ProductionCheckpointState(state=state, clock=clock)

    interrupted = BP.init_state(jax.random.PRNGKey(9), config, SPEC)
    state, clock = interrupted.state, interrupted.clock
    for batch in batches[:2]:
        state, _ = step(state, batch, config, SPEC)
        clock = BP.advance_clock(clock, config)
    saved = BP.ProductionCheckpointState(state=state, clock=clock)
    K.save_rolling(
        tmp_path, saved, contract, step=2, metadata={"step": 2}
    )
    loaded, loaded_contract, metadata, rolling = K.load_latest(
        tmp_path,
        expected_contract_sha256=contract["contract_sha256"],
        registry=BP.checkpoint_registry(),
    )
    assert loaded_contract == contract and rolling.step == 2
    assert isinstance(loaded, BP.ProductionCheckpointState)
    assert loaded.clock == saved.clock
    state, clock = loaded.state, loaded.clock
    for batch in batches[2:]:
        state, _ = step(state, batch, config, SPEC)
        clock = BP.advance_clock(clock, config)
    resumed = BP.ProductionCheckpointState(state=state, clock=clock)

    assert resumed.clock == uninterrupted.clock
    assert int(resumed.state.step) == int(uninterrupted.state.step) == 4
    _tree_equal(resumed.state.params, uninterrupted.state.params)
    _tree_equal(resumed.state.aux_params, uninterrupted.state.aux_params)
    _tree_equal(resumed.state.ema_params, uninterrupted.state.ema_params)
    _tree_equal(resumed.state.optimizer, uninterrupted.state.optimizer)
    _tree_equal(resumed.state.aux_optimizer, uninterrupted.state.aux_optimizer)
    assert np.array_equal(
        np.asarray(resumed.state.rng_key), np.asarray(uninterrupted.state.rng_key)
    )
