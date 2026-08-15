from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from generals.core import game
from training import memory as M
from training import policy as P
from training import wire as W
from training.lg45 import bc as BC
from training.lg45 import checkpoint as K
from training.lg45 import history as H
from training.lg45 import network as N
from training.run4 import replay as R4
from training.lg45 import replay as R


def _inputs(batch: int) -> H.LG45ActorInputs:
    move = np.zeros((batch, 8, 21, 21), bool)
    build = np.zeros((batch, 21, 21), bool)
    move[:, 0, 0, 0] = True
    move[:, 0, 0, 1] = True
    build[:, 0, 0] = True
    build[:, 0, 1] = True
    return H.LG45ActorInputs(
        planes=jnp.zeros((batch, 57, 21, 21), jnp.float32),
        history=jnp.zeros((batch, 2, 2400), jnp.float32),
        move_mask8=jnp.asarray(move),
        build_mask=jnp.asarray(build),
        active=jnp.ones((batch, 21, 21), jnp.bool_),
    )


def _batch(kinds: list[int]) -> R.BCBatch:
    actions = np.zeros((len(kinds), P.ACTION_SIZE), np.int32)
    actions[:, 0] = kinds
    return R.BCBatch(
        inputs=_inputs(len(kinds)),
        actions=jnp.asarray(actions),
        outcomes=jnp.linspace(-1.0, 1.0, len(kinds)),
        phases=jnp.zeros((len(kinds),), jnp.int32),
        is_build=jnp.asarray(np.asarray(kinds) == P.ENGINE_KIND_BUILD),
        record_indices=jnp.zeros((len(kinds),), jnp.int32),
        ticks=jnp.arange(len(kinds), dtype=jnp.int32),
    )


def _outputs(batch: int) -> N.LG45Outputs:
    return N.LG45Outputs(
        move_logits=jnp.zeros((batch, 8, 21, 21), jnp.float32),
        build_logits=jnp.zeros((batch, 21, 21), jnp.float32),
        type_logits=jnp.zeros((batch, 3), jnp.float32),
        value_logits=jnp.zeros((batch, 128), jnp.float32),
        value=jnp.zeros((batch,), jnp.float32),
    )


def test_build_conditional_loss_is_not_drowned_by_move_examples():
    config = BC.BCConfig(batch_size=2, plan_samples=4)
    two = BC.loss_from_outputs(
        _outputs(2),
        _batch([P.ENGINE_KIND_MOVE, P.ENGINE_KIND_BUILD]),
        config,
    )
    three = BC.loss_from_outputs(
        _outputs(3),
        _batch(
            [
                P.ENGINE_KIND_MOVE,
                P.ENGINE_KIND_MOVE,
                P.ENGINE_KIND_BUILD,
            ]
        ),
        BC.BCConfig(batch_size=3, plan_samples=6),
    )
    assert float(two.build) == pytest.approx(np.log(2.0))
    assert float(three.build) == pytest.approx(float(two.build))
    assert int(two.move_count) == 1
    assert int(two.build_count) == 1
    assert int(two.illegal_count) == 0


@pytest.mark.skip(
    reason=(
        "bc.py is restored to its sealed bytes (frozen-parent contract pin "
        "0a54deb4..., artifacts/lg45_bc_depth3_bootstrap_65k_20260813): the v1 "
        "bootstrap objective intentionally retains the historical illegal-label "
        "-inf. The fix lives in the production objective; see "
        "test_lg45_bc_production.py::test_illegal_label_yields_finite_masked_loss. "
        "Re-enable only with a new checkpoint contract (fleet decision 2026-08-15)."
    )
)
def test_illegal_labelled_actions_cannot_poison_branch_losses():
    """One mask-forbidden demonstrator label must not make any loss non-finite.

    A reconstruction edge case can record a half-move at a two-army source:
    direction 0 with split 1 maps to move channel 4, which the exact mask
    deliberately forbids, so its masked log-probability is -inf.
    """

    kinds = [P.ENGINE_KIND_MOVE, P.ENGINE_KIND_BUILD, P.ENGINE_KIND_PASS]
    clean = BC.loss_from_outputs(
        _outputs(3), _batch(kinds), BC.BCConfig(batch_size=3, plan_samples=6)
    )

    actions = np.zeros((4, P.ACTION_SIZE), np.int32)
    actions[:3, 0] = kinds
    actions[3] = (P.ENGINE_KIND_MOVE, 0, 0, 0, 1)
    poisoned = R.BCBatch(
        inputs=_inputs(4),
        actions=jnp.asarray(actions),
        outcomes=jnp.linspace(-1.0, 1.0, 4),
        phases=jnp.zeros((4,), jnp.int32),
        is_build=jnp.asarray(np.asarray(actions[:, 0]) == P.ENGINE_KIND_BUILD),
        record_indices=jnp.zeros((4,), jnp.int32),
        ticks=jnp.arange(4, dtype=jnp.int32),
    )

    config = BC.BCConfig(batch_size=4, plan_samples=8)
    loss = BC.loss_from_outputs(_outputs(4), poisoned, config)
    assert int(loss.illegal_count) == 1
    assert int(loss.move_count) == 1
    for name in ("total", "type", "move", "build", "value"):
        assert np.isfinite(float(getattr(loss, name))), name
    # The illegal row contributes exactly zero: branch means match the clean
    # batch containing only the three legal rows.
    assert float(loss.move) == pytest.approx(float(clean.move))
    assert float(loss.build) == pytest.approx(float(clean.build))
    assert float(loss.type) == pytest.approx(float(clean.type))

    # A legitimately zero branch coefficient must not turn 0 * inf into NaN.
    zero_move = BC.BCConfig(batch_size=4, plan_samples=8, move_coefficient=0.0)
    zeroed = BC.loss_from_outputs(_outputs(4), poisoned, zero_move)
    assert np.isfinite(float(zeroed.total))


def test_config_locks_full_tree_and_fresh_depth():
    assert BC.BCConfig().full_blocks == 11
    assert BC.BCConfig().active_depth == 3
    with pytest.raises(ValueError, match="full_blocks=11"):
        BC.BCConfig(full_blocks=3)
    with pytest.raises(ValueError, match="fresh"):
        BC.init_state(
            jax.random.PRNGKey(0),
            BC.BCConfig(active_depth=7),
            require_fresh_depth=True,
        )


def test_epoch_plan_is_deterministic_phase_balanced_and_repeat_capped():
    dataset = object.__new__(R.AuthenticatedDataset)
    dataset.phases = np.repeat(np.arange(5, dtype=np.int8), 4)
    dataset.is_build = np.tile(np.asarray([True, False, False, False]), 5)
    dataset.phase_exposures = np.full((5,), 0.2, np.float64)
    dataset.max_repeats = 4

    first = dataset.make_epoch_plan(
        2, samples=20, seed=17, build_fraction=0.25
    )
    second = dataset.make_epoch_plan(
        2, samples=20, seed=17, build_fraction=0.25
    )
    assert first.sha256 == second.sha256
    assert np.array_equal(first.sample_indices, second.sample_indices)
    assert np.bincount(first.phases, minlength=5).tolist() == [4] * 5
    assert int(first.is_build.sum()) == 5
    assert np.bincount(first.sample_indices).max() <= dataset.max_repeats


def _compact(ticks: int = 6):
    height = width = 18
    owners = np.full((ticks, height, width), -1, np.int8)
    armies = np.zeros((ticks, height, width), np.int16)
    owners[:, 1, 1] = 0
    owners[:, 16, 16] = 1
    armies[:, 1, 1] = 10
    armies[:, 16, 16] = 10
    actions = np.zeros((ticks, 2, 5), np.int16)
    actions[..., 0] = P.ENGINE_KIND_PASS
    labelled = np.ones((ticks, 2), bool)
    labelled[-1] = False
    return {
        "version": 1,
        "height": height,
        "width": width,
        "players": ["alpha", "beta"],
        "winner": -1,
        "seed": 1,
        "unexplained": 0,
        "source_id": "synthetic",
        "armies": armies,
        "owners": owners,
        "mountains": np.zeros((height, width), bool),
        "generals": np.asarray(((1, 1), (16, 16)), np.int16),
        "castle_builds": np.empty((0, 5), np.int32),
        "actions": actions,
        "labelled": labelled,
    }


def test_sparse_replay_builds_actor_inputs_only_for_requested_ticks(monkeypatch):
    calls = []
    original = H.actor_inputs

    def counted(*args, **kwargs):
        calls.append(int(np.asarray(args[0].turn)))
        return original(*args, **kwargs)

    monkeypatch.setattr(H, "actor_inputs", counted)
    samples = list(R.iter_public_samples(_compact(), 0, ticks=[4]))
    assert len(samples) == 1
    assert samples[0][2] == 4
    assert calls == [4]


def test_compiled_public_transition_matches_eager_reference_exactly():
    compact = _compact()
    wanted = {0, 2, 4}
    dims = jnp.asarray((compact["height"], compact["width"]), jnp.int32)
    memory = history = None
    expected = []
    for tick in range(5):
        state = R4.game_state(compact, tick)
        frame = W.encode_wire(game.get_observation(state, 0))
        if memory is None:
            memory = M.init_from_frame(frame)
            history = H.init_from_frame(frame)
        else:
            memory = M.update(memory, frame)
            history = H.update(history, frame)
        if tick in wanted:
            expected.append(H.actor_inputs(frame, memory, history, 0, dims))

    actual = [
        inputs
        for inputs, _, _, _ in R.iter_public_samples(
            compact, 0, ticks=sorted(wanted)
        )
    ]
    assert len(actual) == len(expected)
    for compiled, eager in zip(actual, expected, strict=True):
        for compiled_leaf, eager_leaf in zip(
            jax.tree.leaves(compiled), jax.tree.leaves(eager), strict=True
        ):
            assert np.array_equal(
                np.asarray(compiled_leaf), np.asarray(eager_leaf)
            )


def test_sparse_scan_materializer_matches_eager_reference_exactly():
    compact = _compact()
    ticks = [0, 2, 4]
    scanned = R.materialize_canonical_ticks(compact, 0, ticks)
    eager = [
        inputs
        for inputs, _, _, _ in R.iter_public_samples(compact, 0, ticks=ticks)
    ]
    for scanned_leaf, eager_leaves in zip(
        jax.tree.leaves(scanned), zip(*map(jax.tree.leaves, eager)), strict=True
    ):
        assert np.array_equal(np.asarray(scanned_leaf), np.stack(eager_leaves))


class TinyState(NamedTuple):
    weights: object
    counter: object


def _contract():
    return K.bind_run_contract(
        {
            "format": K.RUN_CONTRACT_FORMAT,
            "version": K.RUN_CONTRACT_VERSION,
            "purpose": "unit-test",
        }
    )


def test_digest_bound_two_slot_checkpoint_exact_resume(tmp_path):
    contract = _contract()
    registry = {"TinyState": TinyState}
    first_state = TinyState(
        {"w": jnp.arange(6, dtype=jnp.float32).reshape(2, 3)},
        jnp.asarray(0, jnp.int32),
    )
    first = K.save_rolling(
        tmp_path, first_state, contract, step=0, metadata={"step": 0}
    )
    second_state = TinyState(
        {"w": first_state.weights["w"] + 1},
        jnp.asarray(1, jnp.int32),
    )
    second = K.save_rolling(
        tmp_path, second_state, contract, step=1, metadata={"step": 1}
    )
    assert first.slot == 0 and second.slot == 1
    loaded, loaded_contract, metadata, rolling = K.load_latest(
        tmp_path,
        expected_contract_sha256=contract["contract_sha256"],
        registry=registry,
    )
    assert loaded_contract == contract
    assert metadata["step"] == 1
    assert rolling.sha256 == second.sha256
    assert np.array_equal(
        np.asarray(loaded.weights["w"]),
        np.asarray(second_state.weights["w"]),
    )
    with pytest.raises(K.CheckpointFormatError, match="contract"):
        K.load_latest(
            tmp_path,
            expected_contract_sha256="0" * 64,
            registry=registry,
        )
