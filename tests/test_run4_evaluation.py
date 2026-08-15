from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from generals.core.env import GeneralsEnv
from generals.core.game import GameState, create_initial_state
from training import policy as P
from training.run4 import evaluation as E
from training.run4.config import (
    CurriculumStage,
    Run4Config,
    Run4ModelConfig,
)
from training.run4.curriculum import SpawnCurriculumState


def _tiny_model_config() -> Run4ModelConfig:
    return Run4ModelConfig(
        history_size=1,
        temporal_window=4,
        depth=1,
        embed_dim=8,
        num_heads=1,
        temporal_hidden=4,
        value_bins=4,
        use_bfloat16=False,
    )


def _config(*, eval_games: int = 4, threshold: float = 0.60) -> Run4Config:
    return Run4Config(
        model=_tiny_model_config(),
        curriculum=(
            CurriculumStage(2, 6, threshold),
            CurriculumStage(17, None, threshold),
        ),
        num_envs=1,
        rollout_length=2,
        segment_length=2,
        minibatch_size=2,
        pool_size=16,
        advantage_top_fraction=0.5,
        eval_games=eval_games,
    )


def _actor_inputs(*, legal_indices=()):
    config = _tiny_model_config()
    move_mask = jnp.zeros((8, 21, 21), dtype=jnp.bool_)
    for index in legal_indices:
        move_mask = move_mask.reshape(-1).at[index].set(True).reshape(8, 21, 21)
    return E.H.Run4ActorInputs(
        planes=jnp.zeros((E.H.num_input_planes(config), 21, 21), jnp.float32),
        scalars=jnp.zeros((16,), jnp.float32),
        temporal=jnp.zeros((2, 4), jnp.float32),
        temporal_valid=jnp.zeros((4,), jnp.bool_),
        move_mask8=move_mask,
        build_mask=jnp.ones((21, 21), jnp.bool_),
        active=jnp.ones((21, 21), jnp.bool_),
    )


def _repeat_pool(state: GameState, size: int) -> GameState:
    pool = jax.tree.map(lambda value: jnp.repeat(value[None], size, axis=0), state)
    return pool._replace(pool_idx=jnp.zeros((size,), dtype=jnp.int32))


def _tiny_paired_fixture(stage: CurriculumStage):
    grid = -jnp.ones((21, 21), dtype=jnp.int32) * 2
    grid = grid.at[1, 0].set(1)
    grid = grid.at[1, 2].set(2)
    state = create_initial_state(grid, grid_dims=(3, 3))
    pool = _repeat_pool(state, 16)
    env = GeneralsEnv(
        grid_dims=(3, 3),
        pad_to=21,
        truncation=1200,
        min_generals_distance=stage.min_distance,
        max_generals_distance=stage.max_distance,
        pool_size=16,
        build_castles=False,
        deathtouch_turn=None,
    )
    # Avoid ValidatedPoolShard here because synthetic repeated boards are
    # intentionally not a valid production shard.  This prepared fixture is
    # used directly with make_paired_evaluator, not run_prepared_evaluation.
    return state, pool, env


def test_eval_games_is_total_and_must_form_complete_pairs():
    assert E.validate_eval_games(128) == (128, 64)
    with pytest.raises(ValueError, match="total game count.*even"):
        E.validate_eval_games(127)
    with pytest.raises(ValueError):
        E.validate_eval_games(0)


def test_heldout_seed_is_stable_stage_specific_and_separate():
    seed = E.derive_evaluation_seed(20260812, 3, 7)
    assert seed == E.derive_evaluation_seed(20260812, 3, 7)
    assert seed != 20260812
    assert seed != E.derive_evaluation_seed(20260812, 4, 7)
    assert seed != E.derive_evaluation_seed(20260812, 3, 8)


def test_released_random_baseline_samples_moves_only_and_passes_if_empty():
    build_legal_but_no_move = _actor_inputs()
    np.testing.assert_array_equal(
        E._random_move_only(build_legal_but_no_move, jax.random.PRNGKey(1)),
        P.encode_action(P.TYPE_PASS, 0, 21, 21),
    )

    legal = (0, 4 * 21 * 21 + 17)
    inputs = _actor_inputs(legal_indices=legal)
    actions = jax.vmap(lambda key: E._random_move_only(inputs, key))(
        jax.random.split(jax.random.PRNGKey(2), 256)
    )
    decoded = jax.vmap(lambda action: P.decode_action(action, 21, 21))(actions)
    np.testing.assert_array_equal(decoded.action_type, P.TYPE_MOVE)
    assert set(np.asarray(decoded.conditional_index).tolist()) == set(legal)


def test_terminal_outcome_treats_hard_draw_and_mutual_touch_as_draw():
    seats = jnp.asarray([0, 1, 0, 1], dtype=jnp.int32)
    winners = jnp.asarray([0, 0, -1, -1], dtype=jnp.int32)
    outcomes = E.terminal_outcome(
        seats,
        winners,
        jnp.asarray([True, True, True, True]),
    )
    np.testing.assert_array_equal(outcomes, [1, -1, 0, 0])


def test_report_keeps_pairing_and_reports_point_decisive_score_and_bounds():
    outcomes = np.asarray(
        [
            [1, 1],
            [-1, -1],
            [1, -1],
            [1, 0],
        ],
        dtype=np.int8,
    )
    stage = CurriculumStage(2, 6)
    report = E.summarize_paired_outcomes(
        outcomes,
        stage_index=0,
        stage=stage,
        seed=77,
        bootstrap_samples=1000,
    )
    assert (report.wins, report.draws, report.losses) == (4, 1, 3)
    assert report.win_rate == 0.5
    assert report.decisive_win_rate == pytest.approx(4 / 7)
    assert report.score_rate == pytest.approx(4.5 / 8)
    assert (report.won_both, report.lost_both, report.split_decisive) == (1, 1, 1)
    assert report.pairs_with_draw == 1
    assert 0.0 <= report.paired_bootstrap_win_rate_lcb95 <= report.win_rate
    assert 0.0 <= report.wilson_win_rate_lcb95 < report.win_rate
    assert report.to_dict()["format"] == E.EVALUATION_FORMAT
    with pytest.raises(ValueError, match="inconsistent"):
        dataclasses.replace(report, win_rate=0.99)


def test_gate_uses_wins_over_all_games_point_estimate_not_score_or_lcb():
    config = _config(eval_games=4, threshold=0.60)
    state = SpawnCurriculumState()
    stage = config.curriculum[0]
    # Point win rate is 75%; score is 87.5%; both confidence diagnostics are
    # below 60% at n=4.  The released gate still advances on the point estimate.
    report = E.summarize_paired_outcomes(
        np.asarray([[1, 1], [1, 0]], dtype=np.int8),
        stage_index=0,
        stage=stage,
        seed=3,
        bootstrap_samples=500,
    )
    assert report.win_rate == 0.75
    assert report.wilson_win_rate_lcb95 < 0.60
    decision, next_state = E.decide_curriculum_advancement(report, config, state)
    assert decision.gate_basis == "wins/all_games_point_estimate"
    assert decision.advanced
    assert next_state.stage_index == 1

    below = E.summarize_paired_outcomes(
        np.asarray([[1, 1]], dtype=np.int8),
        stage_index=0,
        stage=stage,
        seed=4,
        bootstrap_samples=100,
    )
    decision, next_state = E.decide_curriculum_advancement(below, config, state)
    assert not decision.sufficient_games
    assert not decision.advanced
    assert next_state == state


def test_final_stage_is_absorbing_even_when_threshold_met():
    config = _config(eval_games=2)
    state = SpawnCurriculumState(stage_index=1, advancements=1)
    report = E.summarize_paired_outcomes(
        np.asarray([[1, 1]], dtype=np.int8),
        stage_index=1,
        stage=config.curriculum[1],
        seed=9,
        bootstrap_samples=100,
    )
    decision, next_state = E.decide_curriculum_advancement(report, config, state)
    assert decision.final_stage
    assert decision.threshold_met
    assert not decision.advanced
    assert next_state == state


def test_paired_evaluator_reuses_exact_board_for_both_seats_and_is_deterministic():
    stage = CurriculumStage(2, 6)
    state, pool, env = _tiny_paired_fixture(stage)
    config = _tiny_model_config()

    def pass_model(_params, inputs, model_config):
        del model_config
        return E.N.Run4Outputs(
            move_logits=jnp.zeros((8, 21, 21), jnp.float32),
            build_logits=jnp.full((21, 21), -100.0, jnp.float32),
            type_logits=jnp.asarray([-100.0, -100.0, 100.0], jnp.float32),
            value_logits=jnp.zeros((4,), jnp.float32),
            value=jnp.float32(0.0),
        )

    evaluator = E.make_paired_evaluator(env, config, model_apply=pass_model)
    initial = jax.tree.map(lambda value: value[None], state)
    first = evaluator(None, initial, pool, jax.random.PRNGKey(44))
    second = evaluator(None, initial, pool, jax.random.PRNGKey(44))
    np.testing.assert_array_equal(first.outcomes, [[0, 0]])
    np.testing.assert_array_equal(first.finished, [[True, True]])
    for first_leaf, second_leaf in zip(
        jax.tree.leaves(first),
        jax.tree.leaves(second),
        strict=True,
    ):
        np.testing.assert_array_equal(first_leaf, second_leaf)


def test_actor_input_path_cannot_see_hidden_army_redistribution():
    grid = jnp.zeros((21, 21), dtype=jnp.int32)
    grid = grid.at[1, 1].set(1)
    grid = grid.at[19, 19].set(2)
    base = create_initial_state(grid)
    base = base._replace(
        ownership=base.ownership.at[1, 19, 18].set(True),
        ownership_neutral=base.ownership_neutral.at[19, 18].set(False),
    )
    first = base._replace(
        armies=base.armies.at[19, 19].set(8).at[19, 18].set(2)
    )
    second = base._replace(
        armies=base.armies.at[19, 19].set(5).at[19, 18].set(5)
    )
    states = jax.tree.map(lambda left, right: jnp.stack((left, right)), first, second)
    frames = E._observe_both(states)
    memories = E.M.init_from_frame(frames)
    model_config = _tiny_model_config()
    histories = E.H.init_from_frame(frames, model_config)
    inputs = E._actor_inputs_both(
        frames,
        memories,
        histories,
        states.grid_dims,
        model_config,
    )

    assert E.EVALUATION_D4_SYMMETRY == 0
    # Both physical states have the same public p0 wire frame, including the
    # same opponent totals.  Only how ten hidden armies are distributed differs.
    for leaf in jax.tree.leaves(frames):
        np.testing.assert_array_equal(leaf[0, 0], leaf[1, 0])
    for leaf in jax.tree.leaves(inputs):
        np.testing.assert_array_equal(leaf[0, 0], leaf[1, 0])
