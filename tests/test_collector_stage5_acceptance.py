"""Stage 5 collector acceptance and validation coverage.

These tests cover the production competition-pool constructor and the real
actor/critic scan path on CPU.  Small synthetic boards keep the latter cheap;
the one comparatively expensive 32-map competition pool is shared by every
test in this module.
"""

from collections import Counter

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from generals.core import game
from generals.core.env import GeneralsEnv
from training import collector as R
from training import critic as C
from training import features as F
from training import network as N
from training import policy as P
from training import symmetry as S


CPU = jax.devices("cpu")[0]
PASS = jnp.asarray([P.ENGINE_KIND_PASS, 0, 0, 0, 0], dtype=jnp.int32)


def _stack_states(*states):
    return jax.tree.map(lambda *values: jnp.stack(values), *states)


def _small_state(*, player0_army=6):
    grid = jnp.zeros((4, 4), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[3, 3].set(2)
    state = game.create_initial_state(grid)
    return state._replace(
        armies=state.armies.at[0, 0].set(jnp.int32(player0_army))
    )


def _pass_policy(_params, _inputs, _key):
    return PASS, jnp.float32(0.0)


def _zero_critic(_params, _inputs):
    zero = jnp.float32(0.0)
    return C.CriticOutputs(full_value=zero, opening_value=zero)


@pytest.fixture(scope="module")
def competition_pool():
    with jax.default_device(CPU):
        env, pool = R.create_competition_pool(jrandom.PRNGKey(20260803), 32)
        pool = jax.tree.map(lambda value: jax.device_put(value, CPU), pool)
        jax.block_until_ready(pool)
    return env, pool


def test_competition_pool_covers_every_ordered_size_and_collects(competition_pool):
    env, pool = competition_pool

    assert env.mode == "competition"
    assert env._fixed_dims is None
    assert (env.min_grid_size, env.max_grid_size, env.pad_to) == (18, 21, 21)
    assert env.truncation == F.TOTAL_TURNS == 1200
    assert env.build_castles is True
    assert env.deathtouch_turn == 800
    assert env.pool_size == 32
    assert not bool(jnp.any(pool.castles))

    dimensions = Counter(map(tuple, np.asarray(pool.grid_dims).tolist()))
    assert set(dimensions) == set(R.COMPETITION_DIMENSIONS)
    assert set(dimensions.values()) == {2}
    assert pool.armies.shape == (32, 21, 21)

    with jax.default_device(CPU):
        state = R.initialize_from_pool(
            pool,
            jrandom.PRNGKey(17),
            num_envs=2,
            symmetries=jnp.array([0, 5], dtype=jnp.int32),
        )
        chunk = R.make_rollout_chunk(
            env,
            1,
            policy_apply=_pass_policy,
            critic_apply=_zero_critic,
        )(None, None, state, pool)
        jax.block_until_ready(chunk)

    assert chunk.steps.game_state.armies.shape == (1, 2, 21, 21)
    assert chunk.steps.actions.shape == (1, 2, 2, P.ACTION_SIZE)
    assert chunk.steps.values.full_value.shape == (1, 2, 2)
    np.testing.assert_array_equal(
        chunk.steps.actions,
        np.broadcast_to(np.asarray(PASS), chunk.steps.actions.shape),
    )
    np.testing.assert_array_equal(
        chunk.final_state.game_state.grid_dims,
        state.game_state.grid_dims,
    )
    assert all(leaf.device == CPU for leaf in jax.tree.leaves(chunk))


def test_real_actor_and_critic_run_two_cpu_steps_for_two_envs():
    with jax.default_device(CPU):
        pool = _stack_states(
            _small_state(player0_army=7),
            _small_state(player0_army=9),
        )
        pool = jax.tree.map(lambda value: jax.device_put(value, CPU), pool)
        env = GeneralsEnv(
            grid_dims=(4, 4),
            pool_size=2,
            truncation=20,
            build_castles=False,
            deathtouch_turn=None,
        )
        state = R.initialize_from_pool(
            pool,
            jrandom.PRNGKey(100),
            num_envs=2,
            symmetries=jnp.array([2, 7], dtype=jnp.int32),
        )
        actor_params = N.init_actor(jrandom.PRNGKey(101))
        critic_params = C.init_critic(jrandom.PRNGKey(102))
        chunk = R.make_rollout_chunk(env, 2)(
            actor_params,
            critic_params,
            state,
            pool,
        )
        jax.block_until_ready(chunk)

    assert chunk.steps.actions.shape == (2, 2, 2, P.ACTION_SIZE)
    assert chunk.steps.behavior_log_probs.shape == (2, 2, 2)
    assert chunk.steps.values.full_value.shape == (2, 2, 2)
    assert chunk.steps.values.opening_value.shape == (2, 2, 2)
    assert chunk.steps.bootstrap_values.full_value.shape == (2, 2, 2)
    assert chunk.final_values.full_value.shape == (2, 2)
    assert chunk.final_values.opening_value.shape == (2, 2)

    numeric_leaves = (
        chunk.steps.behavior_log_probs,
        chunk.steps.values.full_value,
        chunk.steps.values.opening_value,
        chunk.steps.bootstrap_values.full_value,
        chunk.steps.bootstrap_values.opening_value,
        chunk.final_values.full_value,
        chunk.final_values.opening_value,
    )
    assert all(bool(jnp.all(jnp.isfinite(value))) for value in numeric_leaves)

    decoded = jax.vmap(
        lambda action: P.decode_action(
            action, F.ACTOR_BOARD_SIZE, F.ACTOR_BOARD_SIZE
        )
    )(chunk.steps.actions.reshape((-1, P.ACTION_SIZE)))
    assert bool(jnp.all(decoded.valid))

    # Independently reconstruct and rescore one stored canonical action.
    frame = jax.tree.map(lambda value: value[0, 0, 0], chunk.steps.observations)
    memory = jax.tree.map(
        lambda value: value[0, 0, 0],
        chunk.steps.observed_memories.memory,
    )
    actor_inputs = F.actor_inputs(
        frame,
        memory,
        seat=0,
        grid_dims=chunk.steps.game_state.grid_dims[0, 0],
    )
    actor_inputs = S.transform_spatial_tree(actor_inputs, 2)
    outputs = N.actor_forward(actor_params, actor_inputs)
    distribution = P.make_dist(
        outputs,
        actor_inputs.move_mask8,
        actor_inputs.build_mask,
    )
    rescored = P.log_prob(distribution, chunk.steps.actions[0, 0, 0])
    np.testing.assert_allclose(
        rescored,
        chunk.steps.behavior_log_probs[0, 0, 0],
        rtol=1e-6,
        atol=1e-6,
    )
    assert all(leaf.device == CPU for leaf in jax.tree.leaves(chunk))


@pytest.fixture
def small_collector_context():
    with jax.default_device(CPU):
        pool = _stack_states(_small_state(), _small_state(player0_army=8))
        env = GeneralsEnv(grid_dims=(4, 4), pool_size=2, truncation=20)
        state = R.initialize_from_pool(
            pool,
            jrandom.PRNGKey(3),
            num_envs=2,
            symmetries=jnp.array([0, 1], dtype=jnp.int32),
        )
    return env, pool, state


def test_pool_size_rejects_wrong_type_rank_and_leading_axis(small_collector_context):
    _, pool, _ = small_collector_context

    with pytest.raises(TypeError, match="batched GameState"):
        R._pool_size(object())
    with pytest.raises(ValueError, match=r"shape \(pool,H,W\)"):
        R._pool_size(pool._replace(armies=pool.armies[0]))
    with pytest.raises(ValueError, match="share its leading axis"):
        R._pool_size(pool._replace(time=pool.time[:1]))


def test_collector_state_validation_rejects_type_shape_and_dtype(
    small_collector_context,
):
    _, _, state = small_collector_context

    with pytest.raises(TypeError, match="must be a CollectorState"):
        R._validate_collector_state(object())

    wrong_observations = state.observations._replace(
        type_grid=state.observations.type_grid[..., :-1, :]
    )
    with pytest.raises(ValueError, match="observation type_grid"):
        R._validate_collector_state(
            state._replace(observations=wrong_observations)
        )

    with pytest.raises(ValueError, match="rng_keys must have leading shape B"):
        R._validate_collector_state(
            state._replace(rng_keys=state.rng_keys[:1])
        )

    with pytest.raises(ValueError, match="legacy rng_keys must have shape"):
        R._validate_collector_state(
            state._replace(
                rng_keys=jnp.zeros((2, 3), dtype=jnp.uint32)
            )
        )

    with pytest.raises(TypeError, match="legacy rng_keys must have dtype uint32"):
        R._validate_collector_state(
            state._replace(rng_keys=state.rng_keys.astype(jnp.int32))
        )

    typed_keys = jrandom.split(jrandom.key(41), 2)
    assert R._validate_collector_state(
        state._replace(rng_keys=typed_keys)
    ) == 2
    with pytest.raises(ValueError, match="typed rng_keys must have shape"):
        R._validate_collector_state(
            state._replace(rng_keys=typed_keys[:, None])
        )

    with pytest.raises(TypeError, match="symmetries must have dtype int32"):
        R._validate_collector_state(
            state._replace(symmetries=state.symmetries.astype(jnp.float32))
        )


@pytest.mark.parametrize(
    ("mutate", "error", "message"),
    (
        (
            lambda state: state._replace(game_state=object()),
            TypeError,
            "game_state must be a batched GameState",
        ),
        (
            lambda state: state._replace(
                game_state=state.game_state._replace(
                    armies=state.game_state.armies[0]
                )
            ),
            ValueError,
            r"armies must have shape \(B,H,W\)",
        ),
        (
            lambda state: state._replace(
                game_state=jax.tree.map(
                    lambda value: value[:0], state.game_state
                )
            ),
            ValueError,
            "batch must contain at least one game",
        ),
        (
            lambda state: state._replace(
                game_state=state.game_state._replace(
                    time=state.game_state.time[:1]
                )
            ),
            ValueError,
            "game-state leaf must share the batch axis",
        ),
        (
            lambda state: state._replace(
                observations=state.observations._replace(
                    turn=state.observations.turn[:, :1]
                )
            ),
            ValueError,
            "observation turn must have shape",
        ),
        (
            lambda state: state._replace(observed_memories=object()),
            TypeError,
            "memories must be ObservedMemories",
        ),
        (
            lambda state: state._replace(
                observed_memories=state.observed_memories._replace(
                    observed_turns=state.observed_memories.observed_turns[:, :1]
                )
            ),
            ValueError,
            "memory turns must have shape",
        ),
        (
            lambda state: state._replace(
                observed_memories=state.observed_memories._replace(
                    memory=state.observed_memories.memory._replace(
                        initial_mountains=(
                            state.observed_memories.memory.initial_mountains[
                                ..., :-1, :
                            ]
                        )
                    )
                )
            ),
            ValueError,
            "memory initial_mountains must have shape",
        ),
        (
            lambda state: state._replace(
                symmetries=state.symmetries[:, None]
            ),
            ValueError,
            "symmetries must have shape",
        ),
        (
            lambda state: state._replace(
                episode_ids=state.episode_ids[:1]
            ),
            ValueError,
            "episode_ids must have shape",
        ),
        (
            lambda state: state._replace(
                episode_steps=state.episode_steps[:, None]
            ),
            ValueError,
            "episode_steps must have shape",
        ),
        (
            lambda state: state._replace(
                symmetries=state.symmetries.at[1].set(S.NUM_SYMS)
            ),
            ValueError,
            r"symmetries must contain values in \[0, 7\]",
        ),
        (
            lambda state: state._replace(
                episode_ids=state.episode_ids.astype(jnp.int16)
            ),
            TypeError,
            "episode_ids must have dtype int32",
        ),
        (
            lambda state: state._replace(
                episode_steps=state.episode_steps.astype(jnp.int16)
            ),
            TypeError,
            "episode_steps must have dtype int32",
        ),
    ),
    ids=(
        "game-state-type",
        "game-state-rank",
        "empty-batch",
        "game-state-leading-axis",
        "observation-scalar-shape",
        "memories-type",
        "memory-turn-shape",
        "memory-grid-shape",
        "symmetry-vector-shape",
        "episode-id-vector-shape",
        "episode-step-vector-shape",
        "symmetry-range",
        "episode-id-dtype",
        "episode-step-dtype",
    ),
)
def test_collector_state_validation_rejects_remaining_categories(
    small_collector_context,
    mutate,
    error,
    message,
):
    _, _, state = small_collector_context

    with pytest.raises(error, match=message):
        R._validate_collector_state(mutate(state))


def test_environment_metadata_normalization_rejects_mutable_values():
    assert R._normalize_environment_value(
        (np.int32(7), (np.float32(1.5), None, True, "competition"))
    ) == (7, (1.5, None, True, "competition"))

    with pytest.raises(TypeError, match="scalar/tuple values"):
        R._normalize_environment_value([1, 2])


def test_collector_step_rejects_environment_pool_size_mismatch(
    small_collector_context,
):
    _, pool, state = small_collector_context
    mismatched_env = GeneralsEnv(
        grid_dims=(4, 4), pool_size=3, truncation=20
    )

    with pytest.raises(ValueError, match="pool size must match"):
        R.collector_step(mismatched_env, None, None, pool, state)
