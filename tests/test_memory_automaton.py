"""Golden tests for the wire encoding and the observation-memory automaton.

These are the JAX/C++ parity contract (training/memory.py docstring). The
C++ agent must reproduce every behaviour pinned here, replaying the same
frames; the recorded-frame goldens for the C++ side will be generated from
these scenarios.

Covers: wire parity against competition/protocol.py (oracle), frame-0
mountain derivation (incl. fogged-general exclusion), plain→built-castle
under fog, castle capture, last-seen aging, auto-reset re-init,
continuation snapshot/resume, and D4 equivariance of the whole automaton.
"""
import ast
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from generals import GeneralsEnv
from generals.agents import RandomAgent
from generals.core import game
from generals.modifiers import build_castles as bc

from training import features as F
from training import memory as M
from training import network as N
from training import policy as P
from training import wire as W
from training.symmetry import NUM_SYMS, transform_spatial_tree

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "competition"))
import protocol  # noqa: E402  (competition/ is not a package)


# ---------------------------------------------------------------- helpers

def board(size=8, mountains=(), castles=(), time=0):
    """P0 general at (0,0), P1 general at the opposite rectangle corner."""
    height, width = size if isinstance(size, tuple) else (size, size)
    grid = jnp.zeros((height, width), dtype=jnp.int32)
    for i, j in mountains:
        grid = grid.at[i, j].set(-2)
    for castle in castles:
        i, j, *army = castle
        grid = grid.at[i, j].set(army[0] if army else 40)
    grid = grid.at[0, 0].set(1).at[height - 1, width - 1].set(2)
    return game.create_initial_state(grid)._replace(time=jnp.int32(time))


def give(state, player, ij, army):
    """Hand cell ij to `player` with `army` on it."""
    i, j = ij
    return state._replace(
        armies=state.armies.at[i, j].set(army),
        ownership=state.ownership.at[player, i, j].set(True),
        ownership_neutral=state.ownership_neutral.at[i, j].set(False),
    )


def take_away(state, player, ij):
    """Return cell ij to neutral."""
    i, j = ij
    return state._replace(
        armies=state.armies.at[i, j].set(0),
        ownership=state.ownership.at[player, i, j].set(False),
        ownership_neutral=state.ownership_neutral.at[i, j].set(True),
    )


def frame(state, player):
    return W.encode_wire(game.get_observation(state, player))


def rollout_frames(size=8, steps=24, seed=0, mountains=(), castles=()):
    """Random-agent rollout; returns per-step (frame_p0, frame_p1)."""
    agent = RandomAgent()
    state = board(size, mountains=mountains, castles=castles)
    key = jrandom.PRNGKey(seed)
    frames = []
    for _ in range(steps):
        obs0 = game.get_observation(state, 0)
        obs1 = game.get_observation(state, 1)
        frames.append((W.encode_wire(obs0), W.encode_wire(obs1)))
        key, k0, k1 = jrandom.split(key, 3)
        actions = jnp.stack([agent.act(obs0, k0), agent.act(obs1, k1)])
        state, _ = game.step(state, actions)
    return frames


def trees_equal(a, b) -> bool:
    return all(
        bool(jnp.array_equal(x, y))
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b))
    )


def test_actor_feature_entrypoints_require_wire_frames():
    entrypoints = {
        "build_cost_grid",
        "legal_build_mask",
        "legal_move_mask",
        "feature_planes",
        "film_scalars",
    }
    feature_tree = ast.parse(Path(F.__file__).read_text(encoding="utf-8"))
    definitions = {
        node.name: node
        for node in feature_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert entrypoints <= definitions.keys()
    for name in entrypoints:
        frame_arg = next(arg for arg in definitions[name].args.args if arg.arg == "frame")
        assert isinstance(frame_arg.annotation, ast.Name)
        assert frame_arg.annotation.id == "WireFrame"

    # Parse executable structure instead of grepping text: comments and prose
    # may discuss these boundaries, but actor code must neither reference
    # GameState nor depend on either training-only critic module.
    violations = []
    critic_modules = {"training.critic", "training.critic_features"}
    critic_names = {"critic", "critic_features"}
    for module in (F, P, N):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(
                    alias.name in critic_modules
                    or any(
                        alias.name.startswith(f"{name}.")
                        for name in critic_modules
                    )
                    for alias in node.names
                ):
                    violations.append(
                        (module.__name__, node.lineno, "critic import")
                    )
            elif isinstance(node, ast.ImportFrom):
                if any(alias.name == "GameState" for alias in node.names):
                    violations.append((module.__name__, node.lineno, "import"))
                imported_critic_module = (
                    node.module in critic_modules
                    or (
                        node.level > 0
                        and node.module in critic_names
                    )
                )
                imported_critic_name = (
                    (
                        node.module == "training"
                        or (node.level > 0 and node.module is None)
                    )
                    and any(
                        alias.name in critic_names for alias in node.names
                    )
                )
                if imported_critic_module or imported_critic_name:
                    violations.append(
                        (module.__name__, node.lineno, "critic import")
                    )
            elif isinstance(node, ast.Name) and node.id == "GameState":
                violations.append((module.__name__, node.lineno, "name"))
            elif isinstance(node, ast.Attribute) and node.attr == "GameState":
                violations.append((module.__name__, node.lineno, "attribute"))
            elif (
                isinstance(node, ast.arg)
                and isinstance(node.annotation, ast.Constant)
                and node.annotation.value == "GameState"
            ):
                violations.append((module.__name__, node.lineno, "annotation"))
    assert not violations


# ------------------------------------------------------------ wire parity

def parse_protocol_frame(text: str, H: int, W_: int):
    """Parse protocol.encode_observation output back into scalar row + grids."""
    lines = text.strip("\n").split("\n")
    scalars = np.array([int(x) for x in lines[0].split()])
    grids = np.array(
        [[int(x) for x in line.split()] for line in lines[1:]]
    ).reshape(3, H, W_)
    return scalars, grids


def assert_wire_matches_protocol(obs):
    height, width = obs.armies.shape
    scalars, grids = parse_protocol_frame(
        protocol.encode_observation(obs), height, width
    )
    wf = W.encode_wire(obs)
    ours = np.stack(
        [
            np.asarray(wf.type_grid),
            np.asarray(wf.owner_grid),
            np.asarray(wf.army_grid),
        ]
    )
    assert ours.dtype == np.int32
    assert np.array_equal(grids, ours)
    assert np.array_equal(
        scalars,
        np.array(
            [
                int(wf.turn),
                int(wf.my_land),
                int(wf.my_army),
                int(wf.opp_land),
                int(wf.opp_army),
            ]
        ),
    )
    return wf


def test_wire_matches_protocol_oracle():
    agent = RandomAgent()
    cases = (((8, 9), 2), ((18, 21), 7))
    for (height, width), seed in cases:
        state = board(
            (height, width),
            mountains=[
                (0, 1),
                (height // 2, width // 2 + 2),
                (height - 1, width - 2),
            ],
            castles=[
                (1, 1, 7),
                (height // 2, width // 2, 12),
                (height - 2, width - 2, 9),
            ],
        )
        key = jrandom.PRNGKey(seed)
        seen_types = set()
        for _ in range(8):
            for player in (0, 1):
                obs = game.get_observation(state, player)
                scalars, grids = parse_protocol_frame(
                    protocol.encode_observation(obs), height, width
                )
                wf = W.encode_wire(obs)
                ours = np.stack(
                    [
                        np.asarray(wf.type_grid),
                        np.asarray(wf.owner_grid),
                        np.asarray(wf.army_grid),
                    ]
                )
                assert ours.dtype == np.int32
                assert np.array_equal(grids, ours)
                assert np.array_equal(
                    scalars,
                    np.array(
                        [
                            int(wf.turn),
                            int(wf.my_land),
                            int(wf.my_army),
                            int(wf.opp_land),
                            int(wf.opp_army),
                        ]
                    ),
                )
                seen_types.update(int(value) for value in np.unique(ours[0]))

            obs0 = game.get_observation(state, 0)
            obs1 = game.get_observation(state, 1)
            key, k0, k1 = jrandom.split(key, 3)
            actions = jnp.stack([agent.act(obs0, k0), agent.act(obs1, k1)])
            state, _ = game.step(state, actions)

        assert seen_types == set(range(W.TYPE_STRUCTURE_IN_FOG + 1))


# -------------------------------------------------------- frame-0 mountains

def test_frame0_mountains_complete_and_general_excluded():
    mountains = [(0, 1), (2, 2), (2, 3), (5, 5), (6, 1), (0, 7)]
    state = board(10, mountains=[(m[0], m[1]) for m in mountains])
    f0 = frame(state, 0)

    mem = M.init_from_frame(f0)
    # The frame-0 rule recovers the COMPLETE mountain layout...
    assert bool(jnp.array_equal(mem.initial_mountains, state.mountains))
    assert int(f0.type_grid[0, 1]) == W.TYPE_MOUNTAIN
    assert bool(mem.initial_mountains[0, 1])
    assert int(f0.type_grid[2, 2]) == W.TYPE_STRUCTURE_IN_FOG
    assert bool(mem.initial_mountains[2, 2])
    assert int(f0.type_grid[4, 4]) == W.TYPE_FOG
    assert not bool(mem.initial_mountains[4, 4])

    # ...and cannot swallow the fogged enemy general: it renders as plain FOG.
    assert int(f0.type_grid[9, 9]) == W.TYPE_FOG
    assert not bool(mem.initial_mountains[9, 9])
    assert not bool(mem.enemy_general.any())
    assert not bool(mem.known_castles.any())
    # Own general observed: visible, owned, army recorded.
    assert int(mem.last_owner[0, 0]) == W.OWNER_ME
    assert int(mem.turns_since_seen[0, 0]) == 0
    assert bool(mem.ever_seen[0, 0])


def test_generated_competition_frame0_mountains_and_wire_oracle():
    env = GeneralsEnv(mode="competition", pool_size=16)
    pad_to = env.pad_to
    expected_dims = {
        (height, width)
        for height in range(env.min_grid_size, env.max_grid_size + 1)
        for width in range(env.min_grid_size, env.max_grid_size + 1)
    }

    for seed in (3, 17):
        pool, _ = env.reset(jrandom.PRNGKey(seed))
        seen_dims = set()
        for index in range(env.pool_size):
            state = jax.tree.map(lambda value: value[index], pool)
            height, width = (int(value) for value in state.grid_dims)
            seen_dims.add((height, width))
            assert not bool(state.castles.any())

            rows = jnp.arange(pad_to)[:, None]
            cols = jnp.arange(pad_to)[None, :]
            padding = (rows >= height) | (cols >= width)
            assert bool(jnp.all(~padding | state.mountains))

            for player in (0, 1):
                wf = assert_wire_matches_protocol(
                    game.get_observation(state, player)
                )
                mem = M.init_from_frame(wf)
                assert bool(jnp.array_equal(mem.initial_mountains, state.mountains)), (
                    seed,
                    height,
                    width,
                    player,
                )
        assert seen_dims == expected_dims


def test_init_from_frame_debug_guard_rejects_midgame_frame():
    midgame = frame(board(8, time=1), 0)

    # Production/reset paths do not inspect a device value from Python.
    with jax.enable_checks(False):
        M.init_from_frame(midgame)

    # Reference/debug runs retain the fail-fast diagnostic.
    with jax.enable_checks(True):
        with pytest.raises(ValueError, match="frame 0"):
            M.init_from_frame(midgame)


# ------------------------------------- castles: birth under fog, capture

def test_plain_becomes_built_castle_under_fog_then_captured():
    X = (0, 4)
    S1 = give(board(8, mountains=[(5, 5)]), 0, (0, 3), 5)  # X visible plain
    f1 = frame(S1, 0)
    mem = M.init_from_frame(f1)
    assert int(f1.type_grid[X]) == W.TYPE_PLAIN
    assert not bool(mem.known_castles.any())
    assert int(mem.turns_since_seen[X]) == 0

    # P0 loses (0,3); P1 builds a castle on X. X falls into fog for P0.
    S2 = take_away(S1, 0, (0, 3))
    S2 = give(S2, 1, X, 3)
    S2 = S2._replace(castles=S2.castles.at[X].set(True))
    f2 = frame(S2, 0)
    assert int(f2.type_grid[X]) == W.TYPE_STRUCTURE_IN_FOG

    mem = M.update(mem, f2)
    # Silhouette on a non-frame-0-mountain cell => built castle, even though
    # this cell was remembered as plain.
    assert bool(mem.known_castles[X])
    assert not bool(mem.initial_mountains[X])
    # The frame-0 mountain silhouette stays a mountain, not a castle.
    assert bool(mem.initial_mountains[5, 5])
    assert not bool(mem.known_castles[5, 5])
    # Fogged cells age; remembered owner/army stay at last sighting.
    assert int(mem.turns_since_seen[X]) == 1
    assert int(mem.last_owner[X]) == W.OWNER_NEUTRAL
    mem = M.update(mem, f2)
    assert int(mem.turns_since_seen[X]) == 2

    # P0 captures the castle: visible again, ownership flips in memory.
    S3 = take_away(S2, 1, X)
    S3 = give(S3, 0, X, 10)  # the castle mask itself persists through capture
    f3 = frame(S3, 0)
    assert int(f3.type_grid[X]) == W.TYPE_CASTLE

    mem = M.update(mem, f3)
    assert bool(mem.known_castles[X])
    assert int(mem.last_owner[X]) == W.OWNER_ME
    assert int(mem.last_army[X]) == 10
    assert int(mem.turns_since_seen[X]) == 0


def test_real_build_transition_discovers_castle_under_fog():
    target = (4, 4)
    scout = (4, 3)
    state = give(board(8), 0, scout, 5)
    state = give(state, 1, target, 100)
    f0 = frame(state, 0)
    mem = M.init_from_frame(f0)
    assert int(f0.type_grid[target]) == W.TYPE_PLAIN
    assert not bool(mem.known_castles[target])

    hidden = take_away(state, 0, scout)
    price = int(bc.build_cost_grid(hidden, 1)[target])
    pass_action = jnp.array([1, 0, 0, 0, 0], dtype=jnp.int32)
    build_action = jnp.array([bc.BUILD, *target, 0, 0], dtype=jnp.int32)
    built, _ = bc.step(hidden, jnp.stack([pass_action, build_action]))
    assert bool(built.castles[target])
    assert int(built.armies[target]) == 100 - price

    f1 = frame(built, 0)
    assert int(f1.type_grid[target]) == W.TYPE_STRUCTURE_IN_FOG
    mem = M.update(mem, f1)
    assert bool(mem.known_castles[target])
    assert not bool(mem.initial_mountains[target])
    assert int(mem.turns_since_seen[target]) == 1


def test_enemy_general_location_persists_after_refog():
    S1 = give(board(8), 0, (6, 7), 5)  # scout adjacent to P1's general (7,7)
    f1 = frame(S1, 0)
    mem = M.init_from_frame(f1)
    assert int(f1.type_grid[7, 7]) == W.TYPE_GENERAL
    assert bool(mem.enemy_general[7, 7])
    assert int(mem.last_owner[7, 7]) == W.OWNER_OPP

    S2 = take_away(S1, 0, (6, 7))  # lose the scout; the general re-fogs
    f2 = frame(S2, 0)
    assert int(f2.type_grid[7, 7]) == W.TYPE_FOG
    mem = M.update(mem, f2)
    assert bool(mem.enemy_general[7, 7])
    assert int(mem.last_owner[7, 7]) == W.OWNER_OPP


def test_fog_ages_without_overwriting_nonzero_last_seen_values():
    target = (0, 4)
    state = give(board(8), 0, (0, 3), 5)
    state = give(state, 1, target, 9)
    visible = frame(state, 0)

    assert int(visible.type_grid[target]) == W.TYPE_PLAIN
    assert int(visible.owner_grid[target]) == W.OWNER_OPP
    assert int(visible.army_grid[target]) == 9
    mem = M.init_from_frame(visible)

    hidden_state = take_away(state, 0, (0, 3))
    hidden = frame(hidden_state, 0)
    assert int(hidden.type_grid[target]) == W.TYPE_FOG
    assert int(hidden.owner_grid[target]) == W.OWNER_NEUTRAL
    assert int(hidden.army_grid[target]) == 0

    mem = M.update(mem, hidden)
    assert int(mem.last_owner[target]) == W.OWNER_OPP
    assert int(mem.last_army[target]) == 9
    assert int(mem.turns_since_seen[target]) == 1

    mem = M.update(mem, hidden)
    assert int(mem.last_owner[target]) == W.OWNER_OPP
    assert int(mem.last_army[target]) == 9
    assert int(mem.turns_since_seen[target]) == 2


# ------------------------------------------------- reset and continuation

def test_auto_reset_reinitialises_from_new_map():
    source = board(8, mountains=[(3, 3)])
    mem_a = M.init_from_frame(frame(source, 0))

    revealed = give(source, 0, (6, 7), 5)
    revealed = give(revealed, 1, (6, 6), 8)
    revealed = revealed._replace(castles=revealed.castles.at[6, 6].set(True))
    mem_a = M.update(mem_a, frame(revealed, 0))
    hidden = take_away(revealed, 0, (6, 7))
    mem_a = M.update(mem_a, frame(hidden, 0))
    assert bool(mem_a.known_castles[6, 6])
    assert bool(mem_a.enemy_general[7, 7])
    assert int(mem_a.turns_since_seen[7, 7]) == 1

    map_b = board(8, mountains=[(1, 6), (6, 1)])
    f0_b = frame(map_b, 0)
    fresh = M.init_from_frame(f0_b)
    kept = M.reset_or_update(fresh, mem_a, f0_b, jnp.bool_(True))
    assert trees_equal(kept, fresh)
    assert bool(jnp.array_equal(kept.initial_mountains, map_b.mountains))
    assert not bool(kept.known_castles.any())
    assert not bool(kept.enemy_general.any())

    not_reset = M.reset_or_update(fresh, mem_a, f0_b, jnp.bool_(False))
    assert trees_equal(not_reset, M.update(mem_a, f0_b))


def test_mixed_batched_reset_selects_only_reset_elements():
    old_frames = (
        frame(board(8, mountains=[(3, 3)]), 0),
        frame(board(8, mountains=[(4, 4)]), 0),
    )
    old_memories = tuple(M.init_from_frame(value) for value in old_frames)
    new_frames = (
        frame(board(8, mountains=[(1, 6)]), 0),
        frame(board(8, mountains=[(6, 1)]), 0),
    )
    fresh_memories = tuple(M.init_from_frame(value) for value in new_frames)

    batched_old = jax.tree.map(lambda *values: jnp.stack(values), *old_memories)
    batched_fresh = jax.tree.map(lambda *values: jnp.stack(values), *fresh_memories)
    batched_frame = jax.tree.map(lambda *values: jnp.stack(values), *new_frames)
    actual = M.reset_or_update(
        batched_fresh,
        batched_old,
        batched_frame,
        jnp.asarray([True, False]),
    )

    first = jax.tree.map(lambda value: value[0], actual)
    second = jax.tree.map(lambda value: value[1], actual)
    assert trees_equal(first, fresh_memories[0])
    assert trees_equal(second, M.update(old_memories[1], new_frames[1]))


def test_reset_or_update_rejects_wrong_rank_masks():
    old_frame = frame(board(8, mountains=[(3, 3)]), 0)
    new_frame = frame(board(8, mountains=[(1, 6)]), 0)
    old_mem = M.init_from_frame(old_frame)
    fresh_mem = M.init_from_frame(new_frame)

    # A (W,) mask must not silently align with an unbatched (H,W) leaf.
    with pytest.raises(ValueError, match="reset mask"):
        M.reset_or_update(
            fresh_mem, old_mem, new_frame, jnp.zeros((8,), dtype=bool)
        )

    batched_old = jax.tree.map(lambda value: jnp.stack([value, value]), old_mem)
    batched_fresh = jax.tree.map(lambda value: jnp.stack([value, value]), fresh_mem)
    batched_frame = jax.tree.map(lambda value: jnp.stack([value, value]), new_frame)
    # Conversely, a scalar mask cannot select a whole batched memory by accident.
    with pytest.raises(ValueError, match="reset mask"):
        M.reset_or_update(
            batched_fresh, batched_old, batched_frame, jnp.bool_(False)
        )


def test_continuation_snapshot_resume_matches_uninterrupted():
    frames = rollout_frames(size=8, steps=24, seed=3)
    for player in (0, 1):
        mems = [M.init_from_frame(frames[0][player])]
        for t in range(1, len(frames)):
            mems.append(M.update(mems[-1], frames[t][player]))

        # The snapshot factory observes frame 12 exactly once; resume only
        # unwraps that typed post-observation boundary.
        saved = M.update_snapshot(mems[11], frames[12][player])
        resumed_frame, resumed = M.resume(saved)
        assert trees_equal(resumed_frame, frames[12][player])
        assert trees_equal(resumed, mems[12])
        for t in range(13, len(frames)):
            resumed = M.update(resumed, frames[t][player])
            assert trees_equal(resumed, mems[t]), f"diverged at t={t}"


def test_continuation_snapshot_uses_identity_for_cache_and_static_keys():
    f0 = frame(board(8, mountains=[(3, 3)]), 0)
    first = M.init_snapshot(f0)
    second = M.init_snapshot(f0)

    assert first is not second
    assert first != second
    cache = {first: "first", second: "second"}
    assert cache[first] == "first"
    assert cache[second] == "second"
    assert len(cache) == 2

    resumed_frame, resumed_mem = jax.jit(
        M.resume, static_argnums=(0,)
    )(first)
    assert trees_equal(resumed_frame, first.frame)
    assert trees_equal(resumed_mem, first.memory)


def test_continuation_snapshot_versions_fail_closed_under_jit_and_vmap():
    f0 = frame(board(8, mountains=[(3, 3)]), 0)
    saved = M.init_snapshot(f0)
    jitted_resume = jax.jit(M.resume)
    resumed_frame, resumed_mem = jitted_resume(saved)
    assert trees_equal(resumed_frame, f0)
    assert trees_equal(resumed_mem, saved.memory)

    batched_saved = jax.tree.map(
        lambda value: jnp.stack([value, value]), saved
    )
    batched_frame, batched_mem = jax.vmap(M.resume)(batched_saved)
    expected_frame = jax.tree.map(
        lambda value: jnp.stack([value, value]), saved.frame
    )
    expected_mem = jax.tree.map(
        lambda value: jnp.stack([value, value]), saved.memory
    )
    assert trees_equal(batched_frame, expected_frame)
    assert trees_equal(batched_mem, expected_mem)

    bad_wire = M.ContinuationSnapshot(
        frame=saved.frame,
        memory=saved.memory,
        wire_abi_version=W.WIRE_ABI_VERSION + 1,
    )
    with pytest.raises(ValueError, match="wire ABI version mismatch"):
        jitted_resume(bad_wire)

    bad_memory = M.ContinuationSnapshot(
        frame=saved.frame,
        memory=saved.memory,
        memory_abi_version=M.MEMORY_ABI_VERSION + 1,
    )
    with pytest.raises(ValueError, match="memory ABI version mismatch"):
        jitted_resume(bad_memory)


# ------------------------------------------------------- D4 equivariance

def test_d4_equivariance_over_rich_rectangular_sequence():
    initial = board((8, 10), mountains=[(0, 1), (4, 5), (6, 2)])
    revealed = give(initial, 0, (6, 8), 5)
    revealed = give(revealed, 1, (6, 7), 8)
    revealed = revealed._replace(castles=revealed.castles.at[6, 7].set(True))

    captured = take_away(revealed, 1, (6, 7))
    captured = give(captured, 0, (6, 7), 10)
    captured = take_away(captured, 0, (6, 8))
    states = (initial, revealed, captured)
    frames = tuple(tuple(frame(state, player) for player in (0, 1)) for state in states)

    for s in range(NUM_SYMS):
        for player in (0, 1):
            mem_t = M.init_from_frame(transform_spatial_tree(frames[0][player], s))
            for t in range(1, len(frames)):
                mem_t = M.update(mem_t, transform_spatial_tree(frames[t][player], s))
            mem = M.init_from_frame(frames[0][player])
            for t in range(1, len(frames)):
                mem = M.update(mem, frames[t][player])
            assert trees_equal(mem_t, transform_spatial_tree(mem, s)), f"s={s}"


def test_batched_wire_d4_never_rotates_multi_axis_scalars():
    single = frame(board((8, 10), mountains=[(0, 1), (4, 5)]), 0)
    batched = jax.tree.map(
        lambda value: jnp.stack(
            [jnp.stack([value, value + 1]), jnp.stack([value + 2, value + 3])]
        ),
        single,
    )

    batched_mem = M.init_from_frame(single)
    batched_mem = jax.tree.map(
        lambda value: jnp.stack(
            [jnp.stack([value, value]), jnp.stack([value, value])]
        ),
        batched_mem,
    )
    payload = {"collector": (batched, {"memory": batched_mem})}

    for s in range(NUM_SYMS):
        transformed_payload = transform_spatial_tree(payload, s)
        transformed = transformed_payload["collector"][0]
        for field in ("turn", "my_land", "my_army", "opp_land", "opp_army"):
            assert bool(jnp.array_equal(getattr(transformed, field), getattr(batched, field)))
        expected_hw = (10, 8) if s % 2 else (8, 10)
        assert transformed.type_grid.shape == (2, 2, *expected_hw)
        expected_mem = jax.tree.map(
            lambda value: transform_spatial_tree(value, s), batched_mem
        )
        actual_mem = transformed_payload["collector"][1]["memory"]
        assert trees_equal(actual_mem, expected_mem)
