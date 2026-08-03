"""Stage 4 paired hidden-state identifiability and training-path smoke test.

This is an acceptance diagnostic, not a throughput benchmark and not evidence
of value accuracy on real self-play.  Each D4-related pair starts from two
valid, learner-indistinguishable turn-800 states.  Opponent army counts 3 and 1
are swapped between a hidden two-step threat and a hidden far cell, preserving
all learner wire grids and global totals.  Scripted legal continuations produce
opposite terminal outcomes: the strong nearby threat touches the learner's
general first, while the weak nearby threat stalls and the learner touches the
opponent general one turn later.

The privileged critic and a same-architecture fog-only critic receive the same
initial parameters and optimizer schedule.  Within every pair, fog inputs and
targets are respectively identical and opposite, so deterministic fog-only
raw MSE has an algebraic floor of 1.0.  The gate verifies only that the
centralized critic's interface exposes the hidden-state signal and that the
forward/loss/optimizer path can interpolate these 16 in-sample points.  It is
not a capacity, sample-efficiency, or held-out-generalization result.
"""
import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--privileged-threshold", type=float, default=0.10)
    parser.add_argument("--ratio-threshold", type=float, default=0.10)
    parser.add_argument("--fog-floor", type=float, default=0.95)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.steps < 1:
        raise ValueError("--steps must be positive")

    import jax
    import jax.numpy as jnp
    import jax.random as jrandom
    import optax

    from generals.core import game
    from generals.modifiers import deathtouch
    from training import critic as C
    from training import critic_features as CF
    from training import features as F
    from training import memory as M
    from training import symmetry as S
    from training import wire as W

    size = 10
    base_general0 = (2, 2)
    base_general1 = (7, 7)
    base_path0 = ((7, 4), (7, 5), (7, 6), (7, 7))
    base_path1 = ((4, 2), (3, 2), (2, 2))
    base_far = (0, 9)

    def transform_coord(coord, symmetry):
        row, col = S.transform_coords(
            coord[0], coord[1], symmetry, size, size
        )
        return int(row), int(col)

    def direction(source, destination):
        delta = (
            destination[0] - source[0],
            destination[1] - source[1],
        )
        return ((-1, 0), (1, 0), (0, -1), (0, 1)).index(delta)

    def give(state, player, coord, army):
        row, col = coord
        return state._replace(
            armies=state.armies.at[row, col].set(army),
            ownership=state.ownership.at[player, row, col].set(True),
            ownership_neutral=state.ownership_neutral.at[row, col].set(False),
        )

    def move(source, destination):
        return jnp.asarray(
            [0, source[0], source[1], direction(source, destination), 0],
            dtype=jnp.int32,
        )

    pass_action = jnp.asarray([1, 0, 0, 0, 0], dtype=jnp.int32)

    def observation_memory(state, player):
        wire = W.encode_wire(game.get_observation(state, player))
        # This constructed continuation has no historical discoveries beyond
        # its current frame.  A turn-zero copy satisfies the mountain-inference
        # precondition while preserving the exact current spatial observation.
        memory = M.init_from_frame(wire._replace(turn=jnp.int32(0)))
        return wire, memory

    def scenario(symmetry, strong_near):
        general0 = transform_coord(base_general0, symmetry)
        general1 = transform_coord(base_general1, symmetry)
        path0 = tuple(transform_coord(coord, symmetry) for coord in base_path0)
        path1 = tuple(transform_coord(coord, symmetry) for coord in base_path1)
        far = transform_coord(base_far, symmetry)

        grid = jnp.zeros((size, size), dtype=jnp.int32)
        grid = grid.at[general0].set(1).at[general1].set(2)
        state = game.create_initial_state(grid)._replace(time=jnp.int32(800))
        state = give(state, 0, path0[0], 4)
        state = give(state, 1, path1[0], 3 if strong_near else 1)
        state = give(state, 1, far, 1 if strong_near else 3)

        wire0, memory0 = observation_memory(state, 0)
        wire1, memory1 = observation_memory(state, 1)
        memories = CF.stack_observed_memories(
            wire0, memory0, wire1, memory1
        )
        privileged = CF.critic_inputs(state, memories, learner_seat=0)
        actor = F.actor_inputs(wire0, memory0, seat=0)
        fog_only = C.CriticInputs(
            planes=actor.planes,
            scalars=actor.scalars,
            active=actor.active,
        )

        rollout_state = state
        outcome = None
        length = 0
        for turn_index in range(3):
            action0 = move(path0[turn_index], path0[turn_index + 1])
            action1 = (
                move(path1[turn_index], path1[turn_index + 1])
                if strong_near and turn_index < 2
                else pass_action
            )
            rollout_state, info = deathtouch.step(
                rollout_state, jnp.stack([action0, action1]), turn=800
            )
            length += 1
            if bool(info.is_done):
                outcome = int(info.winner)
                break

        expected_winner = 1 if strong_near else 0
        if outcome != expected_winner:
            raise AssertionError(
                f"scripted continuation produced winner {outcome}, "
                f"expected {expected_winner} for symmetry {symmetry}, "
                f"strong_near={strong_near}"
            )
        target = -1.0 if strong_near else 1.0
        return privileged, fog_only, target, length

    privileged_samples = []
    fog_samples = []
    targets = []
    lengths = []
    for symmetry in range(S.NUM_SYMS):
        pair_fog = []
        pair_privileged = []
        pair_targets = []
        for strong_near in (True, False):
            privileged, fog_only, target, length = scenario(
                symmetry, strong_near
            )
            privileged_samples.append(privileged)
            fog_samples.append(fog_only)
            targets.append(target)
            lengths.append(length)
            pair_fog.append(fog_only)
            pair_privileged.append(privileged)
            pair_targets.append(target)

        for left, right in zip(pair_fog[0], pair_fog[1]):
            np.testing.assert_array_equal(left, right)
        np.testing.assert_array_equal(
            pair_privileged[0].active, pair_privileged[1].active
        )
        np.testing.assert_array_equal(
            pair_privileged[0].scalars, pair_privileged[1].scalars
        )
        changed_planes = set(
            np.flatnonzero(
                np.any(
                    np.asarray(pair_privileged[0].planes)
                    != np.asarray(pair_privileged[1].planes),
                    axis=(1, 2),
                )
            )
        )
        expected_changed_planes = {
            CF.CHANNELS.index("army_log_true"),
            CF.CHANNELS.index("army_linear_true"),
            CF.CHANNELS.index("opponent_memory_last_army_log"),
        }
        if changed_planes != expected_changed_planes:
            raise AssertionError(
                "unexpected privileged pair differences: "
                f"{changed_planes} != {expected_changed_planes}"
            )
        if pair_targets != [-1.0, 1.0]:
            raise AssertionError(f"unexpected paired targets: {pair_targets}")

    privileged_batch = jax.tree.map(
        lambda *values: jnp.stack(values), *privileged_samples
    )
    fog_batch = jax.tree.map(lambda *values: jnp.stack(values), *fog_samples)
    targets = jnp.asarray(targets, dtype=jnp.float32)

    def raw_mse(params, inputs):
        predictions = jax.vmap(C.critic_forward, in_axes=(None, 0))(
            params, inputs
        ).full_value
        return jnp.mean(jnp.square(predictions - targets))

    optimizer = optax.adam(args.learning_rate)
    initial_params = C.init_critic(jrandom.PRNGKey(args.seed))
    privileged_params = initial_params
    fog_params = initial_params
    privileged_opt = optimizer.init(privileged_params)
    fog_opt = optimizer.init(fog_params)

    @jax.jit
    def update_both(
        privileged_params,
        privileged_opt,
        fog_params,
        fog_opt,
    ):
        privileged_loss, privileged_grad = jax.value_and_grad(raw_mse)(
            privileged_params, privileged_batch
        )
        fog_loss, fog_grad = jax.value_and_grad(raw_mse)(fog_params, fog_batch)
        privileged_updates, privileged_opt = optimizer.update(
            privileged_grad, privileged_opt, privileged_params
        )
        fog_updates, fog_opt = optimizer.update(fog_grad, fog_opt, fog_params)
        privileged_params = optax.apply_updates(
            privileged_params, privileged_updates
        )
        fog_params = optax.apply_updates(fog_params, fog_updates)
        return (
            privileged_params,
            privileged_opt,
            fog_params,
            fog_opt,
            privileged_loss,
            fog_loss,
        )

    initial_privileged = float(raw_mse(privileged_params, privileged_batch))
    initial_fog = float(raw_mse(fog_params, fog_batch))

    compile_start = time.perf_counter()
    result = update_both(
        privileged_params,
        privileged_opt,
        fog_params,
        fog_opt,
    )
    jax.block_until_ready(result[-2])
    compile_first_seconds = time.perf_counter() - compile_start
    (
        privileged_params,
        privileged_opt,
        fog_params,
        fog_opt,
        _,
        _,
    ) = result

    fit_start = time.perf_counter()
    for _ in range(1, args.steps):
        (
            privileged_params,
            privileged_opt,
            fog_params,
            fog_opt,
            _,
            _,
        ) = update_both(
            privileged_params,
            privileged_opt,
            fog_params,
            fog_opt,
        )
    final_privileged = float(raw_mse(privileged_params, privileged_batch))
    final_fog = float(raw_mse(fog_params, fog_batch))
    jax.block_until_ready(jnp.asarray([final_privileged, final_fog]))
    fit_seconds = time.perf_counter() - fit_start
    ratio = final_privileged / max(final_fog, np.finfo(np.float32).tiny)

    print("Stage 4 paired synthetic-trajectory fit")
    print(f"backend: {jax.default_backend()}")
    print(f"device: {jax.devices()[0]}")
    print(f"seed: {args.seed}")
    print(f"trajectories: {len(targets)} (8 D4 pairs)")
    print(f"trajectory lengths: {sorted(set(lengths))} turns")
    print(f"optimizer: optax.adam lr={args.learning_rate:g}")
    print(f"steps: {args.steps}")
    print(f"compile + first update: {compile_first_seconds:.3f} s")
    print(f"remaining fit + final evaluation: {fit_seconds:.3f} s")
    print(
        f"privileged raw MSE: {initial_privileged:.8f} -> "
        f"{final_privileged:.8f}"
    )
    print(f"fog-only raw MSE: {initial_fog:.8f} -> {final_fog:.8f}")
    print(f"final privileged/fog ratio: {ratio:.8f}")
    print(
        "RESULT|"
        f"privileged_mse={final_privileged:.8f}|"
        f"fog_mse={final_fog:.8f}|"
        f"ratio={ratio:.8f}|"
        f"steps={args.steps}|"
        f"seed={args.seed}|"
        f"backend={jax.default_backend()}"
    )

    failures = []
    if not np.isfinite(final_privileged) or not np.isfinite(final_fog):
        failures.append("loss is non-finite")
    if final_privileged >= args.privileged_threshold:
        failures.append(
            f"privileged MSE {final_privileged:.6f} is not below "
            f"{args.privileged_threshold:.6f}"
        )
    if final_fog < args.fog_floor:
        failures.append(
            f"fog MSE {final_fog:.6f} fell below paired floor guard "
            f"{args.fog_floor:.6f}; hidden information may have leaked"
        )
    if ratio >= args.ratio_threshold:
        failures.append(
            f"loss ratio {ratio:.6f} is not below {args.ratio_threshold:.6f}"
        )
    if failures:
        raise SystemExit("Stage 4 synthetic-fit gate failed: " + "; ".join(failures))


if __name__ == "__main__":
    main()
