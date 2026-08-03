"""Actor network + hierarchical policy goldens.

Pins: forward shapes and finiteness, exact joint normalisation over legal
actions, sampling legality (never an illegal move/build, no builds when
none are affordable), log_prob/sample round trip, near-prior type
probabilities at init, FiLM wiring, and gradient flow end to end.
"""
import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np

from training import features as F
from training import memory as M
from training import network as N
from training import policy as P
from tests.test_features import structured_board
from tests.test_memory_automaton import frame, give


def actor_inputs(state, player=0, seat=0):
    f = frame(state, player)
    mem = M.init_from_frame(f)
    return F.actor_inputs(f, mem, seat=seat)


def make_dist(params, state, player=0):
    inputs = actor_inputs(state, player)
    out = N.actor_forward(
        params,
        inputs.planes,
        inputs.scalars,
        inputs.move_mask8,
        inputs.build_mask,
    )
    return P.make_dist(out, inputs.move_mask8, inputs.build_mask), (
        inputs.move_mask8,
        inputs.build_mask,
    )


def fresh_params(seed=0):
    return N.init_actor(jrandom.PRNGKey(seed), len(F.CHANNELS), len(F.SCALARS))


def rich_state():
    """structured_board with an affordable build site for P0."""
    state = structured_board()
    return give(state, 0, (2, 7), 90)  # far from structures: cost 35 or so


def test_forward_shapes_and_finiteness():
    params = fresh_params()
    inputs = actor_inputs(rich_state())
    out = N.actor_forward(
        params,
        inputs.planes,
        inputs.scalars,
        inputs.move_mask8,
        inputs.build_mask,
    )
    H, W = inputs.build_mask.shape
    assert out.move_logits.shape == (8, H, W)
    assert out.build_logits.shape == (H, W)
    assert out.type_logits.shape == (3,)
    for leaf in out:
        assert bool(jnp.all(jnp.isfinite(leaf)))


def test_joint_distribution_normalises_over_legal_actions():
    dist, (move_mask8, build_mask) = make_dist(fresh_params(), rich_state())
    assert bool(dist.move_any) and bool(dist.build_any)

    parts = [
        dist.type_logp[P.TYPE_MOVE] + dist.move_site_logp[dist.move_mask_flat],
        dist.type_logp[P.TYPE_BUILD] + dist.build_site_logp[dist.build_mask_flat],
        dist.type_logp[P.TYPE_PASS][None],
    ]
    total = jax.nn.logsumexp(jnp.concatenate(parts))
    assert abs(float(total)) < 1e-4


def test_sampling_is_always_legal():
    dist, (move_mask8, build_mask) = make_dist(fresh_params(1), rich_state())
    keys = jrandom.split(jrandom.PRNGKey(42), 512)
    actions, logps = jax.vmap(lambda k: P.sample(k, dist))(keys)
    actions = np.asarray(actions)
    assert bool(jnp.all(jnp.isfinite(logps)))

    m8 = np.asarray(move_mask8)
    bm = np.asarray(build_mask)
    saw = set()
    for a in actions:
        pf, r, c, d, sp = (int(x) for x in a)
        saw.add(pf)
        if pf == 0:
            assert m8[d + 4 * sp, r, c], f"illegal move {a}"
        elif pf == 2:
            assert bm[r, c], f"illegal build {a}"
        else:
            assert (pf, r, c, d, sp) == (1, 0, 0, 0, 0)
    assert 0 in saw  # moves dominate at the init prior


def test_no_builds_sampled_when_none_affordable():
    dist, _ = make_dist(fresh_params(2), structured_board())  # no 35+ plain cell
    assert not bool(dist.build_any)
    assert float(jnp.exp(dist.type_logp[P.TYPE_BUILD])) < 1e-30
    keys = jrandom.split(jrandom.PRNGKey(0), 256)
    actions, _ = jax.vmap(lambda k: P.sample(k, dist))(keys)
    assert not bool((actions[:, 0] == 2).any())


def test_log_prob_round_trip_and_illegal_actions():
    dist, _ = make_dist(fresh_params(3), rich_state())
    keys = jrandom.split(jrandom.PRNGKey(7), 128)
    actions, logps = jax.vmap(lambda k: P.sample(k, dist))(keys)
    recomputed = jax.vmap(lambda a: P.log_prob(dist, a))(actions)
    assert bool(jnp.allclose(logps, recomputed, atol=1e-5))

    # A move out of an unowned cell (9,0) is masked to ~zero probability.
    illegal = jnp.array([0, 9, 0, 0, 0], dtype=jnp.int32)
    assert float(P.log_prob(dist, illegal)) < -1e5


def test_type_prior_at_init():
    dist, _ = make_dist(fresh_params(4), rich_state())
    p = jnp.exp(dist.type_logp)
    assert 0.005 < float(p[P.TYPE_BUILD]) < 0.10
    assert float(p[P.TYPE_MOVE]) > 0.75


def test_greedy_is_legal_argmax():
    dist, (move_mask8, build_mask) = make_dist(fresh_params(5), rich_state())
    a = P.greedy(dist)
    best = float(P.log_prob(dist, a))
    # No legal action beats it.
    m8 = np.asarray(move_mask8)
    H, W = build_mask.shape
    for ch in range(8):
        for r in range(H):
            for c in range(W):
                if m8[ch, r, c]:
                    cand = jnp.array([0, r, c, ch % 4, ch // 4], dtype=jnp.int32)
                    assert float(P.log_prob(dist, cand)) <= best + 1e-6
    assert float(dist.type_logp[P.TYPE_PASS]) <= best + 1e-6


def test_film_scalars_change_logits():
    params = fresh_params(6)
    inputs = actor_inputs(rich_state())
    out0 = N.actor_forward(
        params,
        inputs.planes,
        inputs.scalars,
        inputs.move_mask8,
        inputs.build_mask,
    )
    # FiLM output layers are zero-init, so gradients (not values) prove the
    # wiring: nudge the film params and the logits must respond.
    bumped = jax.tree.map(lambda x: x, params)
    bumped["blocks"][0]["film"]["out"]["w"] = (
        params["blocks"][0]["film"]["out"]["w"] + 0.1
    )
    out1 = N.actor_forward(
        bumped,
        inputs.planes,
        inputs.scalars,
        inputs.move_mask8,
        inputs.build_mask,
    )
    assert not bool(jnp.allclose(out0.move_logits, out1.move_logits))


def test_gradients_flow_to_all_param_groups():
    params = fresh_params(7)
    inputs = actor_inputs(rich_state())

    def loss(p):
        out = N.actor_forward(
            p,
            inputs.planes,
            inputs.scalars,
            inputs.move_mask8,
            inputs.build_mask,
        )
        dist = P.make_dist(out, inputs.move_mask8, inputs.build_mask)
        action = jnp.array([1, 0, 0, 0, 0], dtype=jnp.int32)  # pass
        return -P.log_prob(dist, action) - 0.1 * P.entropies(dist).sum()

    grads = jax.grad(loss)(params)
    flat = {
        "stem": grads["stem"]["w"],
        "block0.conv1": grads["blocks"][0]["conv1"]["w"],
        "block5.conv2": grads["blocks"][5]["conv2"]["w"],
        # film.hidden sits behind the zero-init film.out, so it is
        # legitimately gradient-dead until film.out takes its first step;
        # the zero-init layers themselves must receive gradient at init.
        "film0.out": grads["blocks"][0]["film"]["out"]["w"],
        "pool1": grads["blocks"][1]["pool"]["w"],
        "move_head": grads["move_head"]["w"],
        "build_head": grads["build_head"]["w"],
        "type": grads["type_mlp"]["hidden"]["w"],
    }
    for name, g in flat.items():
        assert bool(jnp.all(jnp.isfinite(g))), name
        assert float(jnp.abs(g).max()) > 0, f"no gradient reaches {name}"
