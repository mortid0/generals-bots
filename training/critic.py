"""Training-only asymmetric centralized critic.

The critic deliberately has its own parameter tree and spatial trunk.  It does
not import or call the deployable actor, and its weights are never part of the
C++ export.  Privileged :class:`generals.core.game.GameState` conversion lives
in :mod:`training.critic_features`; this module only accepts the numeric
``CriticInputs`` bundle defined below.

Spatial path (NCHW activations, OIHW cross-correlation kernels):

    31x21x21 planes
      -> dense 3x3 stem, 48 channels, ReLU
      -> four residual blocks, two dense 3x3 convolutions each
         dilations 1,2,4,3; scalar FiLM after conv1
         active-masked pool-broadcast after blocks 2 and 4
      -> active-masked trunk mean/max + scalar embedding
      -> independent full-game and opening value MLPs

Both values are unbounded float32 scalars.  PPO value clipping, GAE, and the
relative weighting of critic losses belong to Stage 6 rather than this model.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jrandom


# Critic versions are training-checkpoint metadata only.  They are deliberately
# independent of every frozen wire, actor-input, action, and actor-weight ABI.
CRITIC_MODEL_VERSION = 1
CRITIC_INITIALIZATION_VERSION = 1

NUM_INPUT_PLANES = 31
NUM_INPUT_SCALARS = 16
BOARD_SIZE = 21
CHANNELS = 48
DILATIONS = (1, 2, 4, 3)
POOL_BLOCKS = (1, 3)  # zero-based: inject after residual blocks 2 and 4
SCALAR_HIDDEN = 64
SCALAR_EMBED = 32
VALUE_HIDDEN = 64
RECEPTIVE_FIELD_RADIUS = 1 + 2 * sum(DILATIONS)
RECEPTIVE_FIELD_SIZE = 2 * RECEPTIVE_FIELD_RADIUS + 1
RESIDUAL_CONV2_INIT_SCALE = (2 * len(DILATIONS)) ** -0.5


class CriticInputs(NamedTuple):
    """One learner-relative centralized-critic input."""

    planes: jnp.ndarray  # (31, 21, 21) float32
    scalars: jnp.ndarray  # (16,) float32
    active: jnp.ndarray  # (21, 21) bool


class CriticOutputs(NamedTuple):
    """Independently addressable value predictions."""

    full_value: jnp.ndarray  # () float32
    opening_value: jnp.ndarray  # () float32


class CriticTargets(NamedTuple):
    """Targets and masks for the two value heads.

    ``full_mask`` is normally true for every PPO return.  Keeping it explicit
    makes boundary-only diagnostics and empty minibatches finite.  The opening
    mask selects only samples carrying the separate short-horizon target.
    """

    full_value: jnp.ndarray
    opening_value: jnp.ndarray
    full_mask: jnp.ndarray
    opening_mask: jnp.ndarray


class CriticLosses(NamedTuple):
    total: jnp.ndarray
    full: jnp.ndarray
    opening: jnp.ndarray


class TerminalTarget(NamedTuple):
    """Exact terminal outcome and whether it is valid on this boundary."""

    value: jnp.ndarray
    valid: jnp.ndarray


def _conv_init(key, out_ch, in_ch, kernel_size, *, scale=1.0):
    std = (2.0 / (in_ch * kernel_size * kernel_size)) ** 0.5 * scale
    return {
        "w": jrandom.normal(
            key,
            (out_ch, in_ch, kernel_size, kernel_size),
            dtype=jnp.float32,
        )
        * jnp.float32(std),
        "b": jnp.zeros((out_ch,), dtype=jnp.float32),
    }


def _linear_init(key, out_dim, in_dim, *, scale=None):
    std = (2.0 / in_dim) ** 0.5 if scale is None else scale
    return {
        "w": jrandom.normal(
            key, (out_dim, in_dim), dtype=jnp.float32
        )
        * jnp.float32(std),
        "b": jnp.zeros((out_dim,), dtype=jnp.float32),
    }


def _conv(params, x, dilation=1):
    """Dense SAME-padded cross-correlation on one ``(C,H,W)`` sample."""
    kernel_size = params["w"].shape[-1]
    pad = dilation * (kernel_size - 1) // 2
    y = jax.lax.conv_general_dilated(
        x[None],
        params["w"],
        window_strides=(1, 1),
        padding=((pad, pad), (pad, pad)),
        rhs_dilation=(dilation, dilation),
        dimension_numbers=("NCHW", "OIHW", "NCHW"),
        precision=jax.lax.Precision.HIGHEST,
    )[0]
    return y + params["b"][:, None, None]


def _linear(params, x):
    return (
        jnp.dot(
            params["w"],
            x,
            precision=jax.lax.Precision.HIGHEST,
        )
        + params["b"]
    )


def init_critic(
    key,
    n_planes: int = NUM_INPUT_PLANES,
    n_scalars: int = NUM_INPUT_SCALARS,
) -> dict:
    """Initialize the standalone centralized critic in float32."""
    if n_planes != NUM_INPUT_PLANES:
        raise ValueError(
            f"critic requires {NUM_INPUT_PLANES} input planes, got {n_planes}"
        )
    if n_scalars != NUM_INPUT_SCALARS:
        raise ValueError(
            f"critic requires {NUM_INPUT_SCALARS} scalars, got {n_scalars}"
        )

    keys = iter(jrandom.split(key, 48))
    params = {
        "stem": _conv_init(next(keys), CHANNELS, n_planes, 3),
        "scalar_mlp": {
            "hidden": _linear_init(next(keys), SCALAR_HIDDEN, n_scalars),
            "out": _linear_init(next(keys), SCALAR_EMBED, SCALAR_HIDDEN),
        },
        "blocks": [],
        "heads": {},
    }

    for block_index in range(len(DILATIONS)):
        block = {
            "conv1": _conv_init(next(keys), CHANNELS, CHANNELS, 3),
            "conv2": _conv_init(
                next(keys),
                CHANNELS,
                CHANNELS,
                3,
                scale=RESIDUAL_CONV2_INIT_SCALE,
            ),
            # Start with gamma=1 and beta=0 while retaining a trainable path.
            "film": _linear_init(
                next(keys), 2 * CHANNELS, SCALAR_EMBED, scale=0.0
            ),
        }
        if block_index in POOL_BLOCKS:
            block["pool"] = _linear_init(
                next(keys), CHANNELS, 2 * CHANNELS, scale=0.0
            )
        params["blocks"].append(block)

    value_input_size = 2 * CHANNELS + SCALAR_EMBED
    for name in ("full", "opening"):
        params["heads"][name] = {
            "hidden": _linear_init(next(keys), VALUE_HIDDEN, value_input_size),
            # Small but nonzero output weights let the trunk receive gradients
            # on the first update without producing large initial values.
            "out": _linear_init(next(keys), 1, VALUE_HIDDEN, scale=0.01),
        }
    return params


def _masked_pool_stats(x, active):
    """Active-masked ``[mean(C), max(C)]`` with a finite empty fallback."""
    if x.ndim != 3:
        raise ValueError(f"pool input must have shape (C,H,W), got {x.shape}")
    if active.shape != x.shape[-2:]:
        raise ValueError(
            f"active mask must match pool spatial shape, got {active.shape} "
            f"and {x.shape[-2:]}"
        )
    active = active.astype(bool)
    count = active.sum()
    any_active = count > 0
    mask = active[None, :, :]
    mean = jnp.sum(jnp.where(mask, x, 0.0), axis=(1, 2)) / jnp.maximum(
        count, 1
    ).astype(jnp.float32)
    fallback = jnp.arange(active.size).reshape(active.shape) == 0
    max_mask = mask | ((~any_active) & fallback[None, :, :])
    maximum = jnp.max(jnp.where(max_mask, x, -jnp.inf), axis=(1, 2))
    maximum = jnp.where(any_active, maximum, 0.0)
    return jnp.concatenate([mean, maximum])


def _scalar_embedding(params, scalars):
    hidden = jax.nn.relu(_linear(params["hidden"], scalars))
    return jax.nn.relu(_linear(params["out"], hidden))


def _film(params, scalar_embedding, x):
    gamma_beta = _linear(params, scalar_embedding)
    gamma = jnp.float32(1.0) + gamma_beta[:CHANNELS]
    beta = gamma_beta[CHANNELS:]
    return x * gamma[:, None, None] + beta[:, None, None]


def _validate_inputs(inputs: CriticInputs) -> None:
    if not isinstance(inputs, CriticInputs):
        raise TypeError("critic_forward requires a training.critic.CriticInputs")
    expected_shapes = {
        "planes": (NUM_INPUT_PLANES, BOARD_SIZE, BOARD_SIZE),
        "scalars": (NUM_INPUT_SCALARS,),
        "active": (BOARD_SIZE, BOARD_SIZE),
    }
    expected_dtypes = {
        "planes": jnp.dtype(jnp.float32),
        "scalars": jnp.dtype(jnp.float32),
        "active": jnp.dtype(jnp.bool_),
    }
    for name, expected_shape in expected_shapes.items():
        value = getattr(inputs, name)
        if value.shape != expected_shape:
            raise ValueError(
                f"critic {name} must have shape {expected_shape}, got {value.shape}"
            )
        if value.dtype != expected_dtypes[name]:
            raise TypeError(
                f"critic {name} must have dtype {expected_dtypes[name]}, "
                f"got {value.dtype}"
            )


def critic_forward(params: dict, inputs: CriticInputs) -> CriticOutputs:
    """Run one critic sample; use :func:`jax.vmap` for leading batch axes."""
    _validate_inputs(inputs)
    scalar_embedding = _scalar_embedding(params["scalar_mlp"], inputs.scalars)
    x = jax.nn.relu(_conv(params["stem"], inputs.planes))

    for block_index, block in enumerate(params["blocks"]):
        hidden = _conv(
            block["conv1"], x, dilation=DILATIONS[block_index]
        )
        hidden = jax.nn.relu(
            _film(block["film"], scalar_embedding, hidden)
        )
        hidden = _conv(
            block["conv2"], hidden, dilation=DILATIONS[block_index]
        )
        x = jax.nn.relu(x + hidden)
        if "pool" in block:
            pooled = _masked_pool_stats(x, inputs.active)
            x = x + _linear(block["pool"], pooled)[:, None, None]

    value_input = jnp.concatenate(
        [_masked_pool_stats(x, inputs.active), scalar_embedding]
    )

    def head(name):
        head_params = params["heads"][name]
        hidden = jax.nn.relu(_linear(head_params["hidden"], value_input))
        return _linear(head_params["out"], hidden)[0]

    return CriticOutputs(
        full_value=head("full"),
        opening_value=head("opening"),
    )


def _masked_half_mse(prediction, target, mask):
    if prediction.shape != target.shape or prediction.shape != mask.shape:
        raise ValueError(
            "prediction, target, and mask must have identical shapes: "
            f"got {prediction.shape}, {target.shape}, and {mask.shape}"
        )
    mask = mask.astype(bool)
    count = mask.sum()
    squared_error = jnp.square(prediction - target)
    return jnp.float32(0.5) * jnp.sum(
        jnp.where(mask, squared_error, 0.0)
    ) / jnp.maximum(count, 1).astype(jnp.float32)


def critic_loss(
    outputs: CriticOutputs,
    targets: CriticTargets,
    *,
    full_weight=1.0,
    opening_weight=1.0,
) -> CriticLosses:
    """Return finite, independently masked full/opening half-MSE losses."""
    full = _masked_half_mse(
        outputs.full_value,
        targets.full_value,
        targets.full_mask,
    )
    opening = _masked_half_mse(
        outputs.opening_value,
        targets.opening_value,
        targets.opening_mask,
    )
    total = (
        jnp.asarray(full_weight, dtype=jnp.float32) * full
        + jnp.asarray(opening_weight, dtype=jnp.float32) * opening
    )
    return CriticLosses(total=total, full=full, opening=opening)


def zero_sum_consistency_loss(value0, value1, mask=None):
    """Mean squared violation of ``V_0(s) = -V_1(s)``.

    The helper is optional in Stage 4 and remains separate from
    :func:`critic_loss` so Stage 6 can schedule its coefficient explicitly.
    """
    if value0.shape != value1.shape:
        raise ValueError(
            f"opposite-perspective values must match, got {value0.shape} "
            f"and {value1.shape}"
        )
    if mask is None:
        mask = jnp.ones_like(value0, dtype=bool)
    if mask.shape != value0.shape:
        raise ValueError(
            f"consistency mask must have shape {value0.shape}, got {mask.shape}"
        )
    violation = jnp.square(value0 + value1)
    count = mask.astype(bool).sum()
    return jnp.sum(jnp.where(mask, violation, 0.0)) / jnp.maximum(
        count, 1
    ).astype(jnp.float32)


def terminal_target(terminated, winner, learner_seat) -> TerminalTarget:
    """Return the exact learner-perspective terminal target and valid mask.

    ``terminated`` must describe a true game ending, not a time-limit
    truncation.  A terminated outcome with ``winner == -1`` is the engine's
    mutual-capture/deathtouch draw and has value zero.  An ongoing or truncated
    state also carries value zero here, but ``valid`` is false so callers must
    bootstrap it rather than treating it as a terminal draw.
    """
    terminated = jnp.asarray(terminated, dtype=bool)
    winner = jnp.asarray(winner, dtype=jnp.int32)
    learner_seat = jnp.asarray(learner_seat, dtype=jnp.int32)
    won = winner == learner_seat
    lost = winner == (1 - learner_seat)
    value = won.astype(jnp.float32) - lost.astype(jnp.float32)
    return TerminalTarget(
        value=jnp.where(terminated, value, 0.0),
        valid=terminated,
    )


def transform_value_perspective(value, from_seat, to_seat):
    """Transform a zero-sum scalar value between player perspectives."""
    from_seat = jnp.asarray(from_seat, dtype=jnp.int32)
    to_seat = jnp.asarray(to_seat, dtype=jnp.int32)
    return jnp.where(from_seat == to_seat, value, -value)
