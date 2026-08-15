"""Training-only network extensions: multi-exit heads and auxiliary tree.

This module deliberately lives OUTSIDE training/lg45/network.py: that file
is contract-sealed by the frozen depth-3 parent artifact, whose adapter
re-hashes it against the live tree and fails closed on any drift.  Every
extension here composes the sealed forward pieces without changing a byte
of the deployed module.

Multi-exit deep supervision shares the deployed heads, final norms, and
local decoder across trunk exits, so supervising exits 7/9/11 adds no
parameter leaves and Stage 0's "benchmark the same tree at exits 7/9/11"
contract stays literal.  The auxiliary heads consume the same public trunk
features but live in a separate parameter tree: the deployed
45,933,583-scalar count, the native tensor traversal, and the export ABI
never see them.  They exist from the first optimizer step so the full-tree
checkpoint lineage keeps one fixed structure for the entire campaign;
individual supervision weights may be zero, annealed, or retired without
touching the tree.  Bin semantics live in training.lg45.bc_aux_labels.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jrandom

from training.lg45.history import LG45ActorInputs
from training.lg45.network import (
    LG45Outputs,
    SUPPORTED_ACTIVE_DEPTHS,
    _global_block_forward,
    _history_token,
    _linear,
    _local_decode,
    _local_encode,
    _patch_tokens,
    _policy_heads,
    _relative_attention_bias,
    _resolve_compute_dtype,
    _resolve_spec,
    _rms_norm,
    _token_type_indices,
    _validate_inputs,
    _validate_parameter_tree,
    _weight,
    named_parameters,
    value_support,
)
from training.lg45.spec import LG45Spec


class ExitForward(NamedTuple):
    """Per-exit shared-head outputs plus deepest-exit trunk features."""

    outputs: tuple  # one LG45Outputs per requested exit, shallow to deep
    local: jnp.ndarray   # (H, W, local_width) float32 at the deepest exit
    tokens: jnp.ndarray  # (tokens, model_width) float32, final-norm applied


def validate_exit_depths(exit_depths, spec: LG45Spec | None = None) -> tuple[int, ...]:
    """Return strictly increasing supported exits within the frozen trunk."""

    spec = _resolve_spec(spec)
    if type(exit_depths) is not tuple or not exit_depths:
        raise ValueError("exit_depths must be a nonempty tuple")
    for depth in exit_depths:
        if type(depth) is not int or depth not in SUPPORTED_ACTIVE_DEPTHS:
            raise ValueError(
                f"exit depths must lie in {SUPPORTED_ACTIVE_DEPTHS}, got {depth!r}"
            )
        if depth > spec.global_blocks:
            raise ValueError("exit depth exceeds the checkpoint trunk")
    if list(exit_depths) != sorted(set(exit_depths)):
        raise ValueError("exit_depths must be strictly increasing")
    return tuple(int(depth) for depth in exit_depths)


def _exit_outputs(params, tokens, local_skip, spec: LG45Spec, dtype):
    normalized = _rms_norm(tokens, params["final_global_norm"])
    local = _local_decode(params, normalized, local_skip, spec, dtype)
    move_logits, build_logits, type_logits, value_logits = _policy_heads(
        params, local, normalized, spec, dtype
    )
    probabilities = jax.nn.softmax(value_logits, axis=-1).astype(jnp.float32)
    expected_value = jnp.sum(
        probabilities * value_support(spec), dtype=jnp.float32
    )
    outputs = LG45Outputs(
        move_logits=move_logits.astype(jnp.float32),
        build_logits=build_logits.astype(jnp.float32),
        type_logits=type_logits.astype(jnp.float32),
        value_logits=value_logits.astype(jnp.float32),
        value=expected_value,
    )
    return outputs, local, normalized


def actor_forward_exits(
    params,
    inputs: LG45ActorInputs,
    spec: LG45Spec | None = None,
    *,
    exit_depths: tuple,
    compute_dtype=None,
) -> ExitForward:
    """Run one trunk pass and apply the shared heads at every listed exit.

    For a single exit this executes exactly the operation sequence of
    ``network.actor_forward`` at that active depth, so `exit_depths=(depth,)`
    reproduces the bootstrap objective bitwise.
    """

    spec = _resolve_spec(spec)
    depths = validate_exit_depths(exit_depths, spec)
    _validate_parameter_tree(params, spec)
    _validate_inputs(inputs, spec)
    dtype = _resolve_compute_dtype(compute_dtype)

    local_skip = _local_encode(params, inputs.planes, spec, dtype)
    patches = _patch_tokens(params, local_skip, spec, dtype)
    history_tokens = jnp.stack(
        tuple(
            _history_token(encoder, inputs.history[index], dtype)
            for index, encoder in enumerate(params["history_encoders"])
        )
    )
    tokens = jnp.concatenate(
        (
            patches,
            history_tokens,
            params["learned_tokens"].astype(jnp.float32),
        ),
        axis=0,
    )
    tokens = (
        tokens.astype(jnp.float32)
        + params["token_type_embeddings"][_token_type_indices(spec)].astype(
            jnp.float32
        )
    )
    relative_bias = _relative_attention_bias(params, spec)
    exit_set = frozenset(depths)
    collected = []
    deepest_local = deepest_tokens = None
    for block_index in range(depths[-1]):
        tokens = _global_block_forward(
            params["global_blocks"][block_index],
            tokens,
            relative_bias,
            spec,
            dtype,
        )
        if block_index + 1 in exit_set:
            outputs, local, normalized = _exit_outputs(
                params, tokens, local_skip, spec, dtype
            )
            collected.append(outputs)
            deepest_local, deepest_tokens = local, normalized
    return ExitForward(
        outputs=tuple(collected),
        local=deepest_local,
        tokens=deepest_tokens,
    )


AUX_HEAD_VERSION = 1
AUX_SPATIAL_HIDDEN = 128
AUX_TOKEN_HIDDEN = 256
AUX_HIDDEN_OWNER_CLASSES = 3
AUX_HIDDEN_ARMY_BINS = 8
AUX_NEXT_OWNER_CLASSES = 4
AUX_NEXT_ARMY_DELTA_BINS = 5
AUX_HORIZON_BINS = 16
AUX_MARGIN_BINS = 16
AUX_MASS_BINS = 16
AUX_ATTACK_DEFENSE_CLASSES = 3

_AUX_SPATIAL_HEADS = (
    ("hidden_owner", AUX_HIDDEN_OWNER_CLASSES),
    ("hidden_army", AUX_HIDDEN_ARMY_BINS),
    ("enemy_general", 1),
    ("opponent_cell", 1),
    ("next_owner", AUX_NEXT_OWNER_CLASSES),
    ("next_army_delta", AUX_NEXT_ARMY_DELTA_BINS),
)
_AUX_TOKEN_HEADS = (
    ("opponent_type", 3),
    ("capture_horizon", AUX_HORIZON_BINS),
    ("hostile_arrival", AUX_HORIZON_BINS),
    ("attack_margin", AUX_MARGIN_BINS),
    ("returnable_mass", AUX_MASS_BINS),
    ("stack_continuation", 1),
    ("attack_defense", AUX_ATTACK_DEFENSE_CLASSES),
)


class AuxOutputs(NamedTuple):
    """Unmasked training-only auxiliary logits for one public sample."""

    hidden_owner_logits: jnp.ndarray       # (H, W, 3) float32
    hidden_army_logits: jnp.ndarray        # (H, W, 8) float32
    enemy_general_logits: jnp.ndarray      # (H, W) float32, 441-way softmax
    opponent_cell_logits: jnp.ndarray      # (H, W) float32, 441-way softmax
    next_owner_logits: jnp.ndarray         # (H, W, 4) float32
    next_army_delta_logits: jnp.ndarray    # (H, W, 5) float32
    opponent_type_logits: jnp.ndarray      # (3,) float32
    capture_horizon_logits: jnp.ndarray    # (16,) float32
    hostile_arrival_logits: jnp.ndarray    # (16,) float32
    attack_margin_logits: jnp.ndarray      # (16,) float32
    returnable_mass_logits: jnp.ndarray    # (16,) float32
    stack_continuation_logit: jnp.ndarray  # () float32
    attack_defense_logits: jnp.ndarray     # (3,) float32


def _aux_token_width(spec: LG45Spec) -> int:
    return spec.special_tokens * spec.model_width


def init_aux_heads(key, spec: LG45Spec | None = None) -> dict:
    """Initialize the complete training-only auxiliary head tree."""

    spec = _resolve_spec(spec)
    keys = iter(jrandom.split(key, 32))
    channels = spec.local_width
    token_width = _aux_token_width(spec)
    params: dict = {
        "spatial_projection": {
            "w": _weight(
                next(keys),
                AUX_SPATIAL_HIDDEN,
                channels,
                math.sqrt(2.0 / float(channels)),
            ),
            "b": jnp.zeros((AUX_SPATIAL_HIDDEN,), dtype=jnp.float32),
        },
        "token_projection": {
            "w": _weight(
                next(keys),
                AUX_TOKEN_HIDDEN,
                token_width,
                math.sqrt(2.0 / float(token_width)),
            ),
            "b": jnp.zeros((AUX_TOKEN_HIDDEN,), dtype=jnp.float32),
        },
        "spatial_heads": {},
        "token_heads": {},
    }
    for name, outputs in _AUX_SPATIAL_HEADS:
        params["spatial_heads"][name] = {
            "w": _weight(
                next(keys),
                outputs,
                AUX_SPATIAL_HIDDEN,
                math.sqrt(1.0 / float(AUX_SPATIAL_HIDDEN)),
            ),
            "b": jnp.zeros((outputs,), dtype=jnp.float32),
        }
    for name, outputs in _AUX_TOKEN_HEADS:
        params["token_heads"][name] = {
            "w": _weight(
                next(keys),
                outputs,
                AUX_TOKEN_HIDDEN,
                math.sqrt(1.0 / float(AUX_TOKEN_HIDDEN)),
            ),
            "b": jnp.zeros((outputs,), dtype=jnp.float32),
        }
    return params


def aux_parameter_count(aux_params) -> int:
    """Count every scalar in the training-only auxiliary tree."""

    return sum(int(value.size) for _, value in named_parameters(aux_params))


def expected_aux_parameter_count(spec: LG45Spec | None = None) -> int:
    """Exact auxiliary count implied by the frozen head inventory."""

    spec = _resolve_spec(spec)
    token_width = _aux_token_width(spec)
    total = spec.local_width * AUX_SPATIAL_HIDDEN + AUX_SPATIAL_HIDDEN
    total += token_width * AUX_TOKEN_HIDDEN + AUX_TOKEN_HIDDEN
    for _, outputs in _AUX_SPATIAL_HEADS:
        total += AUX_SPATIAL_HIDDEN * outputs + outputs
    for _, outputs in _AUX_TOKEN_HEADS:
        total += AUX_TOKEN_HIDDEN * outputs + outputs
    return total


def _validate_aux_tree(aux_params) -> None:
    if not isinstance(aux_params, dict):
        raise TypeError("aux_params must be an auxiliary parameter dictionary")
    expected = {"spatial_projection", "token_projection", "spatial_heads", "token_heads"}
    if set(aux_params) != expected:
        raise ValueError("auxiliary parameter tree fields mismatch")
    if set(aux_params["spatial_heads"]) != {name for name, _ in _AUX_SPATIAL_HEADS}:
        raise ValueError("auxiliary spatial head inventory mismatch")
    if set(aux_params["token_heads"]) != {name for name, _ in _AUX_TOKEN_HEADS}:
        raise ValueError("auxiliary token head inventory mismatch")


def aux_forward(
    aux_params,
    local: jnp.ndarray,
    tokens: jnp.ndarray,
    spec: LG45Spec | None = None,
    *,
    compute_dtype=None,
) -> AuxOutputs:
    """Apply the training-only heads to deepest-exit trunk features."""

    spec = _resolve_spec(spec)
    _validate_aux_tree(aux_params)
    dtype = _resolve_compute_dtype(compute_dtype)
    board = spec.board_size
    if local.shape != (board, board, spec.local_width):
        raise ValueError("aux local features have the wrong shape")
    if tokens.shape != (spec.tokens, spec.model_width):
        raise ValueError("aux token features have the wrong shape")

    projection = aux_params["spatial_projection"]
    spatial = _linear(projection["w"], local, dtype)
    spatial = jax.nn.silu(spatial + projection["b"].astype(dtype))
    spatial_logits = {}
    for name, _ in _AUX_SPATIAL_HEADS:
        head = aux_params["spatial_heads"][name]
        value = _linear(head["w"], spatial, dtype).astype(jnp.float32)
        spatial_logits[name] = value + head["b"].astype(jnp.float32)

    special = tokens[spec.patch_tokens + spec.history_series :].reshape(-1)
    projection = aux_params["token_projection"]
    hidden = _linear(projection["w"], special, dtype)
    hidden = jax.nn.silu(hidden + projection["b"].astype(dtype))
    token_logits = {}
    for name, _ in _AUX_TOKEN_HEADS:
        head = aux_params["token_heads"][name]
        value = _linear(head["w"], hidden, dtype).astype(jnp.float32)
        token_logits[name] = value + head["b"].astype(jnp.float32)

    return AuxOutputs(
        hidden_owner_logits=spatial_logits["hidden_owner"],
        hidden_army_logits=spatial_logits["hidden_army"],
        enemy_general_logits=spatial_logits["enemy_general"][..., 0],
        opponent_cell_logits=spatial_logits["opponent_cell"][..., 0],
        next_owner_logits=spatial_logits["next_owner"],
        next_army_delta_logits=spatial_logits["next_army_delta"],
        opponent_type_logits=token_logits["opponent_type"],
        capture_horizon_logits=token_logits["capture_horizon"],
        hostile_arrival_logits=token_logits["hostile_arrival"],
        attack_margin_logits=token_logits["attack_margin"],
        returnable_mass_logits=token_logits["returnable_mass"],
        stack_continuation_logit=token_logits["stack_continuation"][0],
        attack_defense_logits=token_logits["attack_defense"],
    )


__all__ = [
    "AUX_HEAD_VERSION",
    "AuxOutputs",
    "ExitForward",
    "actor_forward_exits",
    "aux_forward",
    "aux_parameter_count",
    "expected_aux_parameter_count",
    "init_aux_heads",
    "validate_exit_depths",
]
