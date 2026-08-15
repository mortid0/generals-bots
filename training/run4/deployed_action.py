"""Public-wire deployment policy for the history-aware Run4 actor.

Run4 training samples from the raw hierarchical network distribution.  The
shipping/evaluation boundary is intentionally different: it takes the raw
greedy action and applies the frozen, bounded one-tick tactical resolver using
only the current public wire frame and persistent public-wire memory.  Keeping
that composition here prevents closed-loop evaluation from silently measuring
a weaker policy than the actor intended for deployment.

No simulator state is accepted by this module.  In particular, the resolver
cannot inspect hidden ownership or armies.  Run4 history is used only by the
network; the tactical layer remains the legacy, independently attested
``training.deployment`` adapter.
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from training import deployed_policy as legacy_deployed
from training import deployment as deployment
from training import policy
from training import tactical
from training.memory import MemoryState
from training.run4 import history
from training.run4 import network
from training.run4.config import Run4ModelConfig
from training.wire import WireFrame


# Increment whenever action composition or its public-input contract changes.
RUN4_DEPLOYED_ACTION_VERSION = 1
RUN4_DEPLOYED_ACTION_NAME = "run4-raw-greedy-plus-public-wire-tactical"


class Run4DeployedDecision(NamedTuple):
    """Raw/final actions, tactical diagnostics, and fail-closed checks."""

    distribution: policy.PolicyDist
    raw_action: jnp.ndarray
    final_action: jnp.ndarray
    tactical: tactical.TacticalDecision
    tactical_applied: jnp.ndarray
    inputs_finite: jnp.ndarray
    inference_finite: jnp.ndarray
    distribution_valid: jnp.ndarray
    raw_action_legal: jnp.ndarray
    final_action_legal: jnp.ndarray

    @property
    def valid(self) -> jnp.ndarray:
        return (
            self.inputs_finite
            & self.inference_finite
            & self.distribution_valid
            & self.raw_action_legal
            & self.final_action_legal
        )


def _bypassed_tactical(action: jnp.ndarray) -> tactical.TacticalDecision:
    return tactical.TacticalDecision(
        action=jnp.asarray(action, dtype=jnp.int32),
        worst_outcome=jnp.int32(tactical.CONTINUE),
        engaged=jnp.bool_(False),
        overrode_fallback=jnp.bool_(False),
        own_candidate_count=jnp.int32(0),
        opponent_candidate_count=jnp.int32(0),
    )


def deployed_policy_decision_from_inputs(
    params,
    inputs: history.Run4ActorInputs,
    frame: WireFrame,
    memory: MemoryState,
    seat,
    grid_dims,
    config: Run4ModelConfig,
    *,
    compute_dtype=jnp.float32,
    tactical_enabled: bool = True,
) -> Run4DeployedDecision:
    """Compose one already-constructed Run4 input with the deployed action.

    Deployment is canonically FP32 even when PPO training uses BF16 products.
    Raw-policy diagnostics may override the dtype explicitly.
    ``tactical_enabled=False`` exists only for paired raw-policy diagnostics;
    production candidate evaluation must leave it enabled.
    """
    if not isinstance(inputs, history.Run4ActorInputs):
        raise TypeError("inputs must be Run4ActorInputs")
    if not isinstance(config, Run4ModelConfig):
        raise TypeError("config must be Run4ModelConfig")
    if type(tactical_enabled) is not bool:
        raise TypeError("tactical_enabled must be bool")

    outputs = network.actor_forward(
        params, inputs, config, compute_dtype=compute_dtype
    )
    inference_finite = jnp.all(
        jnp.stack(tuple(jnp.all(jnp.isfinite(value)) for value in outputs))
    )
    distribution = policy.make_dist(
        outputs.actor, inputs.move_mask8, inputs.build_mask
    )
    raw_action = policy.greedy(distribution).astype(jnp.int32)
    if tactical_enabled:
        tactical_decision = deployment.resolve_wire_tactical_action(
            frame,
            memory,
            seat,
            raw_action,
            grid_dims,
            build_enabled=True,
        )
    else:
        tactical_decision = _bypassed_tactical(raw_action)
    final_action = tactical_decision.action.astype(jnp.int32)
    inputs_finite = (
        jnp.all(jnp.isfinite(inputs.planes))
        & jnp.all(jnp.isfinite(inputs.scalars))
        & jnp.all(jnp.isfinite(inputs.temporal))
    )
    return Run4DeployedDecision(
        distribution=distribution,
        raw_action=raw_action,
        final_action=final_action,
        tactical=tactical_decision,
        tactical_applied=jnp.bool_(tactical_enabled),
        inputs_finite=inputs_finite,
        inference_finite=inference_finite,
        distribution_valid=legacy_deployed.distribution_is_valid(distribution),
        raw_action_legal=legacy_deployed.action_is_legal(
            distribution, raw_action
        ),
        final_action_legal=legacy_deployed.action_is_legal(
            distribution, final_action
        ),
    )


def deployed_policy_decision(
    params,
    frame: WireFrame,
    memory: MemoryState,
    history_state: history.Run4HistoryState,
    seat,
    grid_dims,
    config: Run4ModelConfig,
    *,
    compute_dtype=jnp.float32,
    tactical_enabled: bool = True,
) -> Run4DeployedDecision:
    """Run the complete public-wire Run4 deployment decision."""
    inputs = history.actor_inputs(
        frame, memory, history_state, seat, grid_dims, config
    )
    return deployed_policy_decision_from_inputs(
        params,
        inputs,
        frame,
        memory,
        seat,
        grid_dims,
        config,
        compute_dtype=compute_dtype,
        tactical_enabled=tactical_enabled,
    )
