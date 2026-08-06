"""Shipping-equivalent JAX policy variants for final held-out evaluation.

This module is the non-privileged Stage 12 policy boundary.  It mirrors the
deployed C++ actor's D4 ensemble exactly: each view constructs its own masked
hierarchical distribution, move/build conditional log-probabilities are
inverse transformed, and those conditionals and the type log-probabilities are
averaged separately before greedy decoding.

The four public variants deliberately change one deployment behavior at a
time.  Tactical decisions use :mod:`training.deployment`, so this evaluator
never gains access to simulator state unavailable on the wire.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, NamedTuple

import jax
import jax.numpy as jnp

from training import deployment as D
from training import features as F
from training import network as N
from training import policy as P
from training import symmetry as S
from training import tactical as T
from training.memory import MemoryState
from training.wire import WireFrame


DEPLOYED_POLICY_VERSION = 1
SUPPORTED_ENSEMBLES = (1, 2, 4, 8)
_ENSEMBLE_SYMMETRIES: Mapping[int, tuple[int, ...]] = MappingProxyType(
    {
        1: (0,),
        2: (0, 4),
        4: (0, 1, 2, 3),
        8: tuple(range(S.NUM_SYMS)),
    }
)


@dataclass(frozen=True, slots=True)
class DeployedPolicyVariant:
    """One immutable, named final-evaluation actor configuration."""

    name: str
    ensemble: int
    build_enabled: bool
    tactical_enabled: bool

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name or self.name.strip() != self.name:
            raise ValueError("deployed policy variant name must be a clean string")
        if type(self.ensemble) is not int or self.ensemble not in SUPPORTED_ENSEMBLES:
            raise ValueError(
                "ensemble must be exactly one of "
                f"{SUPPORTED_ENSEMBLES}, got {self.ensemble!r}"
            )
        if type(self.build_enabled) is not bool:
            raise TypeError("build_enabled must be a bool")
        if type(self.tactical_enabled) is not bool:
            raise TypeError("tactical_enabled must be a bool")


FULL = DeployedPolicyVariant("full", 8, True, True)
NO_BUILD = DeployedPolicyVariant("no_build", 8, False, True)
NO_TACTICAL = DeployedPolicyVariant("no_tactical", 8, True, False)
NO_ENSEMBLE = DeployedPolicyVariant("no_ensemble", 1, True, True)
VARIANTS: Mapping[str, DeployedPolicyVariant] = MappingProxyType(
    {
        variant.name: variant
        for variant in (FULL, NO_BUILD, NO_TACTICAL, NO_ENSEMBLE)
    }
)


class DeployedPolicyDecision(NamedTuple):
    """Distribution, actions, tactical diagnostics, and fail-closed checks."""

    distribution: P.PolicyDist
    network_action: jnp.ndarray
    final_action: jnp.ndarray
    tactical: T.TacticalDecision
    tactical_applied: jnp.ndarray
    inputs_finite: jnp.ndarray
    inference_finite: jnp.ndarray
    distribution_valid: jnp.ndarray
    network_action_legal: jnp.ndarray
    final_action_legal: jnp.ndarray

    @property
    def valid(self) -> jnp.ndarray:
        return (
            self.inputs_finite
            & self.inference_finite
            & self.distribution_valid
            & self.network_action_legal
            & self.final_action_legal
        )


def ensemble_symmetries(ensemble: int) -> tuple[int, ...]:
    """Return the exact C++ symmetry subgroup for a supported ensemble size."""
    if type(ensemble) is not int or ensemble not in SUPPORTED_ENSEMBLES:
        raise ValueError(
            f"ensemble must be exactly one of {SUPPORTED_ENSEMBLES}, got {ensemble!r}"
        )
    return _ENSEMBLE_SYMMETRIES[ensemble]


def resolve_variant(
    variant: str | DeployedPolicyVariant,
) -> DeployedPolicyVariant:
    """Resolve a canonical variant name/spec and reject ad-hoc configurations."""
    if type(variant) is str:
        try:
            return VARIANTS[variant]
        except KeyError as error:
            raise ValueError(
                f"variant must be one of {tuple(VARIANTS)}, got {variant!r}"
            ) from error
    if not isinstance(variant, DeployedPolicyVariant):
        raise TypeError("variant must be a canonical name or DeployedPolicyVariant")
    canonical = VARIANTS.get(variant.name)
    if canonical != variant:
        raise ValueError("ad-hoc deployed policy variants are not permitted")
    return canonical


def _ensemble_distribution(
    params,
    inputs: F.ActorInputs,
    *,
    ensemble: int,
    build_enabled: bool,
) -> tuple[P.PolicyDist, jnp.ndarray]:
    if type(build_enabled) is not bool:
        raise TypeError("build_enabled must be a bool")

    type_logp = []
    move_logp = []
    build_logp = []
    outputs_finite = jnp.bool_(True)
    for symmetry in ensemble_symmetries(ensemble):
        transformed = S.transform_spatial_tree(inputs, symmetry)
        outputs = N.actor_forward(params, transformed)
        outputs_finite = outputs_finite & jnp.all(
            jnp.stack(
                tuple(jnp.all(jnp.isfinite(value)) for value in outputs)
            )
        )
        build_mask = (
            transformed.build_mask
            if build_enabled
            else jnp.zeros_like(transformed.build_mask)
        )
        distribution = P.make_dist(outputs, transformed.move_mask8, build_mask)
        inverse_move, inverse_build = S.inverse_transform_conditional_log_probs(
            distribution.move_site_logp,
            distribution.build_site_logp,
            symmetry,
            F.ACTOR_BOARD_SIZE,
            F.ACTOR_BOARD_SIZE,
        )
        type_logp.append(distribution.type_logp)
        move_logp.append(inverse_move)
        build_logp.append(inverse_build)

    canonical_build_mask = (
        inputs.build_mask
        if build_enabled
        else jnp.zeros_like(inputs.build_mask)
    )
    result = P.PolicyDist(
        type_logp=jnp.mean(jnp.stack(type_logp), axis=0),
        move_site_logp=jnp.mean(jnp.stack(move_logp), axis=0),
        build_site_logp=jnp.mean(jnp.stack(build_logp), axis=0),
        move_any=inputs.move_mask8.any(),
        build_any=canonical_build_mask.any(),
        move_mask_flat=inputs.move_mask8.reshape(-1),
        build_mask_flat=canonical_build_mask.reshape(-1),
        dims=(F.ACTOR_BOARD_SIZE, F.ACTOR_BOARD_SIZE),
    )
    return result, outputs_finite


def deployed_policy_distribution(
    params,
    inputs: F.ActorInputs,
    variant: str | DeployedPolicyVariant = FULL,
) -> P.PolicyDist:
    """Return the shipping-equivalent hierarchical distribution for ``variant``."""
    spec = resolve_variant(variant)
    distribution, _ = _ensemble_distribution(
        params,
        inputs,
        ensemble=spec.ensemble,
        build_enabled=spec.build_enabled,
    )
    return distribution


def _masked_head_valid(
    logp: jnp.ndarray, mask: jnp.ndarray, available: jnp.ndarray
) -> jnp.ndarray:
    finite_legal = jnp.all(jnp.where(mask, jnp.isfinite(logp), True))
    negative_infinite_illegal = jnp.all(
        jnp.where(~mask, jnp.isneginf(logp), True)
    )
    inert_empty = jnp.all(jnp.isfinite(logp) & (logp == 0))
    return jnp.where(
        available,
        finite_legal & negative_infinite_illegal,
        inert_empty,
    )


def distribution_is_valid(distribution: P.PolicyDist) -> jnp.ndarray:
    """Return a JIT-compatible scalar validation of the policy contract."""
    move_mask = distribution.move_mask_flat.astype(jnp.bool_)
    build_mask = distribution.build_mask_flat.astype(jnp.bool_)
    move_any = move_mask.any()
    build_any = build_mask.any()
    type_mask = jnp.asarray((move_any, build_any, jnp.bool_(True)))
    return (
        (distribution.move_any == move_any)
        & (distribution.build_any == build_any)
        & _masked_head_valid(
            distribution.type_logp, type_mask, jnp.bool_(True)
        )
        & _masked_head_valid(
            distribution.move_site_logp, move_mask, move_any
        )
        & _masked_head_valid(
            distribution.build_site_logp, build_mask, build_any
        )
    )


def action_is_legal(
    distribution: P.PolicyDist, action: jnp.ndarray
) -> jnp.ndarray:
    """Validate structural and exact actor-mask legality for one wire action."""
    return jnp.isfinite(P.log_prob(distribution, action))


def _bypassed_tactical(action: jnp.ndarray) -> T.TacticalDecision:
    return T.TacticalDecision(
        action=jnp.asarray(action, dtype=jnp.int32),
        worst_outcome=jnp.int32(T.CONTINUE),
        engaged=jnp.bool_(False),
        overrode_fallback=jnp.bool_(False),
        own_candidate_count=jnp.int32(0),
        opponent_candidate_count=jnp.int32(0),
    )


def deployed_policy_decision(
    params,
    frame: WireFrame,
    memory: MemoryState,
    seat,
    grid_dims,
    variant: str | DeployedPolicyVariant = FULL,
) -> DeployedPolicyDecision:
    """Run one greedy deployed-policy decision from wire-visible inputs only.

    The returned scalar checks are intentionally JAX values.  Batched callers
    can reduce them on device and fail the evaluation after one compact host
    transfer rather than synchronizing every turn.
    """
    spec = resolve_variant(variant)
    inputs = F.actor_inputs(frame, memory, seat, grid_dims)
    inputs_finite = jnp.all(jnp.isfinite(inputs.planes)) & jnp.all(
        jnp.isfinite(inputs.scalars)
    )
    distribution, inference_finite = _ensemble_distribution(
        params,
        inputs,
        ensemble=spec.ensemble,
        build_enabled=spec.build_enabled,
    )
    network_action = P.greedy(distribution).astype(jnp.int32)
    if spec.tactical_enabled:
        tactical = D.resolve_wire_tactical_action(
            frame,
            memory,
            seat,
            network_action,
            grid_dims,
            build_enabled=spec.build_enabled,
        )
    else:
        tactical = _bypassed_tactical(network_action)
    final_action = tactical.action.astype(jnp.int32)
    return DeployedPolicyDecision(
        distribution=distribution,
        network_action=network_action,
        final_action=final_action,
        tactical=tactical,
        tactical_applied=jnp.bool_(spec.tactical_enabled),
        inputs_finite=inputs_finite,
        inference_finite=inference_finite,
        distribution_valid=distribution_is_valid(distribution),
        network_action_legal=action_is_legal(distribution, network_action),
        final_action_legal=action_is_legal(distribution, final_action),
    )
