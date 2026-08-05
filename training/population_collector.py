"""Homogeneous Stage 10 opponent-group collection.

Opponent assignments are a host-side, session-lifetime plan. Each group owns
one set of lanes and uses either shared learner weights, one two-seat
learner/opponent stack, or one routed learner/script stack. This module adds
only the required two-seat axis; canonical actor shapes are validated at the
checkpoint boundary. The group chunks are scattered back into original lane
order before PPO sees them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from generals.agents.harvester_agent import harvester_action
from generals.agents.hunter_agent import HunterAgent
from generals.core.observation import Observation
from training import collector as R
from training import features as F
from training import learner as L
from training import policy as P


POPULATION_COLLECTOR_VERSION = 2
SCRIPT_POLICY_VERSION = 2

KIND_LATEST = "latest_self"
KIND_HISTORICAL = "historical"
KIND_SCRIPTED = "scripted"

SCRIPT_EXPANDER = 1
SCRIPT_RANDOM = 2
SCRIPT_PASS = 3
SCRIPT_HUNTER = 4
SCRIPT_HARVESTER = 5
SCRIPT_NAMES = {
    "expander": SCRIPT_EXPANDER,
    "harvester": SCRIPT_HARVESTER,
    "hunter": SCRIPT_HUNTER,
    "random": SCRIPT_RANDOM,
    "pass": SCRIPT_PASS,
}

_DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_HUNTER = HunterAgent("stage10-hunter")


class RoutedPolicyParams(NamedTuple):
    """A two-seat stack whose scalar route selects actor or script."""

    actor_params: object
    route: jnp.ndarray


@dataclass(frozen=True)
class GroupedCollectorExecutables:
    """Compiled-on-first-use functions shared by homogeneous groups."""

    shared_network: Callable
    per_seat_network: Callable
    per_seat_scripted: Mapping[str, Callable]


@dataclass(frozen=True)
class PopulationRollout:
    """A lane-ordered chunk and its actor ownership/provenance."""

    chunk: R.RolloutChunk
    actor_training_mask: jnp.ndarray
    opponent_ids: tuple[str, ...]
    learner_seats: np.ndarray
    groups: tuple[dict[str, object], ...]


def _group_value(group, name: str):
    if not hasattr(group, name):
        raise TypeError(f"population group is missing {name}")
    return getattr(group, name)


def _group_lanes(group) -> np.ndarray:
    if hasattr(group, "lane_indices"):
        return np.asarray(group.lane_indices, dtype=np.int64)
    for name in ("lane_start", "lane_count"):
        if not hasattr(group, name):
            raise TypeError(
                "population group requires lane_indices or "
                "lane_start/lane_count"
            )
    start = int(group.lane_start)
    count = int(group.lane_count)
    if start < 0 or count <= 0:
        raise ValueError("group lane_start/count are invalid")
    return np.arange(start, start + count, dtype=np.int64)


def _normalize_kind(value: str) -> str:
    aliases = {
        "latest": KIND_LATEST,
        "self": KIND_LATEST,
        KIND_LATEST: KIND_LATEST,
        "archive": KIND_HISTORICAL,
        KIND_HISTORICAL: KIND_HISTORICAL,
        "script": KIND_SCRIPTED,
        KIND_SCRIPTED: KIND_SCRIPTED,
    }
    if type(value) is not str or value not in aliases:
        raise ValueError(f"unknown population group kind {value!r}")
    return aliases[value]


def stack_actor_params(learner_params, opponent_params, learner_seat: int):
    """Stack compatible learner/opponent leaves on a two-seat axis."""
    if learner_seat not in (0, 1):
        raise ValueError("learner_seat must be 0 or 1")
    if jax.tree.structure(learner_params) != jax.tree.structure(opponent_params):
        raise TypeError("learner and opponent actor trees must match")

    def stack(learner, opponent):
        learner = jnp.asarray(learner)
        opponent = jnp.asarray(opponent)
        if learner.shape != opponent.shape:
            raise ValueError(
                "learner and opponent leaves must have identical shapes"
            )
        if learner.dtype != opponent.dtype:
            raise TypeError(
                "learner and opponent leaves must have identical dtypes"
            )
        ordered = (
            (learner, opponent)
            if learner_seat == 0
            else (opponent, learner)
        )
        return jnp.stack(ordered, axis=0)

    return jax.tree.map(stack, learner_params, opponent_params)


def routed_script_params(learner_params, learner_seat: int, script: str):
    """Duplicate one validated learner tree across two explicit routes."""
    if learner_seat not in (0, 1):
        raise ValueError("learner_seat must be 0 or 1")
    if script not in SCRIPT_NAMES:
        raise ValueError(
            f"unknown scripted opponent {script!r}; "
            f"expected one of {sorted(SCRIPT_NAMES)}"
        )
    actors = jax.tree.map(
        lambda value: jnp.stack((value, value), axis=0), learner_params
    )
    routes = np.zeros((R.NUM_PLAYERS,), dtype=np.int32)
    routes[1 - learner_seat] = SCRIPT_NAMES[script]
    return RoutedPolicyParams(
        actor_params=actors,
        route=jnp.asarray(routes, dtype=jnp.int32),
    )


def _destination(value, direction: int, fill):
    """Return value at each source cell's destination for one direction."""
    dr, dc = _DIRECTIONS[direction]
    return F._shift(value, -dr, -dc, fill)


def _decoded_armies(inputs: F.ActorInputs) -> jnp.ndarray:
    """Recover the integer wire armies encoded by the frozen feature ABI."""
    army_log = inputs.planes[F.CHANNELS.index("army_log")]
    return jnp.round(
        jnp.expm1(army_log * jnp.log(jnp.float32(500.0)))
    ).astype(jnp.int32)


def _observation_from_inputs(inputs: F.ActorInputs) -> Observation:
    """Rebuild only wire-visible Observation fields for bundled JAX agents.

    No engine state enters this adapter. Known mountain/castle/general memory
    is already part of the frozen actor ABI; conjunctions inside Hunter and
    Harvester keep remembered enemy structures perspective-safe under fog.
    """
    plane = lambda name: inputs.planes[F.CHANNELS.index(name)] > 0.5
    scalar = lambda name: inputs.scalars[F.SCALARS.index(name)]
    active = inputs.active.astype(bool)
    cells = jnp.sum(active.astype(jnp.int32))
    armies = _decoded_armies(inputs)
    return Observation(
        armies=armies,
        generals=plane("own_general") | plane("enemy_general_known"),
        castles=plane("castles_known"),
        mountains=plane("mountains_known") | ~active,
        neutral_cells=plane("neutral_visible"),
        owned_cells=plane("owner_me"),
        opponent_cells=plane("owner_opp_visible"),
        fog_cells=plane("fog"),
        structures_in_fog=plane("structure_in_fog"),
        owned_land_count=jnp.round(scalar("my_land_frac") * cells).astype(
            jnp.int32
        ),
        owned_army_count=jnp.round(
            jnp.expm1(
                scalar("my_army_log") * jnp.log(jnp.float32(2000.0))
            )
        ).astype(jnp.int32),
        opponent_land_count=jnp.round(
            scalar("opp_land_frac") * cells
        ).astype(jnp.int32),
        opponent_army_count=jnp.round(
            jnp.expm1(
                scalar("opp_army_log") * jnp.log(jnp.float32(2000.0))
            )
        ).astype(jnp.int32),
        timestep=jnp.round(
            scalar("turn_frac") * jnp.float32(F.TOTAL_TURNS)
        ).astype(jnp.int32),
    )


def _expander_action(inputs: F.ActorInputs):
    """Exact device mirror of Stage 7's bundled Python/C++ expander."""
    move_mask = inputs.move_mask8[: P.NUM_DIRECTIONS]
    owner_me = inputs.planes[F.CHANNELS.index("owner_me")] > 0.5
    owner_opp = inputs.planes[F.CHANNELS.index("owner_opp_visible")] > 0.5
    neutral = inputs.planes[F.CHANNELS.index("neutral_visible")] > 0.5
    structure_in_fog = (
        inputs.planes[F.CHANNELS.index("structure_in_fog")] > 0.5
    )
    armies = _decoded_armies(inputs)

    scores = []
    legal = []
    for direction in range(P.NUM_DIRECTIONS):
        dest_me = _destination(owner_me, direction, False)
        dest_opp = _destination(owner_opp, direction, False)
        dest_neutral = _destination(neutral, direction, False)
        dest_army = _destination(armies, direction, jnp.int32(0))
        dest_hidden_structure = _destination(
            structure_in_fog, direction, False
        )
        direction_legal = move_mask[direction] & ~dest_hidden_structure
        captures = armies > dest_army + jnp.int32(1)
        expansion = ~dest_me & (dest_opp | dest_neutral)
        score = armies.astype(jnp.float32)
        score = jnp.where(expansion, score * jnp.float32(10.0), score)
        score = jnp.where(dest_opp, score * jnp.float32(2.0), score)
        legal.append(direction_legal)
        scores.append(
            jnp.where(
                direction_legal & captures,
                score,
                jnp.float32(0.0),
            )
        )
    # The bundled implementation scans row, then column, then direction.
    # Flatten in that order for both score ties and the no-capture fallback.
    scored_flat = jnp.stack(scores, axis=-1).reshape(-1)
    legal_flat = jnp.stack(legal, axis=-1).reshape(-1)
    has_scored = jnp.any(scored_flat > 0.0)
    has_legal = jnp.any(legal_flat)
    selected_row_major = jnp.where(
        has_scored,
        jnp.argmax(scored_flat),
        jnp.argmax(legal_flat),
    )
    direction = selected_row_major % P.NUM_DIRECTIONS
    site = selected_row_major // P.NUM_DIRECTIONS
    selected = direction * armies.size + site
    move = P.encode_action(
        P.TYPE_MOVE,
        selected,
        inputs.build_mask.shape[0],
        inputs.build_mask.shape[1],
    )
    passed = P.encode_action(
        P.TYPE_PASS,
        0,
        inputs.build_mask.shape[0],
        inputs.build_mask.shape[1],
    )
    return jnp.where(has_legal, move, passed), jnp.float32(0.0)


def _random_action(inputs: F.ActorInputs, key):
    legal = inputs.move_mask8.reshape(-1)
    count = jnp.sum(legal.astype(jnp.int32))
    safe = legal | ((count == 0) & (jnp.arange(legal.size) == 0))
    logits = jnp.where(safe, jnp.float32(0.0), -jnp.inf)
    selected = jax.random.categorical(key, logits).astype(jnp.int32)
    move = P.encode_action(
        P.TYPE_MOVE,
        selected,
        inputs.build_mask.shape[0],
        inputs.build_mask.shape[1],
    )
    passed = P.encode_action(
        P.TYPE_PASS,
        0,
        inputs.build_mask.shape[0],
        inputs.build_mask.shape[1],
    )
    action = jnp.where(count > 0, move, passed)
    log_prob = jnp.where(
        count > 0,
        -jnp.log(count.astype(jnp.float32)),
        jnp.float32(0.0),
    )
    return action, log_prob


def _pass_action(inputs: F.ActorInputs):
    return (
        P.encode_action(
            P.TYPE_PASS,
            0,
            inputs.build_mask.shape[0],
            inputs.build_mask.shape[1],
        ),
        jnp.float32(0.0),
    )


def _hunter_action(inputs: F.ActorInputs, key):
    return (
        _HUNTER.act(_observation_from_inputs(inputs), key),
        jnp.float32(0.0),
    )


def _harvester_action(inputs: F.ActorInputs, key):
    return (
        harvester_action(key, _observation_from_inputs(inputs)),
        jnp.float32(0.0),
    )


def _checked_script_action(action, inputs: F.ActorInputs):
    """Return a canonical pass for any malformed or illegal script action."""
    height, width = inputs.build_mask.shape
    decoded = P.decode_action(action, height, width)
    move_flat = inputs.move_mask8.reshape(-1)
    build_flat = inputs.build_mask.reshape(-1)
    move_legal = move_flat[
        jnp.clip(decoded.conditional_index, 0, move_flat.size - 1)
    ]
    build_legal = build_flat[
        jnp.clip(decoded.conditional_index, 0, build_flat.size - 1)
    ]
    legal = decoded.valid & jnp.where(
        decoded.action_type == P.TYPE_MOVE,
        move_legal,
        jnp.where(
            decoded.action_type == P.TYPE_BUILD,
            build_legal,
            decoded.action_type == P.TYPE_PASS,
        ),
    )
    passed = P.encode_action(P.TYPE_PASS, 0, height, width)
    canonical = jnp.where(decoded.action_type == P.TYPE_PASS, passed, action)
    return jnp.where(legal, canonical, passed), legal


def scripted_action_by_name(script: str, inputs: F.ActorInputs, key):
    """Apply a host-selected script without tracing unrelated policies."""
    if script == "expander":
        action, log_prob = _expander_action(inputs)
    elif script == "random":
        action, log_prob = _random_action(inputs, key)
    elif script == "pass":
        action, log_prob = _pass_action(inputs)
    elif script == "hunter":
        action, log_prob = _hunter_action(inputs, key)
    elif script == "harvester":
        action, log_prob = _harvester_action(inputs, key)
    else:
        raise ValueError(
            f"unknown scripted opponent {script!r}; "
            f"expected one of {sorted(SCRIPT_NAMES)}"
        )
    action, valid = _checked_script_action(action, inputs)
    return action, log_prob, valid


def scripted_action(route, inputs: F.ActorInputs, key):
    """Apply one script, returning a fail-safe action, log-prob, and validity."""
    route = jnp.asarray(route)
    if route.shape != ():
        raise ValueError("script route must be a scalar")
    if not jnp.issubdtype(route.dtype, jnp.integer):
        raise TypeError("script route must use an integer dtype")
    route = route.astype(jnp.int32)
    route_valid = (route >= 1) & (route <= len(SCRIPT_NAMES))
    script_index = jnp.clip(
        route - jnp.int32(1),
        jnp.int32(0),
        jnp.int32(len(SCRIPT_NAMES) - 1),
    )
    action, log_prob = jax.lax.switch(
        script_index,
        (
            lambda operand: _expander_action(operand[0]),
            lambda operand: _random_action(operand[0], operand[1]),
            lambda operand: _pass_action(operand[0]),
            lambda operand: _hunter_action(operand[0], operand[1]),
            lambda operand: _harvester_action(operand[0], operand[1]),
        ),
        (inputs, key),
    )
    action, valid = _checked_script_action(action, inputs)
    passed = P.encode_action(
        P.TYPE_PASS, 0, inputs.build_mask.shape[0], inputs.build_mask.shape[1]
    )
    return (
        jnp.where(route_valid, action, passed),
        jnp.where(route_valid, log_prob, jnp.float32(0.0)),
        valid & route_valid,
    )


def make_routed_policy_apply(config: L.PPOConfig, script: str):
    """Return one adapter that routes each seat to learner or script."""
    if script not in SCRIPT_NAMES:
        raise ValueError(
            f"unknown scripted opponent {script!r}; "
            f"expected one of {sorted(SCRIPT_NAMES)}"
        )
    learner_apply = L.make_policy_apply(config)
    expected_route = jnp.int32(SCRIPT_NAMES[script])

    def apply(params: RoutedPolicyParams, inputs, key):
        learner_action, learner_log_prob = learner_apply(
            params.actor_params, inputs, key
        )
        script_action, script_log_prob, _ = scripted_action_by_name(
            script, inputs, key
        )
        use_learner = params.route == 0
        route_valid = use_learner | (params.route == expected_route)
        passed = P.encode_action(
            P.TYPE_PASS,
            0,
            inputs.build_mask.shape[0],
            inputs.build_mask.shape[1],
        )
        selected_action = jnp.where(
            use_learner, learner_action, script_action
        )
        return (
            jnp.where(route_valid, selected_action, passed),
            jnp.where(
                route_valid,
                jnp.where(
                    use_learner, learner_log_prob, script_log_prob
                ),
                jnp.float32(0.0),
            ).astype(jnp.float32),
        )

    return apply


def make_grouped_collector(
    env,
    rollout_length: int,
    config: L.PPOConfig,
    *,
    curriculum_config=None,
) -> GroupedCollectorExecutables:
    """Build the three Stage 10 homogeneous collector routes."""
    if not isinstance(config, L.PPOConfig):
        raise TypeError("config must be a PPOConfig")
    common = {
        "critic_apply": L.make_critic_apply(config),
        "truncation_bootstrap_capacity": (
            config.truncation_bootstrap_capacity
        ),
        "curriculum_config": curriculum_config,
    }
    network_apply = L.make_policy_apply(config)
    return GroupedCollectorExecutables(
        shared_network=R.make_rollout_chunk(
            env,
            rollout_length,
            policy_apply=network_apply,
            actor_params_mode=R.ACTOR_PARAMS_SHARED,
            **common,
        ),
        per_seat_network=R.make_rollout_chunk(
            env,
            rollout_length,
            policy_apply=network_apply,
            actor_params_mode=R.ACTOR_PARAMS_PER_SEAT,
            **common,
        ),
        per_seat_scripted={
            script: R.make_rollout_chunk(
                env,
                rollout_length,
                policy_apply=make_routed_policy_apply(config, script),
                actor_params_mode=R.ACTOR_PARAMS_PER_SEAT,
                **common,
            )
            for script in SCRIPT_NAMES
        },
    )


def _merge_group_chunks(
    initial_state: R.CollectorState,
    lane_groups: tuple[np.ndarray, ...],
    chunks: tuple[R.RolloutChunk, ...],
) -> R.RolloutChunk:
    batch_size = R._validate_collector_state(initial_state)
    if not chunks:
        raise ValueError("population collection requires at least one group")
    final_state = initial_state
    for lanes, chunk in zip(lane_groups, chunks, strict=True):
        final_state = R.replace_collector_lanes(
            final_state, lanes, chunk.final_state
        )

    def merge_time_leaves(*leaves):
        first = leaves[0]
        if first.ndim < 2:
            raise ValueError("rollout step leaves must have leading (T,B)")
        output = jnp.zeros(
            (first.shape[0], batch_size, *first.shape[2:]),
            dtype=first.dtype,
        )
        for lanes, leaf in zip(lane_groups, leaves, strict=True):
            if (
                leaf.shape[0] != first.shape[0]
                or leaf.shape[1] != len(lanes)
                or leaf.shape[2:] != first.shape[2:]
                or leaf.dtype != first.dtype
            ):
                raise ValueError("group rollout step leaves are incompatible")
            output = output.at[:, lanes].set(leaf)
        return output

    def merge_final_leaves(*leaves):
        first = leaves[0]
        if first.ndim < 1:
            raise ValueError("final value leaves must have a batch axis")
        output = jnp.zeros(
            (batch_size, *first.shape[1:]), dtype=first.dtype
        )
        for lanes, leaf in zip(lane_groups, leaves, strict=True):
            if (
                leaf.shape[0] != len(lanes)
                or leaf.shape[1:] != first.shape[1:]
                or leaf.dtype != first.dtype
            ):
                raise ValueError("group final-value leaves are incompatible")
            output = output.at[lanes].set(leaf)
        return output

    steps = jax.tree.map(
        merge_time_leaves, *(chunk.steps for chunk in chunks)
    )
    final_values = jax.tree.map(
        merge_final_leaves, *(chunk.final_values for chunk in chunks)
    )
    return R.RolloutChunk(
        final_state=final_state,
        steps=steps,
        final_values=final_values,
    )


def collect_population_rollout(
    executables: GroupedCollectorExecutables,
    groups,
    *,
    learner_params,
    archived_params: Mapping[str, object],
    critic_params,
    collector_state: R.CollectorState,
    pool,
    runtime=None,
) -> PopulationRollout:
    """Collect fixed groups and restore the original global lane order."""
    if not isinstance(executables, GroupedCollectorExecutables):
        raise TypeError(
            "executables must be a GroupedCollectorExecutables"
        )
    batch_size = R._validate_collector_state(collector_state)
    supplied_plan = groups if hasattr(groups, "groups") else None
    groups = tuple(groups.groups if supplied_plan is not None else groups)
    if not groups:
        raise ValueError("population plan must contain at least one group")
    archived_params = dict(archived_params)
    seen = np.zeros((batch_size,), dtype=bool)
    opponent_ids = [""] * batch_size
    learner_seats = np.full((batch_size,), -2, dtype=np.int8)
    actor_mask = np.zeros((batch_size, R.NUM_PLAYERS), dtype=bool)
    lane_groups = []
    chunks = []
    group_records = []

    for group in groups:
        kind = _normalize_kind(_group_value(group, "kind"))
        lanes = _group_lanes(group)
        if lanes.ndim != 1 or lanes.size == 0:
            raise ValueError("group lane_indices must be a nonempty vector")
        if np.any((lanes < 0) | (lanes >= batch_size)):
            raise ValueError("group lane_indices are outside the batch")
        if np.unique(lanes).size != lanes.size or np.any(seen[lanes]):
            raise ValueError("population groups must not overlap")
        seen[lanes] = True
        selected = R.select_collector_lanes(collector_state, lanes)

        if kind == KIND_LATEST:
            raw_opponent_id = _group_value(group, "opponent_id")
            if raw_opponent_id not in (None, "latest", "latest_self"):
                raise ValueError(
                    "latest-self group opponent_id must be null/latest"
                )
            opponent_id = "latest"
            learner_seat = -1
            params = learner_params
            collect = executables.shared_network
            actor_mask[lanes, :] = True
        else:
            opponent_id = str(_group_value(group, "opponent_id"))
            if not opponent_id:
                raise ValueError("group opponent_id must be nonempty")
            learner_seat = int(_group_value(group, "learner_seat"))
            if learner_seat not in (0, 1):
                raise ValueError(
                    "non-self groups require learner_seat 0 or 1"
                )
            actor_mask[lanes, learner_seat] = True
            if kind == KIND_HISTORICAL:
                if opponent_id not in archived_params:
                    raise KeyError(
                        f"archived actor parameters missing for {opponent_id}"
                    )
                params = stack_actor_params(
                    learner_params,
                    archived_params[opponent_id],
                    learner_seat,
                )
                collect = executables.per_seat_network
            else:
                script = (
                    getattr(group, "script_name", None)
                    or opponent_id.removeprefix("script:")
                )
                params = routed_script_params(
                    learner_params, learner_seat, script
                )
                if script not in executables.per_seat_scripted:
                    raise KeyError(
                        f"script collector executable missing for {script!r}"
                    )
                collect = executables.per_seat_scripted[script]

        chunk = collect(
            params,
            critic_params,
            selected,
            pool,
            runtime,
        )
        lane_groups.append(lanes)
        chunks.append(chunk)
        for lane in lanes:
            opponent_ids[int(lane)] = opponent_id
            learner_seats[int(lane)] = learner_seat
        group_records.append(
            {
                "kind": kind,
                "opponent_id": opponent_id,
                "learner_seat": learner_seat,
                "lanes": int(lanes.size),
            }
        )

    if not np.all(seen):
        raise ValueError(
            "population groups must partition every collector lane; "
            f"missing={np.flatnonzero(~seen).tolist()}"
        )
    if supplied_plan is not None and hasattr(supplied_plan, "trainable_mask"):
        planned_mask = np.asarray(supplied_plan.trainable_mask, dtype=bool)
        if planned_mask.shape != actor_mask.shape:
            raise ValueError(
                "population plan trainable_mask has the wrong shape"
            )
        if not np.array_equal(planned_mask, actor_mask):
            raise ValueError(
                "population plan trainable_mask disagrees with group routing"
            )
    chunk = _merge_group_chunks(
        collector_state, tuple(lane_groups), tuple(chunks)
    )
    return PopulationRollout(
        chunk=chunk,
        actor_training_mask=jnp.asarray(actor_mask, dtype=bool),
        opponent_ids=tuple(opponent_ids),
        learner_seats=learner_seats,
        groups=tuple(group_records),
    )
