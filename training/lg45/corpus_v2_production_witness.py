"""Actual-production-board prospective witness integration.

This engineering-only module materializes one frozen production-v1 board from
the exact split-filtered competition pool, binds it to its atomic orchestrator
group, and runs the prospective counterfactual collector on that board.  The
orchestrator remains read-only.  No binary-v3 label or admission state changes.
"""

from __future__ import annotations

from dataclasses import dataclass
import copy
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from generals.core import grid as core_grid
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_pipeline as CP
from training.lg45 import corpus_v2_bounded_oracle as B
from training.lg45 import corpus_v2_exact_subset_oracle as X
from training.lg45 import corpus_v2_generals_oracle as G
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_production_sampler as PS
from training.lg45 import corpus_v2_prospective_witness as P
from training.lg45 import corpus_v2_public_witness as W
from training.lg45 import corpus_v2_sampler_support as S
from training.lg45 import production_rollout_orchestrator as O


FORMAT = "lg45-actual-production-board-prospective-witness"
VERSION = 1
REPORT_FORMAT = "lg45-actual-production-board-witness-interval-report"
REPORT_VERSION = 1
BINDING_FORMAT = "lg45-materialized-production-group-binding"
BINDING_VERSION = 1
METADATA_MEMBER = "production_witness_metadata_json"
TARGET_ACTOR_TURNS = PS.FIRST_TRANCHE_ACTOR_TURNS
GROUP_INDEX = 0
HORIZON = 4
SHARED_PREFIX_FRAMES = 129
DECISION_TICK = SHARED_PREFIX_FRAMES - 1
MAX_TRANSITIONS_PER_CERTIFICATE = 100_000

CLASS_DECISIVE_POSITIVE = 1
CLASS_DECISIVE_NEGATIVE = 2
CLASS_AMBIGUOUS = 3
CLASS_ENDPOINT_INVALID = 4
CLASS_NAMES = {
    CLASS_DECISIVE_POSITIVE: "decisive_positive",
    CLASS_DECISIVE_NEGATIVE: "decisive_negative",
    CLASS_AMBIGUOUS: "ambiguous",
    CLASS_ENDPOINT_INVALID: "endpoint_invalid",
}


class ProductionWitnessError(RuntimeError):
    """Materialization, coupling, interval profiling, or replay fails closed."""


def _sha(value: Any) -> str:
    return CF.sha256_bytes(CF.canonical_json(value))


def _sources() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    names = (
        "generals/core/env.py",
        "generals/core/game.py",
        "generals/core/grid.py",
        "generals/modifiers/build_castles.py",
        "generals/modifiers/deathtouch.py",
        "training/lg45/corpus_pipeline.py",
        "training/lg45/corpus_v2_bounded_oracle.py",
        "training/lg45/corpus_v2_exact_subset_oracle.py",
        "training/lg45/corpus_v2_generals_oracle.py",
        "training/lg45/corpus_v2_production_sampler.py",
        "training/lg45/corpus_v2_production_witness.py",
        "training/lg45/corpus_v2_prospective_witness.py",
        "training/lg45/corpus_v2_public_witness.py",
        "training/lg45/corpus_v2_sampler_support.py",
        "training/lg45/production_rollout_orchestrator.py",
        "scripts/lg45_pilot_production_witness.py",
    )
    return {name: CF.file_sha256(root / name) for name in names}


def _state_at(states: Any, index: int):
    return jax.tree.map(lambda value: value[index], states)


def _root_config(root: Mapping[str, Any]) -> CP.CorpusConfig:
    return CP.CorpusConfig(
        seed=root["seed"],
        split="train",
        target_actor_turns=1,
        pool_size=root["pool_size"],
        topology=CP.ResourceTopology(
            reserved_logical_cpus=0,
            worker_processes=1,
            queue_depth=1,
            producer_devices=1,
        ),
        requested_platform="cpu",
    )


def _certificate_for_materialized_key(
    state: G.CompetitionContinuationState,
    key: Any,
) -> S.SamplerSupportCertificate:
    """Recover the sampler-order latent needed by the positive-measure proof."""

    truth = S._initial_truth(state, S.COMPETITION_CONFIG)
    height, width = int(truth["height"]), int(truth["width"])
    area = height * width
    config = S.COMPETITION_CONFIG
    keys = jax.random.split(jnp.asarray(key, dtype=jnp.uint32), 14)

    # build_castles strips generated neutral castles from the played state.
    # Reconstruct the latent mountain/castle draw from the exact production key
    # and then prove that carving those cells yields the materialized topology.
    number_castles = int(
        jax.random.randint(
            keys[0], (), config.min_castles, config.max_castles + 1
        )
    )
    minimum_mountains = math.floor(config.mountain_density_min * area)
    maximum_mountains = math.floor(config.mountain_density_max * area)
    number_mountains = int(
        jax.random.randint(
            keys[1], (), minimum_mountains, maximum_mountains + 1
        )
    )
    maximum_mountain_slots = min(
        area, max(1, math.ceil(config.mountain_density_max * area))
    )
    _, mountain_indices = jax.lax.top_k(
        jax.random.gumbel(keys[8], shape=(area,)),
        maximum_mountain_slots,
    )
    mountain_mask = np.zeros(area, dtype=bool)
    mountain_mask[np.asarray(mountain_indices[:number_mountains])] = True
    mountain_mask = mountain_mask.reshape(height, width)

    castle_scores = np.where(
        mountain_mask.reshape(-1),
        np.asarray(jax.random.gumbel(keys[9], shape=(area,))),
        -np.inf,
    )
    _, castle_indices = jax.lax.top_k(
        jnp.asarray(castle_scores), min(20, area)
    )
    castles_mask = np.zeros(area, dtype=bool)
    castles_mask[np.asarray(castle_indices[:number_castles])] = True
    castles_mask = castles_mask.reshape(height, width)
    played_mountains = mountain_mask & ~castles_mask
    actual_mountains = np.asarray(
        truth["mountains"][:height, :width], dtype=bool
    )
    if not np.array_equal(actual_mountains, played_mountains):
        raise ProductionWitnessError(
            "production key latent does not reconstruct the played topology"
        )

    passable = ~played_mountains
    near_castle = castles_mask.copy()
    for _ in range(6):
        near_castle = (
            np.asarray(core_grid._dilate4(jnp.asarray(near_castle))) & passable
        )
    logits = np.where(passable, np.where(near_castle, 20.0, 0.0), -np.inf)
    _, candidate_indices = jax.lax.top_k(
        jnp.asarray(logits.reshape(-1))
        + jax.random.gumbel(keys[2], shape=(area,)),
        core_grid.SPAWN_CANDIDATES,
    )
    ordered_candidates = tuple(
        (int(index) // width, int(index) % width)
        for index in np.asarray(candidate_indices)
    )
    castles = tuple(
        sorted(
            tuple(int(value) for value in row)
            for row in np.argwhere(castles_mask)
        )
    )
    certificate = S.SamplerSupportCertificate(castles, ordered_candidates)
    try:
        S.validate_sampler_support(state, certificate)
    except S.SamplerSupportError as error:
        raise ProductionWitnessError(
            "materialized production board lacks its sampler certificate"
        ) from error
    return certificate


@dataclass(frozen=True)
class MaterializedProductionGroup:
    initial_state: G.CompetitionContinuationState
    certificate: S.SamplerSupportCertificate
    source_group: Mapping[str, Any]
    binding_descriptor: Mapping[str, Any]
    binding_sha256: str
    board_generation_seconds: float

    def descriptor(self) -> dict[str, Any]:
        return {
            **copy.deepcopy(dict(self.binding_descriptor)),
            "binding_sha256": self.binding_sha256,
        }


def materialize_production_group(
    manifest: Mapping[str, Any],
    *,
    group_index: int = GROUP_INDEX,
) -> MaterializedProductionGroup:
    """Materialize one exact orchestrator group through the production pool."""

    try:
        O.validate_production_rollout_manifest(manifest)
    except O.ProductionRolloutContractError as error:
        raise ProductionWitnessError("production manifest is invalid") from error
    if group_index != GROUP_INDEX:
        raise ProductionWitnessError("bounded integration accepts only group zero")
    groups = manifest["groups"]
    if not 0 <= group_index < len(groups):
        raise ProductionWitnessError("production group index is out of bounds")
    group = groups[group_index]
    root = manifest["roots"][group["root_index"]]
    if (
        root["root_id"] != group["root_id"]
        or root["board_exclusion_predecessors"]
        or group["board_slot"] != 0
        or root["seed"] != 47_101
    ):
        raise ProductionWitnessError(
            "bounded integration requires the predecessor-free first root board"
        )
    config = _root_config(root)
    started = time.monotonic()
    _, pool, digests, candidate_indices, dimensions = CP.build_board_pool(config)
    jax.block_until_ready(pool.armies)
    elapsed = time.monotonic() - started
    slot = group["board_slot"]
    if (
        len(digests) != root["pool_size"]
        or len(set(digests)) != len(digests)
        or not 0 <= slot < len(digests)
        or CF.split_for_board(digests[slot]) != "train"
    ):
        raise ProductionWitnessError("production pool materialization is invalid")
    selected = _state_at(pool, slot)
    continuation = G.CompetitionContinuationState(selected, False, -1)
    candidate_index = int(candidate_indices[slot])
    key = CP._candidate_key(root["seed"], candidate_index)
    certificate = _certificate_for_materialized_key(continuation, key)
    board_digest = CP._board_digest(selected)
    if board_digest != digests[slot]:
        raise ProductionWitnessError("selected board digest differs from pool table")
    pool_arrays = CP._game_state_arrays(pool, prefix="pool_")
    descriptor = {
        "board_materialization": {
            "board_candidate_index": candidate_index,
            "board_candidate_key_payload_sha256": CF.array_payload_sha256(
                {"candidate_key": np.asarray(key, dtype=np.uint32)}
            ),
            "board_canonical_sha256": board_digest,
            "board_dimensions": [int(value) for value in dimensions[slot]],
            "board_slot": slot,
            "board_state_payload_sha256": W.state_payload_sha256(continuation),
            "candidate_indices_payload_sha256": CF.array_payload_sha256(
                {"candidate_indices": np.asarray(candidate_indices)}
            ),
            "dimensions_payload_sha256": CF.array_payload_sha256(
                {"dimensions": np.asarray(dimensions)}
            ),
            "pool_board_digest_root_sha256": CF.board_digest_root(digests),
            "pool_size": len(digests),
            "pool_state_payload_sha256": CF.array_payload_sha256(pool_arrays),
            "sampler_certificate": certificate.descriptor(),
            "sampler_support_attestation": S.validate_sampler_support(
                continuation, certificate
            ),
            "split": "train",
        },
        "board_materialization_bound": True,
        "corpus_config": config.contract(),
        "corpus_config_sha256": config.contract_sha256,
        "engineering_nonadmissible": True,
        "format": BINDING_FORMAT,
        "orchestrator_manifest_format": manifest["format"],
        "orchestrator_manifest_sha256": manifest["manifest_sha256"],
        "orchestrator_manifest_version": manifest["version"],
        "production_policy_actions_executed": False,
        "root_descriptor_sha256": _sha(root),
        "source_group": copy.deepcopy(dict(group)),
        "source_group_index": group_index,
        "source_sha256": _sources(),
        "version": BINDING_VERSION,
    }
    binding_sha256 = _sha(descriptor)
    return MaterializedProductionGroup(
        initial_state=continuation,
        certificate=certificate,
        source_group=copy.deepcopy(dict(group)),
        binding_descriptor=descriptor,
        binding_sha256=binding_sha256,
        board_generation_seconds=elapsed,
    )


def build_materialized_schedule(
    source: MaterializedProductionGroup,
) -> P.ProspectiveSchedule:
    """Build the deterministic prospective threat on the actual board."""

    native = P.build_diamond_threat_schedule(
        source, source.initial_state, source.certificate
    )
    if native.minimum_decision_tick > DECISION_TICK:
        raise ProductionWitnessError(
            "production threat cannot reach the fixed 129-frame decision gate"
        )
    schedule = P.ProspectiveSchedule.create(
        native.source,
        native.candidates,
        defender_seat=native.defender_seat,
        defender_policy=native.defender_policy,
        attack_policy=native.attack_policy,
        minimum_decision_tick=DECISION_TICK,
        maximum_steps=DECISION_TICK + 8,
    )
    if schedule.source.descriptor()["board_materialization_bound"] is not True:
        raise ProductionWitnessError("schedule lost its actual-board binding")
    return schedule


@dataclass(frozen=True)
class ReplayedPrefix:
    episode: Mapping[str, np.ndarray]
    states: tuple[tuple[G.CompetitionContinuationState, ...], ...]
    public_prefix_sha256: tuple[str, ...]


@dataclass(frozen=True)
class IntervalProfile:
    arrays: Mapping[str, np.ndarray]
    summary: Mapping[str, Any]
    endpoint_contract: Mapping[str, Any]
    public_prefix_sha256: tuple[str, ...]
    upper_catalog_sha256: tuple[str, ...]


def collect_materialized_group(
    source: MaterializedProductionGroup,
) -> P.CollectedProspectiveGroup:
    """Collect exactly the fixed 129-frame group or fail without fallback."""

    schedule = build_materialized_schedule(source)
    attempt = P.collect_prospective_group(schedule)
    if (
        not attempt.accepted
        or attempt.reason != "exact_public_match_and_u0"
        or attempt.matched_prefix_steps != SHARED_PREFIX_FRAMES
        or attempt.group is None
        or attempt.group.decision_tick != DECISION_TICK
        or len(attempt.group.defender_actions) != DECISION_TICK
        or any(
            len(actions) != DECISION_TICK
            for actions in attempt.group.hostile_action_tapes
        )
    ):
        raise ProductionWitnessError(
            "actual production materialization did not retain the exact 129-frame group"
        )
    return attempt.group


def _wire_observation_arrays(observation: Any) -> dict[str, np.ndarray]:
    if not isinstance(observation, tuple) or len(observation) != 14:
        raise ProductionWitnessError("exact public observation ABI is invalid")
    armies = np.asarray(observation[0], dtype=np.int32)
    cell_type = np.full(armies.shape, L.TYPE_PLAIN, dtype=np.uint8)
    cell_type[np.asarray(observation[7], dtype=bool)] = L.TYPE_FOG
    cell_type[np.asarray(observation[8], dtype=bool)] = L.TYPE_STRUCTURE_IN_FOG
    cell_type[np.asarray(observation[3], dtype=bool)] = L.TYPE_MOUNTAIN
    cell_type[np.asarray(observation[2], dtype=bool)] = L.TYPE_CASTLE
    cell_type[np.asarray(observation[1], dtype=bool)] = L.TYPE_GENERAL
    owner = np.full(armies.shape, L.OWNER_NEUTRAL, dtype=np.uint8)
    owner[np.asarray(observation[5], dtype=bool)] = L.OWNER_ME
    owner[np.asarray(observation[6], dtype=bool)] = L.OWNER_OPP
    def scalar(index: int, dtype: Any) -> np.ndarray:
        value = np.asarray(observation[index]).reshape(-1)
        if value.size != 1:
            raise ProductionWitnessError("public scalar observation ABI is invalid")
        return np.asarray(value[0], dtype=dtype)

    return {
        "wire_type": cell_type,
        "wire_owner": owner,
        "wire_army": armies,
        "wire_turn": scalar(13, np.uint16),
        "wire_my_land": scalar(9, np.uint16),
        "wire_my_army": scalar(10, np.int32),
        "wire_opp_land": scalar(11, np.uint16),
        "wire_opp_army": scalar(12, np.int32),
    }


def replay_shared_prefix(group: P.CollectedProspectiveGroup) -> ReplayedPrefix:
    """Replay both hidden tapes and construct the canonical lower-provider ABI."""

    if (
        not isinstance(group, P.CollectedProspectiveGroup)
        or group.decision_tick != DECISION_TICK
        or len(group.schedule.candidates) != 2
        or len(group.defender_public_history) != SHARED_PREFIX_FRAMES
    ):
        raise ProductionWitnessError("collected production group ABI is invalid")
    game = G.ExactCompetitionContinuationGame()
    candidate_count = len(group.schedule.candidates)
    state_rows: list[list[G.CompetitionContinuationState | None]] = [
        [None] * candidate_count for _ in range(SHARED_PREFIX_FRAMES)
    ]
    observation_rows: list[list[tuple[Any, Any] | None]] = [
        [None] * candidate_count for _ in range(SHARED_PREFIX_FRAMES)
    ]
    for lane, candidate in enumerate(group.schedule.candidates):
        state = candidate.initial_state
        for tick in range(SHARED_PREFIX_FRAMES):
            observations = tuple(
                game.public_observation(state, seat) for seat in (0, 1)
            )
            if game.observation_key(observations[group.schedule.defender_seat]) != (
                game.observation_key(group.defender_public_history[tick])
            ):
                raise ProductionWitnessError(
                    "replayed candidate differs from retained public prefix"
                )
            state_rows[tick][lane] = state
            observation_rows[tick][lane] = observations
            if tick == DECISION_TICK:
                continue
            own = np.asarray(group.defender_actions[tick], dtype=np.int32)
            hostile = np.asarray(
                group.hostile_action_tapes[lane][tick], dtype=np.int32
            )
            hostile_seat = 1 - group.schedule.defender_seat
            actions: list[np.ndarray | None] = [None, None]
            actions[group.schedule.defender_seat] = own
            actions[hostile_seat] = hostile
            if not game.is_legal(state, group.schedule.defender_seat, own) or not (
                game.is_legal(state, hostile_seat, hostile)
            ):
                raise ProductionWitnessError("retained action tape is not exact-legal")
            state = game.step(state, (actions[0], actions[1]))

    states = tuple(
        tuple(value for value in row if value is not None) for row in state_rows
    )
    observations = tuple(
        tuple(value for value in row if value is not None)
        for row in observation_rows
    )
    if any(len(row) != candidate_count for row in states) or any(
        len(row) != candidate_count for row in observations
    ):
        raise AssertionError("prefix replay left an uninitialized member")

    wire_names = (
        "wire_type",
        "wire_owner",
        "wire_army",
        "wire_turn",
        "wire_my_land",
        "wire_my_army",
        "wire_opp_land",
        "wire_opp_army",
    )
    episode: dict[str, np.ndarray] = {}
    for name in wire_names:
        episode[name] = np.ascontiguousarray(
            np.stack(
                [
                    np.stack(
                        [
                            np.stack(
                                [
                                    _wire_observation_arrays(observation)[name]
                                    for observation in lane_observations
                                ]
                            )
                            for lane_observations in tick_observations
                        ]
                    )
                    for tick_observations in observations
                ]
            )
        )
    state_fields = {
        "state_armies": "armies",
        "state_ownership": "ownership",
        "state_castles": "castles",
        "state_general_positions": "general_positions",
        "state_grid_dims": "grid_dims",
        "state_time": "time",
        "state_winner": "winner",
    }
    for output_name, state_name in state_fields.items():
        episode[output_name] = np.ascontiguousarray(
            np.stack(
                [
                    np.stack(
                        [W._state_arrays(state)[state_name] for state in row]
                    )
                    for row in states
                ]
            )
        )
    episode["pool_slot"] = np.ascontiguousarray(
        np.stack(
            [
                np.asarray(
                    [int(np.asarray(state.state.pool_idx)) for state in row],
                    dtype=np.uint32,
                )
                for row in states
            ]
        )
    )
    episode["episode_sequence"] = np.zeros(
        (SHARED_PREFIX_FRAMES, candidate_count), dtype=np.uint32
    )
    episode["episode_step"] = np.broadcast_to(
        np.arange(SHARED_PREFIX_FRAMES, dtype=np.uint16)[:, None],
        (SHARED_PREFIX_FRAMES, candidate_count),
    ).copy()
    episode["terminated"] = np.asarray(
        [[state.terminal and state.terminal_winner >= 0 for state in row] for row in states],
        dtype=np.uint8,
    )
    episode["truncated"] = np.asarray(
        [[state.terminal and state.terminal_winner < 0 for state in row] for row in states],
        dtype=np.uint8,
    )
    if np.any(episode["terminated"] | episode["truncated"]):
        raise ProductionWitnessError("shared prefix reached a terminal state early")
    prefix_digests = tuple(
        W.public_history_sha256(
            game, group.defender_public_history[: tick + 1]
        )
        for tick in range(SHARED_PREFIX_FRAMES)
    )
    return ReplayedPrefix(episode, states, prefix_digests)


def _bounded_oracle(
    provider: X.FullyObservedSingletonProvider,
    hostile_policy: P.FixedVisibleAttackPolicy,
) -> B.PublicInformationBoundedOracle:
    return B.PublicInformationBoundedOracle(
        config=B.BoundedOracleConfig(
            horizon=HORIZON,
            max_transitions_per_certificate=MAX_TRANSITIONS_PER_CERTIFICATE,
        ),
        game=G.ExactCompetitionContinuationGame(),
        information_sets=provider,
        defender_policies=X.policy_family(),
        hostile_policies=(hostile_policy,),
    )


def _unique_witness_candidates(
    group: P.CollectedProspectiveGroup, tick: int
) -> tuple[W.HiddenTraceCandidate, ...]:
    """Deduplicate exact precommitted prefixes without realized-member choice."""

    selected: dict[tuple[str, str], tuple[str, W.HiddenTraceCandidate]] = {}
    for candidate, tape in zip(
        group.schedule.candidates, group.hostile_action_tapes, strict=True
    ):
        actions = tuple(np.asarray(value, dtype=np.int32) for value in tape[:tick])
        key = (
            W.state_payload_sha256(candidate.initial_state),
            CF.array_payload_sha256(
                {
                    "actions": (
                        np.stack(actions)
                        if actions
                        else np.empty((0, 5), dtype=np.int32)
                    )
                }
            ),
        )
        value = (candidate.candidate_id, W.HiddenTraceCandidate(candidate.initial_state, actions))
        if key not in selected or value[0] < selected[key][0]:
            selected[key] = value
    return tuple(value[1] for _, value in sorted(selected.items()))


def _upper_catalog(
    group: P.CollectedProspectiveGroup,
    tick: int,
    support: S.CertifiedSamplerSupport,
) -> W.VerifiedWitnessCatalog:
    return S.build_sampler_witness_catalog(
        _unique_witness_candidates(group, tick),
        defender_seat=group.schedule.defender_seat,
        defender_public_history=group.defender_public_history[: tick + 1],
        defender_actions=group.defender_actions[:tick],
        certified_support=support,
        game=G.ExactCompetitionContinuationGame(),
    )


def profile_h4_intervals(
    source: MaterializedProductionGroup,
    group: P.CollectedProspectiveGroup,
) -> IntervalProfile:
    """Compute sound per-tick L/U endpoints on the fixed public prefix.

    The lower endpoint uses the existing public-topology provider.  A positive
    local-quotient result is retained only when both precommitted hidden worlds
    agree; negative local searches remain invalid as required by that provider.
    The upper endpoint is exact over the canonically deduplicated certified
    witness prefixes.  Neither endpoint selects a realized pool member.
    """

    replay = replay_shared_prefix(group)
    episode = replay.episode
    defender_seat = group.schedule.defender_seat
    mountains = np.stack(
        [
            np.asarray(candidate.initial_state.state.mountains, dtype=bool)
            for candidate in group.schedule.candidates
        ]
    )
    provider = X.FullyObservedSingletonProvider(mountains, horizon=HORIZON)
    oracle = _bounded_oracle(provider, group.schedule.attack_policy)
    modes = np.asarray(provider._qualification_modes(episode), dtype=np.uint8)[
        :, :, defender_seat
    ]
    if modes.shape != (SHARED_PREFIX_FRAMES, 2) or np.any(
        modes[:, 0] != modes[:, 1]
    ):
        raise ProductionWitnessError(
            "positive lower qualification depends on a hidden member"
        )
    support = S.CertifiedSamplerSupport(((source.initial_state, source.certificate),))

    lower_bound = np.zeros(SHARED_PREFIX_FRAMES, dtype=np.uint8)
    lower_search_valid = np.zeros(SHARED_PREFIX_FRAMES, dtype=np.uint8)
    lower_transitions = np.zeros(SHARED_PREFIX_FRAMES, dtype=np.uint32)
    upper_bound = np.ones(SHARED_PREFIX_FRAMES, dtype=np.uint8)
    upper_search_valid = np.zeros(SHARED_PREFIX_FRAMES, dtype=np.uint8)
    upper_transitions = np.zeros(SHARED_PREFIX_FRAMES, dtype=np.uint32)
    witness_count = np.zeros(SHARED_PREFIX_FRAMES, dtype=np.uint8)
    classification = np.zeros(SHARED_PREFIX_FRAMES, dtype=np.uint8)
    upper_catalog_sha256: list[str] = []

    for tick in range(SHARED_PREFIX_FRAMES):
        mode = int(modes[tick, 0])
        normalized_lower: list[tuple[bool, bool]] = []
        if mode:
            for lane in range(2):
                information = provider.information_set(
                    episode, tick, lane, defender_seat
                )
                if information is None:
                    raise ProductionWitnessError(
                        "qualified lower endpoint returned no information set"
                    )
                result = oracle.search_information_set(
                    information, defender_seat=defender_seat
                )
                lower_transitions[tick] += np.uint32(result.transitions)
                if mode == 2:
                    valid = bool(result.valid and result.recoverable)
                    bound = valid
                elif mode == 1:
                    valid = bool(result.valid)
                    bound = bool(result.valid and result.recoverable)
                else:
                    raise ProductionWitnessError(
                        "lower provider returned an unknown qualification mode"
                    )
                normalized_lower.append((bound, valid))
            if len(set(normalized_lower)) != 1:
                raise ProductionWitnessError(
                    "positive lower result depends on a hidden member"
                )
            lower_bound[tick] = np.uint8(normalized_lower[0][0])
            lower_search_valid[tick] = np.uint8(normalized_lower[0][1])

        catalog = _upper_catalog(group, tick, support)
        upper_catalog_sha256.append(catalog.catalog.catalog_sha256)
        witness_count[tick] = np.uint8(len(catalog.catalog.records))
        upper = oracle.search_information_set(
            catalog.catalog.information_set(), defender_seat=defender_seat
        )
        upper_transitions[tick] = np.uint32(upper.transitions)
        if upper.valid:
            upper_search_valid[tick] = 1
            upper_bound[tick] = np.uint8(upper.recoverable)
        # Invalid upper searches normalize to one: no negative is fabricated.
        if lower_bound[tick] and upper_search_valid[tick] and not upper_bound[tick]:
            raise ProductionWitnessError("sound lower endpoint exceeds witness upper")
        if lower_bound[tick]:
            classification[tick] = CLASS_DECISIVE_POSITIVE
        elif upper_search_valid[tick] and not upper_bound[tick]:
            classification[tick] = CLASS_DECISIVE_NEGATIVE
        elif upper_search_valid[tick] and upper_bound[tick]:
            classification[tick] = CLASS_AMBIGUOUS
        else:
            classification[tick] = CLASS_ENDPOINT_INVALID

    arrays = {
        "classification": classification,
        "lower_bound": lower_bound,
        "lower_qualification_mode": modes[:, 0].copy(),
        "lower_search_transitions": lower_transitions,
        "lower_search_valid": lower_search_valid,
        "upper_bound": upper_bound,
        "upper_search_transitions": upper_transitions,
        "upper_search_valid": upper_search_valid,
        "upper_witness_count": witness_count,
    }
    counts = {
        name: int(np.count_nonzero(classification == code))
        for code, name in CLASS_NAMES.items()
    }
    if sum(counts.values()) != SHARED_PREFIX_FRAMES:
        raise ProductionWitnessError("interval classifications do not reconcile")
    lower_ticks = np.flatnonzero(lower_bound)
    upper_ticks = np.flatnonzero(upper_bound)
    latest_lower = int(lower_ticks[-1]) if lower_ticks.size else -1
    latest_upper = int(upper_ticks[-1]) if upper_ticks.size else -1
    if latest_lower > latest_upper:
        raise ProductionWitnessError("latest recoverable interval is inverted")
    summary = {
        "classification_counts": counts,
        "classification_rates": {
            name: count / SHARED_PREFIX_FRAMES for name, count in counts.items()
        },
        "decision_tick": DECISION_TICK,
        "endpoint_invalid_count": counts["endpoint_invalid"],
        "horizon": HORIZON,
        "latest_recoverable_tick_interval": {
            "collapsed": latest_lower == latest_upper,
            "lower_inclusive": latest_lower,
            "upper_inclusive": latest_upper,
            "width": latest_upper - latest_lower,
        },
        "lower_bound_true": int(np.count_nonzero(lower_bound)),
        "lower_endpoint_transitions": int(
            np.count_nonzero(lower_bound[1:] != lower_bound[:-1])
        ),
        "lower_qualification_counts": {
            "unsupported": int(np.count_nonzero(modes[:, 0] == 0)),
            "fully_observed": int(np.count_nonzero(modes[:, 0] == 1)),
            "positive_only_h_local": int(np.count_nonzero(modes[:, 0] == 2)),
        },
        "lower_search_transition_count": int(
            np.sum(lower_transitions, dtype=np.uint64)
        ),
        "lower_search_valid": int(np.count_nonzero(lower_search_valid)),
        "prefix_frames": SHARED_PREFIX_FRAMES,
        "upper_bound_false": int(np.count_nonzero(~upper_bound.astype(bool))),
        "upper_endpoint_transitions": int(
            np.count_nonzero(upper_bound[1:] != upper_bound[:-1])
        ),
        "upper_search_transition_count": int(
            np.sum(upper_transitions, dtype=np.uint64)
        ),
        "upper_search_valid": int(np.count_nonzero(upper_search_valid)),
        "upper_witness_count_max": int(np.max(witness_count)),
        "upper_witness_count_min": int(np.min(witness_count)),
    }
    endpoint_unsigned = {
        "binary_v3_admission_unchanged": True,
        "defender_policy_manifests": [
            dict(policy.policy_manifest) for policy in X.policy_family()
        ],
        "game_manifest": G.exact_game_manifest(),
        "horizon": HORIZON,
        "hostile_policy_manifest": dict(
            group.schedule.attack_policy.policy_manifest
        ),
        "lower_endpoint": (
            "existing public-topology provider; only public-invariant positive "
            "local quotients retained; unsupported/negative local searches map to L=0"
        ),
        "lower_provider_manifest": provider.manifest(),
        "max_transitions_per_certificate": MAX_TRANSITIONS_PER_CERTIFICATE,
        "oracle_manifest": oracle.manifest(),
        "upper_endpoint": (
            "exact search over all canonically deduplicated sampler-certified "
            "precommitted witness prefixes; invalid search maps to U=1"
        ),
        "witness_selection_inputs": [
            "materialized production source group",
            "precommitted candidate plans",
            "defender public prefix digest",
            "defender past actions",
        ],
    }
    endpoint_contract = {
        **endpoint_unsigned,
        "endpoint_contract_sha256": _sha(endpoint_unsigned),
    }
    return IntervalProfile(
        arrays={name: np.ascontiguousarray(value) for name, value in arrays.items()},
        summary=summary,
        endpoint_contract=endpoint_contract,
        public_prefix_sha256=replay.public_prefix_sha256,
        upper_catalog_sha256=tuple(upper_catalog_sha256),
    )


def _pilot_metadata(
    source: MaterializedProductionGroup,
    group: P.CollectedProspectiveGroup,
    profile: IntervalProfile,
    payload_arrays: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    hostile = np.stack(
        [np.stack(actions) for actions in group.hostile_action_tapes]
    )
    own = np.stack(group.defender_actions)
    unsigned = {
        "archive_payload_sha256": CF.array_payload_sha256(payload_arrays),
        "binary_v3_admission_unchanged": True,
        "board_materialization_bound": True,
        "candidate_plans": [
            candidate.descriptor() for candidate in group.schedule.candidates
        ],
        "decision_tick": group.decision_tick,
        "defender_action_payload_sha256": CF.array_payload_sha256(
            {"actions": own}
        ),
        "defender_public_history_sha256": (
            group.verified_catalog.defender_public_history_sha256
        ),
        "endpoint_contract": dict(profile.endpoint_contract),
        "engineering_nonadmissible": True,
        "format": FORMAT,
        "hostile_action_payload_sha256": CF.array_payload_sha256(
            {"actions": hostile}
        ),
        "interval_array_payload_sha256": CF.array_payload_sha256(profile.arrays),
        "interval_summary": copy.deepcopy(dict(profile.summary)),
        "matched_prefix_steps": SHARED_PREFIX_FRAMES,
        "production_policy_actions_executed": False,
        "prospective_horizon_results": [dict(value) for value in group.horizon_results],
        "prospective_policy_witnesses": [dict(value) for value in group.policy_witnesses],
        "public_prefix_sha256": list(profile.public_prefix_sha256),
        "schedule": copy.deepcopy(dict(group.schedule.schedule_descriptor)),
        "source": source.descriptor(),
        "source_sha256": _sources(),
        "upper_catalog_sha256": list(profile.upper_catalog_sha256),
        "version": VERSION,
    }
    return {**unsigned, "metadata_sha256": _sha(unsigned)}


def pilot_archive_arrays(
    source: MaterializedProductionGroup,
    group: P.CollectedProspectiveGroup,
    profile: IntervalProfile,
) -> dict[str, np.ndarray]:
    payload: dict[str, np.ndarray] = {
        **P._initial_arrays(group.schedule.candidates),
        "defender_actions": np.stack(group.defender_actions),
        "hostile_actions": np.stack(
            [np.stack(actions) for actions in group.hostile_action_tapes]
        ),
        **{f"interval_{name}": value for name, value in profile.arrays.items()},
    }
    metadata = _pilot_metadata(source, group, profile, payload)
    return {**payload, METADATA_MEMBER: CF.metadata_array(metadata)}


def _array_equal(left: np.ndarray, right: np.ndarray) -> bool:
    return (
        left.dtype == right.dtype
        and left.shape == right.shape
        and np.array_equal(left, right)
    )


def validate_pilot_archive(
    path: Path | str,
    source: MaterializedProductionGroup,
) -> dict[str, Any]:
    """Replay the bound group and compare every deterministic archive member."""

    try:
        arrays = CF.load_archive(path)
    except (CF.CorpusFormatError, OSError, ValueError) as error:
        raise ProductionWitnessError(f"pilot archive cannot be loaded: {error}") from error
    if METADATA_MEMBER not in arrays:
        raise ProductionWitnessError("pilot archive lacks metadata")
    try:
        metadata = CF.decode_metadata(arrays[METADATA_MEMBER])
    except CF.CorpusFormatError as error:
        raise ProductionWitnessError(f"pilot metadata is invalid: {error}") from error
    unsigned = {
        name: value for name, value in metadata.items() if name != "metadata_sha256"
    }
    if (
        metadata.get("format") != FORMAT
        or metadata.get("version") != VERSION
        or metadata.get("engineering_nonadmissible") is not True
        or metadata.get("board_materialization_bound") is not True
        or metadata.get("binary_v3_admission_unchanged") is not True
        or metadata.get("production_policy_actions_executed") is not False
        or metadata.get("matched_prefix_steps") != SHARED_PREFIX_FRAMES
        or metadata.get("decision_tick") != DECISION_TICK
        or metadata.get("source") != source.descriptor()
        or metadata.get("source_sha256") != _sources()
        or metadata.get("metadata_sha256") != _sha(unsigned)
    ):
        raise ProductionWitnessError("pilot metadata identity is invalid")

    group = collect_materialized_group(source)
    profile = profile_h4_intervals(source, group)
    expected = pilot_archive_arrays(source, group, profile)
    if set(arrays) != set(expected):
        raise ProductionWitnessError("pilot archive member inventory differs from replay")
    for name in sorted(expected):
        if not _array_equal(np.asarray(arrays[name]), np.asarray(expected[name])):
            raise ProductionWitnessError(
                f"pilot archive member {name} differs from exact replay"
            )
    return {
        "archive_bytes": Path(path).stat().st_size,
        "archive_payload_sha256": CF.array_payload_sha256(arrays),
        "archive_sha256": CF.file_sha256(path),
        "metadata": metadata,
        "profile": profile,
    }


def write_pilot_archive(
    path: Path | str,
    source: MaterializedProductionGroup,
    *,
    resume: bool,
) -> dict[str, Any]:
    """Publish once or authenticate an exact no-op resume."""

    destination = Path(path)
    if destination.is_symlink():
        raise ProductionWitnessError("pilot archive path cannot be a symlink")
    if destination.exists():
        if not resume:
            raise ProductionWitnessError("pilot archive already exists; pass resume")
        return validate_pilot_archive(destination, source)
    if resume:
        raise ProductionWitnessError("resume requested but pilot archive is absent")
    group = collect_materialized_group(source)
    profile = profile_h4_intervals(source, group)
    arrays = pilot_archive_arrays(source, group, profile)
    try:
        CF.write_archive_atomic(destination, arrays, compress=True)
    except (CF.CollisionError, CF.CorpusFormatError, OSError, ValueError) as error:
        raise ProductionWitnessError(f"pilot archive publication failed: {error}") from error
    return validate_pilot_archive(destination, source)


def build_pilot_report(
    result: Mapping[str, Any],
    source: MaterializedProductionGroup,
    *,
    runtime: Mapping[str, Any],
) -> dict[str, Any]:
    profile = result.get("profile")
    if not isinstance(profile, IntervalProfile):
        raise ProductionWitnessError("pilot report lacks a validated profile")
    affinity = runtime.get("cpu_affinity")
    if (
        not isinstance(affinity, list)
        or not affinity
        or any(type(value) is not int or value < 0 for value in affinity)
        or not isinstance(runtime.get("wall_seconds"), (int, float))
        or runtime["wall_seconds"] <= 0
        or type(runtime.get("max_rss_kib")) is not int
        or runtime["max_rss_kib"] <= 0
    ):
        raise ProductionWitnessError("pilot runtime telemetry is invalid")
    unsigned = {
        "archive": {
            "bytes": int(result["archive_bytes"]),
            "payload_sha256": result["archive_payload_sha256"],
            "sha256": result["archive_sha256"],
        },
        "binary_v3_admission_unchanged": True,
        "board_materialization_bound": True,
        "engineering_nonadmissible": True,
        "format": REPORT_FORMAT,
        "interval_summary": copy.deepcopy(dict(profile.summary)),
        "production_policy_actions_executed": False,
        "runtime": copy.deepcopy(dict(runtime)),
        "source_binding_sha256": source.binding_sha256,
        "source_sha256": _sources(),
        "version": REPORT_VERSION,
    }
    return {**unsigned, "report_sha256": _sha(unsigned)}


def validate_pilot_report(
    value: Any,
    result: Mapping[str, Any],
    source: MaterializedProductionGroup,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProductionWitnessError("pilot report is not an object")
    unsigned = {name: item for name, item in value.items() if name != "report_sha256"}
    profile = result.get("profile")
    expected_archive = {
        "bytes": int(result["archive_bytes"]),
        "payload_sha256": result["archive_payload_sha256"],
        "sha256": result["archive_sha256"],
    }
    if (
        not isinstance(profile, IntervalProfile)
        or value.get("format") != REPORT_FORMAT
        or value.get("version") != REPORT_VERSION
        or value.get("engineering_nonadmissible") is not True
        or value.get("board_materialization_bound") is not True
        or value.get("binary_v3_admission_unchanged") is not True
        or value.get("production_policy_actions_executed") is not False
        or value.get("source_binding_sha256") != source.binding_sha256
        or value.get("source_sha256") != _sources()
        or value.get("interval_summary") != profile.summary
        or value.get("archive") != expected_archive
        or value.get("report_sha256") != _sha(unsigned)
    ):
        raise ProductionWitnessError("pilot report identity differs from replay")
    runtime = value.get("runtime")
    if (
        not isinstance(runtime, dict)
        or not isinstance(runtime.get("cpu_affinity"), list)
        or not runtime["cpu_affinity"]
        or any(
            type(item) is not int or item < 0 for item in runtime["cpu_affinity"]
        )
        or not isinstance(runtime.get("wall_seconds"), (int, float))
        or runtime["wall_seconds"] <= 0
        or type(runtime.get("max_rss_kib")) is not int
        or runtime["max_rss_kib"] <= 0
    ):
        raise ProductionWitnessError("pilot report runtime telemetry is invalid")
    return value


__all__ = [
    "BINDING_FORMAT",
    "DECISION_TICK",
    "FORMAT",
    "GROUP_INDEX",
    "HORIZON",
    "IntervalProfile",
    "MaterializedProductionGroup",
    "ProductionWitnessError",
    "REPORT_FORMAT",
    "REPORT_VERSION",
    "ReplayedPrefix",
    "SHARED_PREFIX_FRAMES",
    "TARGET_ACTOR_TURNS",
    "VERSION",
    "build_materialized_schedule",
    "build_pilot_report",
    "collect_materialized_group",
    "materialize_production_group",
    "pilot_archive_arrays",
    "profile_h4_intervals",
    "replay_shared_prefix",
    "validate_pilot_archive",
    "validate_pilot_report",
    "write_pilot_archive",
]
