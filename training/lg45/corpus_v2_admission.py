"""Fail-closed production admission for LG-45 plan-v2 corpus shards.

This module is NumPy-only and may run in spawned CPU workers.  It deliberately
does not alter or reinterpret the bootstrap-minimal-v1 corpus.  A producer must
materialize a new schema profile and pass these validators before a manifest
may claim production admission.

The validator owns three boundaries which are easy to accidentally blur:

* public observations, actions, behavior provenance, and public tags;
* separately authenticated simulator truth and counterfactual targets; and
* corpus-level evidence (board-disjoint splits, complete episodes, coverage,
  and a manifest-bound recoverability oracle).

No validity mask is silently converted to a negative target.  The final
admission decision rejects incomplete capture or recoverability labels.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_labels as L


FORMAT = "lg45-sequential-production-corpus"
FORMAT_VERSION = 2
SCHEMA_PROFILE = "lg45-plan-v2-production-v2"
PAIR_DOMAIN = b"generals-bots-lg45-production-pair-v2\0"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ORACLE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*:[0-9a-f]{64}$")
ORACLE_ABSENT = "absent"

PUBLIC_SCALAR_DTYPES: Mapping[str, np.dtype[Any]] = {
    "wire_turn": np.dtype(np.uint16),
    "wire_my_land": np.dtype(np.uint16),
    "wire_my_army": np.dtype(np.int32),
    "wire_opp_land": np.dtype(np.uint16),
    "wire_opp_army": np.dtype(np.int32),
    "behavior_policy_id": np.dtype(np.uint16),
    "behavior_route_id": np.dtype(np.uint16),
    "generation_stratum_id": np.dtype(np.uint16),
    "behavior_log_probability": np.dtype(np.float32),
    "behavior_value": np.dtype(np.float32),
    "behavior_value_valid": np.dtype(np.uint8),
    "terminal_result": np.dtype(np.int8),
    "build_eligible": np.dtype(np.uint8),
    "build_taken": np.dtype(np.uint8),
    "legal_build_count": np.dtype(np.uint16),
}

PUBLIC_LANE_DTYPES: Mapping[str, np.dtype[Any]] = {
    "episode_lane": np.dtype(np.uint16),
    "episode_sequence": np.dtype(np.uint32),
    "episode_step": np.dtype(np.uint16),
    "episode_reset": np.dtype(np.uint8),
    "pool_slot": np.dtype(np.uint32),
    "terminated": np.dtype(np.uint8),
    "truncated": np.dtype(np.uint8),
    "winner": np.dtype(np.int8),
}

PUBLIC_GRID_DTYPES: Mapping[str, np.dtype[Any]] = {
    "wire_type": np.dtype(np.uint8),
    "wire_owner": np.dtype(np.uint8),
    "wire_army": np.dtype(np.int32),
}

PUBLIC_REQUIRED = frozenset(
    {
        "metadata_json",
        "actions",
        *PUBLIC_SCALAR_DTYPES,
        *PUBLIC_LANE_DTYPES,
        *PUBLIC_GRID_DTYPES,
        *L.PUBLIC_LABEL_DTYPES,
    }
)

PRIVILEGED_GRID_DTYPES: Mapping[str, np.dtype[Any]] = {
    "state_armies": np.dtype(np.int32),
    "state_ownership": np.dtype(np.int8),
    "state_castles": np.dtype(np.uint8),
}

PRIVILEGED_SCALAR_DTYPES: Mapping[str, np.dtype[Any]] = {
    "priv_next_army": np.dtype(np.int32),
    "priv_next_land": np.dtype(np.int16),
    "cf_unilateral_army_swing": np.dtype(np.int32),
    "cf_unilateral_land_delta": np.dtype(np.int8),
    "cf_general_capture": np.dtype(np.uint8),
    "cf_build_cost": np.dtype(np.int16),
}

PRIVILEGED_REQUIRED = frozenset(
    {
        "metadata_json",
        "state_time",
        "state_winner",
        "terminal_indices",
        "terminal_armies",
        "terminal_ownership",
        "terminal_castles",
        "tail_armies",
        "tail_ownership",
        "tail_castles",
        "tail_time",
        "tail_winner",
        *PRIVILEGED_GRID_DTYPES,
        *PRIVILEGED_SCALAR_DTYPES,
        *L.PRIVILEGED_LABEL_DTYPES,
    }
)

COMMON_METADATA_KEYS = frozenset(
    {
        "action_abi_version",
        "axis_order",
        "behavior_registry_sha256",
        "board_table_sha256",
        "contract_sha256",
        "format",
        "history_abi_version",
        "kind",
        "label_schema_sha256",
        "lanes",
        "memory_abi_version",
        "pair_sha256",
        "production_admissible",
        "production_candidate",
        "raw_source_sha256",
        "rules_sha256",
        "schema_profile",
        "shard_index",
        "source_binding_sha256",
        "stratum_registry_sha256",
        "time_steps",
        "version",
        "wire_abi_version",
    }
)
PUBLIC_METADATA_KEYS = COMMON_METADATA_KEYS | {"coverage"}
PRIVILEGED_METADATA_KEYS = COMMON_METADATA_KEYS | {
    "counterfactual_oracle_id",
    "counterfactual_semantics",
}

PUBLIC_FORBIDDEN_PREFIXES = ("state_", "next_state_", "priv_", "cf_", "tail_")
PRIVILEGED_FORBIDDEN_PREFIXES = ("wire_", "actions", "behavior_", "episode_")


class ProductionContractError(ValueError):
    """A candidate production shard or manifest violates the pinned schema."""


@dataclass(frozen=True)
class ChronologyTail:
    """Last transition per lane, used to authenticate cross-shard continuity."""

    lane: np.ndarray
    episode_sequence: np.ndarray
    episode_step: np.ndarray
    boundary: np.ndarray
    pool_slot: np.ndarray
    behavior_policy_id: np.ndarray
    behavior_route_id: np.ndarray
    generation_stratum_id: np.ndarray


@dataclass(frozen=True)
class AdmissionDecision:
    admitted: bool
    reasons: tuple[str, ...]


def label_schema_sha256() -> str:
    return CF.sha256_bytes(CF.canonical_json(L.label_schema_manifest()))


def production_pair_sha256(
    contract_sha256: str, shard_index: int, raw_source_sha256: str
) -> str:
    for name, value in (
        ("contract_sha256", contract_sha256),
        ("raw_source_sha256", raw_source_sha256),
    ):
        if not isinstance(value, str) or SHA256_RE.fullmatch(value) is None:
            raise ProductionContractError(f"{name} must be a lowercase SHA-256")
    if type(shard_index) is not int or shard_index < 0:
        raise ProductionContractError("shard_index must be a nonnegative integer")
    descriptor = {
        "contract_sha256": contract_sha256,
        "raw_source_sha256": raw_source_sha256,
        "shard_index": shard_index,
    }
    return CF.sha256_bytes(PAIR_DOMAIN + CF.canonical_json(descriptor))


def _dtype_name(dtype: np.dtype[Any]) -> str:
    return np.dtype(dtype).newbyteorder("<").str


def corpus_schema_manifest() -> dict[str, Any]:
    """Return the stable JSON-native production shard/admission schema."""

    return {
        "format": FORMAT,
        "version": FORMAT_VERSION,
        "schema_profile": SCHEMA_PROFILE,
        "label_schema_sha256": label_schema_sha256(),
        "public_required": sorted(PUBLIC_REQUIRED),
        "privileged_required": sorted(PRIVILEGED_REQUIRED),
        "public_scalar_dtypes": {
            name: _dtype_name(dtype) for name, dtype in PUBLIC_SCALAR_DTYPES.items()
        },
        "public_lane_dtypes": {
            name: _dtype_name(dtype) for name, dtype in PUBLIC_LANE_DTYPES.items()
        },
        "public_grid_dtypes": {
            name: _dtype_name(dtype) for name, dtype in PUBLIC_GRID_DTYPES.items()
        },
        "privileged_scalar_dtypes": {
            name: _dtype_name(dtype)
            for name, dtype in PRIVILEGED_SCALAR_DTYPES.items()
        },
        "privileged_grid_dtypes": {
            name: _dtype_name(dtype) for name, dtype in PRIVILEGED_GRID_DTYPES.items()
        },
        "public_metadata_keys": sorted(PUBLIC_METADATA_KEYS),
        "privileged_metadata_keys": sorted(PRIVILEGED_METADATA_KEYS),
        "requirements": {
            "board_disjoint_split": True,
            "complete_episode_chronology": True,
            "explicit_reset_marker": True,
        "sticky_route_within_episode": True,
            "sticky_generation_stratum_within_episode": True,
            "public_privileged_separation": True,
            "all_capture_targets_valid": True,
            "all_recoverability_targets_valid": True,
            "manifest_bound_counterfactual_oracle": True,
        },
    }


def _require_members(
    arrays: Mapping[str, Any], expected: frozenset[str], kind: str
) -> None:
    actual = set(arrays)
    if actual != set(expected):
        raise ProductionContractError(
            f"{kind} members mismatch; "
            f"missing={sorted(set(expected) - actual)}, "
            f"extra={sorted(actual - set(expected))}"
        )


def _require_array(
    arrays: Mapping[str, Any],
    name: str,
    dtype: np.dtype[Any],
    shape: tuple[int, ...],
) -> np.ndarray:
    value = np.asarray(arrays[name])
    if value.dtype != dtype:
        raise ProductionContractError(f"{name} must use {dtype}, got {value.dtype}")
    if value.shape != shape:
        raise ProductionContractError(f"{name} must have shape {shape}, got {value.shape}")
    return value


def _require_binary(value: np.ndarray, name: str) -> None:
    if np.any((value != 0) & (value != 1)):
        raise ProductionContractError(f"{name} must contain only zero or one")


def _validate_metadata(
    encoded: Any, kind: str, expected_keys: frozenset[str]
) -> dict[str, Any]:
    try:
        metadata = CF.decode_metadata(np.asarray(encoded))
    except (CF.CorpusFormatError, TypeError, ValueError) as error:
        raise ProductionContractError(f"invalid {kind} metadata: {error}") from error
    if set(metadata) != set(expected_keys):
        raise ProductionContractError(
            f"{kind} metadata fields mismatch; "
            f"missing={sorted(set(expected_keys) - set(metadata))}, "
            f"extra={sorted(set(metadata) - set(expected_keys))}"
        )
    fixed = {
        "format": FORMAT,
        "version": FORMAT_VERSION,
        "schema_profile": SCHEMA_PROFILE,
        "kind": kind,
        "production_candidate": True,
        "production_admissible": False,
        "axis_order": ["time", "lane", "seat"],
        "label_schema_sha256": label_schema_sha256(),
    }
    for name, expected in fixed.items():
        if metadata.get(name) != expected:
            raise ProductionContractError(
                f"{kind} metadata {name} must equal {expected!r}"
            )
    for name in (
        "behavior_registry_sha256",
        "board_table_sha256",
        "contract_sha256",
        "label_schema_sha256",
        "pair_sha256",
        "raw_source_sha256",
        "rules_sha256",
        "source_binding_sha256",
        "stratum_registry_sha256",
    ):
        if not isinstance(metadata.get(name), str) or SHA256_RE.fullmatch(metadata[name]) is None:
            raise ProductionContractError(f"{kind} metadata {name} is not a SHA-256")
    for name in ("shard_index", "time_steps", "lanes"):
        if type(metadata.get(name)) is not int or metadata[name] < 0:
            raise ProductionContractError(f"{kind} metadata {name} must be nonnegative")
    if metadata["time_steps"] <= 0 or metadata["lanes"] <= 0:
        raise ProductionContractError(f"{kind} metadata time/lane axes must be nonempty")
    for name in (
        "action_abi_version",
        "history_abi_version",
        "memory_abi_version",
        "wire_abi_version",
    ):
        if type(metadata.get(name)) is not int or metadata[name] <= 0:
            raise ProductionContractError(f"{kind} metadata {name} must be positive")
    expected_pair = production_pair_sha256(
        metadata["contract_sha256"],
        metadata["shard_index"],
        metadata["raw_source_sha256"],
    )
    if metadata["pair_sha256"] != expected_pair:
        raise ProductionContractError(f"{kind} metadata pair binding mismatch")
    if kind == "public" and not isinstance(metadata["coverage"], dict):
        raise ProductionContractError("public metadata coverage must be an object")
    if kind == "privileged":
        oracle_id = metadata["counterfactual_oracle_id"]
        if not isinstance(oracle_id, str) or (
            oracle_id != ORACLE_ABSENT and ORACLE_ID_RE.fullmatch(oracle_id) is None
        ):
            raise ProductionContractError(
                "privileged metadata oracle ID must be manifest-bound or explicitly absent"
            )
        if not isinstance(metadata["counterfactual_semantics"], str) or not metadata[
            "counterfactual_semantics"
        ].strip():
            raise ProductionContractError("privileged counterfactual semantics are empty")
    return metadata


def _validate_chronology(
    arrays: Mapping[str, Any],
    *,
    prior: ChronologyTail | None,
    require_initial_start: bool,
) -> ChronologyTail:
    sequence = np.asarray(arrays["episode_sequence"])
    steps = np.asarray(arrays["episode_step"])
    reset = np.asarray(arrays["episode_reset"], dtype=bool)
    lane_ids = np.asarray(arrays["episode_lane"])
    pool_slots = np.asarray(arrays["pool_slot"])
    policy_ids = np.asarray(arrays["behavior_policy_id"])
    route_ids = np.asarray(arrays["behavior_route_id"])
    stratum_ids = np.asarray(arrays["generation_stratum_id"])
    boundary = np.asarray(arrays["terminated"], dtype=bool) | np.asarray(
        arrays["truncated"], dtype=bool
    )
    time_steps, lanes = sequence.shape
    expected_lanes = np.arange(lanes, dtype=np.uint16)
    if np.any(lane_ids != expected_lanes[None, :]):
        raise ProductionContractError("episode_lane must be the stable canonical lane index")
    if np.any(reset != (steps == 0)):
        raise ProductionContractError("episode_reset must equal episode_step == 0")
    if np.any(policy_ids == 0) or np.any(route_ids == 0) or np.any(stratum_ids == 0):
        raise ProductionContractError(
            "behavior policy, route, and generation stratum must use named nonzero IDs"
        )
    if prior is not None:
        for name in (
            "lane",
            "episode_sequence",
            "episode_step",
            "boundary",
            "pool_slot",
            "behavior_policy_id",
            "behavior_route_id",
            "generation_stratum_id",
        ):
            value = np.asarray(getattr(prior, name))
            expected_shape = (lanes, 2) if name in (
                "behavior_policy_id", "behavior_route_id", "generation_stratum_id"
            ) else (lanes,)
            if value.shape != expected_shape:
                raise ProductionContractError(f"prior chronology {name} shape mismatch")
        if np.any(np.asarray(prior.lane) != expected_lanes):
            raise ProductionContractError("prior chronology lane identity mismatch")

    for lane in range(lanes):
        for tick in range(time_steps):
            if tick == 0:
                if prior is None:
                    if require_initial_start and (
                        int(sequence[tick, lane]) != 0 or int(steps[tick, lane]) != 0
                    ):
                        raise ProductionContractError(
                            "the first shard must begin every lane at episode 0 step 0"
                        )
                    continue
                previous_sequence = int(prior.episode_sequence[lane])
                previous_step = int(prior.episode_step[lane])
                previous_boundary = bool(prior.boundary[lane])
                previous_pool = int(prior.pool_slot[lane])
                previous_policy = np.asarray(prior.behavior_policy_id)[lane]
                previous_route = np.asarray(prior.behavior_route_id)[lane]
                previous_stratum = np.asarray(prior.generation_stratum_id)[lane]
            else:
                previous_sequence = int(sequence[tick - 1, lane])
                previous_step = int(steps[tick - 1, lane])
                previous_boundary = bool(boundary[tick - 1, lane])
                previous_pool = int(pool_slots[tick - 1, lane])
                previous_policy = policy_ids[tick - 1, lane]
                previous_route = route_ids[tick - 1, lane]
                previous_stratum = stratum_ids[tick - 1, lane]

            current_sequence = int(sequence[tick, lane])
            current_step = int(steps[tick, lane])
            if previous_boundary:
                if current_sequence != previous_sequence + 1 or current_step != 0:
                    raise ProductionContractError(
                        "an episode boundary must advance sequence by one and reset step to zero"
                    )
            else:
                if current_sequence != previous_sequence or current_step != previous_step + 1:
                    raise ProductionContractError(
                        "a continuing episode must preserve sequence and increment step by one"
                    )
                if int(pool_slots[tick, lane]) != previous_pool:
                    raise ProductionContractError("pool_slot changed inside an episode")
                if np.any(policy_ids[tick, lane] != previous_policy):
                    raise ProductionContractError("behavior policy changed inside an episode")
                if np.any(route_ids[tick, lane] != previous_route):
                    raise ProductionContractError("behavior route changed inside an episode")
                if np.any(stratum_ids[tick, lane] != previous_stratum):
                    raise ProductionContractError(
                        "generation stratum changed inside an episode"
                    )

    return ChronologyTail(
        lane=expected_lanes.copy(),
        episode_sequence=np.ascontiguousarray(sequence[-1].copy()),
        episode_step=np.ascontiguousarray(steps[-1].copy()),
        boundary=np.ascontiguousarray(boundary[-1].copy()),
        pool_slot=np.ascontiguousarray(pool_slots[-1].copy()),
        behavior_policy_id=np.ascontiguousarray(policy_ids[-1].copy()),
        behavior_route_id=np.ascontiguousarray(route_ids[-1].copy()),
        generation_stratum_id=np.ascontiguousarray(stratum_ids[-1].copy()),
    )


_PUBLIC_BINARY_LABELS = (
    "territory_contact",
    "first_contact",
    "recontact",
    "deathtouch",
    "hard_draw",
    "security_opponent_banking_signal",
    "security_first_visible_approach",
    "security_redirects_reserve_home",
    "conversion_mass_outcome_valid",
    "conversion_continues",
    "conversion_reroutes",
    "conversion_splits",
    "conversion_intercepts",
    "conversion_recalls",
)


def validate_public_payload(
    arrays: Mapping[str, Any],
    *,
    prior: ChronologyTail | None = None,
    require_initial_start: bool = False,
) -> tuple[dict[str, Any], ChronologyTail]:
    """Validate one public production candidate and return its chronology tail."""

    _require_members(arrays, PUBLIC_REQUIRED, "public")
    forbidden = sorted(
        name for name in arrays if name.startswith(PUBLIC_FORBIDDEN_PREFIXES)
    )
    if forbidden:
        raise ProductionContractError(f"public payload leaks privileged members: {forbidden}")
    metadata = _validate_metadata(
        arrays["metadata_json"], "public", PUBLIC_METADATA_KEYS
    )
    time_steps = metadata["time_steps"]
    lanes = metadata["lanes"]
    seat_shape = (time_steps, lanes, 2)
    lane_shape = (time_steps, lanes)
    grid_shape = seat_shape + (21, 21)

    for name, dtype in PUBLIC_GRID_DTYPES.items():
        _require_array(arrays, name, dtype, grid_shape)
    actions = _require_array(
        arrays, "actions", np.dtype(np.int16), seat_shape + (5,)
    )
    for name, dtype in PUBLIC_SCALAR_DTYPES.items():
        _require_array(arrays, name, dtype, seat_shape)
    for name, dtype in PUBLIC_LANE_DTYPES.items():
        _require_array(arrays, name, dtype, lane_shape)
    public_labels = {name: np.asarray(arrays[name]) for name in L.PUBLIC_LABEL_DTYPES}
    try:
        L.validate_public_labels(public_labels, seat_shape)
    except L.LabelContractError as error:
        raise ProductionContractError(str(error)) from error

    wire_type = np.asarray(arrays["wire_type"])
    wire_owner = np.asarray(arrays["wire_owner"])
    wire_army = np.asarray(arrays["wire_army"])
    if np.any(wire_type > L.TYPE_STRUCTURE_IN_FOG):
        raise ProductionContractError("wire_type contains an unknown cell type")
    if np.any(wire_owner > L.OWNER_OPP):
        raise ProductionContractError("wire_owner contains an unknown owner")
    if np.any(wire_army < 0):
        raise ProductionContractError("wire_army cannot be negative")
    hidden = (wire_type == L.TYPE_FOG) | (wire_type == L.TYPE_STRUCTURE_IN_FOG)
    if np.any(wire_army[hidden] != 0) or np.any(wire_owner[hidden] != L.OWNER_NEUTRAL):
        raise ProductionContractError("fogged public cells must hide owner and army")
    own_general = (wire_type == L.TYPE_GENERAL) & (wire_owner == L.OWNER_ME)
    if np.any(np.sum(own_general, axis=(-2, -1)) != 1):
        raise ProductionContractError("every public frame must expose one own general")
    wire_turn = np.asarray(arrays["wire_turn"])
    if np.any(wire_turn[..., 0] != wire_turn[..., 1]):
        raise ProductionContractError("the two public seats disagree on turn")
    if np.any(wire_turn[..., 0] != np.asarray(arrays["episode_step"])):
        raise ProductionContractError("wire turn and episode step chronology disagree")

    kinds = actions[..., 0]
    if np.any((kinds < L.KIND_MOVE) | (kinds > L.KIND_BUILD)):
        raise ProductionContractError("action kind is outside move/pass/build")
    is_move = kinds == L.KIND_MOVE
    is_pass = kinds == L.KIND_PASS
    is_build = kinds == L.KIND_BUILD
    if np.any(actions[..., 1:][is_pass] != 0):
        raise ProductionContractError("pass actions must be canonical zero-tail actions")
    if np.any(actions[..., 3:][is_build] != 0):
        raise ProductionContractError("build actions must have canonical direction/split")
    if np.any((actions[..., 1:3][is_move | is_build] < 0) | (actions[..., 1:3][is_move | is_build] >= 21)):
        raise ProductionContractError("move/build coordinates leave the wire canvas")
    if np.any((actions[..., 3][is_move] < 0) | (actions[..., 3][is_move] >= 4)):
        raise ProductionContractError("move direction is out of range")
    if np.any((actions[..., 4][is_move] < 0) | (actions[..., 4][is_move] > 1)):
        raise ProductionContractError("move split flag is out of range")

    for name in (
        "behavior_value_valid",
        "build_eligible",
        "build_taken",
        "episode_reset",
        "terminated",
        "truncated",
        *_PUBLIC_BINARY_LABELS,
    ):
        _require_binary(np.asarray(arrays[name]), name)
    if not np.all(np.isfinite(np.asarray(arrays["behavior_log_probability"]))):
        raise ProductionContractError("behavior log-probability must be finite")
    if np.any(np.asarray(arrays["behavior_log_probability"]) > 1e-6):
        raise ProductionContractError("behavior log-probability cannot be positive")
    if not np.all(np.isfinite(np.asarray(arrays["behavior_value"]))):
        raise ProductionContractError("behavior value must be finite")
    value_valid = np.asarray(arrays["behavior_value_valid"], dtype=bool)
    if np.any(np.asarray(arrays["behavior_value"])[~value_valid] != 0):
        raise ProductionContractError("invalid behavior values must use canonical zero")

    terminated = np.asarray(arrays["terminated"], dtype=bool)
    truncated = np.asarray(arrays["truncated"], dtype=bool)
    if np.any(terminated & truncated):
        raise ProductionContractError("a transition cannot terminate and truncate")
    winner = np.asarray(arrays["winner"])
    if np.any((winner < -1) | (winner > 1)):
        raise ProductionContractError("winner is outside draw/seat values")
    if np.any((winner >= 0) & ~terminated):
        raise ProductionContractError("a winner requires an exact terminal transition")
    terminal_result = np.asarray(arrays["terminal_result"])
    expected_result = np.full(seat_shape, -2, dtype=np.int8)
    draw_boundary = (terminated | truncated) & (winner < 0)
    expected_result[draw_boundary] = 0
    for seat in range(2):
        expected_result[..., seat] = np.where(
            terminated & (winner >= 0),
            np.where(winner == seat, np.int8(1), np.int8(-1)),
            expected_result[..., seat],
        )
    if np.any(terminal_result != expected_result):
        raise ProductionContractError("terminal_result disagrees with boundary/winner")

    build_eligible = np.asarray(arrays["build_eligible"], dtype=bool)
    build_taken = np.asarray(arrays["build_taken"], dtype=bool)
    legal_build_count = np.asarray(arrays["legal_build_count"])
    if np.any(build_eligible != (legal_build_count > 0)):
        raise ProductionContractError("build eligibility disagrees with legal build count")
    if np.any(build_taken != is_build):
        raise ProductionContractError("build_taken must equal the selected build action")
    if np.any(build_taken & ~build_eligible):
        raise ProductionContractError("a selected build must be build-eligible")

    if np.any(np.asarray(arrays["phase"]) > 4):
        raise ProductionContractError("phase lies outside the five pinned phases")
    expected_phase = np.select(
        (wire_turn < 50, wire_turn < 200, wire_turn < 500, wire_turn < 800),
        (0, 1, 2, 3),
        default=4,
    ).astype(np.uint8)
    if np.any(np.asarray(arrays["phase"]) != expected_phase):
        raise ProductionContractError("phase tag disagrees with public turn")
    if np.any(np.asarray(arrays["deathtouch"], dtype=bool) != (wire_turn >= L.DEATHTOUCH_TURN)):
        raise ProductionContractError("deathtouch tag disagrees with public turn")
    if np.any(np.asarray(arrays["hard_draw"], dtype=bool) != truncated[..., None]):
        raise ProductionContractError("hard_draw tag disagrees with exact truncation")
    visible = (wire_type != L.TYPE_FOG) & (
        wire_type != L.TYPE_STRUCTURE_IN_FOG
    )
    expected_territory_contact = np.any(
        visible & (wire_owner == L.OWNER_OPP), axis=(-2, -1)
    )
    if np.any(
        np.asarray(arrays["territory_contact"], dtype=bool)
        != expected_territory_contact
    ):
        raise ProductionContractError(
            "territory_contact disagrees with the public wire frame"
        )
    actionable_contact = np.any(
        visible
        & (wire_owner == L.OWNER_OPP)
        & (wire_army >= L.ACTIONABLE_CONTACT_MIN_ARMY),
        axis=(-2, -1),
    )
    threat_present = np.asarray(
        arrays["security_min_visible_threat_distance"]
    ) != L.DISTANCE_UNREACHABLE
    if np.any(actionable_contact != threat_present):
        raise ProductionContractError(
            "actionable contact disagrees with visible-threat presence"
        )
    if np.any(
        (np.asarray(arrays["first_contact"], dtype=bool)
         | np.asarray(arrays["recontact"], dtype=bool))
        & ~actionable_contact
    ):
        raise ProductionContractError(
            "contact-run event lacks a visible opponent movable stack"
        )
    if np.any(np.asarray(arrays["first_contact"], dtype=bool) & np.asarray(arrays["recontact"], dtype=bool)):
        raise ProductionContractError("first-contact and recontact cannot coincide")
    for name in (
        "conversion_source_owner_class",
        "conversion_destination_owner_class",
    ):
        if np.any(np.asarray(arrays[name]) > L.OWNER_CLASS_OUTSIDE):
            raise ProductionContractError(f"{name} is outside the pinned owner classes")
    if np.any(np.asarray(arrays["conversion_mass_outcome_valid"], dtype=bool) & ~is_move):
        raise ProductionContractError("mass outcome is valid on a non-move")
    if np.any(np.asarray(arrays["conversion_splits"], dtype=bool) != (is_move & (actions[..., 4] == 1))):
        raise ProductionContractError("conversion split tag disagrees with the action")

    tail = _validate_chronology(
        arrays, prior=prior, require_initial_start=require_initial_start
    )
    return metadata, tail


def validate_privileged_payload(
    arrays: Mapping[str, Any],
    *,
    time_steps: int,
    lanes: int,
    require_complete_labels: bool = True,
) -> dict[str, Any]:
    """Validate a separately authenticated privileged production sidecar."""

    _require_members(arrays, PRIVILEGED_REQUIRED, "privileged")
    forbidden = sorted(
        name for name in arrays if name.startswith(PRIVILEGED_FORBIDDEN_PREFIXES)
    )
    if forbidden:
        raise ProductionContractError(
            f"privileged payload duplicates public members: {forbidden}"
        )
    metadata = _validate_metadata(
        arrays["metadata_json"], "privileged", PRIVILEGED_METADATA_KEYS
    )
    if metadata["time_steps"] != time_steps or metadata["lanes"] != lanes:
        raise ProductionContractError("privileged/public time or lane axes disagree")
    lane_shape = (time_steps, lanes)
    seat_shape = lane_shape + (2,)
    grid_shape = lane_shape + (21, 21)
    for name, dtype in PRIVILEGED_GRID_DTYPES.items():
        _require_array(arrays, name, dtype, grid_shape)
    state_time = _require_array(
        arrays, "state_time", np.dtype(np.uint16), lane_shape
    )
    state_winner = _require_array(
        arrays, "state_winner", np.dtype(np.int8), lane_shape
    )
    for name, dtype in PRIVILEGED_SCALAR_DTYPES.items():
        _require_array(arrays, name, dtype, seat_shape)
    privileged_labels = {
        name: np.asarray(arrays[name]) for name in L.PRIVILEGED_LABEL_DTYPES
    }
    try:
        L.validate_privileged_labels(privileged_labels, seat_shape)
    except L.LabelContractError as error:
        raise ProductionContractError(str(error)) from error

    armies = np.asarray(arrays["state_armies"])
    ownership = np.asarray(arrays["state_ownership"])
    castles = np.asarray(arrays["state_castles"])
    if np.any(armies < 0):
        raise ProductionContractError("privileged state armies cannot be negative")
    if np.any((ownership < -1) | (ownership > 1)):
        raise ProductionContractError("privileged ownership code is outside -1/0/1")
    _require_binary(castles, "state_castles")
    if np.any((state_winner < -1) | (state_winner > 1)):
        raise ProductionContractError("privileged state winner is outside -1/0/1")
    if np.any(state_time > L.EPISODE_HORIZON):
        raise ProductionContractError("privileged state time exceeds the rule horizon")

    terminal_indices = np.asarray(arrays["terminal_indices"])
    if terminal_indices.dtype != np.dtype(np.int32) or terminal_indices.ndim != 2 or terminal_indices.shape[1:] != (2,):
        raise ProductionContractError("terminal_indices must use int32 shape (N,2)")
    terminal_count = terminal_indices.shape[0]
    if terminal_count:
        if np.any(terminal_indices < 0) or np.any(
            terminal_indices >= np.asarray([time_steps, lanes], dtype=np.int32)
        ):
            raise ProductionContractError("terminal index lies outside the shard")
        if len({tuple(int(x) for x in row) for row in terminal_indices}) != terminal_count:
            raise ProductionContractError("terminal_indices contains duplicates")
    for name, dtype in (
        ("terminal_armies", np.dtype(np.int32)),
        ("terminal_ownership", np.dtype(np.int8)),
        ("terminal_castles", np.dtype(np.uint8)),
    ):
        _require_array(arrays, name, dtype, (terminal_count, 21, 21))
    for name, dtype in (
        ("tail_armies", np.dtype(np.int32)),
        ("tail_ownership", np.dtype(np.int8)),
        ("tail_castles", np.dtype(np.uint8)),
    ):
        _require_array(arrays, name, dtype, (lanes, 21, 21))
    _require_array(arrays, "tail_time", np.dtype(np.uint16), (lanes,))
    _require_array(arrays, "tail_winner", np.dtype(np.int8), (lanes,))
    for name in ("terminal_armies", "tail_armies"):
        if np.any(np.asarray(arrays[name]) < 0):
            raise ProductionContractError(f"{name} cannot be negative")
    for name in ("terminal_ownership", "tail_ownership"):
        value = np.asarray(arrays[name])
        if np.any((value < -1) | (value > 1)):
            raise ProductionContractError(f"{name} is outside -1/0/1")
    for name in ("terminal_castles", "tail_castles", "cf_general_capture"):
        _require_binary(np.asarray(arrays[name]), name)

    for horizon in L.CAPTURE_HORIZONS:
        label = np.asarray(arrays[f"capture_within_{horizon}"])
        valid = np.asarray(arrays[f"capture_within_{horizon}_valid"])
        _require_binary(label, f"capture_within_{horizon}")
        _require_binary(valid, f"capture_within_{horizon}_valid")
        if require_complete_labels and np.any(valid != 1):
            raise ProductionContractError(
                f"capture_within_{horizon} has incomplete production lookahead"
            )
    recoverability_valid = np.asarray(
        arrays["latest_recoverable_tick_valid"]
    )
    _require_binary(recoverability_valid, "latest_recoverable_tick_valid")
    oracle_absent = metadata["counterfactual_oracle_id"] == ORACLE_ABSENT
    if oracle_absent and np.any(recoverability_valid != 0):
        raise ProductionContractError(
            "an absent recoverability oracle requires all certificates to be invalid"
        )
    if require_complete_labels and oracle_absent:
        raise ProductionContractError(
            "production admission requires a manifest-bound recoverability oracle"
        )
    if require_complete_labels and np.any(recoverability_valid != 1):
        raise ProductionContractError(
            "latest recoverable tick has missing oracle certificates"
        )
    return metadata


def validate_shard_pair(
    public: Mapping[str, Any],
    privileged: Mapping[str, Any],
    *,
    prior: ChronologyTail | None = None,
    require_initial_start: bool = False,
    require_complete_labels: bool = True,
) -> tuple[dict[str, Any], ChronologyTail]:
    """Validate a bound public/privileged pair without merging their inputs."""

    public_metadata, tail = validate_public_payload(
        public, prior=prior, require_initial_start=require_initial_start
    )
    privileged_metadata = validate_privileged_payload(
        privileged,
        time_steps=public_metadata["time_steps"],
        lanes=public_metadata["lanes"],
        require_complete_labels=require_complete_labels,
    )
    differing = []
    for name in COMMON_METADATA_KEYS - {"kind"}:
        if public_metadata[name] != privileged_metadata[name]:
            differing.append(name)
    if differing:
        raise ProductionContractError(
            f"public/privileged pair metadata mismatch: {sorted(differing)}"
        )
    state_time = np.asarray(privileged["state_time"])
    if np.any(state_time != np.asarray(public["wire_turn"])[..., 0]):
        raise ProductionContractError("public wire and privileged state times disagree")
    done = np.asarray(public["terminated"], dtype=bool) | np.asarray(
        public["truncated"], dtype=bool
    )
    expected_terminal_indices = np.argwhere(done).astype(np.int32)
    if not np.array_equal(
        np.asarray(privileged["terminal_indices"]), expected_terminal_indices
    ):
        raise ProductionContractError("terminal sidecar index does not match public boundary")
    return {
        "public": public_metadata,
        "privileged": privileged_metadata,
    }, tail


REQUIRED_STRATA = frozenset(
    {
        "natural_train",
        "natural_development",
        "natural_final",
        "security_ordinary_expansion",
        "security_opponent_banking",
        "security_committed_rush",
        "security_interception",
        "security_aborted_rush",
        "security_feint",
        "security_late_reserve_evacuation",
        "collector_safe_continuation",
        "collector_profitable_collection",
        "collector_route_attrition",
        "collector_interception",
        "collector_reroute",
        "collector_recall",
        "collector_base_race_attack",
        "collector_base_race_defense",
        "castle_first_build_110_180_distance_6_9",
        "castle_roi",
        "castle_anti_raid",
        "castle_hub_defense",
        "castle_hub_capture",
        "castle_multi_chain",
        "recontact",
        "late_800_1199",
        "deathtouch",
        "hard_draw",
    }
)

# SHA-256 of ``corpus_v2_strata.registry_manifest()``.  Kept here as an
# admission constant to avoid an import cycle: the registry itself asserts
# that its exact 28 names equal REQUIRED_STRATA.
PRODUCTION_STRATUM_REGISTRY_SHA256 = (
    "39028e75ab16c768c75c92dc3028239d8df7c4d8d16c9227a6d680e43fa13aa5"
)

ADMISSION_EVIDENCE_KEYS = frozenset(
    {
        "actor_turns",
        "behavior_registry_sha256",
        "board_exclusion_sha256",
        "board_overlap_count",
        "board_payloads_authenticated",
        "board_table_sha256",
        "build_eligible",
        "builds",
        "capture_invalid_count",
        "complete_episodes",
        "contract_sha256",
        "counterfactual_oracle_id",
        "development_split_sha256",
        "final_split_sha256",
        "label_schema_sha256",
        "pair_count",
        "pairs_authenticated",
        "recoverability_invalid_count",
        "rules_sha256",
        "source_binding_sha256",
        "stratum_registry_sha256",
        "split_manifest_sha256",
        "strata_counts",
        "strata_ledger_sha256",
        "stratum_registry_sha256",
        "unfinished_lane_count",
    }
)


def evaluate_admission(
    evidence: Mapping[str, Any], *, final_tail: ChronologyTail
) -> AdmissionDecision:
    """Evaluate the plan's corpus gates without mutating or publishing state."""

    reasons: list[str] = []
    if set(evidence) != set(ADMISSION_EVIDENCE_KEYS):
        reasons.append(
            "admission evidence fields mismatch: "
            f"missing={sorted(set(ADMISSION_EVIDENCE_KEYS) - set(evidence))}, "
            f"extra={sorted(set(evidence) - set(ADMISSION_EVIDENCE_KEYS))}"
        )
        return AdmissionDecision(False, tuple(reasons))

    count_names = (
        "actor_turns",
        "board_overlap_count",
        "build_eligible",
        "builds",
        "capture_invalid_count",
        "complete_episodes",
        "pair_count",
        "recoverability_invalid_count",
        "unfinished_lane_count",
    )
    for name in count_names:
        if type(evidence[name]) is not int or evidence[name] < 0:
            reasons.append(f"{name} must be a nonnegative integer")
    if reasons:
        return AdmissionDecision(False, tuple(reasons))

    if evidence["actor_turns"] < 50_000_000:
        reasons.append("actor_turns is below the 50M production floor")
    if evidence["build_eligible"] < 100_000:
        reasons.append("build_eligible is below the 100,000 gate")
    if evidence["builds"] < 10_000:
        reasons.append("builds is below the 10,000 gate")
    if evidence["builds"] > evidence["build_eligible"]:
        reasons.append("build count exceeds build-eligible count")
    if evidence["build_eligible"] > evidence["actor_turns"]:
        reasons.append("build-eligible count exceeds actor turns")
    if evidence["complete_episodes"] <= 0:
        reasons.append("no complete episodes are authenticated")
    if evidence["pair_count"] <= 0:
        reasons.append("no public/privileged pairs are authenticated")
    for name in ("board_payloads_authenticated", "pairs_authenticated"):
        if evidence[name] is not True:
            reasons.append(f"{name} must be exactly true")
    for name in (
        "board_overlap_count",
        "capture_invalid_count",
        "recoverability_invalid_count",
        "unfinished_lane_count",
    ):
        if evidence[name] != 0:
            reasons.append(f"{name} must be zero")
    for name in (
        "behavior_registry_sha256",
        "board_exclusion_sha256",
        "board_table_sha256",
        "contract_sha256",
        "development_split_sha256",
        "final_split_sha256",
        "label_schema_sha256",
        "rules_sha256",
        "source_binding_sha256",
        "split_manifest_sha256",
        "strata_ledger_sha256",
    ):
        value = evidence[name]
        if not isinstance(value, str) or SHA256_RE.fullmatch(value) is None:
            reasons.append(f"{name} is not a lowercase SHA-256")
    if evidence["label_schema_sha256"] != label_schema_sha256():
        reasons.append("label schema hash does not match this implementation")
    if (
        evidence["stratum_registry_sha256"]
        != PRODUCTION_STRATUM_REGISTRY_SHA256
    ):
        reasons.append("stratum registry hash does not match the exact 28-name registry")
    oracle_id = evidence["counterfactual_oracle_id"]
    if not isinstance(oracle_id, str) or ORACLE_ID_RE.fullmatch(oracle_id) is None:
        reasons.append("counterfactual oracle ID is absent or not manifest-bound")
    strata = evidence["strata_counts"]
    if not isinstance(strata, dict) or set(strata) != set(REQUIRED_STRATA):
        actual = set(strata) if isinstance(strata, dict) else set()
        reasons.append(
            "strata ledger fields mismatch: "
            f"missing={sorted(set(REQUIRED_STRATA) - actual)}, "
            f"extra={sorted(actual - set(REQUIRED_STRATA))}"
        )
    else:
        for name in sorted(REQUIRED_STRATA):
            if type(strata[name]) is not int or strata[name] <= 0:
                reasons.append(f"required stratum {name} has no authenticated examples")
    final_boundary = np.asarray(final_tail.boundary)
    if final_boundary.ndim != 1 or not np.all(final_boundary):
        reasons.append("the final chronology tail contains incomplete episodes")
    if (
        isinstance(evidence["development_split_sha256"], str)
        and evidence["development_split_sha256"] == evidence["final_split_sha256"]
    ):
        reasons.append("development and final split manifests must be distinct")
    return AdmissionDecision(not reasons, tuple(reasons))


def require_admission(
    evidence: Mapping[str, Any], *, final_tail: ChronologyTail
) -> None:
    decision = evaluate_admission(evidence, final_tail=final_tail)
    if not decision.admitted:
        raise ProductionContractError(
            "production admission rejected: " + "; ".join(decision.reasons)
        )
