"""Versioned public/privileged schema for no-padding episode-major shards."""

from __future__ import annotations

import re
from typing import Any, Mapping

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_admission as A
from training.lg45 import corpus_v2_labels as L


FORMAT = "lg45-episode-major-production-corpus"
VERSION = 3
SCHEMA_PROFILE = "lg45-plan-v2-complete-episode-flat-production-strata-v3"
PAIR_DOMAIN = b"generals-bots-lg45-episode-major-pair-v3\0"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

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
PUBLIC_TRANSITION_DTYPES: Mapping[str, np.dtype[Any]] = {
    "episode_lane": np.dtype(np.uint16),
    "episode_sequence": np.dtype(np.uint32),
    "episode_step": np.dtype(np.uint16),
    "episode_reset": np.dtype(np.uint8),
    "pool_slot": np.dtype(np.uint32),
    "terminated": np.dtype(np.uint8),
    "truncated": np.dtype(np.uint8),
    "winner": np.dtype(np.int8),
    "generation_matched_group_id": np.dtype(np.uint64),
    "generation_matched_member": np.dtype(np.uint8),
    "generation_focal_seat": np.dtype(np.uint8),
    "generation_provenance_id": np.dtype(np.uint8),
}
PUBLIC_GRID_DTYPES: Mapping[str, np.dtype[Any]] = {
    "wire_type": np.dtype(np.uint8),
    "wire_owner": np.dtype(np.uint8),
    "wire_army": np.dtype(np.int32),
}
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

PUBLIC_REQUIRED = frozenset(
    {
        "metadata_json",
        "episode_offsets",
        "episode_ids",
        "actions",
        *PUBLIC_SCALAR_DTYPES,
        *PUBLIC_TRANSITION_DTYPES,
        *PUBLIC_GRID_DTYPES,
        *L.PUBLIC_LABEL_DTYPES,
    }
)
PRIVILEGED_REQUIRED = frozenset(
    {
        "metadata_json",
        "episode_offsets",
        "episode_ids",
        "state_time",
        "state_winner",
        "terminal_transition_indices",
        "terminal_armies",
        "terminal_ownership",
        "terminal_castles",
        *PRIVILEGED_GRID_DTYPES,
        *PRIVILEGED_SCALAR_DTYPES,
        *L.PRIVILEGED_LABEL_DTYPES,
    }
)

COMMON_METADATA = frozenset(
    {
        "actor_turns",
        "board_table_sha256",
        "contract_sha256",
        "episode_count",
        "format",
        "generation_split",
        "kind",
        "label_schema_sha256",
        "no_padding",
        "pair_sha256",
        "production_admissible",
        "raw_compaction_payload_sha256",
        "raw_compaction_sha256",
        "rules_sha256",
        "schema_profile",
        "shard_index",
        "source_binding_sha256",
        "stratum_registry_sha256",
        "transition_count",
        "version",
    }
)
PUBLIC_METADATA = COMMON_METADATA | {"coverage"}
PRIVILEGED_METADATA = COMMON_METADATA | {
    "counterfactual_oracle_id",
    "counterfactual_semantics",
}
PUBLIC_BINARY_LABELS = frozenset(
    {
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
    }
)
PRIVILEGED_BINARY_LABELS = frozenset(
    {
        "cf_general_capture",
        "latest_recoverable_tick_valid",
        *{f"capture_within_{horizon}" for horizon in L.CAPTURE_HORIZONS},
        *{
            f"capture_within_{horizon}_valid"
            for horizon in L.CAPTURE_HORIZONS
        },
    }
)
COVERAGE_FIELDS = frozenset(
    {
        "actor_turns",
        "build_eligible",
        "builds",
        "complete_episodes",
        "territory_contact",
        "first_contact",
        "recontact",
        "deathtouch",
        "hard_draw",
        "security_opponent_banking_signal",
        "conversion_intercepts",
        "conversion_recalls",
        "recoverability_valid",
        *{
            f"capture_within_{horizon}"
            for horizon in L.CAPTURE_HORIZONS
        },
        *{
            f"capture_within_{horizon}_valid"
            for horizon in L.CAPTURE_HORIZONS
        },
    }
)


class EpisodeSchemaError(ValueError):
    """An episode-major public/privileged pair violates its schema."""


def schema_manifest() -> dict[str, Any]:
    def names(values: Mapping[str, np.dtype[Any]]) -> dict[str, str]:
        return {
            name: dtype.newbyteorder("<").str for name, dtype in values.items()
        }

    return {
        "axis_order": ["transition", "seat", "row", "column"],
        "format": FORMAT,
        "no_episode_splitting": True,
        "no_padding": True,
        "privileged_grid_dtypes": names(PRIVILEGED_GRID_DTYPES),
        "privileged_required": sorted(PRIVILEGED_REQUIRED),
        "privileged_scalar_dtypes": names(PRIVILEGED_SCALAR_DTYPES),
        "public_grid_dtypes": names(PUBLIC_GRID_DTYPES),
        "public_required": sorted(PUBLIC_REQUIRED),
        "public_scalar_dtypes": names(PUBLIC_SCALAR_DTYPES),
        "public_transition_dtypes": names(PUBLIC_TRANSITION_DTYPES),
        "schema_profile": SCHEMA_PROFILE,
        "version": VERSION,
    }


def schema_sha256() -> str:
    return CF.sha256_bytes(CF.canonical_json(schema_manifest()))


def pair_sha256(
    contract_sha256: str,
    shard_index: int,
    raw_compaction_sha256: str,
    raw_compaction_payload_sha256: str,
) -> str:
    for name, value in (
        ("contract_sha256", contract_sha256),
        ("raw_compaction_sha256", raw_compaction_sha256),
        ("raw_compaction_payload_sha256", raw_compaction_payload_sha256),
    ):
        if not isinstance(value, str) or SHA256_RE.fullmatch(value) is None:
            raise EpisodeSchemaError(f"{name} must be a SHA-256")
    if type(shard_index) is not int or shard_index < 0:
        raise EpisodeSchemaError("shard index must be nonnegative")
    descriptor = {
        "contract_sha256": contract_sha256,
        "raw_compaction_payload_sha256": raw_compaction_payload_sha256,
        "raw_compaction_sha256": raw_compaction_sha256,
        "shard_index": shard_index,
    }
    return CF.sha256_bytes(PAIR_DOMAIN + CF.canonical_json(descriptor))


def episode_id_array(episode_ids: list[str] | tuple[str, ...]) -> np.ndarray:
    if any(not isinstance(value, str) or SHA256_RE.fullmatch(value) is None for value in episode_ids):
        raise EpisodeSchemaError("episode IDs must be SHA-256 strings")
    if len(set(episode_ids)) != len(episode_ids):
        raise EpisodeSchemaError("episode IDs must be unique")
    if not episode_ids:
        return np.zeros((0, 32), dtype=np.uint8)
    return np.ascontiguousarray(
        np.stack([np.frombuffer(bytes.fromhex(value), dtype=np.uint8) for value in episode_ids])
    )


def _metadata(value: Any, *, kind: str) -> dict[str, Any]:
    try:
        result = CF.decode_metadata(np.asarray(value))
    except (CF.CorpusFormatError, TypeError, ValueError) as error:
        raise EpisodeSchemaError(f"invalid {kind} metadata: {error}") from error
    expected = PUBLIC_METADATA if kind == "public" else PRIVILEGED_METADATA
    if set(result) != expected:
        raise EpisodeSchemaError(f"{kind} metadata fields mismatch")
    if (
        result["format"] != FORMAT
        or result["version"] != VERSION
        or result["schema_profile"] != SCHEMA_PROFILE
        or result["kind"] != kind
        or result["label_schema_sha256"]
        != CF.sha256_bytes(CF.canonical_json(L.label_schema_manifest()))
        or result["no_padding"] is not True
    ):
        raise EpisodeSchemaError(f"{kind} metadata identity mismatch")
    for name in (
        "board_table_sha256",
        "contract_sha256",
        "label_schema_sha256",
        "pair_sha256",
        "raw_compaction_payload_sha256",
        "raw_compaction_sha256",
        "rules_sha256",
        "source_binding_sha256",
        "stratum_registry_sha256",
    ):
        if not isinstance(result[name], str) or SHA256_RE.fullmatch(result[name]) is None:
            raise EpisodeSchemaError(f"{kind} metadata {name} is invalid")
    if result["generation_split"] not in CF.SPLIT_NAMES:
        raise EpisodeSchemaError(f"{kind} metadata generation split is invalid")
    for name in ("actor_turns", "episode_count", "shard_index", "transition_count"):
        if type(result[name]) is not int or result[name] < 0:
            raise EpisodeSchemaError(f"{kind} metadata {name} is invalid")
    if type(result["production_admissible"]) is not bool:
        raise EpisodeSchemaError("production_admissible must be boolean")
    if kind == "public":
        coverage = result["coverage"]
        if not isinstance(coverage, dict) or set(coverage) != COVERAGE_FIELDS:
            raise EpisodeSchemaError("public metadata coverage fields mismatch")
        if any(type(item) is not int or item < 0 for item in coverage.values()):
            raise EpisodeSchemaError("public metadata coverage values are invalid")
    elif not isinstance(result["counterfactual_semantics"], str) or not result[
        "counterfactual_semantics"
    ]:
        raise EpisodeSchemaError("counterfactual semantics must be nonempty text")
    return result


def _array(
    values: Mapping[str, Any], name: str, dtype: Any, shape: tuple[int, ...]
) -> np.ndarray:
    value = np.asarray(values[name])
    if value.dtype != np.dtype(dtype) or value.shape != shape:
        raise EpisodeSchemaError(
            f"{name} must use {np.dtype(dtype)} shape {shape}, got {value.dtype} {value.shape}"
        )
    return value


def _binary(value: np.ndarray, name: str) -> None:
    if np.any((value != 0) & (value != 1)):
        raise EpisodeSchemaError(f"{name} must be binary")


def validate_pair(
    public: Mapping[str, Any],
    privileged: Mapping[str, Any],
    *,
    require_complete_labels: bool,
) -> dict[str, Any]:
    if set(public) != set(PUBLIC_REQUIRED):
        raise EpisodeSchemaError("public members mismatch")
    if set(privileged) != set(PRIVILEGED_REQUIRED):
        raise EpisodeSchemaError("privileged members mismatch")
    public_meta = _metadata(public["metadata_json"], kind="public")
    privileged_meta = _metadata(privileged["metadata_json"], kind="privileged")
    common = COMMON_METADATA - {"kind"}
    if any(public_meta[name] != privileged_meta[name] for name in common):
        raise EpisodeSchemaError("public/privileged metadata bindings differ")
    transitions = public_meta["transition_count"]
    episodes = public_meta["episode_count"]
    if public_meta["actor_turns"] != 2 * transitions:
        raise EpisodeSchemaError("actor-turn count does not match both seats")
    if public_meta["production_admissible"] != require_complete_labels:
        raise EpisodeSchemaError("admission flag differs from validator mode")
    expected_pair = pair_sha256(
        public_meta["contract_sha256"],
        public_meta["shard_index"],
        public_meta["raw_compaction_sha256"],
        public_meta["raw_compaction_payload_sha256"],
    )
    if public_meta["pair_sha256"] != expected_pair:
        raise EpisodeSchemaError("pair digest does not bind its source descriptor")
    offsets = _array(public, "episode_offsets", np.uint32, (episodes + 1,))
    private_offsets = _array(
        privileged, "episode_offsets", np.uint32, (episodes + 1,)
    )
    if not np.array_equal(offsets, private_offsets):
        raise EpisodeSchemaError("public/privileged episode offsets differ")
    if (
        int(offsets[0]) != 0
        or int(offsets[-1]) != transitions
        or np.any(offsets[1:] <= offsets[:-1])
    ):
        raise EpisodeSchemaError("episode offsets are not strict/no-padding")
    episode_ids = _array(public, "episode_ids", np.uint8, (episodes, 32))
    private_ids = _array(privileged, "episode_ids", np.uint8, (episodes, 32))
    if not np.array_equal(episode_ids, private_ids):
        raise EpisodeSchemaError("public/privileged episode IDs differ")
    if len({bytes(row) for row in episode_ids}) != episodes:
        raise EpisodeSchemaError("episode IDs are not unique")

    actions = _array(public, "actions", np.int16, (transitions, 2, 5))
    for name, dtype in PUBLIC_SCALAR_DTYPES.items():
        _array(public, name, dtype, (transitions, 2))
    for name, dtype in PUBLIC_TRANSITION_DTYPES.items():
        _array(public, name, dtype, (transitions,))
    wire_type = np.asarray(public["wire_type"])
    if wire_type.ndim != 4 or wire_type.shape[:2] != (transitions, 2):
        raise EpisodeSchemaError("wire_type must have shape (N,2,H,W)")
    height, width = wire_type.shape[-2:]
    for name, dtype in PUBLIC_GRID_DTYPES.items():
        _array(public, name, dtype, (transitions, 2, height, width))
    for name, dtype in L.PUBLIC_LABEL_DTYPES.items():
        _array(public, name, dtype, (transitions, 2))
    wire_owner = np.asarray(public["wire_owner"])
    wire_army = np.asarray(public["wire_army"])
    visible = (wire_type != L.TYPE_FOG) & (
        wire_type != L.TYPE_STRUCTURE_IN_FOG
    )
    territory_contact = np.any(
        visible & (wire_owner == L.OWNER_OPP), axis=(-2, -1)
    )
    if not np.array_equal(
        np.asarray(public["territory_contact"], dtype=bool),
        territory_contact,
    ):
        raise EpisodeSchemaError(
            "territory_contact disagrees with the public wire frame"
        )
    actionable_contact = np.any(
        visible
        & (wire_owner == L.OWNER_OPP)
        & (wire_army >= L.ACTIONABLE_CONTACT_MIN_ARMY),
        axis=(-2, -1),
    )
    threat_present = np.asarray(
        public["security_min_visible_threat_distance"]
    ) != L.DISTANCE_UNREACHABLE
    if not np.array_equal(actionable_contact, threat_present):
        raise EpisodeSchemaError(
            "actionable contact disagrees with visible-threat presence"
        )
    if np.any(np.asarray(public["phase"]) > 4):
        raise EpisodeSchemaError("phase is outside the versioned five-way range")
    for name in (
        "conversion_source_owner_class",
        "conversion_destination_owner_class",
    ):
        if np.any(np.asarray(public[name]) > L.OWNER_CLASS_OUTSIDE):
            raise EpisodeSchemaError(f"{name} is outside the versioned owner classes")

    state_armies = _array(
        privileged, "state_armies", np.int32, (transitions, height, width)
    )
    del state_armies
    _array(privileged, "state_ownership", np.int8, (transitions, height, width))
    _array(privileged, "state_castles", np.uint8, (transitions, height, width))
    _array(privileged, "state_time", np.uint16, (transitions,))
    _array(privileged, "state_winner", np.int8, (transitions,))
    for name, dtype in PRIVILEGED_SCALAR_DTYPES.items():
        _array(privileged, name, dtype, (transitions, 2))
    for name, dtype in L.PRIVILEGED_LABEL_DTYPES.items():
        _array(privileged, name, dtype, (transitions, 2))
    terminal_indices = _array(
        privileged, "terminal_transition_indices", np.uint32, (episodes,)
    )
    if not np.array_equal(terminal_indices, offsets[1:] - 1):
        raise EpisodeSchemaError("terminal indices differ from episode offsets")
    _array(privileged, "terminal_armies", np.int32, (episodes, height, width))
    _array(privileged, "terminal_ownership", np.int8, (episodes, height, width))
    _array(privileged, "terminal_castles", np.uint8, (episodes, height, width))

    terminated = np.asarray(public["terminated"], dtype=bool)
    truncated = np.asarray(public["truncated"], dtype=bool)
    winner = np.asarray(public["winner"])
    terminal_result = np.asarray(public["terminal_result"])
    steps = np.asarray(public["episode_step"])
    resets = np.asarray(public["episode_reset"])
    sequences = np.asarray(public["episode_sequence"])
    lanes = np.asarray(public["episode_lane"])
    pools = np.asarray(public["pool_slot"])
    for episode in range(episodes):
        start, stop = int(offsets[episode]), int(offsets[episode + 1])
        if not np.array_equal(
            steps[start:stop].astype(np.int64), np.arange(stop - start)
        ):
            raise EpisodeSchemaError("episode steps are not zero-based consecutive")
        if int(resets[start]) != 1 or np.any(resets[start + 1 : stop] != 0):
            raise EpisodeSchemaError("episode reset markers are invalid")
        boundary = terminated[start:stop] | truncated[start:stop]
        if np.any(boundary[:-1]) or not bool(boundary[-1]):
            raise EpisodeSchemaError("episode boundary is not exactly final")
        if np.any(terminated[start:stop] & truncated[start:stop]):
            raise EpisodeSchemaError("episode boundary flags overlap")
        if (
            np.any(sequences[start:stop] != sequences[start])
            or np.any(lanes[start:stop] != lanes[start])
            or np.any(pools[start:stop] != pools[start])
        ):
            raise EpisodeSchemaError("episode identity changes inside an offset run")
        episode_contact = actionable_contact[start:stop]
        prior_contact = np.concatenate(
            (
                np.zeros((1, 2), dtype=bool),
                episode_contact[:-1],
            ),
            axis=0,
        )
        starts = episode_contact & ~prior_contact
        expected_first = np.zeros_like(starts)
        expected_recontact = np.zeros_like(starts)
        for seat in range(2):
            indices = np.flatnonzero(starts[:, seat])
            if indices.size:
                expected_first[indices[0], seat] = True
                expected_recontact[indices[1:], seat] = True
        if not np.array_equal(
            np.asarray(public["first_contact"][start:stop], dtype=bool),
            expected_first,
        ):
            raise EpisodeSchemaError(
                "first_contact disagrees with the complete actionable-contact run"
            )
        if not np.array_equal(
            np.asarray(public["recontact"][start:stop], dtype=bool),
            expected_recontact,
        ):
            raise EpisodeSchemaError(
                "recontact disagrees with the complete actionable-contact runs"
            )
        for name in (
            "behavior_policy_id",
            "behavior_route_id",
            "generation_stratum_id",
            "generation_matched_group_id",
            "generation_matched_member",
            "generation_focal_seat",
            "generation_provenance_id",
        ):
            if np.any(np.asarray(public[name])[start:stop] != np.asarray(public[name])[start]):
                raise EpisodeSchemaError(f"{name} changes inside an episode")
        stratum = np.asarray(public["generation_stratum_id"])[start:stop]
        if np.any(stratum[..., 0] != stratum[..., 1]):
            raise EpisodeSchemaError("generation stratum is not episode-level")
        if terminated[stop - 1] and winner[stop - 1] not in (0, 1):
            raise EpisodeSchemaError("terminal episode does not name a winner")
        if truncated[stop - 1] and winner[stop - 1] != -1:
            raise EpisodeSchemaError("truncated episode names a winner")
    boundary = terminated | truncated
    if np.any(winner[~boundary] != -1):
        raise EpisodeSchemaError("nonboundary transition names a winner")
    expected_result = np.full((transitions, 2), -2, dtype=np.int8)
    expected_result[truncated] = 0
    for seat in range(2):
        expected_result[:, seat] = np.where(
            terminated,
            np.where(winner == seat, np.int8(1), np.int8(-1)),
            expected_result[:, seat],
        )
    if not np.array_equal(terminal_result, expected_result):
        raise EpisodeSchemaError("terminal_result differs from boundary/winner truth")
    for name in (
        "episode_reset",
        "terminated",
        "truncated",
        "generation_matched_member",
        "generation_focal_seat",
        "behavior_value_valid",
        "build_eligible",
        "build_taken",
        *PUBLIC_BINARY_LABELS,
    ):
        _binary(np.asarray(public[name]), name)
    if np.any(np.asarray(public["generation_matched_group_id"]) == 0):
        raise EpisodeSchemaError("generation matched group contains reserved zero")
    provenance = np.asarray(public["generation_provenance_id"])
    if np.any((provenance != 1) & (provenance != 2)):
        raise EpisodeSchemaError("generation provenance code is unknown")
    if np.any((actions[..., 0] < 0) | (actions[..., 0] > 2)):
        raise EpisodeSchemaError("action kind is outside move/pass/build")
    if not np.array_equal(
        np.asarray(public["build_taken"]),
        (actions[..., 0] == L.KIND_BUILD).astype(np.uint8),
    ):
        raise EpisodeSchemaError("build_taken differs from action kind")
    for name in PRIVILEGED_BINARY_LABELS:
        _binary(np.asarray(privileged[name]), name)
    if require_complete_labels:
        if privileged_meta["counterfactual_oracle_id"] == A.ORACLE_ABSENT:
            raise EpisodeSchemaError("production labels require a named oracle")
        for horizon in L.CAPTURE_HORIZONS:
            if np.any(privileged[f"capture_within_{horizon}_valid"] != 1):
                raise EpisodeSchemaError("production capture labels are incomplete")
        if np.any(privileged["latest_recoverable_tick_valid"] != 1):
            raise EpisodeSchemaError("production recoverability labels are incomplete")
    elif privileged_meta["counterfactual_oracle_id"] == A.ORACLE_ABSENT:
        if np.any(privileged["latest_recoverable_tick_valid"] != 0):
            raise EpisodeSchemaError("absent oracle cannot emit valid certificates")
    expected_coverage = {
        "actor_turns": 2 * transitions,
        "build_eligible": int(np.count_nonzero(public["build_eligible"])),
        "builds": int(np.count_nonzero(public["build_taken"])),
        "complete_episodes": episodes,
        "territory_contact": int(
            np.count_nonzero(public["territory_contact"])
        ),
        "first_contact": int(np.count_nonzero(public["first_contact"])),
        "recontact": int(np.count_nonzero(public["recontact"])),
        "deathtouch": int(np.count_nonzero(public["deathtouch"])),
        "hard_draw": int(np.count_nonzero(public["hard_draw"])),
        "security_opponent_banking_signal": int(
            np.count_nonzero(public["security_opponent_banking_signal"])
        ),
        "conversion_intercepts": int(
            np.count_nonzero(public["conversion_intercepts"])
        ),
        "conversion_recalls": int(np.count_nonzero(public["conversion_recalls"])),
        "recoverability_valid": int(
            np.count_nonzero(privileged["latest_recoverable_tick_valid"])
        ),
    }
    for horizon in L.CAPTURE_HORIZONS:
        expected_coverage[f"capture_within_{horizon}"] = int(
            np.count_nonzero(privileged[f"capture_within_{horizon}"])
        )
        expected_coverage[f"capture_within_{horizon}_valid"] = int(
            np.count_nonzero(privileged[f"capture_within_{horizon}_valid"])
        )
    if public_meta["coverage"] != expected_coverage:
        raise EpisodeSchemaError("public coverage differs from pair payload")
    return {
        "actor_turns": 2 * transitions,
        "episode_count": episodes,
        "pair_sha256": public_meta["pair_sha256"],
        "transitions": transitions,
    }


__all__ = [
    "EpisodeSchemaError",
    "FORMAT",
    "PRIVILEGED_REQUIRED",
    "PUBLIC_REQUIRED",
    "SCHEMA_PROFILE",
    "VERSION",
    "episode_id_array",
    "pair_sha256",
    "schema_manifest",
    "schema_sha256",
    "validate_pair",
]
