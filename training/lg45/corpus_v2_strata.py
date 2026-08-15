"""Authenticated generation strata for the LG-45 production corpus.

The registry in this module is the only mapping from a production stratum
name to a numeric ID and a pair of public-only rollout routes.  Event labels
may confirm that a generated stress case worked, but they must never invent a
stratum after rollout.  Every admitted episode therefore carries a generated
provenance code and belongs to a board-matched, seat-swapped two-episode
group.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_admission as A


FORMAT = "lg45-production-generation-strata"
VERSION = 1
REGISTRY_CARDINALITY = 28
PROVENANCE_GENERATED = 1
PROVENANCE_INFERRED = 2
PROVENANCE_NAMES = {
    PROVENANCE_GENERATED: "generated-and-authenticated",
    PROVENANCE_INFERRED: "post-hoc-inferred-not-admissible",
}
ROUTE_IDS = {
    name: index
    for index, name in enumerate(
        (
            "expander", "random", "pass", "hunter", "harvester",
            "build_economy", "security", "collector", "builder_seed",
            "builder_chain", "frontier_sweep", "touch_finisher", "banker",
            "committed_rush", "feint_rush", "aborted_rush", "interceptor",
            "late_reserve", "castle_raider", "castle_hub_defender",
            "castle_hub_capture", "recontact_scout", "hard_draw_staller",
            "collector_attack", "collector_defense", "collector_reroute",
            "collector_recall",
        ),
        1,
    )
}


class StratumContractError(ValueError):
    """Generation provenance cannot support production admission."""


@dataclass(frozen=True)
class StratumSpec:
    id: int
    name: str
    split: str
    focal_route: str
    opponent_route: str
    family: str


_ROWS = (
    ("natural_train", "train", "expander", "random", "natural"),
    ("natural_development", "development", "expander", "random", "natural"),
    ("natural_final", "final", "expander", "random", "natural"),
    ("security_ordinary_expansion", "train", "expander", "security", "security"),
    ("security_opponent_banking", "train", "security", "banker", "security"),
    ("security_committed_rush", "train", "committed_rush", "late_reserve", "security"),
    ("security_interception", "train", "interceptor", "committed_rush", "security"),
    ("security_aborted_rush", "train", "aborted_rush", "interceptor", "security"),
    ("security_feint", "train", "feint_rush", "interceptor", "security"),
    ("security_late_reserve_evacuation", "train", "late_reserve", "committed_rush", "security"),
    ("collector_safe_continuation", "train", "collector", "collector_defense", "collector"),
    ("collector_profitable_collection", "train", "collector_attack", "collector", "collector"),
    ("collector_route_attrition", "train", "collector_reroute", "hunter", "collector"),
    ("collector_interception", "train", "collector_defense", "collector_attack", "collector"),
    ("collector_reroute", "train", "collector_reroute", "committed_rush", "collector"),
    ("collector_recall", "train", "collector_recall", "committed_rush", "collector"),
    ("collector_base_race_attack", "train", "collector_attack", "collector_defense", "collector"),
    ("collector_base_race_defense", "train", "collector_defense", "collector_attack", "collector"),
    ("castle_first_build_110_180_distance_6_9", "train", "builder_seed", "castle_raider", "castle"),
    ("castle_roi", "train", "build_economy", "castle_raider", "castle"),
    ("castle_anti_raid", "train", "castle_hub_defender", "castle_raider", "castle"),
    ("castle_hub_defense", "train", "castle_hub_defender", "castle_hub_capture", "castle"),
    ("castle_hub_capture", "train", "castle_hub_capture", "castle_hub_defender", "castle"),
    ("castle_multi_chain", "train", "builder_chain", "castle_raider", "castle"),
    ("recontact", "train", "recontact_scout", "hard_draw_staller", "contact"),
    ("late_800_1199", "train", "touch_finisher", "late_reserve", "late"),
    ("deathtouch", "train", "touch_finisher", "committed_rush", "late"),
    ("hard_draw", "train", "hard_draw_staller", "hard_draw_staller", "late"),
)

STRATA = tuple(
    StratumSpec(index, name, split, focal, opponent, family)
    for index, (name, split, focal, opponent, family) in enumerate(_ROWS, 1)
)
if len(STRATA) != REGISTRY_CARDINALITY:
    raise AssertionError("the production registry must contain exactly 28 strata")
if {item.name for item in STRATA} != set(A.REQUIRED_STRATA):
    raise AssertionError("production registry names differ from REQUIRED_STRATA")
if [item.id for item in STRATA] != list(range(1, REGISTRY_CARDINALITY + 1)):
    raise AssertionError("production stratum IDs must be dense and one-based")

BY_ID = {item.id: item for item in STRATA}
BY_NAME = {item.name: item for item in STRATA}


def registry_manifest() -> dict[str, Any]:
    return {
        "cardinality": REGISTRY_CARDINALITY,
        "format": FORMAT,
        "provenance_codes": [
            {"id": key, "name": value}
            for key, value in sorted(PROVENANCE_NAMES.items())
        ],
        "requirements": {
            "assignment_is_pre_action": True,
            "inferred_strata_are_not_admissible": True,
            "matched_group_size": 2,
            "same_board_within_group": True,
            "seat_swapped_focal_policy": True,
            "sticky_within_episode": True,
        },
        "strata": [
            {
                "family": item.family,
                "focal_route": item.focal_route,
                "focal_route_id": ROUTE_IDS[item.focal_route],
                "id": item.id,
                "name": item.name,
                "opponent_route": item.opponent_route,
                "opponent_route_id": ROUTE_IDS[item.opponent_route],
                "split": item.split,
            }
            for item in STRATA
        ],
        "version": VERSION,
    }


def registry_sha256() -> str:
    return CF.sha256_bytes(CF.canonical_json(registry_manifest()))


def strata_for_split(split: str) -> tuple[StratumSpec, ...]:
    if split not in CF.SPLIT_NAMES:
        raise StratumContractError(f"unknown split {split!r}")
    return tuple(item for item in STRATA if item.split == split)


def lane_schedule(
    *, split: str, lanes: int, route_ids: Mapping[str, int]
) -> dict[str, tuple[int, ...] | tuple[tuple[int, int], ...]]:
    """Return a deterministic adjacent-lane matched-pair schedule.

    Member zero runs ``(focal, opponent)`` and member one runs the exact seat
    swap.  Both lanes receive the same per-episode stratum ID.  Board pairing
    is a separate producer invariant and is authenticated by the ledger.
    """

    if type(lanes) is not int or lanes <= 0 or lanes % 2:
        raise StratumContractError("matched generation requires a positive even lane count")
    available = strata_for_split(split)
    if not available:
        raise StratumContractError(f"no registered strata for split {split}")
    missing = {
        route
        for item in available
        for route in (item.focal_route, item.opponent_route)
        if route not in route_ids
    }
    if missing:
        raise StratumContractError(f"registry references unknown routes {sorted(missing)}")
    routes: list[tuple[int, int]] = []
    stratum_ids: list[int] = []
    members: list[int] = []
    focal_seats: list[int] = []
    for lane in range(lanes):
        member = lane & 1
        item = available[(lane // 2) % len(available)]
        ordered = (
            (item.focal_route, item.opponent_route)
            if member == 0
            else (item.opponent_route, item.focal_route)
        )
        routes.append((route_ids[ordered[0]], route_ids[ordered[1]]))
        stratum_ids.append(item.id)
        members.append(member)
        focal_seats.append(member)
    return {
        "routes": tuple(routes),
        "stratum_ids": tuple(stratum_ids),
        "matched_members": tuple(members),
        "focal_seats": tuple(focal_seats),
    }


def matched_group_ids(
    episode_sequences: Any, *, lanes: int
) -> Any:
    """Canonical uint64 group IDs for ``(..., lane)`` episode sequences."""

    import numpy as np

    sequence = np.asarray(episode_sequences)
    if sequence.shape[-1:] != (lanes,) or sequence.dtype.kind not in "iu":
        raise StratumContractError("episode sequences must end in the lane axis")
    if lanes <= 0 or lanes % 2:
        raise StratumContractError("matched group IDs require an even lane count")
    if np.any(sequence < 0):
        raise StratumContractError("episode sequences must be nonnegative")
    lane_pair = np.arange(lanes, dtype=np.uint64) // np.uint64(2)
    groups_per_round = np.uint64(lanes // 2)
    result = sequence.astype(np.uint64) * groups_per_round + lane_pair + np.uint64(1)
    if np.any(result == 0):
        raise StratumContractError("matched group ID overflow")
    return np.ascontiguousarray(result)


def _episode_record(value: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "behavior_route_id",
        "board_id",
        "episode_id",
        "focal_seat",
        "matched_group_id",
        "matched_member",
        "provenance_id",
        "split",
        "stratum_id",
    }
    if not isinstance(value, Mapping) or set(value) != required:
        raise StratumContractError("stratum episode record fields mismatch")
    result = dict(value)
    for name in (
        "board_id",
        "focal_seat",
        "matched_group_id",
        "matched_member",
        "provenance_id",
        "stratum_id",
    ):
        if type(result[name]) is not int or result[name] < 0:
            raise StratumContractError(f"stratum record {name} is invalid")
    route = result["behavior_route_id"]
    if not isinstance(route, list) or len(route) != 2 or any(type(x) is not int or x <= 0 for x in route):
        raise StratumContractError("stratum record route pair is invalid")
    if result["split"] not in CF.SPLIT_NAMES:
        raise StratumContractError("stratum record split is invalid")
    if not isinstance(result["episode_id"], str) or CF.SHA256_RE.fullmatch(result["episode_id"]) is None:
        raise StratumContractError("stratum record episode ID is invalid")
    return result


def build_ledger(
    records: Iterable[Mapping[str, Any]],
    *,
    route_ids: Mapping[str, int] = ROUTE_IDS,
    require_complete_groups: bool,
) -> dict[str, Any]:
    """Authenticate generated assignments and count only complete matched pairs."""

    normalized = sorted(
        (_episode_record(item) for item in records),
        key=lambda item: (
            item["split"],
            item["matched_group_id"],
            item["matched_member"],
            item["episode_id"],
        ),
    )
    if len({item["episode_id"] for item in normalized}) != len(normalized):
        raise StratumContractError("stratum ledger has duplicate episode IDs")
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    invalid_provenance = 0
    for item in normalized:
        spec = BY_ID.get(item["stratum_id"])
        if spec is None:
            raise StratumContractError("stratum ledger references an unknown ID")
        if item["split"] != spec.split:
            raise StratumContractError("stratum assignment crosses its registered split")
        if item["provenance_id"] != PROVENANCE_GENERATED:
            invalid_provenance += 1
            continue
        groups.setdefault((item["split"], item["matched_group_id"]), []).append(item)

    counts = {name: 0 for name in sorted(A.REQUIRED_STRATA)}
    incomplete = 0
    authenticated_groups = 0
    for _, members in sorted(groups.items()):
        if len(members) != 2 or {item["matched_member"] for item in members} != {0, 1}:
            incomplete += len(members)
            continue
        members = sorted(members, key=lambda item: item["matched_member"])
        left, right = members
        if (
            left["stratum_id"] != right["stratum_id"]
            or left["board_id"] != right["board_id"]
            or left["focal_seat"] != 0
            or right["focal_seat"] != 1
        ):
            raise StratumContractError("matched group identity/board/seat balance is invalid")
        spec = BY_ID[left["stratum_id"]]
        expected = [route_ids[spec.focal_route], route_ids[spec.opponent_route]]
        if left["behavior_route_id"] != expected or right["behavior_route_id"] != expected[::-1]:
            raise StratumContractError("matched group routes do not implement its registry adapter")
        counts[spec.name] += 2
        authenticated_groups += 1
    if require_complete_groups and (incomplete or invalid_provenance):
        raise StratumContractError(
            "production strata require complete generated matched groups"
        )
    descriptor = {
        "authenticated_episode_count": sum(counts.values()),
        "authenticated_group_count": authenticated_groups,
        "episode_record_count": len(normalized),
        "episode_records_sha256": CF.sha256_bytes(
            CF.canonical_json(normalized)
        ),
        "incomplete_episode_count": incomplete,
        "inferred_episode_count": invalid_provenance,
        "registry_sha256": registry_sha256(),
        "strata_counts": counts,
    }
    return {
        **descriptor,
        "ledger_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }


def assert_split_board_disjoint(
    boards_by_split: Mapping[str, Sequence[str]],
) -> str:
    if set(boards_by_split) != set(CF.SPLIT_NAMES):
        raise StratumContractError(
            "board ledger must contain train/development/audit/final"
        )
    normalized: dict[str, list[str]] = {}
    for split, values in boards_by_split.items():
        if any(not isinstance(item, str) or CF.SHA256_RE.fullmatch(item) is None for item in values):
            raise StratumContractError(f"{split} board ledger contains an invalid digest")
        normalized[split] = sorted(set(values))
    for left_index, left in enumerate(CF.SPLIT_NAMES):
        for right in CF.SPLIT_NAMES[left_index + 1 :]:
            if set(normalized[left]) & set(normalized[right]):
                raise StratumContractError("natural split board ledgers overlap")
    return CF.sha256_bytes(CF.canonical_json(normalized))
