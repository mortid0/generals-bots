"""Fail-closed CPU orchestration for the frozen production-v1 rollout plan.

This module binds the already-frozen sampler roots to exact policy adapters,
but deliberately does not generate or publish corpus artifacts.  The atomic
unit is one board-matched, seat-swapped two-episode group.  Policy and stratum
identity are sticky within that group; every subsequent group starts fresh
public-memory/policy sessions, even when it reuses the same physical lane.

Only the sealed 5M and 50M target topologies are accepted.  Every manifest is
explicitly non-production and bulk generation remains disabled.
"""

from __future__ import annotations

import copy
import hashlib
from fractions import Fraction
from typing import Any, Mapping, Protocol

from jax import random as jrandom
import numpy as np

from competition.action_trace import action_trace_sha256, joint_action_sha256
from competition.subprocess_evaluation import action_is_legal, transition
from generals.core import game
from generals.core.game import GameState
from training import features as F
from training import memory as M
from training import wire as W
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_rollout as CR
from training.lg45 import corpus_v2_production_sampler as P
from training.lg45 import corpus_v2_strata as G
from training.lg45 import frozen_policy_adapters as A


FORMAT = "lg45-production-rollout-orchestrator-v1"
VERSION = 1
SNAPSHOT_FORMAT = "lg45-production-rollout-cursor-v1"
STICKY_SCOPE = "atomic-board-matched-seat-swapped-group"
SUPPORTED_TARGETS = (P.FIRST_TRANCHE_ACTOR_TURNS, P.FULL_ACTOR_TURNS)
FROZEN_POLICY_IDS = tuple(A.POLICIES)
SCRIPT_POLICY_ROUTES: Mapping[str, str] = {
    "script-expander": "expander",
    "script-random": "random",
}
REQUIREMENTS: Mapping[str, Any] = {
    "assignment_sticky_scope": STICKY_SCOPE,
    "final_calibration_last": True,
    "fresh_policy_sessions_per_member": True,
    "no_privileged_policy_inputs": True,
    "reset_between_group_identities": True,
    "resume_reproduces_group_assignment": True,
    "round_major_mapping": True,
    "seat_swap_within_group": True,
    "unique_board_within_root": True,
}
MANIFEST_FIELDS = frozenset(
    {
        "bulk_output_performed",
        "cpu_only",
        "format",
        "go_for_bulk_generation",
        "group_count",
        "groups",
        "lg45_gpu_throughput_status",
        "manifest_sha256",
        "matched_group_size",
        "policy_bindings",
        "production_ready",
        "requirements",
        "roots",
        "sampler_manifest_sha256",
        "stratum_group_targets",
        "target_actor_turns",
        "turn_quotas",
        "version",
    }
)
GROUP_FIELDS = frozenset(
    {
        "board_namespace",
        "board_slot",
        "episode_sequence",
        "family",
        "global_group_ordinal",
        "left_policy_id",
        "matched_group_size",
        "matchup_id",
        "members",
        "pair",
        "phase",
        "provenance_id",
        "reset_boundary_before",
        "right_policy_id",
        "root_group_id",
        "root_id",
        "root_index",
        "sticky_identity_sha256",
        "sticky_scope",
        "stratum",
        "stratum_id",
    }
)
SNAPSHOT_FIELDS = frozenset(
    {
        "cursor",
        "cursor_digest",
        "format",
        "manifest_sha256",
        "next_sticky_identity_sha256",
        "snapshot_sha256",
        "version",
    }
)


class ProductionRolloutContractError(RuntimeError):
    """A manifest, resume cursor, runtime, or exact-engine smoke failed closed."""


class PublicSession(Protocol):
    def act(self, frame: W.WireFrame) -> tuple[int, int, int, int, int]: ...


def _sha256(value: Any) -> str:
    return CF.sha256_bytes(CF.canonical_json(value))


def _clean_target(value: int) -> int:
    if type(value) is not int or value not in SUPPORTED_TARGETS:
        raise ValueError(f"target_actor_turns must be one of {SUPPORTED_TARGETS}")
    return value


def _fair_order(
    counts: Mapping[str, int], *, priorities: Mapping[str, int]
) -> tuple[str, ...]:
    """Deterministically spread a counted multiset without changing totals."""

    if (
        not isinstance(counts, Mapping)
        or not counts
        or set(counts) != set(priorities)
        or any(type(value) is not int or value <= 0 for value in counts.values())
    ):
        raise ProductionRolloutContractError("fair-order counts/priorities are invalid")
    keys = tuple(sorted(counts, key=lambda key: priorities[key]))
    total = sum(counts.values())
    used = {key: 0 for key in keys}
    result: list[str] = []
    for position in range(total):
        selected = max(
            keys,
            key=lambda key: (
                Fraction((position + 1) * counts[key], total) - used[key],
                -priorities[key],
            ),
        )
        used[selected] += 1
        result.append(selected)
    if used != dict(counts):
        raise AssertionError("fair order did not consume its exact multiset")
    return tuple(result)


def _stratum_pair_order(pair_counts: Mapping[str, int]) -> tuple[str, ...]:
    priorities = {name: G.BY_NAME[name].id for name in pair_counts}
    result = _fair_order(pair_counts, priorities=priorities)
    # Keep the orchestrator definition pinned to the sampler's frozen ordering.
    if result != P._fair_order(pair_counts):
        raise AssertionError("orchestrator/sampler fair orders diverged")
    return result


def _matchup_rows(phase: str) -> tuple[tuple[str, str, str], ...]:
    return tuple(
        (f"{left}-vs-{right}", left, right)
        for row_phase, left, right, _ in P.NATURAL_MATCHUPS
        if row_phase == phase
    )


def _natural_matchup_order(
    phase: str, target_actor_turns: int
) -> tuple[tuple[str, str, str], ...]:
    rows = _matchup_rows(phase)
    by_id = {matchup_id: (left, right) for matchup_id, left, right in rows}
    targets = P.natural_matchup_group_targets(target_actor_turns)[phase]
    if set(targets) != set(by_id):
        raise AssertionError("natural matchup target keys changed")
    order = _fair_order(
        targets,
        priorities={matchup_id: index for index, (matchup_id, _, _) in enumerate(rows)},
    )
    return tuple((matchup_id, *by_id[matchup_id]) for matchup_id in order)


def _policy_binding_manifest() -> dict[str, Any]:
    frozen = []
    for policy_id, spec in A.POLICIES.items():
        frozen.append(
            {
                "adapter_format": A.FORMAT,
                "artifact_path": spec.artifact_path,
                "artifact_sha256": spec.artifact_sha256,
                "policy_id": policy_id,
                "public_input_only": True,
                "runtime_kind": spec.runtime_kind,
            }
        )
    scripts = [
        {
            "policy_id": policy_id,
            "public_input_only": True,
            "route": route,
            "route_id": CR.SCRIPT_ROUTES[route],
            "runtime_kind": "public-script-transition-v1",
        }
        for policy_id, route in SCRIPT_POLICY_ROUTES.items()
    ]
    return {
        "frozen": frozen,
        "scripts": scripts,
        "stratum_registry_sha256": G.registry_sha256(),
    }


def _group_payload(
    *,
    global_ordinal: int,
    root_index: int,
    root: Mapping[str, Any],
    scheduled: Mapping[str, int],
    stratum: G.StratumSpec,
    matchup_id: str,
    left_policy_id: str,
    right_policy_id: str,
) -> dict[str, Any]:
    members = [
        {
            "focal_seat": member,
            "matched_member": member,
            "policies_by_seat": (
                [left_policy_id, right_policy_id]
                if member == 0
                else [right_policy_id, left_policy_id]
            ),
        }
        for member in (0, 1)
    ]
    return {
        "board_namespace": f"{root['root_id']}:{scheduled['board_slot']:06d}",
        "board_slot": scheduled["board_slot"],
        "episode_sequence": scheduled["episode_sequence"],
        "family": stratum.family,
        "global_group_ordinal": global_ordinal,
        "left_policy_id": left_policy_id,
        "matched_group_size": 2,
        "matchup_id": matchup_id,
        "members": members,
        "pair": scheduled["pair"],
        "phase": root["phase"],
        "provenance_id": G.PROVENANCE_GENERATED,
        "reset_boundary_before": True,
        "right_policy_id": right_policy_id,
        "root_group_id": scheduled["group_id"],
        "root_id": root["root_id"],
        "root_index": root_index,
        "sticky_scope": STICKY_SCOPE,
        "stratum": stratum.name,
        "stratum_id": stratum.id,
    }


def build_production_rollout_manifest(target_actor_turns: int) -> dict[str, Any]:
    """Bind frozen roots to deterministic group identities without executing them."""

    target = _clean_target(target_actor_turns)
    roots = P.production_roots(target)
    groups: list[dict[str, Any]] = []
    root_records: list[dict[str, Any]] = []
    natural_indices: dict[str, list[int]] = {
        phase: [] for phase in P.natural_matchup_group_targets(target)
    }
    prior_roots: list[str] = []

    for root_index, root in enumerate(roots):
        if root["board_exclusion_predecessors"] != prior_roots:
            raise AssertionError("frozen root predecessor exclusions changed")
        if root["lanes"] > P.MAX_REHEARSAL_LANES:
            raise AssertionError("frozen root exceeds the rehearsed lane cap")
        order = _stratum_pair_order(root["pair_counts"])
        schedule = P.board_group_schedule(
            lanes=root["lanes"],
            target_episode_sequences=root["target_episode_sequences"],
            pool_size=root["pool_size"],
        )
        start = len(groups)
        for scheduled in schedule:
            stratum = G.BY_NAME[order[scheduled["pair"]]]
            if stratum.name == "natural_train":
                matchup_id = "pending-natural-matchup"
                left_policy_id = "pending"
                right_policy_id = "pending"
            else:
                left_policy_id = f"script:{stratum.focal_route}"
                right_policy_id = f"script:{stratum.opponent_route}"
                matchup_id = f"{left_policy_id}-vs-{right_policy_id}"
            payload = _group_payload(
                global_ordinal=len(groups) + 1,
                root_index=root_index,
                root=root,
                scheduled=scheduled,
                stratum=stratum,
                matchup_id=matchup_id,
                left_policy_id=left_policy_id,
                right_policy_id=right_policy_id,
            )
            groups.append(payload)
            if stratum.name == "natural_train":
                natural_indices[root["phase"]].append(len(groups) - 1)
        stop = len(groups)
        root_records.append(
            {
                **copy.deepcopy(dict(root)),
                "global_group_ordinal_start": start + 1,
                "global_group_ordinal_stop_exclusive": stop + 1,
                "pair_stratum_order": list(order),
            }
        )
        prior_roots.append(root["root_id"])

    for phase, indices in natural_indices.items():
        order = _natural_matchup_order(phase, target)
        if len(order) != len(indices):
            raise AssertionError("natural group and matchup totals diverged")
        for index, (matchup_id, left, right) in zip(indices, order, strict=True):
            original = groups[index]
            groups[index] = _group_payload(
                global_ordinal=original["global_group_ordinal"],
                root_index=original["root_index"],
                root=roots[original["root_index"]],
                scheduled={
                    "board_slot": original["board_slot"],
                    "episode_sequence": original["episode_sequence"],
                    "group_id": original["root_group_id"],
                    "pair": original["pair"],
                },
                stratum=G.BY_NAME[original["stratum"]],
                matchup_id=matchup_id,
                left_policy_id=left,
                right_policy_id=right,
            )

    for group_record in groups:
        group_record["sticky_identity_sha256"] = _sha256(group_record)

    quota_rows = P.target_turn_quotas(target)
    stratum_targets: dict[str, int] = {}
    for row in quota_rows:
        name = row["stratum"]
        stratum_targets[name] = (
            stratum_targets.get(name, 0) + row["minimum_complete_groups"]
        )
    descriptor = {
        "bulk_output_performed": False,
        "cpu_only": True,
        "format": FORMAT,
        "go_for_bulk_generation": False,
        "group_count": len(groups),
        "groups": groups,
        "lg45_gpu_throughput_status": "deferred",
        "matched_group_size": 2,
        "policy_bindings": _policy_binding_manifest(),
        "production_ready": False,
        "requirements": dict(REQUIREMENTS),
        "roots": root_records,
        "sampler_manifest_sha256": P.production_manifest()["manifest_sha256"],
        "stratum_group_targets": stratum_targets,
        "target_actor_turns": target,
        "turn_quotas": list(quota_rows),
        "version": VERSION,
    }
    manifest = {**descriptor, "manifest_sha256": _sha256(descriptor)}
    validate_production_rollout_manifest(manifest)
    return manifest


def _validate_group_hash(group_record: Mapping[str, Any]) -> None:
    if not isinstance(group_record, Mapping):
        raise ProductionRolloutContractError("group record must be a mapping")
    if set(group_record) != GROUP_FIELDS:
        raise ProductionRolloutContractError("group record fields mismatch")
    payload = dict(group_record)
    identity = payload.pop("sticky_identity_sha256", None)
    if type(identity) is not str or identity != _sha256(payload):
        raise ProductionRolloutContractError("group sticky identity mismatch")
    members = payload.get("members")
    left = payload.get("left_policy_id")
    right = payload.get("right_policy_id")
    if members != [
        {"focal_seat": 0, "matched_member": 0, "policies_by_seat": [left, right]},
        {"focal_seat": 1, "matched_member": 1, "policies_by_seat": [right, left]},
    ]:
        raise ProductionRolloutContractError("group does not contain an exact seat swap")
    if (
        payload.get("sticky_scope") != STICKY_SCOPE
        or payload.get("matched_group_size") != 2
        or payload.get("reset_boundary_before") is not True
    ):
        raise ProductionRolloutContractError("group boundary/stickiness contract mismatch")


def validate_production_rollout_manifest(manifest: Mapping[str, Any]) -> None:
    """Validate exact frozen content, false readiness gates, and all identities."""

    if not isinstance(manifest, Mapping):
        raise ProductionRolloutContractError("production rollout manifest must be a mapping")
    if set(manifest) != MANIFEST_FIELDS:
        raise ProductionRolloutContractError("production rollout manifest fields mismatch")
    try:
        target = _clean_target(manifest["target_actor_turns"])
    except (KeyError, TypeError, ValueError) as error:
        raise ProductionRolloutContractError("manifest target is invalid") from error
    payload = dict(manifest)
    digest = payload.pop("manifest_sha256", None)
    if type(digest) is not str or digest != _sha256(payload):
        raise ProductionRolloutContractError("production rollout manifest hash mismatch")
    if (
        manifest.get("format") != FORMAT
        or manifest.get("version") != VERSION
        or manifest.get("production_ready") is not False
        or manifest.get("go_for_bulk_generation") is not False
        or manifest.get("bulk_output_performed") is not False
        or manifest.get("cpu_only") is not True
        or manifest.get("lg45_gpu_throughput_status") != "deferred"
        or manifest.get("matched_group_size") != 2
    ):
        raise ProductionRolloutContractError("manifest readiness/runtime gates mismatch")
    if (
        manifest.get("requirements") != dict(REQUIREMENTS)
        or manifest.get("policy_bindings") != _policy_binding_manifest()
        or manifest.get("sampler_manifest_sha256")
        != P.production_manifest()["manifest_sha256"]
        or manifest.get("turn_quotas") != list(P.target_turn_quotas(target))
    ):
        raise ProductionRolloutContractError("manifest frozen source bindings changed")
    groups = manifest.get("groups")
    roots = manifest.get("roots")
    if not isinstance(groups, list) or not isinstance(roots, list):
        raise ProductionRolloutContractError("manifest groups/roots must be lists")
    expected_roots = P.production_roots(target)
    if len(roots) != len(expected_roots):
        raise ProductionRolloutContractError("manifest root cardinality mismatch")
    seen_boards: set[tuple[str, int]] = set()
    seen_root_groups: set[tuple[str, int]] = set()
    calibration_started = False
    for index, group_record in enumerate(groups):
        _validate_group_hash(group_record)
        if group_record.get("global_group_ordinal") != index + 1:
            raise ProductionRolloutContractError("group ordinals are not contiguous")
        board = (group_record["root_id"], group_record["board_slot"])
        root_group = (group_record["root_id"], group_record["root_group_id"])
        if board in seen_boards or root_group in seen_root_groups:
            raise ProductionRolloutContractError("board/group identity was reused")
        seen_boards.add(board)
        seen_root_groups.add(root_group)
        is_calibration = group_record["phase"] == "natural-calibration"
        calibration_started = calibration_started or is_calibration
        if calibration_started and not is_calibration:
            raise ProductionRolloutContractError("natural calibration is not last")
    if len(groups) != manifest.get("group_count"):
        raise ProductionRolloutContractError("manifest group count mismatch")

    strata: dict[str, int] = {}
    matchups: dict[str, dict[str, int]] = {}
    for group_record in groups:
        name = group_record["stratum"]
        strata[name] = strata.get(name, 0) + 1
        if name == "natural_train":
            phase = group_record["phase"]
            phase_counts = matchups.setdefault(phase, {})
            matchup_id = group_record["matchup_id"]
            phase_counts[matchup_id] = phase_counts.get(matchup_id, 0) + 1
    if strata != manifest.get("stratum_group_targets"):
        raise ProductionRolloutContractError("manifest stratum quotas changed")
    if matchups != P.natural_matchup_group_targets(target):
        raise ProductionRolloutContractError("manifest natural matchup quotas changed")

    # Rebuild and compare all root schedules without recursively rebuilding a manifest.
    cursor = 0
    for root_index, (record, expected) in enumerate(zip(roots, expected_roots, strict=True)):
        source_fields = set(expected)
        expected_root_fields = source_fields | {
            "global_group_ordinal_start",
            "global_group_ordinal_stop_exclusive",
            "pair_stratum_order",
        }
        if not isinstance(record, dict) or set(record) != expected_root_fields:
            raise ProductionRolloutContractError("production root fields mismatch")
        if {key: record[key] for key in source_fields} != expected:
            raise ProductionRolloutContractError("frozen production root changed")
        if record.get("pair_stratum_order") != list(
            _stratum_pair_order(expected["pair_counts"])
        ):
            raise ProductionRolloutContractError("root stratum order changed")
        schedule = P.board_group_schedule(
            lanes=expected["lanes"],
            target_episode_sequences=expected["target_episode_sequences"],
            pool_size=expected["pool_size"],
        )
        root_groups = groups[cursor : cursor + len(schedule)]
        if len(root_groups) != len(schedule):
            raise ProductionRolloutContractError("root schedule is truncated")
        for actual, scheduled in zip(root_groups, schedule, strict=True):
            stratum = G.BY_NAME[record["pair_stratum_order"][scheduled["pair"]]]
            if (
                actual["root_index"] != root_index
                or actual["root_id"] != expected["root_id"]
                or any(actual[key] != scheduled[key] for key in ("board_slot", "episode_sequence", "pair"))
                or actual["root_group_id"] != scheduled["group_id"]
                or actual["board_namespace"]
                != f"{expected['root_id']}:{scheduled['board_slot']:06d}"
                or actual["phase"] != expected["phase"]
                or actual["stratum"] != stratum.name
                or actual["stratum_id"] != stratum.id
                or actual["family"] != stratum.family
                or actual["provenance_id"] != G.PROVENANCE_GENERATED
            ):
                raise ProductionRolloutContractError("round-major root mapping changed")
            if stratum.name == "natural_train":
                expected_matchups = {
                    matchup_id: (left, right)
                    for matchup_id, left, right in _matchup_rows(expected["phase"])
                }
                expected_policies = expected_matchups.get(actual["matchup_id"])
            else:
                left = f"script:{stratum.focal_route}"
                right = f"script:{stratum.opponent_route}"
                expected_policies = (left, right)
                if actual["matchup_id"] != f"{left}-vs-{right}":
                    expected_policies = None
            if expected_policies != (
                actual["left_policy_id"],
                actual["right_policy_id"],
            ):
                raise ProductionRolloutContractError("group policy assignment changed")
        if (
            record.get("global_group_ordinal_start") != cursor + 1
            or record.get("global_group_ordinal_stop_exclusive") != cursor + len(schedule) + 1
        ):
            raise ProductionRolloutContractError("root ordinal bounds changed")
        cursor += len(schedule)
    if cursor != len(groups):
        raise ProductionRolloutContractError("groups remain outside frozen roots")


def _initial_cursor_digest(manifest_sha256: str) -> str:
    return hashlib.sha256(
        b"lg45-production-rollout-cursor-v1\0" + bytes.fromhex(manifest_sha256)
    ).hexdigest()


def _advance_cursor_digest(current: str, sticky_identity_sha256: str) -> str:
    return hashlib.sha256(
        bytes.fromhex(current) + bytes.fromhex(sticky_identity_sha256)
    ).hexdigest()


class ProductionRolloutOrchestrator:
    """In-memory exact group cursor with authenticated restart/resume state."""

    def __init__(
        self, manifest: Mapping[str, Any], *, snapshot: Mapping[str, Any] | None = None
    ):
        validate_production_rollout_manifest(manifest)
        self._manifest = copy.deepcopy(dict(manifest))
        self._cursor = 0
        self._cursor_digest = _initial_cursor_digest(self._manifest["manifest_sha256"])
        if snapshot is not None:
            self._restore(snapshot)

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def complete(self) -> bool:
        return self._cursor == len(self._manifest["groups"])

    def current_group(self) -> dict[str, Any] | None:
        if self.complete:
            return None
        return copy.deepcopy(self._manifest["groups"][self._cursor])

    def commit_group(self, sticky_identity_sha256: str) -> None:
        current = self.current_group()
        if current is None:
            raise ProductionRolloutContractError("all manifest groups are already committed")
        if sticky_identity_sha256 != current["sticky_identity_sha256"]:
            raise ProductionRolloutContractError("cannot skip or substitute the next group")
        self._cursor_digest = _advance_cursor_digest(
            self._cursor_digest, sticky_identity_sha256
        )
        self._cursor += 1

    def snapshot(self) -> dict[str, Any]:
        next_identity = (
            None
            if self.complete
            else self._manifest["groups"][self._cursor]["sticky_identity_sha256"]
        )
        payload = {
            "cursor": self._cursor,
            "cursor_digest": self._cursor_digest,
            "format": SNAPSHOT_FORMAT,
            "manifest_sha256": self._manifest["manifest_sha256"],
            "next_sticky_identity_sha256": next_identity,
            "version": VERSION,
        }
        return {**payload, "snapshot_sha256": _sha256(payload)}

    def _restore(self, snapshot: Mapping[str, Any]) -> None:
        if not isinstance(snapshot, Mapping):
            raise ProductionRolloutContractError("resume snapshot must be a mapping")
        if set(snapshot) != SNAPSHOT_FIELDS:
            raise ProductionRolloutContractError("resume snapshot fields mismatch")
        payload = dict(snapshot)
        digest = payload.pop("snapshot_sha256", None)
        if type(digest) is not str or digest != _sha256(payload):
            raise ProductionRolloutContractError("resume snapshot hash mismatch")
        if (
            snapshot.get("format") != SNAPSHOT_FORMAT
            or snapshot.get("version") != VERSION
            or snapshot.get("manifest_sha256") != self._manifest["manifest_sha256"]
        ):
            raise ProductionRolloutContractError("resume snapshot identity mismatch")
        cursor = snapshot.get("cursor")
        if type(cursor) is not int or not 0 <= cursor <= len(self._manifest["groups"]):
            raise ProductionRolloutContractError("resume cursor is outside the manifest")
        expected_digest = _initial_cursor_digest(self._manifest["manifest_sha256"])
        for group_record in self._manifest["groups"][:cursor]:
            expected_digest = _advance_cursor_digest(
                expected_digest, group_record["sticky_identity_sha256"]
            )
        next_identity = (
            None
            if cursor == len(self._manifest["groups"])
            else self._manifest["groups"][cursor]["sticky_identity_sha256"]
        )
        if (
            snapshot.get("cursor_digest") != expected_digest
            or snapshot.get("next_sticky_identity_sha256") != next_identity
        ):
            raise ProductionRolloutContractError("resume snapshot does not reproduce assignment")
        self._cursor = cursor
        self._cursor_digest = expected_digest


class ScriptPublicSession:
    """One exact corpus script session retaining public memory and script state."""

    def __init__(self, *, route: str, seat: int, grid_dims: tuple[int, int], seed: int):
        if route not in CR.SCRIPT_ROUTES:
            raise ValueError(f"unknown exact script route {route!r}")
        if seat not in (0, 1):
            raise ValueError("seat must be 0 or 1")
        if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
            raise ValueError("script seed must be a uint32 integer")
        # Reuse the frozen adapter validator for competition dimensions/public ABI.
        A._grid_dims(grid_dims)
        self.route = route
        self.seat = seat
        self.grid_dims = grid_dims
        self._rng_key = jrandom.PRNGKey(seed)
        self._script_state = CR.initial_script_state(())
        self._memory: M.MemoryState | None = None
        self._last_turn: int | None = None

    def act(self, frame: W.WireFrame) -> tuple[int, int, int, int, int]:
        checked = A.normalize_public_frame(frame, self.grid_dims)
        turn = int(checked.turn)
        if self._last_turn is None:
            if turn != 0:
                raise ProductionRolloutContractError("a script session must begin at turn zero")
            next_memory = M.init_from_frame(checked)
        else:
            if turn != self._last_turn + 1:
                raise ProductionRolloutContractError("public script turns must be contiguous")
            assert self._memory is not None
            next_memory = M.update(self._memory, checked)
        padded_frame = F.pad_wire_frame(checked)
        padded_memory = F.pad_memory_state(next_memory)
        inputs = CR._script_inputs_one(padded_frame, padded_memory, self.grid_dims)
        split = jrandom.split(self._rng_key, 2)
        action_array, next_script_state = CR.scripted_transition(
            CR.SCRIPT_ROUTES[self.route], inputs, self._script_state, split[1]
        )
        action = tuple(int(value) for value in np.asarray(action_array, dtype=np.int32))
        if not A._public_action_legal(
            checked, next_memory, self.seat, self.grid_dims, action
        ):
            raise ProductionRolloutContractError("script emitted a public-illegal action")
        self._rng_key = split[0]
        self._script_state = next_script_state
        self._memory = next_memory
        self._last_turn = turn
        return action  # type: ignore[return-value]


class ExactPolicyRegistry:
    """Fail-closed opener for exact frozen and exact public-script sessions."""

    def __init__(
        self,
        *,
        prepared_native: Mapping[str, A.PreparedNativePolicy] | None = None,
        lg45_parent: A.LG45ParentAdapter | None = None,
    ):
        native = dict(prepared_native or {})
        if not set(native).issubset({"run3", "a9", "run42"}):
            raise ProductionRolloutContractError("native registry contains an unknown policy")
        for policy_id, prepared in native.items():
            if not isinstance(prepared, A.PreparedNativePolicy):
                raise TypeError("native registry values must be PreparedNativePolicy")
            spec = A.POLICIES[policy_id]
            if (
                prepared.policy_id != policy_id
                or prepared.manifest.get("artifact_sha256") != spec.artifact_sha256
                or prepared.manifest.get("public_input_only") is not True
                or prepared.manifest.get("production_ready") is not False
            ):
                raise ProductionRolloutContractError("prepared native identity mismatch")
        if lg45_parent is not None:
            if not isinstance(lg45_parent, A.LG45ParentAdapter):
                raise TypeError("lg45_parent must be an LG45ParentAdapter")
            spec = A.POLICIES["lg45-parent"]
            if (
                lg45_parent.manifest.get("artifact_sha256") != spec.artifact_sha256
                or lg45_parent.manifest.get("public_input_only") is not True
                or lg45_parent.manifest.get("production_ready") is not False
                or lg45_parent.manifest.get("compute_backend") != "cpu"
            ):
                raise ProductionRolloutContractError("LG45 parent identity/runtime mismatch")
        self._native = native
        self._lg45_parent = lg45_parent

    def open_session(
        self,
        policy_id: str,
        *,
        seat: int,
        grid_dims: tuple[int, int],
        seed: int,
    ) -> PublicSession:
        route = SCRIPT_POLICY_ROUTES.get(policy_id)
        if route is None and type(policy_id) is str and policy_id.startswith("script:"):
            route = policy_id.removeprefix("script:")
        if route is not None:
            return ScriptPublicSession(
                route=route, seat=seat, grid_dims=grid_dims, seed=seed
            )
        if policy_id in ("run3", "a9", "run42"):
            prepared = self._native.get(policy_id)
            if prepared is None:
                raise ProductionRolloutContractError(
                    f"exact native runtime {policy_id!r} was not prepared"
                )
            return prepared.open_session(seat=seat, grid_dims=grid_dims)
        if policy_id == "lg45-parent":
            if self._lg45_parent is None:
                raise ProductionRolloutContractError("exact LG45 parent was not loaded")
            return self._lg45_parent.open_cpu_session(seat=seat, grid_dims=grid_dims)
        raise ProductionRolloutContractError(f"unknown exact policy {policy_id!r}")


def _session_seed(sticky_identity_sha256: str, member: int, seat: int) -> int:
    payload = (
        b"lg45-production-session-seed-v1\0"
        + bytes.fromhex(sticky_identity_sha256)
        + bytes((member, seat))
    )
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def _close_session(session: PublicSession) -> None:
    close = getattr(session, "close", None)
    if callable(close):
        close()


def run_exact_group_smoke(
    group_record: Mapping[str, Any],
    initial_state: GameState,
    registry: ExactPolicyRegistry,
    *,
    max_turns: int = 2,
) -> dict[str, Any]:
    """Run both exact seat-swapped members; policies see WireFrame values only."""

    _validate_group_hash(group_record)
    if not isinstance(initial_state, GameState):
        raise TypeError("exact-engine boundary requires a GameState")
    if not isinstance(registry, ExactPolicyRegistry):
        raise TypeError("registry must be an ExactPolicyRegistry")
    if type(max_turns) is not int or not 1 <= max_turns <= P.EPISODE_HORIZON:
        raise ValueError("max_turns must be an integer in 1..1200")
    if int(initial_state.time) != 0 or int(initial_state.winner) != -1:
        raise ProductionRolloutContractError("group smoke requires a fresh turn-zero state")
    grid_dims = tuple(int(value) for value in np.asarray(initial_state.grid_dims))
    A._grid_dims(grid_dims)  # exact retained-policy competition dimension contract
    members: list[dict[str, Any]] = []
    for member_record in group_record["members"]:
        member = member_record["matched_member"]
        policies = member_record["policies_by_seat"]
        sessions: list[PublicSession] = []
        state = initial_state
        digests: list[str] = []
        actions_by_turn: list[list[list[int]]] = []
        try:
            sessions = [
                registry.open_session(
                    policies[seat],
                    seat=seat,
                    grid_dims=grid_dims,  # type: ignore[arg-type]
                    seed=_session_seed(
                        group_record["sticky_identity_sha256"], member, seat
                    ),
                )
                for seat in (0, 1)
            ]
            while len(digests) < max_turns and int(state.winner) < 0:
                actions = tuple(
                    sessions[seat].act(
                        W.encode_wire(game.get_observation(state, seat))
                    )
                    for seat in (0, 1)
                )
                if any(
                    not action_is_legal(state, seat, actions[seat])
                    for seat in (0, 1)
                ):
                    raise ProductionRolloutContractError(
                        "exact policy emitted an engine-illegal action"
                    )
                digests.append(joint_action_sha256(actions))
                actions_by_turn.append([list(action) for action in actions])
                state, _ = transition(state, actions)
        finally:
            for session in sessions:
                _close_session(session)
        members.append(
            {
                "action_trace_sha256": action_trace_sha256(digests),
                "actions": actions_by_turn,
                "matched_member": member,
                "policies_by_seat": list(policies),
                "session_boundary_was_fresh": True,
                "turns": len(digests),
            }
        )
    if [item["policies_by_seat"] for item in members] != [
        [group_record["left_policy_id"], group_record["right_policy_id"]],
        [group_record["right_policy_id"], group_record["left_policy_id"]],
    ]:
        raise AssertionError("runtime seat swap diverged from group manifest")
    return {
        "bulk_output_performed": False,
        "group_identity": group_record["sticky_identity_sha256"],
        "members": members,
        "passed": all(item["turns"] > 0 for item in members),
        "policy_input_type": "training.wire.WireFrame",
        "production_ready": False,
        "session_resets": 4,
    }


__all__ = [
    "FORMAT",
    "VERSION",
    "ExactPolicyRegistry",
    "ProductionRolloutContractError",
    "ProductionRolloutOrchestrator",
    "SCRIPT_POLICY_ROUTES",
    "REQUIREMENTS",
    "SNAPSHOT_FORMAT",
    "STICKY_SCOPE",
    "ScriptPublicSession",
    "build_production_rollout_manifest",
    "run_exact_group_smoke",
    "validate_production_rollout_manifest",
]
