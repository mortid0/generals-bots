"""Fail-closed production-v1 sampler plan and bounded rehearsal schedule.

This module freezes quotas and deterministic scheduling arithmetic, but it is
not a production rollout adapter.  In particular, the retained native/ZIP
policies listed here are not silently replaced by scripts for corpus
generation.  ``scripted_rehearsal_schedule`` is explicitly a mechanics-only
proxy used to measure simulator memory and throughput before those adapters
exist.

Percentages are expressed in basis points of compact actor turns.  Complete
matched groups are the durable unit, so group counts are lower bounds obtained
by rounding each turn quota up using the sealed routes-v4 measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_strata as G


FORMAT = "lg45-production-sampler-v1-plan"
VERSION = 1
BASIS_POINTS = 10_000
FIRST_TRANCHE_ACTOR_TURNS = 5_000_000
FULL_ACTOR_TURNS = 50_000_000
MAX_REHEARSAL_LANES = 520
BOARD_ALIGNMENT = 16
PRODUCTION_ROLLOUT_LENGTH = 40
EPISODE_HORIZON = 1_200
SEALED_ROUTES_V4_MATCHED_MANIFEST_SHA256 = (
    "e9d488070f14c7325980b897f6c8b56300d319e7538239d798d6d7c6409f69ad"
)


@dataclass(frozen=True)
class TurnQuota:
    phase: str
    stratum: str
    basis_points: int


# The mixed root is 90% of the corpus.  It remains natural-majority on its own
# (60/90 actor-turn points); the final 10% is a separate all-natural root.
TURN_QUOTAS = (
    TurnQuota("mixed", "natural_train", 6_000),
    TurnQuota("mixed", "security_ordinary_expansion", 100),
    TurnQuota("mixed", "security_opponent_banking", 100),
    TurnQuota("mixed", "security_committed_rush", 150),
    TurnQuota("mixed", "security_interception", 150),
    TurnQuota("mixed", "security_aborted_rush", 100),
    TurnQuota("mixed", "security_feint", 100),
    TurnQuota("mixed", "security_late_reserve_evacuation", 100),
    TurnQuota("mixed", "collector_safe_continuation", 75),
    TurnQuota("mixed", "collector_profitable_collection", 75),
    TurnQuota("mixed", "collector_route_attrition", 75),
    TurnQuota("mixed", "collector_interception", 75),
    TurnQuota("mixed", "collector_reroute", 75),
    TurnQuota("mixed", "collector_recall", 75),
    TurnQuota("mixed", "collector_base_race_attack", 75),
    TurnQuota("mixed", "collector_base_race_defense", 75),
    TurnQuota("mixed", "castle_first_build_110_180_distance_6_9", 200),
    TurnQuota("mixed", "castle_roi", 300),
    TurnQuota("mixed", "castle_anti_raid", 100),
    TurnQuota("mixed", "castle_hub_defense", 100),
    TurnQuota("mixed", "castle_hub_capture", 100),
    TurnQuota("mixed", "castle_multi_chain", 400),
    TurnQuota("mixed", "recontact", 200),
    TurnQuota("mixed", "late_800_1199", 80),
    TurnQuota("mixed", "deathtouch", 60),
    TurnQuota("mixed", "hard_draw", 60),
    TurnQuota("natural-calibration", "natural_train", 1_000),
)


# One complete 26-group routes-v4 cohort.  Actor turns include both policy
# seats in both members of a matched group.  Build counts are decoded from the
# exact action arrays, not inferred from eligibility.
MEASURED_GROUPS: Mapping[str, tuple[int, int]] = {
    "natural_train": (4_800, 0),
    "security_ordinary_expansion": (4_800, 0),
    "security_opponent_banking": (3_170, 0),
    "security_committed_rush": (4_800, 0),
    "security_interception": (4_800, 0),
    "security_aborted_rush": (4_800, 0),
    "security_feint": (4_800, 0),
    "security_late_reserve_evacuation": (4_800, 0),
    "collector_safe_continuation": (3_736, 0),
    "collector_profitable_collection": (1_214, 0),
    "collector_route_attrition": (4_800, 0),
    "collector_interception": (4_800, 0),
    "collector_reroute": (4_800, 0),
    "collector_recall": (4_800, 0),
    "collector_base_race_attack": (4_800, 0),
    "collector_base_race_defense": (4_800, 0),
    "castle_first_build_110_180_distance_6_9": (4_788, 0),
    "castle_roi": (3_200, 9),
    "castle_anti_raid": (3_062, 1),
    "castle_hub_defense": (4_800, 2),
    "castle_hub_capture": (4_800, 2),
    "castle_multi_chain": (4_150, 18),
    "recontact": (3_332, 0),
    "late_800_1199": (1_384, 0),
    "deathtouch": (2_120, 0),
    "hard_draw": (4_800, 0),
}


MEASURED_BUILD_ELIGIBLE = {
    "natural_train": 3_639,
    "security_ordinary_expansion": 4_192,
    "security_opponent_banking": 1_786,
    "security_committed_rush": 1_728,
    "security_interception": 4_258,
    "security_aborted_rush": 1_151,
    "security_feint": 2_823,
    "security_late_reserve_evacuation": 1_285,
    "collector_safe_continuation": 1_566,
    "collector_profitable_collection": 225,
    "collector_route_attrition": 3_649,
    "collector_interception": 3_948,
    "collector_reroute": 3_105,
    "collector_recall": 3_141,
    "collector_base_race_attack": 2_241,
    "collector_base_race_defense": 2_558,
    "castle_first_build_110_180_distance_6_9": 2_830,
    "castle_roi": 1_965,
    "castle_anti_raid": 334,
    "castle_hub_defense": 1_658,
    "castle_hub_capture": 2_192,
    "castle_multi_chain": 2_359,
    "recontact": 1_099,
    "late_800_1199": 354,
    "deathtouch": 517,
    "hard_draw": 0,
}


FROZEN_POLICIES = (
    {
        "id": "run3",
        "path": "artifacts/generals_arena_run3_20260807/run3_submission.zip",
        "sha256": "0dbbec6acfb8cfdc26ecf1314d5637340c3df0bee84f85587ff5aba054e66daa",
        "qualification": "frozen-local-cpp-e2e; no formal live-field rating",
        "rollout_adapter": None,
    },
    {
        "id": "a9",
        "path": "competition/submissions/a9_20260812/atlas-negative-candidate.zip",
        "sha256": "46af0bf715d54be8b4ce4820539e26ea11c3f0311c1d36e6eb627e012c6cea59",
        "qualification": "passed retained local gates; no fresh-board arena/Elo",
        "rollout_adapter": None,
    },
    {
        "id": "run42",
        "path": "artifacts/run42/opening-recovery/submission/native/actor-v2.bin",
        "sha256": "5565541db98ad6873d653f48da6ac6caa30bf4d7b9aae823517302b268c14638",
        "qualification": "native-runtime eligible; internal promotion explicitly false",
        "rollout_adapter": None,
    },
    {
        "id": "lg45-parent",
        "path": (
            "artifacts/lg45_bc_depth3_bootstrap_65k_20260813/checkpoints/"
            "milestones/step-00032768-fdbebdd29460.checkpoint"
        ),
        "sha256": "fdbebdd29460b6d7c9138abf460c5dbb3d5bc80192865e5bc2859994b4f2c353",
        "qualification": "frozen BC parent; not arena-qualified",
        "rollout_adapter": None,
    },
)


# Basis points are of the full corpus, not just the natural subset.  Both
# policies contribute behavior actions in each seat-swapped group.
NATURAL_MATCHUPS = (
    ("mixed", "a9", "run3", 1_400),
    ("mixed", "run3", "run42", 1_000),
    ("mixed", "a9", "run42", 800),
    ("mixed", "lg45-parent", "run3", 800),
    ("mixed", "lg45-parent", "a9", 800),
    ("mixed", "lg45-parent", "lg45-parent", 600),
    ("mixed", "script-expander", "script-random", 600),
    ("natural-calibration", "a9", "run3", 300),
    ("natural-calibration", "run3", "run42", 200),
    ("natural-calibration", "a9", "run42", 200),
    ("natural-calibration", "lg45-parent", "run3", 150),
    ("natural-calibration", "lg45-parent", "a9", 150),
)


RETAINED_TRAIN_DEMONSTRATOR_ACTIONS = {
    "Kubic": 113_178,
    "Mattz": 3_195,
    "ResBot": 311_621,
    "bca": 59_903,
    "bitterlessonpilled": 37_675,
    "candide": 10_579,
    "nanomena": 22_292,
    "thor": 85_225,
}
RETAINED_TRAIN_LABELLED_ACTIONS = 643_668


def _validate_constants() -> None:
    if sum(item.basis_points for item in TURN_QUOTAS) != BASIS_POINTS:
        raise AssertionError("production turn quotas must sum to 10,000 basis points")
    train_names = {item.name for item in G.strata_for_split("train")}
    quota_names = {item.stratum for item in TURN_QUOTAS}
    if quota_names != train_names or set(MEASURED_GROUPS) != train_names:
        raise AssertionError("production quotas/measurements differ from train strata")
    if set(MEASURED_BUILD_ELIGIBLE) != train_names:
        raise AssertionError("build-eligible measurements differ from train strata")
    natural = sum(
        item.basis_points for item in TURN_QUOTAS if item.stratum == "natural_train"
    )
    if natural != 7_000:
        raise AssertionError("production-v1 must remain exactly 70% natural")
    if sum(item[3] for item in NATURAL_MATCHUPS) != natural:
        raise AssertionError("natural matchup quotas differ from natural turn quota")


_validate_constants()


def target_turn_quotas(target_actor_turns: int) -> tuple[dict[str, Any], ...]:
    """Return exact actor-turn goals and whole-group lower bounds."""

    if type(target_actor_turns) is not int or target_actor_turns <= 0:
        raise ValueError("target_actor_turns must be a positive integer")
    if target_actor_turns % BASIS_POINTS:
        raise ValueError("target_actor_turns must be divisible by 10,000")
    rows = []
    for item in TURN_QUOTAS:
        turns = target_actor_turns * item.basis_points // BASIS_POINTS
        measured_turns, measured_builds = MEASURED_GROUPS[item.stratum]
        groups = (turns + measured_turns - 1) // measured_turns
        rows.append(
            {
                "actor_turns": turns,
                "basis_points": item.basis_points,
                "measured_actor_turns_per_group": measured_turns,
                "measured_builds_per_group": measured_builds,
                "minimum_complete_groups": groups,
                "phase": item.phase,
                "stratum": item.stratum,
            }
        )
    return tuple(rows)


def projected_builds(target_actor_turns: int) -> Fraction:
    """Project builds using each stratum's sealed routes-v4 action rate."""

    result = Fraction(0, 1)
    for item in target_turn_quotas(target_actor_turns):
        if item["measured_builds_per_group"]:
            result += Fraction(
                item["actor_turns"] * item["measured_builds_per_group"],
                item["measured_actor_turns_per_group"],
            )
    return result


def projected_build_eligible(target_actor_turns: int) -> Fraction:
    """Project build-eligible actor turns under the production-v1 mixture."""

    result = Fraction(0, 1)
    for item in target_turn_quotas(target_actor_turns):
        result += Fraction(
            item["actor_turns"] * MEASURED_BUILD_ELIGIBLE[item["stratum"]],
            item["measured_actor_turns_per_group"],
        )
    return result


def natural_matchup_group_targets(
    target_actor_turns: int,
) -> dict[str, dict[str, int]]:
    """Round natural matchup weights to exact phase-level complete-group totals."""

    quotas = target_turn_quotas(target_actor_turns)
    natural_groups = {
        item["phase"]: item["minimum_complete_groups"]
        for item in quotas
        if item["stratum"] == "natural_train"
    }
    result: dict[str, dict[str, int]] = {}
    for phase, groups in natural_groups.items():
        rows = [item for item in NATURAL_MATCHUPS if item[0] == phase]
        weight_total = sum(item[3] for item in rows)
        exact = [Fraction(groups * item[3], weight_total) for item in rows]
        counts = [value.numerator // value.denominator for value in exact]
        remaining = groups - sum(counts)
        order = sorted(
            range(len(rows)),
            key=lambda index: (exact[index] - counts[index], -index),
            reverse=True,
        )
        for index in order[:remaining]:
            counts[index] += 1
        result[phase] = {
            f"{left}-vs-{right}": count
            for (_, left, right, _), count in zip(rows, counts, strict=True)
        }
        if sum(result[phase].values()) != groups:
            raise AssertionError("natural matchup group rounding changed phase total")
    return result


def _phase_rows(phase: str) -> tuple[TurnQuota, ...]:
    rows = tuple(item for item in TURN_QUOTAS if item.phase == phase)
    if not rows:
        raise ValueError(f"unknown production sampler phase {phase!r}")
    return rows


def _pair_counts(phase: str, pairs: int) -> dict[str, int]:
    if type(pairs) is not int or pairs <= 0:
        raise ValueError("pairs must be a positive integer")
    rows = _phase_rows(phase)
    if pairs < len(rows):
        raise ValueError(
            f"{phase} needs at least {len(rows)} pairs to retain every positive quota"
        )
    weights = {
        item.stratum: Fraction(item.basis_points, MEASURED_GROUPS[item.stratum][0])
        for item in rows
    }
    counts = {item.stratum: 1 for item in rows}
    for _ in range(pairs - len(rows)):
        # D'Hondt with a one-pair rare-stratum floor.  The inverse measured
        # episode length converts actor-turn percentages to group counts.
        selected = max(
            rows,
            key=lambda item: (
                weights[item.stratum] / (counts[item.stratum] + 1),
                -item.basis_points,
                -G.BY_NAME[item.stratum].id,
            ),
        )
        counts[selected.stratum] += 1
    return counts


def _fair_order(counts: Mapping[str, int]) -> tuple[str, ...]:
    names = tuple(sorted(counts, key=lambda name: G.BY_NAME[name].id))
    total = sum(counts.values())
    used = {name: 0 for name in names}
    result = []
    for position in range(total):
        selected = max(
            names,
            key=lambda name: (
                Fraction((position + 1) * counts[name], total) - used[name],
                -G.BY_NAME[name].id,
            ),
        )
        used[selected] += 1
        result.append(selected)
    if used != dict(counts):
        raise AssertionError("weighted fair order failed to consume pair counts")
    return tuple(result)


def scripted_rehearsal_schedule(
    *, lanes: int, phase: str = "mixed", route_ids: Mapping[str, int]
) -> dict[str, Any]:
    """Return a <=520-lane mechanics proxy for one matched episode round.

    Natural groups use expander/random only in this rehearsal.  The result is
    therefore suitable for simulator memory/throughput evidence, never for
    production policy-mixture or quality claims.
    """

    if type(lanes) is not int or lanes <= 0 or lanes % 2:
        raise ValueError("rehearsal lanes must be a positive even integer")
    if lanes > MAX_REHEARSAL_LANES:
        raise ValueError(f"rehearsal lanes cannot exceed {MAX_REHEARSAL_LANES}")
    counts = _pair_counts(phase, lanes // 2)
    order = _fair_order(counts)
    routes = []
    strata = []
    members = []
    focal_seats = []
    pair_records = []
    for pair, name in enumerate(order):
        spec = G.BY_NAME[name]
        natural_proxy = name == "natural_train"
        normal = (
            ("expander", "random")
            if natural_proxy
            else (spec.focal_route, spec.opponent_route)
        )
        missing = [route for route in normal if route not in route_ids]
        if missing:
            raise ValueError(f"rehearsal route registry lacks {missing}")
        pair_records.append(
            {
                "natural_policy_proxy": natural_proxy,
                "pair": pair,
                "phase": phase,
                "stratum": name,
                "stratum_id": spec.id,
            }
        )
        for member in (0, 1):
            ordered = normal if member == 0 else normal[::-1]
            routes.append((route_ids[ordered[0]], route_ids[ordered[1]]))
            strata.append(spec.id)
            members.append(member)
            focal_seats.append(member)
    return {
        "focal_seats": tuple(focal_seats),
        "matched_members": tuple(members),
        "pair_counts": counts,
        "pairs": tuple(pair_records),
        "routes": tuple(routes),
        "stratum_ids": tuple(strata),
    }


def _sequences(values: Sequence[int]) -> tuple[int, ...]:
    if not values or any(type(value) is not int or value < 0 for value in values):
        raise ValueError("target episode sequences must be nonempty nonnegative integers")
    result = tuple(values)
    if result != tuple(sorted(set(result))):
        raise ValueError("target episode sequences must be sorted and unique")
    return result


def board_round_capacity(target_episode_sequences: Sequence[int]) -> int:
    """Return the per-pair board block needed through the last target round."""

    return _sequences(target_episode_sequences)[-1] + 1


def initial_pool_slots(
    *, lanes: int, target_episode_sequences: Sequence[int]
) -> np.ndarray:
    """Give each lane pair a disjoint contiguous block of episode boards."""

    if type(lanes) is not int or lanes <= 0 or lanes % 2:
        raise ValueError("matched board scheduling needs a positive even lane count")
    capacity = board_round_capacity(target_episode_sequences)
    return np.repeat(
        np.arange(lanes // 2, dtype=np.int64) * capacity, 2
    ).astype(np.int32)


def minimum_pool_size(
    *, lanes: int, target_episode_sequences: Sequence[int]
) -> int:
    if type(lanes) is not int or lanes <= 0 or lanes % 2:
        raise ValueError("matched board scheduling needs a positive even lane count")
    required = max(
        lanes,
        (lanes // 2) * board_round_capacity(target_episode_sequences),
    )
    return ((required + BOARD_ALIGNMENT - 1) // BOARD_ALIGNMENT) * BOARD_ALIGNMENT


def board_group_schedule(
    *, lanes: int, target_episode_sequences: Sequence[int], pool_size: int
) -> tuple[dict[str, int], ...]:
    """Return unique board/group identities for every selected complete round."""

    target = _sequences(target_episode_sequences)
    starts = initial_pool_slots(lanes=lanes, target_episode_sequences=target)
    required = minimum_pool_size(lanes=lanes, target_episode_sequences=target)
    if type(pool_size) is not int or pool_size < required:
        raise ValueError(f"pool_size must be at least {required} for unique group boards")
    groups_per_round = lanes // 2
    result = []
    for episode_sequence in target:
        for pair in range(groups_per_round):
            board_slot = int(starts[2 * pair]) + episode_sequence
            result.append(
                {
                    "board_slot": board_slot,
                    "episode_sequence": episode_sequence,
                    "group_id": episode_sequence * groups_per_round + pair + 1,
                    "pair": pair,
                }
            )
    board_slots = [item["board_slot"] for item in result]
    group_ids = [item["group_id"] for item in result]
    if len(board_slots) != len(set(board_slots)) or len(group_ids) != len(set(group_ids)):
        raise AssertionError("board/group schedule is not unique")
    return tuple(result)


def audit_frozen_policies(repository: Path | str) -> tuple[dict[str, Any], ...]:
    """Authenticate the exact local policy bytes without changing them."""

    root = Path(repository).resolve()
    result = []
    for item in FROZEN_POLICIES:
        path = root / item["path"]
        present = path.is_file() and not path.is_symlink()
        actual = CF.file_sha256(path) if present else None
        result.append(
            {
                **item,
                "actual_sha256": actual,
                "authenticated": present and actual == item["sha256"],
                "present": present,
            }
        )
    return tuple(result)


def _split_counts(
    counts: Mapping[str, int], *, maximum_pairs: int
) -> tuple[dict[str, int], ...]:
    positive = {name: int(count) for name, count in counts.items() if count}
    order = _fair_order(positive)
    result = []
    for start in range(0, len(order), maximum_pairs):
        part: dict[str, int] = {}
        for name in order[start : start + maximum_pairs]:
            part[name] = part.get(name, 0) + 1
        result.append(part)
    return tuple(result)


def _root_descriptor(
    *,
    root_id: str,
    phase: str,
    pair_counts: Mapping[str, int],
    rounds: int,
    seed: int,
    predecessors: Sequence[str],
) -> dict[str, Any]:
    pairs = sum(pair_counts.values())
    lanes = 2 * pairs
    target = tuple(range(rounds))
    source_chunks = rounds * (EPISODE_HORIZON // PRODUCTION_ROLLOUT_LENGTH)
    actor_turns = sum(
        count * rounds * MEASURED_GROUPS[name][0]
        for name, count in pair_counts.items()
    )
    return {
        "actor_turns_projected_from_routes_v4": actor_turns,
        "board_exclusion_predecessors": list(predecessors),
        "complete_episodes": 2 * pairs * rounds,
        "complete_groups": pairs * rounds,
        "episode_horizon": EPISODE_HORIZON,
        "final_natural_calibration": phase == "natural-calibration",
        "lanes": lanes,
        "pair_counts": dict(pair_counts),
        "pairs": pairs,
        "phase": phase,
        "pool_size": minimum_pool_size(
            lanes=lanes, target_episode_sequences=target
        ),
        "raw_actor_turns_ceiling": (
            lanes * PRODUCTION_ROLLOUT_LENGTH * 2 * source_chunks
        ),
        "rollout_length": PRODUCTION_ROLLOUT_LENGTH,
        "root_id": root_id,
        "seed": seed,
        "source_chunks": source_chunks,
        "target_episode_sequences": list(target),
        "unique_board_formula": "pair*round_capacity+episode_sequence",
    }


def production_roots(target_actor_turns: int) -> tuple[dict[str, Any], ...]:
    """Decompose exact quota minima into resumable roots of at most 520 lanes."""

    if target_actor_turns == FIRST_TRANCHE_ACTOR_TURNS:
        mixed_rounds = 4
    elif target_actor_turns == FULL_ACTOR_TURNS:
        mixed_rounds = 50
    else:
        raise ValueError("root topology is frozen only for the 5M and 50M targets")
    quotas = target_turn_quotas(target_actor_turns)
    mixed = [item for item in quotas if item["phase"] == "mixed"]
    calibration = [
        item for item in quotas if item["phase"] == "natural-calibration"
    ]
    if len(calibration) != 1 or calibration[0]["stratum"] != "natural_train":
        raise AssertionError("natural calibration quota must be one natural row")
    base = {
        item["stratum"]: item["minimum_complete_groups"] // mixed_rounds
        for item in mixed
    }
    residual = {
        item["stratum"]: item["minimum_complete_groups"] % mixed_rounds
        for item in mixed
    }
    if sum(base.values()) > MAX_REHEARSAL_LANES // 2:
        raise AssertionError("frozen mixed root exceeds the 520-lane cap")

    roots = []
    prior: list[str] = []
    seed = 47_101 if target_actor_turns == FIRST_TRANCHE_ACTOR_TURNS else 50_101

    def append(phase: str, counts: Mapping[str, int], rounds: int) -> None:
        nonlocal seed
        root_id = f"{phase}-{len(roots):02d}"
        roots.append(
            _root_descriptor(
                root_id=root_id,
                phase=phase,
                pair_counts=counts,
                rounds=rounds,
                seed=seed,
                predecessors=tuple(prior),
            )
        )
        prior.append(root_id)
        seed += 1

    append("mixed", base, mixed_rounds)
    for part in _split_counts(
        residual, maximum_pairs=MAX_REHEARSAL_LANES // 2
    ):
        append("mixed", part, 1)

    calibration_groups = calibration[0]["minimum_complete_groups"]
    full_rounds, remainder = divmod(
        calibration_groups, MAX_REHEARSAL_LANES // 2
    )
    if full_rounds:
        append(
            "natural-calibration",
            {"natural_train": MAX_REHEARSAL_LANES // 2},
            full_rounds,
        )
    if remainder:
        append("natural-calibration", {"natural_train": remainder}, 1)

    if any(item["lanes"] > MAX_REHEARSAL_LANES for item in roots):
        raise AssertionError("production root exceeds the rehearsed lane ceiling")
    if sum(item["complete_groups"] for item in roots) != sum(
        item["minimum_complete_groups"] for item in quotas
    ):
        raise AssertionError("production roots do not realize exact group minima")
    return tuple(roots)


def production_manifest() -> dict[str, Any]:
    first = target_turn_quotas(FIRST_TRANCHE_ACTOR_TURNS)
    full = target_turn_quotas(FULL_ACTOR_TURNS)
    first_groups = sum(item["minimum_complete_groups"] for item in first)
    full_groups = sum(item["minimum_complete_groups"] for item in full)
    builds = projected_builds(FULL_ACTOR_TURNS)
    build_eligible = projected_build_eligible(FULL_ACTOR_TURNS)
    descriptor = {
        "basis_points": BASIS_POINTS,
        "blockers": [
            "retained frozen policies have no corpus rollout adapters",
            "this sampler plan is not wired into the production generator",
            "production admission and recoverability gates remain fail-closed",
        ],
        "final_natural_calibration_basis_points": 1_000,
        "first_tranche": {
            "actor_turns": FIRST_TRANCHE_ACTOR_TURNS,
            "minimum_complete_groups": first_groups,
            "minimum_complete_episodes": 2 * first_groups,
            "projected_build_eligible_floor": int(
                projected_build_eligible(FIRST_TRANCHE_ACTOR_TURNS)
            ),
            "projected_builds_floor": int(
                projected_builds(FIRST_TRANCHE_ACTOR_TURNS)
            ),
            "natural_matchup_group_targets": natural_matchup_group_targets(
                FIRST_TRANCHE_ACTOR_TURNS
            ),
            "roots": list(production_roots(FIRST_TRANCHE_ACTOR_TURNS)),
            "turn_quotas": list(first),
        },
        "format": FORMAT,
        "frozen_policies": [dict(item) for item in FROZEN_POLICIES],
        "full_target": {
            "actor_turns": FULL_ACTOR_TURNS,
            "minimum_complete_groups": full_groups,
            "minimum_complete_episodes": 2 * full_groups,
            "projected_build_eligible_floor": (
                build_eligible.numerator // build_eligible.denominator
            ),
            "projected_builds_denominator": builds.denominator,
            "projected_builds_floor": builds.numerator // builds.denominator,
            "projected_builds_numerator": builds.numerator,
            "natural_matchup_group_targets": natural_matchup_group_targets(
                FULL_ACTOR_TURNS
            ),
            "roots": list(production_roots(FULL_ACTOR_TURNS)),
            "turn_quotas": list(full),
        },
        "go_for_bulk_generation": False,
        "matched_group_size": 2,
        "natural_matchups": [
            {"basis_points": weight, "left": left, "phase": phase, "right": right}
            for phase, left, right, weight in NATURAL_MATCHUPS
        ],
        "natural_total_basis_points": 7_000,
        "retained_train_demonstrator_actions": dict(
            RETAINED_TRAIN_DEMONSTRATOR_ACTIONS
        ),
        "retained_train_labelled_actions": RETAINED_TRAIN_LABELLED_ACTIONS,
        "routes_v4_measurement_manifest_sha256": (
            SEALED_ROUTES_V4_MATCHED_MANIFEST_SHA256
        ),
        "turn_quotas": [item.__dict__ for item in TURN_QUOTAS],
        "version": VERSION,
    }
    return {
        **descriptor,
        "manifest_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }


__all__ = [
    "BASIS_POINTS",
    "FIRST_TRANCHE_ACTOR_TURNS",
    "FORMAT",
    "FROZEN_POLICIES",
    "FULL_ACTOR_TURNS",
    "MAX_REHEARSAL_LANES",
    "MEASURED_BUILD_ELIGIBLE",
    "MEASURED_GROUPS",
    "NATURAL_MATCHUPS",
    "PRODUCTION_ROLLOUT_LENGTH",
    "RETAINED_TRAIN_DEMONSTRATOR_ACTIONS",
    "TURN_QUOTAS",
    "VERSION",
    "audit_frozen_policies",
    "board_group_schedule",
    "board_round_capacity",
    "initial_pool_slots",
    "minimum_pool_size",
    "natural_matchup_group_targets",
    "production_manifest",
    "production_roots",
    "projected_build_eligible",
    "projected_builds",
    "scripted_rehearsal_schedule",
    "target_turn_quotas",
]
