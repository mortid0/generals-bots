"""Strict in-order public/privileged assembly for episode-major labels."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_admission as A
from training.lg45 import corpus_v2_episode_compactor as E
from training.lg45 import corpus_v2_episode_schema as S
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_materializer as M
from training.lg45 import corpus_v2_oracle as O
from training.lg45 import corpus_v2_parallel_labels as P


FORMAT = "lg45-episode-major-materializer-contract"
VERSION = 3


class EpisodeMaterializationError(RuntimeError):
    """Ordered worker labels cannot form a valid separated shard pair."""


@dataclass(frozen=True)
class EpisodeMaterializedPair:
    public: dict[str, np.ndarray]
    privileged: dict[str, np.ndarray]
    pair_sha256: str
    label_root_sha256: str
    actor_turns: int
    episode_count: int
    transitions: int
    complete_labels: bool


def _sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or CF.SHA256_RE.fullmatch(value) is None:
        raise EpisodeMaterializationError(f"{name} must be a SHA-256")
    return value


def _bind_oracle_worker_spec(
    oracle_id: str, value: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """Return a JSON-native immutable worker spec or fail closed.

    A named oracle ID alone is not enough provenance for a durable corpus: an
    auditor must be able to recover the exact provider, finite policy families,
    horizon, and budget that produced the certificates.  The spec carries its
    own digest and is also covered by the materializer contract digest.
    """

    if oracle_id == A.ORACLE_ABSENT:
        if value is not None:
            raise EpisodeMaterializationError(
                "absent oracle cannot bind a worker spec"
            )
        return None
    if not isinstance(value, Mapping):
        raise EpisodeMaterializationError(
            "named oracle requires a manifest-bound worker spec"
        )
    try:
        normalized = json.loads(CF.canonical_json(dict(value)))
    except (TypeError, ValueError, UnicodeError) as error:
        raise EpisodeMaterializationError(
            "oracle worker spec must be canonical JSON"
        ) from error
    if not isinstance(normalized, dict) or normalized.get("oracle_id") != oracle_id:
        raise EpisodeMaterializationError(
            "oracle worker spec ID differs from the materializer oracle"
        )
    digest = normalized.get("worker_spec_sha256")
    _sha(digest, "counterfactual_oracle_worker_spec.worker_spec_sha256")
    unsigned = {
        name: item
        for name, item in normalized.items()
        if name != "worker_spec_sha256"
    }
    if digest != CF.sha256_bytes(CF.canonical_json(unsigned)):
        raise EpisodeMaterializationError("oracle worker spec digest mismatch")
    return normalized


def build_contract(
    *,
    compaction_contract_sha256: str,
    board_table_sha256: str,
    rules_sha256: str,
    source_binding_sha256: str,
    counterfactual_oracle_id: str,
    generation_split: str,
    stratum_registry_sha256: str,
    production_complete_labels: bool | None = None,
    counterfactual_semantics: str | None = None,
    counterfactual_oracle_worker_spec: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    oracle_id = O.validate_oracle_id(counterfactual_oracle_id, allow_absent=True)
    oracle_worker_spec = _bind_oracle_worker_spec(
        oracle_id, counterfactual_oracle_worker_spec
    )
    if production_complete_labels is None:
        production_complete_labels = oracle_id != A.ORACLE_ABSENT
    if type(production_complete_labels) is not bool:
        raise EpisodeMaterializationError(
            "production_complete_labels must be boolean"
        )
    if oracle_id == A.ORACLE_ABSENT and production_complete_labels:
        raise EpisodeMaterializationError(
            "absent oracle cannot provide production-complete labels"
        )
    if counterfactual_semantics is None:
        counterfactual_semantics = (
            "engineering absent oracle; bounded recoverability unknown and invalid"
            if oracle_id == A.ORACLE_ABSENT
            else "manifest-bound named oracle with caller-declared completeness"
        )
    if not isinstance(counterfactual_semantics, str) or not counterfactual_semantics:
        raise EpisodeMaterializationError(
            "counterfactual_semantics must be nonempty text"
        )
    if generation_split not in CF.SPLIT_NAMES:
        raise EpisodeMaterializationError("generation_split is invalid")
    root = Path(__file__).resolve().parents[2]
    source_names = [
        "training/lg45/corpus_format.py",
        "training/lg45/corpus_v2_admission.py",
        "training/lg45/corpus_v2_episode_materializer.py",
        "training/lg45/corpus_v2_episode_schema.py",
        "training/lg45/corpus_v2_parallel_labels.py",
        "training/lg45/corpus_v2_labels.py",
        "training/lg45/corpus_v2_materializer.py",
        "training/lg45/corpus_v2_oracle.py",
        "training/lg45/corpus_v2_strata.py",
    ]
    if oracle_id != A.ORACLE_ABSENT:
        source_names.extend(
            (
                "training/lg45/corpus_v2_bounded_oracle.py",
                "training/lg45/corpus_v2_exact_subset_oracle.py",
                "training/lg45/corpus_v2_generals_oracle.py",
            )
        )
    sources = {
        name: CF.file_sha256(root / name)
        for name in source_names
    }
    descriptor = {
        "board_table_sha256": _sha(board_table_sha256, "board_table_sha256"),
        "compaction_contract_sha256": _sha(
            compaction_contract_sha256, "compaction_contract_sha256"
        ),
        "counterfactual_oracle_id": oracle_id,
        "counterfactual_oracle_worker_spec": oracle_worker_spec,
        "counterfactual_semantics": counterfactual_semantics,
        "format": FORMAT,
        "generation_split": generation_split,
        "label_schema_sha256": CF.sha256_bytes(
            CF.canonical_json(L.label_schema_manifest())
        ),
        "production_complete_labels": production_complete_labels,
        "rules_sha256": _sha(rules_sha256, "rules_sha256"),
        "schema_sha256": S.schema_sha256(),
        "source_binding_sha256": _sha(
            source_binding_sha256, "source_binding_sha256"
        ),
        "stratum_registry_sha256": _sha(
            stratum_registry_sha256, "stratum_registry_sha256"
        ),
        "source_sha256": sources,
        "version": VERSION,
    }
    return {
        **descriptor,
        "contract_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }


def validate_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    expected = {
        "board_table_sha256",
        "compaction_contract_sha256",
        "contract_sha256",
        "counterfactual_oracle_id",
        "counterfactual_oracle_worker_spec",
        "counterfactual_semantics",
        "format",
        "generation_split",
        "label_schema_sha256",
        "production_complete_labels",
        "rules_sha256",
        "schema_sha256",
        "source_binding_sha256",
        "source_sha256",
        "stratum_registry_sha256",
        "version",
    }
    if not isinstance(contract, Mapping) or set(contract) != expected:
        raise EpisodeMaterializationError("episode materializer contract fields mismatch")
    value = dict(contract)
    if value["format"] != FORMAT or value["version"] != VERSION:
        raise EpisodeMaterializationError("episode materializer contract identity mismatch")
    bound = {name: item for name, item in value.items() if name != "contract_sha256"}
    if value["contract_sha256"] != CF.sha256_bytes(CF.canonical_json(bound)):
        raise EpisodeMaterializationError("episode materializer contract digest mismatch")
    if value["schema_sha256"] != S.schema_sha256():
        raise EpisodeMaterializationError("episode materializer schema hash mismatch")
    root = Path(__file__).resolve().parents[2]
    expected_sources = {
        "training/lg45/corpus_format.py",
        "training/lg45/corpus_v2_admission.py",
        "training/lg45/corpus_v2_episode_materializer.py",
        "training/lg45/corpus_v2_episode_schema.py",
        "training/lg45/corpus_v2_parallel_labels.py",
        "training/lg45/corpus_v2_labels.py",
        "training/lg45/corpus_v2_materializer.py",
        "training/lg45/corpus_v2_oracle.py",
        "training/lg45/corpus_v2_strata.py",
    }
    oracle = O.validate_oracle_id(value["counterfactual_oracle_id"], allow_absent=True)
    if _bind_oracle_worker_spec(
        oracle, value["counterfactual_oracle_worker_spec"]
    ) != value["counterfactual_oracle_worker_spec"]:
        raise EpisodeMaterializationError(
            "counterfactual oracle worker spec is not canonical"
        )
    if oracle != A.ORACLE_ABSENT:
        expected_sources.update(
            {
                "training/lg45/corpus_v2_bounded_oracle.py",
                "training/lg45/corpus_v2_exact_subset_oracle.py",
                "training/lg45/corpus_v2_generals_oracle.py",
            }
        )
    if (
        not isinstance(value["source_sha256"], dict)
        or set(value["source_sha256"]) != expected_sources
    ):
        raise EpisodeMaterializationError("materializer source hash fields mismatch")
    for name, digest in value["source_sha256"].items():
        _sha(digest, f"source_sha256[{name}]")
        if CF.file_sha256(root / name) != digest:
            raise EpisodeMaterializationError(f"materializer source hash changed: {name}")
    if type(value["production_complete_labels"]) is not bool:
        raise EpisodeMaterializationError("complete-label flag must be boolean")
    if value["generation_split"] not in CF.SPLIT_NAMES:
        raise EpisodeMaterializationError("materializer generation split is invalid")
    if oracle == A.ORACLE_ABSENT and value["production_complete_labels"]:
        raise EpisodeMaterializationError("absent oracle cannot have complete labels")
    if not isinstance(value["counterfactual_semantics"], str) or not value[
        "counterfactual_semantics"
    ]:
        raise EpisodeMaterializationError("counterfactual semantics are invalid")
    for name in (
        "board_table_sha256",
        "compaction_contract_sha256",
        "contract_sha256",
        "label_schema_sha256",
        "rules_sha256",
        "schema_sha256",
        "source_binding_sha256",
        "stratum_registry_sha256",
    ):
        _sha(value[name], name)
    return value


def _ownership_code(value: Any) -> np.ndarray:
    try:
        return np.ascontiguousarray(M._ownership_code(value), dtype=np.int8)
    except M.MaterializationError as error:
        raise EpisodeMaterializationError(str(error)) from error


def _coverage(
    raw: Mapping[str, np.ndarray], labels: Mapping[str, np.ndarray], episodes: int
) -> dict[str, int]:
    actions = np.asarray(raw["actions"])
    result = {
        "actor_turns": 2 * int(actions.shape[0]),
        "build_eligible": int(np.count_nonzero(raw["build_eligible"])),
        "builds": int(np.count_nonzero(actions[..., 0] == L.KIND_BUILD)),
        "complete_episodes": episodes,
    }
    for name in (
        "territory_contact",
        "first_contact",
        "recontact",
        "deathtouch",
        "hard_draw",
        "security_opponent_banking_signal",
        "conversion_intercepts",
        "conversion_recalls",
    ):
        result[name] = int(np.count_nonzero(labels[name]))
    for horizon in L.CAPTURE_HORIZONS:
        result[f"capture_within_{horizon}"] = int(
            np.count_nonzero(labels[f"capture_within_{horizon}"])
        )
        result[f"capture_within_{horizon}_valid"] = int(
            np.count_nonzero(labels[f"capture_within_{horizon}_valid"])
        )
    result["recoverability_valid"] = int(
        np.count_nonzero(labels["latest_recoverable_tick_valid"])
    )
    return result


def assemble_engineering_pair(
    raw: Mapping[str, np.ndarray],
    results: Sequence[P.EpisodeLabelResult],
    *,
    contract: Mapping[str, Any],
    raw_compaction_sha256: str,
    raw_compaction_payload_sha256: str,
    shard_index: int,
) -> EpisodeMaterializedPair:
    """Assemble one absent-oracle pair; production admission stays false."""

    bound = validate_contract(contract)
    if type(shard_index) is not int or shard_index < 0:
        raise EpisodeMaterializationError("shard index must be nonnegative")
    try:
        compaction_meta = CF.decode_metadata(np.asarray(raw[E.METADATA_MEMBER]))
        descriptors = CF.decode_metadata(np.asarray(raw[E.EPISODES_MEMBER]))[
            "episodes"
        ]
    except (KeyError, CF.CorpusFormatError, TypeError, ValueError) as error:
        raise EpisodeMaterializationError(f"invalid raw compaction metadata: {error}") from error
    if compaction_meta["contract_sha256"] != bound["compaction_contract_sha256"]:
        raise EpisodeMaterializationError("raw compaction contract differs from materializer")
    offsets = np.asarray(raw[E.OFFSETS_MEMBER])
    if (
        offsets.ndim != 1
        or offsets.dtype != np.dtype(np.uint32)
        or not isinstance(descriptors, list)
        or offsets.size != len(descriptors) + 1
    ):
        raise EpisodeMaterializationError("raw episode offsets/descriptors mismatch")
    transitions = int(offsets[-1])
    episodes = len(descriptors)
    ordered = tuple(results)
    if len(ordered) != episodes:
        raise EpisodeMaterializationError("worker result count differs from episodes")
    for index, (descriptor, result) in enumerate(zip(descriptors, ordered, strict=True)):
        expected = int(offsets[index + 1] - offsets[index])
        if (
            result.index != index
            or result.episode_id != descriptor["episode_id"]
            or result.transitions != expected
        ):
            raise EpisodeMaterializationError("worker result order/identity mismatch")
    expected_labels = (
        set(L.PUBLIC_LABEL_DTYPES)
        | set(L.PRIVILEGED_LABEL_DTYPES)
        | {
            "cf_unilateral_army_swing",
            "cf_unilateral_land_delta",
            "cf_general_capture",
            "cf_build_cost",
        }
    )
    if any(set(result.labels) != expected_labels for result in ordered):
        raise EpisodeMaterializationError("worker result label members mismatch")
    if any(result.oracle_id != bound["counterfactual_oracle_id"] for result in ordered):
        raise EpisodeMaterializationError("worker result oracle differs from contract")
    labels = {
        name: np.ascontiguousarray(
            np.concatenate([result.labels[name] for result in ordered], axis=0)
        )
        for name in sorted(expected_labels)
    }
    if any(value.shape[0] != transitions for value in labels.values()):
        raise EpisodeMaterializationError("assembled label lengths mismatch")
    episode_ids = S.episode_id_array(
        tuple(descriptor["episode_id"] for descriptor in descriptors)
    )
    raw_sha = _sha(raw_compaction_sha256, "raw_compaction_sha256")
    raw_payload = _sha(
        raw_compaction_payload_sha256, "raw_compaction_payload_sha256"
    )
    pair = S.pair_sha256(
        bound["contract_sha256"], shard_index, raw_sha, raw_payload
    )
    common = {
        "actor_turns": 2 * transitions,
        "board_table_sha256": bound["board_table_sha256"],
        "contract_sha256": bound["contract_sha256"],
        "episode_count": episodes,
        "format": S.FORMAT,
        "generation_split": bound["generation_split"],
        "label_schema_sha256": bound["label_schema_sha256"],
        "no_padding": True,
        "pair_sha256": pair,
        "production_admissible": bound["production_complete_labels"],
        "raw_compaction_payload_sha256": raw_payload,
        "raw_compaction_sha256": raw_sha,
        "rules_sha256": bound["rules_sha256"],
        "schema_profile": S.SCHEMA_PROFILE,
        "shard_index": shard_index,
        "source_binding_sha256": bound["source_binding_sha256"],
        "stratum_registry_sha256": bound["stratum_registry_sha256"],
        "transition_count": transitions,
        "version": S.VERSION,
    }
    coverage = _coverage(raw, labels, episodes)
    public_metadata = {**common, "coverage": coverage, "kind": "public"}
    privileged_metadata = {
        **common,
        "counterfactual_oracle_id": bound["counterfactual_oracle_id"],
        "counterfactual_semantics": bound["counterfactual_semantics"],
        "kind": "privileged",
    }
    terminated = np.asarray(raw["terminated"], dtype=bool)
    truncated = np.asarray(raw["truncated"], dtype=bool)
    winner = np.asarray(raw["winner"], dtype=np.int8)
    terminal_result = np.full((transitions, 2), -2, dtype=np.int8)
    terminal_result[truncated] = 0
    for seat in range(2):
        terminal_result[:, seat] = np.where(
            terminated,
            np.where(winner == seat, np.int8(1), np.int8(-1)),
            terminal_result[:, seat],
        )
    actions = np.asarray(raw["actions"], dtype=np.int16)
    public = {
        "metadata_json": CF.metadata_array(public_metadata),
        "episode_offsets": np.ascontiguousarray(offsets, dtype=np.uint32),
        "episode_ids": episode_ids,
        **{
            name: np.ascontiguousarray(raw[name], dtype=dtype)
            for name, dtype in {
                "wire_type": np.uint8,
                "wire_owner": np.uint8,
                "wire_army": np.int32,
                "wire_turn": np.uint16,
                "wire_my_land": np.uint16,
                "wire_my_army": np.int32,
                "wire_opp_land": np.uint16,
                "wire_opp_army": np.int32,
                "actions": np.int16,
                "behavior_policy_id": np.uint16,
                "behavior_route_id": np.uint16,
                "generation_stratum_id": np.uint16,
                "behavior_log_probability": np.float32,
                "behavior_value": np.float32,
                "behavior_value_valid": np.uint8,
                "episode_lane": np.uint16,
                "episode_sequence": np.uint32,
                "episode_step": np.uint16,
                "episode_reset": np.uint8,
                "pool_slot": np.uint32,
                "build_eligible": np.uint8,
                "legal_build_count": np.uint16,
                "terminated": np.uint8,
                "truncated": np.uint8,
                "winner": np.int8,
                "generation_matched_group_id": np.uint64,
                "generation_matched_member": np.uint8,
                "generation_focal_seat": np.uint8,
                "generation_provenance_id": np.uint8,
            }.items()
        },
        "terminal_result": terminal_result,
        "build_taken": (actions[..., 0] == L.KIND_BUILD).astype(np.uint8),
        **{name: labels[name] for name in L.PUBLIC_LABEL_DTYPES},
    }
    next_ownership = np.asarray(raw["next_ownership"], dtype=bool)
    next_army, next_land = M._totals(
        np.asarray(raw["next_armies"], dtype=np.int32), next_ownership
    )
    terminal_indices = offsets[1:] - np.uint32(1)
    terminal_index64 = terminal_indices.astype(np.int64)
    privileged = {
        "metadata_json": CF.metadata_array(privileged_metadata),
        "episode_offsets": np.ascontiguousarray(offsets, dtype=np.uint32),
        "episode_ids": episode_ids.copy(),
        "state_armies": np.ascontiguousarray(raw["state_armies"], dtype=np.int32),
        "state_ownership": _ownership_code(raw["state_ownership"]),
        "state_castles": np.ascontiguousarray(raw["state_castles"], dtype=np.uint8),
        "state_time": np.ascontiguousarray(raw["state_time"], dtype=np.uint16),
        "state_winner": np.ascontiguousarray(raw["state_winner"], dtype=np.int8),
        "terminal_transition_indices": np.ascontiguousarray(
            terminal_indices, dtype=np.uint32
        ),
        "terminal_armies": np.ascontiguousarray(
            np.asarray(raw["next_armies"])[terminal_index64], dtype=np.int32
        ),
        "terminal_ownership": _ownership_code(
            next_ownership[terminal_index64]
        ),
        "terminal_castles": np.ascontiguousarray(
            np.asarray(raw["next_castles"])[terminal_index64], dtype=np.uint8
        ),
        "priv_next_army": next_army,
        "priv_next_land": next_land,
        **{
            name: labels[name]
            for name in (
                *L.PRIVILEGED_LABEL_DTYPES,
                "cf_unilateral_army_swing",
                "cf_unilateral_land_delta",
                "cf_general_capture",
                "cf_build_cost",
            )
        },
    }
    try:
        ledger = S.validate_pair(
            public,
            privileged,
            require_complete_labels=bound["production_complete_labels"],
        )
    except S.EpisodeSchemaError as error:
        raise EpisodeMaterializationError(str(error)) from error
    return EpisodeMaterializedPair(
        public=public,
        privileged=privileged,
        pair_sha256=pair,
        label_root_sha256=P.result_root(ordered),
        actor_turns=ledger["actor_turns"],
        episode_count=ledger["episode_count"],
        transitions=ledger["transitions"],
        complete_labels=bound["production_complete_labels"],
    )


__all__ = [
    "EpisodeMaterializationError",
    "EpisodeMaterializedPair",
    "assemble_engineering_pair",
    "build_contract",
    "validate_contract",
]
