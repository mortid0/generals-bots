"""Adapter from the proven JAX rollout payload to the v2 raw spool schema.

The rollout executable intentionally remains unchanged. This boundary makes
the three provenance concepts explicit: policy implementation, routed
opponent/curriculum policy, and generation stratum. Callers must provide route
and stratum IDs; the adapter never guesses a production stratum.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from training.lg45 import corpus_v2_spool as S


class SourceAdapterError(ValueError):
    """A rollout payload cannot be represented by the v2 raw schema."""


def _broadcast_ids(
    value: Any,
    *,
    name: str,
    steps: int,
    lanes: int,
) -> np.ndarray:
    array = np.asarray(value)
    if array.shape == (lanes, 2):
        array = np.broadcast_to(array[None, ...], (steps, lanes, 2))
    if array.shape != (steps, lanes, 2) or array.dtype.kind not in "iu":
        raise SourceAdapterError(
            f"{name} must use integer shape (B,2) or (T,B,2)"
        )
    if np.any((array <= 0) | (array > np.iinfo(np.uint16).max)):
        raise SourceAdapterError(f"{name} contains a reserved/out-of-range ID")
    return np.ascontiguousarray(array.astype(np.uint16))


def _broadcast_lane(
    value: Any,
    *,
    name: str,
    steps: int,
    lanes: int,
    dtype: Any,
) -> np.ndarray:
    array = np.asarray(value)
    if array.shape == (lanes,):
        array = np.broadcast_to(array[None, ...], (steps, lanes))
    if array.shape != (steps, lanes) or array.dtype.kind not in "iu":
        raise SourceAdapterError(
            f"{name} must use integer shape (B,) or (T,B)"
        )
    info = np.iinfo(np.dtype(dtype))
    if np.any((array < info.min) | (array > info.max)):
        raise SourceAdapterError(f"{name} contains an out-of-range value")
    return np.ascontiguousarray(array.astype(dtype))


def adapt_rollout_raw(
    arrays: Mapping[str, Any],
    *,
    behavior_route_id: Any,
    generation_stratum_id: Any,
    generation_matched_group_id: Any,
    generation_matched_member: Any,
    generation_focal_seat: Any,
    generation_provenance_id: Any,
    generation_split: str,
) -> dict[str, np.ndarray]:
    """Return a detached, typed v2 raw source payload.

    Unknown members are preserved so the exact producer carry can be restored
    after a crash. Fields consumed by the materializer are canonicalized to
    their production dtypes.
    """

    required = {
        "actions",
        "behavior_policy_id",
        "behavior_log_probability",
        "behavior_value",
        "behavior_value_valid",
        "episode_lane",
        "episode_sequence",
        "episode_step",
        "pool_slot",
        "build_eligible",
        "legal_build_count",
        "terminated",
        "truncated",
        "winner",
        "wire_type",
        "wire_owner",
        "wire_army",
        "wire_turn",
        "wire_my_land",
        "wire_my_army",
        "wire_opp_land",
        "wire_opp_army",
        "state_armies",
        "state_ownership",
        "state_castles",
        "state_general_positions",
        "state_grid_dims",
        "state_time",
        "state_winner",
        "next_armies",
        "next_ownership",
        "next_castles",
        "carry_state_armies",
        "carry_state_ownership",
        "carry_state_castles",
        "carry_state_time",
        "carry_state_winner",
    }
    missing = required - set(arrays)
    if missing:
        raise SourceAdapterError(f"rollout raw payload is missing {sorted(missing)}")
    if S.SOURCE_METADATA_MEMBER in arrays:
        raise SourceAdapterError(
            f"rollout payload uses reserved {S.SOURCE_METADATA_MEMBER}"
        )
    actions = np.asarray(arrays["actions"])
    if actions.ndim != 4 or actions.shape[-2:] != (2, 5):
        raise SourceAdapterError("actions must have shape (T,B,2,5)")
    steps, lanes = actions.shape[:2]
    result = {
        name: np.ascontiguousarray(np.asarray(value).copy())
        for name, value in arrays.items()
    }
    dtypes = {
        "actions": np.int16,
        "behavior_policy_id": np.uint16,
        "behavior_log_probability": np.float32,
        "behavior_value": np.float32,
        "behavior_value_valid": np.uint8,
        "episode_lane": np.uint16,
        "episode_sequence": np.uint32,
        "episode_step": np.uint16,
        "pool_slot": np.uint32,
        "build_eligible": np.uint8,
        "legal_build_count": np.uint16,
        "terminated": np.uint8,
        "truncated": np.uint8,
        "winner": np.int8,
        "wire_type": np.uint8,
        "wire_owner": np.uint8,
        "wire_army": np.int32,
        "wire_turn": np.uint16,
        "wire_my_land": np.uint16,
        "wire_my_army": np.int32,
        "wire_opp_land": np.uint16,
        "wire_opp_army": np.int32,
        "state_armies": np.int32,
        "state_ownership": np.bool_,
        "state_castles": np.bool_,
        "state_general_positions": np.int16,
        "state_grid_dims": np.int16,
        "state_time": np.uint16,
        "state_winner": np.int8,
        "next_armies": np.int32,
        "next_ownership": np.bool_,
        "next_castles": np.bool_,
        "carry_state_armies": np.int32,
        "carry_state_ownership": np.bool_,
        "carry_state_castles": np.bool_,
        "carry_state_time": np.uint16,
        "carry_state_winner": np.int8,
    }
    for name, dtype in dtypes.items():
        result[name] = np.ascontiguousarray(np.asarray(arrays[name], dtype=dtype))
    result["episode_reset"] = (
        np.asarray(result["episode_step"]) == 0
    ).astype(np.uint8)
    result["behavior_route_id"] = _broadcast_ids(
        behavior_route_id,
        name="behavior_route_id",
        steps=steps,
        lanes=lanes,
    )
    result["generation_stratum_id"] = _broadcast_ids(
        generation_stratum_id,
        name="generation_stratum_id",
        steps=steps,
        lanes=lanes,
    )
    result["generation_matched_group_id"] = _broadcast_lane(
        generation_matched_group_id,
        name="generation_matched_group_id",
        steps=steps,
        lanes=lanes,
        dtype=np.uint64,
    )
    result["generation_matched_member"] = _broadcast_lane(
        generation_matched_member,
        name="generation_matched_member",
        steps=steps,
        lanes=lanes,
        dtype=np.uint8,
    )
    result["generation_focal_seat"] = _broadcast_lane(
        generation_focal_seat,
        name="generation_focal_seat",
        steps=steps,
        lanes=lanes,
        dtype=np.uint8,
    )
    result["generation_provenance_id"] = _broadcast_lane(
        generation_provenance_id,
        name="generation_provenance_id",
        steps=steps,
        lanes=lanes,
        dtype=np.uint8,
    )
    # Invoke the spool's narrow schema validator now, before any durable write.
    minimal_contract = {
        "chunk_steps": steps,
        "generation_split": generation_split,
        "lanes": lanes,
    }
    try:
        S._validate_source(result, minimal_contract)
    except S.SpoolContractError as error:
        raise SourceAdapterError(str(error)) from error
    return result
