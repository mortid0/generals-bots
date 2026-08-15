"""NumPy-only materialization of complete-window LG-45 production-v2 pairs.

The materializer consumes raw chunks only after the complete-episode spool
marks them ready. Public tags receive their streaming carry and authenticated
next frame; capture targets receive up to 31 future transitions. The first
supported mode is engineering-only: an absent oracle writes canonical invalid
recoverability targets and complete_labels remains false.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_admission as A
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_oracle as O
from training.lg45 import corpus_v2_spool as S


ACTION_ABI_VERSION = 1
HISTORY_ABI_VERSION = 2
MEMORY_ABI_VERSION = 1
WIRE_ABI_VERSION = 1

PUBLIC_BASE_REQUIRED = frozenset(
    {
        "actions",
        "behavior_log_probability",
        "behavior_value",
        "behavior_value_valid",
        "build_eligible",
        "legal_build_count",
        "wire_type",
        "wire_owner",
        "wire_army",
        "wire_turn",
        "wire_my_land",
        "wire_my_army",
        "wire_opp_land",
        "wire_opp_army",
    }
)
PRIVILEGED_BASE_REQUIRED = frozenset(
    {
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
)


class MaterializationError(RuntimeError):
    """A ready raw chunk cannot produce an exact v2 shard pair."""


@dataclass(frozen=True)
class BoardTruthTable:
    """Static simulator truth indexed by pool_slot."""

    mountains: np.ndarray
    general_positions: np.ndarray
    grid_dims: np.ndarray
    table_sha256: str

    def validate(self) -> int:
        if (
            not isinstance(self.table_sha256, str)
            or A.SHA256_RE.fullmatch(self.table_sha256) is None
        ):
            raise MaterializationError("board table SHA-256 is invalid")
        mountains = np.asarray(self.mountains)
        generals = np.asarray(self.general_positions)
        dims = np.asarray(self.grid_dims)
        if (
            mountains.ndim != 3
            or mountains.dtype != np.dtype(bool)
            or mountains.shape[1:] != (21, 21)
        ):
            raise MaterializationError(
                "board mountains must use bool shape (P,21,21)"
            )
        pool_size = mountains.shape[0]
        if (
            generals.shape != (pool_size, 2, 2)
            or generals.dtype.kind not in "iu"
        ):
            raise MaterializationError(
                "board generals must use integer shape (P,2,2)"
            )
        if dims.shape != (pool_size, 2) or dims.dtype.kind not in "iu":
            raise MaterializationError(
                "board grid_dims must use integer shape (P,2)"
            )
        if np.any(dims <= 0) or np.any(dims > 21):
            raise MaterializationError("board dimensions leave the canvas")
        return pool_size


@dataclass(frozen=True)
class MaterializedChunk:
    public: dict[str, np.ndarray]
    privileged: dict[str, np.ndarray]
    next_public_carry: L.PublicTagCarry
    complete_labels: bool
    raw_source_sha256: str


def _require(
    arrays: Mapping[str, Any],
    name: str,
    shape: tuple[int, ...],
    dtype: Any,
) -> np.ndarray:
    if name not in arrays:
        raise MaterializationError(f"raw materializer input is missing {name}")
    value = np.asarray(arrays[name])
    if value.shape != shape or value.dtype != np.dtype(dtype):
        raise MaterializationError(
            f"raw {name} must use {np.dtype(dtype)} shape {shape}"
        )
    return value


def _validate_raw(arrays: Mapping[str, Any], steps: int, lanes: int) -> None:
    missing = (PUBLIC_BASE_REQUIRED | PRIVILEGED_BASE_REQUIRED) - set(arrays)
    if missing:
        raise MaterializationError(
            f"raw materializer input is missing {sorted(missing)}"
        )
    seat, lane = (steps, lanes, 2), (steps, lanes)
    grid, seat_grid = lane + (21, 21), seat + (21, 21)
    for name, dtype in (
        ("wire_type", np.uint8),
        ("wire_owner", np.uint8),
        ("wire_army", np.int32),
    ):
        _require(arrays, name, seat_grid, dtype)
    for name, dtype in (
        ("wire_turn", np.uint16),
        ("wire_my_land", np.uint16),
        ("wire_my_army", np.int32),
        ("wire_opp_land", np.uint16),
        ("wire_opp_army", np.int32),
        ("behavior_log_probability", np.float32),
        ("behavior_value", np.float32),
        ("behavior_value_valid", np.uint8),
        ("build_eligible", np.uint8),
        ("legal_build_count", np.uint16),
    ):
        _require(arrays, name, seat, dtype)
    _require(arrays, "actions", seat + (5,), np.int16)
    for name, dtype in (
        ("state_armies", np.int32),
        ("state_castles", np.bool_),
        ("next_armies", np.int32),
        ("next_castles", np.bool_),
    ):
        _require(arrays, name, grid, dtype)
    for name in ("state_ownership", "next_ownership"):
        _require(arrays, name, seat_grid, np.bool_)
    _require(arrays, "state_general_positions", lane + (2, 2), np.int16)
    _require(arrays, "state_grid_dims", lane + (2,), np.int16)
    _require(arrays, "state_time", lane, np.uint16)
    _require(arrays, "state_winner", lane, np.int8)
    _require(arrays, "carry_state_armies", (lanes, 21, 21), np.int32)
    _require(
        arrays, "carry_state_ownership", (lanes, 2, 21, 21), np.bool_
    )
    _require(arrays, "carry_state_castles", (lanes, 21, 21), np.bool_)
    _require(arrays, "carry_state_time", (lanes,), np.uint16)
    _require(arrays, "carry_state_winner", (lanes,), np.int8)


def _ownership_code(value: Any) -> np.ndarray:
    ownership = np.asarray(value, dtype=bool)
    if ownership.shape[-3] != 2:
        raise MaterializationError("ownership must contain two seats")
    if np.any(ownership[..., 0, :, :] & ownership[..., 1, :, :]):
        raise MaterializationError("a cell cannot be owned by both seats")
    return np.where(
        ownership[..., 0, :, :],
        np.int8(0),
        np.where(ownership[..., 1, :, :], np.int8(1), np.int8(-1)),
    )


def _totals(
    armies: np.ndarray, ownership: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    army = np.stack(
        [
            np.sum(
                np.where(ownership[..., seat, :, :], armies, 0),
                axis=(-2, -1),
            )
            for seat in range(2)
        ],
        axis=-1,
    )
    land = np.stack(
        [
            np.sum(ownership[..., seat, :, :], axis=(-2, -1))
            for seat in range(2)
        ],
        axis=-1,
    )
    return army.astype(np.int32), land.astype(np.int16)


def _counterfactual_labels(
    arrays: Mapping[str, Any]
) -> dict[str, np.ndarray]:
    actions = np.asarray(arrays["actions"], dtype=np.int32)
    armies = np.asarray(arrays["state_armies"], dtype=np.int32)
    ownership = np.asarray(arrays["state_ownership"], dtype=bool)
    castles = np.asarray(arrays["state_castles"], dtype=bool)
    generals = np.asarray(arrays["state_general_positions"], dtype=np.int32)
    dimensions = np.asarray(arrays["state_grid_dims"], dtype=np.int32)
    steps, lanes = actions.shape[:2]
    shape = (steps, lanes, 2)
    swing = np.zeros(shape, dtype=np.int32)
    land_delta = np.zeros(shape, dtype=np.int8)
    capture = np.zeros(shape, dtype=np.uint8)
    build_cost = np.zeros(shape, dtype=np.int16)
    offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
    for tick in range(steps):
        for lane in range(lanes):
            height, width = (int(x) for x in dimensions[tick, lane])
            for seat in range(2):
                kind, row, column, direction, split = (
                    int(x) for x in actions[tick, lane, seat]
                )
                if kind == L.KIND_MOVE:
                    if not (
                        0 <= row < height
                        and 0 <= column < width
                        and 0 <= direction < 4
                        and ownership[tick, lane, seat, row, column]
                        and armies[tick, lane, row, column] >= 2
                    ):
                        continue
                    dr, dc = offsets[direction]
                    destination = row + dr, column + dc
                    if not (
                        0 <= destination[0] < height
                        and 0 <= destination[1] < width
                    ):
                        continue
                    source = int(armies[tick, lane, row, column])
                    moved = source // 2 if split == 1 else source - 1
                    moved = max(0, min(moved, source - 1))
                    if (
                        moved == 0
                        or ownership[
                            tick, lane, seat, destination[0], destination[1]
                        ]
                    ):
                        continue
                    defender = int(
                        armies[tick, lane, destination[0], destination[1]]
                    )
                    swing[tick, lane, seat] = -min(moved, defender)
                    captured = moved > defender
                    land_delta[tick, lane, seat] = np.int8(captured)
                    enemy_general = generals[tick, lane, 1 - seat]
                    capture[tick, lane, seat] = np.uint8(
                        captured
                        and destination[0] == int(enemy_general[0])
                        and destination[1] == int(enemy_general[1])
                    )
                elif kind == L.KIND_BUILD:
                    if not (0 <= row < height and 0 <= column < width):
                        continue
                    structures = (
                        castles[tick, lane]
                        & ownership[tick, lane, seat]
                    ).copy()
                    own_general = generals[tick, lane, seat]
                    structures[int(own_general[0]), int(own_general[1])] = True
                    cost = 35
                    for sr, sc in np.argwhere(structures):
                        cost += max(
                            0,
                            14 - 2 * (abs(row - int(sr)) + abs(column - int(sc))),
                        )
                    build_cost[tick, lane, seat] = np.int16(cost)
                    swing[tick, lane, seat] = -cost
    return {
        "cf_unilateral_army_swing": swing,
        "cf_unilateral_land_delta": land_delta,
        "cf_general_capture": capture,
        "cf_build_cost": build_cost,
    }


def _public_metadata(
    contract: Mapping[str, Any],
    coverage: Mapping[str, int],
    pair_sha256: str,
    raw_source_sha256: str,
    sequence: int,
    steps: int,
    lanes: int,
) -> dict[str, Any]:
    return {
        "action_abi_version": ACTION_ABI_VERSION,
        "axis_order": ["time", "lane", "seat"],
        "behavior_registry_sha256": contract["behavior_registry_sha256"],
        "board_table_sha256": contract["board_table_sha256"],
        "contract_sha256": contract["contract_sha256"],
        "coverage": dict(coverage),
        "format": A.FORMAT,
        "history_abi_version": HISTORY_ABI_VERSION,
        "kind": "public",
        "label_schema_sha256": contract["label_schema_sha256"],
        "lanes": lanes,
        "memory_abi_version": MEMORY_ABI_VERSION,
        "pair_sha256": pair_sha256,
        "production_admissible": False,
        "production_candidate": True,
        "raw_source_sha256": raw_source_sha256,
        "rules_sha256": contract["rules_sha256"],
        "schema_profile": A.SCHEMA_PROFILE,
        "shard_index": sequence,
        "source_binding_sha256": contract["source_binding_sha256"],
        "stratum_registry_sha256": contract["stratum_registry_sha256"],
        "time_steps": steps,
        "version": A.FORMAT_VERSION,
        "wire_abi_version": WIRE_ABI_VERSION,
    }


def materialize_ready_chunk(
    spool: S.CompleteEpisodeSpool,
    sequence: int,
    *,
    board_table: BoardTruthTable,
    publisher_contract: Mapping[str, Any],
    public_carry: L.PublicTagCarry | None,
    oracle: O.CounterfactualOracle,
) -> MaterializedChunk:
    """Materialize one ready source chunk without publishing or deleting it."""

    if sequence > spool.ready_through:
        raise MaterializationError("raw source chunk is not ready")
    if (
        publisher_contract["contract_sha256"]
        != spool.contract["production_contract_sha256"]
    ):
        raise MaterializationError(
            "spool and publisher production contracts differ"
        )
    pool_size = board_table.validate()
    if board_table.table_sha256 != publisher_contract["board_table_sha256"]:
        raise MaterializationError(
            "board truth table differs from publisher contract"
        )
    if oracle.oracle_id != A.ORACLE_ABSENT:
        raise MaterializationError(
            "engineering materialization accepts only the absent oracle"
        )
    arrays = spool.load_chunk(sequence)
    steps, lanes = (
        spool.contract["chunk_steps"],
        spool.contract["lanes"],
    )
    _validate_raw(arrays, steps, lanes)
    pool_slots = np.asarray(arrays["pool_slot"])
    if np.any(pool_slots >= pool_size):
        raise MaterializationError("pool slot leaves the board table")
    mountains = np.asarray(board_table.mountains)[pool_slots]
    if np.any(
        np.asarray(arrays["state_general_positions"])
        != np.asarray(board_table.general_positions)[pool_slots]
    ):
        raise MaterializationError(
            "raw generals differ from the board table"
        )
    if np.any(
        np.asarray(arrays["state_grid_dims"])
        != np.asarray(board_table.grid_dims)[pool_slots]
    ):
        raise MaterializationError(
            "raw dimensions differ from the board table"
        )

    final_boundary = np.asarray(arrays["terminated"][-1], dtype=bool) | np.asarray(
        arrays["truncated"][-1], dtype=bool
    )
    next_public = None
    if np.any(~final_boundary):
        if sequence + 1 >= spool.next_sequence:
            raise MaterializationError("continuing frame lacks its next frame")
        following = spool.load_chunk(sequence + 1)
        next_public = {
            name: np.asarray(following[name])[0]
            for name in (
                "wire_type",
                "wire_owner",
                "wire_army",
                "episode_sequence",
            )
        }
    carry = (
        L.PublicTagCarry.empty(lanes, 21, 21)
        if public_carry is None
        else L.public_carry_from_arrays(L.public_carry_arrays(public_carry))
    )
    try:
        public_labels, next_carry = L.label_public_chunk(
            {
                name: arrays[name]
                for name in (
                    "wire_type",
                    "wire_owner",
                    "wire_army",
                    "wire_turn",
                    "wire_opp_land",
                    "wire_opp_army",
                    "actions",
                    "episode_sequence",
                    "episode_step",
                    "truncated",
                )
            },
            arrays["state_grid_dims"],
            carry=carry,
            next_public=next_public,
        )
        route_labels = L.route_truth_labels(
            arrays["state_armies"],
            arrays["state_ownership"],
            mountains,
            arrays["state_general_positions"],
            arrays["state_grid_dims"],
            arrays["state_time"],
        )
        capture_labels = spool.capture_labels(sequence)
        recoverability = O.recoverability_targets(oracle, arrays)
        privileged_labels = L.assemble_privileged_labels(
            capture_labels, route_labels, recoverability
        )
    except (L.LabelContractError, O.OracleContractError) as error:
        raise MaterializationError(str(error)) from error

    terminated = np.asarray(arrays["terminated"], dtype=bool)
    truncated = np.asarray(arrays["truncated"], dtype=bool)
    winner = np.asarray(arrays["winner"], dtype=np.int8)
    done = terminated | truncated
    terminal_result = np.full((steps, lanes, 2), -2, dtype=np.int8)
    terminal_result[truncated] = 0
    for seat in range(2):
        terminal_result[..., seat] = np.where(
            terminated,
            np.where(winner == seat, np.int8(1), np.int8(-1)),
            terminal_result[..., seat],
        )
    actions = np.asarray(arrays["actions"], dtype=np.int16)
    build_taken = (actions[..., 0] == L.KIND_BUILD).astype(np.uint8)
    coverage = {
        "actor_turns": steps * lanes * 2,
        "build_eligible": int(np.count_nonzero(arrays["build_eligible"])),
        "builds": int(np.count_nonzero(build_taken)),
        "complete_episodes": int(np.count_nonzero(done)),
    }
    raw_sha = spool.source_window_sha256(sequence)
    pair_sha = A.production_pair_sha256(
        publisher_contract["contract_sha256"], sequence, raw_sha
    )
    metadata = _public_metadata(
        publisher_contract, coverage, pair_sha, raw_sha, sequence, steps, lanes
    )
    public = {
        "metadata_json": CF.metadata_array(metadata),
        **{
            name: np.asarray(arrays[name], dtype=dtype)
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
            }.items()
        },
        "terminal_result": terminal_result,
        "build_taken": build_taken,
        "winner": winner,
        **public_labels,
    }

    state_ownership = np.asarray(arrays["state_ownership"], dtype=bool)
    next_ownership = np.asarray(arrays["next_ownership"], dtype=bool)
    next_army, next_land = _totals(
        np.asarray(arrays["next_armies"], dtype=np.int32), next_ownership
    )
    terminal_indices = np.argwhere(done).astype(np.int32)
    selection = (terminal_indices[:, 0], terminal_indices[:, 1])
    if terminal_indices.size:
        terminal_armies = np.asarray(arrays["next_armies"])[selection]
        terminal_ownership = _ownership_code(next_ownership[selection])
        terminal_castles = np.asarray(arrays["next_castles"])[selection]
    else:
        terminal_armies = np.zeros((0, 21, 21), dtype=np.int32)
        terminal_ownership = np.zeros((0, 21, 21), dtype=np.int8)
        terminal_castles = np.zeros((0, 21, 21), dtype=np.uint8)
    privileged_metadata = {
        **{name: value for name, value in metadata.items() if name != "coverage"},
        "counterfactual_oracle_id": A.ORACLE_ABSENT,
        "counterfactual_semantics": (
            "engineering absent oracle; recoverability unknown and invalid"
        ),
        "kind": "privileged",
    }
    privileged = {
        "metadata_json": CF.metadata_array(privileged_metadata),
        "state_armies": np.asarray(arrays["state_armies"], dtype=np.int32),
        "state_ownership": _ownership_code(state_ownership),
        "state_castles": np.asarray(arrays["state_castles"], dtype=np.uint8),
        "state_time": np.asarray(arrays["state_time"], dtype=np.uint16),
        "state_winner": np.asarray(arrays["state_winner"], dtype=np.int8),
        "terminal_indices": terminal_indices,
        "terminal_armies": np.asarray(terminal_armies, dtype=np.int32),
        "terminal_ownership": np.asarray(terminal_ownership, dtype=np.int8),
        "terminal_castles": np.asarray(terminal_castles, dtype=np.uint8),
        "tail_armies": np.asarray(
            arrays["carry_state_armies"], dtype=np.int32
        ),
        "tail_ownership": _ownership_code(
            arrays["carry_state_ownership"]
        ),
        "tail_castles": np.asarray(
            arrays["carry_state_castles"], dtype=np.uint8
        ),
        "tail_time": np.asarray(arrays["carry_state_time"], dtype=np.uint16),
        "tail_winner": np.asarray(
            arrays["carry_state_winner"], dtype=np.int8
        ),
        "priv_next_army": next_army,
        "priv_next_land": next_land,
        **_counterfactual_labels(arrays),
        **privileged_labels,
    }
    try:
        A.validate_shard_pair(
            public,
            privileged,
            require_initial_start=sequence == 0,
            require_complete_labels=False,
        )
    except A.ProductionContractError as error:
        raise MaterializationError(str(error)) from error
    return MaterializedChunk(
        public=public,
        privileged=privileged,
        next_public_carry=next_carry,
        complete_labels=False,
        raw_source_sha256=raw_sha,
    )
