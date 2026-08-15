"""Manifest-bound exact-rule certificates for a truthful public subset.

This provider deliberately does *not* approximate the full fog-of-war
information set.  It emits a complete singleton when the defender's public
wire frame shows every active cell.  It can also emit a positive-only H-local
quotient using the complete mountain topology learned from the public frame-0
wire observation under the competition memory ABI.  Every non-mountain hidden
cell is treated as passable and potentially hostile.  If no hidden or
opponent-owned cell is reachable from the public own general in H orthogonal
steps on that conservative topology, no hidden completion can capture the
general through H.  A negative result from that quotient is rejected as
invalid.  Every other state receives ``valid=0`` without search.

The finite game is intentionally narrow: four named memoryless public policy
families are evaluated under the exact competition transition for four steps.
The result means survival through that horizon against that manifest family;
it is neither eventual recoverability nor coverage of ambiguous hidden states.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_bounded_oracle as B
from training.lg45 import corpus_v2_generals_oracle as G
from training.lg45 import corpus_v2_labels as L


FORMAT = "lg45-public-topology-exact-subset-oracle"
VERSION = 2
PROVIDER_FORMAT = "lg45-public-topology-singleton-provider"
PROVIDER_VERSION = 2
POLICY_FORMAT = "lg45-current-public-first-legal-policy"
POLICY_VERSION = 1
WORKER_FORMAT = "lg45-exact-subset-worker-spec"
WORKER_VERSION = 2

POSITIVE_TOPOLOGY_MODE = "positive-only-h-public-topology-equivalence"


class ExactSubsetOracleError(B.BoundedOracleError):
    """A worker spec or supposedly complete public state fails closed."""


@dataclass(frozen=True)
class ExactSubsetConfig:
    horizon: int = 4
    max_transitions_per_certificate: int = 128

    def __post_init__(self) -> None:
        if type(self.horizon) is not int or not 1 <= self.horizon <= 32:
            raise ValueError("exact subset horizon must lie in 1..32")
        if (
            type(self.max_transitions_per_certificate) is not int
            or self.max_transitions_per_certificate <= 0
        ):
            raise ValueError("exact subset transition budget must be positive")


def _orthogonal_reach(
    origin: np.ndarray, passable: np.ndarray, horizon: int
) -> np.ndarray:
    """Return the inclusive public-topology H-ball without diagonal moves."""

    reached = np.asarray(origin, dtype=bool).copy()
    allowed = np.asarray(passable, dtype=bool)
    if reached.ndim != 2 or allowed.shape != reached.shape:
        raise ExactSubsetOracleError("topology reach masks must be matching grids")
    if np.any(reached & ~allowed):
        raise ExactSubsetOracleError("topology origin must be passable")
    for _ in range(horizon):
        neighbors = np.zeros_like(reached)
        neighbors[1:, :] |= reached[:-1, :]
        neighbors[:-1, :] |= reached[1:, :]
        neighbors[:, 1:] |= reached[:, :-1]
        neighbors[:, :-1] |= reached[:, 1:]
        reached |= neighbors & allowed
    return reached


def _sources() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    return {
        name: CF.file_sha256(root / name)
        for name in (
            "training/lg45/corpus_v2_bounded_oracle.py",
            "training/lg45/corpus_v2_exact_subset_oracle.py",
            "training/lg45/corpus_v2_generals_oracle.py",
            "training/memory.py",
            "training/wire.py",
        )
    }


@dataclass(frozen=True)
class CurrentPublicPolicy:
    """Always-legal pass or deterministic first public legal move."""

    name: str
    direction_order: tuple[int, ...]
    split: int
    reverse_cells: bool
    policy_id: str
    policy_manifest: Mapping[str, Any]

    @classmethod
    def create(
        cls,
        *,
        name: str,
        direction_order: Sequence[int],
        split: int,
        reverse_cells: bool,
    ) -> "CurrentPublicPolicy":
        directions = tuple(int(value) for value in direction_order)
        if (
            not name
            or split not in (0, 1)
            or len(set(directions)) != len(directions)
            or any(value not in range(4) for value in directions)
        ):
            raise ValueError("invalid current-public policy configuration")
        descriptor = {
            "action_source": "current exact public observation only",
            "cell_order": "reverse-row-major" if reverse_cells else "row-major",
            "direction_order": list(directions),
            "format": POLICY_FORMAT,
            "name": name,
            "no_hidden_state": True,
            "source_sha256": _sources()[
                "training/lg45/corpus_v2_exact_subset_oracle.py"
            ],
            "split": split,
            "version": POLICY_VERSION,
        }
        digest = CF.sha256_bytes(CF.canonical_json(descriptor))
        manifest = {**descriptor, "manifest_sha256": digest}
        return cls(
            name=name,
            direction_order=directions,
            split=split,
            reverse_cells=reverse_cells,
            policy_id=f"lg45-current-public-{name}-v1:{digest}",
            policy_manifest=manifest,
        )

    def action(self, public_history: tuple[Any, ...], seat: int) -> np.ndarray:
        if seat not in (0, 1) or not public_history:
            raise ExactSubsetOracleError("policy requires a seat and public history")
        observation = public_history[-1]
        if not isinstance(observation, tuple) or len(observation) != 14:
            raise ExactSubsetOracleError("policy received the wrong public observation ABI")
        if not self.direction_order:
            return G.PASS_ACTION.copy()
        armies = np.asarray(observation[0])
        neutral = np.asarray(observation[4], dtype=bool)
        owned = np.asarray(observation[5], dtype=bool)
        opponent = np.asarray(observation[6], dtype=bool)
        if armies.ndim != 2 or owned.shape != armies.shape:
            raise ExactSubsetOracleError("policy public grids have inconsistent shapes")
        known_passable = neutral | owned | opponent
        cells = list(np.ndindex(armies.shape))
        if self.reverse_cells:
            cells.reverse()
        offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
        height, width = armies.shape
        for row, column in cells:
            if not owned[row, column] or int(armies[row, column]) < 2:
                continue
            for direction in self.direction_order:
                dr, dc = offsets[direction]
                destination = row + dr, column + dc
                if (
                    0 <= destination[0] < height
                    and 0 <= destination[1] < width
                    and known_passable[destination]
                ):
                    return np.asarray(
                        [L.KIND_MOVE, row, column, direction, self.split],
                        dtype=np.int32,
                    )
        return G.PASS_ACTION.copy()


def policy_family() -> tuple[CurrentPublicPolicy, ...]:
    """Return the exact finite family in its manifest quantifier order."""

    return (
        CurrentPublicPolicy.create(
            name="pass", direction_order=(), split=0, reverse_cells=False
        ),
        CurrentPublicPolicy.create(
            name="row-full",
            direction_order=(0, 1, 2, 3),
            split=0,
            reverse_cells=False,
        ),
        CurrentPublicPolicy.create(
            name="reverse-full",
            direction_order=(3, 2, 1, 0),
            split=0,
            reverse_cells=True,
        ),
        CurrentPublicPolicy.create(
            name="row-split",
            direction_order=(0, 1, 2, 3),
            split=1,
            reverse_cells=False,
        ),
    )


class FullyObservedSingletonProvider:
    """Prove full singletons or positive public-topology H-local quotients."""

    def __init__(self, mountains: Any, *, horizon: int) -> None:
        value = np.asarray(mountains)
        if value.ndim == 2:
            value = value[None, ...]
        if value.ndim != 3 or value.dtype != np.dtype(bool):
            raise ExactSubsetOracleError("provider mountains must use bool (B,H,W)")
        if type(horizon) is not int or not 1 <= horizon <= 32:
            raise ExactSubsetOracleError("provider horizon must lie in 1..32")
        self.mountains = np.ascontiguousarray(value)
        self.horizon = horizon
        self._qualification_cache_key: tuple[int, ...] | None = None
        self._qualification_cache_value: np.ndarray | None = None
        self._qualification_topology_value: np.ndarray | None = None
        self._game = G.ExactCompetitionContinuationGame()
        descriptor = {
            "completeness_condition": (
                "every active defender wire cell has type not in "
                "{TYPE_FOG,TYPE_STRUCTURE_IN_FOG}"
            ),
            "format": PROVIDER_FORMAT,
            "hidden_state_enumeration": (
                "complete singleton for globally full frames; positive-only "
                "quotient for an H-local public-topology clear-general neighborhood"
            ),
            "h_local_equivalence_proof": (
                "loss requires an opponent move onto the defender general; "
                "exact legal moves traverse at most one orthogonal edge per "
                "transition, while builds and growth transfer no land; frame-0 "
                "TYPE_MOUNTAIN or TYPE_STRUCTURE_IN_FOG is the complete immutable "
                "mountain map under MEMORY_ABI_VERSION=1 because competition maps "
                "have no initial neutral castles; every other hidden cell remains "
                "passable and threatening; if the conservative public-topology "
                "H-ball contains no hidden or opponent cell, all hidden exterior "
                "completions survive through H"
            ),
            "horizon": horizon,
            "local_negative_certificate": "forbidden; converted to invalid",
            "memory_abi": "training.memory frame-0 initial_mountains v1",
            "mountain_payload_is_topology_not_provider_identity": True,
            "selection_uses_privileged_truth": False,
            "source_sha256": _sources(),
            "unsupported_semantics": "return None; certificate validity remains zero",
            "version": PROVIDER_VERSION,
        }
        digest = CF.sha256_bytes(CF.canonical_json(descriptor))
        self._manifest = {**descriptor, "manifest_sha256": digest}
        self._provider_id = f"lg45-public-topology-subset-v2:{digest}"

    @property
    def provider_id(self) -> str:
        return self._provider_id

    def manifest(self) -> dict[str, Any]:
        return {
            **self._manifest,
            "source_sha256": dict(self._manifest["source_sha256"]),
        }

    def _qualification_modes(self, episode: Mapping[str, Any]) -> np.ndarray:
        wire_type = np.asarray(episode.get("wire_type"))
        dimensions = np.asarray(episode.get("state_grid_dims"))
        if wire_type.ndim != 5 or wire_type.shape[2] != 2:
            raise ExactSubsetOracleError("wire_type must use shape (T,B,2,H,W)")
        if dimensions.shape != wire_type.shape[:2] + (2,):
            raise ExactSubsetOracleError("state_grid_dims must use shape (T,B,2)")
        if wire_type.shape[1] != self.mountains.shape[0] or wire_type.shape[-2:] != self.mountains.shape[-2:]:
            raise ExactSubsetOracleError("wire and provider topology shapes differ")
        owner = np.asarray(episode.get("wire_owner"))
        wire_turn = np.asarray(episode.get("wire_turn"))
        sequence = np.asarray(episode.get("episode_sequence"))
        episode_step = np.asarray(episode.get("episode_step"))
        cache_key = (
            id(wire_type),
            id(dimensions),
            id(owner),
            id(wire_turn),
            id(sequence),
            id(episode_step),
        )
        if (
            self._qualification_cache_key == cache_key
            and self._qualification_cache_value is not None
            and self._qualification_topology_value is not None
        ):
            return self._qualification_cache_value.copy()
        if owner.shape != wire_type.shape:
            raise ExactSubsetOracleError("wire_owner shape differs from wire_type")
        if wire_turn.shape != wire_type.shape[:3]:
            raise ExactSubsetOracleError("wire_turn must use shape (T,B,2)")
        if sequence.shape != wire_type.shape[:2] or episode_step.shape != sequence.shape:
            raise ExactSubsetOracleError(
                "public topology chronology must use shape (T,B)"
            )
        if not np.array_equal(
            wire_turn.astype(np.int64),
            np.broadcast_to(episode_step[..., None], wire_turn.shape).astype(np.int64),
        ):
            raise ExactSubsetOracleError(
                "public topology requires episode step zero to be public turn zero"
            )
        topology = np.zeros(wire_type.shape, dtype=bool)
        for lane in range(wire_type.shape[1]):
            current: np.ndarray | None = None
            current_sequence: int | None = None
            previous_step = -1
            for tick in range(wire_type.shape[0]):
                step = int(episode_step[tick, lane])
                identity = int(sequence[tick, lane])
                if step == 0:
                    current = (
                        (wire_type[tick, lane] == L.TYPE_MOUNTAIN)
                        | (wire_type[tick, lane] == L.TYPE_STRUCTURE_IN_FOG)
                    )
                    current_sequence = identity
                elif (
                    current is None
                    or identity != current_sequence
                    or step != previous_step + 1
                ):
                    raise ExactSubsetOracleError(
                        "public topology requires complete chronological runs from step zero"
                    )
                topology[tick, lane] = current
                previous_step = step
        result = np.zeros(wire_type.shape[:3], dtype=np.uint8)
        for tick in range(wire_type.shape[0]):
            for lane in range(wire_type.shape[1]):
                height, width = (int(value) for value in dimensions[tick, lane])
                if not (
                    1 <= height <= wire_type.shape[-2]
                    and 1 <= width <= wire_type.shape[-1]
                ):
                    raise ExactSubsetOracleError("active dimensions leave the wire canvas")
                for seat in range(2):
                    types = wire_type[tick, lane, seat, :height, :width]
                    owners = owner[tick, lane, seat, :height, :width]
                    hidden = (types == L.TYPE_FOG) | (
                        types == L.TYPE_STRUCTURE_IN_FOG
                    )
                    if not np.any(hidden):
                        result[tick, lane, seat] = 1
                        continue
                    general = np.argwhere(
                        (types == L.TYPE_GENERAL) & (owners == L.OWNER_ME)
                    )
                    if general.shape != (1, 2):
                        raise ExactSubsetOracleError(
                            "public frame must contain exactly one own general"
                        )
                    public_mountains = topology[
                        tick, lane, seat, :height, :width
                    ]
                    local = _orthogonal_reach(
                        (types == L.TYPE_GENERAL) & (owners == L.OWNER_ME),
                        ~public_mountains,
                        self.horizon,
                    )
                    if not np.any(hidden & local) and not np.any(
                        (owners == L.OWNER_OPP) & local
                    ):
                        result[tick, lane, seat] = 2
        self._qualification_cache_key = cache_key
        self._qualification_cache_value = result.copy()
        self._qualification_topology_value = topology
        return result

    def qualification_mask(self, episode: Mapping[str, Any]) -> np.ndarray:
        return self._qualification_modes(episode) != 0

    def _require_array(
        self,
        episode: Mapping[str, Any],
        name: str,
        leading: tuple[int, ...],
    ) -> np.ndarray:
        if name not in episode:
            raise ExactSubsetOracleError(f"provider episode is missing {name}")
        value = np.asarray(episode[name])
        if value.shape[: len(leading)] != leading:
            raise ExactSubsetOracleError(f"provider {name} leading shape mismatch")
        return value

    def information_set(
        self,
        episode: Mapping[str, Any],
        tick: int,
        lane: int,
        seat: int,
    ) -> B.PublicInformationSet | None:
        if seat not in (0, 1):
            raise ExactSubsetOracleError("provider seat must be zero or one")
        modes = self._qualification_modes(episode)
        if not (
            0 <= tick < modes.shape[0]
            and 0 <= lane < modes.shape[1]
        ):
            raise ExactSubsetOracleError("provider tick/lane is out of bounds")
        mode = int(modes[tick, lane, seat])
        if mode == 0:
            return None
        time_steps, lanes = modes.shape[:2]
        prefix = (time_steps, lanes)
        armies = self._require_array(episode, "state_armies", prefix)[tick, lane]
        ownership = self._require_array(episode, "state_ownership", prefix)[tick, lane]
        castles = self._require_array(episode, "state_castles", prefix)[tick, lane]
        generals = self._require_array(
            episode, "state_general_positions", prefix
        )[tick, lane]
        dimensions = self._require_array(episode, "state_grid_dims", prefix)[tick, lane]
        state_time = int(self._require_array(episode, "state_time", prefix)[tick, lane])
        winner = int(self._require_array(episode, "state_winner", prefix)[tick, lane])
        pool = int(self._require_array(episode, "pool_slot", prefix)[tick, lane])
        state = G.continuation_state(
            armies=armies,
            ownership=ownership,
            castles=castles,
            mountains=self.mountains[lane],
            general_positions=generals,
            grid_dims=dimensions,
            time=state_time,
            winner=winner,
            pool_idx=pool,
        )
        height, width = (int(value) for value in dimensions)
        active = np.s_[:height, :width]
        wire_type = self._require_array(episode, "wire_type", (time_steps, lanes, 2))[tick, lane, seat]
        wire_owner = self._require_array(episode, "wire_owner", (time_steps, lanes, 2))[tick, lane, seat]
        wire_army = self._require_array(episode, "wire_army", (time_steps, lanes, 2))[tick, lane, seat]
        expected_type = np.full(armies.shape, L.TYPE_PLAIN, dtype=np.uint8)
        expected_type[self.mountains[lane]] = L.TYPE_MOUNTAIN
        expected_type[np.asarray(castles, dtype=bool)] = L.TYPE_CASTLE
        for row, column in np.asarray(generals, dtype=np.int64):
            expected_type[int(row), int(column)] = L.TYPE_GENERAL
        expected_owner = np.full(armies.shape, L.OWNER_NEUTRAL, dtype=np.uint8)
        expected_owner[np.asarray(ownership, dtype=bool)[seat]] = L.OWNER_ME
        expected_owner[np.asarray(ownership, dtype=bool)[1 - seat]] = L.OWNER_OPP
        if mode == 1:
            checked = np.ones((height, width), dtype=bool)
        else:
            if self._qualification_topology_value is None:
                raise ExactSubsetOracleError("public topology cache is unavailable")
            public_mountains = self._qualification_topology_value[
                tick, lane, seat, :height, :width
            ]
            if not np.array_equal(
                public_mountains, self.mountains[lane, :height, :width]
            ):
                raise ExactSubsetOracleError(
                    "frame-zero public mountain memory differs from exact topology"
                )
            public_general = np.argwhere(
                (wire_type[active] == L.TYPE_GENERAL)
                & (wire_owner[active] == L.OWNER_ME)
            )
            if public_general.shape != (1, 2):
                raise ExactSubsetOracleError(
                    "local quotient lacks exactly one public own general"
                )
            checked = _orthogonal_reach(
                (wire_type[active] == L.TYPE_GENERAL)
                & (wire_owner[active] == L.OWNER_ME),
                ~public_mountains,
                self.horizon,
            )
        if (
            not np.array_equal(wire_type[active][checked], expected_type[active][checked])
            or not np.array_equal(wire_owner[active][checked], expected_owner[active][checked])
            or not np.array_equal(wire_army[active][checked], np.asarray(armies)[active][checked])
        ):
            raise ExactSubsetOracleError(
                "certified public grid does not reconstruct exact truth"
            )
        own = np.asarray(ownership, dtype=bool)
        totals_land = [int(np.count_nonzero(own[player])) for player in range(2)]
        totals_army = [
            int(np.sum(np.where(own[player], armies, 0), dtype=np.int64))
            for player in range(2)
        ]
        scalar_expectations = {
            "wire_turn": state_time,
            "wire_my_land": totals_land[seat],
            "wire_my_army": totals_army[seat],
            "wire_opp_land": totals_land[1 - seat],
            "wire_opp_army": totals_army[1 - seat],
        }
        for name, expected in scalar_expectations.items():
            value = self._require_array(
                episode, name, (time_steps, lanes, 2)
            )[tick, lane, seat]
            if int(value) != expected:
                raise ExactSubsetOracleError(
                    f"fully observed public scalar {name} differs from truth"
                )
        observation = self._game.public_observation(state, seat)
        if np.any(np.asarray(observation[7])[active][checked]) or np.any(
            np.asarray(observation[8])[active][checked]
        ):
            raise ExactSubsetOracleError(
                "wire claimed completeness but exact observation retains fog"
            )
        return B.PublicInformationSet(
            (B.HiddenScenario(state=state, prior_public_histories=((), ())),),
            certificate_mode=(
                "enumerated-complete"
                if mode == 1
                else POSITIVE_TOPOLOGY_MODE
            ),
        )


def _bundle(
    config: ExactSubsetConfig, mountains: np.ndarray
) -> tuple[B.PublicInformationBoundedOracle, dict[str, Any]]:
    provider = FullyObservedSingletonProvider(
        mountains, horizon=config.horizon
    )
    game = G.ExactCompetitionContinuationGame()
    policies = policy_family()
    oracle = B.PublicInformationBoundedOracle(
        config=B.BoundedOracleConfig(
            horizon=config.horizon,
            max_transitions_per_certificate=config.max_transitions_per_certificate,
        ),
        game=game,
        information_sets=provider,
        defender_policies=policies,
        hostile_policies=policies,
    )
    descriptor = {
        "config": {
            "horizon": config.horizon,
            "max_transitions_per_certificate": config.max_transitions_per_certificate,
        },
        "defender_policy_manifests": [dict(item.policy_manifest) for item in policies],
        "format": WORKER_FORMAT,
        "game_manifest": game.manifest(),
        "hostile_policy_manifests": [dict(item.policy_manifest) for item in policies],
        "oracle_id": oracle.oracle_id,
        "oracle_manifest": oracle.manifest(),
        "provider_manifest": provider.manifest(),
        "qualification_scope": (
            "globally full active board or positive-only public clear "
            "H-step topology neighborhood around own general using the "
            "public frame-0 mountain memory ABI; every other hidden cell is "
            "conservatively passable and threatening"
        ),
        "unsupported_positions_valid": False,
        "version": WORKER_VERSION,
    }
    digest = CF.sha256_bytes(CF.canonical_json(descriptor))
    return oracle, {**descriptor, "worker_spec_sha256": digest}


def worker_spec(config: ExactSubsetConfig = ExactSubsetConfig()) -> dict[str, Any]:
    """Return the JSON-native worker contract without initializing a game state."""

    _, spec = _bundle(config, np.zeros((1, 1, 1), dtype=bool))
    return spec


def oracle_from_worker_spec(
    spec: Mapping[str, Any], mountains: Any
) -> B.PublicInformationBoundedOracle:
    if not isinstance(spec, Mapping):
        raise ExactSubsetOracleError("exact subset worker spec must be a mapping")
    config_value = spec.get("config")
    if not isinstance(config_value, Mapping) or set(config_value) != {
        "horizon",
        "max_transitions_per_certificate",
    }:
        raise ExactSubsetOracleError("exact subset worker config fields mismatch")
    config = ExactSubsetConfig(
        horizon=config_value["horizon"],
        max_transitions_per_certificate=config_value[
            "max_transitions_per_certificate"
        ],
    )
    oracle, expected = _bundle(config, np.asarray(mountains))
    if dict(spec) != expected:
        raise ExactSubsetOracleError("exact subset worker spec digest/manifest mismatch")
    return oracle


def counterfactual_semantics(spec: Mapping[str, Any]) -> str:
    oracle_id = spec.get("oracle_id") if isinstance(spec, Mapping) else None
    if not isinstance(oracle_id, str):
        raise ExactSubsetOracleError("worker spec lacks oracle ID")
    return (
        "partial exact-rule bounded survival through H for the manifest policy "
        "family; valid states are globally complete or positive-only H-local "
        "public-topology clear-general equivalence classes derived from public "
        "frame-0 mountain memory; all other ambiguous positions and every local "
        f"negative remain invalid; oracle={oracle_id}"
    )


__all__ = [
    "CurrentPublicPolicy",
    "ExactSubsetConfig",
    "ExactSubsetOracleError",
    "FullyObservedSingletonProvider",
    "POSITIVE_TOPOLOGY_MODE",
    "counterfactual_semantics",
    "oracle_from_worker_spec",
    "policy_family",
    "worker_spec",
]
