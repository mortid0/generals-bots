"""Public-only observation-delta guided witness extraction.

This module is an isolated engineering experiment.  It does not provide
production labels and it does not change the binary-v3 admission contract.
The only episode-dependent inputs are one defender's frames from turn zero
through the decision frame and that defender's preceding actions.

The backward half is an abstract inverse, not a reconstruction of hidden
truth.  Starting at the earliest future *publicly visible* hostile cell, it
propagates a one-edge-per-tick predecessor cone over the public frame-zero
topology.  Concrete sampler-certified forward hypotheses are joined to that
cone and ordered by the public scoreboard/land deltas.  Search remains
incomplete.  A candidate becomes a witness only after the independent exact
sampler-support replay verifier accepts its complete action tape.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_generals_oracle as G
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_public_witness as W
from training.lg45 import corpus_v2_sampler_support as S
from training.lg45 import corpus_v2_threat_witness as T


FORMAT = "lg45-public-observation-delta-mitm"
VERSION = 1
INPUT_FIELDS = T.INPUT_FIELDS
FORBIDDEN_INPUTS = T.FORBIDDEN_INPUTS


class ObservationDeltaMITMError(ValueError):
    """A public input, abstract predecessor, or exact replay failed closed."""


def _sources() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    names = (
        "generals/core/game.py",
        "training/lg45/corpus_v2_generals_oracle.py",
        "training/lg45/corpus_v2_observation_delta_mitm.py",
        "training/lg45/corpus_v2_public_witness.py",
        "training/lg45/corpus_v2_sampler_support.py",
        "training/lg45/corpus_v2_threat_witness.py",
    )
    return {name: CF.file_sha256(root / name) for name in names}


def extractor_manifest(config: T.ThreatSearchConfig) -> dict[str, Any]:
    prior = S.sampler_prior_manifest()
    descriptor = {
        "backward_semantics": (
            "abstract one-edge-per-tick predecessor cones from defender-visible "
            "hostile cells; joins guide an incomplete concrete forward search"
        ),
        "binary_v3_admission_unchanged": True,
        "candidate_acceptance": (
            "complete exact public-prefix replay from a mechanically verified "
            "competition-sampler-support-v1 initial state"
        ),
        "config": config.descriptor(),
        "engineering_nonadmissible": True,
        "forbidden_episode_inputs": list(FORBIDDEN_INPUTS),
        "format": FORMAT,
        "input_fields": list(INPUT_FIELDS),
        "no_witness_semantics": "unknown; never a negative certificate",
        "prior_id": prior["prior_id"],
        "prior_sha256": prior["prior_sha256"],
        "rules_sha256": G.exact_game_manifest()["manifest_sha256"],
        "source_sha256": _sources(),
        "version": VERSION,
    }
    return {
        **descriptor,
        "manifest_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }


def _immutable(value: Any, *, dtype: np.dtype[Any]) -> np.ndarray:
    result = np.ascontiguousarray(np.asarray(value, dtype=dtype)).copy()
    result.flags.writeable = False
    return result


@dataclass(frozen=True)
class PublicEdgeDelta:
    """The four public aggregate deltas across one observed edge."""

    tick: int
    own_land: int
    own_army: int
    hostile_land: int
    hostile_army: int


@dataclass(frozen=True)
class BackwardThreatLayer:
    """An abstract predecessor cone for the next public hostile contact."""

    tick: int
    anchor_tick: int | None
    target_cells: tuple[tuple[int, int], ...]
    target_armies: tuple[int, ...]
    remaining_steps: int
    distance_to_target: np.ndarray
    predecessor_cone: np.ndarray

    def __post_init__(self) -> None:
        distance = _immutable(self.distance_to_target, dtype=np.int32)
        cone = _immutable(self.predecessor_cone, dtype=bool)
        if distance.shape != (21, 21) or cone.shape != (21, 21):
            raise ObservationDeltaMITMError(
                "backward predecessor layers require the 21x21 wire canvas"
            )
        if self.anchor_tick is None:
            if self.target_cells or self.target_armies or self.remaining_steps != 0:
                raise ObservationDeltaMITMError("empty backward layer is inconsistent")
        elif (
            self.anchor_tick < self.tick
            or self.remaining_steps != self.anchor_tick - self.tick
            or not self.target_cells
            or len(self.target_cells) != len(self.target_armies)
        ):
            raise ObservationDeltaMITMError("backward layer anchor is inconsistent")
        object.__setattr__(self, "distance_to_target", distance)
        object.__setattr__(self, "predecessor_cone", cone)


@dataclass(frozen=True)
class BackwardThreatPlan:
    """All public deltas and abstract inverse layers through one decision."""

    decision_tick: int
    public_prefix_sha256: str
    topology_sha256: str
    edge_deltas: tuple[PublicEdgeDelta, ...]
    layers: tuple[BackwardThreatLayer, ...]


def _public_topology(history: T.DefenderPublicHistory) -> np.ndarray:
    first = history.wire_type[0]
    return ~(
        (first == L.TYPE_MOUNTAIN)
        | (first == L.TYPE_STRUCTURE_IN_FOG)
    )


def _visible_hostile_targets(
    history: T.DefenderPublicHistory, tick: int
) -> tuple[tuple[tuple[int, int], int], ...]:
    visible_hostile = (
        (history.wire_owner[tick] == L.OWNER_OPP)
        & (history.wire_army[tick] > 0)
        & (history.wire_type[tick] != L.TYPE_FOG)
        & (history.wire_type[tick] != L.TYPE_STRUCTURE_IN_FOG)
    )
    return tuple(
        ((int(row), int(column)), int(history.wire_army[tick, row, column]))
        for row, column in np.argwhere(visible_hostile)
    )


def build_backward_plan(
    history: T.DefenderPublicHistory,
    *,
    decision_tick: int,
) -> BackwardThreatPlan:
    """Build public-only inverse cones without accepting a post-decision frame."""

    if not isinstance(history, T.DefenderPublicHistory):
        raise ObservationDeltaMITMError("MITM requires DefenderPublicHistory")
    if type(decision_tick) is not int or decision_tick < 0:
        raise ObservationDeltaMITMError("decision tick must be nonnegative")
    if history.frames != decision_tick + 1:
        raise ObservationDeltaMITMError(
            "history must end exactly at the decision frame; future frames forbidden"
        )
    topology = _public_topology(history)
    target_rows = [
        _visible_hostile_targets(history, tick) for tick in range(history.frames)
    ]
    next_anchor: int | None = None
    anchors: list[int | None] = [None] * history.frames
    for tick in range(decision_tick, -1, -1):
        if target_rows[tick]:
            next_anchor = tick
        anchors[tick] = next_anchor

    sentinel = topology.size
    layers = []
    for tick, anchor in enumerate(anchors):
        if anchor is None:
            distance = np.full((21, 21), sentinel, dtype=np.int32)
            cone = topology.copy()
            targets: tuple[tuple[tuple[int, int], int], ...] = ()
            remaining = 0
        else:
            targets = target_rows[anchor]
            distance = np.full((21, 21), sentinel, dtype=np.int32)
            for cell, _ in targets:
                distance = np.minimum(
                    distance,
                    S._distance_field(topology, cell),
                )
            remaining = anchor - tick
            cone = topology & (distance <= remaining)
        layers.append(
            BackwardThreatLayer(
                tick=tick,
                anchor_tick=anchor,
                target_cells=tuple(cell for cell, _ in targets),
                target_armies=tuple(army for _, army in targets),
                remaining_steps=remaining,
                distance_to_target=distance,
                predecessor_cone=cone,
            )
        )

    deltas = tuple(
        PublicEdgeDelta(
            tick=tick,
            own_land=int(history.wire_my_land[tick + 1])
            - int(history.wire_my_land[tick]),
            own_army=int(history.wire_my_army[tick + 1])
            - int(history.wire_my_army[tick]),
            hostile_land=int(history.wire_opp_land[tick + 1])
            - int(history.wire_opp_land[tick]),
            hostile_army=int(history.wire_opp_army[tick + 1])
            - int(history.wire_opp_army[tick]),
        )
        for tick in range(decision_tick)
    )
    return BackwardThreatPlan(
        decision_tick=decision_tick,
        public_prefix_sha256=history.prefix_sha256(decision_tick),
        topology_sha256=CF.array_payload_sha256(
            {"public_frame_zero_passable": topology}
        ),
        edge_deltas=deltas,
        layers=tuple(layers),
    )


def _hostile_planes(
    node: T.ReplayNode, defender_seat: int
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    hostile = 1 - defender_seat
    state = node.state.state
    ownership = np.asarray(state.ownership)[hostile]
    armies = np.asarray(state.armies)
    height, width = (int(value) for value in np.asarray(state.grid_dims))
    return ownership[:height, :width], armies[:height, :width], (height, width)


def _join_metrics(
    node: T.ReplayNode,
    *,
    defender_seat: int,
    layer: BackwardThreatLayer,
) -> tuple[bool, int, int, tuple[int, int]]:
    ownership, armies, (height, width) = _hostile_planes(node, defender_seat)
    if layer.anchor_tick is None:
        cells = np.argwhere(ownership)
        lead = (-1, -1) if not len(cells) else tuple(int(x) for x in cells[0])
        return True, 0, 0, lead
    distance = layer.distance_to_target[:height, :width]
    if not np.any(ownership):
        return False, height * width, sum(layer.target_armies), (-1, -1)
    ranked = sorted(
        (tuple(int(value) for value in cell) for cell in np.argwhere(ownership)),
        key=lambda cell: (int(distance[cell]), -int(armies[cell]), cell),
    )
    lead = ranked[0]
    minimum = int(distance[lead])
    mass_gap = min(
        (
            abs(int(armies[cell]) - desired)
            if ownership[cell]
            else desired
        )
        for cell, desired in zip(
            layer.target_cells, layer.target_armies, strict=True
        )
    )
    return minimum <= layer.remaining_steps, minimum, mass_gap, lead


def _action_destination(action: np.ndarray) -> tuple[int, int] | None:
    if int(action[0]) != L.KIND_MOVE:
        return None
    offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
    row, column, direction = (int(action[1]), int(action[2]), int(action[3]))
    dr, dc = offsets[direction]
    return row + dr, column + dc


def _rank_actions(
    node: T.ReplayNode,
    actions: Sequence[np.ndarray],
    *,
    defender_seat: int,
    layer: BackwardThreatLayer,
    delta: PublicEdgeDelta,
) -> tuple[np.ndarray, ...]:
    ownership, armies, (height, width) = _hostile_planes(node, defender_seat)
    distance = layer.distance_to_target[:height, :width]

    def key(action: np.ndarray) -> tuple[Any, ...]:
        kind = int(action[0])
        destination = _action_destination(action)
        if destination is None:
            progress = height * width
            capture_alignment = int(delta.hostile_land > 0)
            target_reinforcement = 1
        else:
            source = int(action[1]), int(action[2])
            progress = int(distance[destination])
            destination_owned = bool(ownership[destination])
            capture_alignment = (
                int(destination_owned)
                if delta.hostile_land > 0
                else int(not destination_owned)
            )
            target_reinforcement = int(
                destination not in layer.target_cells
                or not bool(ownership[source])
                or int(armies[source]) < 2
            )
        build_alignment = int(
            (kind == L.KIND_BUILD) != (delta.hostile_army <= -30)
        )
        kind_tie = {L.KIND_MOVE: 0, L.KIND_PASS: 1, L.KIND_BUILD: 2}.get(
            kind, 3
        )
        return (
            capture_alignment,
            progress,
            target_reinforcement,
            build_alignment,
            kind_tie,
            tuple(int(value) for value in action),
        )

    return tuple(sorted(actions, key=key))


def _aggregate_score(state: G.CompetitionContinuationState) -> tuple[int, ...]:
    current = state.state
    armies = np.asarray(current.armies, dtype=np.int64)
    ownership = np.asarray(current.ownership, dtype=bool)
    return (
        int(np.count_nonzero(ownership[0])),
        int(np.sum(armies[ownership[0]], dtype=np.int64)),
        int(np.count_nonzero(ownership[1])),
        int(np.sum(armies[ownership[1]], dtype=np.int64)),
    )


def _expected_score(
    history: T.DefenderPublicHistory, tick: int
) -> tuple[int, ...]:
    defender = history.defender_seat
    own = (
        int(history.wire_my_land[tick]),
        int(history.wire_my_army[tick]),
    )
    hostile = (
        int(history.wire_opp_land[tick]),
        int(history.wire_opp_army[tick]),
    )
    return (*own, *hostile) if defender == 0 else (*hostile, *own)


def _node_identity(node: T.ReplayNode) -> tuple[str, str]:
    tape = (
        np.stack(node.hostile_actions)
        if node.hostile_actions
        else np.empty((0, 5), dtype=np.int32)
    )
    return (
        node.world.state_sha256,
        CF.array_payload_sha256({"hostile_actions": tape}),
    )


def _node_priority(
    node: T.ReplayNode,
    *,
    defender_seat: int,
    layer: BackwardThreatLayer,
) -> tuple[Any, ...]:
    compatible, distance, mass_gap, lead = _join_metrics(
        node, defender_seat=defender_seat, layer=layer
    )
    return (
        int(not compatible),
        distance,
        mass_gap,
        lead,
        *_node_identity(node),
    )


def _retain_join_diversity(
    candidates: Sequence[T.ReplayNode],
    *,
    limit: int,
    defender_seat: int,
    layer: BackwardThreatLayer,
) -> tuple[T.ReplayNode, ...]:
    ordered = sorted(
        candidates,
        key=lambda node: _node_priority(
            node, defender_seat=defender_seat, layer=layer
        ),
    )
    buckets: dict[tuple[str, tuple[int, int]], list[T.ReplayNode]] = {}
    seen = set()
    for node in ordered:
        identity = _node_identity(node)
        if identity in seen:
            continue
        seen.add(identity)
        _, _, _, lead = _join_metrics(
            node, defender_seat=defender_seat, layer=layer
        )
        buckets.setdefault((node.world.state_sha256, lead), []).append(node)
    retained = []
    while len(retained) < limit:
        advanced = False
        for bucket in buckets.values():
            if bucket:
                retained.append(bucket.pop(0))
                advanced = True
                if len(retained) == limit:
                    break
        if not advanced:
            break
    return tuple(retained)


@dataclass(frozen=True)
class DeltaAdvanceStats:
    attempted_transitions: int
    scalar_matches: int
    public_matches: int
    inverse_joined_candidates: int
    retained_nodes: int
    budget_exhausted: bool


def advance_delta_mitm(
    frontier: Sequence[T.ReplayNode],
    history: T.DefenderPublicHistory,
    plan: BackwardThreatPlan,
    *,
    tick: int,
    config: T.ThreatSearchConfig,
    exhaustive: bool = False,
    game: G.ExactCompetitionContinuationGame | None = None,
) -> tuple[tuple[T.ReplayNode, ...], DeltaAdvanceStats]:
    """Join one concrete forward edge to the next abstract inverse layer."""

    if type(tick) is not int or not 0 <= tick < plan.decision_tick:
        raise ObservationDeltaMITMError("MITM edge tick is outside the prefix")
    if plan.public_prefix_sha256 != history.prefix_sha256(plan.decision_tick):
        raise ObservationDeltaMITMError("backward plan is bound to another prefix")
    exact = G.ExactCompetitionContinuationGame() if game is None else game
    defender = history.defender_seat
    hostile = 1 - defender
    expected_current = exact.observation_key(history.observation(tick))
    expected_next = exact.observation_key(history.observation(tick + 1))
    expected_score = _expected_score(history, tick + 1)
    layer = plan.layers[tick + 1]
    delta = plan.edge_deltas[tick]
    own_action = history.own_actions[tick]

    scheduled: list[tuple[T.ReplayNode, tuple[Any, ...], tuple[np.ndarray, ...]]] = []
    for node in sorted(
        frontier,
        key=lambda value: _node_priority(
            value, defender_seat=defender, layer=plan.layers[tick]
        ),
    ):
        observations = tuple(exact.public_observation(node.state, seat) for seat in (0, 1))
        if exact.observation_key(observations[defender]) != expected_current:
            raise ObservationDeltaMITMError(
                "forward node differs from its bound defender frame"
            )
        if not exact.is_legal(node.state, defender, own_action):
            continue
        histories = tuple(
            (*node.prior_public_histories[seat], observations[seat])
            for seat in (0, 1)
        )
        hostile_actions = T.enumerate_hostile_actions(
            node.state,
            hostile_seat=hostile,
            defender_general=T._general_from_observation(history.observation(tick)),
            threat_cells=layer.target_cells,
            branch_limit=None,
            game=exact,
        )
        ranked_actions = _rank_actions(
            node,
            hostile_actions,
            defender_seat=defender,
            layer=layer,
            delta=delta,
        )
        if not exhaustive:
            ranked_actions = ranked_actions[: config.hostile_action_branch]
        scheduled.append((node, histories, ranked_actions))

    candidates = []
    attempts = 0
    scalar_matches = 0
    public_matches = 0
    joined = 0
    exhausted = False
    maximum_rank = max((len(item[2]) for item in scheduled), default=0)
    for action_rank in range(maximum_rank):
        for node, histories, hostile_actions in scheduled:
            if action_rank >= len(hostile_actions):
                continue
            if not exhaustive and attempts >= config.max_transition_nodes_per_step:
                exhausted = True
                break
            hostile_action = hostile_actions[action_rank]
            attempts += 1
            pair: list[Any] = [None, None]
            pair[defender] = own_action
            pair[hostile] = hostile_action
            successor = exact.step(node.state, (pair[0], pair[1]))
            if _aggregate_score(successor) != expected_score:
                continue
            scalar_matches += 1
            if exact.observation_key(exact.public_observation(successor, defender)) != expected_next:
                continue
            public_matches += 1
            candidate = T.ReplayNode(
                node.world,
                successor,
                (*node.hostile_actions, np.asarray(hostile_action, dtype=np.int32)),
                histories,
            )
            compatible, _, _, _ = _join_metrics(
                candidate, defender_seat=defender, layer=layer
            )
            if compatible:
                joined += 1
                candidates.append(candidate)
        if exhausted:
            break

    if exhaustive:
        retained = tuple(candidates)
    else:
        retained = _retain_join_diversity(
            candidates,
            limit=config.max_frontier,
            defender_seat=defender,
            layer=layer,
        )
    return retained, DeltaAdvanceStats(
        attempted_transitions=attempts,
        scalar_matches=scalar_matches,
        public_matches=public_matches,
        inverse_joined_candidates=joined,
        retained_nodes=len(retained),
        budget_exhausted=exhausted,
    )


@dataclass(frozen=True)
class DeltaMITMSearchResult:
    plan: BackwardThreatPlan
    frontier: tuple[T.ReplayNode, ...]
    edge_stats: tuple[DeltaAdvanceStats, ...]
    death_edge: int | None

    @property
    def attempted_transitions(self) -> int:
        return sum(row.attempted_transitions for row in self.edge_stats)

    @property
    def public_matches(self) -> int:
        return sum(row.public_matches for row in self.edge_stats)


def search_certified_prefix(
    worlds: Sequence[T.CertifiedInitialWorld],
    history: T.DefenderPublicHistory,
    *,
    config: T.ThreatSearchConfig,
    exhaustive: bool = False,
    game: G.ExactCompetitionContinuationGame | None = None,
) -> DeltaMITMSearchResult:
    """Search exactly the supplied prefix from sampler-certified worlds."""

    if not worlds or any(not isinstance(world, T.CertifiedInitialWorld) for world in worlds):
        raise ObservationDeltaMITMError(
            "real-prefix MITM requires sampler-certified initial worlds"
        )
    if len(worlds) > config.max_initial_worlds:
        raise ObservationDeltaMITMError("initial worlds exceed the bound budget")
    plan = build_backward_plan(history, decision_tick=history.frames - 1)
    exact = G.ExactCompetitionContinuationGame() if game is None else game
    frontier = T.initial_frontier(worlds)
    statistics = []
    death_edge = None
    for tick in range(plan.decision_tick):
        frontier, edge = advance_delta_mitm(
            frontier,
            history,
            plan,
            tick=tick,
            config=config,
            exhaustive=exhaustive,
            game=exact,
        )
        statistics.append(edge)
        if not frontier:
            death_edge = tick
            break
    return DeltaMITMSearchResult(
        plan=plan,
        frontier=tuple(frontier),
        edge_stats=tuple(statistics),
        death_edge=death_edge,
    )


def verify_search_result(
    result: DeltaMITMSearchResult,
    history: T.DefenderPublicHistory,
    *,
    game: G.ExactCompetitionContinuationGame | None = None,
) -> W.VerifiedWitnessCatalog:
    """Issue witnesses only through exact sampler-support replay validation."""

    if not result.frontier:
        raise ObservationDeltaMITMError("empty search result has no witness semantics")
    if result.plan.public_prefix_sha256 != history.prefix_sha256():
        raise ObservationDeltaMITMError("search result is bound to another prefix")
    unique_worlds: dict[str, T.CertifiedInitialWorld] = {}
    for node in result.frontier:
        unique_worlds.setdefault(node.world.state_sha256, node.world)
    support = S.CertifiedSamplerSupport(
        tuple(
            (world.state, world.certificate) for world in unique_worlds.values()
        )
    )
    candidates = tuple(
        W.HiddenTraceCandidate(node.world.state, node.hostile_actions)
        for node in result.frontier
    )
    return S.build_sampler_witness_catalog(
        candidates,
        defender_seat=history.defender_seat,
        defender_public_history=tuple(
            history.observation(tick) for tick in range(history.frames)
        ),
        defender_actions=history.own_actions,
        certified_support=support,
        game=game,
    )


__all__ = [
    "BackwardThreatLayer",
    "BackwardThreatPlan",
    "DeltaAdvanceStats",
    "DeltaMITMSearchResult",
    "FORBIDDEN_INPUTS",
    "FORMAT",
    "INPUT_FIELDS",
    "ObservationDeltaMITMError",
    "PublicEdgeDelta",
    "VERSION",
    "advance_delta_mitm",
    "build_backward_plan",
    "extractor_manifest",
    "search_certified_prefix",
    "verify_search_result",
]
