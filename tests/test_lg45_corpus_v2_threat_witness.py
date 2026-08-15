"""Public-only parity and fail-closed tests for threat witnesses."""

from __future__ import annotations

from dataclasses import dataclass
import itertools

import numpy as np
import pytest

from tests.test_lg45_corpus_v2_sampler_support import (
    _generated_fixture,
    _prospective_negative_group,
    _state_from_topology,
)
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_generals_oracle as G
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_public_witness as W
from training.lg45 import corpus_v2_sampler_support as S
from training.lg45 import corpus_v2_threat_witness as T


def _wire_history(
    observations,
    own_actions,
    *,
    defender_seat=0,
    episode_id="tiny",
):
    values = {
        "wire_type": [],
        "wire_owner": [],
        "wire_army": [],
        "wire_turn": [],
        "wire_my_land": [],
        "wire_my_army": [],
        "wire_opp_land": [],
        "wire_opp_army": [],
    }
    for observation in observations:
        armies = np.asarray(observation[0], dtype=np.int32)
        cell_type = np.full(armies.shape, L.TYPE_PLAIN, dtype=np.uint8)
        cell_type[np.asarray(observation[7], dtype=bool)] = L.TYPE_FOG
        cell_type[np.asarray(observation[8], dtype=bool)] = L.TYPE_STRUCTURE_IN_FOG
        cell_type[np.asarray(observation[3], dtype=bool)] = L.TYPE_MOUNTAIN
        cell_type[np.asarray(observation[2], dtype=bool)] = L.TYPE_CASTLE
        cell_type[np.asarray(observation[1], dtype=bool)] = L.TYPE_GENERAL
        owner = np.full(armies.shape, L.OWNER_NEUTRAL, dtype=np.uint8)
        owner[np.asarray(observation[5], dtype=bool)] = L.OWNER_ME
        owner[np.asarray(observation[6], dtype=bool)] = L.OWNER_OPP
        values["wire_type"].append(cell_type)
        values["wire_owner"].append(owner)
        values["wire_army"].append(armies)
        for name, index in (
            ("wire_my_land", 9),
            ("wire_my_army", 10),
            ("wire_opp_land", 11),
            ("wire_opp_army", 12),
            ("wire_turn", 13),
        ):
            values[name].append(int(np.asarray(observation[index]).reshape(-1)[0]))
    arrays = {name: np.asarray(value) for name, value in values.items()}
    return T.DefenderPublicHistory(
        **arrays,
        own_actions=np.asarray(own_actions, dtype=np.int32).reshape((-1, 5)),
        defender_seat=defender_seat,
        episode_id=episode_id,
        source_public_sha256="a" * 64,
    )


def _tiny_sampler_world(size: int):
    config = S.SamplerConfig(
        min_height=size,
        max_height=size,
        min_width=size,
        max_width=size,
        pad_to=21,
        mountain_density_min=1 / (size * size),
        mountain_density_max=1 / (size * size),
        min_castles=1,
        max_castles=1,
        castle_value_min=1,
        castle_value_max=2,
        min_generals_distance=1,
        max_generals_distance=None,
        spawn_candidates=2,
        spawn_room_radius=1,
        spawn_room_tolerance=size * size,
    )
    topology = np.zeros((size, size), dtype=bool)
    certificate = S.SamplerSupportCertificate(
        ((0, 1),), ((0, 0), (size - 1, size - 1))
    )
    dummy = _state_from_topology(
        config, topology, ((0, 0), (size - 1, size - 1))
    )
    truth = S._initial_truth(dummy, config)
    geometry = S._support_geometry(truth, certificate, config)
    second = tuple(int(value) for value in np.argwhere(geometry["second_valid"])[0])
    state = _state_from_topology(
        config, topology, (geometry["first"], second)
    )
    attestation = S.validate_sampler_support(state, certificate, config=config)
    @dataclass(frozen=True)
    class ReducedParityWorld:
        state: object
        certificate: object
        attestation: object
        state_sha256: str

    return ReducedParityWorld(
        state,
        certificate,
        attestation,
        W.state_payload_sha256(state),
    )


@pytest.mark.parametrize("size", (3, 4))
def test_tiny_exhaustive_one_step_frontier_matches_manual_enumeration(size):
    game = G.ExactCompetitionContinuationGame()
    world = _tiny_sampler_world(size)
    state = world.state
    histories = [[], []]
    hostile_tape = []
    own_actions = []
    observations = []
    for _ in range(2):
        current = tuple(game.public_observation(state, seat) for seat in (0, 1))
        observations.append(current[0])
        for seat in (0, 1):
            histories[seat].append(current[seat])
        own_actions.append(G.PASS_ACTION.copy())
        hostile_tape.append(G.PASS_ACTION.copy())
        state = game.step(state, (G.PASS_ACTION, G.PASS_ACTION))
    current = tuple(game.public_observation(state, seat) for seat in (0, 1))
    observations.append(current[0])
    hostile_actions = T.enumerate_hostile_actions(
        state,
        hostile_seat=1,
        defender_general=tuple(
            int(value) for value in np.asarray(state.state.general_positions[0])
        ),
        branch_limit=None,
        game=game,
    )
    selected = hostile_actions[-1]
    successor = game.step(state, (G.PASS_ACTION, selected))
    observations.append(game.public_observation(successor, 0))
    own_actions.append(G.PASS_ACTION.copy())
    history = _wire_history(observations, own_actions)
    node = T.ReplayNode(
        world,
        state,
        tuple(hostile_tape),
        (tuple(histories[0]), tuple(histories[1])),
    )
    config = T.ThreatSearchConfig(
        max_initial_worlds=8,
        max_transition_nodes_per_step=10_000,
        max_frontier=10_000,
        hostile_action_branch=1,
        max_route_candidates=32,
    )
    advanced, stats = T.advance_frontier(
        (node,), history, tick=2, config=config, exhaustive_actions=True, game=game
    )
    expected = {}
    expected_key = game.observation_key(history.observation(3))
    for action in hostile_actions:
        candidate = game.step(state, (G.PASS_ACTION, action))
        if game.observation_key(game.public_observation(candidate, 0)) == expected_key:
            expected[W.state_payload_sha256(candidate)] = candidate
    assert not stats.budget_exhausted
    assert {W.state_payload_sha256(node.state) for node in advanced} == set(expected)


def test_public_projection_is_invariant_to_opponent_action_column_and_suffix():
    game, _, _, _, tapes, own, public, _ = _prospective_negative_group()
    del game, tapes
    base = _wire_history(public, own)
    frames = base.frames
    arrays = {
        "wire_type": np.stack([base.wire_type, base.wire_type], axis=1),
        "wire_owner": np.stack([base.wire_owner, base.wire_owner], axis=1),
        "wire_army": np.stack([base.wire_army, base.wire_army], axis=1),
        "wire_turn": np.stack([base.wire_turn, base.wire_turn], axis=1),
        "wire_my_land": np.stack([base.wire_my_land, base.wire_my_land], axis=1),
        "wire_my_army": np.stack([base.wire_my_army, base.wire_my_army], axis=1),
        "wire_opp_land": np.stack([base.wire_opp_land, base.wire_opp_land], axis=1),
        "wire_opp_army": np.stack([base.wire_opp_army, base.wire_opp_army], axis=1),
        "actions": np.zeros((frames, 2, 5), dtype=np.int32),
    }
    arrays["actions"][:-1, 0] = own
    first = T.DefenderPublicHistory.from_episode_arrays(
        arrays,
        start=0,
        stop=frames,
        defender_seat=0,
        episode_id="invariance",
        source_public_sha256="b" * 64,
    )
    arrays["actions"][:, 1] = np.arange(frames * 5).reshape(frames, 5)
    second = T.DefenderPublicHistory.from_episode_arrays(
        arrays,
        start=0,
        stop=frames,
        defender_seat=0,
        episode_id="invariance",
        source_public_sha256="b" * 64,
    )
    assert first.prefix_sha256() == second.prefix_sha256()
    midpoint = 32
    short = T.DefenderPublicHistory(
        wire_type=first.wire_type[: midpoint + 1],
        wire_owner=first.wire_owner[: midpoint + 1],
        wire_army=first.wire_army[: midpoint + 1],
        wire_turn=first.wire_turn[: midpoint + 1],
        wire_my_land=first.wire_my_land[: midpoint + 1],
        wire_my_army=first.wire_my_army[: midpoint + 1],
        wire_opp_land=first.wire_opp_land[: midpoint + 1],
        wire_opp_army=first.wire_opp_army[: midpoint + 1],
        own_actions=first.own_actions[:midpoint],
        defender_seat=0,
        episode_id="invariance",
        source_public_sha256="b" * 64,
    )
    assert short.prefix_sha256(midpoint) == first.prefix_sha256(midpoint)


def test_competition_frame_zero_synthesizes_only_certified_public_matches():
    game = G.ExactCompetitionContinuationGame()
    initial, _ = _generated_fixture(0)
    public = game.public_observation(initial, 0)
    history = _wire_history((public,), ())
    worlds = T.synthesize_initial_worlds(history, max_worlds=32, game=game)
    assert worlds
    for world in worlds:
        assert world.attestation["positive_measure_proof"] is True
        assert world.attestation["prior_id"].startswith(
            "competition-sampler-support-v1:"
        )
        assert game.observation_key(game.public_observation(world.state, 0)) == (
            game.observation_key(public)
        )


def test_prospective_sampler_worlds_compose_into_public_only_u0():
    (
        game,
        initial,
        certificate,
        current_states,
        hostile_tapes,
        own_actions,
        public_history,
        _,
    ) = _prospective_negative_group()
    history = _wire_history(public_history, own_actions)
    attestation = S.validate_sampler_support(initial, certificate)
    world = T.CertifiedInitialWorld(
        initial, certificate, attestation, W.state_payload_sha256(initial)
    )
    nodes = []
    for current_state, tape in zip(current_states, hostile_tapes, strict=True):
        state = initial
        prior = [[], []]
        for own_action, hostile_action in zip(own_actions, tape, strict=True):
            current = tuple(game.public_observation(state, seat) for seat in (0, 1))
            for seat in (0, 1):
                prior[seat].append(current[seat])
            state = game.step(state, (own_action, hostile_action))
        assert W.state_payload_sha256(state) == W.state_payload_sha256(current_state)
        nodes.append(
            T.ReplayNode(
                world,
                state,
                tuple(tape),
                (tuple(prior[0]), tuple(prior[1])),
            )
        )
    result = T.find_tick_witnesses(
        nodes,
        history,
        tick=history.frames - 1,
        config=T.ThreatSearchConfig(max_route_candidates=64),
        game=game,
    )
    assert len(result.policy_witnesses) == 4
    assert result.upper_zero_valid and result.upper_zero
    assert result.verified_catalog is not None
    assert len(result.verified_catalog.catalog.records) >= 1


def test_manifest_is_engineering_only_and_binds_no_forbidden_input():
    manifest = T.extractor_manifest(T.ThreatSearchConfig())
    assert manifest["engineering_nonadmissible"] is True
    assert manifest["binary_v3_admission_unchanged"] is True
    assert manifest["forbidden_episode_inputs"] == list(T.FORBIDDEN_INPUTS)
    assert not set(T.FORBIDDEN_INPUTS) & set(manifest["input_fields"])
    unsigned = {
        name: value for name, value in manifest.items() if name != "manifest_sha256"
    }
    assert manifest["manifest_sha256"] == CF.sha256_bytes(
        CF.canonical_json(unsigned)
    )


def test_history_rejects_nonconsecutive_turns_and_hidden_armies():
    initial, _ = _generated_fixture(1)
    game = G.ExactCompetitionContinuationGame()
    state = game.step(initial, (G.PASS_ACTION, G.PASS_ACTION))
    history = _wire_history(
        (game.public_observation(initial, 0), game.public_observation(state, 0)),
        (G.PASS_ACTION,),
    )
    values = {
        name: np.asarray(getattr(history, name)).copy()
        for name in (
            "wire_type",
            "wire_owner",
            "wire_army",
            "wire_turn",
            "wire_my_land",
            "wire_my_army",
            "wire_opp_land",
            "wire_opp_army",
        )
    }
    values["wire_turn"][1] = 3
    with pytest.raises(T.ThreatWitnessError, match="consecutive"):
        T.DefenderPublicHistory(
            **values,
            own_actions=history.own_actions,
            defender_seat=0,
            episode_id="bad",
            source_public_sha256="c" * 64,
        )
    values["wire_turn"] = history.wire_turn
    hidden = np.argwhere(
        (history.wire_type == L.TYPE_FOG)
        | (history.wire_type == L.TYPE_STRUCTURE_IN_FOG)
    )[0]
    values["wire_army"][tuple(hidden)] = 1
    with pytest.raises(T.ThreatWitnessError, match="hidden.*armies"):
        T.DefenderPublicHistory(
            **values,
            own_actions=history.own_actions,
            defender_seat=0,
            episode_id="bad",
            source_public_sha256="c" * 64,
        )
