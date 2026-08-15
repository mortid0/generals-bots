"""Focused contract tests for streaming LG-45 plan-v2 labels."""

from __future__ import annotations

from dataclasses import fields
import json

import numpy as np
import pytest

from training.lg45 import corpus_v2_labels as L


def _public_fixture(turns: int = 12) -> tuple[dict[str, np.ndarray], np.ndarray]:
    lanes, height, width = 1, 5, 5
    wire_type = np.full(
        (turns, lanes, 2, height, width), L.TYPE_PLAIN, dtype=np.uint8
    )
    wire_owner = np.zeros_like(wire_type)
    wire_army = np.zeros_like(wire_type, dtype=np.int32)
    for tick in range(turns):
        for seat in range(2):
            wire_type[tick, 0, seat, 4, 0] = L.TYPE_GENERAL
            wire_owner[tick, 0, seat, 4, 0] = L.OWNER_ME
            wire_army[tick, 0, seat, 4, 0] = 5
    # Visible enemy territory persists across the whole interval, including
    # the three-frame gap where only an immovable one-army garrison remains.
    # This is the pathological case that made ABI-v1 ownership contact unable
    # to express a useful recontact event.
    for tick in range(2, 9):
        wire_owner[tick, 0, 0, 0, 4] = L.OWNER_OPP
        wire_army[tick, 0, 0, 0, 4] = 1
    for tick in (2, 3, 7, 8):
        wire_army[tick, 0, 0, 0, 4] = 8
    actions = np.broadcast_to(
        np.asarray([L.KIND_PASS, 0, 0, 0, 0], dtype=np.int16),
        (turns, lanes, 2, 5),
    ).copy()
    # Same physical stack continues across the chosen shard boundary.
    wire_owner[5, 0, 0, 3, 0] = L.OWNER_ME
    wire_army[5, 0, 0, 3, 0] = 7
    actions[5, 0, 0] = [L.KIND_MOVE, 3, 0, 0, 0]
    wire_owner[6, 0, 0, 2, 0] = L.OWNER_ME
    wire_army[6, 0, 0, 2, 0] = 6
    actions[6, 0, 0] = [L.KIND_MOVE, 2, 0, 0, 0]
    opponent_army = np.zeros((turns, lanes, 2), dtype=np.int32)
    opponent_army[8:, 0, 0] = 5
    arrays = {
        "wire_type": wire_type,
        "wire_owner": wire_owner,
        "wire_army": wire_army,
        "wire_turn": np.broadcast_to(
            np.arange(turns, dtype=np.uint16)[:, None, None],
            (turns, lanes, 2),
        ).copy(),
        "wire_opp_land": np.zeros((turns, lanes, 2), dtype=np.uint16),
        "wire_opp_army": opponent_army,
        "actions": actions,
        "episode_sequence": np.zeros((turns, lanes), dtype=np.uint32),
        "episode_step": np.arange(turns, dtype=np.uint16)[:, None],
        "truncated": np.zeros((turns, lanes), dtype=np.uint8),
    }
    return arrays, np.asarray([[height, width]], dtype=np.uint8)


def _slice(arrays: dict[str, np.ndarray], start: int, stop: int):
    return {name: value[start:stop] for name, value in arrays.items()}


def test_public_tags_have_exact_streaming_shard_boundary_parity():
    arrays, dimensions = _public_fixture()
    uninterrupted, _ = L.label_public_chunk(arrays, dimensions)
    boundary = 6
    next_public = {
        name: arrays[name][boundary]
        for name in ("wire_type", "wire_owner", "wire_army", "episode_sequence")
    }
    left, carry = L.label_public_chunk(
        _slice(arrays, 0, boundary), dimensions, next_public=next_public
    )
    right, _ = L.label_public_chunk(
        _slice(arrays, boundary, len(arrays["actions"])),
        dimensions,
        carry=carry,
    )
    for name in L.PUBLIC_LABEL_DTYPES:
        assert np.array_equal(
            uninterrupted[name], np.concatenate((left[name], right[name]))
        ), name
    assert uninterrupted["first_contact"][:, 0, 0].tolist() == [
        0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0
    ]
    assert uninterrupted["recontact"][7, 0, 0] == 1
    assert uninterrupted["territory_contact"][:, 0, 0].tolist() == [
        0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0
    ]
    actionable = np.any(
        (arrays["wire_owner"] == L.OWNER_OPP)
        & (arrays["wire_army"] >= L.ACTIONABLE_CONTACT_MIN_ARMY),
        axis=(-2, -1),
    )
    threat_present = (
        uninterrupted["security_min_visible_threat_distance"]
        != L.DISTANCE_UNREACHABLE
    )
    assert np.array_equal(actionable, threat_present)
    assert uninterrupted["conversion_same_stack_length"][6, 0, 0] == 2
    assert uninterrupted["security_opponent_banking_signal"][8, 0, 0] == 1


def test_public_continuation_without_carry_fails_closed():
    arrays, dimensions = _public_fixture()
    with pytest.raises(L.LabelContractError, match="step zero"):
        L.label_public_chunk(_slice(arrays, 3, 5), dimensions)


def test_public_sequence_change_requires_step_zero_and_resets_carry():
    arrays, dimensions = _public_fixture()
    _, carry = L.label_public_chunk(_slice(arrays, 0, 3), dimensions)

    invalid = {
        name: np.array(value, copy=True)
        for name, value in _slice(arrays, 3, 5).items()
    }
    invalid["episode_sequence"].fill(1)
    with pytest.raises(L.LabelContractError, match="sequence change"):
        L.label_public_chunk(invalid, dimensions, carry=carry)

    valid = {
        name: np.array(value, copy=True)
        for name, value in _slice(arrays, 0, 2).items()
    }
    valid["episode_sequence"].fill(1)
    labels, _ = L.label_public_chunk(valid, dimensions, carry=carry)
    assert labels["recontact"][0, 0, 0] == 0
    assert labels["conversion_same_stack_length"][0, 0, 0] == 0

    contact_reset = {
        name: np.array(value, copy=True)
        for name, value in _slice(arrays, 2, 3).items()
    }
    contact_reset["episode_sequence"].fill(2)
    contact_reset["episode_step"].fill(0)
    contact_reset["wire_turn"].fill(0)
    reset_labels, _ = L.label_public_chunk(
        contact_reset, dimensions, carry=carry
    )
    assert reset_labels["territory_contact"][0, 0, 0] == 1
    assert reset_labels["first_contact"][0, 0, 0] == 1
    assert reset_labels["recontact"][0, 0, 0] == 0


def test_public_carry_archive_roundtrip_is_exact_typed_and_detached():
    carry = L.PublicTagCarry.empty(2, 5, 4)
    carry.initialized[:] = True
    carry.episode_sequence[:] = [7, 11]
    carry.contact_seen[0, 1] = True
    carry.first_seen_turn[1, 0, 3, 2] = 19
    carry.previous_direction[0, 0] = 3
    carry.scoreboard_count[1, 1] = L.BANKING_WINDOW
    encoded = L.public_carry_arrays(carry)
    assert set(encoded) == {
        f"{L.PUBLIC_CARRY_PREFIX}{name}" for name in L.PUBLIC_CARRY_DTYPES
    }
    original_first_seen = carry.first_seen_turn.copy()
    restored = L.public_carry_from_arrays(
        {**encoded, "unrelated_archive_member": np.asarray([1], dtype=np.uint8)}
    )
    for name, dtype in L.PUBLIC_CARRY_DTYPES.items():
        assert getattr(restored, name).dtype == dtype
        assert np.array_equal(getattr(restored, name), getattr(carry, name)), name
    encoded[f"{L.PUBLIC_CARRY_PREFIX}first_seen_turn"][1, 0, 3, 2] = 99
    assert restored.first_seen_turn[1, 0, 3, 2] == 19
    restored.first_seen_turn[0, 0, 0, 0] = 55
    assert np.array_equal(carry.first_seen_turn, original_first_seen)

    malformed = L.public_carry_arrays(carry)
    malformed[f"{L.PUBLIC_CARRY_PREFIX}scoreboard_cursor"] = malformed[
        f"{L.PUBLIC_CARRY_PREFIX}scoreboard_cursor"
    ].astype(np.int16)
    with pytest.raises(L.LabelContractError, match="scoreboard_cursor must use"):
        L.public_carry_from_arrays(malformed)
    unknown = L.public_carry_arrays(carry)
    unknown[f"{L.PUBLIC_CARRY_PREFIX}unknown"] = np.zeros((1,), dtype=np.uint8)
    with pytest.raises(L.LabelContractError, match="members mismatch"):
        L.public_carry_from_arrays(unknown)


def test_v2_label_schema_manifest_is_json_native_and_fail_closed():
    manifest = L.label_schema_manifest()
    encoded = json.dumps(
        manifest, allow_nan=False, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    ).encode("ascii")
    assert encoded == json.dumps(
        L.label_schema_manifest(),
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    assert manifest["schema_profile"] == L.SCHEMA_PROFILE
    assert manifest["component_only"] is True
    assert manifest["production_admissible_by_itself"] is False
    assert manifest["capture_max_future_transitions"] == 31
    assert manifest["version"] == 2
    assert manifest["contact"] == {
        "actionable_min_army": 2,
        "actionable_requires_opponent_ownership": True,
        "actionable_requires_public_visibility": True,
        "territory_contact_preserves_label_abi_v1_signal": True,
    }
    assert manifest["requirements"]["recoverability_complete_suffix_required"] is True
    assert manifest["public_labels"]["first_contact"] == "|u1"
    assert manifest["public_labels"]["territory_contact"] == "|u1"
    assert manifest["privileged_labels"]["latest_recoverable_tick"] == "<u2"
    assert [item["name"] for item in manifest["public_carry"]["fields"]] == [
        field.name for field in fields(L.PublicTagCarry)
    ]


def test_route_truth_uses_terrain_attrition_and_deathtouch_rules():
    turns, lanes, height, width = 2, 1, 5, 5
    armies = np.zeros((turns, lanes, height, width), dtype=np.int32)
    ownership = np.zeros((turns, lanes, 2, height, width), dtype=bool)
    armies[:, 0, 2, 2] = 5
    ownership[:, 0, 0, 2, 2] = True
    armies[:, 0, 2, 1] = 10
    ownership[:, 0, 0, 2, 1] = True
    armies[:, 0, 0, 4] = 3
    ownership[:, 0, 1, 0, 4] = True
    armies[:, 0, 2, 4] = 12
    ownership[:, 0, 1, 2, 4] = True
    labels = L.route_truth_labels(
        armies,
        ownership,
        np.zeros((lanes, height, width), dtype=bool),
        np.asarray([[[2, 2], [0, 4]]], dtype=np.int16),
        np.asarray([[height, width]], dtype=np.int16),
        np.asarray([[100], [800]], dtype=np.int32),
    )
    assert labels["terrain_aware_hostile_arrival"][:, 0, 0].tolist() == [2, 2]
    # Before turn 800: two edge losses plus the five-army general.  At
    # deathtouch the final garrison is irrelevant but both edge losses remain.
    assert labels["attack_mass_after_attrition"][:, 0, 0].tolist() == [5, 10]
    assert labels["friendly_first_arrival_mass"][:, 0, 0].tolist() == [9, 9]


def test_capture_horizons_distinguish_negative_from_missing_future():
    sequence = np.zeros((3, 1), dtype=np.uint32)
    winner = np.full((3, 1), -1, dtype=np.int8)
    boundary = np.zeros((3, 1), dtype=bool)
    future = {
        "episode_sequence": np.zeros((3, 1), dtype=np.uint32),
        "winner": np.asarray([[-1], [1], [-1]], dtype=np.int8),
        "terminated": np.asarray([[0], [1], [0]], dtype=bool),
        "truncated": np.zeros((3, 1), dtype=bool),
    }
    labels = L.capture_horizon_labels(
        sequence, winner, boundary, boundary, future=future
    )
    assert labels["capture_within_4"][:, 0, 0].tolist() == [0, 1, 1]
    assert labels["capture_within_4_valid"][:, 0, 0].tolist() == [1, 1, 1]

    missing = L.capture_horizon_labels(sequence, winner, boundary, boundary)
    assert not np.any(missing["capture_within_4_valid"])
    assert not np.any(missing["capture_within_4"])


def test_recoverability_requires_named_oracle_and_valid_certificates():
    sequence = np.zeros((4, 1), dtype=np.uint32)
    state_time = np.arange(4, dtype=np.uint16)[:, None]
    recoverable = np.zeros((4, 1, 2), dtype=bool)
    recoverable[1, 0, 0] = True
    recoverable[2, 0, 0] = True
    valid = np.ones_like(recoverable)
    boundary = np.zeros_like(sequence, dtype=bool)
    boundary[-1] = True
    with pytest.raises(L.LabelContractError, match="oracle_id"):
        L.recoverability_labels(
            sequence, state_time, recoverable, valid, boundary, oracle_id=""
        )
    labels = L.recoverability_labels(
        sequence,
        state_time,
        recoverable,
        valid,
        boundary,
        oracle_id=f"lg45-bounded-counterfactual-v1:{'a' * 64}",
    )
    assert labels["latest_recoverable_tick"][:, 0, 0].tolist() == [
        2, 2, 2, int(L.RECOVERABLE_UNKNOWN)
    ]
    assert np.all(labels["latest_recoverable_tick_valid"])


def test_recoverability_rejects_incomplete_or_invalid_suffixes():
    sequence = np.zeros((4, 1), dtype=np.uint32)
    state_time = np.arange(4, dtype=np.uint16)[:, None]
    recoverable = np.zeros((4, 1, 2), dtype=bool)
    recoverable[2, 0, 0] = True
    valid = np.ones_like(recoverable)
    no_boundary = np.zeros_like(sequence, dtype=bool)
    incomplete = L.recoverability_labels(
        sequence,
        state_time,
        recoverable,
        valid,
        no_boundary,
        oracle_id=f"lg45-bounded-counterfactual-v1:{'a' * 64}",
    )
    assert not np.any(incomplete["latest_recoverable_tick_valid"])
    assert np.all(incomplete["latest_recoverable_tick"] == L.RECOVERABLE_UNKNOWN)

    boundary = no_boundary.copy()
    boundary[-1] = True
    valid[2, 0, 0] = False
    missing_suffix = L.recoverability_labels(
        sequence,
        state_time,
        recoverable,
        valid,
        boundary,
        oracle_id=f"lg45-bounded-counterfactual-v1:{'a' * 64}",
    )
    assert missing_suffix["latest_recoverable_tick_valid"][:, 0, 0].tolist() == [
        0,
        0,
        0,
        1,
    ]
    assert np.all(
        missing_suffix["latest_recoverable_tick"][:3, 0, 0]
        == L.RECOVERABLE_UNKNOWN
    )
