"""CPU-only tests for the deliberately uninformative interval-v4 pilot."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_recoverability_interval_v4 as I4
from training.lg45 import corpus_v2_recoverability_pilot_v4 as P4
from training.lg45 import corpus_v2_recoverability_schema_v4 as S4
from tests.test_lg45_corpus_v2_episode_publisher import _raw_pair
from tests.test_lg45_corpus_v2_recoverability_schema_v4 import _v3_pair


def _consistent_pair(*, production: bool = False):
    if production:
        public, privileged = _v3_pair(production=True)
    else:
        _, _, pair, _, _ = _raw_pair()
        public = {
            name: np.asarray(value).copy() for name, value in pair.public.items()
        }
        privileged = {
            name: np.asarray(value).copy()
            for name, value in pair.privileged.items()
        }
    # The shared publisher fixture intentionally uses a simplified public
    # frame in which the unseen opposing general is marked as plain neutral.
    # Make those two cells genuinely hidden so the public frame is an exact
    # projection of the fixture's actual dynamic state.
    for transition in range(3):
        public["wire_type"][transition, 0, 4, 4] = L.TYPE_FOG
        public["wire_type"][transition, 1, 0, 0] = L.TYPE_FOG
    return public, privileged


def _rehash_bundle(bundle: dict) -> None:
    unsigned = {name: item for name, item in bundle.items() if name != "bundle_sha256"}
    bundle["bundle_sha256"] = CF.sha256_bytes(
        P4._BUNDLE_DOMAIN + CF.canonical_json(unsigned)
    )


def test_manifests_are_exact_self_hashed_and_build_the_v4_contract() -> None:
    manifests = P4.build_pilot_manifests()
    assert set(manifests) == {"oracle", "provider", "verifier"}
    for manifest in manifests.values():
        unsigned = {
            name: item for name, item in manifest.items() if name != "manifest_sha256"
        }
        assert manifest["manifest_sha256"] == CF.sha256_bytes(
            CF.canonical_json(unsigned)
        )
        assert manifest["pilot_uninformative"] is True
        assert manifest["production_admitted"] is False
        assert manifest["utility_claim"] is False
    provider = manifests["provider"]
    for obligation in (
        "actual_information_subset_of_overapprox",
        "canonical_public_history_identity",
        "canonical_set_commitments",
        "catalogs_derived_from_public_history_only",
        "returns_envelope_for_every_public_state",
        "witness_subset_of_actual_information",
    ):
        assert provider[obligation] is True
    contract = I4.build_interval_contract(
        oracle_manifest=manifests["oracle"],
        provider_manifest=provider,
        verifier_manifest=manifests["verifier"],
    )
    assert contract["fail_normalization"] == {"lower": 0, "upper": 1}


def test_writer_payload_is_verified_sound_and_exactly_uninformative() -> None:
    public, privileged = _consistent_pair()
    artifact = P4.build_pilot_writer_payload(
        public, privileged, horizon=32, transition_budget=3
    )
    bundle = artifact.proof_bundle
    journal = I4.ProofJournal.from_dict(bundle["proof_journal"])
    assert len(journal.entries) == 6
    assert [entry.point_ordinal for entry in journal.entries] == list(range(6))
    assert all(entry.integrity_valid for entry in journal.entries)
    assert all(not entry.exact_binary_valid for entry in journal.entries)
    assert all(not entry.lower_recoverable for entry in journal.entries)
    assert all(entry.upper_recoverable for entry in journal.entries)
    assert all(not entry.lower_search.search_valid for entry in journal.entries)
    assert all(not entry.upper_search.search_valid for entry in journal.entries)
    assert all(entry.lower_search.transitions == 3 for entry in journal.entries)
    assert all(entry.upper_search.transitions == 3 for entry in journal.entries)

    pilot = bundle["pilot_manifest"]
    assert pilot["search_interval"] == [0, 1]
    assert pilot["informative_interval_points"] == 0
    assert pilot["exact_binary_points"] == 0
    assert pilot["production_admitted"] is False
    assert pilot["utility_claim"] is False
    assert artifact.verification["interval"] == [0, 1]
    assert artifact.verification["production_admitted"] is False

    sidecar = artifact.sidecar
    assert np.array_equal(sidecar["recoverable_lower"], np.zeros((3, 2), np.uint8))
    assert np.array_equal(sidecar["recoverable_upper"], np.ones((3, 2), np.uint8))
    assert np.array_equal(
        sidecar["recoverable_lower_search_valid"], np.zeros((3, 2), np.uint8)
    )
    assert np.array_equal(
        sidecar["recoverable_upper_search_valid"], np.zeros((3, 2), np.uint8)
    )
    assert np.array_equal(
        sidecar["recoverability_interval_integrity_valid"],
        np.ones((3, 2), np.uint8),
    )
    assert np.array_equal(
        sidecar["latest_recoverable_tick_lower"],
        np.full((3, 2), I4.BOTTOM, np.int16),
    )
    assert np.array_equal(
        sidecar["latest_recoverable_tick_upper"], np.full((3, 2), 2, np.int16)
    )
    assert not np.any(sidecar["latest_recoverable_tick_exact_valid"])


def test_catalogs_are_public_only_and_actual_witness_is_separate() -> None:
    public, privileged = _consistent_pair()
    bundle = P4.build_pilot_bundle(public, privileged)
    binding = S4.bind_v3_pair(public, privileged)
    for payload in bundle["proof_payloads"]:
        witness = payload["witness_catalog"]
        actual = payload["actual_information_set"]
        overapprox = payload["overapprox_catalog"]
        actual_witness = payload["actual_state_witness"]
        assert witness["members"] == []
        assert witness["derivation"] == "public-history-only"
        assert overapprox["derivation"] == "public-current-frame-only"
        for catalog in (witness, actual, overapprox):
            encoded = CF.canonical_json(catalog)
            assert binding.privileged_payload_sha256.encode("ascii") not in encoded
            assert b"actual_state_sha256" not in encoded
        assert (
            actual_witness["base_privileged_payload_sha256"]
            == binding.privileged_payload_sha256
        )
        assert actual_witness["projection_verified"] is True
        assert payload["witness_subset_actual_proof"]["verified"] is True
        assert payload["actual_subset_overapprox_proof"]["verified"] is True


def test_bundle_round_trips_through_json_and_standard_sidecar_validation() -> None:
    public, privileged = _consistent_pair()
    bundle = P4.build_pilot_bundle(public, privileged, horizon=17, transition_budget=2)
    replay = json.loads(json.dumps(bundle, sort_keys=True))
    verification = P4.verify_pilot_bundle(public, privileged, replay)
    assert verification["bundle_sha256"] == bundle["bundle_sha256"]
    sidecar = P4.build_pilot_sidecar(public, privileged, replay)
    binding = S4.bind_v3_pair(public, privileged)
    journal = I4.ProofJournal.from_dict(replay["proof_journal"])
    evidence = S4.validate_sidecar(
        sidecar,
        binding=binding,
        journal=journal,
        require_integrity=True,
    )
    assert evidence["integrity_valid_points"] == 6
    assert evidence["proof_journal_sha256"] == journal.journal_sha256


def test_actual_state_projection_mismatch_fails_before_any_proof_bundle() -> None:
    public, privileged = _consistent_pair()
    privileged["state_armies"][0, 0, 0] = np.int32(6)
    with pytest.raises(P4.RecoverabilityPilotV4Error, match="army projection mismatch"):
        P4.build_pilot_bundle(public, privileged)

    public, privileged = _consistent_pair()
    public["wire_opp_army"][1, 0] = np.int32(6)
    with pytest.raises(P4.RecoverabilityPilotV4Error, match="scoreboard projection mismatch"):
        P4.build_pilot_bundle(public, privileged)


def test_tampered_manifest_proof_and_actual_binding_fail_closed() -> None:
    public, privileged = _consistent_pair()
    bundle = P4.build_pilot_bundle(public, privileged)

    bad_manifest = copy.deepcopy(bundle)
    bad_manifest["provider_manifest"]["production_admitted"] = True
    _rehash_bundle(bad_manifest)
    with pytest.raises(P4.RecoverabilityPilotV4Error, match="manifest digest mismatch"):
        P4.verify_pilot_bundle(public, privileged, bad_manifest)

    bad_proof = copy.deepcopy(bundle)
    bad_proof["proof_payloads"][0]["actual_state_witness"][
        "projection_verified"
    ] = False
    _rehash_bundle(bad_proof)
    with pytest.raises(
        P4.RecoverabilityPilotV4Error,
        match="deterministic public/actual proof replay",
    ):
        P4.verify_pilot_bundle(public, privileged, bad_proof)

    other_public, other_privileged = _consistent_pair()
    other_privileged["state_winner"][0] = np.int8(0)
    with pytest.raises(P4.RecoverabilityPilotV4Error):
        P4.verify_pilot_bundle(other_public, other_privileged, bundle)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"horizon": 0}, "horizon"),
        ({"horizon": True}, "horizon"),
        ({"transition_budget": 0}, "transition_budget"),
        ({"transition_budget": True}, "transition_budget"),
    ],
)
def test_invalid_search_contract_fails_before_build(kwargs: dict, message: str) -> None:
    public, privileged = _consistent_pair()
    with pytest.raises(P4.RecoverabilityPilotV4Error, match=message):
        P4.build_pilot_bundle(public, privileged, **kwargs)


def test_production_base_never_promotes_the_pilot() -> None:
    public, privileged = _consistent_pair(production=True)
    artifact = P4.build_pilot_writer_payload(public, privileged)
    sidecar_metadata = CF.decode_metadata(artifact.sidecar["metadata_json"])
    assert sidecar_metadata["base_production_admissible"] is True
    assert artifact.proof_bundle["pilot_manifest"]["production_admitted"] is False
    assert artifact.proof_bundle["pilot_manifest"]["utility_claim"] is False
    assert artifact.verification["production_admitted"] is False
    assert not np.any(artifact.sidecar["latest_recoverable_tick_exact_valid"])
