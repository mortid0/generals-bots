"""CPU-only sidecar, public-history, profile, and admission tests for v4."""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_episode_schema as V3
from training.lg45 import corpus_v2_recoverability_admission_v4 as A4
from training.lg45 import corpus_v2_recoverability_interval_v4 as I4
from training.lg45 import corpus_v2_recoverability_profile_v4 as P4
from training.lg45 import corpus_v2_recoverability_schema_v4 as S4
from training.lg45 import history as H
from tests.test_lg45_corpus_v2_episode_publisher import _raw_pair


def _h(label: str) -> str:
    return CF.sha256_bytes(CF.canonical_json({"identity": label}))


def _id(label: str) -> str:
    return f"{label}:{_h(label)}"


def _v3_pair(*, production: bool):
    _, _, pair, _, _ = _raw_pair()
    public = {name: np.asarray(value).copy() for name, value in pair.public.items()}
    privileged = {
        name: np.asarray(value).copy() for name, value in pair.privileged.items()
    }
    if production:
        privileged["latest_recoverable_tick"] = np.zeros((3, 2), dtype=np.uint16)
        privileged["latest_recoverable_tick_valid"] = np.ones(
            (3, 2), dtype=np.uint8
        )
        public_metadata = CF.decode_metadata(public["metadata_json"])
        public_metadata["production_admissible"] = True
        public_metadata["coverage"]["recoverability_valid"] = 6
        public["metadata_json"] = CF.metadata_array(public_metadata)
        privileged_metadata = CF.decode_metadata(privileged["metadata_json"])
        privileged_metadata["production_admissible"] = True
        privileged_metadata["counterfactual_oracle_id"] = _id(
            "test-v3-recoverability-oracle"
        )
        privileged_metadata["counterfactual_semantics"] = (
            "test manifest-bound complete recoverability certificates"
        )
        privileged["metadata_json"] = CF.metadata_array(privileged_metadata)
    return public, privileged


def _binding(*, production: bool = True) -> S4.BaseEpisodeBinding:
    public, privileged = _v3_pair(production=production)
    return S4.bind_v3_pair(public, privileged)


def _entry(
    binding: S4.BaseEpisodeBinding,
    ordinal: int,
    *,
    lower_raw: bool,
    lower_valid: bool,
    upper_raw: bool,
    upper_valid: bool,
    verified: bool,
) -> I4.ProofJournalEntry:
    transition, seat = divmod(ordinal, 2)
    public = bytes(binding.public_history_sha256[transition, seat]).hex()
    witness = _h(f"witness-{ordinal}")
    actual = _h(f"actual-{ordinal}")
    overapprox = _h(f"overapprox-{ordinal}")
    contract = _h("interval-contract")
    w_i = I4.InclusionProofIdentity(
        relation="witness-subset-actual",
        public_history_sha256=public,
        subset_commitment_sha256=witness,
        superset_commitment_sha256=actual,
        actual_information_sha256=actual,
        provider_contract_sha256=contract,
        verifier_id=_id("inclusion-verifier-v4"),
        proof_payload_sha256=_h(f"w-i-proof-{ordinal}"),
        verified=verified,
    )
    i_o = I4.InclusionProofIdentity(
        relation="actual-subset-overapprox",
        public_history_sha256=public,
        subset_commitment_sha256=actual,
        superset_commitment_sha256=overapprox,
        actual_information_sha256=actual,
        provider_contract_sha256=contract,
        verifier_id=_id("inclusion-verifier-v4"),
        proof_payload_sha256=_h(f"i-o-proof-{ordinal}"),
        verified=verified,
    )
    lower = I4.SearchIdentity.normalized(
        bound="lower",
        public_history_sha256=public,
        catalog_sha256=overapprox,
        inclusion_sha256=i_o.inclusion_sha256,
        oracle_id=_id("bounded-oracle-v4"),
        defender_seat=seat,
        horizon=32,
        transition_budget=1000,
        transitions=31,
        raw_recoverable=lower_raw,
        search_valid=lower_valid,
    )
    upper = I4.SearchIdentity.normalized(
        bound="upper",
        public_history_sha256=public,
        catalog_sha256=witness,
        inclusion_sha256=w_i.inclusion_sha256,
        oracle_id=_id("bounded-oracle-v4"),
        defender_seat=seat,
        horizon=32,
        transition_budget=1000,
        transitions=29,
        raw_recoverable=upper_raw,
        search_valid=upper_valid,
    )
    return I4.ProofJournalEntry(
        point_ordinal=ordinal,
        episode_id_sha256=bytes(binding.episode_ids[0]).hex(),
        transition_index=transition,
        episode_step=transition,
        state_time=int(binding.state_time[transition]),
        defender_seat=seat,
        public_history_sha256=public,
        witness_catalog_sha256=witness,
        actual_information_sha256=actual,
        overapprox_catalog_sha256=overapprox,
        witness_subset_actual=w_i,
        actual_subset_overapprox=i_o,
        lower_search=lower,
        upper_search=upper,
    )


def _journal(
    binding: S4.BaseEpisodeBinding,
    *,
    search_valid: bool = True,
    unverified_ordinal: int | None = None,
) -> I4.ProofJournal:
    entries = []
    for ordinal in range(2 * binding.transition_count):
        # Valid-search fixtures collapse to exact bottom.  Failed searches
        # normalize to the maximally uninformative [False, True] interval.
        entries.append(
            _entry(
                binding,
                ordinal,
                lower_raw=False,
                lower_valid=search_valid,
                upper_raw=False if search_valid else True,
                upper_valid=search_valid,
                verified=ordinal != unverified_ordinal,
            )
        )
    return I4.ProofJournal(tuple(entries))


def _thresholds(**changes) -> A4.UtilityThresholds:
    values = {
        "min_actor_turns": 6,
        "min_episode_count": 1,
        "min_lower_search_valid_fraction": 1.0,
        "min_upper_search_valid_fraction": 1.0,
        "min_suffix_exact_fraction": 1.0,
        "max_mean_suffix_width": 0.0,
        "max_p95_suffix_width": 0,
    }
    values.update(changes)
    return A4.UtilityThresholds(**values)


def test_sidecar_replays_every_proof_and_v3_schema_remains_immutable():
    binding = _binding()
    journal = _journal(binding)
    sidecar = S4.build_sidecar(binding, journal)
    evidence = S4.validate_sidecar(
        sidecar, binding=binding, journal=journal, require_integrity=True
    )
    assert evidence["point_count"] == 6
    assert evidence["integrity_valid_points"] == 6
    assert evidence["base_production_admissible"] is True
    assert sidecar["latest_recoverable_tick_lower"].tolist() == [[-1, -1]] * 3
    assert sidecar["latest_recoverable_tick_upper"].tolist() == [[-1, -1]] * 3
    assert sidecar["latest_recoverable_tick_exact_valid"].tolist() == [[1, 1]] * 3
    assert sidecar["latest_recoverable_tick_exact"].tolist() == [[-1, -1]] * 3
    assert V3.VERSION == 3
    assert "recoverable_lower" not in V3.PUBLIC_REQUIRED
    assert "recoverable_lower" not in V3.PRIVILEGED_REQUIRED


def test_sidecar_array_metadata_and_external_journal_tampering_fail():
    binding = _binding()
    journal = _journal(binding)
    sidecar = S4.build_sidecar(binding, journal)

    changed = {name: np.asarray(value).copy() for name, value in sidecar.items()}
    changed["recoverable_lower"][0, 0] = 1
    with pytest.raises(S4.RecoverabilitySchemaV4Error, match="proof replay"):
        S4.validate_sidecar(
            changed, binding=binding, journal=journal, require_integrity=False
        )

    changed = {name: np.asarray(value).copy() for name, value in sidecar.items()}
    metadata = CF.decode_metadata(changed["metadata_json"])
    metadata["base_pair_sha256"] = _h("another-pair")
    changed["metadata_json"] = CF.metadata_array(metadata)
    with pytest.raises(S4.RecoverabilitySchemaV4Error, match="metadata binding"):
        S4.validate_sidecar(
            changed, binding=binding, journal=journal, require_integrity=False
        )

    encoded = journal.to_dict()
    tampered = copy.deepcopy(encoded)
    tampered["entries"][0]["actual_subset_overapprox"]["proof_payload_sha256"] = _h("tampered")
    with pytest.raises(
        I4.RecoverabilityIntervalV4Error,
        match="bound to R\\(O\\)|digest mismatch",
    ):
        I4.ProofJournal.from_dict(tampered)


def test_public_history_hash_excludes_opponent_actions_and_privileged_extras():
    transitions, height, width = 2, 2, 2
    public = {
        "wire_type": np.zeros((transitions, 2, height, width), dtype=np.uint8),
        "wire_owner": np.zeros((transitions, 2, height, width), dtype=np.uint8),
        "wire_army": np.arange(16, dtype=np.int32).reshape(transitions, 2, height, width),
        "wire_turn": np.asarray([[0, 0], [1, 1]], dtype=np.uint16),
        "wire_my_land": np.ones((transitions, 2), dtype=np.uint16),
        "wire_my_army": np.full((transitions, 2), 3, dtype=np.int32),
        "wire_opp_land": np.ones((transitions, 2), dtype=np.uint16),
        "wire_opp_army": np.full((transitions, 2), 2, dtype=np.int32),
        "actions": np.zeros((transitions, 2, 5), dtype=np.int16),
        "state_armies": np.full((transitions, height, width), 999, dtype=np.int32),
        "terminated": np.asarray([0, 1], dtype=np.uint8),
        "truncated": np.zeros((transitions,), dtype=np.uint8),
        "winner": np.asarray([-1, 0], dtype=np.int8),
        "terminal_result": np.asarray([[-2, -2], [1, -1]], dtype=np.int8),
        "generation_provenance_id": np.ones((transitions,), dtype=np.uint8),
    }
    offsets = np.asarray([0, 2], dtype=np.uint32)
    ids = np.frombuffer(bytes.fromhex(_h("history-episode")), dtype=np.uint8).reshape(1, 32)
    baseline = S4.public_history_hashes(public, episode_offsets=offsets, episode_ids=ids)
    provenance_changed = {
        name: np.asarray(value).copy() for name, value in public.items()
    }
    provenance_changed["terminated"][:] = 0
    provenance_changed["winner"][:] = -1
    provenance_changed["terminal_result"][:] = 1
    provenance_changed["generation_provenance_id"][:] = 2
    different_ids = np.frombuffer(
        bytes.fromhex(_h("different-episode-id")), dtype=np.uint8
    ).reshape(1, 32)
    provenance_replay = S4.public_history_hashes(
        provenance_changed,
        episode_offsets=offsets,
        episode_ids=different_ids,
    )
    assert np.array_equal(provenance_replay, baseline)
    changed = {name: np.asarray(value).copy() for name, value in public.items()}
    changed["actions"][0, 1, 0] = 2
    changed["state_armies"][:] = -123
    replay = S4.public_history_hashes(changed, episode_offsets=offsets, episode_ids=ids)
    assert np.array_equal(replay[:, 0], baseline[:, 0])
    assert np.array_equal(replay[0, 1], baseline[0, 1])
    assert not np.array_equal(replay[1, 1], baseline[1, 1])

    assert S4.ACTOR_INPUT_MEMBERS == tuple(H.LG45ActorInputs._fields)
    assert S4.ACTOR_INPUT_ABI_VERSION == H.HISTORY_ABI_VERSION
    S4.assert_actor_input_exclusion(S4.ACTOR_INPUT_MEMBERS)
    with pytest.raises(S4.RecoverabilitySchemaV4Error, match="frozen public-only"):
        S4.assert_actor_input_exclusion((*S4.ACTOR_INPUT_MEMBERS, "recoverable_lower"))


def test_terminal_done_mask_is_authoritative_and_v3_draws_fail_closed():
    # winner=-1 does not make a flagged truncation nonterminal.
    done = S4.validate_terminal_outcome_policy(
        np.asarray([0, 0], dtype=np.uint8),
        np.asarray([0, 1], dtype=np.uint8),
        np.asarray([-1, -1], dtype=np.int8),
    )
    assert done.tolist() == [False, True]
    # A mutual-deathtouch terminal draw is real completion, but immutable v3
    # cannot encode its terminal_result. Promotion therefore fails closed.
    with pytest.raises(S4.RecoverabilitySchemaV4Error, match="failing closed"):
        S4.validate_terminal_outcome_policy(
            np.asarray([1], dtype=np.uint8),
            np.asarray([0], dtype=np.uint8),
            np.asarray([-1], dtype=np.int8),
        )
    assert "winner-never-implies-done" in S4.schema_manifest()["terminal_outcome_policy"]
    public, privileged = _v3_pair(production=False)
    public["winner"][-1] = -1
    with pytest.raises(S4.RecoverabilitySchemaV4Error, match="failing closed"):
        S4.bind_v3_pair(public, privileged)


def test_binding_is_factory_sealed_and_copies_or_object_new_are_rejected():
    binding = _binding()
    journal = _journal(binding)
    sidecar = S4.build_sidecar(binding, journal)
    kwargs = {
        "pair_sha256": binding.pair_sha256,
        "public_payload_sha256": binding.public_payload_sha256,
        "privileged_payload_sha256": binding.privileged_payload_sha256,
        "episode_offsets": binding.episode_offsets,
        "episode_ids": binding.episode_ids,
        "state_time": binding.state_time,
        "public_history_sha256": binding.public_history_sha256,
        "base_production_admissible": binding.base_production_admissible,
        "base_schema_sha256": binding.base_schema_sha256,
    }
    with pytest.raises(S4.RecoverabilitySchemaV4Error, match="factory-only"):
        S4.BaseEpisodeBinding(**kwargs)

    copied = copy.copy(binding)
    with pytest.raises(S4.RecoverabilitySchemaV4Error, match="not sealed"):
        S4.build_sidecar(copied, journal)
    with pytest.raises(S4.RecoverabilitySchemaV4Error, match="not sealed"):
        S4.validate_sidecar(
            sidecar, binding=copied, journal=journal, require_integrity=False
        )
    with pytest.raises(S4.RecoverabilitySchemaV4Error, match="not sealed"):
        P4.profile_sidecar(sidecar, binding=copied, journal=journal)

    forged = object.__new__(S4.BaseEpisodeBinding)
    for name, value in kwargs.items():
        object.__setattr__(forged, name, value)
    with pytest.raises(S4.RecoverabilitySchemaV4Error, match="not sealed"):
        S4.build_sidecar(forged, journal)


def test_profile_roundtrip_and_integrity_utility_admission_are_independent():
    binding = _binding()
    exact_journal = _journal(binding)
    exact_sidecar = S4.build_sidecar(binding, exact_journal)
    exact_profile = P4.profile_sidecar(
        exact_sidecar, binding=binding, journal=exact_journal
    )
    assert P4.RecoverabilityProfile.from_dict(exact_profile.to_dict()) == exact_profile
    admitted = A4.evaluate_admission(exact_profile, thresholds=_thresholds())
    assert admitted.integrity_passed
    assert admitted.utility_passed
    assert admitted.production_admitted

    nonproduction_binding = _binding(production=False)
    nonproduction_journal = _journal(nonproduction_binding)
    nonproduction_profile = P4.profile_sidecar(
        S4.build_sidecar(nonproduction_binding, nonproduction_journal),
        binding=nonproduction_binding,
        journal=nonproduction_journal,
    )
    not_composed = A4.evaluate_admission(
        nonproduction_profile, thresholds=_thresholds()
    )
    assert not not_composed.integrity_passed
    assert not not_composed.production_admitted
    assert any("composition fails" in reason for reason in not_composed.integrity_reasons)

    policy_missing = A4.evaluate_admission(
        replace(exact_profile, terminal_outcome_policy_bound=False),
        thresholds=_thresholds(),
    )
    assert not policy_missing.integrity_passed
    assert policy_missing.utility_passed
    assert any("done-mask" in reason for reason in policy_missing.integrity_reasons)

    # Search exhaustion is normalized soundly, so integrity passes while
    # utility rejects its low search validity and wide suffixes.
    exhausted_journal = _journal(binding, search_valid=False)
    exhausted_profile = P4.profile_sidecar(
        S4.build_sidecar(binding, exhausted_journal),
        binding=binding,
        journal=exhausted_journal,
    )
    exhausted = A4.evaluate_admission(exhausted_profile, thresholds=_thresholds())
    assert exhausted.integrity_passed
    assert not exhausted.utility_passed
    assert not exhausted.production_admitted
    assert any("lower-search" in reason for reason in exhausted.utility_reasons)

    # One unverified inclusion is an unconditional integrity failure.  The
    # remaining utility evidence can pass a separately explicit policy, but
    # production admission still cannot pass.
    unverified_journal = _journal(binding, unverified_ordinal=0)
    unverified_profile = P4.profile_sidecar(
        S4.build_sidecar(binding, unverified_journal),
        binding=binding,
        journal=unverified_journal,
    )
    permissive = _thresholds(
        min_suffix_exact_fraction=0.8,
        max_mean_suffix_width=0.0,
    )
    unverified = A4.evaluate_admission(unverified_profile, thresholds=permissive)
    assert not unverified.integrity_passed
    assert unverified.utility_passed
    assert not unverified.production_admitted
    assert any("W subset I" in reason for reason in unverified.integrity_reasons)
