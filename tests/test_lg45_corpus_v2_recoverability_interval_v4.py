"""CPU-only semantic and tamper tests for the recoverability interval-v4 core."""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_recoverability_interval_v4 as I4


def _h(label: str) -> str:
    return CF.sha256_bytes(CF.canonical_json({"identity": label}))


def _id(label: str) -> str:
    return f"{label}:{_h(label)}"


def _entry(
    ordinal: int,
    *,
    lower_raw: bool = False,
    lower_valid: bool = True,
    upper_raw: bool = True,
    upper_valid: bool = True,
    witness_verified: bool = True,
    overapprox_verified: bool = True,
    horizon: int = 32,
) -> I4.ProofJournalEntry:
    transition = ordinal // 2
    seat = ordinal % 2
    public = _h(f"history-{ordinal}")
    witness = _h(f"witness-{ordinal}")
    actual = _h(f"actual-{ordinal}")
    overapprox = _h(f"overapprox-{ordinal}")
    contract = _h("provider-contract")
    w_i = I4.InclusionProofIdentity(
        relation="witness-subset-actual",
        public_history_sha256=public,
        subset_commitment_sha256=witness,
        superset_commitment_sha256=actual,
        actual_information_sha256=actual,
        provider_contract_sha256=contract,
        verifier_id=_id("proof-verifier-v4"),
        proof_payload_sha256=_h(f"proof-w-i-{ordinal}"),
        verified=witness_verified,
    )
    i_o = I4.InclusionProofIdentity(
        relation="actual-subset-overapprox",
        public_history_sha256=public,
        subset_commitment_sha256=actual,
        superset_commitment_sha256=overapprox,
        actual_information_sha256=actual,
        provider_contract_sha256=contract,
        verifier_id=_id("proof-verifier-v4"),
        proof_payload_sha256=_h(f"proof-i-o-{ordinal}"),
        verified=overapprox_verified,
    )
    lower = I4.SearchIdentity.normalized(
        bound="lower",
        public_history_sha256=public,
        catalog_sha256=overapprox,
        inclusion_sha256=i_o.inclusion_sha256,
        oracle_id=_id("bounded-oracle-v4"),
        defender_seat=seat,
        horizon=horizon,
        transition_budget=100,
        transitions=17,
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
        horizon=horizon,
        transition_budget=100,
        transitions=11,
        raw_recoverable=upper_raw,
        search_valid=upper_valid,
    )
    return I4.ProofJournalEntry(
        point_ordinal=ordinal,
        episode_id_sha256=_h("episode"),
        transition_index=transition,
        episode_step=transition,
        state_time=10 + transition,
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


def _manifest(**values):
    return {
        **values,
        "manifest_sha256": CF.sha256_bytes(CF.canonical_json(values)),
    }


def test_failure_normalization_is_sound_and_bad_manual_normalization_is_rejected():
    entry = _entry(
        0,
        lower_raw=True,
        lower_valid=False,
        upper_raw=False,
        upper_valid=False,
    )
    assert not entry.lower_recoverable
    assert entry.upper_recoverable
    assert entry.integrity_valid
    assert not entry.exact_binary_valid

    descriptor = entry.lower_search.descriptor()
    descriptor["normalized_recoverable"] = True
    with pytest.raises(I4.RecoverabilityIntervalV4Error, match="normalize to 0"):
        I4.SearchIdentity.from_dict(descriptor)


def test_canonical_journal_roundtrip_and_nested_tamper_detection():
    journal = I4.ProofJournal((_entry(0), _entry(1)))
    encoded = journal.to_dict()
    replayed = I4.ProofJournal.from_dict(encoded)
    assert replayed.journal_sha256 == journal.journal_sha256
    assert [item.entry_sha256 for item in replayed.entries] == [
        item.entry_sha256 for item in journal.entries
    ]

    tampered = copy.deepcopy(encoded)
    tampered["entries"][0]["lower_search"]["transitions"] += 1
    with pytest.raises(I4.RecoverabilityIntervalV4Error, match="digest mismatch"):
        I4.ProofJournal.from_dict(tampered)

    swapped = copy.deepcopy(encoded)
    swapped["entries"].reverse()
    with pytest.raises(I4.RecoverabilityIntervalV4Error, match="ordinals"):
        I4.ProofJournal.from_dict(swapped)


def test_search_endpoints_and_entire_journal_require_one_uniform_horizon():
    entry = _entry(0)
    mismatched_upper = replace(entry.upper_search, horizon=16)
    with pytest.raises(I4.RecoverabilityIntervalV4Error, match="different horizons"):
        replace(entry, upper_search=mismatched_upper)

    with pytest.raises(I4.RecoverabilityIntervalV4Error, match="uniform search horizon"):
        I4.ProofJournal((_entry(0, horizon=32), _entry(1, horizon=16)))


def test_suffix_intervals_use_bottom_minus_one_and_exact_only_on_collapse():
    offsets = np.asarray([0, 3, 5], dtype=np.uint32)
    times = np.asarray([10, 11, 12, 4, 5], dtype=np.uint16)
    lower = np.asarray(
        [[0, 0], [1, 0], [0, 0], [0, 1], [0, 0]], dtype=np.uint8
    )
    upper = np.asarray(
        [[1, 0], [1, 0], [1, 0], [0, 1], [0, 0]], dtype=np.uint8
    )
    integrity = np.ones((5, 2), dtype=np.uint8)
    integrity[3, 0] = 0
    result = I4.suffix_intervals(
        episode_offsets=offsets,
        state_time=times,
        lower_recoverable=lower,
        upper_recoverable=upper,
        interval_integrity_valid=integrity,
    )
    assert result["latest_recoverable_tick_lower"][:3, 0].tolist() == [11, 11, -1]
    assert result["latest_recoverable_tick_upper"][:3, 0].tolist() == [12, 12, 12]
    assert result["latest_recoverable_tick_exact_valid"][:3, 0].tolist() == [0, 0, 0]
    assert result["latest_recoverable_tick_exact"][:3, 0].tolist() == [-1, -1, -1]
    # An all-negative, fully proven suffix collapses exactly to bottom.
    assert result["latest_recoverable_tick_lower"][:3, 1].tolist() == [-1, -1, -1]
    assert result["latest_recoverable_tick_upper"][:3, 1].tolist() == [-1, -1, -1]
    assert result["latest_recoverable_tick_exact_valid"][:3, 1].tolist() == [1, 1, 1]
    assert result["latest_recoverable_tick_exact"][:3, 1].tolist() == [-1, -1, -1]
    # A failed proof invalidates that prefix, but later complete suffixes remain usable.
    assert result["recoverability_suffix_integrity_valid"][3:, 0].tolist() == [0, 1]


def test_interval_ordinal_nll_matches_scalar_cross_entropy_on_collapse():
    logits = np.asarray(
        [[0.2, 1.1, -0.4, 0.7], [-2.0, 0.0, 0.5, 1.0]], dtype=np.float64
    )
    collapsed = I4.interval_ordinal_nll(
        logits,
        np.asarray([0, -1], dtype=np.int16),
        np.asarray([0, -1], dtype=np.int16),
        reduction="none",
    )
    shifted = logits - logits.max(axis=1, keepdims=True)
    scalar_ce = np.log(np.exp(shifted).sum(axis=1)) - shifted[[0, 1], [1, 0]]
    np.testing.assert_allclose(collapsed, scalar_ce, rtol=0.0, atol=1e-12)

    interval = I4.interval_ordinal_nll(
        logits[:1],
        np.asarray([-1], dtype=np.int16),
        np.asarray([1], dtype=np.int16),
        reduction="none",
    )
    probabilities = np.exp(shifted[0]) / np.exp(shifted[0]).sum()
    np.testing.assert_allclose(interval[0], -np.log(probabilities[:3].sum()), atol=1e-12)
    assert I4.interval_ordinal_nll(
        logits,
        np.asarray([np.iinfo(np.int64).min, -1], dtype=np.int64),
        np.asarray([np.iinfo(np.int64).max, -1], dtype=np.int64),
        valid=np.asarray([0, 1], dtype=np.uint8),
    ) == pytest.approx(scalar_ce[1])
    with pytest.raises(I4.RecoverabilityIntervalV4Error, match="class axis"):
        I4.interval_ordinal_nll(
            logits[:1],
            np.asarray([-1], dtype=np.int64),
            np.asarray([np.iinfo(np.int64).max], dtype=np.int64),
        )


def test_contract_freezes_formal_interval_suffix_loss_and_actor_exclusion():
    oracle = _manifest(format="test-oracle", version=4)
    verifier = _manifest(format="test-verifier", version=4)
    provider = _manifest(
        format="test-provider",
        version=4,
        actual_information_subset_of_overapprox=True,
        canonical_public_history_identity=True,
        canonical_set_commitments=True,
        catalogs_derived_from_public_history_only=True,
        returns_envelope_for_every_public_state=True,
        witness_subset_of_actual_information=True,
    )
    contract = I4.build_interval_contract(
        oracle_manifest=oracle,
        provider_manifest=provider,
        verifier_manifest=verifier,
    )
    assert contract["version"] == 4
    assert contract["fail_normalization"] == {"lower": 0, "upper": 1}
    assert contract["ordinal_bottom"] == -1
    assert "W subset I subset O" in contract["interval_semantics"]
    assert "summed softmax mass" in contract["loss"]

    broken = _manifest(**{
        name: value
        for name, value in provider.items()
        if name != "manifest_sha256"
    } | {"witness_subset_of_actual_information": False})
    with pytest.raises(I4.RecoverabilityIntervalV4Error, match="total-inclusion"):
        I4.build_interval_contract(
            oracle_manifest=oracle,
            provider_manifest=broken,
            verifier_manifest=verifier,
        )
