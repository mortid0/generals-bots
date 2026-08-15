"""Finite-game parity and monotonicity for sound recoverability intervals."""

from __future__ import annotations

import copy

import pytest

from tests.test_lg45_corpus_v2_bounded_oracle import (
    FixedPolicy,
    ToyState,
    VisibleSidePolicy,
    _id,
    _oracle,
    _scenario,
)
from tests.test_lg45_corpus_v2_exact_subset_oracle import _episode
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_bounded_oracle as B
from training.lg45 import corpus_v2_exact_subset_oracle as X
from training.lg45 import corpus_v2_recoverability_interval as I


def _record(name: str, scenario: B.HiddenScenario) -> I.ScenarioRecord:
    return I.ScenarioRecord(
        CF.sha256_bytes(CF.canonical_json({"scenario": name})), scenario
    )


def _catalog(records, kind: str) -> I.ScenarioCatalog:
    return I.ScenarioCatalog(tuple(records), kind)


def _game():
    scenario0 = _scenario(ToyState(0, 0, reveal_turn=99, lethal_turn=0))
    scenario1 = _scenario(ToyState(0, 1, reveal_turn=99, lethal_turn=0))
    record0 = _record("danger-0", scenario0)
    record1 = _record("danger-1", scenario1)
    defenders = (
        FixedPolicy(0, _id("block-left-v1", "3")),
        FixedPolicy(1, _id("block-right-v1", "4")),
    )
    hostile = (VisibleSidePolicy(_id("attack-visible-v1", "5")),)
    oracle = _oracle(
        B.PublicInformationSet((scenario0, scenario1)),
        horizon=1,
        defender_policies=defenders,
        hostile_policies=hostile,
    )
    return oracle, record0, record1


def _envelope(over, witnesses=()) -> I.InformationEnvelope:
    return I.InformationEnvelope(
        _catalog(over, "complete-overapprox"),
        _catalog(witnesses, "consistent-witness"),
    )


def test_exact_tiny_information_sets_collapse_to_binary_parity():
    oracle, record0, record1 = _game()
    for records, expected in (((record0,), True), ((record0, record1), False)):
        exact = B.PublicInformationSet(tuple(record.scenario for record in records))
        reference = oracle.search_information_set(exact, defender_seat=0)
        interval = I.solve_interval(
            oracle, _envelope(records, records), defender_seat=0
        )
        assert reference.valid and reference.recoverable is expected
        assert interval.binary_valid
        assert interval.binary_certificate() == (expected, True)


def test_exact_competition_singleton_interval_matches_authoritative_rules():
    episode, mountains = _episode()
    oracle = X.oracle_from_worker_spec(
        X.worker_spec(
            X.ExactSubsetConfig(horizon=2, max_transitions_per_certificate=64)
        ),
        mountains,
    )
    information = oracle.information_sets.information_set(episode, 0, 0, 0)
    assert information is not None and len(information.scenarios) == 1
    record = _record("exact-competition-singleton", information.scenarios[0])
    reference = oracle.search_information_set(information, defender_seat=0)
    interval = I.solve_interval(
        oracle, _envelope((record,), (record,)), defender_seat=0
    )
    assert interval.binary_certificate() == (
        reference.recoverable,
        reference.valid,
    )
    assert interval.lower_transitions == reference.transitions
    assert interval.upper_transitions == reference.transitions


def test_overapprox_negative_is_ambiguous_not_a_valid_binary_negative():
    oracle, record0, record1 = _game()
    # The actual singleton is robustly safe.  Adding a second public-consistent
    # adversarial completion defeats every fixed defender, so the conservative
    # lower bound is false but cannot be relabeled as actual unrecoverability.
    actual = oracle.search_information_set(
        B.PublicInformationSet((record0.scenario,)), defender_seat=0
    )
    interval = I.solve_interval(
        oracle, _envelope((record0, record1), (record0,)), defender_seat=0
    )
    assert actual == B.SearchResult(True, True, 1, _id("block-left-v1", "3"))
    assert interval.lower_valid and not interval.lower_recoverable
    assert interval.upper_valid and interval.upper_recoverable
    assert not interval.binary_valid
    assert interval.binary_certificate() == (False, False)


def test_scenario_monotonicity_for_lower_and_upper_bounds():
    oracle, record0, record1 = _game()
    lower_small = I.solve_interval(
        oracle, _envelope((record0,), ()), defender_seat=0
    )
    lower_large = I.solve_interval(
        oracle, _envelope((record0, record1), ()), defender_seat=0
    )
    assert lower_small.lower_recoverable
    assert not lower_large.lower_recoverable

    upper_small = I.solve_interval(
        oracle, _envelope((record0, record1), (record0,)), defender_seat=0
    )
    upper_large = I.solve_interval(
        oracle,
        _envelope((record0, record1), (record0, record1)),
        defender_seat=0,
    )
    assert upper_small.upper_recoverable
    assert not upper_large.upper_recoverable


def test_budget_exhaustion_and_empty_witnesses_fail_closed():
    _, record0, record1 = _game()
    defenders = (FixedPolicy(0, _id("only-defense-v1", "6")),)
    hostile = (VisibleSidePolicy(_id("attack-visible-v1", "7")),)
    oracle = _oracle(
        B.PublicInformationSet((record0.scenario, record1.scenario)),
        horizon=1,
        defender_policies=defenders,
        hostile_policies=hostile,
        budget=1,
    )
    interval = I.solve_interval(
        oracle, _envelope((record0, record1), ()), defender_seat=0
    )
    assert not interval.lower_valid
    assert not interval.lower_recoverable
    assert interval.upper_valid and interval.upper_recoverable
    assert not interval.binary_valid


def test_witness_identity_subset_is_mechanical_and_tamper_fails():
    _, record0, record1 = _game()
    changed = _record("danger-0", _scenario(ToyState(0, 0, 99, 0)))
    assert changed.scenario_sha256 == record0.scenario_sha256
    with pytest.raises(I.RecoverabilityIntervalError, match="exact subset"):
        _envelope((record0, record1), (changed,))


def _manifest(descriptor):
    return {
        **descriptor,
        "manifest_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }


def test_interval_contract_binds_total_provider_proof_obligations():
    oracle_manifest = _manifest({"format": "test-oracle", "version": 1})
    provider_manifest = _manifest(
        {
            "actual_information_subset_of_overapprox": True,
            "canonical_scenario_identity": True,
            "catalogs_derived_from_public_history_only": True,
            "format": "test-total-provider",
            "returns_envelope_for_every_public_state": True,
            "version": 1,
            "witness_subset_of_actual_information": True,
        }
    )
    contract = I.build_interval_contract(
        oracle_manifest=oracle_manifest, provider_manifest=provider_manifest
    )
    assert contract["format"] == I.CONTRACT_FORMAT
    assert "only when lower and upper" in contract["admission_semantics"]

    tampered = copy.deepcopy(provider_manifest)
    tampered["returns_envelope_for_every_public_state"] = False
    unsigned = {name: value for name, value in tampered.items() if name != "manifest_sha256"}
    tampered["manifest_sha256"] = CF.sha256_bytes(CF.canonical_json(unsigned))
    with pytest.raises(I.RecoverabilityIntervalError, match="total subset proof"):
        I.build_interval_contract(
            oracle_manifest=oracle_manifest, provider_manifest=tampered
        )
