"""Fail-closed, deliberately uninformative interval-v4 pilot provider.

This module supplies the smallest real provider/verifier/oracle binding needed
to exercise the interval-v4 sidecar ABI without pretending that a useful
recoverability oracle exists.

At every authenticated public decision point it commits to three sets:

* ``W`` is the canonical empty witness catalog.  It is derived only from the
  public-history identity, so ``W subset I`` is exact by the empty-set lemma.
* ``I`` is the set of valid dynamic-state prefixes whose defender projection
  and own-action prefix equal the authenticated public history.
* ``O`` drops the historical constraints from ``I`` and retains the valid
  dynamic-state domain plus the current public projection.  Therefore
  ``I subset O`` holds by construction.

The immutable v3 privileged archive supplies a separately committed actual
state-prefix witness.  The verifier checks every visible owner/army value and
both scoreboard totals against that witness.  The witness establishes that
the authenticated information set is nonempty; it is never used to construct
``W`` or ``O``.

Both bounded searches are deliberately exhausted and marked invalid.  The
canonical interval-v4 normalization consequently emits exactly ``[0, 1]``.
This is sound but uninformative.  Every returned manifest and artifact says
``production_admitted=false`` and makes no utility or admission claim.

The implementation is NumPy-only and performs no rollout, GPU, admission, or
publication work.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_episode_schema as V3
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_recoverability_interval_v4 as I4
from training.lg45 import corpus_v2_recoverability_schema_v4 as S4


FORMAT = "lg45-recoverability-interval-pilot-bundle"
VERSION = 4
PILOT_MANIFEST_FORMAT = "lg45-recoverability-interval-pilot-manifest"
PROVIDER_MANIFEST_FORMAT = "lg45-recoverability-interval-pilot-provider"
VERIFIER_MANIFEST_FORMAT = "lg45-recoverability-interval-pilot-verifier"
ORACLE_MANIFEST_FORMAT = "lg45-recoverability-interval-pilot-oracle"
VERIFICATION_FORMAT = "lg45-recoverability-interval-pilot-verification"
PILOT_MODE = "pilot-uninformative-deliberately-exhausted"

_MODULE_RELATIVE_PATH = "training/lg45/corpus_v2_recoverability_pilot_v4.py"
_BUNDLE_DOMAIN = b"generals-bots-lg45-recoverability-pilot-bundle-v4\0"
_PILOT_MANIFEST_DOMAIN = b"generals-bots-lg45-recoverability-pilot-manifest-v4\0"
_SET_DOMAIN = b"generals-bots-lg45-recoverability-pilot-set-v4\0"
_ACTUAL_PREFIX_SEED_DOMAIN = (
    b"generals-bots-lg45-recoverability-pilot-actual-prefix-seed-v4\0"
)
_ACTUAL_PREFIX_STEP_DOMAIN = (
    b"generals-bots-lg45-recoverability-pilot-actual-prefix-step-v4\0"
)
_ACTUAL_WITNESS_DOMAIN = (
    b"generals-bots-lg45-recoverability-pilot-actual-witness-v4\0"
)
_PROOF_PAYLOAD_DOMAIN = (
    b"generals-bots-lg45-recoverability-pilot-proof-payload-v4\0"
)
_SEARCH_PAYLOAD_DOMAIN = (
    b"generals-bots-lg45-recoverability-pilot-search-payload-v4\0"
)
_PAYLOAD_ROOT_DOMAIN = (
    b"generals-bots-lg45-recoverability-pilot-payload-root-v4\0"
)
_VERIFICATION_DOMAIN = (
    b"generals-bots-lg45-recoverability-pilot-verification-v4\0"
)


class RecoverabilityPilotV4Error(ValueError):
    """A pilot manifest, witness, proof, or bundle violates its exact ABI."""


def _exact_keys(value: Mapping[str, Any], expected: Sequence[str], label: str) -> None:
    actual = set(value)
    wanted = set(expected)
    if actual != wanted:
        raise RecoverabilityPilotV4Error(
            f"{label} fields mismatch; missing={sorted(wanted - actual)}, "
            f"extra={sorted(actual - wanted)}"
        )


def _sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or CF.SHA256_RE.fullmatch(value) is None:
        raise RecoverabilityPilotV4Error(f"{label} is not a lowercase SHA-256")
    return value


def _domain_sha(domain: bytes, value: Mapping[str, Any]) -> str:
    return CF.sha256_bytes(domain + CF.canonical_json(value))


def _self_hashed_manifest(descriptor: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(descriptor)
    result["manifest_sha256"] = CF.sha256_bytes(CF.canonical_json(result))
    return result


def _validate_self_hashed_manifest(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RecoverabilityPilotV4Error(f"{label} manifest must be an object")
    if "manifest_sha256" not in value:
        raise RecoverabilityPilotV4Error(f"{label} manifest has no digest")
    unsigned = {name: item for name, item in value.items() if name != "manifest_sha256"}
    expected = CF.sha256_bytes(CF.canonical_json(unsigned))
    if value["manifest_sha256"] != expected:
        raise RecoverabilityPilotV4Error(f"{label} manifest digest mismatch")
    return value


def _source_sha256() -> str:
    path = Path(__file__).resolve()
    if path.is_symlink() or not path.is_file():
        raise RecoverabilityPilotV4Error("pilot implementation source is not a regular file")
    return CF.file_sha256(path)


def build_pilot_manifests() -> dict[str, dict[str, Any]]:
    """Return exact self-hashed manifests accepted by ``build_interval_contract``."""

    common = {
        "implementation_source_path": _MODULE_RELATIVE_PATH,
        "implementation_source_sha256": _source_sha256(),
        "interval_abi_format": I4.FORMAT,
        "interval_abi_version": I4.VERSION,
        "interval_schema_sha256": S4.schema_sha256(),
        "pilot_mode": PILOT_MODE,
        "pilot_uninformative": True,
        "production_admitted": False,
        "utility_claim": False,
    }
    provider = _self_hashed_manifest(
        {
            **common,
            "actual_information_definition": (
                "valid dynamic-state prefixes matching the authenticated defender "
                "public-history and own-action prefix"
            ),
            "actual_information_subset_of_overapprox": True,
            "actual_state_witness": (
                "immutable-v3 privileged prefix with every public projection verified"
            ),
            "canonical_public_history_identity": True,
            "canonical_set_commitments": True,
            "catalogs_derived_from_public_history_only": True,
            "format": PROVIDER_MANIFEST_FORMAT,
            "overapprox_catalog": (
                "valid dynamic-state domain matching only the current public projection"
            ),
            "returns_envelope_for_every_public_state": True,
            "version": VERSION,
            "witness_catalog": "canonical empty public-only catalog",
            "witness_subset_of_actual_information": True,
        }
    )
    verifier = _self_hashed_manifest(
        {
            **common,
            "actual_witness_checks": [
                "immutable-v3 pair and privileged payload binding",
                "nonnegative armies; ownership in {-1,0,1}; binary castles",
                "all visible owner and army projections",
                "both defender scoreboard totals at every prefix point",
                "authenticated public-history and actual-prefix hash chains",
            ],
            "format": VERIFIER_MANIFEST_FORMAT,
            "proof_relations": {
                "actual-subset-overapprox": "constraint-dropping lemma",
                "witness-subset-actual": "empty-set lemma",
            },
            "version": VERSION,
        }
    )
    oracle = _self_hashed_manifest(
        {
            **common,
            "evaluates_recoverability": False,
            "exhaustion_semantics": (
                "declared transition budget is deliberately exhausted without a "
                "valid recoverability result"
            ),
            "fail_normalization": {"lower": 0, "upper": 1},
            "format": ORACLE_MANIFEST_FORMAT,
            "search_valid": False,
            "version": VERSION,
        }
    )
    manifests = {"oracle": oracle, "provider": provider, "verifier": verifier}
    # This call is part of the manifest constructor, not merely a consumer test.
    I4.build_interval_contract(
        oracle_manifest=oracle,
        provider_manifest=provider,
        verifier_manifest=verifier,
    )
    return manifests


def _identifier(name: str, manifest: Mapping[str, Any]) -> str:
    return f"{name}:{_sha(manifest.get('manifest_sha256'), name + ' manifest')}"


def _point_episode(binding: S4.BaseEpisodeBinding) -> tuple[np.ndarray, np.ndarray]:
    episodes = np.empty((binding.transition_count,), dtype=np.int64)
    starts = np.empty((binding.transition_count,), dtype=np.int64)
    for episode, (start_u, stop_u) in enumerate(
        zip(binding.episode_offsets[:-1], binding.episode_offsets[1:])
    ):
        start, stop = int(start_u), int(stop_u)
        episodes[start:stop] = episode
        starts[start:stop] = start
    return episodes, starts


def _public_frame_sha256(public: Mapping[str, Any], transition: int, seat: int) -> str:
    return CF.array_payload_sha256(
        {
            "wire_army": np.asarray(public["wire_army"])[transition, seat],
            "wire_my_army": np.asarray(public["wire_my_army"])[transition, seat],
            "wire_my_land": np.asarray(public["wire_my_land"])[transition, seat],
            "wire_opp_army": np.asarray(public["wire_opp_army"])[transition, seat],
            "wire_opp_land": np.asarray(public["wire_opp_land"])[transition, seat],
            "wire_owner": np.asarray(public["wire_owner"])[transition, seat],
            "wire_turn": np.asarray(public["wire_turn"])[transition, seat],
            "wire_type": np.asarray(public["wire_type"])[transition, seat],
        }
    )


def _actual_state_sha256(privileged: Mapping[str, Any], transition: int) -> str:
    return CF.array_payload_sha256(
        {
            "state_armies": np.asarray(privileged["state_armies"])[transition],
            "state_castles": np.asarray(privileged["state_castles"])[transition],
            "state_ownership": np.asarray(privileged["state_ownership"])[transition],
            "state_time": np.asarray(privileged["state_time"])[transition],
            "state_winner": np.asarray(privileged["state_winner"])[transition],
        }
    )


def _verify_actual_projection(
    public: Mapping[str, Any],
    privileged: Mapping[str, Any],
    *,
    transition: int,
    seat: int,
) -> None:
    ownership = np.asarray(privileged["state_ownership"])[transition]
    armies = np.asarray(privileged["state_armies"])[transition]
    castles = np.asarray(privileged["state_castles"])[transition]
    if np.any((ownership < -1) | (ownership > 1)):
        raise RecoverabilityPilotV4Error("actual-state ownership is outside {-1,0,1}")
    if np.any(armies < 0):
        raise RecoverabilityPilotV4Error("actual-state armies are negative")
    if np.any((castles != 0) & (castles != 1)):
        raise RecoverabilityPilotV4Error("actual-state castles are not binary")

    wire_type = np.asarray(public["wire_type"])[transition, seat]
    wire_owner = np.asarray(public["wire_owner"])[transition, seat]
    wire_army = np.asarray(public["wire_army"])[transition, seat]
    if np.any(wire_type > L.TYPE_STRUCTURE_IN_FOG):
        raise RecoverabilityPilotV4Error("public wire type is outside the frozen ABI")
    if np.any(wire_owner > L.OWNER_OPP):
        raise RecoverabilityPilotV4Error("public wire owner is outside the frozen ABI")
    visible = (wire_type != L.TYPE_FOG) & (wire_type != L.TYPE_STRUCTURE_IN_FOG)
    expected_owner = np.where(
        ownership == -1,
        L.OWNER_NEUTRAL,
        np.where(ownership == seat, L.OWNER_ME, L.OWNER_OPP),
    ).astype(np.uint8)
    if not np.array_equal(wire_owner[visible], expected_owner[visible]):
        raise RecoverabilityPilotV4Error(
            f"actual-state owner projection mismatch at ({transition},{seat})"
        )
    if not np.array_equal(wire_army[visible], armies[visible]):
        raise RecoverabilityPilotV4Error(
            f"actual-state army projection mismatch at ({transition},{seat})"
        )

    mine = ownership == seat
    opponent = ownership == 1 - seat
    expected_scalars = {
        "wire_my_land": int(np.count_nonzero(mine)),
        "wire_my_army": int(armies[mine].astype(np.int64).sum()),
        "wire_opp_land": int(np.count_nonzero(opponent)),
        "wire_opp_army": int(armies[opponent].astype(np.int64).sum()),
    }
    for name, expected in expected_scalars.items():
        actual = int(np.asarray(public[name])[transition, seat])
        if actual != expected:
            raise RecoverabilityPilotV4Error(
                f"actual-state scoreboard projection mismatch for {name} "
                f"at ({transition},{seat})"
            )


def _actual_witnesses(
    public: Mapping[str, Any],
    privileged: Mapping[str, Any],
    binding: S4.BaseEpisodeBinding,
) -> tuple[tuple[dict[str, Any], dict[str, Any]], ...]:
    episodes, starts = _point_episode(binding)
    transitions = binding.transition_count
    result: list[tuple[dict[str, Any], dict[str, Any]]] = [
        ({}, {}) for _ in range(transitions)
    ]
    prefix: dict[int, bytes] = {}
    for transition in range(transitions):
        episode = int(episodes[transition])
        start = int(starts[transition])
        actual_state_sha256 = _actual_state_sha256(privileged, transition)
        for seat in range(2):
            _verify_actual_projection(
                public,
                privileged,
                transition=transition,
                seat=seat,
            )
            public_history_sha256 = bytes(
                binding.public_history_sha256[transition, seat]
            ).hex()
            public_frame_sha256 = _public_frame_sha256(public, transition, seat)
            if transition == start:
                prior = CF.sha256_bytes(
                    _ACTUAL_PREFIX_SEED_DOMAIN
                    + bytes.fromhex(binding.pair_sha256)
                    + bytes.fromhex(binding.privileged_payload_sha256)
                    + bytes((seat,))
                )
            else:
                prior = prefix[seat]
            step = {
                "actual_state_sha256": actual_state_sha256,
                "defender_seat": seat,
                "episode_step": transition - start,
                "public_frame_sha256": public_frame_sha256,
                "public_history_sha256": public_history_sha256,
                "state_time": int(binding.state_time[transition]),
                "transition_index": transition,
            }
            prefix_sha256 = CF.sha256_bytes(
                _ACTUAL_PREFIX_STEP_DOMAIN
                + bytes.fromhex(prior)
                + CF.canonical_json(step)
            )
            prefix[seat] = prefix_sha256
            descriptor = {
                "actual_prefix_sha256": prefix_sha256,
                "actual_state_sha256": actual_state_sha256,
                "base_pair_sha256": binding.pair_sha256,
                "base_privileged_payload_sha256": binding.privileged_payload_sha256,
                "defender_seat": seat,
                "episode_step": transition - start,
                "format": "lg45-recoverability-interval-pilot-actual-witness",
                "projection_verified": True,
                "public_frame_sha256": public_frame_sha256,
                "public_history_sha256": public_history_sha256,
                "state_time": int(binding.state_time[transition]),
                "transition_index": transition,
                "version": VERSION,
            }
            witness = {
                **descriptor,
                "actual_witness_sha256": _domain_sha(
                    _ACTUAL_WITNESS_DOMAIN, descriptor
                ),
            }
            pair = list(result[transition])
            pair[seat] = witness
            result[transition] = (pair[0], pair[1])
    return tuple(result)


def _set_descriptors(
    *,
    dims: tuple[int, int],
    public_frame_sha256: str,
    public_history_sha256: str,
    seat: int,
    state_time: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    common = {
        "defender_seat": seat,
        "grid_dims": list(dims),
        "public_history_sha256": public_history_sha256,
        "state_time": state_time,
        "version": VERSION,
    }
    witness = {
        **common,
        "derivation": "public-history-only",
        "format": "lg45-recoverability-interval-pilot-witness-catalog",
        "members": [],
        "set_definition": "empty-set",
    }
    actual = {
        **common,
        "domain": {
            "armies": "nonnegative-int32",
            "castles": [0, 1],
            "ownership": [-1, 0, 1],
        },
        "format": "lg45-recoverability-interval-pilot-actual-information-set",
        "set_definition": (
            "valid dynamic-state prefixes whose defender projection and own-action "
            "prefix equal the authenticated public-history identity"
        ),
    }
    overapprox = {
        **common,
        "derivation": "public-current-frame-only",
        "domain": actual["domain"],
        "format": "lg45-recoverability-interval-pilot-overapprox-catalog",
        "public_frame_sha256": public_frame_sha256,
        "set_definition": (
            "valid dynamic states matching the current public projection; all "
            "historical constraints are dropped"
        ),
    }
    return witness, actual, overapprox


def _sealed_payload(domain: bytes, descriptor: Mapping[str, Any]) -> dict[str, Any]:
    return {**descriptor, "payload_sha256": _domain_sha(domain, descriptor)}


def _build_bundle_from_binding(
    public: Mapping[str, Any],
    privileged: Mapping[str, Any],
    binding: S4.BaseEpisodeBinding,
    *,
    horizon: int,
    transition_budget: int,
) -> dict[str, Any]:
    if type(horizon) is not int or horizon <= 0:
        raise RecoverabilityPilotV4Error("horizon must be a positive integer")
    if type(transition_budget) is not int or transition_budget <= 0:
        raise RecoverabilityPilotV4Error(
            "transition_budget must be a positive integer"
        )
    wire_type = np.asarray(public["wire_type"])
    if wire_type.ndim != 4 or wire_type.shape[:2] != (binding.transition_count, 2):
        raise RecoverabilityPilotV4Error("public wire grid has the wrong shape")
    dims = (int(wire_type.shape[-2]), int(wire_type.shape[-1]))
    manifests = build_pilot_manifests()
    contract = I4.build_interval_contract(
        oracle_manifest=manifests["oracle"],
        provider_manifest=manifests["provider"],
        verifier_manifest=manifests["verifier"],
    )
    verifier_id = _identifier("pilot-interval-v4-verifier", manifests["verifier"])
    oracle_id = _identifier("pilot-interval-v4-exhausted-oracle", manifests["oracle"])
    actual_witnesses = _actual_witnesses(public, privileged, binding)
    episodes, starts = _point_episode(binding)
    entries: list[I4.ProofJournalEntry] = []
    payloads: list[dict[str, Any]] = []
    for transition in range(binding.transition_count):
        episode = int(episodes[transition])
        start = int(starts[transition])
        episode_id_sha256 = bytes(binding.episode_ids[episode]).hex()
        for seat in range(2):
            ordinal = 2 * transition + seat
            actual_witness = actual_witnesses[transition][seat]
            public_history_sha256 = bytes(
                binding.public_history_sha256[transition, seat]
            ).hex()
            public_frame_sha256 = _public_frame_sha256(public, transition, seat)
            witness_descriptor, actual_descriptor, overapprox_descriptor = (
                _set_descriptors(
                    dims=dims,
                    public_frame_sha256=public_frame_sha256,
                    public_history_sha256=public_history_sha256,
                    seat=seat,
                    state_time=int(binding.state_time[transition]),
                )
            )
            witness_sha256 = _domain_sha(_SET_DOMAIN, witness_descriptor)
            actual_sha256 = _domain_sha(_SET_DOMAIN, actual_descriptor)
            overapprox_sha256 = _domain_sha(_SET_DOMAIN, overapprox_descriptor)

            w_i_payload = _sealed_payload(
                _PROOF_PAYLOAD_DOMAIN,
                {
                    "actual_information_nonempty_witness_sha256": actual_witness[
                        "actual_witness_sha256"
                    ],
                    "actual_information_sha256": actual_sha256,
                    "format": "lg45-recoverability-interval-pilot-inclusion-proof",
                    "lemma": "empty-set-is-subset-of-every-set",
                    "provider_contract_sha256": contract["contract_sha256"],
                    "public_history_sha256": public_history_sha256,
                    "relation": "witness-subset-actual",
                    "subset_commitment_sha256": witness_sha256,
                    "superset_commitment_sha256": actual_sha256,
                    "verified": True,
                    "verifier_manifest_sha256": manifests["verifier"][
                        "manifest_sha256"
                    ],
                    "version": VERSION,
                },
            )
            i_o_payload = _sealed_payload(
                _PROOF_PAYLOAD_DOMAIN,
                {
                    "actual_information_nonempty_witness_sha256": actual_witness[
                        "actual_witness_sha256"
                    ],
                    "actual_information_sha256": actual_sha256,
                    "format": "lg45-recoverability-interval-pilot-inclusion-proof",
                    "lemma": (
                        "dropping-history-constraints-produces-a-superset"
                    ),
                    "provider_contract_sha256": contract["contract_sha256"],
                    "public_history_sha256": public_history_sha256,
                    "relation": "actual-subset-overapprox",
                    "subset_commitment_sha256": actual_sha256,
                    "superset_commitment_sha256": overapprox_sha256,
                    "verified": True,
                    "verifier_manifest_sha256": manifests["verifier"][
                        "manifest_sha256"
                    ],
                    "version": VERSION,
                },
            )
            w_i = I4.InclusionProofIdentity(
                relation="witness-subset-actual",
                public_history_sha256=public_history_sha256,
                subset_commitment_sha256=witness_sha256,
                superset_commitment_sha256=actual_sha256,
                actual_information_sha256=actual_sha256,
                provider_contract_sha256=contract["contract_sha256"],
                verifier_id=verifier_id,
                proof_payload_sha256=w_i_payload["payload_sha256"],
                verified=True,
            )
            i_o = I4.InclusionProofIdentity(
                relation="actual-subset-overapprox",
                public_history_sha256=public_history_sha256,
                subset_commitment_sha256=actual_sha256,
                superset_commitment_sha256=overapprox_sha256,
                actual_information_sha256=actual_sha256,
                provider_contract_sha256=contract["contract_sha256"],
                verifier_id=verifier_id,
                proof_payload_sha256=i_o_payload["payload_sha256"],
                verified=True,
            )
            lower = I4.SearchIdentity.normalized(
                bound="lower",
                public_history_sha256=public_history_sha256,
                catalog_sha256=overapprox_sha256,
                inclusion_sha256=i_o.inclusion_sha256,
                oracle_id=oracle_id,
                defender_seat=seat,
                horizon=horizon,
                transition_budget=transition_budget,
                transitions=transition_budget,
                raw_recoverable=False,
                search_valid=False,
            )
            upper = I4.SearchIdentity.normalized(
                bound="upper",
                public_history_sha256=public_history_sha256,
                catalog_sha256=witness_sha256,
                inclusion_sha256=w_i.inclusion_sha256,
                oracle_id=oracle_id,
                defender_seat=seat,
                horizon=horizon,
                transition_budget=transition_budget,
                transitions=transition_budget,
                raw_recoverable=False,
                search_valid=False,
            )
            lower_payload = _sealed_payload(
                _SEARCH_PAYLOAD_DOMAIN,
                {
                    "bound": "lower",
                    "budget_exhausted": True,
                    "evaluated_recoverability": False,
                    "format": "lg45-recoverability-interval-pilot-search",
                    "normalized_recoverable": False,
                    "oracle_manifest_sha256": manifests["oracle"][
                        "manifest_sha256"
                    ],
                    "raw_recoverable": False,
                    "search_sha256": lower.search_sha256,
                    "search_valid": False,
                    "transition_budget": transition_budget,
                    "transitions": transition_budget,
                    "utility_claim": False,
                    "version": VERSION,
                },
            )
            upper_payload = _sealed_payload(
                _SEARCH_PAYLOAD_DOMAIN,
                {
                    "bound": "upper",
                    "budget_exhausted": True,
                    "evaluated_recoverability": False,
                    "format": "lg45-recoverability-interval-pilot-search",
                    "normalized_recoverable": True,
                    "oracle_manifest_sha256": manifests["oracle"][
                        "manifest_sha256"
                    ],
                    "raw_recoverable": False,
                    "search_sha256": upper.search_sha256,
                    "search_valid": False,
                    "transition_budget": transition_budget,
                    "transitions": transition_budget,
                    "utility_claim": False,
                    "version": VERSION,
                },
            )
            entry = I4.ProofJournalEntry(
                point_ordinal=ordinal,
                episode_id_sha256=episode_id_sha256,
                transition_index=transition,
                episode_step=transition - start,
                state_time=int(binding.state_time[transition]),
                defender_seat=seat,
                public_history_sha256=public_history_sha256,
                witness_catalog_sha256=witness_sha256,
                actual_information_sha256=actual_sha256,
                overapprox_catalog_sha256=overapprox_sha256,
                witness_subset_actual=w_i,
                actual_subset_overapprox=i_o,
                lower_search=lower,
                upper_search=upper,
            )
            entries.append(entry)
            payloads.append(
                {
                    "actual_information_set": actual_descriptor,
                    "actual_state_witness": actual_witness,
                    "actual_subset_overapprox_proof": i_o_payload,
                    "entry_sha256": entry.entry_sha256,
                    "lower_search_exhaustion": lower_payload,
                    "overapprox_catalog": overapprox_descriptor,
                    "point_ordinal": ordinal,
                    "upper_search_exhaustion": upper_payload,
                    "witness_catalog": witness_descriptor,
                    "witness_subset_actual_proof": w_i_payload,
                }
            )

    journal = I4.ProofJournal(tuple(entries))
    proof_payload_root_sha256 = _domain_sha(
        _PAYLOAD_ROOT_DOMAIN,
        {
            "entry_sha256": [entry.entry_sha256 for entry in entries],
            "payloads": payloads,
        },
    )
    pilot_descriptor = {
        "all_inclusion_proofs_verified": True,
        "base_pair_sha256": binding.pair_sha256,
        "base_privileged_payload_sha256": binding.privileged_payload_sha256,
        "base_public_payload_sha256": binding.public_payload_sha256,
        "exact_binary_points": 0,
        "format": PILOT_MANIFEST_FORMAT,
        "informative_interval_points": 0,
        "interval_contract_sha256": contract["contract_sha256"],
        "lower_search_valid_points": 0,
        "oracle_manifest_sha256": manifests["oracle"]["manifest_sha256"],
        "pilot_mode": PILOT_MODE,
        "pilot_uninformative": True,
        "point_count": len(entries),
        "production_admitted": False,
        "proof_journal_sha256": journal.journal_sha256,
        "proof_payload_root_sha256": proof_payload_root_sha256,
        "provider_manifest_sha256": manifests["provider"]["manifest_sha256"],
        "search_interval": [0, 1],
        "upper_search_valid_points": 0,
        "utility_claim": False,
        "verifier_manifest_sha256": manifests["verifier"]["manifest_sha256"],
        "version": VERSION,
    }
    pilot_manifest = {
        **pilot_descriptor,
        "manifest_sha256": _domain_sha(_PILOT_MANIFEST_DOMAIN, pilot_descriptor),
    }
    descriptor = {
        "format": FORMAT,
        "interval_contract": contract,
        "oracle_manifest": manifests["oracle"],
        "pilot_manifest": pilot_manifest,
        "proof_journal": journal.to_dict(),
        "proof_payloads": payloads,
        "provider_manifest": manifests["provider"],
        "verifier_manifest": manifests["verifier"],
        "version": VERSION,
    }
    return {**descriptor, "bundle_sha256": _domain_sha(_BUNDLE_DOMAIN, descriptor)}


def build_pilot_bundle(
    public: Mapping[str, Any],
    privileged: Mapping[str, Any],
    *,
    horizon: int = 32,
    transition_budget: int = 1,
) -> dict[str, Any]:
    """Build a deterministic proof bundle from one authenticated immutable-v3 pair."""

    try:
        binding = S4.bind_v3_pair(public, privileged)
    except (S4.RecoverabilitySchemaV4Error, V3.EpisodeSchemaError) as error:
        raise RecoverabilityPilotV4Error(f"cannot bind immutable v3 pair: {error}") from error
    return _build_bundle_from_binding(
        public,
        privileged,
        binding,
        horizon=horizon,
        transition_budget=transition_budget,
    )


def _validate_bundle_structure(bundle: Any) -> Mapping[str, Any]:
    if not isinstance(bundle, Mapping):
        raise RecoverabilityPilotV4Error("pilot bundle must be an object")
    _exact_keys(
        bundle,
        (
            "bundle_sha256",
            "format",
            "interval_contract",
            "oracle_manifest",
            "pilot_manifest",
            "proof_journal",
            "proof_payloads",
            "provider_manifest",
            "verifier_manifest",
            "version",
        ),
        "pilot bundle",
    )
    if bundle["format"] != FORMAT or bundle["version"] != VERSION:
        raise RecoverabilityPilotV4Error("pilot bundle format/version mismatch")
    for label in ("oracle", "provider", "verifier"):
        _validate_self_hashed_manifest(bundle[f"{label}_manifest"], label)
    unsigned = {name: item for name, item in bundle.items() if name != "bundle_sha256"}
    if bundle["bundle_sha256"] != _domain_sha(_BUNDLE_DOMAIN, unsigned):
        raise RecoverabilityPilotV4Error("pilot bundle digest mismatch")
    return bundle


def _bundle_parameters(bundle: Mapping[str, Any]) -> tuple[int, int]:
    journal = I4.ProofJournal.from_dict(bundle["proof_journal"])
    lower = journal.entries[0].lower_search
    budgets = {entry.lower_search.transition_budget for entry in journal.entries}
    upper_budgets = {entry.upper_search.transition_budget for entry in journal.entries}
    if budgets != upper_budgets or len(budgets) != 1:
        raise RecoverabilityPilotV4Error("pilot bundle uses mixed search budgets")
    return journal.horizon, next(iter(budgets))


def verify_pilot_bundle(
    public: Mapping[str, Any],
    privileged: Mapping[str, Any],
    bundle: Mapping[str, Any],
) -> dict[str, Any]:
    """Rebuild and exactly verify a bundle against its public/actual v3 source."""

    checked = _validate_bundle_structure(bundle)
    try:
        binding = S4.bind_v3_pair(public, privileged)
        journal = I4.ProofJournal.from_dict(checked["proof_journal"])
        contract = I4.build_interval_contract(
            oracle_manifest=checked["oracle_manifest"],
            provider_manifest=checked["provider_manifest"],
            verifier_manifest=checked["verifier_manifest"],
        )
    except (S4.RecoverabilitySchemaV4Error, I4.RecoverabilityIntervalV4Error) as error:
        raise RecoverabilityPilotV4Error(f"pilot bundle validation failed: {error}") from error
    if contract != checked["interval_contract"]:
        raise RecoverabilityPilotV4Error("pilot interval contract differs from manifests")
    horizon, transition_budget = _bundle_parameters(checked)
    expected = _build_bundle_from_binding(
        public,
        privileged,
        binding,
        horizon=horizon,
        transition_budget=transition_budget,
    )
    try:
        equal = CF.canonical_json(checked) == CF.canonical_json(expected)
    except (TypeError, ValueError) as error:
        raise RecoverabilityPilotV4Error(
            f"pilot bundle is not canonical JSON: {error}"
        ) from error
    if not equal:
        raise RecoverabilityPilotV4Error(
            "pilot bundle differs from deterministic public/actual proof replay"
        )
    if any(not entry.integrity_valid for entry in journal.entries):
        raise RecoverabilityPilotV4Error("pilot inclusion integrity is not complete")
    if any(
        entry.lower_recoverable
        or not entry.upper_recoverable
        or entry.lower_search.search_valid
        or entry.upper_search.search_valid
        for entry in journal.entries
    ):
        raise RecoverabilityPilotV4Error("pilot searches do not encode exact [0,1]")
    descriptor = {
        "all_inclusion_proofs_verified": True,
        "base_pair_sha256": binding.pair_sha256,
        "bundle_sha256": checked["bundle_sha256"],
        "format": VERIFICATION_FORMAT,
        "interval": [0, 1],
        "pilot_uninformative": True,
        "point_count": len(journal.entries),
        "production_admitted": False,
        "proof_journal_sha256": journal.journal_sha256,
        "search_valid_points": 0,
        "utility_claim": False,
        "version": VERSION,
    }
    return {
        **descriptor,
        "verification_sha256": _domain_sha(_VERIFICATION_DOMAIN, descriptor),
    }


def build_pilot_sidecar(
    public: Mapping[str, Any],
    privileged: Mapping[str, Any],
    bundle: Mapping[str, Any] | None = None,
    *,
    horizon: int = 32,
    transition_budget: int = 1,
) -> dict[str, np.ndarray]:
    """Build a standard interval-v4 sidecar after exact pilot-bundle replay."""

    if bundle is None:
        bundle = build_pilot_bundle(
            public,
            privileged,
            horizon=horizon,
            transition_budget=transition_budget,
        )
    verify_pilot_bundle(public, privileged, bundle)
    binding = S4.bind_v3_pair(public, privileged)
    try:
        journal = I4.ProofJournal.from_dict(bundle["proof_journal"])
        sidecar = S4.build_sidecar(binding, journal)
        S4.validate_sidecar(
            sidecar,
            binding=binding,
            journal=journal,
            require_integrity=True,
        )
    except (S4.RecoverabilitySchemaV4Error, I4.RecoverabilityIntervalV4Error) as error:
        raise RecoverabilityPilotV4Error(f"cannot build pilot sidecar: {error}") from error
    return sidecar


@dataclass(frozen=True)
class PilotWriterPayload:
    """Ready-to-persist proof JSON, sidecar arrays, and verification receipt."""

    proof_bundle: dict[str, Any]
    sidecar: dict[str, np.ndarray]
    verification: dict[str, Any]


def build_pilot_writer_payload(
    public: Mapping[str, Any],
    privileged: Mapping[str, Any],
    *,
    horizon: int = 32,
    transition_budget: int = 1,
) -> PilotWriterPayload:
    """Return the complete CPU-only payload needed by an external pilot writer."""

    bundle = build_pilot_bundle(
        public,
        privileged,
        horizon=horizon,
        transition_budget=transition_budget,
    )
    verification = verify_pilot_bundle(public, privileged, bundle)
    sidecar = build_pilot_sidecar(public, privileged, bundle)
    return PilotWriterPayload(
        proof_bundle=bundle,
        sidecar=sidecar,
        verification=verification,
    )


__all__ = [
    "FORMAT",
    "ORACLE_MANIFEST_FORMAT",
    "PILOT_MANIFEST_FORMAT",
    "PILOT_MODE",
    "PROVIDER_MANIFEST_FORMAT",
    "PilotWriterPayload",
    "RecoverabilityPilotV4Error",
    "VERIFICATION_FORMAT",
    "VERIFIER_MANIFEST_FORMAT",
    "VERSION",
    "build_pilot_bundle",
    "build_pilot_manifests",
    "build_pilot_sidecar",
    "build_pilot_writer_payload",
    "verify_pilot_bundle",
]
