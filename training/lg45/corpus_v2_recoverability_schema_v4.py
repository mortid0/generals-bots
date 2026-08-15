"""Authenticated interval-v4 sidecar bound to immutable episode schema v3.

The v4 ABI is an additional privileged archive.  It neither changes nor
reinterprets any member of the v3 public/privileged pair.  Every proof point is
bound to a hash chain computed only from the defender's wire observations and
the defender's own prior actions.  No v4 member is accepted by the actor-input
ABI.
"""

from __future__ import annotations

from dataclasses import InitVar, dataclass
import hashlib
from typing import Any, Mapping, Sequence
import weakref

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_episode_schema as V3
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_recoverability_interval_v4 as I4
from training.lg45 import history as H


FORMAT = "lg45-episode-major-recoverability-interval-sidecar"
VERSION = 4
SCHEMA_PROFILE = "lg45-plan-v2-recoverability-interval-v4"
ACTOR_INPUT_ABI_VERSION = H.HISTORY_ABI_VERSION
ACTOR_INPUT_MEMBERS = tuple(H.LG45ActorInputs._fields)
HISTORY_SEED_DOMAIN = b"generals-bots-lg45-public-history-seed-v4\0"
HISTORY_STEP_DOMAIN = b"generals-bots-lg45-public-history-step-v4\0"
HISTORY_ROOT_DOMAIN = b"generals-bots-lg45-public-history-root-v4\0"
TERMINAL_OUTCOME_POLICY = (
    "terminated-or-truncated-is-authoritative; winner-never-implies-done; "
    "terminated-draw-winner-minus-one-fails-closed-before-v4-promotion"
)
_BINDING_FACTORY_TOKEN = object()
_SEALED_BINDINGS: weakref.WeakSet[Any] = weakref.WeakSet()

POINT_DTYPES: Mapping[str, np.dtype[Any]] = {
    "recoverable_lower": np.dtype(np.uint8),
    "recoverable_upper": np.dtype(np.uint8),
    "recoverable_lower_search_valid": np.dtype(np.uint8),
    "recoverable_upper_search_valid": np.dtype(np.uint8),
    "recoverability_interval_integrity_valid": np.dtype(np.uint8),
    "latest_recoverable_tick_lower": np.dtype(np.int16),
    "latest_recoverable_tick_upper": np.dtype(np.int16),
    "recoverability_suffix_integrity_valid": np.dtype(np.uint8),
    "latest_recoverable_tick_exact": np.dtype(np.int16),
    "latest_recoverable_tick_exact_valid": np.dtype(np.uint8),
}
HASH_DTYPES: Mapping[str, np.dtype[Any]] = {
    "public_history_sha256": np.dtype(np.uint8),
    "proof_entry_sha256": np.dtype(np.uint8),
}
REQUIRED = frozenset(
    {
        "metadata_json",
        "episode_offsets",
        "episode_ids",
        *POINT_DTYPES,
        *HASH_DTYPES,
    }
)
METADATA_FIELDS = frozenset(
    {
        "actor_input_members",
        "actor_input_abi_version",
        "base_pair_sha256",
        "base_production_admissible",
        "base_privileged_payload_sha256",
        "base_public_payload_sha256",
        "base_schema_sha256",
        "contract_sha256",
        "episode_count",
        "episode_layout_sha256",
        "format",
        "kind",
        "no_padding",
        "oracle_id",
        "proof_journal_sha256",
        "provider_contract_sha256",
        "public_history_root_sha256",
        "schema_profile",
        "schema_sha256",
        "terminal_outcome_policy",
        "transition_count",
        "version",
    }
)


class RecoverabilitySchemaV4Error(ValueError):
    """The v4 sidecar is not exactly bound to its base pair and journal."""


def _sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or CF.SHA256_RE.fullmatch(value) is None:
        raise RecoverabilitySchemaV4Error(f"{label} is not a lowercase SHA-256")
    return value


def _array(value: Any, dtype: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    result = np.asarray(value)
    if result.dtype != np.dtype(dtype) or result.shape != shape:
        raise RecoverabilitySchemaV4Error(
            f"{label} must use {np.dtype(dtype)} shape {shape}, got {result.dtype} {result.shape}"
        )
    return result


def _binary(value: np.ndarray, label: str) -> None:
    if np.any((value != 0) & (value != 1)):
        raise RecoverabilitySchemaV4Error(f"{label} must be binary")


def _digest_array(value: np.ndarray) -> str:
    value = np.asarray(value)
    if value.shape[-1:] != (32,) or value.dtype != np.dtype(np.uint8):
        raise RecoverabilitySchemaV4Error("digest array must end in 32 uint8 bytes")
    return CF.sha256_bytes(HISTORY_ROOT_DOMAIN + value.tobytes(order="C"))


def _hex_array(values: Sequence[str], shape: tuple[int, ...]) -> np.ndarray:
    flat = [np.frombuffer(bytes.fromhex(value), dtype=np.uint8) for value in values]
    return np.ascontiguousarray(np.stack(flat).reshape(shape + (32,)))


def assert_actor_input_exclusion(member_names: Sequence[str]) -> None:
    """Require the frozen public actor ABI and therefore exclude all v4 fields."""

    actual_members = tuple(H.LG45ActorInputs._fields)
    if ACTOR_INPUT_MEMBERS != actual_members:
        raise RecoverabilitySchemaV4Error(
            "cached actor input members differ from the live LG45ActorInputs ABI"
        )
    if isinstance(member_names, (str, bytes)) or tuple(member_names) != actual_members:
        raise RecoverabilitySchemaV4Error(
            "actor input members differ from the frozen public-only LG45ActorInputs ABI"
        )
    leaking = sorted(set(member_names) & set(REQUIRED))
    if leaking:
        raise RecoverabilitySchemaV4Error(
            f"recoverability sidecar members leak into actor input: {leaking}"
        )


def validate_terminal_outcome_policy(
    terminated: Any, truncated: Any, winner: Any
) -> np.ndarray:
    """Use the done mask as truth and fail closed on v3-unrepresentable draws.

    A mutual-deathtouch terminal may have ``winner == -1``.  Episode schema v3
    cannot encode its seatwise terminal result without conflating that outcome
    with truncation/nonterminal sentinels.  Interval-v4 therefore refuses such
    a base pair before promotion; it never interprets ``winner == -1`` as proof
    that a transition is nonterminal.
    """

    ended = np.asarray(terminated)
    cut = np.asarray(truncated)
    outcome = np.asarray(winner)
    if ended.dtype != np.dtype(np.uint8) or ended.ndim != 1:
        raise RecoverabilitySchemaV4Error("terminated must use uint8 shape (N,)")
    if cut.dtype != np.dtype(np.uint8) or cut.shape != ended.shape:
        raise RecoverabilitySchemaV4Error("truncated must use uint8 shape (N,)")
    if outcome.dtype != np.dtype(np.int8) or outcome.shape != ended.shape:
        raise RecoverabilitySchemaV4Error("winner must use int8 shape (N,)")
    _binary(ended, "terminated")
    _binary(cut, "truncated")
    if np.any((outcome < -1) | (outcome > 1)):
        raise RecoverabilitySchemaV4Error("winner is outside -1/0/1")
    if np.any((ended == 1) & (cut == 1)):
        raise RecoverabilitySchemaV4Error("terminal and truncation masks overlap")
    if np.any((ended == 1) & (outcome == -1)):
        raise RecoverabilitySchemaV4Error(
            "terminated draw winner=-1 is not representable by immutable v3; "
            "failing closed before interval-v4 promotion"
        )
    if np.any((cut == 1) & (outcome != -1)):
        raise RecoverabilitySchemaV4Error("truncated transition names a winner")
    # Crucially, this is computed from the flags, never from winner.
    return ended.astype(bool) | cut.astype(bool)


def schema_manifest() -> dict[str, Any]:
    return {
        "actor_input_abi_version": ACTOR_INPUT_ABI_VERSION,
        "actor_input_members": list(ACTOR_INPUT_MEMBERS),
        "base_schema_format": V3.FORMAT,
        "base_schema_profile": V3.SCHEMA_PROFILE,
        "base_schema_version": V3.VERSION,
        "format": FORMAT,
        "hash_dtypes": {
            name: dtype.newbyteorder("<").str for name, dtype in HASH_DTYPES.items()
        },
        "interval_semantics": "W subset I subset O; L=R(O)<=R(I)<=U=R(W)",
        "no_episode_splitting": True,
        "no_padding": True,
        "ordinal_bottom": I4.BOTTOM,
        "production_composition_required": True,
        "point_dtypes": {
            name: dtype.newbyteorder("<").str for name, dtype in POINT_DTYPES.items()
        },
        "required": sorted(REQUIRED),
        "schema_profile": SCHEMA_PROFILE,
        "terminal_outcome_policy": TERMINAL_OUTCOME_POLICY,
        "version": VERSION,
    }


def schema_sha256() -> str:
    return CF.sha256_bytes(CF.canonical_json(schema_manifest()))


def public_history_hashes(
    public: Mapping[str, Any],
    *,
    episode_offsets: Any,
    episode_ids: Any,
) -> np.ndarray:
    """Hash only actor-visible wire history and the defender's own prior actions."""

    offsets = np.asarray(episode_offsets)
    ids = np.asarray(episode_ids)
    if offsets.dtype != np.dtype(np.uint32) or offsets.ndim != 1 or offsets.size < 2:
        raise RecoverabilitySchemaV4Error("episode_offsets must use uint32 shape (E+1,)")
    episodes = offsets.size - 1
    transitions = int(offsets[-1])
    _array(ids, np.uint8, (episodes, 32), "episode_ids")
    if int(offsets[0]) != 0 or np.any(offsets[1:] <= offsets[:-1]):
        raise RecoverabilitySchemaV4Error("episode offsets must be strict and zero-based")
    required = {
        "wire_type",
        "wire_owner",
        "wire_army",
        "wire_turn",
        "wire_my_land",
        "wire_my_army",
        "wire_opp_land",
        "wire_opp_army",
        "actions",
    }
    missing = sorted(required - set(public))
    if missing:
        raise RecoverabilitySchemaV4Error(f"public history members missing: {missing}")
    wire_type = np.asarray(public["wire_type"])
    if wire_type.dtype != np.dtype(np.uint8) or wire_type.ndim != 4 or wire_type.shape[:2] != (transitions, 2):
        raise RecoverabilitySchemaV4Error("wire_type must use uint8 shape (N,2,H,W)")
    height, width = wire_type.shape[-2:]
    wire_owner = _array(public["wire_owner"], np.uint8, (transitions, 2, height, width), "wire_owner")
    wire_army = _array(public["wire_army"], np.int32, (transitions, 2, height, width), "wire_army")
    scalars = {
        "wire_turn": _array(public["wire_turn"], np.uint16, (transitions, 2), "wire_turn"),
        "wire_my_land": _array(public["wire_my_land"], np.uint16, (transitions, 2), "wire_my_land"),
        "wire_my_army": _array(public["wire_my_army"], np.int32, (transitions, 2), "wire_my_army"),
        "wire_opp_land": _array(public["wire_opp_land"], np.uint16, (transitions, 2), "wire_opp_land"),
        "wire_opp_army": _array(public["wire_opp_army"], np.int32, (transitions, 2), "wire_opp_army"),
    }
    actions = _array(public["actions"], np.int16, (transitions, 2, 5), "actions")
    result = np.zeros((transitions, 2, 32), dtype=np.uint8)
    # Episode IDs authenticate the separate layout/proof entry, but are
    # deliberately excluded from the public-information identity.
    for start_u, stop_u in zip(offsets[:-1], offsets[1:]):
        start, stop = int(start_u), int(stop_u)
        for seat in range(2):
            digest = hashlib.sha256(HISTORY_SEED_DOMAIN + bytes((seat,))).digest()
            for point in range(start, stop):
                prior_action = (
                    np.full((5,), -1, dtype=np.int16)
                    if point == start
                    else actions[point - 1, seat]
                )
                step_payload_sha256 = CF.array_payload_sha256(
                    {
                        "prior_own_action": prior_action,
                        "wire_army": wire_army[point, seat],
                        "wire_my_army": scalars["wire_my_army"][point, seat],
                        "wire_my_land": scalars["wire_my_land"][point, seat],
                        "wire_opp_army": scalars["wire_opp_army"][point, seat],
                        "wire_opp_land": scalars["wire_opp_land"][point, seat],
                        "wire_owner": wire_owner[point, seat],
                        "wire_turn": scalars["wire_turn"][point, seat],
                        "wire_type": wire_type[point, seat],
                    }
                )
                digest = hashlib.sha256(
                    HISTORY_STEP_DOMAIN + digest + bytes.fromhex(step_payload_sha256)
                ).digest()
                result[point, seat] = np.frombuffer(digest, dtype=np.uint8)
    return result


@dataclass(frozen=True, eq=False)
class BaseEpisodeBinding:
    """Immutable digest/layout view of one already validated v3 pair."""

    pair_sha256: str
    public_payload_sha256: str
    privileged_payload_sha256: str
    episode_offsets: np.ndarray
    episode_ids: np.ndarray
    state_time: np.ndarray
    public_history_sha256: np.ndarray
    base_production_admissible: bool
    base_schema_sha256: str = ""
    _factory_token: InitVar[object | None] = None

    def __post_init__(self, _factory_token: object | None) -> None:
        if _factory_token is not _BINDING_FACTORY_TOKEN:
            raise RecoverabilitySchemaV4Error(
                "BaseEpisodeBinding is factory-only; use bind_v3_pair"
            )
        if type(self.base_production_admissible) is not bool:
            raise RecoverabilitySchemaV4Error(
                "base production_admissible binding must be Boolean"
            )
        for name in ("pair_sha256", "public_payload_sha256", "privileged_payload_sha256"):
            _sha(getattr(self, name), name)
        expected_schema = V3.schema_sha256()
        if not self.base_schema_sha256:
            object.__setattr__(self, "base_schema_sha256", expected_schema)
        _sha(self.base_schema_sha256, "base_schema_sha256")
        if self.base_schema_sha256 != expected_schema:
            raise RecoverabilitySchemaV4Error("base schema is not immutable episode schema v3")
        offsets = np.ascontiguousarray(np.asarray(self.episode_offsets).copy())
        if offsets.dtype != np.dtype(np.uint32) or offsets.ndim != 1 or offsets.size < 2:
            raise RecoverabilitySchemaV4Error("base episode offsets are invalid")
        if int(offsets[0]) != 0 or np.any(offsets[1:] <= offsets[:-1]):
            raise RecoverabilitySchemaV4Error("base episode offsets are not strict/no-padding")
        transitions = int(offsets[-1])
        episodes = offsets.size - 1
        ids = np.ascontiguousarray(np.asarray(self.episode_ids).copy())
        times = np.ascontiguousarray(np.asarray(self.state_time).copy())
        histories = np.ascontiguousarray(np.asarray(self.public_history_sha256).copy())
        _array(ids, np.uint8, (episodes, 32), "base episode_ids")
        _array(times, np.uint16, (transitions,), "base state_time")
        _array(histories, np.uint8, (transitions, 2, 32), "base public history")
        if np.any(times > L.EPISODE_HORIZON):
            raise RecoverabilitySchemaV4Error(
                "base state_time exceeds the interval-v4 ordinal ABI"
            )
        if len({bytes(row) for row in ids}) != episodes:
            raise RecoverabilitySchemaV4Error("base episode IDs are not unique")
        for value in (offsets, ids, times, histories):
            value.flags.writeable = False
        object.__setattr__(self, "episode_offsets", offsets)
        object.__setattr__(self, "episode_ids", ids)
        object.__setattr__(self, "state_time", times)
        object.__setattr__(self, "public_history_sha256", histories)

    @property
    def transition_count(self) -> int:
        return int(self.episode_offsets[-1])

    @property
    def episode_count(self) -> int:
        return self.episode_offsets.size - 1

    @property
    def public_history_root_sha256(self) -> str:
        return _digest_array(self.public_history_sha256)

    @property
    def episode_layout_sha256(self) -> str:
        return CF.array_payload_sha256(
            {
                "episode_ids": self.episode_ids,
                "episode_offsets": self.episode_offsets,
                "state_time": self.state_time,
            }
        )


def assert_factory_binding(binding: BaseEpisodeBinding) -> None:
    """Reject direct, copied, deserialized, or object-new binding forgeries."""

    if type(binding) is not BaseEpisodeBinding or binding not in _SEALED_BINDINGS:
        raise RecoverabilitySchemaV4Error(
            "base binding is not sealed by bind_v3_pair in this process"
        )


def bind_v3_pair(
    public: Mapping[str, Any], privileged: Mapping[str, Any]
) -> BaseEpisodeBinding:
    """Validate an immutable v3 pair, then derive its public-only v4 binding."""

    try:
        public_metadata = CF.decode_metadata(np.asarray(public["metadata_json"]))
    except (KeyError, CF.CorpusFormatError, TypeError, ValueError) as error:
        raise RecoverabilitySchemaV4Error(f"cannot decode base v3 metadata: {error}") from error
    production = public_metadata.get("production_admissible")
    if type(production) is not bool:
        raise RecoverabilitySchemaV4Error("base v3 production_admissible flag is invalid")
    try:
        validate_terminal_outcome_policy(
            public["terminated"], public["truncated"], public["winner"]
        )
    except KeyError as error:
        raise RecoverabilitySchemaV4Error(
            f"base v3 terminal member is missing: {error.args[0]}"
        ) from error
    try:
        V3.validate_pair(public, privileged, require_complete_labels=production)
    except V3.EpisodeSchemaError as error:
        raise RecoverabilitySchemaV4Error(f"base v3 pair is invalid: {error}") from error
    offsets = np.asarray(public["episode_offsets"])
    ids = np.asarray(public["episode_ids"])
    state_time = np.asarray(privileged["state_time"])
    wire_turn = np.asarray(public["wire_turn"])
    if not np.array_equal(
        wire_turn, np.broadcast_to(state_time[:, None], wire_turn.shape)
    ):
        raise RecoverabilitySchemaV4Error(
            "base public wire_turn differs from privileged state_time"
        )
    histories = public_history_hashes(public, episode_offsets=offsets, episode_ids=ids)
    binding = BaseEpisodeBinding(
        pair_sha256=public_metadata["pair_sha256"],
        public_payload_sha256=CF.array_payload_sha256(public),
        privileged_payload_sha256=CF.array_payload_sha256(privileged),
        episode_offsets=offsets,
        episode_ids=ids,
        state_time=state_time,
        public_history_sha256=histories,
        base_production_admissible=production,
        base_schema_sha256=V3.schema_sha256(),
        _factory_token=_BINDING_FACTORY_TOKEN,
    )
    _SEALED_BINDINGS.add(binding)
    return binding


def _point_episode(binding: BaseEpisodeBinding) -> np.ndarray:
    result = np.empty((binding.transition_count,), dtype=np.int64)
    for episode, (start_u, stop_u) in enumerate(
        zip(binding.episode_offsets[:-1], binding.episode_offsets[1:])
    ):
        result[int(start_u) : int(stop_u)] = episode
    return result


def _validate_journal_binding(binding: BaseEpisodeBinding, journal: I4.ProofJournal) -> None:
    if not isinstance(journal, I4.ProofJournal):
        raise RecoverabilitySchemaV4Error("sidecar requires a canonical v4 proof journal")
    if len(journal.entries) != 2 * binding.transition_count:
        raise RecoverabilitySchemaV4Error("proof journal does not cover every transition and seat")
    point_episode = _point_episode(binding)
    for transition in range(binding.transition_count):
        episode = int(point_episode[transition])
        start = int(binding.episode_offsets[episode])
        episode_id = bytes(binding.episode_ids[episode]).hex()
        for seat in range(2):
            entry = journal.entries[2 * transition + seat]
            expected = {
                "point_ordinal": 2 * transition + seat,
                "transition_index": transition,
                "episode_step": transition - start,
                "state_time": int(binding.state_time[transition]),
                "defender_seat": seat,
                "episode_id_sha256": episode_id,
                "public_history_sha256": bytes(
                    binding.public_history_sha256[transition, seat]
                ).hex(),
            }
            for name, value in expected.items():
                if getattr(entry, name) != value:
                    raise RecoverabilitySchemaV4Error(
                        f"proof journal {name} differs from base pair at ({transition},{seat})"
                    )


def _payload_without_metadata(
    binding: BaseEpisodeBinding, journal: I4.ProofJournal
) -> dict[str, np.ndarray]:
    _validate_journal_binding(binding, journal)
    transitions = binding.transition_count
    point_shape = (transitions, 2)
    lower = np.empty(point_shape, dtype=np.uint8)
    upper = np.empty(point_shape, dtype=np.uint8)
    lower_valid = np.empty(point_shape, dtype=np.uint8)
    upper_valid = np.empty(point_shape, dtype=np.uint8)
    integrity = np.empty(point_shape, dtype=np.uint8)
    proof_hashes: list[str] = []
    for transition in range(transitions):
        for seat in range(2):
            entry = journal.entries[2 * transition + seat]
            lower[transition, seat] = np.uint8(entry.lower_recoverable)
            upper[transition, seat] = np.uint8(entry.upper_recoverable)
            lower_valid[transition, seat] = np.uint8(entry.lower_search.search_valid)
            upper_valid[transition, seat] = np.uint8(entry.upper_search.search_valid)
            integrity[transition, seat] = np.uint8(entry.integrity_valid)
            proof_hashes.append(entry.entry_sha256)
    suffix = I4.suffix_intervals(
        episode_offsets=binding.episode_offsets,
        state_time=binding.state_time,
        lower_recoverable=lower,
        upper_recoverable=upper,
        interval_integrity_valid=integrity,
    )
    return {
        "episode_offsets": binding.episode_offsets.copy(),
        "episode_ids": binding.episode_ids.copy(),
        "public_history_sha256": binding.public_history_sha256.copy(),
        "proof_entry_sha256": _hex_array(proof_hashes, point_shape),
        "recoverable_lower": lower,
        "recoverable_upper": upper,
        "recoverable_lower_search_valid": lower_valid,
        "recoverable_upper_search_valid": upper_valid,
        "recoverability_interval_integrity_valid": integrity,
        **suffix,
    }


def _metadata(binding: BaseEpisodeBinding, journal: I4.ProofJournal) -> dict[str, Any]:
    return {
        "actor_input_abi_version": ACTOR_INPUT_ABI_VERSION,
        "actor_input_members": list(ACTOR_INPUT_MEMBERS),
        "base_pair_sha256": binding.pair_sha256,
        "base_production_admissible": binding.base_production_admissible,
        "base_privileged_payload_sha256": binding.privileged_payload_sha256,
        "base_public_payload_sha256": binding.public_payload_sha256,
        "base_schema_sha256": binding.base_schema_sha256,
        "contract_sha256": journal.provider_contract_sha256,
        "episode_count": binding.episode_count,
        "episode_layout_sha256": binding.episode_layout_sha256,
        "format": FORMAT,
        "kind": "privileged-recoverability-interval",
        "no_padding": True,
        "oracle_id": journal.oracle_id,
        "proof_journal_sha256": journal.journal_sha256,
        "provider_contract_sha256": journal.provider_contract_sha256,
        "public_history_root_sha256": binding.public_history_root_sha256,
        "schema_profile": SCHEMA_PROFILE,
        "schema_sha256": schema_sha256(),
        "terminal_outcome_policy": TERMINAL_OUTCOME_POLICY,
        "transition_count": binding.transition_count,
        "version": VERSION,
    }


def build_sidecar(
    binding: BaseEpisodeBinding, journal: I4.ProofJournal
) -> dict[str, np.ndarray]:
    """Materialize a deterministic v4 sidecar from an authenticated journal."""

    assert_factory_binding(binding)
    assert_actor_input_exclusion(ACTOR_INPUT_MEMBERS)
    payload = _payload_without_metadata(binding, journal)
    result = {"metadata_json": CF.metadata_array(_metadata(binding, journal)), **payload}
    validate_sidecar(result, binding=binding, journal=journal, require_integrity=False)
    return result


def validate_sidecar(
    arrays: Mapping[str, Any],
    *,
    binding: BaseEpisodeBinding,
    journal: I4.ProofJournal,
    require_integrity: bool,
) -> dict[str, Any]:
    """Validate exact sidecar members, base binding, proof replay, and suffixes."""

    if not isinstance(arrays, Mapping) or set(arrays) != set(REQUIRED):
        actual = set(arrays) if isinstance(arrays, Mapping) else set()
        raise RecoverabilitySchemaV4Error(
            f"sidecar members mismatch; missing={sorted(set(REQUIRED) - actual)}, "
            f"extra={sorted(actual - set(REQUIRED))}"
        )
    assert_factory_binding(binding)
    try:
        metadata = CF.decode_metadata(np.asarray(arrays["metadata_json"]))
    except (CF.CorpusFormatError, TypeError, ValueError) as error:
        raise RecoverabilitySchemaV4Error(f"invalid sidecar metadata: {error}") from error
    if set(metadata) != set(METADATA_FIELDS):
        raise RecoverabilitySchemaV4Error("sidecar metadata fields mismatch")
    expected_metadata = _metadata(binding, journal)
    if metadata != expected_metadata:
        differing = sorted(
            name for name in METADATA_FIELDS if metadata.get(name) != expected_metadata[name]
        )
        raise RecoverabilitySchemaV4Error(
            f"sidecar metadata binding mismatch: {differing}"
        )
    assert_actor_input_exclusion(metadata["actor_input_members"])
    expected = _payload_without_metadata(binding, journal)
    transitions = binding.transition_count
    for name in ("episode_offsets", "episode_ids"):
        actual = np.asarray(arrays[name])
        if actual.dtype != expected[name].dtype or actual.shape != expected[name].shape or not np.array_equal(actual, expected[name]):
            raise RecoverabilitySchemaV4Error(f"sidecar {name} differs from base pair")
    for name, dtype in HASH_DTYPES.items():
        actual = _array(arrays[name], dtype, expected[name].shape, name)
        if not np.array_equal(actual, expected[name]):
            raise RecoverabilitySchemaV4Error(f"sidecar {name} digest binding mismatch")
    point_shape = (transitions, 2)
    for name, dtype in POINT_DTYPES.items():
        actual = _array(arrays[name], dtype, point_shape, name)
        if dtype == np.dtype(np.uint8):
            _binary(actual, name)
        if not np.array_equal(actual, expected[name]):
            raise RecoverabilitySchemaV4Error(f"sidecar {name} differs from proof replay")
    lower = np.asarray(arrays["recoverable_lower"])
    upper = np.asarray(arrays["recoverable_upper"])
    if np.any(lower > upper):
        raise RecoverabilitySchemaV4Error("sidecar point interval is inverted")
    jlo = np.asarray(arrays["latest_recoverable_tick_lower"])
    jhi = np.asarray(arrays["latest_recoverable_tick_upper"])
    exact = np.asarray(arrays["latest_recoverable_tick_exact"])
    exact_valid = np.asarray(arrays["latest_recoverable_tick_exact_valid"], dtype=bool)
    suffix_valid = np.asarray(
        arrays["recoverability_suffix_integrity_valid"], dtype=bool
    )
    if np.any(jlo > jhi):
        raise RecoverabilitySchemaV4Error("sidecar suffix interval is inverted")
    if not np.array_equal(exact_valid, suffix_valid & (jlo == jhi)):
        raise RecoverabilitySchemaV4Error(
            "exact-valid mask must hold iff the valid suffix interval collapses"
        )
    if np.any(exact[~exact_valid] != I4.BOTTOM) or np.any(exact[exact_valid] != jlo[exact_valid]) or np.any(jlo[exact_valid] != jhi[exact_valid]):
        raise RecoverabilitySchemaV4Error("exact scalar exists outside a valid interval collapse")
    integrity = np.asarray(arrays["recoverability_interval_integrity_valid"])
    if require_integrity and np.any(integrity != 1):
        raise RecoverabilitySchemaV4Error("production integrity requires every inclusion proof")
    return {
        "actor_turns": 2 * transitions,
        "base_production_admissible": binding.base_production_admissible,
        "episode_count": binding.episode_count,
        "integrity_valid_points": int(np.count_nonzero(integrity)),
        "pair_sha256": binding.pair_sha256,
        "point_count": 2 * transitions,
        "proof_journal_sha256": journal.journal_sha256,
        "transition_count": transitions,
    }


__all__ = [
    "ACTOR_INPUT_ABI_VERSION",
    "ACTOR_INPUT_MEMBERS",
    "BaseEpisodeBinding",
    "FORMAT",
    "HASH_DTYPES",
    "METADATA_FIELDS",
    "POINT_DTYPES",
    "REQUIRED",
    "RecoverabilitySchemaV4Error",
    "SCHEMA_PROFILE",
    "TERMINAL_OUTCOME_POLICY",
    "VERSION",
    "assert_actor_input_exclusion",
    "assert_factory_binding",
    "bind_v3_pair",
    "build_sidecar",
    "public_history_hashes",
    "schema_manifest",
    "schema_sha256",
    "validate_terminal_outcome_policy",
    "validate_sidecar",
]
