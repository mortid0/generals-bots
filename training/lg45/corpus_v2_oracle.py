"""Versioned counterfactual-oracle boundary for LG-45 production labels.

The corpus pipeline is allowed to know *how* to persist and validate an oracle
certificate, but it must not silently substitute a route heuristic for bounded
counterfactual search.  Implementations therefore expose an immutable ID whose
suffix is the SHA-256 of their pinned source/configuration descriptor.

``AbsentCounterfactualOracle`` is the only engineering fallback.  It emits
canonical unknown values with false validity masks and can never satisfy the
production admission contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_admission as A
from training.lg45 import corpus_v2_labels as L


ORACLE_INTERFACE_FORMAT = "lg45-counterfactual-oracle-interface"
ORACLE_INTERFACE_VERSION = 1


class OracleContractError(ValueError):
    """An oracle implementation or certificate violates the pinned ABI."""


@dataclass(frozen=True)
class CounterfactualCertificates:
    """Per-state, per-seat bounded-continuation certificates."""

    recoverable: np.ndarray
    valid: np.ndarray


@runtime_checkable
class CounterfactualOracle(Protocol):
    """Explicit interface implemented by a versioned bounded search oracle."""

    @property
    def oracle_id(self) -> str:
        """Return ``<versioned-name>:<64 lowercase hex source/config hash>``."""

    def certify_episode(
        self, episode: Mapping[str, Any]
    ) -> CounterfactualCertificates:
        """Certify one or more complete chronological episode streams."""


def oracle_interface_manifest() -> dict[str, Any]:
    """Return the stable, JSON-native interface descriptor."""

    return {
        "certificate_axes": ["time", "lane", "seat"],
        "certificate_dtypes": {
            "recoverable": "|b1",
            "valid": "|b1",
        },
        "format": ORACLE_INTERFACE_FORMAT,
        "requirements": {
            "complete_episode_boundary": True,
            "every_state_certified_for_production": True,
            "manifest_bound_implementation": True,
            "route_heuristic_is_not_a_certificate": True,
        },
        "version": ORACLE_INTERFACE_VERSION,
    }


def oracle_interface_sha256() -> str:
    return CF.sha256_bytes(CF.canonical_json(oracle_interface_manifest()))


def validate_oracle_id(oracle_id: Any, *, allow_absent: bool) -> str:
    if oracle_id == A.ORACLE_ABSENT:
        if allow_absent:
            return A.ORACLE_ABSENT
        raise OracleContractError("production requires a versioned counterfactual oracle")
    if not isinstance(oracle_id, str) or A.ORACLE_ID_RE.fullmatch(oracle_id) is None:
        raise OracleContractError(
            "oracle_id must be <versioned-name>:<64 lowercase hex>"
        )
    return oracle_id


def _episode_shape(episode: Mapping[str, Any]) -> tuple[int, int, int]:
    required = {
        "episode_sequence",
        "state_time",
        "terminated",
        "truncated",
    }
    missing = required - set(episode)
    if missing:
        raise OracleContractError(f"oracle episode is missing {sorted(missing)}")
    sequence = np.asarray(episode["episode_sequence"])
    state_time = np.asarray(episode["state_time"])
    terminated = np.asarray(episode["terminated"], dtype=bool)
    truncated = np.asarray(episode["truncated"], dtype=bool)
    if sequence.ndim != 2 or state_time.shape != sequence.shape:
        raise OracleContractError(
            "oracle episode sequence/time must have shape (T,B)"
        )
    if terminated.shape != sequence.shape or truncated.shape != sequence.shape:
        raise OracleContractError("oracle boundary flags must have shape (T,B)")
    if np.any(terminated & truncated):
        raise OracleContractError("a transition cannot terminate and truncate")
    return sequence.shape + (2,)


class AbsentCounterfactualOracle:
    """Canonical non-production oracle used for engineering-only corpora."""

    oracle_id = A.ORACLE_ABSENT

    def certify_episode(
        self, episode: Mapping[str, Any]
    ) -> CounterfactualCertificates:
        shape = _episode_shape(episode)
        return CounterfactualCertificates(
            recoverable=np.zeros(shape, dtype=bool),
            valid=np.zeros(shape, dtype=bool),
        )


def recoverability_targets(
    oracle: CounterfactualOracle,
    episode: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Validate an oracle result and reduce it to the corpus target ABI.

    The supplied streams must end every episode run they contain.  This is
    enforced again by :func:`corpus_v2_labels.recoverability_labels` for a real
    oracle.  The absent engineering oracle has a dedicated canonical path
    because that reducer intentionally rejects placeholder IDs.
    """

    if not isinstance(oracle, CounterfactualOracle):
        raise OracleContractError("oracle does not implement CounterfactualOracle")
    oracle_id = validate_oracle_id(oracle.oracle_id, allow_absent=True)
    shape = _episode_shape(episode)
    certificate = oracle.certify_episode(episode)
    if not isinstance(certificate, CounterfactualCertificates):
        raise OracleContractError(
            "oracle must return CounterfactualCertificates"
        )
    recoverable = np.asarray(certificate.recoverable)
    valid = np.asarray(certificate.valid)
    if recoverable.shape != shape or valid.shape != shape:
        raise OracleContractError(f"oracle certificates must have shape {shape}")
    if recoverable.dtype != np.dtype(bool) or valid.dtype != np.dtype(bool):
        raise OracleContractError("oracle certificates must use bool dtype")
    if np.any(recoverable & ~valid):
        raise OracleContractError(
            "an invalid oracle certificate cannot assert recoverability"
        )
    if oracle_id == A.ORACLE_ABSENT:
        if np.any(recoverable) or np.any(valid):
            raise OracleContractError(
                "the absent oracle must emit only invalid negative certificates"
            )
        return {
            "latest_recoverable_tick": np.full(
                shape, L.RECOVERABLE_UNKNOWN, dtype=np.uint16
            ),
            "latest_recoverable_tick_valid": np.zeros(shape, dtype=np.uint8),
        }
    boundaries = np.asarray(episode["terminated"], dtype=bool) | np.asarray(
        episode["truncated"], dtype=bool
    )
    try:
        return L.recoverability_labels(
            episode["episode_sequence"],
            episode["state_time"],
            recoverable,
            valid,
            boundaries,
            oracle_id=oracle_id,
        )
    except L.LabelContractError as error:
        raise OracleContractError(str(error)) from error
