"""Ideal competition-sampler support certificates for engineering oracles.

This module defines a new normative initial prior only for the experimental
recoverability-interval path. It does not reinterpret production binary-v3
labels or admission.

The prior treats integer draws and Bernoulli as independent full-support
discrete variables, and each Gumbel vector as independent ideal continuous
variables with positive density on all of R. A certificate proves that a
post-castle-strip initial state is produced by a positive-measure set of those
ideal draws. It does not prove membership in JAX's finite PRNG-key image, an
arbitrary all-rule board set, or a finite board pool.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_generals_oracle as G
from training.lg45 import corpus_v2_public_witness as W


FORMAT = "lg45-competition-sampler-support-certificate"
VERSION = 1
PRIOR_FORMAT = "lg45-competition-sampler-support-prior"
PRIOR_VERSION = 1
PRIOR_NAME = "competition-sampler-support-v1"
REJECTED_PRIORS = (
    "all-rule-valid-initial-boards",
    "finite-deterministic-jax-prng-key-image",
    "finite-public-or-private-board-pool",
)


class SamplerSupportError(ValueError):
    """A state/certificate pair is outside the bound sampler support."""


@dataclass(frozen=True)
class SamplerConfig:
    min_height: int
    max_height: int
    min_width: int
    max_width: int
    pad_to: int
    mountain_density_min: float
    mountain_density_max: float
    min_castles: int
    max_castles: int
    castle_value_min: int
    castle_value_max: int
    min_generals_distance: int
    max_generals_distance: int | None
    spawn_candidates: int
    spawn_room_radius: int
    spawn_room_tolerance: int

    def __post_init__(self) -> None:
        positive = (
            self.min_height,
            self.max_height,
            self.min_width,
            self.max_width,
            self.pad_to,
            self.min_castles,
            self.max_castles,
            self.castle_value_min,
            self.castle_value_max,
            self.spawn_candidates,
        )
        if any(type(value) is not int or value <= 0 for value in positive):
            raise ValueError("sampler dimensions/counts must be positive integers")
        if (
            self.min_height > self.max_height
            or self.min_width > self.max_width
            or self.pad_to < max(self.max_height, self.max_width)
            or self.min_castles > self.max_castles
            or self.castle_value_min >= self.castle_value_max
            or not 0 <= self.mountain_density_min <= self.mountain_density_max < 1
            or type(self.min_generals_distance) is not int
            or self.min_generals_distance < 0
            or (
                self.max_generals_distance is not None
                and (
                    type(self.max_generals_distance) is not int
                    or self.max_generals_distance < self.min_generals_distance
                )
            )
            or type(self.spawn_room_radius) is not int
            or self.spawn_room_radius < 0
            or type(self.spawn_room_tolerance) is not int
            or self.spawn_room_tolerance < 0
        ):
            raise ValueError("sampler configuration is inconsistent")

    def descriptor(self) -> dict[str, Any]:
        return {
            "castle_value_range_half_open": [
                self.castle_value_min,
                self.castle_value_max,
            ],
            "grid_height_range_inclusive": [self.min_height, self.max_height],
            "grid_width_range_inclusive": [self.min_width, self.max_width],
            "max_generals_distance": self.max_generals_distance,
            "min_generals_distance": self.min_generals_distance,
            "mountain_density_range_inclusive": [
                self.mountain_density_min,
                self.mountain_density_max,
            ],
            "num_castles_range_inclusive": [self.min_castles, self.max_castles],
            "pad_to": self.pad_to,
            "spawn_candidates": self.spawn_candidates,
            "spawn_room_radius": self.spawn_room_radius,
            "spawn_room_tolerance": self.spawn_room_tolerance,
        }


COMPETITION_CONFIG = SamplerConfig(
    min_height=18,
    max_height=21,
    min_width=18,
    max_width=21,
    pad_to=21,
    mountain_density_min=0.24,
    mountain_density_max=0.26,
    min_castles=9,
    max_castles=11,
    castle_value_min=20,
    castle_value_max=26,
    min_generals_distance=17,
    max_generals_distance=None,
    spawn_candidates=8,
    spawn_room_radius=7,
    spawn_room_tolerance=5,
)


def _sources() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    names = (
        "generals/core/env.py",
        "generals/core/game.py",
        "generals/core/grid.py",
        "generals/modifiers/build_castles.py",
        "training/lg45/corpus_v2_generals_oracle.py",
        "training/lg45/corpus_v2_public_witness.py",
        "training/lg45/corpus_v2_sampler_support.py",
    )
    return {name: CF.file_sha256(root / name) for name in names}


def sampler_prior_manifest(
    config: SamplerConfig = COMPETITION_CONFIG,
) -> dict[str, Any]:
    config_descriptor = config.descriptor()
    config_sha256 = CF.sha256_bytes(CF.canonical_json(config_descriptor))
    game_manifest = G.exact_game_manifest()
    descriptor = {
        "accepted_prior": PRIOR_NAME,
        "castle_strip": "generated neutral castles become plain passable cells",
        "config": config_descriptor,
        "config_sha256": config_sha256,
        "format": PRIOR_FORMAT,
        "gumbel_semantics": (
            "independent ideal continuous variables with positive density on R; "
            "a requested strict finite ordering denotes a positive-measure event"
        ),
        "integer_and_bernoulli_semantics": (
            "independent draws; every configured integer and both swap bits have "
            "positive probability"
        ),
        "prng_key_or_pool_membership_claimed": False,
        "rejected_priors": list(REJECTED_PRIORS),
        "rules_sha256": game_manifest["manifest_sha256"],
        "source_sha256": _sources(),
        "support_semantics": (
            "positive-probability discrete board outcome under the idealized "
            "independent random primitives of the bound competition generator"
        ),
        "version": PRIOR_VERSION,
    }
    prior_sha256 = CF.sha256_bytes(CF.canonical_json(descriptor))
    return {
        **descriptor,
        "prior_id": f"{PRIOR_NAME}:{prior_sha256}",
        "prior_sha256": prior_sha256,
    }


def _coordinate(value: Any, *, name: str) -> tuple[int, int]:
    if type(value) not in (tuple, list) or len(value) != 2:
        raise SamplerSupportError(f"{name} must be a coordinate pair")
    if any(type(item) is not int for item in value):
        raise SamplerSupportError(f"{name} coordinates must be integers")
    return int(value[0]), int(value[1])


@dataclass(frozen=True)
class SamplerSupportCertificate:
    """Small positive-measure witness; all other latent values are derived."""

    stripped_castle_cells: tuple[tuple[int, int], ...]
    ordered_spawn_candidates: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        castles = tuple(
            _coordinate(value, name="stripped castle")
            for value in self.stripped_castle_cells
        )
        candidates = tuple(
            _coordinate(value, name="spawn candidate")
            for value in self.ordered_spawn_candidates
        )
        if castles != tuple(sorted(castles)) or len(set(castles)) != len(castles):
            raise SamplerSupportError(
                "stripped castle cells must be unique canonical row-major order"
            )
        if len(set(candidates)) != len(candidates):
            raise SamplerSupportError("spawn candidates must be unique and ordered")
        object.__setattr__(self, "stripped_castle_cells", castles)
        object.__setattr__(self, "ordered_spawn_candidates", candidates)

    def descriptor(self) -> dict[str, Any]:
        return {
            "format": FORMAT,
            "ordered_spawn_candidates": [
                list(value) for value in self.ordered_spawn_candidates
            ],
            "stripped_castle_cells": [
                list(value) for value in self.stripped_castle_cells
            ],
            "version": VERSION,
        }

    @property
    def certificate_sha256(self) -> str:
        return CF.sha256_bytes(CF.canonical_json(self.descriptor()))


def _scalar_int(value: Any, name: str) -> int:
    array = np.asarray(value)
    if array.shape != () or array.dtype.kind not in "iu":
        raise SamplerSupportError(f"{name} must be an integer scalar")
    return int(array)


def _initial_truth(
    continuation: G.CompetitionContinuationState,
    config: SamplerConfig,
) -> dict[str, Any]:
    if not isinstance(continuation, G.CompetitionContinuationState):
        raise SamplerSupportError("certificate state has the wrong exact-state type")
    state = continuation.state
    arrays = {
        "armies": np.asarray(state.armies),
        "castles": np.asarray(state.castles),
        "general_positions": np.asarray(state.general_positions),
        "generals": np.asarray(state.generals),
        "grid_dims": np.asarray(state.grid_dims),
        "mountains": np.asarray(state.mountains),
        "ownership": np.asarray(state.ownership),
        "ownership_neutral": np.asarray(state.ownership_neutral),
        "passable": np.asarray(state.passable),
    }
    canvas = (config.pad_to, config.pad_to)
    if arrays["armies"].shape != canvas:
        raise SamplerSupportError("initial state canvas differs from prior padding")
    if (
        arrays["castles"].shape != canvas
        or arrays["generals"].shape != canvas
        or arrays["mountains"].shape != canvas
        or arrays["passable"].shape != canvas
        or arrays["ownership_neutral"].shape != canvas
        or arrays["ownership"].shape != (2, *canvas)
        or arrays["general_positions"].shape != (2, 2)
        or arrays["grid_dims"].shape != (2,)
    ):
        raise SamplerSupportError("initial state arrays have inconsistent shapes")
    if any(
        arrays[name].dtype != np.dtype(bool)
        for name in (
            "castles",
            "generals",
            "mountains",
            "ownership",
            "ownership_neutral",
            "passable",
        )
    ) or any(
        arrays[name].dtype != np.dtype(np.int32)
        for name in ("armies", "general_positions", "grid_dims")
    ):
        raise SamplerSupportError("initial state arrays have incompatible dtypes")
    height, width = (int(value) for value in arrays["grid_dims"])
    if not (
        config.min_height <= height <= config.max_height
        and config.min_width <= width <= config.max_width
    ):
        raise SamplerSupportError("active dimensions leave the sampler prior")
    active = np.zeros(canvas, dtype=bool)
    active[:height, :width] = True
    mountains = arrays["mountains"]
    passable = arrays["passable"]
    if not np.array_equal(passable, active & ~mountains):
        raise SamplerSupportError("passability is not active non-mountain topology")
    if np.any(~active & ~mountains):
        raise SamplerSupportError("padding is not entirely mountain")
    if np.any(arrays["castles"]):
        raise SamplerSupportError("competition initial state retains a neutral castle")
    positions = arrays["general_positions"].astype(np.int64)
    expected_generals = np.zeros(canvas, dtype=bool)
    expected_ownership = np.zeros((2, *canvas), dtype=bool)
    for seat, (row, column) in enumerate(positions):
        if not (0 <= row < height and 0 <= column < width):
            raise SamplerSupportError("general leaves the active rectangle")
        if mountains[row, column]:
            raise SamplerSupportError("general occupies a played mountain")
        expected_generals[row, column] = True
        expected_ownership[seat, row, column] = True
    if int(np.count_nonzero(expected_generals)) != 2:
        raise SamplerSupportError("initial generals are not distinct")
    expected_armies = expected_generals.astype(np.int64)
    expected_neutral = passable & ~expected_generals
    if (
        not np.array_equal(arrays["generals"], expected_generals)
        or not np.array_equal(arrays["ownership"], expected_ownership)
        or not np.array_equal(arrays["ownership_neutral"], expected_neutral)
        or not np.array_equal(arrays["armies"].astype(np.int64), expected_armies)
    ):
        raise SamplerSupportError("state is not a canonical two-general initial state")
    if (
        _scalar_int(state.time, "state time") != 0
        or _scalar_int(state.winner, "state winner") != -1
        or _scalar_int(state.pool_idx, "state pool index") != 0
        or any(
            np.asarray(value).dtype != np.dtype(np.int32)
            for value in (state.time, state.winner, state.pool_idx)
        )
        or continuation.terminal is not False
        or type(continuation.terminal_winner) is not int
        or continuation.terminal_winner != -1
    ):
        raise SamplerSupportError("initial terminal/time status is invalid")
    return {
        **arrays,
        "active": active,
        "height": height,
        "positions": positions,
        "width": width,
    }


def _distance_field(passable: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    height, width = passable.shape
    sentinel = height * width
    distance = np.full((height, width), sentinel, dtype=np.int32)
    if not passable[start]:
        return distance
    distance[start] = 0
    queue = deque([start])
    while queue:
        row, column = queue.popleft()
        candidate = int(distance[row, column]) + 1
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = row + dr, column + dc
            if (
                0 <= rr < height
                and 0 <= cc < width
                and passable[rr, cc]
                and candidate < distance[rr, cc]
            ):
                distance[rr, cc] = candidate
                queue.append((rr, cc))
    return distance


def _room_field(passable: np.ndarray, radius: int) -> np.ndarray:
    height, width = passable.shape
    result = np.zeros((height, width), dtype=np.int32)
    for row, column in np.ndindex(passable.shape):
        if passable[row, column]:
            distance = _distance_field(passable, (row, column))
            result[row, column] = int(
                np.count_nonzero((distance <= radius) & passable) - 1
            )
    return result


def _dilate4(mask: np.ndarray) -> np.ndarray:
    result = mask.copy()
    result[:-1] |= mask[1:]
    result[1:] |= mask[:-1]
    result[:, :-1] |= mask[:, 1:]
    result[:, 1:] |= mask[:, :-1]
    return result


def _support_geometry(
    truth: Mapping[str, Any],
    certificate: SamplerSupportCertificate,
    config: SamplerConfig,
) -> dict[str, Any]:
    height = int(truth["height"])
    width = int(truth["width"])
    area = height * width
    played_mountains = np.asarray(truth["mountains"][:height, :width], dtype=bool)
    passable = ~played_mountains
    castle_cells = certificate.stripped_castle_cells
    if not config.min_castles <= len(castle_cells) <= config.max_castles:
        raise SamplerSupportError("stripped castle count leaves configured support")
    castle_mask = np.zeros((height, width), dtype=bool)
    for row, column in castle_cells:
        if not (0 <= row < height and 0 <= column < width):
            raise SamplerSupportError("stripped castle leaves active rectangle")
        if played_mountains[row, column]:
            raise SamplerSupportError("stripped castle remains a played mountain")
        castle_mask[row, column] = True
    original_mountains = played_mountains | castle_mask
    minimum_mountains = math.floor(config.mountain_density_min * area)
    maximum_mountains = math.floor(config.mountain_density_max * area)
    mountain_count = int(np.count_nonzero(original_mountains))
    if not minimum_mountains <= mountain_count <= maximum_mountains:
        raise SamplerSupportError("reconstructed mountain count leaves density support")
    candidates = certificate.ordered_spawn_candidates
    if len(candidates) != config.spawn_candidates:
        raise SamplerSupportError("spawn candidate order has the wrong length")
    for row, column in candidates:
        if not (0 <= row < height and 0 <= column < width):
            raise SamplerSupportError("spawn candidate leaves active rectangle")
        if not passable[row, column]:
            raise SamplerSupportError("spawn candidate is not passable after carving")

    # Castle proximity changes finite logits, not which strict orderings have
    # positive measure under full-support independent Gumbels. Reconstruct it
    # anyway so this proof remains visibly tied to the six-dilation algorithm.
    near_castle = castle_mask.copy()
    for _ in range(6):
        near_castle = _dilate4(near_castle) & passable
    if near_castle.shape != passable.shape:
        raise AssertionError("castle dilation changed shape")

    fields = np.stack([_distance_field(passable, value) for value in candidates])
    sentinel = area
    reach = (fields < sentinel) & passable[None]
    if config.max_generals_distance is not None:
        reach &= fields <= config.max_generals_distance
    far = reach & (fields >= config.min_generals_distance)
    room = _room_field(passable, config.spawn_room_radius)
    candidate_room = np.asarray([room[value] for value in candidates], dtype=np.int32)
    room_gap = np.abs(room[None] - candidate_room[:, None, None])
    fair = far & (room_gap <= config.spawn_room_tolerance)
    order = np.arange(config.spawn_candidates, dtype=np.int64)
    has_fair = np.any(fair, axis=(1, 2))
    has_far = np.any(far, axis=(1, 2))
    best_gap = np.min(np.where(far, room_gap, area), axis=(1, 2))
    span = np.max(np.where(reach, fields, -1), axis=(1, 2))
    rank = has_fair.astype(np.int64) * 2 + has_far.astype(np.int64)
    score = rank * 100_000 - best_gap * 100 + span - order
    picked_index = int(np.argmax(score))
    first = candidates[picked_index]
    allowed = reach[picked_index]
    far_enough = far[picked_index]
    fair_enough = fair[picked_index]
    gaps_here = room_gap[picked_index]
    closest_gap = int(np.min(np.where(far_enough, gaps_here, area)))
    closest_far = far_enough & (gaps_here == closest_gap)
    maximum_span = int(np.max(np.where(allowed, fields[picked_index], -1)))
    farthest = allowed & (fields[picked_index] == maximum_span)
    if np.any(fair_enough):
        second_valid = fair_enough
        second_mode = "fair-and-far"
    elif np.any(far_enough):
        second_valid = closest_far
        second_mode = "closest-room-gap-far"
    else:
        second_valid = farthest
        second_mode = "farthest-reachable-fallback"
    return {
        "castle_count": len(castle_cells),
        "first": first,
        "mountain_count": mountain_count,
        "picked_index": picked_index,
        "second_mode": second_mode,
        "second_valid": second_valid,
    }


def validate_sampler_support(
    continuation: G.CompetitionContinuationState,
    certificate: SamplerSupportCertificate,
    *,
    config: SamplerConfig = COMPETITION_CONFIG,
) -> dict[str, Any]:
    """Return a canonical positive-measure attestation or fail closed."""

    if not isinstance(config, SamplerConfig):
        raise SamplerSupportError("sampler config has the wrong type")
    if not isinstance(certificate, SamplerSupportCertificate):
        raise SamplerSupportError("support certificate has the wrong type")
    truth = _initial_truth(continuation, config)
    geometry = _support_geometry(truth, certificate, config)
    positions = [tuple(int(value) for value in row) for row in truth["positions"]]
    first = geometry["first"]
    if first == positions[0]:
        swap = False
        second = positions[1]
    elif first == positions[1]:
        swap = True
        second = positions[0]
    else:
        raise SamplerSupportError("deterministically picked first general is absent")
    if not bool(geometry["second_valid"][second]):
        raise SamplerSupportError("second general is outside exact generator mask")
    prior = sampler_prior_manifest(config)
    state_sha256 = W.state_payload_sha256(continuation)
    descriptor = {
        "certificate_sha256": certificate.certificate_sha256,
        "derived": {
            "castle_count": geometry["castle_count"],
            "first_general": list(first),
            "mountain_count_before_carve": geometry["mountain_count"],
            "picked_candidate_index": geometry["picked_index"],
            "second_general": list(second),
            "second_selection_mode": geometry["second_mode"],
            "swap": swap,
        },
        "format": FORMAT,
        "positive_measure_proof": True,
        "prior_id": prior["prior_id"],
        "prior_sha256": prior["prior_sha256"],
        "rules_sha256": prior["rules_sha256"],
        "state_payload_sha256": state_sha256,
        "version": VERSION,
    }
    return {
        **descriptor,
        "attestation_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }


class CertifiedSamplerSupport:
    """Public-witness adapter over authenticated sampler certificates."""

    def __init__(
        self,
        records: Sequence[
            tuple[G.CompetitionContinuationState, SamplerSupportCertificate]
        ],
    ) -> None:
        if not records:
            raise SamplerSupportError("certified sampler support cannot be empty")
        prior = sampler_prior_manifest()
        attestations: dict[str, dict[str, Any]] = {}
        for state, certificate in records:
            attestation = validate_sampler_support(state, certificate)
            identity = attestation["state_payload_sha256"]
            if identity in attestations:
                raise SamplerSupportError("certified sampler state is duplicated")
            attestations[identity] = attestation
        self._attestations = attestations
        self._manifest_sha256 = prior["prior_sha256"]
        self._support_id = prior["prior_id"]

    @property
    def support_id(self) -> str:
        return self._support_id

    @property
    def manifest_sha256(self) -> str:
        return self._manifest_sha256

    def certify(self, state: G.CompetitionContinuationState) -> dict[str, Any]:
        identity = W.state_payload_sha256(state)
        try:
            return dict(self._attestations[identity])
        except KeyError as error:
            raise W.PublicWitnessError(
                "candidate state lacks a bound sampler-support certificate"
            ) from error


def build_sampler_witness_catalog(
    candidates: Sequence[W.HiddenTraceCandidate],
    *,
    defender_seat: int,
    defender_public_history: Sequence[Any],
    defender_actions: Sequence[Any],
    certified_support: CertifiedSamplerSupport,
    game: G.ExactCompetitionContinuationGame | None = None,
) -> W.VerifiedWitnessCatalog:
    """Bind exact public replay to the normative sampler-support prior."""

    return W.build_verified_witness_catalog(
        candidates,
        defender_seat=defender_seat,
        defender_public_history=defender_public_history,
        defender_actions=defender_actions,
        support=certified_support,
        game=game,
    )


__all__ = [
    "COMPETITION_CONFIG",
    "CertifiedSamplerSupport",
    "FORMAT",
    "PRIOR_FORMAT",
    "PRIOR_NAME",
    "PRIOR_VERSION",
    "REJECTED_PRIORS",
    "SamplerConfig",
    "SamplerSupportCertificate",
    "SamplerSupportError",
    "VERSION",
    "build_sampler_witness_catalog",
    "sampler_prior_manifest",
    "validate_sampler_support",
]
