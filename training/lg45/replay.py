"""Authenticated chronological replay access for LG-45 supervised training.

The compact corpus contains omniscient engine states.  This module permits
those states to exist only long enough to request a perspective-baked public
observation.  Every persistent input is then reconstructed sequentially via
the deployed wire, memory, and LG-45 history automata.

Epoch plans contain only authenticated ``(record, tick, symmetry)`` indices.
Training may build a disposable, digest-bound public-input cache by replaying
those indices chronologically; the compact trajectory remains authoritative.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from generals.core import game
from training import memory as M
from training import policy as P
from training import symmetry as S
from training import wire as W
from training.lg45 import history as H
from training.run4 import replay as R4


MATERIALIZE_SCAN_CHUNK = 256
MATERIALIZE_MAX_SLOTS = 32
SPLIT_FORMAT = R4.SPLIT_FORMAT
COMPACT_VERSION = R4.COMPACT_VERSION
PHASE_BOUNDS = R4.PHASE_BOUNDS
TRAINABLE_SPLITS = frozenset(("train", "development"))


class ReplayFormatError(ValueError):
    """An authenticated split or compact trajectory violated its contract."""


def canonical_json(value: Any) -> bytes:
    """Return the strict canonical JSON representation used in attestations."""

    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def file_sha256(path: str | os.PathLike[str]) -> str:
    return R4.file_sha256(path)


def phase_for_tick(tick: int) -> int:
    return R4.phase_for_tick(tick)


class SampleRef(NamedTuple):
    """One immutable sample selected from the authenticated base population."""

    record_index: int
    tick: int
    seat: int
    phase: int
    is_build: bool


class BCBatch(NamedTuple):
    """One reconstructed accelerator batch plus non-actor provenance."""

    inputs: H.LG45ActorInputs
    actions: jnp.ndarray
    outcomes: jnp.ndarray
    phases: jnp.ndarray
    is_build: jnp.ndarray
    record_indices: jnp.ndarray
    ticks: jnp.ndarray


@dataclass(frozen=True)
class EpochPlan:
    """A deterministic, digest-bound sequence of base indices and D4 choices."""

    epoch: int
    sample_indices: np.ndarray
    symmetries: np.ndarray
    phases: np.ndarray
    is_build: np.ndarray
    sha256: str

    def __len__(self) -> int:
        return int(self.sample_indices.size)

    def slice(self, start: int, count: int) -> tuple[np.ndarray, np.ndarray]:
        if type(start) is not int or type(count) is not int:
            raise TypeError("plan start/count must be Python integers")
        if start < 0 or count <= 0 or start + count > len(self):
            raise IndexError("batch slice lies outside the epoch plan")
        stop = start + count
        return self.sample_indices[start:stop], self.symmetries[start:stop]


def _plan_digest(
    epoch: int,
    sample_indices: np.ndarray,
    symmetries: np.ndarray,
    phases: np.ndarray,
    is_build: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    digest.update(canonical_json({"epoch": epoch, "samples": int(sample_indices.size)}))
    for value in (sample_indices, symmetries, phases, is_build):
        array = np.ascontiguousarray(value)
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(canonical_json(list(array.shape)))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _largest_remainder(total: int, weights: np.ndarray) -> np.ndarray:
    if total < 0:
        raise ValueError("allocation total must be nonnegative")
    weights = np.asarray(weights, np.float64)
    if weights.ndim != 1 or np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("allocation weights must be a finite nonnegative vector")
    if total == 0:
        return np.zeros(weights.shape, np.int64)
    if weights.sum() <= 0:
        raise ValueError("positive allocation requires positive weight")
    exact = total * weights / weights.sum()
    result = np.floor(exact).astype(np.int64)
    remainder = total - int(result.sum())
    order = np.lexsort((np.arange(weights.size), -(exact - result)))
    result[order[:remainder]] += 1
    return result


def _capped_allocation(
    total: int,
    weights: np.ndarray,
    minimum: np.ndarray,
    maximum: np.ndarray,
) -> np.ndarray:
    """Deterministically allocate an integer total within per-cell bounds."""

    minimum = np.asarray(minimum, np.int64)
    maximum = np.asarray(maximum, np.int64)
    weights = np.asarray(weights, np.float64)
    if minimum.shape != maximum.shape or minimum.shape != weights.shape:
        raise ValueError("allocation vectors must have identical shapes")
    if np.any(minimum < 0) or np.any(maximum < minimum):
        raise ValueError("allocation bounds are invalid")
    if total < int(minimum.sum()) or total > int(maximum.sum()):
        raise ValueError("requested allocation is outside available capacity")
    result = minimum.copy()
    remaining = total - int(result.sum())
    while remaining:
        capacity = maximum - result
        eligible = capacity > 0
        if not np.any(eligible):
            raise AssertionError("allocation capacity vanished")
        active_weights = np.where(eligible, weights, 0.0)
        if active_weights.sum() <= 0:
            active_weights = eligible.astype(np.float64)
        proposal = _largest_remainder(remaining, active_weights)
        proposal = np.minimum(proposal, capacity)
        added = int(proposal.sum())
        if added == 0:
            index = int(np.flatnonzero(eligible)[0])
            proposal[index] = 1
            added = 1
        result += proposal
        remaining -= added
    return result


def _draw_with_repeat_cap(
    pool: np.ndarray,
    count: int,
    repeat_cap: int,
    rng: np.random.Generator,
) -> np.ndarray:
    pool = np.asarray(pool, np.int64)
    if count < 0 or repeat_cap <= 0:
        raise ValueError("draw count/cap is invalid")
    if count > pool.size * repeat_cap:
        raise ValueError("stratum request exceeds the authenticated repeat cap")
    if count == 0:
        return np.empty((0,), np.int64)
    rounds = []
    remaining = count
    for _ in range(repeat_cap):
        if remaining == 0:
            break
        shuffled = rng.permutation(pool)
        take = min(remaining, pool.size)
        rounds.append(shuffled[:take])
        remaining -= take
    return np.concatenate(rounds).astype(np.int64, copy=False)


def _load_compact(path: Path) -> dict[str, Any]:
    try:
        return R4.load_compact(path)
    except (R4.ReplayFormatError, OSError, ValueError) as error:
        raise ReplayFormatError(str(error)) from error


def _validate_record(
    record: Mapping[str, Any], compact: Mapping[str, Any], split: str
) -> tuple[int, np.ndarray]:
    if record.get("split") != split:
        raise ReplayFormatError("internal split selection mismatch")
    seat = record.get("seat")
    if type(seat) is not int or seat not in (0, 1):
        raise ReplayFormatError("split record seat must be zero or one")
    labelled = np.asarray(compact["labelled"], bool)[:, seat]
    ticks = np.flatnonzero(labelled)
    # The final compact state has no successor action and is never trainable.
    if np.any(ticks >= len(compact["armies"]) - 1):
        raise ReplayFormatError("compact labels include a terminal state")
    declared = record.get("labelled_actions")
    if declared is not None and declared != int(ticks.size):
        raise ReplayFormatError("split record labelled-action count mismatch")
    if ticks.size:
        actions = np.asarray(compact["actions"], np.int32)[ticks, seat]
        kinds, counts = np.unique(actions[:, 0], return_counts=True)
        realized = {int(kind): int(count) for kind, count in zip(kinds, counts, strict=True)}
        declared_counts = record.get("action_type_counts")
        if declared_counts is not None:
            expected = {
                P.ENGINE_KIND_MOVE: int(declared_counts.get("move", -1)),
                P.ENGINE_KIND_PASS: int(declared_counts.get("pass", -1)),
                P.ENGINE_KIND_BUILD: int(declared_counts.get("build", -1)),
            }
            if any(realized.get(kind, 0) != count for kind, count in expected.items()):
                raise ReplayFormatError("split record action-type count mismatch")
    return seat, ticks.astype(np.int32, copy=False)


class AuthenticatedDataset:
    """Authenticated split index with on-demand chronological reconstruction."""

    def __init__(
        self,
        manifest_path: str | os.PathLike[str],
        *,
        expected_sha256: str,
        split: str = "train",
        extra_excluded_boards: Sequence[str] = (),
    ) -> None:
        if split not in TRAINABLE_SPLITS:
            raise ValueError(f"split must be one of {sorted(TRAINABLE_SPLITS)}")
        source = Path(manifest_path)
        if source.is_symlink() or not source.is_file():
            raise ReplayFormatError("split manifest must be a regular non-symlink file")
        if type(expected_sha256) is not str or len(expected_sha256) != 64:
            raise TypeError("expected split SHA-256 must be a 64-character string")
        actual_sha256 = file_sha256(source)
        if actual_sha256 != expected_sha256:
            raise ReplayFormatError("split manifest file digest mismatch")
        try:
            manifest = R4.load_split_manifest(
                source, extra_excluded_boards=extra_excluded_boards
            )
        except (R4.ReplayFormatError, OSError, ValueError, TypeError) as error:
            raise ReplayFormatError(str(error)) from error

        selected = [record for record in manifest["records"] if record.get("split") == split]
        if not selected:
            raise ReplayFormatError(f"authenticated split {split!r} is empty")

        records: list[dict[str, Any]] = []
        sample_record: list[int] = []
        sample_tick: list[int] = []
        sample_seat: list[int] = []
        sample_phase: list[int] = []
        sample_build: list[bool] = []
        verified: dict[str, str] = {}
        payload_identities = []
        for selected_index, record_value in enumerate(selected):
            record = dict(record_value)
            compact_value = record.get("compact_path")
            compact_digest = record.get("compact_sha256")
            if type(compact_value) is not str or type(compact_digest) is not str:
                raise ReplayFormatError("split record compact attestation is invalid")
            compact_path = Path(compact_value)
            if not compact_path.is_absolute():
                compact_path = source.parent / compact_path
            if compact_path.is_symlink() or not compact_path.is_file():
                raise ReplayFormatError("compact payload must be a regular non-symlink file")
            resolved = os.fspath(compact_path.resolve())
            verified_digest = verified.get(resolved)
            if verified_digest is None:
                if file_sha256(compact_path) != compact_digest:
                    raise ReplayFormatError(f"compact digest mismatch for {compact_path}")
                verified[resolved] = compact_digest
            elif verified_digest != compact_digest:
                raise ReplayFormatError("one compact path has conflicting digests")
            cached = _load_compact(compact_path)
            seat, ticks = _validate_record(record, cached, split)
            record["_compact_path"] = resolved
            record["_selected_index"] = selected_index
            records.append(record)
            payload_identities.append(
                {
                    "record_id": record["record_id"],
                    "compact_sha256": compact_digest,
                    "seat": seat,
                }
            )
            actions = np.asarray(cached["actions"], np.int32)
            for tick in ticks:
                tick_int = int(tick)
                sample_record.append(selected_index)
                sample_tick.append(tick_int)
                sample_seat.append(seat)
                sample_phase.append(phase_for_tick(tick_int))
                sample_build.append(
                    int(actions[tick_int, seat, 0]) == P.ENGINE_KIND_BUILD
                )

        if not sample_tick:
            raise ReplayFormatError("authenticated split has no labelled actions")
        self.manifest_path = source.resolve()
        self.manifest = manifest
        self.split = split
        self.records = tuple(records)
        self.record_indices = np.asarray(sample_record, np.int32)
        self.ticks = np.asarray(sample_tick, np.int32)
        self.seats = np.asarray(sample_seat, np.int8)
        self.phases = np.asarray(sample_phase, np.int8)
        self.is_build = np.asarray(sample_build, bool)
        self.phase_exposures = np.asarray(
            [item["exposure"] for item in manifest["_phase_sampling"]["phases"]],
            np.float64,
        )
        self.max_repeats = int(
            manifest["_phase_sampling"]["max_example_repeats_per_epoch"]
        )
        index_digest = hashlib.sha256()
        for array in (
            self.record_indices,
            self.ticks,
            self.seats,
            self.phases,
            self.is_build,
        ):
            index_digest.update(np.ascontiguousarray(array).tobytes())
        payload_set_sha256 = hashlib.sha256(canonical_json(payload_identities)).hexdigest()
        self.attestation = {
            "format": "generals-bots.lg45-authenticated-dataset",
            "version": 1,
            "split": split,
            "split_manifest_path": os.fspath(self.manifest_path),
            "split_manifest_sha256": actual_sha256,
            "split_payload_sha256": manifest["payload_sha256"],
            "corpus_content_sha256": manifest.get("corpus", {}).get("content_sha256"),
            "payload_set_sha256": payload_set_sha256,
            "sample_index_sha256": index_digest.hexdigest(),
            "records": len(records),
            "samples": len(sample_tick),
            "build_samples": int(self.is_build.sum()),
            "phase_samples": [
                int(np.count_nonzero(self.phases == phase))
                for phase in range(len(PHASE_BOUNDS))
            ],
            "max_example_repeats_per_epoch": self.max_repeats,
        }

    def __len__(self) -> int:
        return int(self.ticks.size)

    def sample_ref(self, index: int) -> SampleRef:
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError("sample index lies outside the authenticated population")
        return SampleRef(
            record_index=int(self.record_indices[index]),
            tick=int(self.ticks[index]),
            seat=int(self.seats[index]),
            phase=int(self.phases[index]),
            is_build=bool(self.is_build[index]),
        )

    def make_epoch_plan(
        self,
        epoch: int,
        *,
        samples: int,
        seed: int,
        build_fraction: float = 0.01,
        augment_d4: bool = True,
    ) -> EpochPlan:
        """Create a phase-balanced, build-aware deterministic plan.

        Every base example appears at most the authenticated split's repeat
        cap.  Build examples and ordinary examples are allocated separately,
        so the conditional build loss cannot disappear inside move volume.
        """

        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a nonnegative Python integer")
        if type(samples) is not int or samples <= 0:
            raise ValueError("plan samples must be a positive Python integer")
        if type(seed) is not int:
            raise TypeError("sampler seed must be a Python integer")
        if type(build_fraction) not in (int, float) or not math.isfinite(build_fraction):
            raise ValueError("build fraction must be finite")
        if not 0.0 <= float(build_fraction) <= 1.0:
            raise ValueError("build fraction must lie in [0, 1]")
        phase_counts = _largest_remainder(samples, self.phase_exposures)
        phase_build_pools = [
            np.flatnonzero((self.phases == phase) & self.is_build)
            for phase in range(len(PHASE_BOUNDS))
        ]
        phase_other_pools = [
            np.flatnonzero((self.phases == phase) & ~self.is_build)
            for phase in range(len(PHASE_BOUNDS))
        ]
        build_capacity = np.asarray(
            [min(int(phase_counts[p]), pool.size * self.max_repeats)
             for p, pool in enumerate(phase_build_pools)],
            np.int64,
        )
        other_capacity = np.asarray(
            [pool.size * self.max_repeats for pool in phase_other_pools], np.int64
        )
        minimum_build = np.maximum(phase_counts - other_capacity, 0)
        requested_builds = int(round(samples * float(build_fraction)))
        if requested_builds < int(minimum_build.sum()):
            requested_builds = int(minimum_build.sum())
        if requested_builds > int(build_capacity.sum()):
            raise ValueError(
                "requested build exposure exceeds the authenticated repeat-cap capacity"
            )
        build_counts = _capped_allocation(
            requested_builds,
            weights=np.where(build_capacity > 0, phase_counts, 0),
            minimum=minimum_build,
            maximum=build_capacity,
        )
        other_counts = phase_counts - build_counts
        if np.any(other_counts > other_capacity):
            raise ValueError("phase exposure exceeds authenticated ordinary-sample capacity")

        # SeedSequence avoids depending on Python's process-randomized hash.
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 0x4C473435]))
        selected_parts = []
        for phase in range(len(PHASE_BOUNDS)):
            selected_parts.append(
                _draw_with_repeat_cap(
                    phase_build_pools[phase],
                    int(build_counts[phase]),
                    self.max_repeats,
                    rng,
                )
            )
            selected_parts.append(
                _draw_with_repeat_cap(
                    phase_other_pools[phase],
                    int(other_counts[phase]),
                    self.max_repeats,
                    rng,
                )
            )
        selected = np.concatenate(selected_parts)
        selected = selected[rng.permutation(selected.size)]
        symmetries = (
            rng.integers(0, S.NUM_SYMS, size=selected.size, dtype=np.uint8)
            if augment_d4
            else np.zeros(selected.size, np.uint8)
        )
        phases = self.phases[selected].astype(np.uint8, copy=True)
        builds = self.is_build[selected].astype(bool, copy=True)
        digest = _plan_digest(epoch, selected, symmetries, phases, builds)
        return EpochPlan(epoch, selected, symmetries, phases, builds, digest)

    def _compact_for_record(self, record_index: int) -> dict[str, Any]:
        record = self.records[record_index]
        path = Path(record["_compact_path"])
        if file_sha256(path) != record["compact_sha256"]:
            raise ReplayFormatError("compact payload changed after dataset attestation")
        return _load_compact(path)

    def materialize(
        self,
        sample_indices: Sequence[int] | np.ndarray,
        symmetries: Sequence[int] | np.ndarray | None = None,
    ) -> BCBatch:
        indices = np.asarray(sample_indices, np.int64)
        if indices.ndim != 1 or indices.size == 0:
            raise ValueError("batch sample indices must be a nonempty vector")
        if np.any(indices < 0) or np.any(indices >= len(self)):
            raise IndexError("batch refers outside the authenticated population")
        if symmetries is None:
            symmetry_values = np.zeros(indices.size, np.uint8)
        else:
            symmetry_values = np.asarray(symmetries, np.int64)
            if symmetry_values.shape != indices.shape or np.any(
                (symmetry_values < 0) | (symmetry_values >= S.NUM_SYMS)
            ):
                raise ValueError("batch symmetries must match indices and lie in 0..7")

        requested: dict[tuple[int, int], set[int]] = {}
        for sample_index in indices:
            ref = self.sample_ref(int(sample_index))
            requested.setdefault((ref.record_index, ref.seat), set()).add(ref.tick)
        reconstructed: dict[tuple[int, int, int], tuple[H.LG45ActorInputs, jnp.ndarray, float]] = {}
        for (record_index, seat), ticks in requested.items():
            compact = self._compact_for_record(record_index)
            for inputs, action, tick, outcome in iter_public_samples(
                compact, seat, ticks=sorted(ticks)
            ):
                reconstructed[(record_index, seat, tick)] = (inputs, action, outcome)

        input_rows = []
        action_rows = []
        outcome_rows = []
        for sample_index, symmetry in zip(indices, symmetry_values, strict=True):
            ref = self.sample_ref(int(sample_index))
            key = (ref.record_index, ref.seat, ref.tick)
            if key not in reconstructed:
                raise ReplayFormatError("label vanished during chronological reconstruction")
            inputs, action, outcome = reconstructed[key]
            if symmetry:
                inputs = transform_actor_inputs(inputs, int(symmetry))
                action = S.transform_action(action, int(symmetry), 21, 21)
            if not label_is_legal(inputs, np.asarray(action)):
                raise ReplayFormatError(
                    f"expert label is illegal at record {ref.record_index}, tick {ref.tick}"
                )
            input_rows.append(inputs)
            action_rows.append(action)
            outcome_rows.append(outcome)
        stacked_inputs = jax.tree.map(lambda *xs: jnp.stack(xs), *input_rows)
        return BCBatch(
            inputs=stacked_inputs,
            actions=jnp.stack(action_rows).astype(jnp.int32),
            outcomes=jnp.asarray(outcome_rows, jnp.float32),
            phases=jnp.asarray(self.phases[indices], jnp.int32),
            is_build=jnp.asarray(self.is_build[indices], jnp.bool_),
            record_indices=jnp.asarray(self.record_indices[indices], jnp.int32),
            ticks=jnp.asarray(self.ticks[indices], jnp.int32),
        )

    def batch_from_plan(self, plan: EpochPlan, start: int, count: int) -> BCBatch:
        if not isinstance(plan, EpochPlan):
            raise TypeError("plan must be an EpochPlan")
        indices, symmetries = plan.slice(start, count)
        return self.materialize(indices, symmetries)


def label_is_legal(inputs: H.LG45ActorInputs, action: np.ndarray) -> bool:
    kind, row, col, direction, split = (int(item) for item in action)
    if kind == P.ENGINE_KIND_PASS:
        return True
    if not (0 <= row < 21 and 0 <= col < 21):
        return False
    if kind == P.ENGINE_KIND_MOVE:
        return (
            0 <= direction < P.NUM_DIRECTIONS
            and split in (0, 1)
            and bool(np.asarray(inputs.move_mask8)[direction + 4 * split, row, col])
        )
    if kind == P.ENGINE_KIND_BUILD:
        return bool(np.asarray(inputs.build_mask)[row, col])
    return False


def transform_actor_inputs(inputs: H.LG45ActorInputs, symmetry: int) -> H.LG45ActorInputs:
    """Apply D4 while regenerating canonical coordinate planes."""

    if not isinstance(inputs, H.LG45ActorInputs):
        raise TypeError("inputs must be LG45ActorInputs")
    return H.transform_actor_inputs(inputs, symmetry)


@functools.lru_cache(maxsize=1)
def _public_feature_functions():
    """Compile the authoritative public transition used during replay.

    The compact trajectory remains the source of truth. Compilation only
    fuses perspective projection, wire encoding, and the two deployed public
    state automata; it does not cache or persist privileged game state. JAX
    specializes these functions for each encountered board shape.
    """

    @jax.jit
    def first(state, seat):
        frame = W.encode_wire(game.get_observation(state, seat))
        memory = M.init_from_frame(frame)
        history = H.init_from_frame(frame)
        return frame, memory, history

    @functools.partial(jax.jit, donate_argnums=(1, 2))
    def step(state, memory, history, seat):
        frame = W.encode_wire(game.get_observation(state, seat))
        memory = M.update(memory, frame)
        history = H.update(history, frame)
        return frame, memory, history

    return first, step


def _wire_from_compact_arrays(
    armies: jnp.ndarray,
    owners: jnp.ndarray,
    castles: jnp.ndarray,
    mountains: jnp.ndarray,
    generals: jnp.ndarray,
    tick: jnp.ndarray,
    seat: jnp.ndarray,
) -> W.WireFrame:
    """Project one omniscient compact state into the exact public wire ABI."""

    mine = owners == seat
    opponent = owners == (jnp.int32(1) - seat)
    visible = game.get_visibility(mine)
    invisible = ~visible
    visible_castles = castles & visible
    visible_mountains = mountains & visible
    visible_generals = generals & visible
    structures_in_fog = invisible & (mountains | castles)
    fog = invisible & ~(mountains | castles)

    type_grid = jnp.full(armies.shape, W.TYPE_PLAIN, jnp.int32)
    type_grid = jnp.where(fog, W.TYPE_FOG, type_grid)
    type_grid = jnp.where(
        structures_in_fog, W.TYPE_STRUCTURE_IN_FOG, type_grid
    )
    type_grid = jnp.where(visible_mountains, W.TYPE_MOUNTAIN, type_grid)
    type_grid = jnp.where(visible_castles, W.TYPE_CASTLE, type_grid)
    type_grid = jnp.where(visible_generals, W.TYPE_GENERAL, type_grid)

    owner_grid = jnp.full(armies.shape, W.OWNER_NEUTRAL, jnp.int32)
    owner_grid = jnp.where(mine & visible, W.OWNER_ME, owner_grid)
    owner_grid = jnp.where(opponent & visible, W.OWNER_OPP, owner_grid)
    return W.WireFrame(
        type_grid=type_grid,
        owner_grid=owner_grid,
        army_grid=jnp.where(visible, armies, 0).astype(jnp.int32),
        turn=tick.astype(jnp.int32),
        my_land=jnp.sum(mine, dtype=jnp.int32),
        my_army=jnp.sum(jnp.where(mine, armies, 0), dtype=jnp.int32),
        opp_land=jnp.sum(opponent, dtype=jnp.int32),
        opp_army=jnp.sum(jnp.where(opponent, armies, 0), dtype=jnp.int32),
    )


def _blank_materialized_inputs() -> H.LG45ActorInputs:
    slots = MATERIALIZE_MAX_SLOTS
    return H.LG45ActorInputs(
        planes=jnp.zeros((slots, 57, 21, 21), jnp.float32),
        history=jnp.zeros((slots, 2, 2400), jnp.float32),
        move_mask8=jnp.zeros((slots, 8, 21, 21), jnp.bool_),
        build_mask=jnp.zeros((slots, 21, 21), jnp.bool_),
        active=jnp.zeros((slots, 21, 21), jnp.bool_),
    )


def _store_materialized(
    outputs: H.LG45ActorInputs,
    inputs: H.LG45ActorInputs,
    slot: jnp.ndarray,
) -> H.LG45ActorInputs:
    return jax.lax.cond(
        slot >= 0,
        lambda current: jax.tree.map(
            lambda destination, value: destination.at[slot].set(value),
            current,
            inputs,
        ),
        lambda current: current,
        outputs,
    )


@functools.lru_cache(maxsize=1)
def _public_scan_functions():
    """Compile bounded chronological scans with sparse public output writes."""

    @jax.jit
    def first(
        armies,
        owners,
        castles,
        mountains,
        generals,
        dims,
        seat,
        slot,
    ):
        frame = _wire_from_compact_arrays(
            armies, owners, castles, mountains, generals, jnp.int32(0), seat
        )
        memory = M.init_from_frame(frame)
        history = H.init_from_frame(frame)
        outputs = _blank_materialized_inputs()
        inputs = H.actor_inputs(frame, memory, history, seat, dims)
        outputs = _store_materialized(outputs, inputs, slot)
        return memory, history, outputs

    @functools.partial(jax.jit, donate_argnums=(0, 1, 2))
    def chunk(
        memory,
        history,
        outputs,
        armies,
        owners,
        castles,
        mountains,
        generals,
        dims,
        seat,
        ticks,
        slots,
    ):
        def body(carry, values):
            current_memory, current_history, current_outputs = carry
            army, owner, castle, tick, slot = values
            frame = _wire_from_compact_arrays(
                army, owner, castle, mountains, generals, tick, seat
            )
            current_memory = M.update(current_memory, frame)
            current_history = H.update(current_history, frame)

            def emit(current):
                inputs = H.actor_inputs(
                    frame, current_memory, current_history, seat, dims
                )
                return _store_materialized(current, inputs, slot)

            current_outputs = jax.lax.cond(
                slot >= 0, emit, lambda current: current, current_outputs
            )
            return (
                current_memory,
                current_history,
                current_outputs,
            ), None

        (memory, history, outputs), _ = jax.lax.scan(
            body,
            (memory, history, outputs),
            (armies, owners, castles, ticks, slots),
        )
        return memory, history, outputs

    return first, chunk


def materialize_canonical_ticks(
    compact: Mapping[str, Any],
    seat: int,
    ticks: Sequence[int],
) -> H.LG45ActorInputs:
    """Materialize selected canonical public inputs with one chronological scan.

    The returned leading axis follows sorted unique ticks. Privileged compact
    arrays enter only the compiled perspective projection and are never
    returned or persisted.
    """

    if seat not in (0, 1):
        raise ValueError("seat must be zero or one")
    selected = sorted({int(tick) for tick in ticks})
    if not selected:
        raise ValueError("materialization ticks must not be empty")
    total = len(compact["armies"])
    if selected[0] < 0 or selected[-1] >= total - 1:
        raise ValueError("materialization ticks must precede the terminal state")
    if len(selected) > MATERIALIZE_MAX_SLOTS:
        raise ValueError(
            f"one trajectory may materialize at most {MATERIALIZE_MAX_SLOTS} ticks"
        )

    height, width = int(compact["height"]), int(compact["width"])
    armies = np.asarray(compact["armies"], np.int32)
    owners = np.asarray(compact["owners"], np.int32)
    mountains = np.asarray(compact["mountains"], bool)
    generals = np.zeros((height, width), bool)
    for row, col in np.asarray(compact["generals"], np.int32):
        generals[int(row), int(col)] = True
    castles = np.zeros((total, height, width), bool)
    for built_at, _, row, col, _ in np.asarray(
        compact["castle_builds"], np.int32
    ).reshape(-1, 5):
        castles[int(built_at) + 1 :, int(row), int(col)] = True

    slot_by_tick = np.full((selected[-1] + 1,), -1, np.int32)
    slot_by_tick[np.asarray(selected, np.int32)] = np.arange(
        len(selected), dtype=np.int32
    )
    dims = jnp.asarray((height, width), jnp.int32)
    first, chunk = _public_scan_functions()
    memory, history, outputs = first(
        jnp.asarray(armies[0]),
        jnp.asarray(owners[0]),
        jnp.asarray(castles[0]),
        jnp.asarray(mountains),
        jnp.asarray(generals),
        dims,
        jnp.int32(seat),
        jnp.int32(slot_by_tick[0]),
    )

    stop = selected[-1] + 1
    for start in range(1, stop, MATERIALIZE_SCAN_CHUNK):
        end = min(start + MATERIALIZE_SCAN_CHUNK, stop)
        count = end - start
        pad = MATERIALIZE_SCAN_CHUNK - count
        army_chunk = np.pad(
            armies[start:end],
            ((0, pad), (0, 0), (0, 0)),
            mode="edge",
        )
        owner_chunk = np.pad(
            owners[start:end],
            ((0, pad), (0, 0), (0, 0)),
            mode="edge",
        )
        castle_chunk = np.pad(
            castles[start:end],
            ((0, pad), (0, 0), (0, 0)),
            mode="edge",
        )
        tick_chunk = np.pad(
            np.arange(start, end, dtype=np.int32),
            (0, pad),
            mode="edge",
        )
        slot_chunk = np.full((MATERIALIZE_SCAN_CHUNK,), -1, np.int32)
        slot_chunk[:count] = slot_by_tick[start:end]
        memory, history, outputs = chunk(
            memory,
            history,
            outputs,
            jnp.asarray(army_chunk),
            jnp.asarray(owner_chunk),
            jnp.asarray(castle_chunk),
            jnp.asarray(mountains),
            jnp.asarray(generals),
            dims,
            jnp.int32(seat),
            jnp.asarray(tick_chunk),
            jnp.asarray(slot_chunk),
        )

    selected_outputs = jax.tree.map(
        lambda value: value[: len(selected)], outputs
    )
    jax.block_until_ready(selected_outputs)
    return selected_outputs


def iter_public_samples(
    compact: Mapping[str, Any],
    seat: int,
    *,
    ticks: Sequence[int] | None = None,
) -> Iterator[tuple[H.LG45ActorInputs, jnp.ndarray, int, float]]:
    """Yield selected labels after replaying every preceding public frame."""

    if seat not in (0, 1):
        raise ValueError("seat must be zero or one")
    wanted = None if ticks is None else {int(tick) for tick in ticks}
    if wanted is not None and any(tick < 0 for tick in wanted):
        raise ValueError("wanted ticks must be nonnegative")
    total = len(compact["armies"])
    if wanted and max(wanted) >= total - 1:
        raise ValueError("wanted ticks must precede the terminal compact state")
    stop = total - 1 if wanted is None else (max(wanted) + 1 if wanted else 0)
    dims = jnp.asarray((int(compact["height"]), int(compact["width"])), jnp.int32)
    labelled = np.asarray(compact["labelled"], bool)
    actions = np.asarray(compact["actions"], np.int32)
    winner = int(compact["winner"])
    outcome = 0.0 if winner not in (0, 1) else (1.0 if winner == seat else -1.0)
    memory = history = None
    first, step = _public_feature_functions()
    for tick in range(stop):
        # Omniscient values are not retained beyond perspective projection.
        state = R4.game_state(compact, tick)
        if memory is None:
            frame, memory, history = first(
                state, jnp.int32(seat)
            )
        else:
            frame, memory, history = step(
                state,
                memory,
                history,
                jnp.int32(seat),
            )
        if wanted is not None and tick not in wanted:
            continue
        if not labelled[tick, seat]:
            continue
        inputs = H.actor_inputs(frame, memory, history, seat, dims)
        action = jnp.asarray(actions[tick, seat], jnp.int32)
        if not label_is_legal(inputs, np.asarray(action)):
            raise ReplayFormatError(f"expert label is illegal at tick {tick}, seat {seat}")
        yield inputs, action, tick, outcome


__all__ = [
    "AuthenticatedDataset",
    "BCBatch",
    "COMPACT_VERSION",
    "EpochPlan",
    "PHASE_BOUNDS",
    "ReplayFormatError",
    "SPLIT_FORMAT",
    "SampleRef",
    "canonical_json",
    "file_sha256",
    "iter_public_samples",
    "label_is_legal",
    "materialize_canonical_ticks",
    "MATERIALIZE_MAX_SLOTS",
    "MATERIALIZE_SCAN_CHUNK",
    "phase_for_tick",
    "transform_actor_inputs",
]
