"""Fail-closed held-out action-label evaluation for LG-45.

This module deliberately does not implement gameplay evaluation.  It scores a
named, digest-bound LG-45 checkpoint on every labelled actor turn in an
authenticated Atlas ``development`` or ``final`` split.  The resulting report
identifies itself as a natural replay-label diagnostic and explicitly denies
paired-game provenance; promotion still requires the paired arenas described
in :mod:`docs/LG45_PLAN.md`.

The training loader remains restricted to train/development.  Evaluation uses
the separate :class:`EvaluationDataset` below, never creates a persistent
feature cache, never augments with D4, and rechecks all input digests before a
report may be committed.  Public inputs are reconstructed by bounded compiled
chronological record scans.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import re
import stat
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator, Mapping, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from scripts import lg45_train_bc_v2_fork as V2_RUN
from scripts import lg45_train_experimental_pilot as PILOT_RUN
from training import memory as M
from training import policy as P
from training import wire as W
from training.lg45 import adaptive_role_network as AR
from training.lg45 import bc as BC
from training.lg45 import bc_v2 as V2
from training.lg45 import bc_v2_fork as F
from training.lg45 import cell_region_network as CR
from training.lg45 import checkpoint as K
from training.lg45 import experimental_pilot as XP
from training.lg45 import history as H
from training.lg45 import materialized as Z
from training.lg45 import network as N
from training.lg45 import replay as R
from training.lg45.adaptive_role_spec import (
    ADAPTIVE_ROLE_DEFAULT_SPEC,
    ADAPTIVE_ROLE_WEIGHT_ABI_VERSION,
)
from training.lg45.cell_region_spec import (
    CELL_REGION_K32_SPEC,
    CELL_REGION_WEIGHT_ABI_VERSION,
)
from training.lg45.spec import DEFAULT_SPEC
from training.run4 import learner as L
from training.run4 import replay as R4


REPORT_FORMAT = "generals-bots.lg45-heldout-action-label-evaluation"
REPORT_VERSION = 1
EVALUATION_CONTRACT_FORMAT = "generals-bots.lg45-evaluation-contract"
EVALUATION_CONTRACT_VERSION = 1
EVALUATION_SOURCE_FORMAT = "generals-bots.lg45-evaluation-source"
EVALUATION_SOURCE_VERSION = 1
EVALUATION_SPLITS = frozenset(("development", "final"))
EVALUATION_SCAN_CHUNK = 64
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")

EXPECTED_ABI = {
    "action": 1,
    "wire": 1,
    "memory": 1,
    "history": 2,
    "weight": 2,
    "action_size": 5,
    "board_size": 21,
    "input_planes": 57,
    "history_shape": [2, 2400],
    "value_bins": 128,
}

EVALUATION_SOURCE_FILES = tuple(
    sorted(
        set(
            (
                "configs/lg45/model.json",
                "generals/core/game.py",
                "generals/core/observation.py",
                "training/features.py",
                "training/memory.py",
                "training/network.py",
                "training/policy.py",
                "training/symmetry.py",
                "training/wire.py",
                "training/run4/history.py",
                "training/run4/learner.py",
                "training/run4/replay.py",
                "training/lg45/spec.py",
                "training/lg45/history.py",
                "training/lg45/network.py",
                "training/lg45/replay.py",
                "training/lg45/bc.py",
                "training/lg45/checkpoint.py",
                "training/lg45/evaluation.py",
                "scripts/lg45_evaluate_bc.py",
            )
            + V2_RUN.BASE.SOURCE_FILES
            + V2_RUN.FORK_SOURCE_FILES
            + PILOT_RUN.SOURCE_FILES
        )
    )
)

PHASE_NAMES = tuple(
    f"turns_{start:03d}_{stop - 1:03d}" for start, stop in R.PHASE_BOUNDS
)


class EvaluationContractError(ValueError):
    """A held-out evaluation input did not match its declared identity."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _require_sha256(value: Any, name: str) -> str:
    if type(value) is not str or SHA256_PATTERN.fullmatch(value) is None:
        raise TypeError(f"{name} must be an exact lowercase SHA-256 digest")
    return value


def _strict_json(payload: bytes, context: str) -> Any:
    def pairs_hook(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise EvaluationContractError(
                    f"{context} contains duplicate key {key!r}"
                )
            result[key] = value
        return result

    def reject_constant(token):
        raise EvaluationContractError(f"{context} contains invalid value {token}")

    try:
        return json.loads(
            payload,
            object_pairs_hook=pairs_hook,
            parse_constant=reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise EvaluationContractError(
            f"{context} is not strict UTF-8 JSON"
        ) from error


def _jsonable(value: Any) -> Any:
    return json.loads(canonical_json(value))


def _safe_regular_file(path: Path, context: str) -> None:
    try:
        info = path.lstat()
    except OSError as error:
        raise EvaluationContractError(f"{context} is missing or unreadable") from error
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise EvaluationContractError(f"{context} must be a regular non-symlink file")


def _source_file(root: Path, relative: str) -> Path:
    pure = PurePosixPath(relative)
    if pure.is_absolute() or not pure.parts or ".." in pure.parts:
        raise EvaluationContractError("source ledger contains an unsafe path")
    path = root.joinpath(*pure.parts)
    _safe_regular_file(path, f"source dependency {relative}")
    return path


def evaluation_source_identity(root: Path) -> dict[str, Any]:
    """Bind the evaluator and every public-state dependency it executes."""

    files = {
        relative: K.file_sha256(_source_file(root, relative))
        for relative in EVALUATION_SOURCE_FILES
    }
    value = {
        "format": EVALUATION_SOURCE_FORMAT,
        "version": EVALUATION_SOURCE_VERSION,
        "algorithm": "sha256",
        "files": files,
    }
    value["source_sha256"] = hashlib.sha256(canonical_json(value)).hexdigest()
    return value


def validate_source_identity(
    value: Any,
    *,
    expected_sha256: str,
    root: Path,
    expected_format: str,
    expected_version: int,
) -> dict[str, Any]:
    """Recompute a source ledger and prove that all declared files are current."""

    expected_sha256 = _require_sha256(expected_sha256, "expected source SHA-256")
    if type(value) is not dict or set(value) != {
        "format",
        "version",
        "algorithm",
        "files",
        "source_sha256",
    }:
        raise EvaluationContractError("source identity fields mismatch")
    if (
        value["format"] != expected_format
        or value["version"] != expected_version
        or value["algorithm"] != "sha256"
    ):
        raise EvaluationContractError("source identity format/version mismatch")
    files = value["files"]
    if type(files) is not dict or not files:
        raise EvaluationContractError("source identity has no file ledger")
    if list(files) != sorted(files):
        # JSON object order is not an identity input, but requiring a canonical
        # in-memory ordering catches hand-built, partially validated contracts.
        files = {name: files[name] for name in sorted(files)}
    for relative, declared in files.items():
        _require_sha256(declared, f"source digest for {relative}")
        if K.file_sha256(_source_file(root, relative)) != declared:
            raise EvaluationContractError(f"source dependency changed: {relative}")
    body = {
        "format": value["format"],
        "version": value["version"],
        "algorithm": value["algorithm"],
        "files": dict(value["files"]),
    }
    computed = hashlib.sha256(canonical_json(body)).hexdigest()
    if value["source_sha256"] != computed or computed != expected_sha256:
        raise EvaluationContractError("source identity digest mismatch")
    return _jsonable(value)


def checkpoint_architecture_components(
    config: BC.BCConfig | V2.BCV2Config | XP.PilotConfig,
):
    """Return the authenticated architecture name, network, and Python spec."""

    if isinstance(config, XP.PilotConfig):
        if config.architecture == "patch49-reset":
            return config.architecture, N, DEFAULT_SPEC
        if config.architecture == "adaptive-role":
            return config.architecture, AR, ADAPTIVE_ROLE_DEFAULT_SPEC
        if config.architecture == "cell-region-k32":
            return config.architecture, CR, CELL_REGION_K32_SPEC
        raise EvaluationContractError("pilot architecture is unsupported")
    if isinstance(config, (BC.BCConfig, V2.BCV2Config)):
        return "patch49", N, DEFAULT_SPEC
    raise TypeError("checkpoint config type is unsupported")


def checkpoint_objective_config(
    config: BC.BCConfig | V2.BCV2Config | XP.PilotConfig,
) -> BC.BCConfig | V2.BCV2Config:
    """Return the unchanged BC scoring coefficients for any training lineage."""

    if isinstance(config, XP.PilotConfig):
        return config.objective
    if isinstance(config, (BC.BCConfig, V2.BCV2Config)):
        return config
    raise TypeError("checkpoint config type is unsupported")


def checkpoint_actor_forward(
    params,
    inputs: H.LG45ActorInputs,
    config: BC.BCConfig | V2.BCV2Config | XP.PilotConfig,
    *,
    active_depth: int,
    compute_dtype=jnp.bfloat16,
):
    """Dispatch one public input to the exact contract-selected actor."""

    _, network, spec = checkpoint_architecture_components(config)
    return network.actor_forward(
        params,
        inputs,
        spec,
        active_depth=active_depth,
        compute_dtype=compute_dtype,
    )


def abi_identity(
    config: BC.BCConfig | V2.BCV2Config | XP.PilotConfig | None = None,
) -> dict[str, Any]:
    if config is None:
        architecture, _, spec = "patch49", N, DEFAULT_SPEC
    else:
        architecture, _, spec = checkpoint_architecture_components(config)
    public_spec = spec.base if architecture == "adaptive-role" else spec
    weight_abi = (
        ADAPTIVE_ROLE_WEIGHT_ABI_VERSION
        if architecture == "adaptive-role"
        else CELL_REGION_WEIGHT_ABI_VERSION
        if architecture == "cell-region-k32"
        else N.WEIGHT_ABI_VERSION
    )
    actual = {
        "action": P.ACTION_ABI_VERSION,
        "wire": W.WIRE_ABI_VERSION,
        "memory": M.MEMORY_ABI_VERSION,
        "history": H.HISTORY_ABI_VERSION,
        "weight": weight_abi,
        "action_size": P.ACTION_SIZE,
        "board_size": public_spec.board_size,
        "input_planes": public_spec.input_planes,
        "history_shape": [
            public_spec.history_series,
            public_spec.history_input_width,
        ],
        "value_bins": public_spec.value_bins,
    }
    expected = {**EXPECTED_ABI, "weight": weight_abi}
    if actual != expected:
        raise EvaluationContractError(
            f"LG-45 evaluator ABI drift: got {actual!r}, expected {expected!r}"
        )
    value = {
        "format": "generals-bots.lg45-public-model-abi",
        "version": 1,
        **actual,
    }
    value["abi_sha256"] = hashlib.sha256(canonical_json(value)).hexdigest()
    return value


def evaluation_model_identity(
    contract: Mapping[str, Any],
    config: BC.BCConfig | V2.BCV2Config | XP.PilotConfig,
) -> dict[str, Any]:
    """Return the report model identity after checkpoint validation."""

    architecture, _, spec = checkpoint_architecture_components(config)
    if isinstance(config, XP.PilotConfig):
        return {"name": "lg-45", **_jsonable(contract["model"])}
    return {
        "name": "lg-45",
        "parameter_count": spec.parameter_count(),
        "full_blocks": spec.global_blocks,
        "active_depth": checkpoint_objective_config(config).active_depth,
        "checkpoint_topology": "one-full-tree",
    }


@dataclass(frozen=True)
class EvaluationConfig:
    split: str
    active_depth: int
    platform: str
    batch_size: int = 1
    value_sigma: float = 0.04
    compute_dtype: str = "bfloat16"
    d4_symmetry: int = 0
    sample_selection: str = "all-labels-in-authenticated-manifest-order"
    materialization: str = "fixed-21x21-chronological-record-scan-v1"
    scan_chunk: int = EVALUATION_SCAN_CHUNK

    def __post_init__(self) -> None:
        if self.split not in EVALUATION_SPLITS:
            raise ValueError(
                f"evaluation split must be one of {sorted(EVALUATION_SPLITS)}"
            )
        if self.active_depth not in N.SUPPORTED_ACTIVE_DEPTHS:
            raise ValueError("active depth is not supported by LG-45")
        if self.platform not in ("cpu", "gpu"):
            raise ValueError("evaluation platform must be cpu or gpu")
        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError("evaluation batch size must be positive")
        if (
            type(self.value_sigma) not in (int, float)
            or not math.isfinite(self.value_sigma)
            or self.value_sigma <= 0
        ):
            raise ValueError("evaluation value sigma must be finite and positive")
        if self.compute_dtype != "bfloat16":
            raise ValueError("held-out LG-45 evaluation requires bfloat16 products")
        if self.d4_symmetry != 0:
            raise ValueError("held-out evaluation must use identity D4 only")
        if self.sample_selection != "all-labels-in-authenticated-manifest-order":
            raise ValueError("held-out evaluation may not resample labels")
        if self.materialization != "fixed-21x21-chronological-record-scan-v1":
            raise ValueError("held-out evaluation materialization is not authoritative")
        if self.scan_chunk != EVALUATION_SCAN_CHUNK:
            raise ValueError("held-out evaluation scan chunk is not authoritative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "generals-bots.lg45-evaluation-config",
            "version": 1,
            **asdict(self),
        }

    @property
    def sha256(self) -> str:
        return hashlib.sha256(canonical_json(self.to_dict())).hexdigest()


class EvaluationBatch(NamedTuple):
    batch: R.BCBatch
    seats: jnp.ndarray
    board_indices: jnp.ndarray


class ScoreRows(NamedTuple):
    type_nll: jnp.ndarray
    move_nll: jnp.ndarray
    build_nll: jnp.ndarray
    joint_nll: jnp.ndarray
    value_nll: jnp.ndarray
    value_absolute_error: jnp.ndarray
    type_correct: jnp.ndarray
    move_correct: jnp.ndarray
    build_correct: jnp.ndarray
    hierarchical_correct: jnp.ndarray
    legal: jnp.ndarray
    is_move: jnp.ndarray
    is_build: jnp.ndarray
    is_pass: jnp.ndarray
    build_eligible: jnp.ndarray


def score_outputs(
    outputs: N.LG45Outputs,
    batch: R.BCBatch,
    *,
    value_sigma: float,
) -> ScoreRows:
    """Return unreduced, branch-separated diagnostics for one batch."""

    if not isinstance(outputs, N.LG45Outputs):
        raise TypeError("outputs must be batched LG45Outputs")
    if not isinstance(batch, R.BCBatch):
        raise TypeError("batch must be BCBatch")
    actions = jnp.asarray(batch.actions, jnp.int32)
    if actions.ndim != 2 or actions.shape[1] != P.ACTION_SIZE:
        raise ValueError("evaluation actions must have shape (B, 5)")

    def score_one(output, move_mask8, build_mask, action):
        dist = P.make_dist(output, move_mask8, build_mask)
        decoded = P.decode_action(
            action, output.build_logits.shape[0], output.build_logits.shape[1]
        )
        safe_type = jnp.clip(decoded.action_type, 0, len(P.TYPE_NAMES) - 1)
        safe_move = jnp.clip(decoded.conditional_index, 0, dist.move_site_logp.size - 1)
        safe_build = jnp.clip(decoded.conditional_index, 0, dist.build_site_logp.size - 1)
        is_move = decoded.action_type == P.TYPE_MOVE
        is_build = decoded.action_type == P.TYPE_BUILD
        is_pass = decoded.action_type == P.TYPE_PASS
        legal = decoded.valid & (
            (is_move & dist.move_mask_flat[safe_move])
            | (is_build & dist.build_mask_flat[safe_build])
            | is_pass
        )
        type_nll = -dist.type_logp[safe_type]
        move_nll = jnp.where(is_move & legal, -dist.move_site_logp[safe_move], 0.0)
        build_nll = jnp.where(is_build & legal, -dist.build_site_logp[safe_build], 0.0)
        conditional_nll = jnp.where(
            is_move, move_nll, jnp.where(is_build, build_nll, 0.0)
        )
        type_correct = (jnp.argmax(dist.type_logp) == decoded.action_type) & legal
        move_correct = (jnp.argmax(dist.move_site_logp) == safe_move) & is_move & legal
        build_correct = (
            (jnp.argmax(dist.build_site_logp) == safe_build) & is_build & legal
        )
        greedy = P.decode_action(
            P.greedy(dist),
            output.build_logits.shape[0],
            output.build_logits.shape[1],
        )
        hierarchical_correct = legal & (
            greedy.action_type == decoded.action_type
        ) & (
            is_pass | (greedy.conditional_index == decoded.conditional_index)
        )
        return (
            jnp.where(legal, type_nll, 0.0),
            move_nll,
            build_nll,
            jnp.where(legal, type_nll + conditional_nll, 0.0),
            type_correct,
            move_correct,
            build_correct,
            hierarchical_correct,
            legal,
            is_move,
            is_build,
            is_pass,
            jnp.any(build_mask),
        )

    (
        type_nll,
        move_nll,
        build_nll,
        joint_nll,
        type_correct,
        move_correct,
        build_correct,
        hierarchical_correct,
        legal,
        is_move,
        is_build,
        is_pass,
        build_eligible,
    ) = jax.vmap(score_one)(
        outputs, batch.inputs.move_mask8, batch.inputs.build_mask, actions
    )
    value_nll = L.hl_gauss_cross_entropy(
        outputs.value_logits,
        batch.outcomes,
        num_bins=DEFAULT_SPEC.value_bins,
        value_min=-1.0,
        value_max=1.0,
        sigma=value_sigma,
    )
    value_absolute_error = jnp.abs(
        outputs.value.astype(jnp.float32) - batch.outcomes.astype(jnp.float32)
    )
    return ScoreRows(
        type_nll=type_nll,
        move_nll=move_nll,
        build_nll=build_nll,
        joint_nll=joint_nll,
        value_nll=value_nll,
        value_absolute_error=value_absolute_error,
        type_correct=type_correct,
        move_correct=move_correct,
        build_correct=build_correct,
        hierarchical_correct=hierarchical_correct,
        legal=legal,
        is_move=is_move,
        is_build=is_build,
        is_pass=is_pass,
        build_eligible=build_eligible,
    )


def _host_score_rows(value: ScoreRows) -> ScoreRows:
    return jax.tree.map(lambda item: np.asarray(jax.device_get(item)), value)


@dataclass
class MetricStats:
    samples: int = 0
    illegal: int = 0
    moves: int = 0
    builds: int = 0
    passes: int = 0
    build_eligible: int = 0
    type_nll_sum: float = 0.0
    move_nll_sum: float = 0.0
    build_nll_sum: float = 0.0
    joint_nll_sum: float = 0.0
    value_nll_sum: float = 0.0
    value_absolute_error_sum: float = 0.0
    type_correct: int = 0
    move_correct: int = 0
    build_correct: int = 0
    hierarchical_correct: int = 0

    def add(self, rows: ScoreRows, mask: np.ndarray | None = None) -> None:
        count = int(np.asarray(rows.legal).size)
        selected = np.ones((count,), bool) if mask is None else np.asarray(mask, bool)
        if selected.shape != (count,):
            raise ValueError("metric mask shape mismatch")
        if not np.any(selected):
            return
        for name in (
            "type_nll",
            "move_nll",
            "build_nll",
            "joint_nll",
            "value_nll",
            "value_absolute_error",
        ):
            values = np.asarray(getattr(rows, name))
            if values.shape != (count,) or np.any(~np.isfinite(values[selected])):
                raise EvaluationContractError(
                    f"non-finite or malformed evaluation metric {name}"
                )
        legal = np.asarray(rows.legal, bool)
        move = np.asarray(rows.is_move, bool)
        build = np.asarray(rows.is_build, bool)
        passed = np.asarray(rows.is_pass, bool)
        eligible = np.asarray(rows.build_eligible, bool)
        self.samples += int(np.count_nonzero(selected))
        self.illegal += int(np.count_nonzero(selected & ~legal))
        self.moves += int(np.count_nonzero(selected & move))
        self.builds += int(np.count_nonzero(selected & build))
        self.passes += int(np.count_nonzero(selected & passed))
        self.build_eligible += int(np.count_nonzero(selected & eligible))
        for field in (
            "type_nll_sum",
            "move_nll_sum",
            "build_nll_sum",
            "joint_nll_sum",
            "value_nll_sum",
            "value_absolute_error_sum",
        ):
            source = field.removesuffix("_sum")
            setattr(
                self,
                field,
                getattr(self, field)
                + float(np.sum(np.asarray(getattr(rows, source))[selected], dtype=np.float64)),
            )
        self.type_correct += int(
            np.count_nonzero(selected & np.asarray(rows.type_correct, bool))
        )
        self.move_correct += int(
            np.count_nonzero(selected & np.asarray(rows.move_correct, bool))
        )
        self.build_correct += int(
            np.count_nonzero(selected & np.asarray(rows.build_correct, bool))
        )
        self.hierarchical_correct += int(
            np.count_nonzero(selected & np.asarray(rows.hierarchical_correct, bool))
        )

    @staticmethod
    def _branch(loss: float, correct: int, denominator: int) -> dict[str, Any]:
        return {
            "denominator": denominator,
            "nll": None if denominator == 0 else loss / denominator,
            "accuracy": None if denominator == 0 else correct / denominator,
        }

    def summary(self, config: BC.BCConfig | None = None) -> dict[str, Any]:
        if self.samples < self.moves + self.builds + self.passes:
            raise AssertionError("action counts exceed sample count")
        separated_objective = None
        if config is not None and self.samples and self.moves and self.builds:
            separated_objective = (
                config.type_coefficient * self.type_nll_sum / self.samples
                + config.move_coefficient * self.move_nll_sum / self.moves
                + config.build_coefficient * self.build_nll_sum / self.builds
                + config.value_coefficient * self.value_nll_sum / self.samples
            )
        return {
            "samples": self.samples,
            "illegal_labels": self.illegal,
            "action_counts": {
                "move": self.moves,
                "build": self.builds,
                "pass": self.passes,
            },
            "build_eligible": self.build_eligible,
            "branches": {
                "type": self._branch(
                    self.type_nll_sum, self.type_correct, self.samples
                ),
                "move_given_move": self._branch(
                    self.move_nll_sum, self.move_correct, self.moves
                ),
                "build_given_build": self._branch(
                    self.build_nll_sum, self.build_correct, self.builds
                ),
                "value": {
                    "denominator": self.samples,
                    "nll": (
                        None if self.samples == 0 else self.value_nll_sum / self.samples
                    ),
                    "mean_absolute_error": (
                        None
                        if self.samples == 0
                        else self.value_absolute_error_sum / self.samples
                    ),
                },
            },
            "hierarchical_policy": {
                "denominator": self.samples,
                "joint_nll": (
                    None if self.samples == 0 else self.joint_nll_sum / self.samples
                ),
                "greedy_accuracy": (
                    None
                    if self.samples == 0
                    else self.hierarchical_correct / self.samples
                ),
            },
            "separated_bc_objective": separated_objective,
        }


def _mean(values: Iterable[float | None]) -> tuple[int, float | None]:
    present = [float(value) for value in values if value is not None]
    return len(present), None if not present else math.fsum(present) / len(present)


def macro_summary(groups: Sequence[MetricStats]) -> dict[str, Any]:
    """Unweighted macro metrics; empty conditional branches are excluded."""

    summaries = [group.summary() for group in groups if group.samples]

    def branch(name: str) -> dict[str, Any]:
        count_nll, nll = _mean(
            item["branches"][name]["nll"] for item in summaries
        )
        count_acc, accuracy = _mean(
            item["branches"][name]["accuracy"] for item in summaries
        )
        if count_nll != count_acc:
            raise AssertionError("macro branch denominators disagree")
        return {"groups": count_nll, "mean_nll": nll, "mean_accuracy": accuracy}

    value_groups, value_nll = _mean(
        item["branches"]["value"]["nll"] for item in summaries
    )
    mae_groups, value_mae = _mean(
        item["branches"]["value"]["mean_absolute_error"] for item in summaries
    )
    joint_groups, joint_nll = _mean(
        item["hierarchical_policy"]["joint_nll"] for item in summaries
    )
    accuracy_groups, joint_accuracy = _mean(
        item["hierarchical_policy"]["greedy_accuracy"] for item in summaries
    )
    if not (value_groups == mae_groups == joint_groups == accuracy_groups):
        raise AssertionError("macro all-sample metric denominators disagree")
    return {
        "groups": len(summaries),
        "branches": {
            "type": branch("type"),
            "move_given_move": branch("move_given_move"),
            "build_given_build": branch("build_given_build"),
            "value": {
                "groups": value_groups,
                "mean_nll": value_nll,
                "mean_absolute_error": value_mae,
            },
        },
        "hierarchical_policy": {
            "groups": joint_groups,
            "mean_joint_nll": joint_nll,
            "mean_greedy_accuracy": joint_accuracy,
        },
    }


class EvaluationAccumulator:
    """Streaming count-weighted and macro-ready held-out statistics."""

    def __init__(self, *, records: int, boards: int) -> None:
        if records <= 0 or boards <= 0:
            raise ValueError("evaluation population must contain records and boards")
        self.overall = MetricStats()
        self.phases = [MetricStats() for _ in R.PHASE_BOUNDS]
        self.actions = {name: MetricStats() for name in P.TYPE_NAMES}
        self.build_decisions = {
            "eligible_all": MetricStats(),
            "eligible_build_taken": MetricStats(),
            "eligible_nonbuild": MetricStats(),
            "ineligible": MetricStats(),
        }
        self.seats = [MetricStats(), MetricStats()]
        self.records = [MetricStats() for _ in range(records)]
        self.boards = [MetricStats() for _ in range(boards)]

    def add(self, rows: ScoreRows, batch: EvaluationBatch) -> None:
        host = _host_score_rows(rows)
        phases = np.asarray(jax.device_get(batch.batch.phases), np.int32)
        seats = np.asarray(jax.device_get(batch.seats), np.int32)
        records = np.asarray(jax.device_get(batch.batch.record_indices), np.int32)
        boards = np.asarray(jax.device_get(batch.board_indices), np.int32)
        size = int(np.asarray(host.legal).size)
        for name, values in (
            ("phases", phases),
            ("seats", seats),
            ("records", records),
            ("boards", boards),
        ):
            if values.shape != (size,):
                raise ValueError(f"evaluation {name} metadata shape mismatch")
        if (
            np.any((phases < 0) | (phases >= len(self.phases)))
            or np.any((seats < 0) | (seats >= 2))
            or np.any((records < 0) | (records >= len(self.records)))
            or np.any((boards < 0) | (boards >= len(self.boards)))
        ):
            raise EvaluationContractError("evaluation provenance index is out of range")

        self.overall.add(host)
        for index, stats in enumerate(self.phases):
            stats.add(host, phases == index)
        action_masks = (
            np.asarray(host.is_move, bool),
            np.asarray(host.is_build, bool),
            np.asarray(host.is_pass, bool),
        )
        for name, mask in zip(P.TYPE_NAMES, action_masks, strict=True):
            self.actions[name].add(host, mask)
        eligible = np.asarray(host.build_eligible, bool)
        build = np.asarray(host.is_build, bool)
        self.build_decisions["eligible_all"].add(host, eligible)
        self.build_decisions["eligible_build_taken"].add(host, eligible & build)
        self.build_decisions["eligible_nonbuild"].add(host, eligible & ~build)
        self.build_decisions["ineligible"].add(host, ~eligible)
        for index, stats in enumerate(self.seats):
            stats.add(host, seats == index)
        for index in np.unique(records):
            self.records[int(index)].add(host, records == index)
        for index in np.unique(boards):
            self.boards[int(index)].add(host, boards == index)

    def finalize(self, *, config: BC.BCConfig, expected_samples: int) -> dict[str, Any]:
        if self.overall.samples != expected_samples:
            raise EvaluationContractError(
                "evaluated sample count differs from authenticated population"
            )
        if self.overall.illegal:
            raise EvaluationContractError(
                f"held-out split contains {self.overall.illegal} illegal labels"
            )
        if self.overall.moves + self.overall.builds + self.overall.passes != expected_samples:
            raise EvaluationContractError("held-out action kinds do not partition samples")
        if any(item.samples == 0 for item in self.records):
            raise EvaluationContractError("an authenticated record produced no evaluation rows")
        if sum(item.samples for item in self.phases) != expected_samples:
            raise AssertionError("phase strata do not partition evaluation rows")
        if sum(item.samples for item in self.seats) != expected_samples:
            raise AssertionError("seat strata do not partition evaluation rows")
        build_partition = (
            self.build_decisions["eligible_nonbuild"].samples
            + self.build_decisions["eligible_build_taken"].samples
            + self.build_decisions["ineligible"].samples
        )
        if build_partition != expected_samples:
            raise AssertionError("build-decision strata do not partition evaluation rows")
        return {
            "count_weighted_actor_turns": self.overall.summary(config),
            "macro_over_records": macro_summary(self.records),
            "macro_over_canonical_boards": macro_summary(self.boards),
            "macro_over_nonempty_phases": macro_summary(self.phases),
            "macro_over_nonempty_seats": macro_summary(self.seats),
            "strata": {
                "phase": {
                    name: stats.summary(config)
                    for name, stats in zip(PHASE_NAMES, self.phases, strict=True)
                },
                "action_type": {
                    name: self.actions[name].summary(config)
                    for name in P.TYPE_NAMES
                },
                "build_decision": {
                    name: stats.summary(config)
                    for name, stats in self.build_decisions.items()
                },
                "seat": {
                    f"seat_{index}": stats.summary(config)
                    for index, stats in enumerate(self.seats)
                },
            },
        }


@functools.lru_cache(maxsize=1)
def _evaluation_scan_functions():
    """Compile one public-state scan shared by every padded trajectory."""

    @jax.jit
    def first(
        armies,
        owners,
        castles,
        mountains,
        generals,
        dims,
        seat,
    ):
        frame = R._wire_from_compact_arrays(
            armies,
            owners,
            castles,
            mountains,
            generals,
            jnp.int32(0),
            seat,
        )
        memory = M.init_from_frame(frame)
        history = H.init_from_frame(frame)
        inputs = H.actor_inputs(frame, memory, history, seat, dims)
        return memory, history, inputs

    @functools.partial(jax.jit, donate_argnums=(0, 1))
    def chunk(
        memory,
        history,
        armies,
        owners,
        castles,
        mountains,
        generals,
        dims,
        seat,
        ticks,
    ):
        def body(carry, values):
            current_memory, current_history = carry
            army, owner, castle, tick = values
            frame = R._wire_from_compact_arrays(
                army,
                owner,
                castle,
                mountains,
                generals,
                tick,
                seat,
            )
            current_memory = M.update(current_memory, frame)
            current_history = H.update(current_history, frame)
            inputs = H.actor_inputs(
                frame,
                current_memory,
                current_history,
                seat,
                dims,
            )
            return (current_memory, current_history), inputs

        (memory, history), inputs = jax.lax.scan(
            body,
            (memory, history),
            (armies, owners, castles, ticks),
        )
        return memory, history, inputs

    return first, chunk


def _padded_compact_arrays(
    compact: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project compact arrays onto the fixed 21x21 actor canvas."""

    height, width = int(compact["height"]), int(compact["width"])
    side = DEFAULT_SPEC.board_size
    if not 1 <= height <= side or not 1 <= width <= side:
        raise EvaluationContractError("held-out board does not fit the actor canvas")
    source_armies = np.asarray(compact["armies"], np.int32)
    source_owners = np.asarray(compact["owners"], np.int32)
    total = int(source_armies.shape[0])
    armies = np.zeros((total, side, side), np.int32)
    owners = np.full((total, side, side), -1, np.int32)
    armies[:, :height, :width] = source_armies
    owners[:, :height, :width] = source_owners

    # Outside the real dimensions is impassable.  Passing the retained real
    # dimensions to H.actor_inputs keeps the active canvas and all public
    # features byte-equivalent to reconstruction on the exact HxW grid.
    mountains = np.ones((side, side), bool)
    mountains[:height, :width] = np.asarray(compact["mountains"], bool)
    generals = np.zeros((side, side), bool)
    for row, col in np.asarray(compact["generals"], np.int32):
        generals[int(row), int(col)] = True
    castles = np.zeros((total, side, side), bool)
    for built_at, _, row, col, _ in np.asarray(
        compact["castle_builds"], np.int32
    ).reshape(-1, 5):
        castles[int(built_at) + 1 :, int(row), int(col)] = True
    return armies, owners, castles, mountains, generals


def _require_legal_host_labels(
    inputs: H.LG45ActorInputs,
    actions: np.ndarray,
    ticks: np.ndarray,
) -> None:
    """Vector-check expert labels before any model score can consume them."""

    actions = np.asarray(actions, np.int32)
    ticks = np.asarray(ticks, np.int32)
    if actions.ndim != 2 or actions.shape != (ticks.size, P.ACTION_SIZE):
        raise EvaluationContractError("held-out action batch shape mismatch")
    kinds, rows, cols, directions, splits = actions.T
    legal = kinds == P.ENGINE_KIND_PASS
    spatial = (
        (rows >= 0)
        & (rows < DEFAULT_SPEC.board_size)
        & (cols >= 0)
        & (cols < DEFAULT_SPEC.board_size)
    )
    move_candidates = (
        (kinds == P.ENGINE_KIND_MOVE)
        & spatial
        & (directions >= 0)
        & (directions < P.NUM_DIRECTIONS)
        & ((splits == 0) | (splits == 1))
    )
    move_rows = np.flatnonzero(move_candidates)
    if move_rows.size:
        legal[move_rows] = np.asarray(inputs.move_mask8, bool)[
            move_rows,
            directions[move_rows] + 4 * splits[move_rows],
            rows[move_rows],
            cols[move_rows],
        ]
    build_candidates = (kinds == P.ENGINE_KIND_BUILD) & spatial
    build_rows = np.flatnonzero(build_candidates)
    if build_rows.size:
        legal[build_rows] = np.asarray(inputs.build_mask, bool)[
            build_rows,
            rows[build_rows],
            cols[build_rows],
        ]
    if not np.all(legal):
        first = int(np.flatnonzero(~legal)[0])
        raise EvaluationContractError(
            f"expert label is illegal at tick {int(ticks[first])}"
        )


class EvaluationDataset:
    """Read-only, authenticated development/final action-label population."""

    def __init__(
        self,
        manifest_path: str | os.PathLike[str],
        *,
        expected_sha256: str,
        split: str,
    ) -> None:
        if split not in EVALUATION_SPLITS:
            raise ValueError(
                f"held-out split must be one of {sorted(EVALUATION_SPLITS)}"
            )
        expected_sha256 = _require_sha256(
            expected_sha256, "expected split manifest SHA-256"
        )
        source = Path(manifest_path)
        _safe_regular_file(source, "split manifest")
        if K.file_sha256(source) != expected_sha256:
            raise EvaluationContractError("split manifest file digest mismatch")
        raw_manifest = _strict_json(source.read_bytes(), "split manifest")
        if type(raw_manifest) is not dict:
            raise EvaluationContractError("split manifest must be an object")
        try:
            manifest = R4.load_split_manifest(source)
        except (R4.ReplayFormatError, OSError, ValueError, TypeError) as error:
            raise EvaluationContractError(str(error)) from error
        selected = [
            record for record in manifest["records"] if record.get("split") == split
        ]
        if not selected:
            raise EvaluationContractError(f"authenticated split {split!r} is empty")

        records: list[dict[str, Any]] = []
        record_indices: list[int] = []
        ticks: list[int] = []
        seats: list[int] = []
        phases: list[int] = []
        builds: list[bool] = []
        action_counts = {name: 0 for name in P.TYPE_NAMES}
        verified_paths: dict[str, str] = {}
        payload_identities = []
        board_order: list[str] = []
        board_to_index: dict[str, int] = {}
        board_seats: dict[str, set[int]] = {}

        for record_index, record_value in enumerate(selected):
            record = dict(record_value)
            compact_value = record.get("compact_path")
            compact_digest = record.get("compact_sha256")
            board = record.get("canonical_initial_board_sha256")
            if type(compact_value) is not str:
                raise EvaluationContractError("split compact path is invalid")
            _require_sha256(compact_digest, "split compact SHA-256")
            _require_sha256(board, "canonical board SHA-256")
            compact_path = Path(compact_value)
            if not compact_path.is_absolute():
                compact_path = source.parent / compact_path
            _safe_regular_file(compact_path, "compact payload")
            resolved = os.fspath(compact_path.resolve())
            prior = verified_paths.get(resolved)
            if prior is None:
                if K.file_sha256(compact_path) != compact_digest:
                    raise EvaluationContractError(
                        f"compact digest mismatch for {compact_path}"
                    )
                verified_paths[resolved] = compact_digest
            elif prior != compact_digest:
                raise EvaluationContractError(
                    "one compact path has conflicting declared digests"
                )
            try:
                compact = R4.load_compact(compact_path)
                seat, record_ticks = R._validate_record(record, compact, split)
            except (R4.ReplayFormatError, R.ReplayFormatError, ValueError) as error:
                raise EvaluationContractError(str(error)) from error
            record["_compact_path"] = resolved
            record["_ticks"] = record_ticks
            record["_record_index"] = record_index
            if board not in board_to_index:
                board_to_index[board] = len(board_order)
                board_order.append(board)
            record["_board_index"] = board_to_index[board]
            board_seats.setdefault(board, set()).add(seat)
            records.append(record)
            payload_identities.append(
                {
                    "record_id": record["record_id"],
                    "compact_sha256": compact_digest,
                    "canonical_initial_board_sha256": board,
                    "seat": seat,
                }
            )
            actions = np.asarray(compact["actions"], np.int32)[record_ticks, seat]
            for tick, action in zip(record_ticks, actions, strict=True):
                kind = int(action[0])
                if kind == P.ENGINE_KIND_MOVE:
                    name = "move"
                elif kind == P.ENGINE_KIND_BUILD:
                    name = "build"
                elif kind == P.ENGINE_KIND_PASS:
                    name = "pass"
                else:
                    raise EvaluationContractError("held-out label has unknown action kind")
                tick_int = int(tick)
                action_counts[name] += 1
                record_indices.append(record_index)
                ticks.append(tick_int)
                seats.append(seat)
                phases.append(R.phase_for_tick(tick_int))
                builds.append(kind == P.ENGINE_KIND_BUILD)

        if not ticks:
            raise EvaluationContractError("held-out split has no labelled actor turns")
        self.manifest_path = source.resolve()
        self.expected_sha256 = expected_sha256
        self.manifest = manifest
        self.split = split
        self.records = tuple(records)
        self.record_indices = np.asarray(record_indices, np.int32)
        self.ticks = np.asarray(ticks, np.int32)
        self.seats = np.asarray(seats, np.int8)
        self.phases = np.asarray(phases, np.int8)
        self.is_build = np.asarray(builds, bool)
        self.board_digests = tuple(board_order)
        self._verified_paths = dict(verified_paths)

        index_digest = hashlib.sha256()
        index_digest.update(canonical_json(payload_identities))
        for array in (
            self.record_indices,
            self.ticks,
            self.seats,
            self.phases,
            self.is_build,
        ):
            value = np.ascontiguousarray(array)
            index_digest.update(value.dtype.str.encode("ascii"))
            index_digest.update(canonical_json(list(value.shape)))
            index_digest.update(value.tobytes(order="C"))
        board_set_sha256 = hashlib.sha256(
            canonical_json(sorted(board_order))
        ).hexdigest()
        phase_counts = [
            int(np.count_nonzero(self.phases == index))
            for index in range(len(R.PHASE_BOUNDS))
        ]
        seat_counts = [int(np.count_nonzero(self.seats == seat)) for seat in (0, 1)]
        ratings = manifest["ratings"]
        self.attestation = {
            "format": "generals-bots.lg45-heldout-evaluation-dataset",
            "version": 1,
            "split": split,
            "split_manifest_sha256": expected_sha256,
            "split_payload_sha256": manifest["payload_sha256"],
            "ratings_sha256": ratings["sha256"],
            "corpus_content_sha256": manifest.get("corpus", {}).get(
                "content_sha256"
            ),
            "ordered_payload_sha256": hashlib.sha256(
                canonical_json(payload_identities)
            ).hexdigest(),
            "sample_index_sha256": index_digest.hexdigest(),
            "canonical_board_set_sha256": board_set_sha256,
            "records": len(records),
            "samples": len(ticks),
            "canonical_boards": len(board_order),
            "canonical_boards_with_both_labeled_seats": sum(
                seats_for_board == {0, 1} for seats_for_board in board_seats.values()
            ),
            "seat_samples": seat_counts,
            "phase_samples": phase_counts,
            "action_counts": action_counts,
            "record_ids_unique": len({item["record_id"] for item in records})
            == len(records),
            "canonical_board_digests_unique": len(set(board_order))
            == len(board_order),
            "d4_canonical_board_identity": True,
            "d4_augmentation": False,
            "evaluated_symmetries": [0],
        }
        self.attestation["attestation_sha256"] = hashlib.sha256(
            canonical_json(self.attestation)
        ).hexdigest()

    def __len__(self) -> int:
        return int(self.ticks.size)

    def _compact_for_record(self, record: Mapping[str, Any]) -> dict[str, Any]:
        path = Path(record["_compact_path"])
        _safe_regular_file(path, "compact payload")
        if K.file_sha256(path) != record["compact_sha256"]:
            raise EvaluationContractError("compact payload changed during evaluation")
        try:
            return R4.load_compact(path)
        except (R4.ReplayFormatError, OSError, ValueError) as error:
            raise EvaluationContractError(str(error)) from error

    @staticmethod
    def _make_batch(buffers: Mapping[str, list[Any]]) -> EvaluationBatch:
        def merge(name: str):
            values = buffers[name]
            if not values:
                raise AssertionError("cannot flush an empty evaluation batch")
            return values[0] if len(values) == 1 else jnp.concatenate(values)

        inputs = H.LG45ActorInputs(
            planes=merge("planes"),
            history=merge("history"),
            move_mask8=merge("move_mask8"),
            build_mask=merge("build_mask"),
            active=merge("active"),
        )
        return EvaluationBatch(
            batch=R.BCBatch(
                inputs=inputs,
                actions=jnp.asarray(merge("actions"), jnp.int32),
                outcomes=jnp.asarray(merge("outcomes"), jnp.float32),
                phases=jnp.asarray(merge("phases"), jnp.int32),
                is_build=jnp.asarray(merge("builds"), jnp.bool_),
                record_indices=jnp.asarray(merge("records"), jnp.int32),
                ticks=jnp.asarray(merge("ticks"), jnp.int32),
            ),
            seats=jnp.asarray(merge("seats"), jnp.int32),
            board_indices=jnp.asarray(merge("boards"), jnp.int32),
        )

    def _iter_record_rows(
        self, record: Mapping[str, Any]
    ) -> Iterator[dict[str, Any]]:
        compact = self._compact_for_record(record)
        seat = int(record["seat"])
        expected_ticks = np.asarray(record["_ticks"], np.int32)
        if expected_ticks.size == 0:
            raise EvaluationContractError(
                "an authenticated record has no labelled actor turns"
            )
        realized_ticks = np.flatnonzero(
            np.asarray(compact["labelled"], bool)[:, seat]
        ).astype(np.int32, copy=False)
        if not np.array_equal(realized_ticks, expected_ticks):
            raise EvaluationContractError(
                "held-out labels changed during chronological reconstruction"
            )
        try:
            armies, owners, castles, mountains, generals = (
                _padded_compact_arrays(compact)
            )
        except (IndexError, TypeError, ValueError) as error:
            if isinstance(error, EvaluationContractError):
                raise
            raise EvaluationContractError(
                "held-out compact spatial history is invalid"
            ) from error
        actions = np.asarray(compact["actions"], np.int32)[:, seat]
        winner = int(compact["winner"])
        outcome = 0.0 if winner not in (0, 1) else (1.0 if winner == seat else -1.0)
        dims = jnp.asarray(
            (int(compact["height"]), int(compact["width"])), jnp.int32
        )
        first, chunk = _evaluation_scan_functions()
        memory, history, first_inputs = first(
            jnp.asarray(armies[0]),
            jnp.asarray(owners[0]),
            jnp.asarray(castles[0]),
            jnp.asarray(mountains),
            jnp.asarray(generals),
            dims,
            jnp.int32(seat),
        )
        seen: list[int] = []

        def make_rows(
            inputs: H.LG45ActorInputs, ticks: np.ndarray
        ) -> dict[str, Any]:
            selected_actions = actions[ticks]
            _require_legal_host_labels(inputs, selected_actions, ticks)
            kinds = selected_actions[:, 0]
            count = int(ticks.size)
            seen.extend(int(tick) for tick in ticks)
            return {
                "planes": inputs.planes,
                "history": inputs.history,
                "move_mask8": inputs.move_mask8,
                "build_mask": inputs.build_mask,
                "active": inputs.active,
                "actions": jnp.asarray(selected_actions, jnp.int32),
                "outcomes": np.full((count,), outcome, np.float32),
                "phases": np.asarray(
                    [R.phase_for_tick(int(tick)) for tick in ticks], np.int32
                ),
                "builds": kinds == P.ENGINE_KIND_BUILD,
                "records": np.full(
                    (count,), int(record["_record_index"]), np.int32
                ),
                "ticks": ticks,
                "seats": np.full((count,), seat, np.int32),
                "boards": np.full(
                    (count,), int(record["_board_index"]), np.int32
                ),
            }

        if expected_ticks[0] == 0:
            yield make_rows(
                jax.tree.map(lambda value: value[None], first_inputs),
                expected_ticks[:1],
            )

        stop = int(expected_ticks[-1]) + 1
        for start in range(1, stop, EVALUATION_SCAN_CHUNK):
            end = min(start + EVALUATION_SCAN_CHUNK, stop)
            count = end - start
            pad = EVALUATION_SCAN_CHUNK - count
            army_chunk = np.pad(
                armies[start:end], ((0, pad), (0, 0), (0, 0)), mode="edge"
            )
            owner_chunk = np.pad(
                owners[start:end], ((0, pad), (0, 0), (0, 0)), mode="edge"
            )
            castle_chunk = np.pad(
                castles[start:end], ((0, pad), (0, 0), (0, 0)), mode="edge"
            )
            tick_chunk = np.pad(
                np.arange(start, end, dtype=np.int32), (0, pad), mode="edge"
            )
            memory, history, chunk_inputs = chunk(
                memory,
                history,
                jnp.asarray(army_chunk),
                jnp.asarray(owner_chunk),
                jnp.asarray(castle_chunk),
                jnp.asarray(mountains),
                jnp.asarray(generals),
                dims,
                jnp.int32(seat),
                jnp.asarray(tick_chunk),
            )
            selected_ticks = expected_ticks[
                (expected_ticks >= start) & (expected_ticks < end)
            ]
            if selected_ticks.size:
                local = selected_ticks - start
                selected_inputs = jax.tree.map(
                    lambda value: value[local], chunk_inputs
                )
                yield make_rows(selected_inputs, selected_ticks)
        if seen != expected_ticks.tolist():
            raise EvaluationContractError(
                "held-out labels changed during chronological reconstruction"
            )

    def iter_batches(self, batch_size: int) -> Iterator[EvaluationBatch]:
        """Emit fixed batches from bounded chronological record scans."""

        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("evaluation batch size must be positive")
        buffers: dict[str, list[Any]] = {
            name: []
            for name in (
                "planes",
                "history",
                "move_mask8",
                "build_mask",
                "active",
                "actions",
                "outcomes",
                "phases",
                "builds",
                "records",
                "ticks",
                "seats",
                "boards",
            )
        }
        buffered = 0

        def flush() -> EvaluationBatch:
            result = self._make_batch(buffers)
            for values in buffers.values():
                values.clear()
            return result

        emitted = 0
        for record in self.records:
            for rows in self._iter_record_rows(record):
                row_count = int(rows["ticks"].size)
                offset = 0
                while offset < row_count:
                    take = min(batch_size - buffered, row_count - offset)
                    end = offset + take
                    for name, values in rows.items():
                        buffers[name].append(values[offset:end])
                    offset = end
                    buffered += take
                    emitted += take
                    if buffered == batch_size:
                        yield flush()
                        buffered = 0
        if buffered:
            yield flush()
        if emitted != len(self):
            raise EvaluationContractError("held-out evaluation emitted wrong sample count")

    def revalidate(self) -> None:
        """Prove the manifest, ratings, and compact payloads remained immutable."""

        _safe_regular_file(self.manifest_path, "split manifest")
        if K.file_sha256(self.manifest_path) != self.expected_sha256:
            raise EvaluationContractError("split manifest changed during evaluation")
        ratings_value = self.manifest["ratings"]["path"]
        ratings_path = Path(ratings_value)
        if not ratings_path.is_absolute():
            ratings_path = self.manifest_path.parent / ratings_path
        _safe_regular_file(ratings_path, "ratings source")
        if K.file_sha256(ratings_path) != self.manifest["ratings"]["sha256"]:
            raise EvaluationContractError("ratings source changed during evaluation")
        for path_value, digest in self._verified_paths.items():
            path = Path(path_value)
            _safe_regular_file(path, "compact payload")
            if K.file_sha256(path) != digest:
                raise EvaluationContractError("compact payload changed during evaluation")


def _expected_model_json() -> dict[str, Any]:
    return _jsonable(asdict(DEFAULT_SPEC))


_BASE_CHECKPOINT_FIELDS = {
    "format",
    "version",
    "config",
    "config_sha256",
    "data",
    "source",
    "model",
    "runtime",
    "contract_sha256",
}
_FORK_CHECKPOINT_FIELDS = _BASE_CHECKPOINT_FIELDS | {"data_sha256", "fork"}
_PILOT_CHECKPOINT_FIELDS = _BASE_CHECKPOINT_FIELDS | {"data_sha256", "pilot"}
_FORK_FIELDS = {
    "format",
    "version",
    "arm",
    "paired_d4_coefficient",
    "pair",
    "parent",
    "immutable_parent_run",
    "materialization",
    "lineage_examples",
    "sampler_clock",
    "parent_mutation_allowed",
}
_FORK_SOURCE_FIELDS = {
    "format",
    "version",
    "algorithm",
    "base_source",
    "files",
    "source_sha256",
}
_FORK_RUNTIME_FIELDS = {
    "requested_platform",
    "compute_dtype",
    "master_dtype",
    "identity",
    "requirements",
}
_FORK_RUNTIME_IDENTITY_FIELDS = {
    "backend",
    "devices",
    "jax_version",
    "jaxlib_version",
    "numpy_version",
    "python_cache_tag",
    "python_executable",
    "python_prefix",
    "python_version",
}
_FORK_RUNTIME_REQUIREMENT_FIELDS = {
    "device_count",
    "device_kind",
    "minimum_device_memory_bytes",
    "materialization_cache",
}
_PILOT_FIELDS = {
    "format",
    "version",
    "architecture",
    "immutable_v2_parent",
    "initialization",
    "state_transition",
    "optimizer",
    "child_clocks",
    "active_depth",
    "microbatch_size",
    "gradient_accumulation_steps",
    "effective_batch_size",
    "optimizer_schedule",
    "paired_symmetry_schedule",
    "checkpoint_window",
    "epoch_plan",
    "shared_cache",
    "checkpoint_rotation",
    "build_auxiliary",
    "dynamic_d4_coefficient",
    "cell_region_auxiliary",
}
_PILOT_PARENT_FIELDS = {
    "format",
    "version",
    *XP.ImmutableV2Parent.__dataclass_fields__,
    "mutation_allowed",
}
_PILOT_SHARED_CACHE_FIELDS = {
    "materialization",
    "authenticated_data_sha256",
    "open_contract",
}
_PILOT_RUNTIME_CACHE_FIELDS = {"mode", "shard_size"}
_PILOT_ARCHITECTURE_CONFIGS = {
    "patch49-reset": "configs/lg45/model.json",
    "adaptive-role": "configs/lg45_adaptive_roles/model.json",
    "cell-region-k32": "configs/lg45_cell_region/model.json",
}
_PILOT_INITIALIZATION_FIELDS = {
    "patch49-reset": {
        "format",
        "version",
        "kind",
        "parent_sha256",
        "parent_weight_abi_version",
        "child_weight_abi_version",
        "child_semantic_sha256",
        "optimizer_state",
        "child_clocks",
        "rng_state",
        "step_zero_actor_equivalence",
        "copied_tensor_count",
        "fresh_tensor_count",
        "copied_parameter_count",
        "fresh_parameter_count",
        "total_parameter_count",
        "copied_names_sha256",
        "fresh_names_sha256",
        "lineage_sha256",
    },
    "adaptive-role": {
        "format",
        "version",
        "kind",
        "comparison_class",
        "parent_weight_abi_version",
        "parent_sha256",
        "child_weight_abi_version",
        "child_semantic_sha256",
        "optimizer_state",
        "copy_rule",
        "role_adapter",
        "from_scratch_role_layer_scale",
        "partial_v2_role_layer_scale",
        "step_zero_actor_equivalence",
        "fair_final_policy",
        "copied_tensor_count",
        "fresh_tensor_count",
        "copied_parameter_count",
        "fresh_parameter_count",
        "total_parameter_count",
        "copied_names_sha256",
        "fresh_names_sha256",
        "lineage_sha256",
    },
    "cell-region-k32": {
        "format",
        "version",
        "kind",
        "parent_weight_abi_version",
        "parent_sha256",
        "child_weight_abi_version",
        "child_semantic_sha256",
        "optimizer_state",
        "fair_final_policy",
        "copy_rule",
        "region_and_extra_local_tensors",
        "relative_position_bias",
        "from_scratch_extra_decoder_layer_scale",
        "partial_v2_extra_decoder_layer_scale",
        "partial_v2_zeroed_decoder_blocks",
        "copied_tensor_count",
        "fresh_tensor_count",
        "copied_parameter_count",
        "fresh_parameter_count",
        "total_parameter_count",
        "copied_names_sha256",
        "fresh_names_sha256",
        "lineage_sha256",
    },
}


def _expected_model(config: BC.BCConfig) -> dict[str, Any]:
    return {
        "name": "lg-45",
        "spec": _expected_model_json(),
        "parameter_count": 45_933_583,
        "mac_per_reply": 3_326_498_112,
        "full_blocks": 11,
        "active_depth": config.active_depth,
        "checkpoint_topology": "one-full-tree",
    }


def _validate_model_contract(model: Any, config: BC.BCConfig) -> None:
    if type(model) is not dict or model != _expected_model(config):
        raise EvaluationContractError("checkpoint LG-45 model contract mismatch")


def _validate_fork_source_identity(
    value: Any,
    *,
    expected_sha256: str,
    root: Path,
) -> dict[str, Any]:
    """Validate the exact composite source ledger emitted by the fork runner."""

    if type(value) is not dict or set(value) != _FORK_SOURCE_FIELDS:
        raise EvaluationContractError("fork source identity fields mismatch")
    if (
        value["format"] != V2_RUN.SOURCE_FORMAT
        or value["version"] != V2_RUN.SOURCE_VERSION
        or value["algorithm"] != "sha256"
    ):
        raise EvaluationContractError("fork source identity format/version mismatch")
    base = value["base_source"]
    if (
        type(base) is not dict
        or type(base.get("files")) is not dict
        or set(base["files"]) != set(V2_RUN.BASE.SOURCE_FILES)
    ):
        raise EvaluationContractError("fork base-source ledger fields mismatch")
    base_digest = _require_sha256(
        base.get("source_sha256"), "fork base-source SHA-256"
    )
    validate_source_identity(
        base,
        expected_sha256=base_digest,
        root=root,
        expected_format=V2_RUN.BASE.SOURCE_FORMAT,
        expected_version=V2_RUN.BASE.SOURCE_VERSION,
    )
    files = value["files"]
    if type(files) is not dict or set(files) != set(V2_RUN.FORK_SOURCE_FILES):
        raise EvaluationContractError("fork extension-source ledger fields mismatch")
    for relative in V2_RUN.FORK_SOURCE_FILES:
        declared = _require_sha256(
            files.get(relative), f"fork source digest for {relative}"
        )
        if K.file_sha256(_source_file(root, relative)) != declared:
            raise EvaluationContractError(
                f"fork source dependency changed: {relative}"
            )
    body = {
        "format": value["format"],
        "version": value["version"],
        "algorithm": value["algorithm"],
        "base_source": value["base_source"],
        "files": value["files"],
    }
    computed = hashlib.sha256(canonical_json(body)).hexdigest()
    expected_sha256 = _require_sha256(
        expected_sha256, "expected fork source SHA-256"
    )
    if value["source_sha256"] != computed or computed != expected_sha256:
        raise EvaluationContractError("fork source identity digest mismatch")
    return _jsonable(value)


def _validate_pilot_source_identity(
    value: Any,
    *,
    expected_sha256: str,
    root: Path,
) -> dict[str, Any]:
    """Require the exact live composite ledger emitted by the pilot runner."""

    expected_sha256 = _require_sha256(
        expected_sha256, "expected pilot source SHA-256"
    )
    try:
        current = PILOT_RUN.source_identity(root)
    except (OSError, TypeError, ValueError) as error:
        raise EvaluationContractError(
            "pilot source identity cannot be recomputed"
        ) from error
    if (
        type(value) is not dict
        or value != current
        or value.get("source_sha256") != expected_sha256
    ):
        raise EvaluationContractError("pilot source identity differs from live source")
    return _jsonable(value)


def _parse_pilot_parent(value: Any) -> XP.ImmutableV2Parent:
    if type(value) is not dict or set(value) != _PILOT_PARENT_FIELDS:
        raise EvaluationContractError("pilot parent identity fields mismatch")
    if (
        value["format"] != XP.PILOT_PARENT_FORMAT
        or value["version"] != XP.PILOT_PARENT_VERSION
        or value["mutation_allowed"] is not False
    ):
        raise EvaluationContractError("pilot parent identity semantics mismatch")
    try:
        return XP.ImmutableV2Parent(
            **{
                name: value[name]
                for name in XP.ImmutableV2Parent.__dataclass_fields__
            }
        )
    except (XP.PilotContractError, TypeError, ValueError) as error:
        raise EvaluationContractError(str(error)) from error


def _pilot_parent_run_from_checkpoint(path: Path) -> Path:
    checkpoints = next(
        (parent for parent in path.parents if parent.name == "checkpoints"),
        None,
    )
    if checkpoints is None or checkpoints.parent == checkpoints:
        raise EvaluationContractError(
            "pilot parent checkpoint is outside a checkpoints tree"
        )
    return checkpoints.parent


def _validate_pilot_parent_evidence(
    root: Path,
    parent: XP.ImmutableV2Parent,
) -> Path:
    """Resolve one immutable v2 parent and authenticate its external contract."""

    artifacts = root / "artifacts"
    try:
        info = artifacts.lstat()
    except OSError as error:
        raise EvaluationContractError(
            "pilot parent artifact tree is missing"
        ) from error
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise EvaluationContractError("pilot parent artifact tree is unsafe")
    expected_name = (
        f"step-{parent.checkpoint_step:08d}-"
        f"{parent.checkpoint_sha256[:12]}.checkpoint"
    )
    matches = []
    for candidate in artifacts.rglob(expected_name):
        _safe_regular_file(candidate, "pilot immutable parent checkpoint")
        if K.file_sha256(candidate) == parent.checkpoint_sha256:
            matches.append(candidate.resolve())
    if len(matches) != 1:
        raise EvaluationContractError(
            "pilot immutable parent checkpoint evidence is missing or ambiguous"
        )
    parent_run = _pilot_parent_run_from_checkpoint(matches[0]).resolve()
    contract_path = parent_run / "contract.json"
    _safe_regular_file(contract_path, "pilot immutable parent contract")
    try:
        contract = K.validate_run_contract(
            _strict_json(
                contract_path.read_bytes(), "pilot immutable parent contract"
            )
        )
        parent_config = BC.BCConfig.from_dict(contract["config"])
    except (K.CheckpointFormatError, TypeError, ValueError) as error:
        raise EvaluationContractError(
            "pilot immutable parent contract is invalid"
        ) from error
    source = contract.get("source")
    data = contract.get("data")
    if (
        contract.get("contract_sha256") != parent.run_contract_sha256
        or contract.get("config_sha256") != parent.config_sha256
        or parent_config.sha256 != parent.config_sha256
        or type(source) is not dict
        or source.get("source_sha256") != parent.source_sha256
        or type(data) is not dict
        or XP.identity_sha256(data) != parent.data_sha256
    ):
        raise EvaluationContractError("pilot immutable parent lineage differs")
    return parent_run


def _names_sha256(names: Sequence[str], *, sort_names: bool) -> str:
    payload = list(names)
    if sort_names:
        payload.sort()
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


@functools.lru_cache(maxsize=3)
def _pilot_copy_ledger(architecture: str) -> dict[str, Any]:
    parent_shapes = jax.eval_shape(
        lambda key: N.init_actor(key, DEFAULT_SPEC),
        jax.random.PRNGKey(0),
    )
    parent_named = dict(N.named_parameters(parent_shapes))
    if architecture == "patch49-reset":
        copied = [name for name, _ in N.named_parameters(parent_shapes)]
        sizes = [int(value.size) for _, value in N.named_parameters(parent_shapes)]
        return {
            "copied_tensor_count": len(copied),
            "fresh_tensor_count": 0,
            "copied_parameter_count": sum(sizes),
            "fresh_parameter_count": 0,
            "total_parameter_count": sum(sizes),
            "copied_names_sha256": XP.identity_sha256(copied),
            "fresh_names_sha256": XP.identity_sha256([]),
        }
    if architecture == "adaptive-role":
        network = AR
        spec = ADAPTIVE_ROLE_DEFAULT_SPEC
    elif architecture == "cell-region-k32":
        network = CR
        spec = CELL_REGION_K32_SPEC
    else:
        raise EvaluationContractError("pilot architecture is unsupported")
    child = network.named_parameters(network.abstract_parameters(spec))
    copied: list[str] = []
    fresh: list[str] = []
    sizes: dict[str, int] = {}
    for name, value in child:
        candidate = parent_named.get(name)
        permitted = (
            not name.startswith("role_adapter.")
            if architecture == "adaptive-role"
            else CR._v2_copy_permitted(name)
        )
        compatible = (
            permitted
            and candidate is not None
            and tuple(candidate.shape) == tuple(value.shape)
            and jnp.dtype(candidate.dtype) == jnp.dtype(value.dtype)
        )
        (copied if compatible else fresh).append(name)
        sizes[name] = int(value.size)
    copied_count = sum(sizes[name] for name in copied)
    fresh_count = sum(sizes[name] for name in fresh)
    return {
        "copied_tensor_count": len(copied),
        "fresh_tensor_count": len(fresh),
        "copied_parameter_count": copied_count,
        "fresh_parameter_count": fresh_count,
        "total_parameter_count": copied_count + fresh_count,
        "copied_names_sha256": _names_sha256(copied, sort_names=True),
        "fresh_names_sha256": _names_sha256(fresh, sort_names=True),
    }


def _validate_pilot_initialization(
    value: Any,
    *,
    config: XP.PilotConfig,
    parent: XP.ImmutableV2Parent,
) -> dict[str, Any]:
    architecture = config.architecture
    if (
        type(value) is not dict
        or set(value) != _PILOT_INITIALIZATION_FIELDS[architecture]
    ):
        raise EvaluationContractError(
            "pilot initialization lineage fields mismatch"
        )
    ledger = _pilot_copy_ledger(architecture)
    common = {
        "version": 1,
        "kind": XP.initialization_kind(architecture),
        "parent_sha256": parent.checkpoint_sha256,
        "parent_weight_abi_version": 2,
        "child_semantic_sha256": config.architecture_semantic_sha256,
        "optimizer_state": "reset-required",
        **ledger,
    }
    if architecture == "patch49-reset":
        expected = {
            "format": "generals-bots.lg45-patch49-reset-initialization",
            **common,
            "child_weight_abi_version": N.WEIGHT_ABI_VERSION,
            "child_clocks": "reset-required",
            "rng_state": "reset-from-initialization-seed",
            "step_zero_actor_equivalence": "bit-identical-parameters",
        }
    elif architecture == "adaptive-role":
        expected = {
            "format": f"{AR.ADAPTIVE_ROLE_MODEL_FORMAT}-partial-initialization",
            **common,
            "child_weight_abi_version": ADAPTIVE_ROLE_WEIGHT_ABI_VERSION,
            "comparison_class": "cheap-diagnostic-not-matched-finalist",
            "copy_rule": "exact-semantic-name-shape-and-dtype",
            "role_adapter": "fresh",
            "from_scratch_role_layer_scale": (
                ADAPTIVE_ROLE_DEFAULT_SPEC.role_layer_scale_init
            ),
            "partial_v2_role_layer_scale": 0.0,
            "step_zero_actor_equivalence": "exact",
            "fair_final_policy": "matched-random-seeds-required",
        }
    else:
        expected = {
            "format": f"{CR.CELL_REGION_MODEL_FORMAT}-partial-initialization",
            **common,
            "child_weight_abi_version": CELL_REGION_WEIGHT_ABI_VERSION,
            "fair_final_policy": "matched-random-seeds-required",
            "copy_rule": "exact-semantic-name-shape-and-dtype",
            "region_and_extra_local_tensors": "fresh",
            "relative_position_bias": "fresh-coordinate-semantics-changed",
            "from_scratch_extra_decoder_layer_scale": 0.02,
            "partial_v2_extra_decoder_layer_scale": 0.0,
            "partial_v2_zeroed_decoder_blocks": list(
                range(3, CELL_REGION_K32_SPEC.local_decoder_blocks)
            ),
        }
    expected["lineage_sha256"] = XP.identity_sha256(expected)
    if value != expected:
        raise EvaluationContractError(
            "pilot initialization lineage differs from live semantics"
        )
    return _jsonable(value)


def _parse_fork_parent(value: Any) -> F.ParentIdentity:
    expected = {
        "format",
        "version",
        *F.ParentIdentity.__dataclass_fields__,
    }
    if type(value) is not dict or set(value) != expected:
        raise EvaluationContractError("fork parent identity fields mismatch")
    if (
        value["format"] != F.PARENT_FORMAT
        or value["version"] != F.PARENT_VERSION
    ):
        raise EvaluationContractError("fork parent identity format/version mismatch")
    try:
        return F.ParentIdentity(
            **{
                name: value[name]
                for name in F.ParentIdentity.__dataclass_fields__
            }
        )
    except (F.ForkContractError, TypeError, ValueError) as error:
        raise EvaluationContractError(str(error)) from error


def _validate_immutable_parent_evidence(
    path_value: Any, parent: F.ParentIdentity
) -> Path:
    if type(path_value) is not str:
        raise EvaluationContractError("fork immutable parent run path is invalid")
    root = Path(path_value)
    try:
        info = root.lstat()
    except OSError as error:
        raise EvaluationContractError(
            "fork immutable parent run is missing or unreadable"
        ) from error
    if (
        not root.is_absolute()
        or stat.S_ISLNK(info.st_mode)
        or not stat.S_ISDIR(info.st_mode)
    ):
        raise EvaluationContractError(
            "fork immutable parent run must be an absolute non-symlink directory"
        )
    checkpoints = root / "checkpoints"
    try:
        checkpoint_info = checkpoints.lstat()
    except OSError as error:
        raise EvaluationContractError(
            "fork immutable parent checkpoint tree is missing"
        ) from error
    if stat.S_ISLNK(checkpoint_info.st_mode) or not stat.S_ISDIR(
        checkpoint_info.st_mode
    ):
        raise EvaluationContractError(
            "fork immutable parent checkpoint tree is unsafe"
        )
    suffix = f"-{parent.checkpoint_sha256[:12]}.checkpoint"
    matches = []
    for candidate in checkpoints.rglob(f"*{suffix}"):
        _safe_regular_file(candidate, "fork immutable parent checkpoint")
        if K.file_sha256(candidate) == parent.checkpoint_sha256:
            matches.append(candidate.resolve())
    if len(matches) != 1:
        raise EvaluationContractError(
            "fork immutable parent checkpoint evidence is missing or ambiguous"
        )
    return root.resolve()


def _validate_fork_runtime(
    value: Any, materialization: Mapping[str, Any]
) -> None:
    if type(value) is not dict or set(value) != _FORK_RUNTIME_FIELDS:
        raise EvaluationContractError("fork runtime contract fields mismatch")
    platform = value["requested_platform"]
    if (
        platform not in ("cpu", "gpu")
        or value["compute_dtype"] != "bfloat16"
        or value["master_dtype"] != "float32"
    ):
        raise EvaluationContractError("fork runtime precision/platform mismatch")
    identity = value["identity"]
    if (
        type(identity) is not dict
        or set(identity) != _FORK_RUNTIME_IDENTITY_FIELDS
    ):
        raise EvaluationContractError("fork runtime identity fields mismatch")
    backend = "cpu" if platform == "cpu" else "gpu"
    devices = identity["devices"]
    if identity["backend"] != backend or type(devices) is not list or not devices:
        raise EvaluationContractError("fork runtime device identity mismatch")
    for device in devices:
        if type(device) is not dict or set(device) != {
            "id",
            "platform",
            "kind",
            "bytes_limit",
        }:
            raise EvaluationContractError("fork runtime device fields mismatch")
        byte_limit = device["bytes_limit"]
        if (
            type(device["id"]) is not int
            or device["id"] < 0
            or device["platform"] != backend
            or type(device["kind"]) is not str
            or (
                byte_limit is not None
                and (type(byte_limit) is not int or byte_limit < 0)
            )
        ):
            raise EvaluationContractError("fork runtime device values mismatch")
    versions = ("jax_version", "jaxlib_version", "numpy_version")
    if any(
        type(identity[name]) is not str or not identity[name]
        for name in versions
    ):
        raise EvaluationContractError("fork runtime version identity mismatch")
    if (
        type(identity["python_cache_tag"]) is not str
        or type(identity["python_executable"]) is not str
        or not Path(identity["python_executable"]).is_absolute()
        or type(identity["python_prefix"]) is not str
        or not Path(identity["python_prefix"]).is_absolute()
        or type(identity["python_version"]) is not list
        or len(identity["python_version"]) != 3
        or any(
            type(item) is not int or item < 0
            for item in identity["python_version"]
        )
    ):
        raise EvaluationContractError("fork Python runtime identity mismatch")
    requirements = value["requirements"]
    if (
        type(requirements) is not dict
        or set(requirements) != _FORK_RUNTIME_REQUIREMENT_FIELDS
    ):
        raise EvaluationContractError("fork runtime requirement fields mismatch")
    count = requirements["device_count"]
    kind = requirements["device_kind"]
    minimum = requirements["minimum_device_memory_bytes"]
    if (
        type(count) is not int
        or count <= 0
        or count != len(devices)
        or (kind is not None and (type(kind) is not str or not kind))
        or type(minimum) is not int
        or minimum < 0
    ):
        raise EvaluationContractError("fork runtime requirement values mismatch")
    if kind is not None and any(device["kind"] != kind for device in devices):
        raise EvaluationContractError("fork runtime required device kind mismatch")
    if minimum and any(
        device["bytes_limit"] is None or device["bytes_limit"] < minimum
        for device in devices
    ):
        raise EvaluationContractError("fork runtime allocator requirement mismatch")
    expected_cache = {
        "enabled": True,
        "shard_size": materialization["shard_size"],
    }
    if requirements["materialization_cache"] != expected_cache:
        raise EvaluationContractError(
            "fork runtime materialization requirement mismatch"
        )


def _validate_pilot_runtime(
    value: Any,
    shared_cache: Mapping[str, Any] | None,
) -> None:
    if type(value) is not dict or set(value) != _FORK_RUNTIME_FIELDS:
        raise EvaluationContractError("pilot runtime contract fields mismatch")
    platform = value["requested_platform"]
    if (
        platform not in ("cpu", "gpu")
        or value["compute_dtype"] != "bfloat16"
        or value["master_dtype"] != "float32"
    ):
        raise EvaluationContractError("pilot runtime precision/platform mismatch")
    identity = value["identity"]
    if (
        type(identity) is not dict
        or set(identity) != _FORK_RUNTIME_IDENTITY_FIELDS
    ):
        raise EvaluationContractError("pilot runtime identity fields mismatch")
    backend = "cpu" if platform == "cpu" else "gpu"
    devices = identity["devices"]
    if identity["backend"] != backend or type(devices) is not list or not devices:
        raise EvaluationContractError("pilot runtime device identity mismatch")
    for device in devices:
        if type(device) is not dict or set(device) != {
            "id",
            "platform",
            "kind",
            "bytes_limit",
        }:
            raise EvaluationContractError("pilot runtime device fields mismatch")
        byte_limit = device["bytes_limit"]
        if (
            type(device["id"]) is not int
            or device["id"] < 0
            or device["platform"] != backend
            or type(device["kind"]) is not str
            or (
                byte_limit is not None
                and (type(byte_limit) is not int or byte_limit < 0)
            )
        ):
            raise EvaluationContractError("pilot runtime device values mismatch")
    if any(
        type(identity[name]) is not str or not identity[name]
        for name in ("jax_version", "jaxlib_version", "numpy_version")
    ):
        raise EvaluationContractError("pilot runtime version identity mismatch")
    if (
        type(identity["python_cache_tag"]) is not str
        or type(identity["python_executable"]) is not str
        or not Path(identity["python_executable"]).is_absolute()
        or type(identity["python_prefix"]) is not str
        or not Path(identity["python_prefix"]).is_absolute()
        or type(identity["python_version"]) is not list
        or len(identity["python_version"]) != 3
        or any(
            type(item) is not int or item < 0
            for item in identity["python_version"]
        )
    ):
        raise EvaluationContractError("pilot Python runtime identity mismatch")
    requirements = value["requirements"]
    if (
        type(requirements) is not dict
        or set(requirements) != _FORK_RUNTIME_REQUIREMENT_FIELDS
    ):
        raise EvaluationContractError("pilot runtime requirement fields mismatch")
    count = requirements["device_count"]
    kind = requirements["device_kind"]
    minimum = requirements["minimum_device_memory_bytes"]
    if (
        type(count) is not int
        or count <= 0
        or count != len(devices)
        or (kind is not None and (type(kind) is not str or not kind))
        or type(minimum) is not int
        or minimum < 0
    ):
        raise EvaluationContractError("pilot runtime requirement values mismatch")
    if kind is not None and any(device["kind"] != kind for device in devices):
        raise EvaluationContractError("pilot runtime required device kind mismatch")
    if minimum and any(
        device["bytes_limit"] is None or device["bytes_limit"] < minimum
        for device in devices
    ):
        raise EvaluationContractError("pilot runtime allocator requirement mismatch")
    cache = requirements["materialization_cache"]
    expected_mode = (
        "shared-read-only"
        if shared_cache is not None
        else "direct-authenticated"
    )
    expected_shard_size = (
        shared_cache["materialization"]["shard_size"]
        if shared_cache is not None
        else None
    )
    if (
        type(cache) is not dict
        or set(cache) != _PILOT_RUNTIME_CACHE_FIELDS
        or cache["mode"] != expected_mode
        or type(cache["shard_size"]) is not int
        or cache["shard_size"] <= 0
        or (
            expected_shard_size is not None
            and cache["shard_size"] != expected_shard_size
        )
    ):
        raise EvaluationContractError(
            "pilot runtime materialization requirement mismatch"
        )


def _validate_fork_checkpoint_contract(
    checked: dict[str, Any],
    *,
    expected_config_sha256: str,
    expected_source_sha256: str,
    expected_active_depth: int,
    root: Path,
) -> V2.BCV2Config:
    try:
        config = V2.BCV2Config.from_dict(checked["config"])
    except (TypeError, ValueError) as error:
        raise EvaluationContractError(str(error)) from error
    if (
        checked["config_sha256"] != config.sha256
        or config.sha256 != expected_config_sha256
    ):
        raise EvaluationContractError("checkpoint BC-v2 config digest mismatch")
    if expected_active_depth != config.active_depth:
        raise EvaluationContractError("requested depth differs from checkpoint depth")
    if type(checked["data"]) is not dict or not checked["data"]:
        raise EvaluationContractError("fork training-data identity is missing")
    data_sha256 = F.identity_sha256(checked["data"])
    if checked["data_sha256"] != data_sha256:
        raise EvaluationContractError("fork training-data digest mismatch")
    source = _validate_fork_source_identity(
        checked["source"],
        expected_sha256=expected_source_sha256,
        root=root,
    )
    fork = checked["fork"]
    if type(fork) is not dict or set(fork) != _FORK_FIELDS:
        raise EvaluationContractError("fork run-contract fields mismatch")
    if (
        fork["format"] != V2_RUN.FORK_FORMAT
        or fork["version"] != V2_RUN.FORK_VERSION
        or fork["parent_mutation_allowed"] is not False
        or fork["lineage_examples"]
        != "parent_examples_seen + (step - parent_step) * fork_batch_size"
        or fork["sampler_clock"]
        != "sampler_epoch * plan_samples + sampler_cursor"
    ):
        raise EvaluationContractError("fork run-contract semantics mismatch")
    arm = fork["arm"]
    if arm not in F.ARM_COEFFICIENTS:
        raise EvaluationContractError("fork arm is invalid")
    coefficient = F.ARM_COEFFICIENTS[arm]
    if (
        type(fork["paired_d4_coefficient"]) not in (int, float)
        or float(fork["paired_d4_coefficient"]) != coefficient
        or config.paired_d4_coefficient != coefficient
    ):
        raise EvaluationContractError("fork arm/coefficient mismatch")
    parent = _parse_fork_parent(fork["parent"])
    if (
        parent.data_sha256 != data_sha256
        or parent.source_sha256
        != source["base_source"]["source_sha256"]
    ):
        raise EvaluationContractError("fork parent data/source lineage mismatch")
    materialization = fork["materialization"]
    if (
        type(materialization) is not dict
        or set(materialization) != F.SHARED_CACHE_FIELDS
    ):
        raise EvaluationContractError(
            "fork shared materialization identity fields mismatch"
        )
    try:
        F.revalidate_shared_materialization_manifest(materialization)
    except (F.ForkContractError, OSError, TypeError, ValueError) as error:
        raise EvaluationContractError(str(error)) from error
    start_epoch, start_cursor = divmod(
        parent.examples_seen, config.plan_samples
    )
    if (
        start_cursor % config.batch_size
        or materialization["epoch"] != start_epoch
        or materialization["samples"] != config.plan_samples
        or materialization["materializer_source_sha256"]
        != parent.source_sha256
    ):
        raise EvaluationContractError(
            "fork materialization does not match rebased parent lineage"
        )
    parent_root = _validate_immutable_parent_evidence(
        fork["immutable_parent_run"], parent
    )
    cache_root = Path(materialization["path"]).resolve()
    if (
        cache_root == parent_root
        or parent_root in cache_root.parents
        or cache_root in parent_root.parents
    ):
        raise EvaluationContractError(
            "fork materialization and immutable parent paths overlap"
        )
    pair = fork["pair"]
    if type(pair) is not dict or type(pair.get("pair_id")) is not str:
        raise EvaluationContractError("fork pair identity is invalid")
    try:
        expected_pair = F.bind_pair_identity(
            pair_id=pair["pair_id"],
            parent=parent,
            config=config,
            data_sha256=data_sha256,
            source_sha256=source["source_sha256"],
            materialization=materialization,
        )
    except (F.ForkContractError, TypeError, ValueError) as error:
        raise EvaluationContractError(str(error)) from error
    if pair != expected_pair or pair["parent"] != fork["parent"]:
        raise EvaluationContractError("fork matched-pair identity mismatch")
    _validate_model_contract(checked["model"], config)
    _validate_fork_runtime(checked["runtime"], materialization)
    abi_identity()
    return config


def _validate_pilot_checkpoint_contract(
    checked: dict[str, Any],
    *,
    expected_config_sha256: str,
    expected_source_sha256: str,
    expected_active_depth: int,
    root: Path,
) -> XP.PilotConfig:
    try:
        config = XP.PilotConfig.from_dict(checked["config"])
    except (XP.PilotContractError, TypeError, ValueError) as error:
        raise EvaluationContractError(str(error)) from error
    if (
        checked["config_sha256"] != config.sha256
        or config.sha256 != expected_config_sha256
    ):
        raise EvaluationContractError("pilot checkpoint config digest mismatch")
    objective = config.objective
    if expected_active_depth != objective.active_depth:
        raise EvaluationContractError("requested depth differs from pilot checkpoint")
    data = checked["data"]
    if type(data) is not dict or not data:
        raise EvaluationContractError("pilot training-data identity is missing")
    data_sha256 = XP.identity_sha256(data)
    if checked["data_sha256"] != data_sha256:
        raise EvaluationContractError("pilot training-data digest mismatch")
    source = _validate_pilot_source_identity(
        checked["source"],
        expected_sha256=expected_source_sha256,
        root=root,
    )
    pilot = checked["pilot"]
    if type(pilot) is not dict or set(pilot) != _PILOT_FIELDS:
        raise EvaluationContractError("pilot run-contract fields mismatch")
    if (
        pilot["format"] != XP.PILOT_FORMAT
        or pilot["version"] != XP.PILOT_VERSION
        or pilot["architecture"] != config.architecture
        or pilot["state_transition"]
        != XP.state_transition_kind(config.architecture)
        or pilot["optimizer"] != "fresh-zero-adam"
        or pilot["child_clocks"] != "reset-to-zero"
        or pilot["active_depth"] != objective.active_depth
        or pilot["microbatch_size"] != objective.batch_size
        or pilot["gradient_accumulation_steps"]
        != config.gradient_accumulation_steps
        or pilot["effective_batch_size"]
        != objective.batch_size * config.gradient_accumulation_steps
        or pilot["optimizer_schedule"]
        != {
            "learning_rate": config.learning_rate,
            "gradient_clip": objective.gradient_clip,
            "gradient_reduction": "mean-of-sequential-b1-objectives",
            "clip_timing": "once-after-gradient-mean",
            "adam_updates_per_window": 1,
        }
        or pilot["paired_symmetry_schedule"]
        != "one-nonidentity-selector-per-microexample-from-pre-update-rng"
        or pilot["checkpoint_window"]
        != "complete-accumulation-window-only"
        or pilot["checkpoint_rotation"] != "save-generation-modulo-two"
    ):
        raise EvaluationContractError("pilot run-contract semantics mismatch")
    parent = _parse_pilot_parent(pilot["immutable_v2_parent"])
    if (
        parent.data_sha256 != data_sha256
        or parent.source_sha256
        != source["base_source"]["source_sha256"]
    ):
        raise EvaluationContractError("pilot parent data/source lineage mismatch")
    parent_root = _validate_pilot_parent_evidence(root, parent)
    architecture_path = _source_file(
        root, _PILOT_ARCHITECTURE_CONFIGS[config.architecture]
    )
    try:
        architecture = XP.architecture_identity(
            config.architecture,
            expected_semantic_sha256=config.architecture_semantic_sha256,
            config_path=architecture_path,
        )
    except (XP.PilotContractError, OSError, TypeError, ValueError) as error:
        raise EvaluationContractError(str(error)) from error
    if (
        architecture != checked["model"]
        or architecture["config_sha256"]
        != config.architecture_config_sha256
    ):
        raise EvaluationContractError("pilot model/semantic identity mismatch")
    initialization = _validate_pilot_initialization(
        pilot["initialization"], config=config, parent=parent
    )
    epoch_plan = pilot["epoch_plan"]
    if (
        type(epoch_plan) is not dict
        or set(epoch_plan) != {"epoch", "samples", "sha256"}
        or epoch_plan["epoch"] != 0
        or epoch_plan["samples"] != objective.plan_samples
    ):
        raise EvaluationContractError("pilot epoch-plan identity mismatch")
    try:
        _require_sha256(epoch_plan["sha256"], "pilot epoch-plan SHA-256")
    except TypeError as error:
        raise EvaluationContractError(str(error)) from error
    shared_cache = pilot["shared_cache"]
    if shared_cache is not None:
        if (
            type(shared_cache) is not dict
            or set(shared_cache) != _PILOT_SHARED_CACHE_FIELDS
        ):
            raise EvaluationContractError("pilot shared-cache fields mismatch")
        try:
            expected_shared_cache = XP.shared_cache_identity(
                shared_cache["materialization"],
                plan_sha256=epoch_plan["sha256"],
                data_attestation=data,
                source_sha256=parent.source_sha256,
            )
        except (
            XP.PilotContractError,
            F.ForkContractError,
            OSError,
            TypeError,
            ValueError,
        ) as error:
            raise EvaluationContractError(str(error)) from error
        if shared_cache != expected_shared_cache:
            raise EvaluationContractError("pilot shared-cache identity mismatch")
        cache_root = Path(shared_cache["materialization"]["path"]).resolve()
        try:
            opened_cache = Z.MaterializedEpoch.open(
                cache_root,
                expected_contract_sha256=shared_cache["materialization"][
                    "contract_sha256"
                ],
            )
        except (Z.MaterializedCacheError, OSError, TypeError, ValueError) as error:
            raise EvaluationContractError(
                "pilot shared-cache shards failed authentication"
            ) from error
        if (
            opened_cache.manifest["payload_sha256"]
            != shared_cache["materialization"]["payload_sha256"]
            or opened_cache.manifest["samples"] != objective.plan_samples
        ):
            raise EvaluationContractError("pilot shared-cache payload differs")
        if (
            cache_root == parent_root
            or parent_root in cache_root.parents
            or cache_root in parent_root.parents
        ):
            raise EvaluationContractError(
                "pilot shared cache and immutable parent paths overlap"
            )
    if pilot["build_auxiliary"] != XP.build_auxiliary_identity(config):
        raise EvaluationContractError("pilot build auxiliary identity mismatch")
    dynamic = pilot["dynamic_d4_coefficient"]
    if dynamic != {
        "start": config.d4_coefficient_start,
        "end": config.d4_coefficient_end,
        "ramp_updates": config.d4_ramp_updates,
        "runtime_scalar": True,
    }:
        raise EvaluationContractError("pilot dynamic D4 schedule mismatch")
    _validate_pilot_runtime(checked["runtime"], shared_cache)
    try:
        recomputed = XP.build_run_contract(
            config=config,
            architecture=architecture,
            parent=parent,
            data_attestation=data,
            epoch_plan=epoch_plan,
            shared_cache=shared_cache,
            source=source,
            runtime=checked["runtime"],
            initialization_lineage=initialization,
        )
    except (
        XP.PilotContractError,
        K.CheckpointFormatError,
        TypeError,
        ValueError,
    ) as error:
        raise EvaluationContractError(str(error)) from error
    if checked != recomputed:
        raise EvaluationContractError(
            "pilot run contract differs from live recomputation"
        )
    abi_identity(config)
    return config


def validate_checkpoint_contract(
    contract: Any,
    *,
    expected_config_sha256: str,
    expected_source_sha256: str,
    expected_active_depth: int,
    root: Path,
) -> BC.BCConfig | V2.BCV2Config | XP.PilotConfig:
    """Validate config/model/source identities embedded in a training checkpoint."""

    expected_config_sha256 = _require_sha256(
        expected_config_sha256, "expected checkpoint config SHA-256"
    )
    expected_source_sha256 = _require_sha256(
        expected_source_sha256, "expected checkpoint source SHA-256"
    )
    if type(contract) is not dict or set(contract) not in (
        _BASE_CHECKPOINT_FIELDS,
        _FORK_CHECKPOINT_FIELDS,
        _PILOT_CHECKPOINT_FIELDS,
    ):
        raise EvaluationContractError("checkpoint run-contract fields mismatch")
    try:
        checked = K.validate_run_contract(contract)
    except (K.CheckpointFormatError, TypeError, ValueError) as error:
        raise EvaluationContractError(str(error)) from error
    if set(checked) == _FORK_CHECKPOINT_FIELDS:
        return _validate_fork_checkpoint_contract(
            checked,
            expected_config_sha256=expected_config_sha256,
            expected_source_sha256=expected_source_sha256,
            expected_active_depth=expected_active_depth,
            root=root,
        )
    if set(checked) == _PILOT_CHECKPOINT_FIELDS:
        return _validate_pilot_checkpoint_contract(
            checked,
            expected_config_sha256=expected_config_sha256,
            expected_source_sha256=expected_source_sha256,
            expected_active_depth=expected_active_depth,
            root=root,
        )
    try:
        config = BC.BCConfig.from_dict(checked["config"])
    except (TypeError, ValueError) as error:
        raise EvaluationContractError(str(error)) from error
    if (
        checked["config_sha256"] != config.sha256
        or config.sha256 != expected_config_sha256
    ):
        raise EvaluationContractError("checkpoint BC config digest mismatch")
    if expected_active_depth != config.active_depth:
        raise EvaluationContractError("requested depth differs from checkpoint depth")
    validate_source_identity(
        checked["source"],
        expected_sha256=expected_source_sha256,
        root=root,
        expected_format="generals-bots.lg45-bc-source",
        expected_version=1,
    )
    _validate_model_contract(checked["model"], config)
    if type(checked["data"]) is not dict or not checked["data"]:
        raise EvaluationContractError("checkpoint training-data identity is missing")
    runtime = checked["runtime"]
    if (
        type(runtime) is not dict
        or runtime.get("compute_dtype") != "bfloat16"
        or runtime.get("master_dtype") != "float32"
    ):
        raise EvaluationContractError("checkpoint precision contract mismatch")
    abi_identity()
    return config


def checkpoint_training_provenance(
    contract: Mapping[str, Any],
    config: BC.BCConfig | V2.BCV2Config | XP.PilotConfig,
) -> dict[str, Any]:
    """Return report-safe base/fork/pilot lineage after validation."""

    if isinstance(config, XP.PilotConfig):
        pilot = contract["pilot"]
        model = contract["model"]
        value = {
            "format": "generals-bots.lg45-checkpoint-training-provenance",
            "version": 1,
            "training_kind": "experimental-pilot",
            "is_fork": False,
            "is_pilot": True,
            "architecture": config.architecture,
            "architecture_semantic_sha256": model["semantic_sha256"],
            "architecture_config_sha256": model["config_sha256"],
            "parameter_count": model["parameter_count"],
            "mac_count": model["mac_count"],
            "immutable_v2_parent": pilot["immutable_v2_parent"],
            "initialization": pilot["initialization"],
            "state_transition": pilot["state_transition"],
            "optimizer": pilot["optimizer"],
            "child_clocks": pilot["child_clocks"],
            "microbatch_size": pilot["microbatch_size"],
            "gradient_accumulation_steps": pilot[
                "gradient_accumulation_steps"
            ],
            "effective_batch_size": pilot["effective_batch_size"],
            "optimizer_schedule": pilot["optimizer_schedule"],
            "paired_symmetry_schedule": pilot[
                "paired_symmetry_schedule"
            ],
            "checkpoint_window": pilot["checkpoint_window"],
            "epoch_plan": pilot["epoch_plan"],
            "shared_cache": pilot["shared_cache"],
            "build_auxiliary": pilot["build_auxiliary"],
            "dynamic_d4_coefficient": pilot["dynamic_d4_coefficient"],
            "cell_region_auxiliary": pilot["cell_region_auxiliary"],
        }
    elif isinstance(config, V2.BCV2Config):
        fork = contract["fork"]
        pair = fork["pair"]
        value = {
            "format": "generals-bots.lg45-checkpoint-training-provenance",
            "version": 1,
            "training_kind": "bc-v2-matched-fork",
            "is_fork": True,
            "arm": fork["arm"],
            "paired_d4_coefficient": fork["paired_d4_coefficient"],
            "pair_id": pair["pair_id"],
            "pair_sha256": pair["pair_sha256"],
            "parent": fork["parent"],
            "immutable_parent_run": fork["immutable_parent_run"],
            "materialization": fork["materialization"],
            "lineage_examples": fork["lineage_examples"],
            "sampler_clock": fork["sampler_clock"],
            "state_inheritance": pair["state_inheritance"],
            "sampler_rebase": pair["sampler_rebase"],
        }
    else:
        value = {
            "format": "generals-bots.lg45-checkpoint-training-provenance",
            "version": 1,
            "training_kind": "base-bc",
            "is_fork": False,
        }
    value["provenance_sha256"] = hashlib.sha256(canonical_json(value)).hexdigest()
    return _jsonable(value)


def _manifest_tuples(entries: Sequence[N.NativeTensorManifestEntry]) -> tuple:
    return tuple(
        (entry.name, tuple(entry.shape), int(entry.size), entry.dtype)
        for entry in entries
    )


def validate_native_manifest(
    actual: Sequence[N.NativeTensorManifestEntry],
    expected: Sequence[N.NativeTensorManifestEntry],
) -> None:
    if _manifest_tuples(actual) != _manifest_tuples(expected):
        raise EvaluationContractError("checkpoint parameter tree/shape ABI mismatch")
    if len(actual) != 192 or sum(item.size for item in actual) != 45_933_583:
        raise EvaluationContractError("checkpoint full-tree parameter count mismatch")


def expected_native_manifest() -> tuple[N.NativeTensorManifestEntry, ...]:
    """Build shape-only expectations; this allocates no 45M parameter tree."""

    # LG45Spec is a frozen Python contract, not a JAX array/pytree argument.
    # Close over it so eval_shape traces only the PRNG key.
    shapes = jax.eval_shape(
        lambda key: N.init_actor(key, DEFAULT_SPEC),
        jax.random.PRNGKey(0),
    )
    return N.native_tensor_manifest(shapes)


def _architecture_tensor_manifest(architecture: str, params) -> tuple:
    if architecture in ("patch49", "patch49-reset"):
        return N.native_tensor_manifest(params)
    if architecture == "adaptive-role":
        return AR.abi_tensor_manifest(params)
    if architecture == "cell-region-k32":
        entries = []
        for name, value in CR.named_parameters(params):
            shape = tuple(int(extent) for extent in value.shape)
            entries.append(
                N.NativeTensorManifestEntry(
                    name,
                    shape,
                    math.prod(shape),
                    str(jnp.dtype(value.dtype)),
                )
            )
        return tuple(entries)
    raise EvaluationContractError("checkpoint architecture is unsupported")


@functools.lru_cache(maxsize=3)
def _expected_pilot_manifest(architecture: str) -> tuple:
    if architecture == "patch49-reset":
        return expected_native_manifest()
    if architecture == "adaptive-role":
        shapes = AR.abstract_parameters(ADAPTIVE_ROLE_DEFAULT_SPEC)
    elif architecture == "cell-region-k32":
        shapes = CR.abstract_parameters(CELL_REGION_K32_SPEC)
    else:
        raise EvaluationContractError("pilot architecture is unsupported")
    return _architecture_tensor_manifest(architecture, shapes)


def _validate_pilot_checkpoint_state(
    state: BC.BCTrainState,
    *,
    config: XP.PilotConfig,
    metadata: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    if set(contract) != _PILOT_CHECKPOINT_FIELDS:
        raise EvaluationContractError("pilot checkpoint contract is malformed")
    expected_metadata = {
        "step",
        "examples_seen",
        "optimizer_step",
        "sampler_epoch",
        "sampler_cursor",
        "gradient_accumulation_steps",
        "epoch_plan_sha256",
        "architecture_semantic_sha256",
        "parent_checkpoint_sha256",
        "shared_cache_payload_sha256",
        "rolling_slot",
        "save_generation",
    }
    if type(metadata) is not dict or set(metadata) != expected_metadata:
        raise EvaluationContractError("pilot checkpoint metadata fields mismatch")
    architecture = config.architecture
    expected = _expected_pilot_manifest(architecture)
    actual = _architecture_tensor_manifest(architecture, state.params)
    first = _architecture_tensor_manifest(
        architecture, state.optimizer.first_moment
    )
    second = _architecture_tensor_manifest(
        architecture, state.optimizer.second_moment
    )
    expected_tuples = _manifest_tuples(expected)
    if (
        _manifest_tuples(actual) != expected_tuples
        or _manifest_tuples(first) != expected_tuples
        or _manifest_tuples(second) != expected_tuples
    ):
        raise EvaluationContractError(
            "pilot checkpoint parameter/Adam tree shape ABI mismatch"
        )
    try:
        summary = XP.validate_child_state(
            state,
            config,
            metadata=metadata,
        )
    except (XP.PilotContractError, TypeError, ValueError) as error:
        raise EvaluationContractError(str(error)) from error
    pilot = contract["pilot"]
    epoch_plan = pilot["epoch_plan"]
    parent = pilot["immutable_v2_parent"]
    shared_cache = pilot["shared_cache"]
    expected_cache_payload = (
        None
        if shared_cache is None
        else shared_cache["materialization"]["payload_sha256"]
    )
    generation = metadata["save_generation"]
    slot = metadata["rolling_slot"]
    if (
        summary["sampler_epoch"] != epoch_plan["epoch"]
        or metadata["epoch_plan_sha256"] != epoch_plan["sha256"]
        or metadata["architecture_semantic_sha256"]
        != config.architecture_semantic_sha256
        or metadata["parent_checkpoint_sha256"]
        != parent["checkpoint_sha256"]
        or metadata["shared_cache_payload_sha256"]
        != expected_cache_payload
        or type(generation) is not int
        or generation < 0
        or type(slot) is not int
        or slot != generation % 2
    ):
        raise EvaluationContractError(
            "pilot checkpoint generation/lineage metadata mismatch"
        )
    model = contract["model"]
    if (
        len(actual) != len(expected)
        or sum(item.size for item in actual) != model["parameter_count"]
    ):
        raise EvaluationContractError("pilot checkpoint model size mismatch")
    return {
        **summary,
        "native_tensors": len(actual),
        "full_blocks": len(state.params["global_blocks"]),
        "active_depth": config.objective.active_depth,
        "architecture": architecture,
        "save_generation": generation,
        "rolling_slot": slot,
    }


def _host_scalar_int(value: Any, name: str) -> int:
    array = np.asarray(jax.device_get(value))
    if array.shape != () or array.dtype.kind not in "iu":
        raise EvaluationContractError(f"checkpoint {name} must be an integer scalar")
    return int(array)


def validate_checkpoint_state(
    state: Any,
    *,
    config: BC.BCConfig | V2.BCV2Config | XP.PilotConfig,
    metadata: Mapping[str, Any],
    contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(state, BC.BCTrainState):
        raise EvaluationContractError("checkpoint state is not BCTrainState")
    if len(state.params.get("global_blocks", ())) != 11:
        raise EvaluationContractError(
            "checkpoint does not contain eleven global blocks"
        )
    if isinstance(config, XP.PilotConfig):
        if type(contract) is not dict:
            raise EvaluationContractError("pilot checkpoint contract is missing")
        return _validate_pilot_checkpoint_state(
            state,
            config=config,
            metadata=metadata,
            contract=contract,
        )
    expected = expected_native_manifest()
    actual = N.native_tensor_manifest(state.params)
    validate_native_manifest(actual, expected)
    if jax.tree.structure(state.params) != jax.tree.structure(
        state.optimizer.first_moment
    ) or jax.tree.structure(state.params) != jax.tree.structure(
        state.optimizer.second_moment
    ):
        raise EvaluationContractError("checkpoint Adam trees do not match parameters")
    validate_native_manifest(
        N.native_tensor_manifest(state.optimizer.first_moment), expected
    )
    validate_native_manifest(
        N.native_tensor_manifest(state.optimizer.second_moment), expected
    )
    if isinstance(config, V2.BCV2Config):
        if (
            type(contract) is not dict
            or set(contract) != _FORK_CHECKPOINT_FIELDS
            or type(metadata) is not dict
            or set(metadata)
            != {
                "step",
                "sampler_epoch",
                "sampler_cursor",
                "epoch_plan_sha256",
                "pair_sha256",
                "parent_checkpoint_sha256",
                "rolling_slot",
                "save_generation",
            }
        ):
            raise EvaluationContractError(
                "fork checkpoint state/metadata contract is missing or malformed"
            )
        parent = _parse_fork_parent(contract["fork"]["parent"])
        try:
            summary = F.validate_fork_state(
                state,
                config,
                parent,
                spec=DEFAULT_SPEC,
                metadata=metadata,
            )
        except (F.ForkContractError, TypeError, ValueError) as error:
            raise EvaluationContractError(str(error)) from error
        generation = metadata["save_generation"]
        slot = metadata["rolling_slot"]
        try:
            _require_sha256(
                metadata["epoch_plan_sha256"],
                "fork checkpoint epoch-plan SHA-256",
            )
        except TypeError as error:
            raise EvaluationContractError(str(error)) from error
        if (
            metadata["pair_sha256"]
            != contract["fork"]["pair"]["pair_sha256"]
            or metadata["parent_checkpoint_sha256"]
            != parent.checkpoint_sha256
            or type(generation) is not int
            or generation < 0
            or type(slot) is not int
            or slot != generation % 2
        ):
            raise EvaluationContractError(
                "fork checkpoint rolling metadata identity mismatch"
            )
        return {
            **summary,
            "native_tensors": len(actual),
            "full_blocks": len(state.params["global_blocks"]),
            "active_depth": config.active_depth,
        }
    step = _host_scalar_int(state.step, "step")
    optimizer_step = _host_scalar_int(state.optimizer.count, "optimizer.count")
    examples = _host_scalar_int(state.examples_seen, "examples_seen")
    epoch = _host_scalar_int(state.sampler_epoch, "sampler_epoch")
    cursor = _host_scalar_int(state.sampler_cursor, "sampler_cursor")
    if min(step, optimizer_step, examples, epoch, cursor) < 0 or step != optimizer_step:
        raise EvaluationContractError("checkpoint clocks are inconsistent")
    if cursor >= config.plan_samples or cursor % config.batch_size:
        raise EvaluationContractError("checkpoint sampler cursor is invalid")
    if epoch * config.plan_samples + cursor != examples:
        raise EvaluationContractError("checkpoint sampler/example clocks disagree")
    if examples <= (1 << 32) - 1 and examples != step * config.batch_size:
        raise EvaluationContractError("checkpoint update/example clocks disagree")
    rng = np.asarray(jax.device_get(state.rng_key))
    if rng.shape != (2,) or rng.dtype != np.dtype("uint32"):
        raise EvaluationContractError("checkpoint RNG ABI mismatch")
    if type(metadata) is not dict or metadata.get("step") != step:
        raise EvaluationContractError("checkpoint metadata step mismatch")
    return {
        "step": step,
        "examples_seen": examples,
        "sampler_epoch": epoch,
        "sampler_cursor": cursor,
        "parameter_count": sum(item.size for item in actual),
        "native_tensors": len(actual),
        "full_blocks": len(state.params["global_blocks"]),
        "active_depth": config.active_depth,
    }


def bind_evaluation_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    clean = _jsonable(dict(value))
    clean.pop("contract_sha256", None)
    if clean.get("format") != EVALUATION_CONTRACT_FORMAT:
        raise ValueError("evaluation contract format mismatch")
    if clean.get("version") != EVALUATION_CONTRACT_VERSION:
        raise ValueError("evaluation contract version mismatch")
    clean["contract_sha256"] = hashlib.sha256(canonical_json(clean)).hexdigest()
    return clean


def bind_report(value: Mapping[str, Any]) -> dict[str, Any]:
    clean = _jsonable(dict(value))
    clean.pop("report_sha256", None)
    if clean.get("format") != REPORT_FORMAT or clean.get("version") != REPORT_VERSION:
        raise ValueError("evaluation report format/version mismatch")
    clean["report_sha256"] = hashlib.sha256(canonical_json(clean)).hexdigest()
    return clean


def validate_report(value: Any) -> dict[str, Any]:
    if type(value) is not dict:
        raise EvaluationContractError("evaluation report must be an object")
    declared = value.get("report_sha256")
    body = dict(value)
    body.pop("report_sha256", None)
    if (
        value.get("format") != REPORT_FORMAT
        or value.get("version") != REPORT_VERSION
        or declared != hashlib.sha256(canonical_json(body)).hexdigest()
    ):
        raise EvaluationContractError("evaluation report digest mismatch")
    return _jsonable(value)


def _guard_fresh_report(path: Path) -> None:
    if os.path.lexists(os.fspath(path)):
        raise FileExistsError(f"fresh evaluation report already exists: {path}")
    parent = path.parent
    if parent.is_symlink() or not parent.is_dir():
        raise EvaluationContractError(
            "evaluation report parent must be an existing non-symlink directory"
        )


def write_report_atomic(path: str | os.PathLike[str], report: Mapping[str, Any]) -> None:
    """Commit exactly one fresh canonical report, with no persistent side files."""

    destination = Path(path)
    _guard_fresh_report(destination)
    checked = validate_report(dict(report))
    payload = canonical_json(checked) + b"\n"
    descriptor, temporary = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        _guard_fresh_report(destination)
        os.replace(temporary, destination)
        directory_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def natural_provenance(dataset: EvaluationDataset) -> dict[str, Any]:
    return {
        "evaluation_kind": "natural-replay-action-label",
        "natural_distribution": True,
        "all_authenticated_labels": True,
        "manifest_order": True,
        "d4_augmentation": False,
        "d4_symmetry": 0,
        "paired_game_eval": False,
        "paired_outcomes": False,
        "paired_seat_swaps": False,
        "promotion_evidence": False,
        "selection_policy": "authenticated-manifest-labelled-seat",
        "materialization": "transient-bounded-public-record-scan",
        "persistent_feature_cache": False,
        "canonical_boards_with_both_labeled_seats": dataset.attestation[
            "canonical_boards_with_both_labeled_seats"
        ],
        "interpretation": (
            "Held-out branch calibration/accuracy only; paired gameplay arenas "
            "remain mandatory for promotion."
        ),
    }


__all__ = [
    "EVALUATION_CONTRACT_FORMAT",
    "EVALUATION_CONTRACT_VERSION",
    "EVALUATION_SOURCE_FILES",
    "EVALUATION_SCAN_CHUNK",
    "EVALUATION_SPLITS",
    "EvaluationAccumulator",
    "EvaluationBatch",
    "EvaluationConfig",
    "EvaluationContractError",
    "EvaluationDataset",
    "EXPECTED_ABI",
    "MetricStats",
    "PHASE_NAMES",
    "REPORT_FORMAT",
    "REPORT_VERSION",
    "ScoreRows",
    "abi_identity",
    "bind_evaluation_contract",
    "bind_report",
    "canonical_json",
    "checkpoint_actor_forward",
    "checkpoint_architecture_components",
    "checkpoint_objective_config",
    "checkpoint_training_provenance",
    "evaluation_model_identity",
    "evaluation_source_identity",
    "expected_native_manifest",
    "macro_summary",
    "natural_provenance",
    "score_outputs",
    "validate_checkpoint_contract",
    "validate_checkpoint_state",
    "validate_native_manifest",
    "validate_report",
    "validate_source_identity",
    "write_report_atomic",
]
