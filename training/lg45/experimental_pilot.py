"""Fail-closed BC-v2 pilot adapter for experimental LG-45 architectures.

This module never mutates or resumes the frozen v2 training lineage.  A child
tree is partially initialized from one immutable digest-bound v2 checkpoint,
receives a new zeroed Adam optimizer and zeroed child clocks, and then uses the
authenticated BC-v2 two-view objective at active depth three and batch one.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from training.lg45 import adaptive_role_network as AR
from training.lg45 import bc as BC
from training.lg45 import bc_v2 as V2
from training.lg45 import bc_v2_fork as F
from training.lg45 import cell_region_network as CR
from training.lg45 import checkpoint as K
from training.lg45 import network as V2_NETWORK
from training.lg45.adaptive_role_spec import (
    ADAPTIVE_ROLE_DEFAULT_SPEC,
    AdaptiveRoleSpec,
)
from training.lg45.cell_region_spec import (
    CELL_REGION_K32_SPEC,
    CellRegionSpec,
)
from training.lg45.replay import BCBatch
from training.lg45.spec import DEFAULT_SPEC, LG45Spec
from training.run4 import learner as L


PILOT_CONFIG_FORMAT = "generals-bots.lg45-experimental-pilot-config"
PILOT_CONFIG_VERSION = 2
PILOT_PARENT_FORMAT = "generals-bots.lg45-experimental-pilot-parent"
PILOT_PARENT_VERSION = 1
PILOT_FORMAT = "generals-bots.lg45-experimental-pilot"
PILOT_VERSION = 2
ARCHITECTURES = ("patch49-reset", "adaptive-role", "cell-region-k32")
PATCH49_MODEL_CONFIG_SHA256 = (
    "e38f59f1bdcaac58fec26f2ade24338924874f0a4c32dc02bd9fe5a49d681124"
)
DEFAULT_PLAN_SAMPLES = 4096
INITIAL_BATCH_SIZE = 1
INITIAL_ACTIVE_DEPTH = 3
DEFAULT_BUILD_DECISION_COEFFICIENT = 0.0
DEFAULT_BUILD_POSITIVE_WEIGHT = 1.0
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
_COUNT_EPSILON = 1.0e-6


class PilotContractError(ValueError):
    """An experimental-pilot identity or state violated its contract."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def identity_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_sha256(value: Any, name: str) -> str:
    if type(value) is not str or SHA256_PATTERN.fullmatch(value) is None:
        raise PilotContractError(f"{name} must be a lowercase SHA-256")
    return value


def _architecture_components(
    architecture: str,
    spec_override: LG45Spec | AdaptiveRoleSpec | CellRegionSpec | None = None,
):
    if architecture == "patch49-reset":
        spec = DEFAULT_SPEC if spec_override is None else spec_override
        if not isinstance(spec, LG45Spec):
            raise TypeError("patch49-reset requires LG45Spec")
        return V2_NETWORK, spec
    if architecture == "adaptive-role":
        spec = ADAPTIVE_ROLE_DEFAULT_SPEC if spec_override is None else spec_override
        if not isinstance(spec, AdaptiveRoleSpec):
            raise TypeError("adaptive-role requires AdaptiveRoleSpec")
        return AR, spec
    if architecture == "cell-region-k32":
        spec = CELL_REGION_K32_SPEC if spec_override is None else spec_override
        if not isinstance(spec, CellRegionSpec) or spec.region_count != 32:
            raise TypeError("cell-region-k32 requires a K32 CellRegionSpec")
        return CR, spec
    raise PilotContractError(f"architecture must be one of {ARCHITECTURES}")


def default_architecture_config_path(architecture: str) -> Path:
    root = Path(__file__).resolve().parents[2]
    if architecture == "patch49-reset":
        return root / "configs/lg45/model.json"
    if architecture == "adaptive-role":
        return root / "configs/lg45_adaptive_roles/model.json"
    if architecture == "cell-region-k32":
        return root / "configs/lg45_cell_region/model.json"
    raise PilotContractError(f"architecture must be one of {ARCHITECTURES}")


def patch49_reset_semantic_manifest(
    spec: LG45Spec | None = None,
) -> dict[str, Any]:
    """Describe the exact frozen v2 Patch49 actor used by the reset arm."""

    resolved = DEFAULT_SPEC if spec is None else spec
    if not isinstance(resolved, LG45Spec):
        raise TypeError("patch49-reset requires LG45Spec")
    abstract = jax.eval_shape(
        lambda key: V2_NETWORK.init_actor(key, resolved),
        jax.random.PRNGKey(0),
    )
    tensors = []
    for name, value in V2_NETWORK.named_parameters(abstract):
        shape = tuple(int(extent) for extent in value.shape)
        tensors.append(
            {
                "name": name,
                "shape": shape,
                "size": math.prod(shape),
                "dtype": str(jnp.dtype(value.dtype)),
            }
        )
    manifest = {
        "format": "generals-bots.lg45-patch49-reset-semantic",
        "version": 1,
        "base_weight_abi_version": V2_NETWORK.WEIGHT_ABI_VERSION,
        "architecture": "patch49-reset",
        "operator": "frozen-v2-patch49",
        "parameter_copy": "all-192-tensors",
        "spec": asdict(resolved),
        "parameter_count": V2_NETWORK.parameter_count(abstract),
        "mac_count": resolved.mac_count(),
        "tensor_count": len(tensors),
        "tensors": tensors,
    }
    manifest["semantic_sha256"] = identity_sha256(manifest)
    return manifest


def _validate_patch49_model_config(payload: Any, spec: LG45Spec) -> None:
    """Fail closed unless model.json describes the exact frozen v2 actor."""

    if not isinstance(payload, dict):
        raise PilotContractError("patch49-reset config must be an object")
    expected = {
        "format": "generals-bots.lg45-model",
        "version": 2,
        "deployed_parameter_count": spec.parameter_count(),
        "worst_case_macs_per_reply": spec.mac_count(),
        "checkpoint_global_blocks": spec.global_blocks,
        "one_full_parameter_tree": True,
    }
    if any(payload.get(name) != value for name, value in expected.items()):
        raise PilotContractError("patch49-reset config differs from frozen v2")
    if payload.get("actor_input", {}).get("total_planes") != spec.input_planes:
        raise PilotContractError("patch49-reset input contract differs")
    if payload.get("local") != {
        "width": spec.local_width,
        "expansion": spec.local_expansion,
        "kernel": spec.local_kernel,
        "encoder_blocks": spec.local_encoder_blocks,
        "decoder_blocks": spec.local_decoder_blocks,
        "patch_size": spec.patch_size,
    }:
        raise PilotContractError("patch49-reset local architecture differs")
    global_config = payload.get("global", {})
    if any(
        global_config.get(name) != value
        for name, value in {
            "width": spec.model_width,
            "heads": spec.attention_heads,
            "ffn": spec.global_ffn,
            "blocks": spec.global_blocks,
            "tokens": spec.tokens,
        }.items()
    ):
        raise PilotContractError("patch49-reset global architecture differs")


def architecture_identity(
    architecture: str,
    *,
    expected_semantic_sha256: str,
    config_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Authenticate the canonical architecture JSON against live semantics."""

    _require_sha256(expected_semantic_sha256, "architecture semantic SHA-256")
    network, spec = _architecture_components(architecture)
    manifest = (
        patch49_reset_semantic_manifest(spec)
        if architecture == "patch49-reset"
        else network.semantic_manifest(spec)
    )
    if manifest["semantic_sha256"] != expected_semantic_sha256:
        raise PilotContractError("architecture semantic SHA-256 differs")
    path = (
        default_architecture_config_path(architecture)
        if config_path is None
        else Path(config_path)
    )
    if path.is_symlink() or not path.is_file():
        raise PilotContractError("architecture config is missing or unsafe")
    try:
        payload = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise PilotContractError("architecture config is unreadable") from error
    if architecture == "patch49-reset":
        if file_sha256(path) != PATCH49_MODEL_CONFIG_SHA256:
            raise PilotContractError("patch49-reset config digest differs")
        _validate_patch49_model_config(payload, spec)
    else:
        expected = network.canonical_model_config(spec)
        if payload != expected:
            raise PilotContractError(
                "architecture config differs from live semantics"
            )
    return {
        "architecture": architecture,
        "semantic_sha256": expected_semantic_sha256,
        "config_sha256": file_sha256(path),
        "config_format": payload["format"],
        "config_version": payload["version"],
        "parameter_count": manifest["parameter_count"],
        "mac_count": manifest["mac_count"],
        "global_blocks": 11,
        "active_depth": INITIAL_ACTIVE_DEPTH,
        "checkpoint_topology": "one-full-tree",
    }


@dataclass(frozen=True)
class PilotConfig:
    architecture: str
    architecture_semantic_sha256: str
    architecture_config_sha256: str
    objective: V2.BCV2Config
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1.0e-4
    initialization_seed: int = 20260813
    d4_coefficient_start: float = 0.0
    d4_coefficient_end: float = 0.1
    d4_ramp_updates: int = 100
    region_load_balance_coefficient: float = 0.0
    region_assignment_entropy_penalty_coefficient: float = 0.0
    region_pairwise_cosine_coefficient: float = 0.0

    def __post_init__(self) -> None:
        if self.architecture not in ARCHITECTURES:
            raise PilotContractError(
                f"architecture must be one of {ARCHITECTURES}"
            )
        _require_sha256(
            self.architecture_semantic_sha256,
            "architecture semantic SHA-256",
        )
        _require_sha256(
            self.architecture_config_sha256,
            "architecture config SHA-256",
        )
        if not isinstance(self.objective, V2.BCV2Config):
            raise TypeError("objective must be BCV2Config")
        if (
            self.objective.full_blocks != 11
            or self.objective.active_depth != INITIAL_ACTIVE_DEPTH
            or self.objective.batch_size != INITIAL_BATCH_SIZE
            or self.objective.plan_samples != DEFAULT_PLAN_SAMPLES
        ):
            raise PilotContractError(
                "initial pilots require full11/depth3/b1/plan4096"
            )
        if (
            type(self.gradient_accumulation_steps) is not int
            or self.gradient_accumulation_steps <= 0
            or DEFAULT_PLAN_SAMPLES % self.gradient_accumulation_steps
        ):
            raise PilotContractError(
                "gradient_accumulation_steps must be a positive divisor of plan4096"
            )
        if (
            type(self.learning_rate) not in (int, float)
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0.0
        ):
            raise PilotContractError("learning_rate must be finite/positive")
        if float(self.objective.learning_rate) != float(self.learning_rate):
            raise PilotContractError(
                "top-level and objective learning rates must match"
            )
        if self.objective.paired_d4_coefficient != 0.0:
            raise PilotContractError(
                "static D4 coefficient must be zero; runtime schedule owns it"
            )
        if type(self.initialization_seed) is not int:
            raise TypeError("initialization_seed must be a Python integer")
        for name in ("d4_coefficient_start", "d4_coefficient_end"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise PilotContractError(f"{name} must be finite")
            if value < 0.0:
                raise PilotContractError(f"{name} must be nonnegative")
        if type(self.d4_ramp_updates) is not int or self.d4_ramp_updates < 0:
            raise PilotContractError("d4_ramp_updates must be nonnegative")
        region_coefficients = (
            self.region_load_balance_coefficient,
            self.region_assignment_entropy_penalty_coefficient,
            self.region_pairwise_cosine_coefficient,
        )
        if any(
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value < 0.0
            for value in region_coefficients
        ):
            raise PilotContractError(
                "region auxiliary coefficients must be finite/nonnegative"
            )
        if self.architecture != "cell-region-k32" and any(
            value != 0.0 for value in region_coefficients
        ):
            raise PilotContractError(
                "region auxiliary coefficients require cell-region-k32"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": PILOT_CONFIG_FORMAT,
            "version": PILOT_CONFIG_VERSION,
            "architecture": self.architecture,
            "architecture_semantic_sha256": (
                self.architecture_semantic_sha256
            ),
            "architecture_config_sha256": self.architecture_config_sha256,
            "objective": self.objective.to_dict(),
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "learning_rate": self.learning_rate,
            "initialization_seed": self.initialization_seed,
            "d4_coefficient_start": self.d4_coefficient_start,
            "d4_coefficient_end": self.d4_coefficient_end,
            "d4_ramp_updates": self.d4_ramp_updates,
            "region_load_balance_coefficient": (
                self.region_load_balance_coefficient
            ),
            "region_assignment_entropy_penalty_coefficient": (
                self.region_assignment_entropy_penalty_coefficient
            ),
            "region_pairwise_cosine_coefficient": (
                self.region_pairwise_cosine_coefficient
            ),
        }

    @classmethod
    def from_dict(cls, value: Any) -> "PilotConfig":
        if type(value) is not dict:
            raise TypeError("pilot config must be an object")
        expected = {
            "format",
            "version",
            "architecture",
            "architecture_semantic_sha256",
            "architecture_config_sha256",
            "objective",
            "gradient_accumulation_steps",
            "learning_rate",
            "initialization_seed",
            "d4_coefficient_start",
            "d4_coefficient_end",
            "d4_ramp_updates",
            "region_load_balance_coefficient",
            "region_assignment_entropy_penalty_coefficient",
            "region_pairwise_cosine_coefficient",
        }
        if set(value) != expected:
            raise PilotContractError("pilot config fields mismatch")
        if (
            value["format"] != PILOT_CONFIG_FORMAT
            or value["version"] != PILOT_CONFIG_VERSION
        ):
            raise PilotContractError("pilot config format/version mismatch")
        return cls(
            architecture=value["architecture"],
            architecture_semantic_sha256=value[
                "architecture_semantic_sha256"
            ],
            architecture_config_sha256=value["architecture_config_sha256"],
            objective=V2.BCV2Config.from_dict(value["objective"]),
            gradient_accumulation_steps=value[
                "gradient_accumulation_steps"
            ],
            learning_rate=value["learning_rate"],
            initialization_seed=value["initialization_seed"],
            d4_coefficient_start=value["d4_coefficient_start"],
            d4_coefficient_end=value["d4_coefficient_end"],
            d4_ramp_updates=value["d4_ramp_updates"],
            region_load_balance_coefficient=value[
                "region_load_balance_coefficient"
            ],
            region_assignment_entropy_penalty_coefficient=value[
                "region_assignment_entropy_penalty_coefficient"
            ],
            region_pairwise_cosine_coefficient=value[
                "region_pairwise_cosine_coefficient"
            ],
        )

    @property
    def sha256(self) -> str:
        return identity_sha256(self.to_dict())


def make_pilot_config(
    parent_config: BC.BCConfig,
    architecture: Mapping[str, Any],
    *,
    initialization_seed: int,
    d4_coefficient_start: float,
    d4_coefficient_end: float,
    d4_ramp_updates: int,
    gradient_accumulation_steps: int = 1,
    learning_rate: float | None = None,
    build_decision_coefficient: float = DEFAULT_BUILD_DECISION_COEFFICIENT,
    build_positive_weight: float = DEFAULT_BUILD_POSITIVE_WEIGHT,
    region_load_balance_coefficient: float = 0.0,
    region_assignment_entropy_penalty_coefficient: float = 0.0,
    region_pairwise_cosine_coefficient: float = 0.0,
) -> PilotConfig:
    """Derive b1/depth3/plan4096 while retaining parent BC coefficients."""

    if not isinstance(parent_config, BC.BCConfig):
        raise TypeError("parent_config must be BCConfig")
    if parent_config.active_depth != INITIAL_ACTIVE_DEPTH:
        raise PilotContractError("pilot parent must be an active-depth3 v2 run")
    for name, value in (
        ("build_decision_coefficient", build_decision_coefficient),
        ("build_positive_weight", build_positive_weight),
    ):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise PilotContractError(f"{name} must be finite")
    if build_decision_coefficient < 0.0:
        raise PilotContractError(
            "build_decision_coefficient must be nonnegative"
        )
    if build_positive_weight <= 0.0:
        raise PilotContractError("build_positive_weight must be positive")
    matched = F.matched_config(
        parent_config,
        arm="control",
        batch_size=INITIAL_BATCH_SIZE,
        plan_samples=DEFAULT_PLAN_SAMPLES,
    )
    target_learning_rate = (
        parent_config.learning_rate
        if learning_rate is None
        else learning_rate
    )
    objective = dataclasses.replace(
        matched,
        learning_rate=float(target_learning_rate),
        build_decision_coefficient=float(build_decision_coefficient),
        build_positive_weight=float(build_positive_weight),
    )
    return PilotConfig(
        architecture=architecture["architecture"],
        architecture_semantic_sha256=architecture["semantic_sha256"],
        architecture_config_sha256=architecture["config_sha256"],
        objective=objective,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=float(target_learning_rate),
        initialization_seed=initialization_seed,
        d4_coefficient_start=d4_coefficient_start,
        d4_coefficient_end=d4_coefficient_end,
        d4_ramp_updates=d4_ramp_updates,
        region_load_balance_coefficient=region_load_balance_coefficient,
        region_assignment_entropy_penalty_coefficient=(
            region_assignment_entropy_penalty_coefficient
        ),
        region_pairwise_cosine_coefficient=(
            region_pairwise_cosine_coefficient
        ),
    )


def build_auxiliary_identity(config: PilotConfig) -> dict[str, Any]:
    """Bind the build-decision auxiliary separately from runtime D4."""

    if not isinstance(config, PilotConfig):
        raise TypeError("config must be PilotConfig")
    return {
        "build_decision_coefficient": (
            config.objective.build_decision_coefficient
        ),
        "build_positive_weight": config.objective.build_positive_weight,
        "paired_supervision": config.objective.paired_supervision,
        "static_paired_d4_coefficient": (
            config.objective.paired_d4_coefficient
        ),
        "dynamic_d4_schedule_separate": True,
    }


def dynamic_d4_coefficient(config: PilotConfig, step) -> jnp.ndarray:
    """Return the runtime coefficient without making it a JIT-static value."""

    if not isinstance(config, PilotConfig):
        raise TypeError("config must be PilotConfig")
    current = jnp.asarray(step, jnp.float32)
    if current.shape != ():
        raise ValueError("pilot step must be scalar")
    if config.d4_ramp_updates == 0:
        fraction = jnp.float32(1.0)
    else:
        fraction = jnp.clip(
            current / jnp.float32(config.d4_ramp_updates), 0.0, 1.0
        )
    start = jnp.float32(config.d4_coefficient_start)
    end = jnp.float32(config.d4_coefficient_end)
    return start + fraction * (end - start)


@dataclass(frozen=True)
class ImmutableV2Parent:
    checkpoint_sha256: str
    run_contract_sha256: str
    config_sha256: str
    source_sha256: str
    data_sha256: str
    checkpoint_step: int
    parameter_count: int = 45_933_583
    weight_abi_version: int = 2

    def __post_init__(self) -> None:
        for name in (
            "checkpoint_sha256",
            "run_contract_sha256",
            "config_sha256",
            "source_sha256",
            "data_sha256",
        ):
            _require_sha256(getattr(self, name), f"parent {name}")
        if type(self.checkpoint_step) is not int or self.checkpoint_step < 0:
            raise PilotContractError("parent checkpoint_step must be nonnegative")
        if self.parameter_count != 45_933_583 or self.weight_abi_version != 2:
            raise PilotContractError("parent must be the frozen full-tree v2 actor")

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": PILOT_PARENT_FORMAT,
            "version": PILOT_PARENT_VERSION,
            "checkpoint_sha256": self.checkpoint_sha256,
            "run_contract_sha256": self.run_contract_sha256,
            "config_sha256": self.config_sha256,
            "source_sha256": self.source_sha256,
            "data_sha256": self.data_sha256,
            "checkpoint_step": self.checkpoint_step,
            "parameter_count": self.parameter_count,
            "weight_abi_version": self.weight_abi_version,
            "mutation_allowed": False,
        }


def parent_identity_from_checkpoint(
    state: BC.BCTrainState,
    contract: Mapping[str, Any],
    *,
    checkpoint_sha256: str,
) -> tuple[ImmutableV2Parent, BC.BCConfig]:
    """Validate a loaded checkpoint as the immutable frozen v2 parent."""

    if not isinstance(state, BC.BCTrainState):
        raise TypeError("parent checkpoint must contain BCTrainState")
    if not isinstance(state.optimizer, L.AdamState):
        raise TypeError("parent checkpoint optimizer must be AdamState")
    if type(contract) is not dict:
        raise TypeError("parent run contract must be an object")
    _require_sha256(checkpoint_sha256, "parent checkpoint SHA-256")
    parent_config = BC.BCConfig.from_dict(contract["config"])
    if (
        contract.get("contract_sha256") is None
        or contract.get("config_sha256") != parent_config.sha256
        or V2_NETWORK.parameter_count(state.params) != 45_933_583
        or len(state.params.get("global_blocks", ())) != 11
    ):
        raise PilotContractError("parent checkpoint is not frozen full-tree v2")
    source = contract.get("source")
    data = contract.get("data")
    if type(source) is not dict or type(data) is not dict:
        raise PilotContractError("parent source/data identity is missing")
    source_sha = source.get("source_sha256")
    _require_sha256(source_sha, "parent source SHA-256")
    step = int(np.asarray(jax.device_get(state.step)))
    parent = ImmutableV2Parent(
        checkpoint_sha256=checkpoint_sha256,
        run_contract_sha256=contract["contract_sha256"],
        config_sha256=parent_config.sha256,
        source_sha256=source_sha,
        data_sha256=identity_sha256(data),
        checkpoint_step=step,
    )
    return parent, parent_config


def initialization_kind(architecture: str) -> str:
    if architecture not in ARCHITECTURES:
        raise PilotContractError(f"architecture must be one of {ARCHITECTURES}")
    return (
        "full-parameter-copy-reset-not-resume"
        if architecture == "patch49-reset"
        else "partial-initialization-not-resume"
    )


def state_transition_kind(architecture: str) -> str:
    if architecture not in ARCHITECTURES:
        raise PilotContractError(f"architecture must be one of {ARCHITECTURES}")
    return (
        "full-copy-reset-not-resume"
        if architecture == "patch49-reset"
        else "partial-init-not-resume"
    )


def _patch49_reset_ledger(parent_params, spec: LG45Spec) -> dict[str, int]:
    expected = jax.eval_shape(
        lambda key: V2_NETWORK.init_actor(key, spec),
        jax.random.PRNGKey(0),
    )
    source_named = V2_NETWORK.named_parameters(parent_params)
    expected_named = V2_NETWORK.named_parameters(expected)
    source_names = tuple(name for name, _ in source_named)
    expected_names = tuple(name for name, _ in expected_named)
    if source_names != expected_names:
        raise PilotContractError("patch49-reset parent tensor names differ")
    copied_parameters = 0
    for (source_name, source), (expected_name, target) in zip(
        source_named, expected_named, strict=True
    ):
        if source_name != expected_name:
            raise PilotContractError("patch49-reset tensor traversal differs")
        if tuple(source.shape) != tuple(target.shape):
            raise PilotContractError(
                f"patch49-reset tensor shape differs: {source_name}"
            )
        if jnp.dtype(source.dtype) != jnp.dtype(target.dtype):
            raise PilotContractError(
                f"patch49-reset tensor dtype differs: {source_name}"
            )
        copied_parameters += math.prod(tuple(int(x) for x in source.shape))
    if copied_parameters != spec.parameter_count():
        raise PilotContractError("patch49-reset parameter count differs")
    return {
        "copied_tensor_count": len(source_named),
        "fresh_tensor_count": 0,
        "copied_parameter_count": copied_parameters,
        "fresh_parameter_count": 0,
        "total_parameter_count": copied_parameters,
    }


def initialize_child_from_v2(
    parent_params,
    config: PilotConfig,
    parent: ImmutableV2Parent,
    *,
    spec_override: LG45Spec | AdaptiveRoleSpec | CellRegionSpec | None = None,
) -> tuple[BC.BCTrainState, dict[str, Any]]:
    """Initialize from v2, then reset Adam, RNG, and all child clocks."""

    if not isinstance(config, PilotConfig):
        raise TypeError("config must be PilotConfig")
    if not isinstance(parent, ImmutableV2Parent):
        raise TypeError("parent must be ImmutableV2Parent")
    network, spec = _architecture_components(
        config.architecture, spec_override
    )
    manifest = (
        patch49_reset_semantic_manifest(spec)
        if config.architecture == "patch49-reset"
        else network.semantic_manifest(spec)
    )
    if manifest["semantic_sha256"] != config.architecture_semantic_sha256:
        raise PilotContractError("child semantic SHA-256 differs from config")
    key = jax.random.PRNGKey(config.initialization_seed)
    if config.architecture == "patch49-reset":
        ledger = _patch49_reset_ledger(parent_params, spec)
        params = jax.tree.map(lambda value: value, parent_params)
        copied_names = [
            name for name, _ in V2_NETWORK.named_parameters(parent_params)
        ]
        lineage = {
            "format": "generals-bots.lg45-patch49-reset-initialization",
            "version": 1,
            "kind": initialization_kind(config.architecture),
            "parent_sha256": parent.checkpoint_sha256,
            "parent_weight_abi_version": V2_NETWORK.WEIGHT_ABI_VERSION,
            "child_weight_abi_version": V2_NETWORK.WEIGHT_ABI_VERSION,
            "child_semantic_sha256": config.architecture_semantic_sha256,
            "optimizer_state": "reset-required",
            "child_clocks": "reset-required",
            "rng_state": "reset-from-initialization-seed",
            "step_zero_actor_equivalence": "bit-identical-parameters",
            "copied_names_sha256": identity_sha256(copied_names),
            "fresh_names_sha256": identity_sha256([]),
            **ledger,
        }
        lineage["lineage_sha256"] = identity_sha256(lineage)
    else:
        params, lineage = network.partial_initialize_from_v2(
            parent_params,
            key,
            spec,
            parent_sha256=parent.checkpoint_sha256,
        )
    if (
        lineage.get("kind") != initialization_kind(config.architecture)
        or lineage.get("optimizer_state") != "reset-required"
        or lineage.get("parent_sha256") != parent.checkpoint_sha256
        or lineage.get("child_semantic_sha256")
        != config.architecture_semantic_sha256
    ):
        raise PilotContractError("architecture initialization lineage differs")
    state = BC.BCTrainState(
        params=params,
        optimizer=L.init_adam(params),
        step=jnp.asarray(0, jnp.int32),
        examples_seen=jnp.asarray(0, jnp.uint32),
        sampler_epoch=jnp.asarray(0, jnp.int32),
        sampler_cursor=jnp.asarray(0, jnp.int32),
        rng_key=jax.random.fold_in(key, jnp.uint32(0x50494C54)),
    )
    validate_child_state(state, config, spec_override=spec)
    return state, lineage


def partial_initialization_ledger_from_v2(
    parent_params,
    architecture: str,
    *,
    spec_override: LG45Spec | AdaptiveRoleSpec | CellRegionSpec | None = None,
) -> dict[str, int]:
    """Return the exact shape/name copy ledger without allocating a child."""

    network, spec = _architecture_components(architecture, spec_override)
    if architecture == "patch49-reset":
        return _patch49_reset_ledger(parent_params, spec)
    return network.partial_initialization_ledger_from_v2(parent_params, spec)


class PilotTrainDiagnostics(NamedTuple):
    loss: V2.BCV2Loss
    region_auxiliary: "RegionAuxiliaryLoss"
    gradient_norm: jnp.ndarray
    clipped_gradient_norm: jnp.ndarray
    learning_rate: jnp.ndarray
    paired_d4_coefficient: jnp.ndarray
    gradient_accumulation_steps: jnp.ndarray
    architecture_health: dict[str, jnp.ndarray]


class RegionAuxiliaryLoss(NamedTuple):
    """Temporary, explicit Cell-Region anti-collapse objective terms."""

    total: jnp.ndarray
    count_kl: jnp.ndarray
    normalized_count_kl: jnp.ndarray
    mean_cell_assignment_entropy: jnp.ndarray
    normalized_mean_cell_assignment_entropy: jnp.ndarray
    mean_pairwise_assignment_cosine: jnp.ndarray


def _zero_region_auxiliary() -> RegionAuxiliaryLoss:
    zero = jnp.float32(0.0)
    return RegionAuxiliaryLoss(zero, zero, zero, zero, zero, zero)


def region_auxiliary_loss(
    diagnostics,
    config: PilotConfig,
) -> RegionAuxiliaryLoss:
    """Compute opt-in anti-collapse terms; all are finite on empty boards."""

    if config.architecture != "cell-region-k32":
        return _zero_region_auxiliary()
    assignment = diagnostics.assignment.astype(jnp.float32)
    counts = diagnostics.counts.astype(jnp.float32)
    active = diagnostics.active_count.astype(jnp.float32)
    k = counts.shape[-1]
    safe_active = jnp.maximum(active, 1.0)
    fractions = counts / safe_active[..., None]
    count_kl = jnp.sum(
        jnp.where(
            fractions > 0.0,
            fractions
            * jnp.log(jnp.maximum(fractions * k, jnp.float32(1.0e-30))),
            jnp.float32(0.0),
        ),
        axis=-1,
    )
    count_kl = jnp.where(active > 0.0, count_kl, jnp.float32(0.0))
    normalized_count_kl = count_kl / jnp.log(jnp.float32(k))

    cell_entropy = -jnp.sum(
        jnp.where(
            assignment > 0.0,
            assignment
            * jnp.log(jnp.maximum(assignment, jnp.float32(1.0e-30))),
            jnp.float32(0.0),
        ),
        axis=-1,
    )
    mean_cell_entropy = jnp.sum(cell_entropy, axis=(-2, -1)) / safe_active
    mean_cell_entropy = jnp.where(
        active > 0.0, mean_cell_entropy, jnp.float32(0.0)
    )
    normalized_cell_entropy = mean_cell_entropy / jnp.log(jnp.float32(k))

    flat = assignment.reshape(assignment.shape[0], -1, k)
    gram = jnp.einsum("bnk,bnl->bkl", flat, flat)
    norms = jnp.sqrt(jnp.maximum(jnp.diagonal(gram, axis1=-2, axis2=-1), 0.0))
    denominator = norms[..., :, None] * norms[..., None, :]
    cosine = jnp.where(
        denominator > _COUNT_EPSILON,
        gram / jnp.maximum(denominator, _COUNT_EPSILON),
        jnp.float32(0.0),
    )
    off_diagonal = ~jnp.eye(k, dtype=jnp.bool_)
    valid_pairs = off_diagonal[None, :, :] & (
        denominator > _COUNT_EPSILON
    )
    pair_count = jnp.sum(valid_pairs, axis=(-2, -1))
    mean_pairwise_cosine = jnp.sum(
        jnp.where(valid_pairs, cosine, jnp.float32(0.0)), axis=(-2, -1)
    ) / jnp.maximum(pair_count.astype(jnp.float32), 1.0)

    normalized_count_kl_mean = jnp.mean(
        normalized_count_kl, dtype=jnp.float32
    )
    normalized_entropy_mean = jnp.mean(
        normalized_cell_entropy, dtype=jnp.float32
    )
    cosine_mean = jnp.mean(mean_pairwise_cosine, dtype=jnp.float32)
    total = (
        jnp.float32(config.region_load_balance_coefficient)
        * normalized_count_kl_mean
        + jnp.float32(
            config.region_assignment_entropy_penalty_coefficient
        )
        * normalized_entropy_mean
        + jnp.float32(config.region_pairwise_cosine_coefficient)
        * cosine_mean
    )
    return RegionAuxiliaryLoss(
        total=total,
        count_kl=jnp.mean(count_kl, dtype=jnp.float32),
        normalized_count_kl=normalized_count_kl_mean,
        mean_cell_assignment_entropy=jnp.mean(
            mean_cell_entropy, dtype=jnp.float32
        ),
        normalized_mean_cell_assignment_entropy=normalized_entropy_mean,
        mean_pairwise_assignment_cosine=cosine_mean,
    )


def _role_health(diagnostics, prefix: str) -> dict[str, jnp.ndarray]:
    return {
        f"{prefix}_role_mass_min": jnp.min(diagnostics.mass),
        f"{prefix}_role_mass_max": jnp.max(diagnostics.mass),
        f"{prefix}_role_mass_fraction_min": jnp.min(
            diagnostics.mass_fraction
        ),
        f"{prefix}_role_mass_fraction_max": jnp.max(
            diagnostics.mass_fraction
        ),
        f"{prefix}_role_spatial_entropy_mean": jnp.mean(
            diagnostics.spatial_entropy, dtype=jnp.float32
        ),
        f"{prefix}_role_normalized_entropy_mean": jnp.mean(
            diagnostics.normalized_spatial_entropy, dtype=jnp.float32
        ),
        f"{prefix}_role_centroid_row_std": jnp.std(
            diagnostics.centroids[..., 0]
        ),
        f"{prefix}_role_centroid_col_std": jnp.std(
            diagnostics.centroids[..., 1]
        ),
        f"{prefix}_role_low_mass_count": jnp.sum(
            diagnostics.low_mass.astype(jnp.int32)
        ),
        f"{prefix}_role_max_pairwise_cosine": jnp.max(
            diagnostics.max_pairwise_assignment_cosine
        ),
        f"{prefix}_role_mean_cell_assignment_entropy": jnp.mean(
            diagnostics.mean_cell_assignment_entropy, dtype=jnp.float32
        ),
    }


def _region_health(diagnostics, prefix: str) -> dict[str, jnp.ndarray]:
    counts = diagnostics.counts.astype(jnp.float32)
    active = diagnostics.active_count.astype(jnp.float32)
    safe_active = jnp.maximum(active, 1.0)
    fractions = counts / safe_active[..., None]
    mass_entropy = -jnp.sum(
        jnp.where(
            fractions > 0.0,
            fractions * jnp.log(jnp.maximum(fractions, 1.0e-30)),
            0.0,
        ),
        axis=-1,
    )
    effective_count = jnp.where(
        active > 0.0, jnp.exp(mass_entropy), jnp.float32(0.0)
    )
    assignment = diagnostics.assignment.astype(jnp.float32)
    cell_entropy = -jnp.sum(
        jnp.where(
            assignment > 0.0,
            assignment * jnp.log(jnp.maximum(assignment, 1.0e-30)),
            0.0,
        ),
        axis=-1,
    )
    mean_cell_entropy = jnp.sum(cell_entropy, axis=(-2, -1)) / safe_active
    low_threshold = jnp.float32(0.1 / counts.shape[-1])
    k = counts.shape[-1]
    normalized_count_kl = jnp.sum(
        jnp.where(
            fractions > 0.0,
            fractions
            * jnp.log(jnp.maximum(fractions * k, jnp.float32(1.0e-30))),
            jnp.float32(0.0),
        ),
        axis=-1,
    ) / jnp.log(jnp.float32(k))
    normalized_count_kl = jnp.where(
        active > 0.0, normalized_count_kl, jnp.float32(0.0)
    )
    normalized_count_imbalance = jnp.mean(
        jnp.square(fractions * k - 1.0), axis=-1
    )
    normalized_count_imbalance = jnp.where(
        active > 0.0, normalized_count_imbalance, jnp.float32(0.0)
    )
    flat = assignment.reshape(assignment.shape[0], -1, k)
    gram = jnp.einsum("bnk,bnl->bkl", flat, flat)
    norms = jnp.sqrt(
        jnp.maximum(jnp.diagonal(gram, axis1=-2, axis2=-1), 0.0)
    )
    denominator = norms[..., :, None] * norms[..., None, :]
    cosine = jnp.where(
        denominator > _COUNT_EPSILON,
        gram / jnp.maximum(denominator, _COUNT_EPSILON),
        jnp.float32(0.0),
    )
    off_diagonal = ~jnp.eye(k, dtype=jnp.bool_)
    valid_pairs = off_diagonal[None, :, :] & (
        denominator > _COUNT_EPSILON
    )
    pair_count = jnp.sum(valid_pairs, axis=(-2, -1))
    mean_pairwise_cosine = jnp.sum(
        jnp.where(valid_pairs, cosine, jnp.float32(0.0)), axis=(-2, -1)
    ) / jnp.maximum(pair_count.astype(jnp.float32), 1.0)
    max_pairwise_cosine = jnp.max(
        jnp.where(valid_pairs, cosine, jnp.float32(0.0)), axis=(-2, -1)
    )

    board_size = assignment.shape[1]
    rows, columns = jnp.meshgrid(
        jnp.arange(board_size, dtype=jnp.float32),
        jnp.arange(board_size, dtype=jnp.float32),
        indexing="ij",
    )
    row_delta = rows[None, :, :, None] - diagnostics.centroids[
        :, None, None, :, 0
    ]
    column_delta = columns[None, :, :, None] - diagnostics.centroids[
        :, None, None, :, 1
    ]
    squared_distance = row_delta * row_delta + column_delta * column_delta
    radius = jnp.sqrt(
        jnp.sum(assignment * squared_distance, axis=(-3, -2))
        / jnp.maximum(counts, _COUNT_EPSILON)
    )
    valid_regions = counts > _COUNT_EPSILON
    valid_region_count = jnp.sum(valid_regions)
    return {
        f"{prefix}_region_mass_min": jnp.min(counts),
        f"{prefix}_region_mass_max": jnp.max(counts),
        f"{prefix}_region_mass_fraction_max": jnp.max(fractions),
        f"{prefix}_region_effective_count_mean": jnp.mean(
            effective_count, dtype=jnp.float32
        ),
        f"{prefix}_region_effective_count_min": jnp.min(
            effective_count
        ),
        f"{prefix}_region_normalized_count_kl_mean": jnp.mean(
            normalized_count_kl, dtype=jnp.float32
        ),
        f"{prefix}_region_normalized_count_imbalance_mean": jnp.mean(
            normalized_count_imbalance, dtype=jnp.float32
        ),
        f"{prefix}_region_assignment_entropy_mean": jnp.mean(
            mean_cell_entropy, dtype=jnp.float32
        ),
        f"{prefix}_region_empty_count": jnp.sum(
            (counts <= _COUNT_EPSILON).astype(jnp.int32)
        ),
        f"{prefix}_region_low_mass_count": jnp.sum(
            (fractions < low_threshold).astype(jnp.int32)
        ),
        f"{prefix}_region_centroid_row_std": jnp.std(
            diagnostics.centroids[..., 0]
        ),
        f"{prefix}_region_centroid_col_std": jnp.std(
            diagnostics.centroids[..., 1]
        ),
        f"{prefix}_region_radius_mean": jnp.sum(
            jnp.where(valid_regions, radius, 0.0), dtype=jnp.float32
        ) / jnp.maximum(valid_region_count.astype(jnp.float32), 1.0),
        f"{prefix}_region_radius_max": jnp.max(
            jnp.where(valid_regions, radius, 0.0)
        ),
        f"{prefix}_region_pairwise_cosine_mean": jnp.mean(
            mean_pairwise_cosine, dtype=jnp.float32
        ),
        f"{prefix}_region_pairwise_cosine_max": jnp.max(
            max_pairwise_cosine
        ),
        f"{prefix}_region_smoothmax_mean_gap": jnp.mean(
            jnp.abs(diagnostics.smoothmax - diagnostics.mean),
            dtype=jnp.float32,
        ),
    }


def _forward_batch(params, inputs, config: PilotConfig, spec, prefix: str):
    network, _ = _architecture_components(config.architecture, spec)

    if config.architecture == "patch49-reset":
        outputs = jax.vmap(
            lambda sample: network.actor_forward(
                params,
                sample,
                spec,
                active_depth=INITIAL_ACTIVE_DEPTH,
                compute_dtype=jnp.bfloat16,
            )
        )(inputs)
        return outputs, None, {
            f"{prefix}_patch49_reset_control": jnp.int32(1)
        }

    def forward_one(sample):
        return network.actor_forward_with_diagnostics(
            params,
            sample,
            spec,
            active_depth=INITIAL_ACTIVE_DEPTH,
            compute_dtype=jnp.bfloat16,
        )

    forwarded = jax.vmap(forward_one)(inputs)
    if config.architecture == "adaptive-role":
        health = _role_health(forwarded.diagnostics, prefix)
    else:
        health = _region_health(forwarded.diagnostics, prefix)
    return forwarded.outputs, forwarded.diagnostics, health


def hard_region_component_metrics(
    assignment: Any, active: Any
) -> dict[str, float | int]:
    """Compute exact 4-neighbor hard-region components outside the JIT path."""

    probabilities = np.asarray(jax.device_get(assignment), dtype=np.float32)
    mask = np.asarray(jax.device_get(active), dtype=np.bool_)
    if probabilities.ndim != 4 or mask.shape != probabilities.shape[:3]:
        raise ValueError("assignment/active batch shapes mismatch")
    if not np.isfinite(probabilities).all():
        raise FloatingPointError("region assignment is non-finite")
    totals: list[int] = []
    occupied_counts: list[int] = []
    fragmented_counts: list[int] = []
    maximums: list[int] = []
    for sample_assignment, sample_active in zip(probabilities, mask):
        labels = np.argmax(sample_assignment, axis=-1)
        occupied = np.unique(labels[sample_active])
        components_by_region: list[int] = []
        for region in occupied:
            region_mask = sample_active & (labels == region)
            unseen = set(map(tuple, np.argwhere(region_mask)))
            components = 0
            while unseen:
                components += 1
                frontier = [unseen.pop()]
                while frontier:
                    row, column = frontier.pop()
                    for neighbor in (
                        (row - 1, column),
                        (row + 1, column),
                        (row, column - 1),
                        (row, column + 1),
                    ):
                        if neighbor in unseen:
                            unseen.remove(neighbor)
                            frontier.append(neighbor)
            components_by_region.append(components)
        total = sum(components_by_region)
        totals.append(total)
        occupied_counts.append(len(components_by_region))
        fragmented_counts.append(
            sum(components > 1 for components in components_by_region)
        )
        maximums.append(max(components_by_region, default=0))
    batch = max(len(totals), 1)
    occupied_total = max(sum(occupied_counts), 1)
    return {
        "region_hard_occupied_mean": sum(occupied_counts) / batch,
        "region_hard_connected_components_mean": sum(totals) / batch,
        "region_hard_components_per_occupied": sum(totals)
        / occupied_total,
        "region_hard_max_components": max(maximums, default=0),
        "region_hard_fragmented_count": sum(fragmented_counts),
    }


def architecture_health_snapshot(
    params,
    inputs,
    config: PilotConfig,
    *,
    spec_override: LG45Spec | AdaptiveRoleSpec | CellRegionSpec | None = None,
) -> dict[str, float | int]:
    """Run a lower-frequency base-view snapshot, including exact components."""

    _, spec = _architecture_components(config.architecture, spec_override)
    _, diagnostics, health = _forward_batch(
        params, inputs, config, spec, "snapshot"
    )
    result: dict[str, float | int] = {}
    for name, value in jax.device_get(health).items():
        array = np.asarray(value)
        if array.shape != ():
            raise PilotContractError(f"health metric {name} is not scalar")
        result[name] = (
            int(array)
            if array.dtype.kind in "iu"
            else float(array)
        )
        if not math.isfinite(float(result[name])):
            raise FloatingPointError(f"health metric {name} is non-finite")
    if config.architecture == "cell-region-k32":
        result.update(
            hard_region_component_metrics(
                diagnostics.assignment, inputs.active
            )
        )
    return result


def accumulated_architecture_health_snapshot(
    params,
    inputs,
    config: PilotConfig,
    *,
    spec_override: LG45Spec | AdaptiveRoleSpec | CellRegionSpec | None = None,
) -> dict[str, float | int]:
    """Aggregate host diagnostics from strictly sequential physical-b1 forwards."""

    leaves = jax.tree.leaves(inputs)
    if not leaves or any(
        value.shape[0] != config.gradient_accumulation_steps
        for value in leaves
    ):
        raise PilotContractError(
            "health snapshot inputs must match gradient_accumulation_steps"
        )
    snapshots = []
    for index in range(config.gradient_accumulation_steps):
        one = jax.tree.map(
            lambda value: value[index : index + 1], inputs
        )
        snapshots.append(
            architecture_health_snapshot(
                params, one, config, spec_override=spec_override
            )
        )
    fields = set(snapshots[0])
    if any(set(snapshot) != fields for snapshot in snapshots[1:]):
        raise PilotContractError("health snapshot fields changed within update")
    result: dict[str, float | int] = {}
    for name in sorted(fields):
        values = [snapshot[name] for snapshot in snapshots]
        if name.endswith("_min"):
            result[name] = min(values)
        elif name.endswith("_max") or "_max_" in name:
            result[name] = max(values)
        elif name.endswith("_count"):
            result[name] = sum(int(value) for value in values)
        elif name.endswith("_control"):
            result[name] = min(int(value) for value in values)
        else:
            result[name] = sum(float(value) for value in values) / len(values)
    if config.architecture == "cell-region-k32":
        occupied = sum(
            float(snapshot["region_hard_occupied_mean"])
            for snapshot in snapshots
        )
        components = sum(
            float(snapshot["region_hard_connected_components_mean"])
            for snapshot in snapshots
        )
        result["region_hard_components_per_occupied"] = (
            components / max(occupied, 1.0)
        )
    return result


def batch_loss(
    params,
    batch: BCBatch,
    symmetries: jnp.ndarray,
    config: PilotConfig,
    *,
    paired_d4_coefficient: jnp.ndarray,
    spec_override: LG45Spec | AdaptiveRoleSpec | CellRegionSpec | None = None,
) -> tuple[
    V2.BCV2Loss, RegionAuxiliaryLoss, dict[str, jnp.ndarray]
]:
    """Apply the unchanged BC-v2 objective to one architecture adapter."""

    if not isinstance(batch, BCBatch):
        raise TypeError("batch must be BCBatch")
    if batch.actions.shape[0] != INITIAL_BATCH_SIZE:
        raise PilotContractError("initial pilot batches must have size one")
    _, spec = _architecture_components(config.architecture, spec_override)
    paired = V2.transform_batch(batch, symmetries)
    base_outputs, base_diagnostics, base_health = _forward_batch(
        params, batch.inputs, config, spec, "base"
    )
    paired_outputs, paired_diagnostics, paired_health = _forward_batch(
        params, paired.inputs, config, spec, "paired"
    )
    loss = V2.loss_from_outputs(
        base_outputs,
        paired_outputs,
        batch,
        paired,
        symmetries,
        config.objective,
        paired_d4_coefficient=paired_d4_coefficient,
    )
    base_auxiliary = region_auxiliary_loss(base_diagnostics, config)
    paired_auxiliary = region_auxiliary_loss(paired_diagnostics, config)
    auxiliary = jax.tree.map(
        lambda left, right: jnp.float32(0.5) * (left + right),
        base_auxiliary,
        paired_auxiliary,
    )
    return loss, auxiliary, {**base_health, **paired_health}


def _microbatch(batch: BCBatch, index: jnp.ndarray) -> BCBatch:
    """Select one traced row while keeping the physical batch dimension one."""

    return jax.tree.map(
        lambda value: jax.lax.dynamic_slice_in_dim(value, index, 1, axis=0),
        batch,
    )


def _sum_tree(left, right):
    return jax.tree.map(lambda a, b: a + b, left, right)


def _mean_scalar_tree(value, count: int):
    denominator = jnp.float32(count)
    return jax.tree.map(
        lambda item: (
            item
            if jnp.issubdtype(item.dtype, jnp.integer)
            else item / denominator
        ),
        value,
    )


def _weighted_loss_sums(loss: V2.BCV2Loss) -> dict[str, jnp.ndarray]:
    """Sufficient statistics for count-weighted conditional diagnostics."""

    return {
        "build_decision": loss.build_decision
        * loss.build_decision_count.astype(jnp.float32),
        "consistency_move": loss.consistency.move
        * loss.consistency.move_count.astype(jnp.float32),
        "consistency_build": loss.consistency.build
        * loss.consistency.build_count.astype(jnp.float32),
        "base_move": loss.base.move * loss.base.move_count.astype(jnp.float32),
        "base_build": loss.base.build
        * loss.base.build_count.astype(jnp.float32),
        "base_move_accuracy": loss.base.move_accuracy
        * loss.base.move_count.astype(jnp.float32),
        "base_build_accuracy": loss.base.build_accuracy
        * loss.base.build_count.astype(jnp.float32),
        "paired_move": loss.paired.move
        * loss.paired.move_count.astype(jnp.float32),
        "paired_build": loss.paired.build
        * loss.paired.build_count.astype(jnp.float32),
        "paired_move_accuracy": loss.paired.move_accuracy
        * loss.paired.move_count.astype(jnp.float32),
        "paired_build_accuracy": loss.paired.build_accuracy
        * loss.paired.build_count.astype(jnp.float32),
    }


def _safe_weighted_mean(total: jnp.ndarray, count: jnp.ndarray) -> jnp.ndarray:
    return total / jnp.maximum(count.astype(jnp.float32), jnp.float32(1.0))


def _finalize_accumulated_loss(
    loss_sum: V2.BCV2Loss,
    weighted_sums: Mapping[str, jnp.ndarray],
    accumulation_steps: int,
) -> V2.BCV2Loss:
    """Keep optimized totals as sample means and conditional fields count-weighted."""

    loss = _mean_scalar_tree(loss_sum, accumulation_steps)
    consistency = loss.consistency._replace(
        move=_safe_weighted_mean(
            weighted_sums["consistency_move"], loss.consistency.move_count
        ),
        build=_safe_weighted_mean(
            weighted_sums["consistency_build"], loss.consistency.build_count
        ),
    )
    base = loss.base._replace(
        move=_safe_weighted_mean(weighted_sums["base_move"], loss.base.move_count),
        build=_safe_weighted_mean(
            weighted_sums["base_build"], loss.base.build_count
        ),
        move_accuracy=_safe_weighted_mean(
            weighted_sums["base_move_accuracy"], loss.base.move_count
        ),
        build_accuracy=_safe_weighted_mean(
            weighted_sums["base_build_accuracy"], loss.base.build_count
        ),
    )
    paired = loss.paired._replace(
        move=_safe_weighted_mean(
            weighted_sums["paired_move"], loss.paired.move_count
        ),
        build=_safe_weighted_mean(
            weighted_sums["paired_build"], loss.paired.build_count
        ),
        move_accuracy=_safe_weighted_mean(
            weighted_sums["paired_move_accuracy"], loss.paired.move_count
        ),
        build_accuracy=_safe_weighted_mean(
            weighted_sums["paired_build_accuracy"], loss.paired.build_count
        ),
    )
    return loss._replace(
        build_decision=_safe_weighted_mean(
            weighted_sums["build_decision"], loss.build_decision_count
        ),
        consistency=consistency,
        base=base,
        paired=paired,
    )


def _accumulate_health(
    left: Mapping[str, jnp.ndarray], right: Mapping[str, jnp.ndarray]
) -> dict[str, jnp.ndarray]:
    if set(left) != set(right):
        raise PilotContractError("architecture health fields changed within update")
    result = {}
    for name in left:
        if name.endswith("_min"):
            result[name] = jnp.minimum(left[name], right[name])
        elif name.endswith("_max") or "_max_" in name:
            result[name] = jnp.maximum(left[name], right[name])
        elif name.endswith("_control"):
            result[name] = jnp.minimum(left[name], right[name])
        else:
            result[name] = left[name] + right[name]
    return result


def _finalize_health(
    health: Mapping[str, jnp.ndarray], accumulation_steps: int
) -> dict[str, jnp.ndarray]:
    result = {}
    denominator = jnp.float32(accumulation_steps)
    for name, value in health.items():
        if (
            name.endswith("_min")
            or name.endswith("_max")
            or "_max_" in name
            or name.endswith("_count")
            or name.endswith("_control")
        ):
            result[name] = value
        else:
            result[name] = value / denominator
    return result


def train_step(
    state: BC.BCTrainState,
    batch: BCBatch,
    config: PilotConfig,
    *,
    paired_d4_coefficient: jnp.ndarray,
    spec_override: LG45Spec | AdaptiveRoleSpec | CellRegionSpec | None = None,
) -> tuple[BC.BCTrainState, PilotTrainDiagnostics]:
    """Average sequential b1 gradients, then clip and apply one Adam update."""

    if not isinstance(state, BC.BCTrainState):
        raise TypeError("state must be BCTrainState")
    coefficient = jnp.asarray(paired_d4_coefficient, jnp.float32)
    if coefficient.shape != ():
        raise ValueError("paired D4 coefficient must be scalar")
    accumulation_steps = config.gradient_accumulation_steps
    if batch.actions.shape[0] != accumulation_steps:
        raise PilotContractError(
            "pilot update batch must equal gradient_accumulation_steps"
        )
    symmetry_key = jax.random.fold_in(state.rng_key, jnp.uint32(0x4434))
    symmetries = jax.random.randint(
        symmetry_key,
        (accumulation_steps,),
        minval=1,
        maxval=8,
        dtype=jnp.int32,
    )

    def evaluate_one(index):
        one = _microbatch(batch, index)

        def loss_fn(params):
            loss, auxiliary, health = batch_loss(
                params,
                one,
                jax.lax.dynamic_slice_in_dim(
                    symmetries, index, 1, axis=0
                ),
                config,
                paired_d4_coefficient=coefficient,
                spec_override=spec_override,
            )
            return loss.total + auxiliary.total, (loss, auxiliary, health)

        (_, (loss, auxiliary, health)), gradient = jax.value_and_grad(
            loss_fn, has_aux=True
        )(state.params)
        return gradient, loss, auxiliary, health

    gradients, loss_sum, auxiliary_sum, health_sum = evaluate_one(
        jnp.int32(0)
    )
    weighted_sums = _weighted_loss_sums(loss_sum)

    def accumulate(carry, index):
        gradient_sum, accumulated_loss, accumulated_auxiliary, weighted, health = carry
        gradient, loss, auxiliary, one_health = evaluate_one(index)
        return (
            _sum_tree(gradient_sum, gradient),
            _sum_tree(accumulated_loss, loss),
            _sum_tree(accumulated_auxiliary, auxiliary),
            _sum_tree(weighted, _weighted_loss_sums(loss)),
            _accumulate_health(health, one_health),
        ), None

    if accumulation_steps > 1:
        (
            gradients,
            loss_sum,
            auxiliary_sum,
            weighted_sums,
            health_sum,
        ), _ = jax.lax.scan(
            accumulate,
            (gradients, loss_sum, auxiliary_sum, weighted_sums, health_sum),
            jnp.arange(1, accumulation_steps, dtype=jnp.int32),
        )

    gradients = jax.tree.map(
        lambda value: value / jnp.float32(accumulation_steps), gradients
    )
    loss = _finalize_accumulated_loss(
        loss_sum, weighted_sums, accumulation_steps
    )
    auxiliary = _mean_scalar_tree(auxiliary_sum, accumulation_steps)
    health = _finalize_health(health_sum, accumulation_steps)
    update = L.adam_step(
        state.params,
        gradients,
        state.optimizer,
        jnp.float32(config.learning_rate),
        max_gradient_norm=config.objective.gradient_clip,
    )
    next_state = state._replace(
        params=update.params,
        optimizer=update.optimizer,
        step=state.step + jnp.int32(1),
        examples_seen=state.examples_seen + jnp.uint32(accumulation_steps),
        rng_key=jax.random.fold_in(state.rng_key, state.step + jnp.int32(1)),
    )
    return next_state, PilotTrainDiagnostics(
        loss=loss,
        region_auxiliary=auxiliary,
        gradient_norm=update.gradient_norm,
        clipped_gradient_norm=update.clipped_gradient_norm,
        learning_rate=jnp.float32(config.learning_rate),
        paired_d4_coefficient=coefficient,
        gradient_accumulation_steps=jnp.int32(accumulation_steps),
        architecture_health=health,
    )


def advance_sampler(
    state: BC.BCTrainState, config: PilotConfig
) -> BC.BCTrainState:
    cursor = state.sampler_cursor + jnp.int32(
        config.gradient_accumulation_steps
    )
    epoch_delta = cursor // jnp.int32(DEFAULT_PLAN_SAMPLES)
    return state._replace(
        sampler_epoch=state.sampler_epoch + epoch_delta,
        sampler_cursor=cursor % jnp.int32(DEFAULT_PLAN_SAMPLES),
    )


def _host_int(value: Any, name: str) -> int:
    array = np.asarray(jax.device_get(value))
    if array.shape != () or array.dtype.kind not in "iu":
        raise PilotContractError(f"{name} must be an integer scalar")
    return int(array)


def validate_child_state(
    state: BC.BCTrainState,
    config: PilotConfig,
    *,
    spec_override: LG45Spec | AdaptiveRoleSpec | CellRegionSpec | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    """Validate the architecture tree, reset lineage, and exact sampler clock."""

    if not isinstance(state, BC.BCTrainState):
        raise TypeError("pilot checkpoint state must be BCTrainState")
    if not isinstance(state.optimizer, L.AdamState):
        raise TypeError("pilot optimizer must be AdamState")
    network, spec = _architecture_components(
        config.architecture, spec_override
    )
    count = network.parameter_count(state.params)
    expected = spec.parameter_count()
    if count != expected or len(state.params.get("global_blocks", ())) != 11:
        raise PilotContractError("pilot checkpoint is not the full architecture tree")
    structure = jax.tree.structure(state.params)
    if structure != jax.tree.structure(
        state.optimizer.first_moment
    ) or structure != jax.tree.structure(state.optimizer.second_moment):
        raise PilotContractError("pilot Adam moments do not match parameters")
    step = _host_int(state.step, "step")
    examples = _host_int(state.examples_seen, "examples_seen")
    epoch = _host_int(state.sampler_epoch, "sampler_epoch")
    cursor = _host_int(state.sampler_cursor, "sampler_cursor")
    optimizer_step = _host_int(state.optimizer.count, "optimizer.count")
    accumulation_steps = config.gradient_accumulation_steps
    if optimizer_step != step or examples != step * accumulation_steps:
        raise PilotContractError("pilot reset update/example clocks disagree")
    if (
        cursor >= DEFAULT_PLAN_SAMPLES
        or cursor % accumulation_steps
        or epoch * DEFAULT_PLAN_SAMPLES + cursor != examples
    ):
        raise PilotContractError("pilot sampler clock disagrees")
    rng = np.asarray(jax.device_get(state.rng_key))
    if rng.shape != (2,) or rng.dtype != np.dtype("uint32"):
        raise PilotContractError("pilot RNG key must be raw uint32[2]")
    if metadata is not None and (
        metadata.get("step") != step
        or metadata.get("examples_seen") != examples
        or metadata.get("optimizer_step") != optimizer_step
        or metadata.get("sampler_epoch") != epoch
        or metadata.get("sampler_cursor") != cursor
        or metadata.get("gradient_accumulation_steps")
        != accumulation_steps
    ):
        raise PilotContractError("pilot checkpoint metadata clocks disagree")
    return {
        "step": step,
        "examples_seen": examples,
        "sampler_epoch": epoch,
        "sampler_cursor": cursor,
        "optimizer_step": optimizer_step,
        "gradient_accumulation_steps": accumulation_steps,
        "parameter_count": count,
    }


def shared_cache_identity(
    cache_identity: Mapping[str, Any],
    *,
    plan_sha256: str,
    data_attestation: Mapping[str, Any],
    source_sha256: str,
) -> dict[str, Any]:
    """Bind a runner-read-only 4096-row materialization cache."""

    _require_sha256(plan_sha256, "epoch plan SHA-256")
    _require_sha256(source_sha256, "cache source SHA-256")
    if not isinstance(cache_identity, Mapping):
        raise PilotContractError("shared cache identity must be an object")
    try:
        F.revalidate_shared_materialization_manifest(cache_identity)
    except (F.ForkContractError, OSError) as error:
        raise PilotContractError("shared cache identity is invalid") from error
    if (
        cache_identity.get("samples") != DEFAULT_PLAN_SAMPLES
        or cache_identity.get("epoch") != 0
        or cache_identity.get("plan_sha256") != plan_sha256
        or cache_identity.get("materializer_source_sha256") != source_sha256
    ):
        raise PilotContractError("shared cache plan/source identity differs")
    data_sha256 = identity_sha256(data_attestation)
    return {
        "materialization": dict(cache_identity),
        "authenticated_data_sha256": data_sha256,
        "open_contract": (
            "bc_v2_fork.open_shared_materialization_cache"
        ),
    }


def build_run_contract(
    *,
    config: PilotConfig,
    architecture: Mapping[str, Any],
    parent: ImmutableV2Parent,
    data_attestation: Mapping[str, Any],
    epoch_plan: Mapping[str, Any],
    shared_cache: Mapping[str, Any] | None,
    source: Mapping[str, Any],
    runtime: Mapping[str, Any],
    initialization_lineage: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind every child, parent, data, cache, and initialization identity."""

    if architecture.get("architecture") != config.architecture:
        raise PilotContractError("architecture choice differs from config")
    if (
        architecture.get("semantic_sha256")
        != config.architecture_semantic_sha256
        or architecture.get("config_sha256")
        != config.architecture_config_sha256
    ):
        raise PilotContractError("architecture identity differs from config")
    if (
        initialization_lineage.get("kind")
        != initialization_kind(config.architecture)
        or initialization_lineage.get("optimizer_state") != "reset-required"
        or initialization_lineage.get("parent_sha256")
        != parent.checkpoint_sha256
    ):
        raise PilotContractError("initialization lineage differs")
    if (
        epoch_plan.get("samples") != DEFAULT_PLAN_SAMPLES
        or epoch_plan.get("epoch") != 0
    ):
        raise PilotContractError("initial epoch plan must be epoch0/4096")
    _require_sha256(epoch_plan.get("sha256"), "epoch plan SHA-256")
    value = {
        "format": K.RUN_CONTRACT_FORMAT,
        "version": K.RUN_CONTRACT_VERSION,
        "config": config.to_dict(),
        "config_sha256": config.sha256,
        "data": dict(data_attestation),
        "data_sha256": identity_sha256(data_attestation),
        "source": dict(source),
        "model": dict(architecture),
        "runtime": dict(runtime),
        "pilot": {
            "format": PILOT_FORMAT,
            "version": PILOT_VERSION,
            "architecture": config.architecture,
            "immutable_v2_parent": parent.to_dict(),
            "initialization": dict(initialization_lineage),
            "state_transition": state_transition_kind(config.architecture),
            "optimizer": "fresh-zero-adam",
            "child_clocks": "reset-to-zero",
            "active_depth": INITIAL_ACTIVE_DEPTH,
            "microbatch_size": INITIAL_BATCH_SIZE,
            "gradient_accumulation_steps": (
                config.gradient_accumulation_steps
            ),
            "effective_batch_size": config.gradient_accumulation_steps,
            "optimizer_schedule": {
                "learning_rate": config.learning_rate,
                "gradient_clip": config.objective.gradient_clip,
                "gradient_reduction": "mean-of-sequential-b1-objectives",
                "clip_timing": "once-after-gradient-mean",
                "adam_updates_per_window": 1,
            },
            "paired_symmetry_schedule": (
                "one-nonidentity-selector-per-microexample-from-pre-update-rng"
            ),
            "checkpoint_window": "complete-accumulation-window-only",
            "epoch_plan": dict(epoch_plan),
            "shared_cache": (
                None if shared_cache is None else dict(shared_cache)
            ),
            "checkpoint_rotation": "save-generation-modulo-two",
            "build_auxiliary": build_auxiliary_identity(config),
            "dynamic_d4_coefficient": {
                "start": config.d4_coefficient_start,
                "end": config.d4_coefficient_end,
                "ramp_updates": config.d4_ramp_updates,
                "runtime_scalar": True,
            },
            "cell_region_auxiliary": {
                "applicable": config.architecture == "cell-region-k32",
                "temporary_diagnostic_only": True,
                "first_zero_aux_smoke_required": True,
                "load_balance_coefficient": (
                    config.region_load_balance_coefficient
                ),
                "assignment_entropy_penalty_coefficient": (
                    config.region_assignment_entropy_penalty_coefficient
                ),
                "pairwise_cosine_coefficient": (
                    config.region_pairwise_cosine_coefficient
                ),
                "topology_optimized": False,
                "recommended_next_ablation": (
                    "small-load-balance-only-after-zero-aux-health"
                ),
            },
        },
    }
    return K.bind_run_contract(value)


def checkpoint_metadata(
    summary: Mapping[str, int],
    *,
    epoch_plan_sha256: str,
    architecture_semantic_sha256: str,
    parent_checkpoint_sha256: str,
    shared_cache: Mapping[str, Any] | None,
) -> dict[str, Any]:
    return {
        "step": summary["step"],
        "examples_seen": summary["examples_seen"],
        "optimizer_step": summary["optimizer_step"],
        "sampler_epoch": summary["sampler_epoch"],
        "sampler_cursor": summary["sampler_cursor"],
        "gradient_accumulation_steps": summary[
            "gradient_accumulation_steps"
        ],
        "epoch_plan_sha256": _require_sha256(
            epoch_plan_sha256, "epoch plan SHA-256"
        ),
        "architecture_semantic_sha256": _require_sha256(
            architecture_semantic_sha256,
            "architecture semantic SHA-256",
        ),
        "parent_checkpoint_sha256": _require_sha256(
            parent_checkpoint_sha256, "parent checkpoint SHA-256"
        ),
        "shared_cache_payload_sha256": (
            None
            if shared_cache is None
            else shared_cache["materialization"]["payload_sha256"]
        ),
    }


def save_generation_checkpoint(
    directory: str | os.PathLike[str],
    state: BC.BCTrainState,
    run_contract: Mapping[str, Any],
    *,
    generation: int,
    metadata: Mapping[str, Any],
):
    step = _host_int(state.step, "step")
    return F.save_generation_checkpoint(
        directory,
        state,
        run_contract,
        step=step,
        generation=generation,
        metadata=metadata,
    )


def load_generation_checkpoint(
    directory: str | os.PathLike[str],
    *,
    expected_contract_sha256: str,
):
    return F.load_generation_checkpoint(
        directory,
        expected_contract_sha256=expected_contract_sha256,
    )


def diagnostics_metrics(
    diagnostics: PilotTrainDiagnostics,
    config: PilotConfig,
) -> dict[str, float | int]:
    base = F.diagnostics_metrics(
        V2.TrainDiagnostics(
            loss=diagnostics.loss,
            gradient_norm=diagnostics.gradient_norm,
            clipped_gradient_norm=diagnostics.clipped_gradient_norm,
            learning_rate=diagnostics.learning_rate,
        ),
        config.objective,
    )
    coefficient = float(
        np.asarray(jax.device_get(diagnostics.paired_d4_coefficient))
    )
    if not math.isfinite(coefficient):
        raise FloatingPointError("dynamic D4 coefficient is non-finite")
    base["dynamic_d4_coefficient"] = coefficient
    base["build_decision_coefficient"] = (
        config.objective.build_decision_coefficient
    )
    base["build_positive_weight"] = config.objective.build_positive_weight
    observed_accumulation = int(
        np.asarray(
            jax.device_get(diagnostics.gradient_accumulation_steps)
        )
    )
    if observed_accumulation != config.gradient_accumulation_steps:
        raise PilotContractError("diagnostic accumulation count differs")
    base["microbatch_size"] = INITIAL_BATCH_SIZE
    base["gradient_accumulation_steps"] = observed_accumulation
    base["effective_batch_size"] = observed_accumulation
    base["gradient_reduction"] = "mean-of-sequential-b1-objectives"
    base["weighted_consistency"] = coefficient * float(
        np.asarray(jax.device_get(diagnostics.loss.consistency.total))
    )
    auxiliary = jax.device_get(diagnostics.region_auxiliary)
    auxiliary_total = float(np.asarray(auxiliary.total))
    base["loss_bc_v2_total"] = base["loss_total"]
    base["loss_region_auxiliary_total"] = auxiliary_total
    base["loss_total"] = base["loss_bc_v2_total"] + auxiliary_total
    for name in (
        "count_kl",
        "normalized_count_kl",
        "mean_cell_assignment_entropy",
        "normalized_mean_cell_assignment_entropy",
        "mean_pairwise_assignment_cosine",
    ):
        value = float(np.asarray(getattr(auxiliary, name)))
        if not math.isfinite(value):
            raise FloatingPointError(f"region auxiliary {name} is non-finite")
        base[f"region_aux_{name}"] = value
    base["region_load_balance_coefficient"] = (
        config.region_load_balance_coefficient
    )
    base["region_assignment_entropy_penalty_coefficient"] = (
        config.region_assignment_entropy_penalty_coefficient
    )
    base["region_pairwise_cosine_coefficient"] = (
        config.region_pairwise_cosine_coefficient
    )
    host_health = jax.device_get(diagnostics.architecture_health)
    for name, value in host_health.items():
        array = np.asarray(value)
        if array.shape != ():
            raise PilotContractError(f"health metric {name} is not scalar")
        if array.dtype.kind in "iu":
            base[name] = int(array)
        else:
            scalar = float(array)
            if not math.isfinite(scalar):
                raise FloatingPointError(f"health metric {name} is non-finite")
            base[name] = scalar
    return base


__all__ = [
    "ARCHITECTURES",
    "DEFAULT_BUILD_DECISION_COEFFICIENT",
    "DEFAULT_BUILD_POSITIVE_WEIGHT",
    "DEFAULT_PLAN_SAMPLES",
    "INITIAL_ACTIVE_DEPTH",
    "INITIAL_BATCH_SIZE",
    "ImmutableV2Parent",
    "PILOT_CONFIG_FORMAT",
    "PILOT_CONFIG_VERSION",
    "PATCH49_MODEL_CONFIG_SHA256",
    "PilotConfig",
    "PilotContractError",
    "PilotTrainDiagnostics",
    "RegionAuxiliaryLoss",
    "advance_sampler",
    "architecture_health_snapshot",
    "accumulated_architecture_health_snapshot",
    "architecture_identity",
    "batch_loss",
    "build_auxiliary_identity",
    "build_run_contract",
    "canonical_json",
    "checkpoint_metadata",
    "diagnostics_metrics",
    "dynamic_d4_coefficient",
    "file_sha256",
    "identity_sha256",
    "initialization_kind",
    "initialize_child_from_v2",
    "load_generation_checkpoint",
    "make_pilot_config",
    "parent_identity_from_checkpoint",
    "patch49_reset_semantic_manifest",
    "partial_initialization_ledger_from_v2",
    "region_auxiliary_loss",
    "save_generation_checkpoint",
    "shared_cache_identity",
    "state_transition_kind",
    "hard_region_component_metrics",
    "train_step",
    "validate_child_state",
]
