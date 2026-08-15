"""Strict, dependency-free Run4 configuration.

The defaults encode the published AverageJoe recipe where it transfers cleanly
to this competition.  Competition-only differences (build actions, deathtouch,
and the hard turn-1200 draw) are handled by the Run4 environment and rollout
modules rather than by reward shaping.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


CONFIG_FORMAT = "generals-bots.run4-config"
LEGACY_CONFIG_VERSION = 1
CONFIG_VERSION = 2

# AverageJoe's published schedules advance once per 512 environments, two
# learner-owned seats, and 512 rollout steps.  Run4.1 keeps that sample clock
# even when a smaller physical batch is used on a single RTX 3090.
REFERENCE_BATCH_SAMPLES = 524_288
DEFAULT_EVAL_EVERY_SAMPLES = 50 * REFERENCE_BATCH_SAMPLES
DEFAULT_CHECKPOINT_EVERY_SAMPLES = 10 * REFERENCE_BATCH_SAMPLES


def _finite(name: str, value: float) -> None:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")


@dataclass(frozen=True)
class CurriculumStage:
    """One spawn-distance stage.

    ``max_distance=None`` is the exact competition distribution.  Other bands
    change only spawn distance; every game still uses competition castle,
    deathtouch, fog, map-size, and turn-cap rules.
    """

    min_distance: int
    max_distance: int | None
    advance_win_rate: float = 0.60

    def __post_init__(self) -> None:
        if type(self.min_distance) is not int or self.min_distance < 1:
            raise ValueError("curriculum min_distance must be a positive int")
        if self.max_distance is not None:
            if type(self.max_distance) is not int:
                raise TypeError("curriculum max_distance must be an int or null")
            if self.max_distance < self.min_distance:
                raise ValueError("curriculum max_distance must be >= min_distance")
        _finite("advance_win_rate", self.advance_win_rate)
        if not 0.0 < self.advance_win_rate <= 1.0:
            raise ValueError("advance_win_rate must be in (0, 1]")


def default_curriculum() -> tuple[CurriculumStage, ...]:
    """Published forward bands plus an exact-distribution final stage."""

    return (
        CurriculumStage(2, 6),
        CurriculumStage(4, 8),
        CurriculumStage(6, 13),
        CurriculumStage(11, 17),
        CurriculumStage(17, 28),
        CurriculumStage(17, None),
    )


@dataclass(frozen=True)
class Run4ModelConfig:
    board_size: int = 21
    history_size: int = 7
    temporal_window: int = 512
    patch_size: int = 3
    depth: int = 6
    embed_dim: int = 256
    num_heads: int = 8
    ff_factor: int = 3
    temporal_hidden: int = 512
    value_bins: int = 128
    value_min: float = -1.0
    value_max: float = 1.0
    use_bfloat16: bool = True

    def __post_init__(self) -> None:
        positive_ints = (
            "board_size",
            "history_size",
            "temporal_window",
            "patch_size",
            "depth",
            "embed_dim",
            "num_heads",
            "ff_factor",
            "temporal_hidden",
            "value_bins",
        )
        for name in positive_ints:
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"model {name} must be a positive int")
        if self.board_size % self.patch_size:
            raise ValueError("board_size must be divisible by patch_size")
        if self.embed_dim % self.num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        if self.value_bins < 2:
            raise ValueError("value_bins must be at least 2")
        _finite("value_min", self.value_min)
        _finite("value_max", self.value_max)
        if not self.value_min < self.value_max:
            raise ValueError("value_min must be less than value_max")
        if type(self.use_bfloat16) is not bool:
            raise TypeError("use_bfloat16 must be boolean")


@dataclass(frozen=True)
class Run4Config:
    """Run4 training configuration and exact-resume contract."""

    run_name: str = "run4-pilot"
    seed: int = 20260812
    model: Run4ModelConfig = field(default_factory=Run4ModelConfig)
    curriculum: tuple[CurriculumStage, ...] = field(default_factory=default_curriculum)

    num_envs: int = 128
    rollout_length: int = 512
    segment_length: int = 32
    minibatch_size: int = 1024
    num_epochs: int = 1
    pool_size: int = 16_384
    pool_refresh_updates: int = 20

    gamma: float = 1.0
    gae_lambda: float = 0.90
    clip_epsilon: float = 0.20
    value_coefficient: float = 0.50
    gradient_clip: float = 0.267
    advantage_top_fraction: float = 0.25
    ema_decay: float = 0.999
    hl_gauss_sigma: float = 0.04

    learning_rate_numerator: float = 0.50
    learning_rate_exponent: float = 1.10
    learning_rate_min: float = 5.0e-6
    learning_rate_max: float = 1.0e-4
    entropy_start: float = 0.05
    entropy_exponent: float = 0.20
    entropy_min: float = 0.001

    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1.0e-8

    reference_batch_samples: int = REFERENCE_BATCH_SAMPLES
    eval_every_samples: int = DEFAULT_EVAL_EVERY_SAMPLES
    eval_games: int = 512
    checkpoint_every_samples: int = DEFAULT_CHECKPOINT_EVERY_SAMPLES
    max_pool_generation_attempts: int = 4

    def __post_init__(self) -> None:
        if not isinstance(self.run_name, str) or not self.run_name.strip():
            raise ValueError("run_name must be a nonempty string")
        if type(self.seed) is not int or not 0 <= self.seed <= 0xFFFFFFFF:
            raise ValueError("seed must be a uint32 integer")
        if not isinstance(self.model, Run4ModelConfig):
            raise TypeError("model must be a Run4ModelConfig")
        if not isinstance(self.curriculum, tuple) or not self.curriculum:
            raise ValueError("curriculum must be a nonempty tuple")
        if not all(isinstance(stage, CurriculumStage) for stage in self.curriculum):
            raise TypeError("curriculum entries must be CurriculumStage values")
        if self.curriculum[-1] != CurriculumStage(17, None):
            raise ValueError("the final curriculum stage must be exact competition 17..null")

        positive_ints = (
            "num_envs",
            "rollout_length",
            "segment_length",
            "minibatch_size",
            "num_epochs",
            "pool_size",
            "pool_refresh_updates",
            "reference_batch_samples",
            "eval_every_samples",
            "eval_games",
            "checkpoint_every_samples",
            "max_pool_generation_attempts",
        )
        for name in positive_ints:
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive int")
        if self.num_envs > self.pool_size:
            raise ValueError("num_envs cannot exceed pool_size")
        if self.segment_length > self.rollout_length:
            raise ValueError("segment_length cannot exceed rollout_length")
        if self.pool_size < self.num_envs * self.segment_length:
            raise ValueError(
                "pool_size must cover one worst-case collector segment"
            )
        if self.eval_every_samples < self.actor_samples_per_update:
            raise ValueError(
                "eval_every_samples must cover at least one complete actor batch"
            )
        if self.checkpoint_every_samples < self.actor_samples_per_update:
            raise ValueError(
                "checkpoint_every_samples must cover at least one complete "
                "actor batch"
            )

        for name in (
            "gamma",
            "gae_lambda",
            "clip_epsilon",
            "value_coefficient",
            "gradient_clip",
            "advantage_top_fraction",
            "ema_decay",
            "hl_gauss_sigma",
            "learning_rate_numerator",
            "learning_rate_exponent",
            "learning_rate_min",
            "learning_rate_max",
            "entropy_start",
            "entropy_exponent",
            "entropy_min",
            "adam_beta1",
            "adam_beta2",
            "adam_epsilon",
        ):
            _finite(name, getattr(self, name))
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        if not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gae_lambda must be in [0, 1]")
        if self.clip_epsilon <= 0.0 or self.value_coefficient < 0.0:
            raise ValueError("clip_epsilon must be positive and value_coefficient nonnegative")
        if self.gradient_clip <= 0.0 or self.hl_gauss_sigma <= 0.0:
            raise ValueError("gradient_clip and hl_gauss_sigma must be positive")
        if not 0.0 < self.advantage_top_fraction <= 1.0:
            raise ValueError("advantage_top_fraction must be in (0, 1]")
        total_samples = 2 * self.num_envs * self.rollout_length
        selected = int(total_samples * self.advantage_top_fraction)
        if selected < self.minibatch_size:
            raise ValueError(
                "top-advantage selection must retain at least one minibatch"
            )
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError("ema_decay must be in [0, 1)")
        if not 0.0 < self.learning_rate_min <= self.learning_rate_max:
            raise ValueError("learning-rate bounds must satisfy 0 < min <= max")
        if self.entropy_min < 0.0 or self.entropy_start < self.entropy_min:
            raise ValueError("entropy coefficients must satisfy start >= min >= 0")
        if not 0.0 <= self.adam_beta1 < 1.0 or not 0.0 <= self.adam_beta2 < 1.0:
            raise ValueError("Adam betas must be in [0, 1)")
        if self.adam_epsilon <= 0.0:
            raise ValueError("adam_epsilon must be positive")

    def to_dict(self) -> dict[str, Any]:
        value = dataclasses.asdict(self)
        value["format"] = CONFIG_FORMAT
        value["version"] = CONFIG_VERSION
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Run4Config":
        if type(value) is not dict:
            raise TypeError("Run4 config must be an object")
        payload = dict(value)
        if payload.pop("format", None) != CONFIG_FORMAT:
            raise ValueError("Run4 config format mismatch")
        version = payload.pop("version", None)
        if version == LEGACY_CONFIG_VERSION:
            cls._migrate_v1_payload(payload)
        elif version != CONFIG_VERSION:
            raise ValueError("Run4 config version mismatch")
        expected = {item.name for item in dataclasses.fields(cls)}
        if set(payload) != expected:
            raise ValueError(
                "Run4 config fields mismatch: "
                f"missing={sorted(expected - set(payload))}, "
                f"extra={sorted(set(payload) - expected)}"
            )
        model = Run4ModelConfig(**payload.pop("model"))
        curriculum = tuple(CurriculumStage(**item) for item in payload.pop("curriculum"))
        return cls(model=model, curriculum=curriculum, **payload)

    @classmethod
    def _migrate_v1_payload(cls, payload: dict[str, Any]) -> None:
        """Migrate the update-clocked v1 envelope without changing its math.

        A v1 run used one schedule tick per physical actor batch.  Binding its
        reference batch to that immutable batch size makes the new sample
        clock exactly reproduce the old LR, entropy, EMA, evaluation, and
        checkpoint boundaries after resume.
        """

        expected_v1 = {
            item.name for item in dataclasses.fields(cls)
        } - {
            "reference_batch_samples",
            "eval_every_samples",
            "checkpoint_every_samples",
        } | {
            "eval_every_updates",
            "checkpoint_every_updates",
        }
        if set(payload) != expected_v1:
            raise ValueError(
                "Run4 config fields mismatch: "
                f"missing={sorted(expected_v1 - set(payload))}, "
                f"extra={sorted(set(payload) - expected_v1)}"
            )
        num_envs = payload.get("num_envs")
        rollout_length = payload.get("rollout_length")
        if type(num_envs) is not int or type(rollout_length) is not int:
            raise ValueError("legacy Run4 actor-batch fields must be integers")
        actor_samples = 2 * num_envs * rollout_length
        if actor_samples <= 0:
            raise ValueError("legacy Run4 actor batch must be positive")
        eval_updates = payload.pop("eval_every_updates")
        checkpoint_updates = payload.pop("checkpoint_every_updates")
        if type(eval_updates) is not int or type(checkpoint_updates) is not int:
            raise ValueError("legacy Run4 timing fields must be integers")
        payload["reference_batch_samples"] = actor_samples
        payload["eval_every_samples"] = eval_updates * actor_samples
        payload["checkpoint_every_samples"] = checkpoint_updates * actor_samples

    @property
    def actor_samples_per_update(self) -> int:
        """Self-play sample capacity of one complete PPO rollout.

        With both seats owned by the online policy this is also the exact
        learner-sample delta.  A heterogeneous league must persist the smaller
        ownership-masked count instead; this property remains its upper bound.
        """

        return 2 * self.num_envs * self.rollout_length

    @classmethod
    def load(cls, path: str | Path) -> "Run4Config":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def with_overrides(config: Run4Config, **overrides: Any) -> Run4Config:
    """Return a validated config with a small set of CLI overrides."""

    unknown = set(overrides) - {item.name for item in dataclasses.fields(config)}
    if unknown:
        raise ValueError(f"unknown Run4 overrides: {sorted(unknown)}")
    return dataclasses.replace(config, **overrides)


def pilot_config() -> Run4Config:
    """Return the bounded compile, correctness, and throughput pilot."""

    return Run4Config(
        model=Run4ModelConfig(
            depth=4,
            embed_dim=192,
            num_heads=6,
            temporal_hidden=256,
        ),
        num_envs=32,
        rollout_length=128,
        segment_length=16,
        minibatch_size=512,
        pool_size=1024,
        eval_games=128,
    )


def campaign_config() -> Run4Config:
    """Return the canonical Run4 campaign defaults."""

    return Run4Config()


def run41_campaign_config() -> Run4Config:
    """Return the single-RTX Run4.1 4.9M/B64/T512 campaign profile."""

    return Run4Config(
        run_name="run4.1-campaign",
        num_envs=64,
        rollout_length=512,
        segment_length=16,
        minibatch_size=1024,
        pool_size=4096,
        pool_refresh_updates=64,
        eval_every_samples=64 * 65_536,
        eval_games=256,
        checkpoint_every_samples=16 * 65_536,
    )


def scale_model_config() -> Run4ModelConfig:
    """Return the published-scale architecture target for runtime bakeoff."""

    return Run4ModelConfig(
        depth=7,
        embed_dim=448,
        num_heads=8,
        temporal_hidden=512,
    )
