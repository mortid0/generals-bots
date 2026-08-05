"""Stage 7 opening curriculum and potential-based reward shaping.

All functions in the simulator path operate on privileged ``GameState`` data
and are training-only.  The deployable actor contract is intentionally
unchanged.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jrandom

from generals.core import game
from generals.core.game import GameState


CURRICULUM_VERSION = 1


@dataclass(frozen=True)
class OpeningCurriculumConfig:
    """Checkpoint-bound static Stage 7 schedule and shaping parameters."""

    opening_horizon_min: int = 80
    opening_horizon_max: int = 100
    opening_probability_initial: float = 0.90
    opening_probability_final: float = 0.0
    opening_heavy_environment_steps: int = 20_000_000
    transition_environment_steps: int = 60_000_000
    pbrs_scale_initial: float = 1.0
    pbrs_scale_final: float = 0.10
    potential_alpha: float = 0.25
    time_half_life: float = 100.0
    contact_half_life: float = 12.0

    def __post_init__(self) -> None:
        for name in (
            "opening_horizon_min",
            "opening_horizon_max",
            "opening_heavy_environment_steps",
            "transition_environment_steps",
        ):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an integer")
        if not 80 <= self.opening_horizon_min <= self.opening_horizon_max <= 100:
            raise ValueError("opening horizons must be an inclusive subset of 80..100")
        if self.opening_heavy_environment_steps < 0:
            raise ValueError("opening_heavy_environment_steps must be nonnegative")
        if self.transition_environment_steps <= 0:
            raise ValueError("transition_environment_steps must be positive")

        probabilities = (
            "opening_probability_initial",
            "opening_probability_final",
        )
        for name in probabilities:
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise TypeError(f"{name} must be a finite number")
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.opening_probability_final > self.opening_probability_initial:
            raise ValueError("opening probability must not increase across the schedule")

        positive = (
            "pbrs_scale_initial",
            "pbrs_scale_final",
            "potential_alpha",
            "time_half_life",
            "contact_half_life",
        )
        for name in positive:
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise TypeError(f"{name} must be a finite number")
            if value <= 0.0:
                raise ValueError(f"{name} must be positive")
        if self.pbrs_scale_final > self.pbrs_scale_initial:
            raise ValueError("PBRS strength must not increase across the schedule")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "OpeningCurriculumConfig":
        if type(value) is not dict:
            raise TypeError("opening curriculum config must be an object")
        expected = {field.name for field in dataclasses.fields(cls)}
        actual = set(value)
        if actual != expected:
            raise ValueError(
                "opening curriculum config fields mismatch: "
                f"missing={sorted(expected - actual)}, "
                f"extra={sorted(actual - expected)}"
            )
        return cls(**value)


class CurriculumRuntime(NamedTuple):
    """Dynamic per-update values passed through the compiled collector."""

    opening_probability: jnp.ndarray
    pbrs_scale: jnp.ndarray
    gamma: jnp.ndarray


class ContactState(NamedTuple):
    ever_contact: jnp.ndarray
    contact_turn: jnp.ndarray


class EpisodeAssignment(NamedTuple):
    opening_episode: jnp.ndarray
    horizon: jnp.ndarray


def validate_runtime(runtime: CurriculumRuntime) -> CurriculumRuntime:
    """Normalize and fail closed on one dynamic collector schedule value."""
    if not isinstance(runtime, CurriculumRuntime):
        raise TypeError("runtime must be a CurriculumRuntime")

    normalized = {}
    for name in CurriculumRuntime._fields:
        value = jnp.asarray(getattr(runtime, name))
        if value.shape != ():
            raise ValueError(f"runtime {name} must be a scalar")
        if not jnp.issubdtype(value.dtype, jnp.floating):
            raise TypeError(f"runtime {name} must have a floating dtype")
        value = value.astype(jnp.float32)
        if not isinstance(value, jax.core.Tracer):
            concrete = float(value)
            if not math.isfinite(concrete):
                raise ValueError(f"runtime {name} must be finite")
            if name == "opening_probability" and not 0.0 <= concrete <= 1.0:
                raise ValueError("runtime opening_probability must be in [0, 1]")
            if name == "pbrs_scale" and concrete < 0.0:
                raise ValueError("runtime pbrs_scale must be nonnegative")
            if name == "gamma" and not 0.0 < concrete <= 1.0:
                raise ValueError("runtime gamma must be in (0, 1]")
        normalized[name] = value
    return CurriculumRuntime(**normalized)


def default_curriculum_state(
    config: OpeningCurriculumConfig | None = None,
) -> dict:
    """Return the canonical JSON-compatible checkpoint metadata."""
    if config is None:
        config = OpeningCurriculumConfig()
    if not isinstance(config, OpeningCurriculumConfig):
        raise TypeError("config must be an OpeningCurriculumConfig")
    return {
        "version": CURRICULUM_VERSION,
        "stage": 7,
        "enabled": True,
        "config": config.to_dict(),
    }


def config_from_curriculum_state(value) -> OpeningCurriculumConfig | None:
    """Validate checkpoint metadata; disabled earlier stages return ``None``."""
    if type(value) is not dict:
        raise TypeError("curriculum_state must be an object")
    enabled = value.get("enabled", False)
    if type(enabled) is not bool:
        raise TypeError("curriculum_state.enabled must be boolean")
    if not enabled:
        expected = {"version", "stage", "phase", "enabled"}
        actual = set(value)
        if actual != expected:
            raise ValueError(
                "disabled curriculum_state fields mismatch: "
                f"missing={sorted(expected - actual)}, "
                f"extra={sorted(actual - expected)}"
            )
        if (
            type(value["version"]) is not int
            or value["version"] != 1
            or type(value["stage"]) is not int
            or value["stage"] != 6
            or type(value["phase"]) is not int
            or value["phase"] != 0
        ):
            raise ValueError(
                "disabled curriculum_state must be canonical Stage 6 metadata"
            )
        return None
    stage = value.get("stage")
    if type(stage) is not int:
        raise TypeError("enabled curriculum_state.stage must be an integer")
    if stage == 7:
        expected = {"version", "stage", "enabled", "config"}
    elif stage == 8:
        expected = {
            "version",
            "stage",
            "enabled",
            "config",
            "build",
        }
        if type(value.get("build")) is not dict:
            raise TypeError(
                "Stage 8 build metadata must be an object"
            )
    elif stage == 9:
        expected = {
            "version",
            "stage",
            "enabled",
            "config",
            "build",
            "deathtouch",
        }
        if type(value.get("build")) is not dict:
            raise TypeError("Stage 9 build metadata must be an object")
        if type(value.get("deathtouch")) is not dict:
            raise TypeError(
                "Stage 9 deathtouch metadata must be an object"
            )
    else:
        raise ValueError(
            "enabled opening curriculum must have stage 7, 8, or 9"
        )
    actual = set(value)
    if actual != expected:
        raise ValueError(
            "enabled curriculum_state fields mismatch: "
            f"missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    if type(value["version"]) is not int or value["version"] != CURRICULUM_VERSION:
        raise ValueError(
            "curriculum version mismatch: "
            f"got {value['version']!r}, expected {CURRICULUM_VERSION}"
        )
    return OpeningCurriculumConfig.from_dict(value["config"])


def _runtime(opening_probability, pbrs_scale, gamma) -> CurriculumRuntime:
    return CurriculumRuntime(
        opening_probability=jnp.asarray(opening_probability, dtype=jnp.float32),
        pbrs_scale=jnp.asarray(pbrs_scale, dtype=jnp.float32),
        gamma=jnp.asarray(gamma, dtype=jnp.float32),
    )


def disabled_runtime(gamma: float) -> CurriculumRuntime:
    """Return a full-game, unshaped runtime compatible with Stage 6."""
    if type(gamma) not in (int, float) or not math.isfinite(gamma):
        raise TypeError("gamma must be a finite number")
    if not 0.0 < gamma <= 1.0:
        raise ValueError("gamma must be in (0, 1]")
    return _runtime(0.0, 0.0, gamma)


def runtime_for_environment_steps(
    config: OpeningCurriculumConfig | dict | None,
    environment_steps: int,
    gamma: float,
) -> CurriculumRuntime:
    """Resolve the smooth opening/PBRS schedule at an exact global counter."""
    if type(environment_steps) is not int or environment_steps < 0:
        raise ValueError("environment_steps must be a nonnegative integer")
    if isinstance(config, dict):
        config = config_from_curriculum_state(config)
    if config is None:
        return disabled_runtime(gamma)
    if not isinstance(config, OpeningCurriculumConfig):
        raise TypeError("config must be an OpeningCurriculumConfig or curriculum_state")
    disabled_runtime(gamma)  # shared validation

    elapsed = environment_steps - config.opening_heavy_environment_steps
    progress = min(max(elapsed / config.transition_environment_steps, 0.0), 1.0)
    smooth = progress * progress * (3.0 - 2.0 * progress)

    def interpolate(initial, final):
        return initial + (final - initial) * smooth

    return _runtime(
        interpolate(
            config.opening_probability_initial,
            config.opening_probability_final,
        ),
        interpolate(config.pbrs_scale_initial, config.pbrs_scale_final),
        gamma,
    )


def detect_contact(state: GameState) -> jnp.ndarray:
    """Whether either player currently observes any opponent-owned cell."""
    if not isinstance(state, GameState):
        raise TypeError("detect_contact requires a GameState")
    visible0 = game.get_visibility(state.ownership[0])
    visible1 = game.get_visibility(state.ownership[1])
    return jnp.any(visible0 & state.ownership[1]) | jnp.any(
        visible1 & state.ownership[0]
    )


def update_contact(
    ever_contact,
    contact_turn,
    state: GameState,
) -> ContactState:
    """Update the episode-monotone shared contact event and first turn."""
    ever_contact = jnp.asarray(ever_contact, dtype=jnp.bool_)
    contact_turn = jnp.asarray(contact_turn, dtype=jnp.int32)
    observed = detect_contact(state)
    first = (~ever_contact) & observed
    ever = ever_contact | observed
    turn = jnp.where(first, state.time.astype(jnp.int32), contact_turn)
    turn = jnp.where(ever, turn, jnp.int32(-1))
    return ContactState(ever_contact=ever, contact_turn=turn)


def active_mask(state: GameState) -> jnp.ndarray:
    rows = jnp.arange(state.passable.shape[0], dtype=jnp.int32)[:, None]
    cols = jnp.arange(state.passable.shape[1], dtype=jnp.int32)[None, :]
    return (rows < state.grid_dims[0]) & (cols < state.grid_dims[1])


def playable_cell_count(state: GameState) -> jnp.ndarray:
    """Count real passable cells, excluding both mountains and padding."""
    if not isinstance(state, GameState):
        raise TypeError("playable_cell_count requires a GameState")
    return jnp.sum(active_mask(state) & state.passable, dtype=jnp.int32)


def potential_weight(
    turn,
    ever_contact,
    contact_turn,
    config: OpeningCurriculumConfig,
) -> jnp.ndarray:
    """Continuous exponential time decay with faster post-contact decay."""
    if not isinstance(config, OpeningCurriculumConfig):
        raise TypeError("config must be an OpeningCurriculumConfig")
    turn = jnp.asarray(turn, dtype=jnp.float32)
    ever_contact = jnp.asarray(ever_contact, dtype=jnp.bool_)
    contact_turn = jnp.asarray(contact_turn, dtype=jnp.float32)
    base = jnp.exp2(-turn / jnp.float32(config.time_half_life))
    elapsed_contact = jnp.maximum(turn - contact_turn, jnp.float32(0.0))
    accelerated = jnp.exp2(
        -elapsed_contact / jnp.float32(config.contact_half_life)
    )
    return base * jnp.where(ever_contact, accelerated, jnp.float32(1.0))


def _normalized_land_difference(state: GameState) -> jnp.ndarray:
    active = active_mask(state)
    land0 = jnp.sum(state.ownership[0] & active, dtype=jnp.int32)
    land1 = jnp.sum(state.ownership[1] & active, dtype=jnp.int32)
    playable = jnp.maximum(playable_cell_count(state), jnp.int32(1))
    return (land0 - land1).astype(jnp.float32) / playable.astype(jnp.float32)


def land_potential(
    state: GameState,
    ever_contact,
    contact_turn,
    config: OpeningCurriculumConfig,
    *,
    scale=1.0,
) -> jnp.ndarray:
    """Return the exact antisymmetric ``[Phi_0, Phi_1]`` potential."""
    weight = potential_weight(state.time, ever_contact, contact_turn, config)
    phi0 = (
        jnp.asarray(scale, dtype=jnp.float32)
        * jnp.float32(config.potential_alpha)
        * weight
        * _normalized_land_difference(state)
    )
    return jnp.stack((phi0, -phi0)).astype(jnp.float32)


def pbrs_delta(
    current_potential,
    next_potential,
    gamma,
    *,
    boundary=False,
) -> jnp.ndarray:
    """Compute ``gamma*Phi(s')-Phi(s)``, zeroing episodic boundaries."""
    current = jnp.asarray(current_potential, dtype=jnp.float32)
    successor = jnp.asarray(next_potential, dtype=jnp.float32)
    if current.shape != successor.shape or current.shape[-1:] != (2,):
        raise ValueError("potentials must have identical shapes ending in seat axis 2")
    boundary = jnp.asarray(boundary, dtype=jnp.bool_)
    successor = jnp.where(boundary[..., None], jnp.zeros_like(successor), successor)
    return jnp.asarray(gamma, dtype=jnp.float32) * successor - current


def opening_score(state: GameState) -> jnp.ndarray:
    """Zero-sum land score used only at an opening curriculum boundary."""
    score0 = _normalized_land_difference(state)
    return jnp.stack((score0, -score0)).astype(jnp.float32)


def sample_episode(
    key,
    runtime: CurriculumRuntime,
    config: OpeningCurriculumConfig,
    full_horizon: int,
) -> EpisodeAssignment:
    """Sample an episode mode and an inclusive 80..100 opening horizon."""
    runtime = validate_runtime(runtime)
    if not isinstance(config, OpeningCurriculumConfig):
        raise TypeError("config must be an OpeningCurriculumConfig")
    if type(full_horizon) is not int or full_horizon <= 0:
        raise ValueError("full_horizon must be a positive integer")
    mode_key, horizon_key = jrandom.split(key)
    opening = jrandom.bernoulli(mode_key, runtime.opening_probability)
    opening_horizon = jrandom.randint(
        horizon_key,
        (),
        minval=config.opening_horizon_min,
        maxval=config.opening_horizon_max + 1,
        dtype=jnp.int32,
    )
    return EpisodeAssignment(
        opening_episode=opening,
        horizon=jnp.where(opening, opening_horizon, jnp.int32(full_horizon)),
    )
