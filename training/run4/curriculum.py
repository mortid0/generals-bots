"""Run4's forward spawn-distance curriculum.

Only the general spawn-distance distribution changes between stages.  Every
other rule is copied from :class:`generals.core.env.GeneralsEnv`'s competition
preset and checked at construction time.  In particular, a curriculum stage
never weakens build-castle, fog, deathtouch, map-size, mountain, or turn-limit
semantics.

The final ``17..None`` stage is constructed directly from
``mode="competition"``.  It is therefore the exact graded distribution rather
than a bounded approximation such as ``17..28``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Sequence

from generals.core.env import GeneralsEnv
from training.run4.config import CurriculumStage, default_curriculum


CURRICULUM_STATE_FORMAT = "generals-bots.run4-spawn-curriculum"
CURRICULUM_STATE_VERSION = 1
EXACT_COMPETITION_STAGE = CurriculumStage(17, None)

# These are all constructor-derived values that affect initial-state or
# transition semantics. ``mode`` is deliberately not included: non-final
# stages cannot pass ``mode='competition'`` because that preset would overwrite
# the training-only spawn bounds.  The final stage does use the named mode.
COMPETITION_RULE_FIELDS = (
    "_fixed_dims",
    "min_grid_size",
    "max_grid_size",
    "pad_to",
    "truncation",
    "mountain_density_range",
    "num_castles_range",
    "castle_val_range",
    "perfect_info",
    "build_castles",
    "deathtouch_turn",
)
SPAWN_RULE_FIELDS = (
    "min_generals_distance",
    "max_generals_distance",
)


def _normalize_rule_value(value: Any) -> Any:
    if isinstance(value, tuple):
        return tuple(_normalize_rule_value(item) for item in value)
    if value is None or type(value) in (bool, int, float, str):
        return value
    # Environment fields currently contain only the values above.  Failing
    # closed here ensures a future ruleset addition is handled intentionally.
    raise TypeError(
        "competition rule fields must contain scalar or tuple values; "
        f"got {type(value).__name__}"
    )


def competition_rule_signature(env: GeneralsEnv) -> tuple[tuple[str, Any], ...]:
    """Return all non-spawn competition rules as process-stable metadata."""

    if not isinstance(env, GeneralsEnv):
        raise TypeError("env must be a GeneralsEnv")
    return tuple(
        (name, _normalize_rule_value(getattr(env, name)))
        for name in COMPETITION_RULE_FIELDS
    )


def spawn_rule_signature(env: GeneralsEnv) -> tuple[int, int | None]:
    """Return the environment's inclusive general-distance band."""

    if not isinstance(env, GeneralsEnv):
        raise TypeError("env must be a GeneralsEnv")
    return (env.min_generals_distance, env.max_generals_distance)


def validate_curriculum(stages: Sequence[CurriculumStage]) -> tuple[CurriculumStage, ...]:
    """Normalize and validate a monotone forward curriculum.

    Bands may overlap, as in the published curriculum, but both finite bounds
    must move forward.  The exact competition distribution is mandatory and
    may appear only as the final stage.
    """

    stages = tuple(stages)
    if not stages:
        raise ValueError("spawn curriculum must contain at least one stage")
    if not all(isinstance(stage, CurriculumStage) for stage in stages):
        raise TypeError("spawn curriculum entries must be CurriculumStage values")
    if stages[-1] != EXACT_COMPETITION_STAGE:
        raise ValueError("final spawn stage must be exact competition 17..null")
    if any(stage.max_distance is None for stage in stages[:-1]):
        raise ValueError("only the final spawn stage may have no upper bound")
    for previous, current in zip(stages, stages[1:], strict=False):
        if current.min_distance < previous.min_distance:
            raise ValueError("spawn-stage minimum distances must be nondecreasing")
        if (
            previous.max_distance is not None
            and current.max_distance is not None
            and current.max_distance < previous.max_distance
        ):
            raise ValueError("spawn-stage maximum distances must be nondecreasing")
    return stages


def make_stage_environment(
    stage: CurriculumStage,
    *,
    pool_size: int,
) -> GeneralsEnv:
    """Construct a fresh environment for one immutable Run4 stage.

    The public surface intentionally accepts only ``stage`` and ``pool_size``.
    Callers cannot accidentally change another competition rule.  A new object
    is returned for every call; callers must not mutate it after a JAX function
    has treated it as a static argument.
    """

    if not isinstance(stage, CurriculumStage):
        raise TypeError("stage must be a CurriculumStage")
    if type(pool_size) is not int or pool_size <= 0:
        raise ValueError("pool_size must be a positive integer")

    reference = GeneralsEnv(mode="competition", pool_size=pool_size)
    if stage == EXACT_COMPETITION_STAGE:
        env = reference
    else:
        # Copy every competition field explicitly.  Omitting a field here is a
        # test failure rather than a silent fallback to GeneralsEnv defaults.
        env = GeneralsEnv(
            grid_dims=None,
            min_grid_size=reference.min_grid_size,
            max_grid_size=reference.max_grid_size,
            pad_to=reference.pad_to,
            truncation=reference.truncation,
            mountain_density_range=reference.mountain_density_range,
            num_castles_range=reference.num_castles_range,
            min_generals_distance=stage.min_distance,
            max_generals_distance=stage.max_distance,
            pool_size=pool_size,
            castle_val_range=reference.castle_val_range,
            perfect_info=reference.perfect_info,
            build_castles=reference.build_castles,
            deathtouch_turn=reference.deathtouch_turn,
            mode=None,
        )

    expected_rules = competition_rule_signature(reference)
    actual_rules = competition_rule_signature(env)
    if actual_rules != expected_rules:
        raise RuntimeError(
            "Run4 stage changed a non-spawn competition rule: "
            f"got {actual_rules!r}, expected {expected_rules!r}"
        )
    if spawn_rule_signature(env) != (stage.min_distance, stage.max_distance):
        raise RuntimeError(
            "Run4 stage environment did not preserve its requested spawn band"
        )
    if stage == EXACT_COMPETITION_STAGE and env.mode != "competition":
        raise RuntimeError("the final Run4 stage must use competition mode")
    return env


@dataclass(frozen=True)
class SpawnCurriculumState:
    """Minimal exact-resume state for forward stage advancement."""

    stage_index: int = 0
    advancements: int = 0
    version: int = CURRICULUM_STATE_VERSION

    def __post_init__(self) -> None:
        for name in ("stage_index", "advancements", "version"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.version != CURRICULUM_STATE_VERSION:
            raise ValueError(
                "spawn curriculum version mismatch: "
                f"got {self.version}, expected {CURRICULUM_STATE_VERSION}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": CURRICULUM_STATE_FORMAT,
            "version": self.version,
            "stage_index": self.stage_index,
            "advancements": self.advancements,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "SpawnCurriculumState":
        if type(value) is not dict:
            raise TypeError("spawn curriculum state must be an object")
        expected = {"format", "version", "stage_index", "advancements"}
        if set(value) != expected:
            raise ValueError(
                "spawn curriculum state fields mismatch: "
                f"missing={sorted(expected - set(value))}, "
                f"extra={sorted(set(value) - expected)}"
            )
        if value["format"] != CURRICULUM_STATE_FORMAT:
            raise ValueError("spawn curriculum state format mismatch")
        return cls(
            stage_index=value["stage_index"],
            advancements=value["advancements"],
            version=value["version"],
        )


@dataclass(frozen=True)
class AdvancementResult:
    state: SpawnCurriculumState
    advanced: bool
    win_rate: float


def current_stage(
    state: SpawnCurriculumState,
    stages: Sequence[CurriculumStage] | None = None,
) -> CurriculumStage:
    """Return the checkpoint-bound current stage, failing on stale metadata."""

    if not isinstance(state, SpawnCurriculumState):
        raise TypeError("state must be a SpawnCurriculumState")
    stages = validate_curriculum(default_curriculum() if stages is None else stages)
    if state.stage_index >= len(stages):
        raise ValueError(
            f"stage_index {state.stage_index} is outside {len(stages)} stages"
        )
    return stages[state.stage_index]


def advance_after_evaluation(
    state: SpawnCurriculumState,
    *,
    wins: int,
    games: int,
    stages: Sequence[CurriculumStage] | None = None,
) -> AdvancementResult:
    """Advance once when raw evaluation wins meet the current threshold.

    Draws and losses are both non-wins, matching the published curriculum's
    raw win-fraction gate.  The final stage is absorbing.
    """

    if type(wins) is not int or type(games) is not int:
        raise TypeError("wins and games must be integers")
    if games <= 0 or not 0 <= wins <= games:
        raise ValueError("evaluation counts must satisfy 0 <= wins <= games")
    stages = validate_curriculum(default_curriculum() if stages is None else stages)
    stage = current_stage(state, stages)
    win_rate = wins / games
    should_advance = (
        state.stage_index + 1 < len(stages)
        and win_rate >= stage.advance_win_rate
    )
    next_state = (
        dataclasses.replace(
            state,
            stage_index=state.stage_index + 1,
            advancements=state.advancements + 1,
        )
        if should_advance
        else state
    )
    return AdvancementResult(
        state=next_state,
        advanced=should_advance,
        win_rate=win_rate,
    )
