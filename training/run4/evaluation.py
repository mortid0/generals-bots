"""Deterministic, paired-seat curriculum evaluation for Run4.

The curriculum gate deliberately mirrors the released AverageJoe evaluator:
the current online actor plays greedily against a random opponent that samples
uniformly from legal *move* actions, passes only when no move exists, and never
builds.
Each held-out map is played twice with the actor in opposite physical seats.

All actor and baseline decisions are functions of wire frames plus the shared
memory/history automata.  Engine state is used only to advance the game and to
read the terminal winner.  A turn-1200 truncation and a mutual deathtouch are
both draws.  Curriculum promotion uses the configured point estimate
``wins / all_games``; confidence bounds and draw-aware score are diagnostics,
not hidden extra gates.  Evaluation fixes D4 to the identity transform.  D4 is
training augmentation, and randomizing it here would add gate variance absent
from the released evaluator.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np

from generals.core import game
from generals.core.env import GeneralsEnv
from generals.core.game import GameState
from training import memory as M
from training import policy as P
from training import wire as W
from training.run4 import history as H
from training.run4 import network as N
from training.run4.config import CurriculumStage, Run4Config, Run4ModelConfig
from training.run4.curriculum import (
    SpawnCurriculumState,
    advance_after_evaluation,
    competition_rule_signature,
    current_stage,
    make_stage_environment,
    spawn_rule_signature,
)
from training.run4.pool import ValidatedPoolShard, generate_pool_shard


EVALUATION_FORMAT = "generals-bots.run4-curriculum-evaluation"
EVALUATION_VERSION = 1
EVALUATION_SEED_DOMAIN = b"generals-bots-run4-heldout-eval-v1\0"
BOOTSTRAP_SEED_DOMAIN = b"generals-bots-run4-paired-bootstrap-v1\0"
HARD_DRAW_TURN = 1200
NUM_PLAYERS = 2
OUTCOME_LOSS = -1
OUTCOME_DRAW = 0
OUTCOME_WIN = 1
DEFAULT_BOOTSTRAP_SAMPLES = 4096
EVALUATION_D4_SYMMETRY = 0

ModelApply = Callable[
    [object, H.Run4ActorInputs, Run4ModelConfig], N.Run4Outputs
]


@dataclass(frozen=True)
class PreparedCurriculumEvaluation:
    """A held-out map fixture that a host runner may cache across evaluations."""

    stage_index: int
    stage: CurriculumStage
    total_games: int
    board_count: int
    evaluation_index: int
    seed: int
    shard: ValidatedPoolShard

    def __post_init__(self) -> None:
        for name in ("stage_index", "total_games", "board_count", "evaluation_index", "seed"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.seed > 0xFFFFFFFF or self.stage_index > 0xFFFFFFFF or (
            self.evaluation_index > 0xFFFFFFFF
        ):
            raise ValueError("evaluation seed and indices must fit uint32")
        if not isinstance(self.stage, CurriculumStage):
            raise TypeError("stage must be a CurriculumStage")
        if not isinstance(self.shard, ValidatedPoolShard):
            raise TypeError("shard must be a ValidatedPoolShard")
        if self.total_games <= 0 or self.total_games != 2 * self.board_count:
            raise ValueError("total_games must equal two games per held-out board")
        metadata = self.shard.metadata
        if self.board_count > metadata.pool_size:
            raise ValueError("evaluation board count exceeds held-out shard size")
        expected_identity = (
            self.seed,
            self.stage_index,
            self.evaluation_index,
            self.stage.min_distance,
            self.stage.max_distance,
        )
        actual_identity = (
            metadata.seed,
            metadata.stage_index,
            metadata.refresh_index,
            metadata.min_distance,
            metadata.max_distance,
        )
        if actual_identity != expected_identity:
            raise ValueError("held-out shard metadata does not match evaluation identity")

    @property
    def initial_states(self) -> GameState:
        return jax.tree.map(lambda value: value[: self.board_count], self.shard.pool)


@dataclass(frozen=True)
class EvaluationReport:
    """JSON-friendly evidence from one paired-seat held-out evaluation."""

    stage_index: int
    min_distance: int
    max_distance: int | None
    seed: int
    evaluation_index: int
    board_count: int
    games: int
    wins: int
    draws: int
    losses: int
    win_rate: float
    decisive_win_rate: float | None
    score_rate: float
    paired_bootstrap_win_rate_lcb95: float
    wilson_win_rate_lcb95: float
    won_both: int
    lost_both: int
    split_decisive: int
    pairs_with_draw: int
    pool_sha256: str
    format: str = EVALUATION_FORMAT
    version: int = EVALUATION_VERSION

    def __post_init__(self) -> None:
        integer_fields = (
            "stage_index",
            "seed",
            "evaluation_index",
            "board_count",
            "games",
            "wins",
            "draws",
            "losses",
            "won_both",
            "lost_both",
            "split_decisive",
            "pairs_with_draw",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.seed > 0xFFFFFFFF or self.stage_index > 0xFFFFFFFF or (
            self.evaluation_index > 0xFFFFFFFF
        ):
            raise ValueError("evaluation seed and indices must fit uint32")
        if self.games <= 0 or self.games != 2 * self.board_count:
            raise ValueError("games must equal two games per held-out board")
        if self.wins + self.draws + self.losses != self.games:
            raise ValueError("wins, draws, and losses must sum to games")
        pair_categories = (
            self.won_both
            + self.lost_both
            + self.split_decisive
            + self.pairs_with_draw
        )
        if pair_categories != self.board_count:
            raise ValueError("paired outcome categories must cover every board once")
        if type(self.min_distance) is not int or self.min_distance <= 0:
            raise ValueError("min_distance must be a positive integer")
        if self.max_distance is not None and (
            type(self.max_distance) is not int
            or self.max_distance < self.min_distance
        ):
            raise ValueError("max_distance must be null or at least min_distance")

        expected_win_rate = self.wins / self.games
        expected_score_rate = (self.wins + 0.5 * self.draws) / self.games
        decisive_games = self.wins + self.losses
        expected_decisive = self.wins / decisive_games if decisive_games else None
        for name, actual, expected in (
            ("win_rate", self.win_rate, expected_win_rate),
            ("score_rate", self.score_rate, expected_score_rate),
        ):
            if not math.isfinite(actual) or not math.isclose(
                actual, expected, rel_tol=0.0, abs_tol=1.0e-12
            ):
                raise ValueError(f"{name} is inconsistent with W/D/L counts")
        if expected_decisive is None:
            if self.decisive_win_rate is not None:
                raise ValueError("decisive_win_rate must be null without decisive games")
        elif self.decisive_win_rate is None or not math.isclose(
            self.decisive_win_rate,
            expected_decisive,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError("decisive_win_rate is inconsistent with W/L counts")
        for name in (
            "paired_bootstrap_win_rate_lcb95",
            "wilson_win_rate_lcb95",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")
        if self.pool_sha256:
            if len(self.pool_sha256) != 64:
                raise ValueError("pool_sha256 must be empty or a SHA-256 hex string")
            try:
                bytes.fromhex(self.pool_sha256)
            except ValueError as exc:
                raise ValueError("pool_sha256 must be hexadecimal") from exc
        if self.format != EVALUATION_FORMAT or self.version != EVALUATION_VERSION:
            raise ValueError("evaluation report format/version mismatch")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class CurriculumDecision:
    """Explicit gate decision; only the point-estimate threshold promotes."""

    previous_stage_index: int
    next_stage_index: int
    threshold: float
    observed_win_rate: float
    required_games: int
    observed_games: int
    sufficient_games: bool
    threshold_met: bool
    final_stage: bool
    advanced: bool
    gate_basis: str = "wins/all_games_point_estimate"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class CurriculumEvaluation:
    report: EvaluationReport
    decision: CurriculumDecision
    next_state: SpawnCurriculumState

    def to_dict(self) -> dict[str, Any]:
        return {
            "report": self.report.to_dict(),
            "decision": self.decision.to_dict(),
            "next_state": self.next_state.to_dict(),
        }


class _GameResults(NamedTuple):
    outcomes: jnp.ndarray  # (boards, 2), columns are actor seat 0 then seat 1
    finished: jnp.ndarray  # (boards, 2)


def validate_eval_games(eval_games: int) -> tuple[int, int]:
    """Return ``(total_games, boards)`` and require complete seat pairs."""

    if type(eval_games) is not int or eval_games <= 0:
        raise ValueError("eval_games must be a positive integer")
    if eval_games % 2:
        raise ValueError(
            "eval_games is the total game count and must be even; "
            "each held-out board is played once from each seat"
        )
    return eval_games, eval_games // 2


def derive_evaluation_seed(
    run_seed: int,
    stage_index: int,
    evaluation_index: int = 0,
) -> int:
    """Derive a stable uint32 seed in a namespace separate from training pools."""

    for name, value in (
        ("run_seed", run_seed),
        ("stage_index", stage_index),
        ("evaluation_index", evaluation_index),
    ):
        if type(value) is not int or not 0 <= value <= 0xFFFFFFFF:
            raise ValueError(f"{name} must be a uint32 integer")
    digest = hashlib.sha256(EVALUATION_SEED_DOMAIN)
    digest.update(struct.pack("<III", run_seed, stage_index, evaluation_index))
    seed = int.from_bytes(digest.digest()[:4], "little")
    # A distinct root key makes accidental reuse of the training seed obvious
    # in metadata as well as domain-separated in intent.
    if seed == run_seed:
        seed ^= 0x80000000
    return seed


def _bootstrap_seed(seed: int) -> int:
    digest = hashlib.sha256(BOOTSTRAP_SEED_DOMAIN)
    digest.update(struct.pack("<I", seed))
    return int.from_bytes(digest.digest()[:8], "little")


def wilson_lower_bound(successes: int, trials: int, z: float = 1.959963984540054) -> float:
    """Two-sided 95% Wilson lower endpoint for wins vs all games."""

    if type(successes) is not int or type(trials) is not int:
        raise TypeError("successes and trials must be integers")
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("counts must satisfy 0 <= successes <= trials and trials > 0")
    if not math.isfinite(z) or z <= 0.0:
        raise ValueError("z must be finite and positive")
    estimate = successes / trials
    denominator = 1.0 + z * z / trials
    centre = estimate + z * z / (2.0 * trials)
    radius = z * math.sqrt(
        estimate * (1.0 - estimate) / trials
        + z * z / (4.0 * trials * trials)
    )
    return max(0.0, (centre - radius) / denominator)


def paired_bootstrap_lower_bound(
    outcomes: np.ndarray,
    *,
    seed: int,
    samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    alpha: float = 0.05,
) -> float:
    """Cluster-bootstrap maps, preserving the two seat results as one unit."""

    values = np.asarray(outcomes)
    if values.ndim != 2 or values.shape[1] != 2 or values.shape[0] == 0:
        raise ValueError("paired outcomes must have shape (boards, 2)")
    if not np.isin(values, (OUTCOME_LOSS, OUTCOME_DRAW, OUTCOME_WIN)).all():
        raise ValueError("paired outcomes may contain only -1, 0, or 1")
    if type(samples) is not int or samples <= 0:
        raise ValueError("bootstrap samples must be a positive integer")
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("bootstrap alpha must lie in (0, 1)")
    pair_win_rates = (values == OUTCOME_WIN).mean(axis=1, dtype=np.float64)
    generator = np.random.default_rng(_bootstrap_seed(seed))
    indices = generator.integers(
        0,
        pair_win_rates.size,
        size=(samples, pair_win_rates.size),
    )
    estimates = pair_win_rates[indices].mean(axis=1)
    return float(np.quantile(estimates, alpha, method="linear"))


def summarize_paired_outcomes(
    outcomes: np.ndarray,
    *,
    stage_index: int,
    stage: CurriculumStage,
    seed: int,
    evaluation_index: int = 0,
    pool_sha256: str = "",
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
) -> EvaluationReport:
    """Aggregate paired outcomes without losing draw or seat-pair evidence."""

    if type(stage_index) is not int or stage_index < 0:
        raise ValueError("stage_index must be a nonnegative integer")
    if not isinstance(stage, CurriculumStage):
        raise TypeError("stage must be a CurriculumStage")
    values = np.asarray(outcomes)
    if values.ndim != 2 or values.shape[1] != 2 or values.shape[0] == 0:
        raise ValueError("paired outcomes must have shape (boards, 2)")
    if not np.isin(values, (OUTCOME_LOSS, OUTCOME_DRAW, OUTCOME_WIN)).all():
        raise ValueError("paired outcomes may contain only -1, 0, or 1")

    wins = int(np.count_nonzero(values == OUTCOME_WIN))
    draws = int(np.count_nonzero(values == OUTCOME_DRAW))
    losses = int(np.count_nonzero(values == OUTCOME_LOSS))
    games = int(values.size)
    decisive = wins + losses
    win_rate = wins / games
    score_rate = (wins + 0.5 * draws) / games
    decisive_win_rate = wins / decisive if decisive else None
    pair_has_draw = np.any(values == OUTCOME_DRAW, axis=1)
    return EvaluationReport(
        stage_index=stage_index,
        min_distance=stage.min_distance,
        max_distance=stage.max_distance,
        seed=seed,
        evaluation_index=evaluation_index,
        board_count=int(values.shape[0]),
        games=games,
        wins=wins,
        draws=draws,
        losses=losses,
        win_rate=win_rate,
        decisive_win_rate=decisive_win_rate,
        score_rate=score_rate,
        paired_bootstrap_win_rate_lcb95=paired_bootstrap_lower_bound(
            values,
            seed=seed,
            samples=bootstrap_samples,
        ),
        wilson_win_rate_lcb95=wilson_lower_bound(wins, games),
        won_both=int(np.count_nonzero(np.all(values == OUTCOME_WIN, axis=1))),
        lost_both=int(np.count_nonzero(np.all(values == OUTCOME_LOSS, axis=1))),
        split_decisive=int(
            np.count_nonzero(
                ((values[:, 0] == OUTCOME_WIN) & (values[:, 1] == OUTCOME_LOSS))
                | ((values[:, 0] == OUTCOME_LOSS) & (values[:, 1] == OUTCOME_WIN))
            )
        ),
        pairs_with_draw=int(np.count_nonzero(pair_has_draw)),
        pool_sha256=pool_sha256,
    )


def decide_curriculum_advancement(
    report: EvaluationReport,
    config: Run4Config,
    state: SpawnCurriculumState,
) -> tuple[CurriculumDecision, SpawnCurriculumState]:
    """Apply the published point-estimate gate, never a confidence bound."""

    if not isinstance(report, EvaluationReport):
        raise TypeError("report must be an EvaluationReport")
    if not isinstance(config, Run4Config):
        raise TypeError("config must be a Run4Config")
    if not isinstance(state, SpawnCurriculumState):
        raise TypeError("state must be a SpawnCurriculumState")
    stage = current_stage(state, config.curriculum)
    if report.stage_index != state.stage_index or (
        report.min_distance,
        report.max_distance,
    ) != (stage.min_distance, stage.max_distance):
        raise ValueError("evaluation report does not describe the current stage")

    sufficient = report.games >= config.eval_games
    threshold_met = report.win_rate >= stage.advance_win_rate
    final_stage = state.stage_index + 1 >= len(config.curriculum)
    if sufficient:
        advancement = advance_after_evaluation(
            state,
            wins=report.wins,
            games=report.games,
            stages=config.curriculum,
        )
        next_state = advancement.state
    else:
        next_state = state
    advanced = next_state.stage_index != state.stage_index
    return (
        CurriculumDecision(
            previous_stage_index=state.stage_index,
            next_stage_index=next_state.stage_index,
            threshold=stage.advance_win_rate,
            observed_win_rate=report.win_rate,
            required_games=config.eval_games,
            observed_games=report.games,
            sufficient_games=sufficient,
            threshold_met=threshold_met,
            final_stage=final_stage,
            advanced=advanced,
        ),
        next_state,
    )


def prepare_curriculum_evaluation(
    config: Run4Config,
    state: SpawnCurriculumState,
    *,
    evaluation_index: int = 0,
    env: GeneralsEnv | None = None,
) -> PreparedCurriculumEvaluation:
    """Generate an independently validated held-out paired-map fixture.

    A long-running host may pass its stage-bound environment so successive
    fresh fixtures share the same static object and compiled transition code.
    ``generate_pool_shard`` validates every reused rule and spawn bound.
    """

    if not isinstance(config, Run4Config):
        raise TypeError("config must be a Run4Config")
    if not isinstance(state, SpawnCurriculumState):
        raise TypeError("state must be a SpawnCurriculumState")
    total_games, board_count = validate_eval_games(config.eval_games)
    stage = current_stage(state, config.curriculum)
    seed = derive_evaluation_seed(config.seed, state.stage_index, evaluation_index)
    # Pool generation balances all 16 competition dimensions.  Small tests or
    # pilots may request fewer than 32 games, so round the backing shard up and
    # consume only the requested number of paired boards.
    pool_size = max(16, 16 * math.ceil(board_count / 16))
    shard = generate_pool_shard(
        seed=seed,
        stage=stage,
        stage_index=state.stage_index,
        refresh_index=evaluation_index,
        pool_size=pool_size,
        max_attempts=config.max_pool_generation_attempts,
        env=env,
    )
    return PreparedCurriculumEvaluation(
        stage_index=state.stage_index,
        stage=stage,
        total_games=total_games,
        board_count=board_count,
        evaluation_index=evaluation_index,
        seed=seed,
        shard=shard,
    )


def _observe_both(states: GameState) -> W.WireFrame:
    def one_game(state):
        p0 = game.get_observation(state, 0)
        p1 = game.get_observation(state, 1)
        return jax.tree.map(lambda left, right: jnp.stack((left, right)), p0, p1)

    return W.encode_wire(jax.vmap(one_game)(states))


def _actor_inputs_both(
    frames: W.WireFrame,
    memories: M.MemoryState,
    histories: H.Run4HistoryState,
    grid_dims: jnp.ndarray,
    config: Run4ModelConfig,
) -> H.Run4ActorInputs:
    seats = jnp.arange(NUM_PLAYERS, dtype=jnp.int32)

    def one_game(game_frames, game_memories, game_histories, dims):
        player_dims = jnp.broadcast_to(dims[None, :], (NUM_PLAYERS, 2))
        return jax.vmap(
            lambda frame, memory, history, seat, one_dims: H.actor_inputs(
                frame,
                memory,
                history,
                seat,
                one_dims,
                config,
            )
        )(game_frames, game_memories, game_histories, seats, player_dims)

    return jax.vmap(one_game)(frames, memories, histories, grid_dims)


def _select_seats(tree, seats):
    rows = jnp.arange(seats.shape[0], dtype=jnp.int32)
    return jax.tree.map(lambda value: value[rows, seats], tree)


def _freeze_finished(old, updated, finished):
    def choose(old_value, updated_value):
        condition = finished.reshape(
            finished.shape + (1,) * (old_value.ndim - finished.ndim)
        )
        return jnp.where(condition, old_value, updated_value)

    return jax.tree.map(choose, old, updated)


def _random_move_only(inputs: H.Run4ActorInputs, key) -> jnp.ndarray:
    """Released-baseline semantics: uniform legal move, pass iff none."""

    legal = inputs.move_mask8.reshape(-1)
    count = jnp.sum(legal.astype(jnp.int32))
    safe = legal | ((count == 0) & (jnp.arange(legal.size) == 0))
    selected = jrandom.categorical(
        key,
        jnp.where(safe, jnp.float32(0.0), -jnp.inf),
    ).astype(jnp.int32)
    move = P.encode_action(
        P.TYPE_MOVE,
        selected,
        inputs.build_mask.shape[0],
        inputs.build_mask.shape[1],
    )
    passed = P.encode_action(
        P.TYPE_PASS,
        0,
        inputs.build_mask.shape[0],
        inputs.build_mask.shape[1],
    )
    return jnp.where(count > 0, move, passed)


def terminal_outcome(candidate_seat, winner, newly_finished) -> jnp.ndarray:
    """Classify terminal results; negative winners are draws."""

    candidate_seat = jnp.asarray(candidate_seat, dtype=jnp.int32)
    winner = jnp.asarray(winner, dtype=jnp.int32)
    newly_finished = jnp.asarray(newly_finished, dtype=jnp.bool_)
    outcome = jnp.where(
        winner == candidate_seat,
        jnp.int8(OUTCOME_WIN),
        jnp.where(winner >= 0, jnp.int8(OUTCOME_LOSS), jnp.int8(OUTCOME_DRAW)),
    )
    return jnp.where(newly_finished, outcome, jnp.int8(OUTCOME_DRAW))


def _validate_prepared_environment(prepared: PreparedCurriculumEvaluation) -> None:
    if not isinstance(prepared, PreparedCurriculumEvaluation):
        raise TypeError("prepared must be a PreparedCurriculumEvaluation")
    env = prepared.shard.env
    reference = make_stage_environment(
        prepared.stage,
        pool_size=prepared.shard.metadata.pool_size,
    )
    if competition_rule_signature(env) != competition_rule_signature(reference):
        raise ValueError("evaluation fixture changed a competition rule")
    if spawn_rule_signature(env) != (
        prepared.stage.min_distance,
        prepared.stage.max_distance,
    ):
        raise ValueError("evaluation fixture has the wrong spawn band")
    if env.truncation != HARD_DRAW_TURN:
        raise ValueError("Run4 curriculum evaluation requires the turn-1200 draw")


def make_paired_evaluator(
    env: GeneralsEnv,
    model_config: Run4ModelConfig,
    *,
    model_apply: ModelApply = N.actor_forward,
):
    """Build one JIT evaluator; cache this callable in the host runner."""

    if not isinstance(env, GeneralsEnv):
        raise TypeError("env must be a GeneralsEnv")
    if not isinstance(model_config, Run4ModelConfig):
        raise TypeError("model_config must be a Run4ModelConfig")
    if env.truncation != HARD_DRAW_TURN:
        raise ValueError("paired evaluator requires the exact turn-1200 cap")
    if not callable(model_apply):
        raise TypeError("model_apply must be callable")

    def evaluate(policy_params, initial_states: GameState, pool: GameState, key):
        # Interleaving makes columns after reshape correspond to candidate p0
        # and candidate p1 on the exact same physical board.
        states = jax.tree.map(
            lambda value: jnp.repeat(value, NUM_PLAYERS, axis=0),
            initial_states,
        )
        boards = initial_states.armies.shape[0]
        games = boards * NUM_PLAYERS
        candidate_seats = jnp.tile(
            jnp.arange(NUM_PLAYERS, dtype=jnp.int32),
            boards,
        )
        frames = _observe_both(states)
        memories = M.init_from_frame(frames)
        histories = H.init_from_frame(frames, model_config)
        rng_keys = jrandom.split(key, games)
        finished = jnp.zeros((games,), dtype=jnp.bool_)
        outcomes = jnp.zeros((games,), dtype=jnp.int8)

        def step(carry, _):
            (
                physical,
                wire_frames,
                memory,
                history,
                action_keys,
                was_finished,
                game_outcomes,
            ) = carry
            inputs = _actor_inputs_both(
                wire_frames,
                memory,
                history,
                physical.grid_dims,
                model_config,
            )
            candidate_inputs = _select_seats(inputs, candidate_seats)
            opponent_inputs = _select_seats(inputs, 1 - candidate_seats)

            def greedy(one_inputs):
                outputs = model_apply(policy_params, one_inputs, model_config)
                if not isinstance(outputs, N.Run4Outputs):
                    raise TypeError("Run4 evaluation model_apply must return Run4Outputs")
                distribution = P.make_dist(
                    outputs.actor,
                    one_inputs.move_mask8,
                    one_inputs.build_mask,
                )
                return P.greedy(distribution)

            candidate_actions = jax.vmap(greedy)(candidate_inputs)
            split_keys = jax.vmap(lambda one: jrandom.split(one, 2))(action_keys)
            next_keys = split_keys[:, 0]
            opponent_actions = jax.vmap(_random_move_only)(
                opponent_inputs,
                split_keys[:, 1],
            )
            candidate_is_p0 = candidate_seats[:, None] == 0
            actions = jnp.stack(
                (
                    jnp.where(candidate_is_p0, candidate_actions, opponent_actions),
                    jnp.where(candidate_is_p0, opponent_actions, candidate_actions),
                ),
                axis=1,
            )
            timesteps, _ = jax.vmap(
                lambda one_state, one_actions: env.step(
                    one_state,
                    one_actions,
                    pool,
                )
            )(physical, actions)
            done = timesteps.terminated | timesteps.truncated
            newly_finished = done & ~was_finished
            classified = terminal_outcome(
                candidate_seats,
                timesteps.info.winner,
                newly_finished,
            )
            game_outcomes = jnp.where(
                newly_finished,
                classified,
                game_outcomes,
            )
            now_finished = was_finished | done

            # last_state is the post-action state before GeneralsEnv's cheap
            # auto-reset.  Keep it, and freeze lanes that were already done.
            next_physical = _freeze_finished(
                physical,
                timesteps.last_state,
                was_finished,
            )
            observed = _observe_both(next_physical)
            next_memory = M.update(memory, observed)
            next_history = H.update(history, observed)
            # No decision follows a terminal frame, so keep terminal carries
            # frozen instead of aging fog during the remaining scan iterations.
            observed = _freeze_finished(wire_frames, observed, now_finished)
            next_memory = _freeze_finished(memory, next_memory, now_finished)
            next_history = _freeze_finished(history, next_history, now_finished)
            return (
                next_physical,
                observed,
                next_memory,
                next_history,
                next_keys,
                now_finished,
                game_outcomes,
            ), None

        final, _ = jax.lax.scan(
            step,
            (
                states,
                frames,
                memories,
                histories,
                rng_keys,
                finished,
                outcomes,
            ),
            xs=None,
            length=HARD_DRAW_TURN,
        )
        final_finished = final[-2].reshape(boards, NUM_PLAYERS)
        final_outcomes = final[-1].reshape(boards, NUM_PLAYERS)
        return _GameResults(final_outcomes, final_finished)

    return jax.jit(evaluate)


def run_prepared_evaluation(
    prepared: PreparedCurriculumEvaluation,
    policy_params,
    config: Run4Config,
    state: SpawnCurriculumState,
    *,
    evaluator=None,
    model_apply: ModelApply = N.actor_forward,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
) -> CurriculumEvaluation:
    """Run a cached fixture with the supplied policy and return its decision."""

    _validate_prepared_environment(prepared)
    if not isinstance(config, Run4Config):
        raise TypeError("config must be a Run4Config")
    if prepared.total_games != config.eval_games:
        raise ValueError("prepared evaluation game count no longer matches config")
    if prepared.stage_index != state.stage_index or prepared.stage != current_stage(
        state, config.curriculum
    ):
        raise ValueError("prepared evaluation no longer matches curriculum state")
    if evaluator is None:
        evaluator = make_paired_evaluator(
            prepared.shard.env,
            config.model,
            model_apply=model_apply,
        )
    results = evaluator(
        policy_params,
        prepared.initial_states,
        prepared.shard.pool,
        jrandom.PRNGKey(prepared.seed),
    )
    finished = np.asarray(jax.device_get(results.finished), dtype=bool)
    if finished.shape != (prepared.board_count, NUM_PLAYERS) or not finished.all():
        raise RuntimeError("evaluation did not finish every game by turn 1200")
    outcomes = np.asarray(jax.device_get(results.outcomes), dtype=np.int8)
    report = summarize_paired_outcomes(
        outcomes,
        stage_index=prepared.stage_index,
        stage=prepared.stage,
        seed=prepared.seed,
        evaluation_index=prepared.evaluation_index,
        pool_sha256=prepared.shard.metadata.pool_sha256,
        bootstrap_samples=bootstrap_samples,
    )
    decision, next_state = decide_curriculum_advancement(report, config, state)
    return CurriculumEvaluation(report, decision, next_state)


def evaluate_curriculum(
    config: Run4Config,
    state: SpawnCurriculumState,
    policy_params,
    *,
    evaluation_index: int = 0,
    model_apply: ModelApply = N.actor_forward,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
) -> CurriculumEvaluation:
    """Convenience wrapper; long-running hosts should cache the prepared fixture."""

    prepared = prepare_curriculum_evaluation(
        config,
        state,
        evaluation_index=evaluation_index,
    )
    return run_prepared_evaluation(
        prepared,
        policy_params,
        config,
        state,
        model_apply=model_apply,
        bootstrap_samples=bootstrap_samples,
    )


def make_cached_curriculum_evaluator(
    config: Run4Config,
    *,
    model_apply: ModelApply = N.actor_forward,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
):
    """Return a runner-compatible evaluator with one executable per stage.

    Held-out maps remain fresh and seed-bound at every boundary.  Only the
    immutable stage environment and 1200-step JIT are reused, avoiding a full
    recompilation at every periodic gate.
    """

    if not isinstance(config, Run4Config):
        raise TypeError("config must be a Run4Config")
    if not callable(model_apply):
        raise TypeError("model_apply must be callable")
    cache: dict[int, tuple[GeneralsEnv, Any]] = {}

    def evaluate(
        run_config: Run4Config,
        state: SpawnCurriculumState,
        policy_params,
        *,
        evaluation_index: int,
    ) -> CurriculumEvaluation:
        if run_config != config:
            raise ValueError("cached curriculum evaluator config changed")
        if not isinstance(state, SpawnCurriculumState):
            raise TypeError("state must be a SpawnCurriculumState")
        if state.stage_index not in cache:
            _, board_count = validate_eval_games(config.eval_games)
            pool_size = max(16, 16 * math.ceil(board_count / 16))
            stage = current_stage(state, config.curriculum)
            env = make_stage_environment(stage, pool_size=pool_size)
            cache[state.stage_index] = (
                env,
                make_paired_evaluator(
                    env,
                    config.model,
                    model_apply=model_apply,
                ),
            )
        env, evaluator = cache[state.stage_index]
        prepared = prepare_curriculum_evaluation(
            config,
            state,
            evaluation_index=evaluation_index,
            env=env,
        )
        return run_prepared_evaluation(
            prepared,
            policy_params,
            config,
            state,
            evaluator=evaluator,
            model_apply=model_apply,
            bootstrap_samples=bootstrap_samples,
        )

    return evaluate
