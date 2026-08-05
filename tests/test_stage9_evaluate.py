"""Stage 9 paired held-out evaluator contracts."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from generals.core import game
from generals.core.env import GeneralsEnv
from scripts import stage9_evaluate as E
from training import build_reservoir as BR
from training import deathtouch_reservoir as DR
from training import network as N
from training import policy as P
from training import tactical as T


ROOT = Path(__file__).parents[1]


def _core(
    score=0.1,
    *,
    winner=-1,
    is_done=False,
    land_margin=None,
    engagements=2,
    overrides=1,
):
    if land_margin is None:
        land_margin = score if not is_done else 0.0
    return {
        "score": score,
        "winner": winner,
        "is_done": is_done,
        "terminal_draw": bool(is_done and winner < 0),
        "truncated": not is_done,
        "turns_played": 151,
        "final_land_margin": land_margin,
        "resolver_engagements": engagements,
        "resolver_overrides": overrides,
        "resolver_override_rate": overrides / engagements if engagements else 0.0,
        "resolver_action_legal": True,
    }


def _result(
    score=0.1,
    *,
    seed=10,
    dimension=(18, 21),
    symmetry=0,
    seat=0,
    sha=None,
    start_turn=750,
    end_turn=900,
    **core_kwargs,
):
    if sha is None:
        sha = f"{seed:064x}"
    return {
        **_core(score, **core_kwargs),
        "case_id": f"{dimension[0]}x{dimension[1]}:{seed}",
        "continuation_sha256": sha,
        "seed": seed,
        "dimension": list(dimension),
        "symmetry": symmetry,
        "resolver_seat": seat,
        "continuation_turn": start_turn,
        "evaluation_end_turn": end_turn,
    }


def _paired_results(
    score,
    *,
    boards=8,
    dimension=(18, 21),
    symmetries=(0, 1),
    seats=(0, 1),
):
    return [
        _result(
            score,
            seed=10 + board,
            dimension=dimension,
            symmetry=symmetry,
            seat=seat,
        )
        for board in range(boards)
        for symmetry in symmetries
        for seat in seats
    ]


def _summary(results, *, boards=8, symmetries=(0, 1), margin=0.05):
    return E.summarize(
        results,
        expected_cases=tuple(
            ((18, 21), seed) for seed in range(10, 10 + boards)
        ),
        expected_symmetries=symmetries,
        expected_seats=(0, 1),
        improvement_margin=margin,
        min_independent_boards=boards,
    )


def _selection_record(
    *,
    dimension=(18, 21),
    requested=1,
    seed_start=50_000_000,
    max_attempts=8,
    attempted=None,
    selected=None,
    rejected=None,
    quota_filled=True,
    exhaustion_reason=None,
):
    if selected is None:
        selected = [seed_start]
    if attempted is None:
        attempted = list(selected)
    if rejected is None:
        rejected = []
    return {
        "dimension": list(dimension),
        "requested_qualifying_continuations": requested,
        "candidate_seed_start": seed_start,
        "max_attempts": max_attempts,
        "attempted_seeds": list(attempted),
        "selected_seeds": list(selected),
        "rejected_seeds": list(rejected),
        "quota_filled": quota_filled,
        "exhaustion_reason": exhaustion_reason,
    }


def test_draw_scoring_uses_is_done_and_never_land_margin():
    assert E._score_for_seat(
        winner=-1, is_done=True, land_margin=0.9, seat=0
    ) == 0.0
    assert E._score_for_seat(
        winner=-1, is_done=False, land_margin=0.9, seat=0
    ) == 0.9
    assert E._score_for_seat(
        winner=1, is_done=True, land_margin=0.9, seat=1
    ) == 1.0
    assert E._score_for_seat(
        winner=1, is_done=True, land_margin=0.9, seat=0
    ) == -1.0


def test_board_clustered_ci_and_substantial_improvement_gate():
    results = _paired_results(0.1)
    summary = _summary(results)

    assert summary["games"] == 32
    assert summary["independent_boards"] == 8
    assert summary["score_ci95"] == [0.1, 0.1, 0.1]
    assert summary["coverage_complete"] is True
    assert summary["continuation_pairing_exact"] is True
    assert summary["sample_sufficiency"]["sufficient"] is True
    assert summary["positive_lower_confidence_bound"] is True
    assert summary["substantial_improvement_demonstrated"] is True
    assert summary["resolver_actions_legal"] is True

    margin_failure = _summary(results, margin=0.1)
    negative = _summary(_paired_results(-0.1), margin=0.0)
    assert margin_failure["positive_lower_confidence_bound"] is True
    assert margin_failure["substantial_improvement_demonstrated"] is False
    assert negative["positive_lower_confidence_bound"] is False
    assert negative["substantial_improvement_demonstrated"] is False


def test_confidence_interval_clusters_all_seat_and_d4_repeats_by_board():
    results = _paired_results(0.0, boards=4)
    board_values = (1.0, 2.0, 3.0, 4.0)
    for board, value in enumerate(board_values):
        for result in results[board * 4 : board * 4 + 4]:
            result["score"] = value / 4.0
            result["final_land_margin"] = value / 4.0

    summary = E.summarize(
        results,
        expected_cases=tuple(
            ((18, 21), seed) for seed in (10, 11, 12, 13)
        ),
        expected_symmetries=(0, 1),
        expected_seats=(0, 1),
        improvement_margin=0.0,
        min_independent_boards=4,
    )
    standard_error = np.std([0.25, 0.5, 0.75, 1.0], ddof=1) / 2.0
    half_width = 3.182446305 * standard_error
    assert summary["score_ci95"][0] == pytest.approx(0.625)
    assert summary["score_ci95"][1] == pytest.approx(0.625 - half_width)
    assert summary["score_ci95"][2] == pytest.approx(0.625 + half_width)


def test_terminal_draws_are_counted_for_both_seat_assignments():
    results = [
        _result(
            0.0,
            symmetry=0,
            seat=seat,
            winner=-1,
            is_done=True,
            land_margin=0.8,
        )
        for seat in (0, 1)
    ]
    summary = E.summarize(
        results,
        expected_cases=(((18, 21), 10),),
        expected_symmetries=(0,),
        expected_seats=(0, 1),
        improvement_margin=0.0,
        min_independent_boards=1,
    )
    assert summary["outcomes"] == {
        "wins": 0,
        "draws": 2,
        "losses": 0,
        "truncated": 0,
    }
    assert summary["score_ci95"] == [0.0, 0.0, 0.0]


def test_missing_coverage_and_sample_shortfall_fail_closed():
    results = _paired_results(0.2, boards=2, symmetries=(0,))
    incomplete = E.summarize(
        results,
        expected_cases=(((18, 21), 10), ((18, 21), 11)),
        expected_symmetries=(0, 1),
        expected_seats=(0, 1),
        improvement_margin=0.05,
        min_independent_boards=3,
    )
    assert incomplete["coverage_complete"] is False
    assert len(incomplete["missing_pairings"]) == 4
    assert incomplete["sample_sufficiency"]["sufficient"] is False
    assert incomplete["substantial_improvement_demonstrated"] is False


def test_pairing_requires_one_context_hash_and_one_result_per_combination():
    results = _paired_results(0.1, boards=1)
    results[1]["continuation_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="different continuation"):
        _summary(results, boards=1)

    duplicate = _paired_results(0.1, boards=1)
    duplicate.append(dict(duplicate[0]))
    with pytest.raises(ValueError, match="duplicate pairing"):
        _summary(duplicate, boards=1)


def test_expected_case_manifest_is_dimension_specific_not_a_cartesian_product():
    expected_cases = (((18, 19), 10), ((19, 18), 12))
    results = [
        _result(0.2, seed=seed, dimension=dimension, seat=seat)
        for dimension, seed in expected_cases
        for seat in (0, 1)
    ]
    summary = E.summarize(
        results,
        expected_cases=expected_cases,
        expected_symmetries=(0,),
        expected_seats=(0, 1),
        min_independent_boards=2,
    )
    assert summary["games"] == 4
    assert summary["independent_boards"] == 2
    assert summary["coverage_complete"] is True

    unexpected = results[:2] + [
        _result(0.2, seed=12, dimension=(18, 19), seat=seat)
        for seat in (0, 1)
    ]
    with pytest.raises(ValueError, match="unexpected pairing"):
        E.summarize(
            unexpected,
            expected_cases=expected_cases,
            expected_symmetries=(0,),
            expected_seats=(0, 1),
            min_independent_boards=2,
        )


@pytest.mark.parametrize(
    ("mutate", "message", "training_seed"),
    [
        (lambda value: value.pop("selected_seeds"), "fields mismatch", 99),
        (
            lambda value: value.update(
                attempted_seeds=[11], selected_seeds=[11]
            ),
            "consecutive candidates",
            99,
        ),
        (
            lambda value: value.update(
                attempted_seeds=[10, 11, 12], selected_seeds=[10]
            ),
            "attempt bound",
            99,
        ),
        (
            lambda value: value.update(quota_filled=False),
            "quota_filled",
            99,
        ),
        (
            lambda value: None,
            "training seed",
            10,
        ),
    ],
)
def test_seed_selection_schema_and_reconciliation_fail_closed(
    mutate, message, training_seed
):
    record = _selection_record(seed_start=10, max_attempts=2)
    mutate(record)
    with pytest.raises(ValueError, match=message):
        E.validate_seed_selection(
            [record],
            expected_dimensions=((18, 21),),
            requested_seed_count=1,
            seed_start=10,
            max_seed_attempts=2,
            training_seed=training_seed,
            start_turn=750,
        )


@pytest.mark.parametrize(
    ("mutate", "error", "message"),
    [
        (lambda value: value.pop("score"), ValueError, "fields mismatch"),
        (lambda value: value.update(extra=1), ValueError, "fields mismatch"),
        (
            lambda value: value.update(score=float("nan")),
            ValueError,
            "must be finite",
        ),
        (
            lambda value: value.update(
                is_done=True,
                truncated=False,
                terminal_draw=True,
                winner=-1,
                score=0.5,
            ),
            ValueError,
            "score contract",
        ),
        (
            lambda value: value.update(resolver_action_legal=False),
            ValueError,
            "exact-legal",
        ),
        (
            lambda value: value.update(
                resolver_engagements=1,
                resolver_overrides=2,
                resolver_override_rate=2.0,
            ),
            ValueError,
            "resolver counts",
        ),
    ],
)
def test_result_schema_and_semantics_fail_closed(mutate, error, message):
    result = _result()
    mutate(result)
    with pytest.raises(error, match=message):
        E.summarize(
            [result, _result(seat=1)],
            expected_cases=(((18, 21), 10),),
            expected_symmetries=(0,),
            expected_seats=(0, 1),
            min_independent_boards=1,
        )


def test_evaluate_reuses_one_continuation_for_all_d4_and_seat_pairs(monkeypatch):
    generated = []
    continuations = []
    played = []

    class FakeEnv:
        def __init__(self, **kwargs):
            assert kwargs == {"mode": "competition", "pool_size": 16}

        def _make_single_state_fixed(self, key, height, width):
            return ("initial", height, width, key)

    def fake_generate(env, initial, params, *, start_turn):
        assert isinstance(env, FakeEnv)
        assert params == "actor"
        generated.append(initial[3])
        if initial[3] == 2:
            raise E.ContinuationUnavailable(417, "terminated early")
        continuation = E.Continuation(
            state=initial,
            frames=(object(), object()),
            memories=(object(), object()),
            turn=start_turn,
            sha256=f"{initial[3]:064x}",
        )
        continuations.append(continuation)
        return continuation

    def fake_play(
        env,
        continuation,
        params,
        *,
        resolver_seat,
        symmetry,
        end_turn,
    ):
        assert isinstance(env, FakeEnv)
        assert params == "actor"
        played.append((id(continuation), resolver_seat, symmetry, end_turn))
        return _core(0.1)

    monkeypatch.setattr(E, "GeneralsEnv", FakeEnv)
    monkeypatch.setattr(E, "generate_continuation", fake_generate)
    monkeypatch.setattr(E, "play_continuation", fake_play)
    monkeypatch.setattr(E.R, "COMPETITION_DIMENSIONS", ((18, 19),))
    monkeypatch.setattr(E.jrandom, "PRNGKey", lambda seed: seed)
    monkeypatch.setattr(E.jrandom, "fold_in", lambda seed, _dimension: seed)
    bundle = SimpleNamespace(
        run_provenance=SimpleNamespace(initial_seed=3),
        learner_state=SimpleNamespace(actor_params="actor"),
    )

    batch = E.evaluate(
        bundle,
        seed_start=2,
        requested_seed_count=2,
        max_seed_attempts=4,
        symmetries=(0, 7),
        start_turn=750,
        end_turn=900,
    )
    assert generated == [2, 4, 5]
    assert len(batch.results) == len(played) == 8
    assert batch.seed_selection == [
        _selection_record(
            dimension=(18, 19),
            requested=2,
            seed_start=2,
            max_attempts=4,
            attempted=[2, 4, 5],
            selected=[4, 5],
            rejected=[
                {
                    "seed": 2,
                    "reason": E.REJECTION_TERMINATED_EARLY,
                    "reached_turn": 417,
                },
                {
                    "seed": 3,
                    "reason": E.REJECTION_TRAINING_SEED,
                    "reached_turn": None,
                },
            ],
        )
    ]
    audit = E.validate_seed_selection(
        batch.seed_selection,
        expected_dimensions=((18, 19),),
        requested_seed_count=2,
        seed_start=2,
        max_seed_attempts=4,
        training_seed=3,
        start_turn=750,
    )
    assert audit["expected_cases"] == (
        ((18, 19), 4),
        ((18, 19), 5),
    )
    assert audit["all_dimension_quotas_complete"] is True
    for case_index in range(2):
        case_plays = played[case_index * 4 : case_index * 4 + 4]
        assert {item[0] for item in case_plays} == {
            id(continuations[case_index])
        }
        assert {(item[1], item[2]) for item in case_plays} == {
            (seat, symmetry) for seat in (0, 1) for symmetry in (0, 7)
        }
        case_results = batch.results[case_index * 4 : case_index * 4 + 4]
        assert {result["continuation_sha256"] for result in case_results} == {
            continuations[case_index].sha256
        }


def test_each_ordered_dimension_scans_independently_and_reproducibly(monkeypatch):
    class FakeEnv:
        def __init__(self, **_kwargs):
            pass

        def _make_single_state_fixed(self, seed, height, width):
            return (height, width, seed)

    failures = {(18, 19): {10}, (19, 18): {10, 11}}

    def fake_generate(_env, initial, _params, *, start_turn):
        height, width, seed = initial
        if seed in failures[(height, width)]:
            raise E.ContinuationUnavailable(500 + seed, "terminated early")
        return E.Continuation(
            state=initial,
            frames=(object(), object()),
            memories=(object(), object()),
            turn=start_turn,
            sha256=f"{height * 1_000_000 + width * 10_000 + seed:064x}",
        )

    monkeypatch.setattr(E, "GeneralsEnv", FakeEnv)
    monkeypatch.setattr(E, "generate_continuation", fake_generate)
    monkeypatch.setattr(E, "play_continuation", lambda *_args, **_kwargs: _core())
    monkeypatch.setattr(E.R, "COMPETITION_DIMENSIONS", ((18, 19), (19, 18)))
    monkeypatch.setattr(E.jrandom, "PRNGKey", lambda seed: seed)
    monkeypatch.setattr(E.jrandom, "fold_in", lambda seed, _dimension: seed)
    bundle = SimpleNamespace(
        run_provenance=SimpleNamespace(initial_seed=1),
        learner_state=SimpleNamespace(actor_params="actor"),
    )
    kwargs = dict(
        seed_start=10,
        requested_seed_count=2,
        max_seed_attempts=5,
        symmetries=(0,),
    )
    batch = E.evaluate(bundle, **kwargs)
    repeated = E.evaluate(bundle, **kwargs)
    assert batch == repeated
    assert [record["selected_seeds"] for record in batch.seed_selection] == [
        [11, 12],
        [12, 13],
    ]
    audit = E.validate_seed_selection(
        batch.seed_selection,
        expected_dimensions=((18, 19), (19, 18)),
        requested_seed_count=2,
        seed_start=10,
        max_seed_attempts=5,
        training_seed=1,
        start_turn=750,
    )
    assert audit["expected_cases"] == (
        ((18, 19), 11),
        ((18, 19), 12),
        ((19, 18), 12),
        ((19, 18), 13),
    )


def test_bounded_exhaustion_is_audited_and_fails_sample_gate(monkeypatch):
    class FakeEnv:
        def __init__(self, **_kwargs):
            pass

        def _make_single_state_fixed(self, seed, *_dimension):
            return seed

    attempts = []

    def unavailable(_env, seed, _params, **_kwargs):
        attempts.append(seed)
        raise E.ContinuationUnavailable(417, "terminated early")

    monkeypatch.setattr(E, "GeneralsEnv", FakeEnv)
    monkeypatch.setattr(E, "generate_continuation", unavailable)
    monkeypatch.setattr(E.R, "COMPETITION_DIMENSIONS", ((18, 21),))
    monkeypatch.setattr(E.jrandom, "PRNGKey", lambda seed: seed)
    monkeypatch.setattr(E.jrandom, "fold_in", lambda seed, _dimension: seed)
    bundle = SimpleNamespace(
        run_provenance=SimpleNamespace(initial_seed=1),
        learner_state=SimpleNamespace(actor_params="actor"),
    )
    batch = E.evaluate(
        bundle,
        seed_start=2,
        requested_seed_count=3,
        max_seed_attempts=2,
        symmetries=(0,),
    )
    assert attempts == [2, 3]
    assert batch.results == []
    assert batch.seed_selection[0]["quota_filled"] is False
    assert batch.seed_selection[0]["exhaustion_reason"] == "attempt_limit"
    audit = E.validate_seed_selection(
        batch.seed_selection,
        expected_dimensions=((18, 21),),
        requested_seed_count=3,
        seed_start=2,
        max_seed_attempts=2,
        training_seed=1,
        start_turn=750,
    )
    summary = E.summarize(
        batch.results,
        expected_cases=audit["expected_cases"],
        expected_symmetries=(0,),
        min_independent_boards=1,
        selection_quota_complete=audit["all_dimension_quotas_complete"],
    )
    assert summary["selection_quota_complete"] is False
    assert summary["substantial_improvement_demonstrated"] is False


def test_non_early_termination_failure_is_not_resampled(monkeypatch):
    class FakeEnv:
        def __init__(self, **_kwargs):
            pass

        def _make_single_state_fixed(self, seed, *_dimension):
            return seed

    calls = []

    def broken(_env, seed, _params, **_kwargs):
        calls.append(seed)
        raise RuntimeError("checkpoint actor failed")

    monkeypatch.setattr(E, "GeneralsEnv", FakeEnv)
    monkeypatch.setattr(E, "generate_continuation", broken)
    monkeypatch.setattr(E.R, "COMPETITION_DIMENSIONS", ((18, 21),))
    monkeypatch.setattr(E.jrandom, "PRNGKey", lambda seed: seed)
    monkeypatch.setattr(E.jrandom, "fold_in", lambda seed, _dimension: seed)
    bundle = SimpleNamespace(
        run_provenance=SimpleNamespace(initial_seed=1),
        learner_state=SimpleNamespace(actor_params="actor"),
    )
    with pytest.raises(RuntimeError, match="checkpoint actor failed"):
        E.evaluate(
            bundle,
            seed_start=2,
            requested_seed_count=1,
            max_seed_attempts=8,
            symmetries=(0,),
        )
    assert calls == [2]


def test_training_seed_at_uint32_limit_is_skipped_without_attempt(monkeypatch):
    class FakeEnv:
        def __init__(self, **_kwargs):
            pass

        def _make_single_state_fixed(self, *_args):
            raise AssertionError("training seed must not construct a board")

    monkeypatch.setattr(E, "GeneralsEnv", FakeEnv)
    monkeypatch.setattr(E.R, "COMPETITION_DIMENSIONS", ((18, 21),))
    bundle = SimpleNamespace(
        run_provenance=SimpleNamespace(initial_seed=0xFFFFFFFF),
        learner_state=SimpleNamespace(actor_params="actor"),
    )
    batch = E.evaluate(
        bundle,
        seed_start=0xFFFFFFFF,
        requested_seed_count=1,
        max_seed_attempts=1,
        symmetries=(0,),
    )
    record = batch.seed_selection[0]
    assert record["attempted_seeds"] == []
    assert record["selected_seeds"] == []
    assert record["rejected_seeds"] == [
        {
            "seed": 0xFFFFFFFF,
            "reason": E.REJECTION_TRAINING_SEED,
            "reached_turn": None,
        }
    ]
    assert record["exhaustion_reason"] == "uint32_exhausted"
    audit = E.validate_seed_selection(
        batch.seed_selection,
        expected_dimensions=((18, 21),),
        requested_seed_count=1,
        seed_start=0xFFFFFFFF,
        max_seed_attempts=1,
        training_seed=0xFFFFFFFF,
        start_turn=750,
    )
    assert audit["all_dimension_quotas_complete"] is False


def test_quiet_real_continuation_uses_current_tactical_api_and_stays_legal(
    monkeypatch,
):
    grid = jnp.zeros((4, 4), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[3, 3].set(2)
    state = game.create_initial_state(grid)._replace(time=jnp.int32(800))
    env = GeneralsEnv(
        grid_dims=(4, 4),
        pool_size=1,
        truncation=1200,
        build_castles=True,
        deathtouch_turn=800,
    )
    frames = []
    memories = []
    for seat in (0, 1):
        frame, memory = E._observe(env, state, seat, None)
        frames.append(frame)
        memories.append(memory)
    continuation = E.Continuation(
        state=state,
        frames=(frames[0], frames[1]),
        memories=(memories[0], memories[1]),
        turn=800,
        sha256=E._context_sha256(state, tuple(frames), tuple(memories)),
    )
    passed = jnp.asarray([P.ENGINE_KIND_PASS, 0, 0, 0, 0], jnp.int32)
    monkeypatch.setattr(E, "_ACTOR_ACTION", lambda *_args: passed)

    result = E.play_continuation(
        env,
        continuation,
        actor_params=None,
        resolver_seat=0,
        symmetry=0,
        end_turn=800,
    )
    assert result["turns_played"] == 1
    assert result["is_done"] is False
    assert result["score"] == 0.0
    assert result["resolver_action_legal"] is True
    assert result["resolver_engagements"] == 0


def test_competition_continuation_engages_resolver_with_real_fog_and_actor(
    monkeypatch,
):
    env = GeneralsEnv(mode="competition", pool_size=1)
    state = env._make_single_state_fixed(
        jrandom.PRNGKey(1_234), 18, 21
    )
    enemy_row, enemy_col = map(
        int, np.asarray(state.general_positions[1])
    )
    height, width = map(int, np.asarray(state.grid_dims))
    source_candidates = tuple(
        site
        for site in (
            (enemy_row - 1, enemy_col),
            (enemy_row + 1, enemy_col),
            (enemy_row, enemy_col - 1),
            (enemy_row, enemy_col + 1),
        )
        if 0 <= site[0] < height
        and 0 <= site[1] < width
        and bool(state.passable[site])
        and bool(state.ownership_neutral[site])
    )
    assert source_candidates
    source = source_candidates[0]

    ownership = state.ownership.at[:, source[0], source[1]].set(False)
    ownership = ownership.at[0, source[0], source[1]].set(True)
    state = state._replace(
        armies=state.armies.at[source].set(9),
        ownership=ownership,
        ownership_neutral=state.ownership_neutral.at[source].set(False),
        time=jnp.int32(800),
    )

    frames = []
    memories = []
    for seat in (0, 1):
        frame, memory = E._observe(env, state, seat, None)
        frames.append(frame)
        memories.append(memory)
    known = E._known_mask(frames[0], state)
    active = E._active_mask(state)
    target = (enemy_row, enemy_col)
    assert bool(known[source])
    assert bool(known[target])
    assert bool(memories[0].enemy_general[target])
    assert bool(jnp.any(active & ~known))

    continuation = E.Continuation(
        state=state,
        frames=(frames[0], frames[1]),
        memories=(memories[0], memories[1]),
        turn=800,
        sha256=E._context_sha256(state, tuple(frames), tuple(memories)),
    )
    resolver_calls = []
    resolve = T.resolve_tactical_action

    def recording_resolve(*args, **kwargs):
        decision = resolve(*args, **kwargs)
        resolver_calls.append((kwargs, decision))
        return decision

    monkeypatch.setattr(E.T, "resolve_tactical_action", recording_resolve)
    result = E.play_continuation(
        env,
        continuation,
        actor_params=N.init_actor(jrandom.PRNGKey(17)),
        resolver_seat=0,
        symmetry=0,
        end_turn=800,
    )

    assert result["turns_played"] == 1
    assert result["resolver_engagements"] == 1
    assert result["resolver_action_legal"] is True
    assert len(resolver_calls) == 1
    resolver_kwargs, decision = resolver_calls[0]
    np.testing.assert_array_equal(resolver_kwargs["known_mask"], known)
    assert bool(resolver_kwargs["enemy_general_known"])
    assert bool(decision.engaged)
    assert bool(T.is_action_legal(state, 0, decision.action))


def test_direct_script_help_imports_from_repository_root():
    environment = os.environ.copy()
    environment["JAX_PLATFORMS"] = "cpu"
    completed = subprocess.run(
        [sys.executable, "scripts/stage9_evaluate.py", "--help"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "improvement-margin" in completed.stdout
    assert "max-seed-attempts" in completed.stdout


def test_quick_cli_is_explicitly_gate_ineligible(monkeypatch, tmp_path, capsys):
    checkpoint = tmp_path / "stage9.checkpoint"
    checkpoint.write_bytes(b"checkpoint")
    bundle = SimpleNamespace(
        run_provenance=SimpleNamespace(initial_seed=1),
        learner_state=SimpleNamespace(actor_params="actor"),
        curriculum_state=DR.default_stage9_curriculum_state(),
        deathtouch_reservoir=object(),
    )
    monkeypatch.setattr(E.K, "load_checkpoint", lambda path: bundle)
    monkeypatch.setattr(E.R, "COMPETITION_DIMENSIONS", ((18, 21),))

    def fake_evaluate(
        bundle_arg,
        *,
        seed_start,
        requested_seed_count,
        max_seed_attempts,
        symmetries,
        start_turn,
        end_turn,
    ):
        assert bundle_arg is bundle
        assert seed_start == 50_000_000
        assert requested_seed_count == 1
        assert max_seed_attempts == 8
        assert symmetries == (0,)
        return E.EvaluationBatch(
            [
                _result(
                    0.1,
                    seed=seed_start,
                    symmetry=0,
                    seat=seat,
                    start_turn=start_turn,
                    end_turn=end_turn,
                )
                for seat in (0, 1)
            ],
            [_selection_record()],
        )

    monkeypatch.setattr(E, "evaluate", fake_evaluate)
    code = E.main(
        [
            str(checkpoint),
            "--quick",
            "--min-independent-boards",
            "1",
            "--require-exit-gate",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert code == 1
    assert report["evaluation_profile"] == "quick"
    assert report["exit_gate_eligible"] is False
    assert report["summary"]["substantial_improvement_demonstrated"] is True
    assert report["seed_scan"]["all_dimension_quotas_complete"] is True
    assert report["seed_scan"]["ordered_dimensions"][0][
        "selected_seeds"
    ] == [50_000_000]
    assert report["stage9_exit_gate"]["profile_eligible"] is False
    assert report["stage9_exit_gate"]["passed"] is False


def test_cli_rejected_then_replaced_seed_can_pass_full_gate(
    monkeypatch, tmp_path, capsys
):
    checkpoint = tmp_path / "stage9.checkpoint"
    checkpoint.write_bytes(b"checkpoint")
    bundle = SimpleNamespace(
        run_provenance=SimpleNamespace(initial_seed=1),
        learner_state=SimpleNamespace(actor_params="actor"),
        curriculum_state=DR.default_stage9_curriculum_state(),
        deathtouch_reservoir=object(),
    )
    monkeypatch.setattr(E.K, "load_checkpoint", lambda _path: bundle)
    monkeypatch.setattr(E.R, "COMPETITION_DIMENSIONS", ((18, 21),))

    def fake_evaluate(
        _bundle,
        *,
        seed_start,
        requested_seed_count,
        max_seed_attempts,
        symmetries,
        start_turn,
        end_turn,
    ):
        assert requested_seed_count == 8
        assert max_seed_attempts == 64
        selected = list(range(seed_start + 1, seed_start + 9))
        results = [
            _result(
                0.1,
                seed=seed,
                symmetry=symmetry,
                seat=seat,
                start_turn=start_turn,
                end_turn=end_turn,
            )
            for seed in selected
            for symmetry in symmetries
            for seat in (0, 1)
        ]
        selection = _selection_record(
            requested=8,
            seed_start=seed_start,
            max_attempts=max_seed_attempts,
            attempted=list(range(seed_start, seed_start + 9)),
            selected=selected,
            rejected=[
                {
                    "seed": seed_start,
                    "reason": E.REJECTION_TERMINATED_EARLY,
                    "reached_turn": 417,
                }
            ],
        )
        return E.EvaluationBatch(results, [selection])

    monkeypatch.setattr(E, "evaluate", fake_evaluate)
    code = E.main([str(checkpoint), "--require-exit-gate"])
    report = json.loads(capsys.readouterr().out)
    assert code == 0
    assert report["seed_scan"]["rejected_candidates"] == 1
    assert report["stage9_exit_gate"]["dimension_quotas_complete"] is True
    assert report["stage9_exit_gate"]["passed"] is True


@pytest.mark.parametrize(
    ("profile_args", "eligible", "expected_code"),
    [
        (["--improvement-margin", "0"], False, 1),
        (["--end-turn", "901"], False, 1),
        (["--improvement-margin", "0.075"], True, 0),
    ],
)
def test_full_profile_requires_canonical_horizon_and_margin_floor(
    monkeypatch,
    tmp_path,
    capsys,
    profile_args,
    eligible,
    expected_code,
):
    checkpoint = tmp_path / "stage9.checkpoint"
    checkpoint.write_bytes(b"checkpoint")
    bundle = SimpleNamespace(
        run_provenance=SimpleNamespace(initial_seed=1),
        learner_state=SimpleNamespace(actor_params="actor"),
        curriculum_state=DR.default_stage9_curriculum_state(),
        deathtouch_reservoir=object(),
    )
    monkeypatch.setattr(E.K, "load_checkpoint", lambda _path: bundle)
    monkeypatch.setattr(E.R, "COMPETITION_DIMENSIONS", ((18, 21),))

    def fake_evaluate(
        _bundle,
        *,
        seed_start,
        requested_seed_count,
        max_seed_attempts,
        symmetries,
        start_turn,
        end_turn,
    ):
        selected = list(range(seed_start, seed_start + requested_seed_count))
        results = [
            _result(
                0.1,
                seed=seed,
                symmetry=symmetry,
                seat=seat,
                start_turn=start_turn,
                end_turn=end_turn,
            )
            for seed in selected
            for symmetry in symmetries
            for seat in (0, 1)
        ]
        return E.EvaluationBatch(
            results,
            [
                _selection_record(
                    requested=requested_seed_count,
                    seed_start=seed_start,
                    max_attempts=max_seed_attempts,
                    attempted=selected,
                    selected=selected,
                )
            ],
        )

    monkeypatch.setattr(E, "evaluate", fake_evaluate)
    code = E.main(
        [str(checkpoint), *profile_args, "--require-exit-gate"]
    )
    report = json.loads(capsys.readouterr().out)
    assert code == expected_code
    assert report["exit_gate_eligible"] is eligible
    assert report["stage9_exit_gate"]["profile_eligible"] is eligible
    assert report["summary"]["substantial_improvement_demonstrated"] is True
    assert report["stage9_exit_gate"]["passed"] is eligible


def test_cli_attempt_exhaustion_emits_auditable_failed_gate(
    monkeypatch, tmp_path, capsys
):
    checkpoint = tmp_path / "stage9.checkpoint"
    checkpoint.write_bytes(b"checkpoint")
    bundle = SimpleNamespace(
        run_provenance=SimpleNamespace(initial_seed=1),
        learner_state=SimpleNamespace(actor_params="actor"),
        curriculum_state=DR.default_stage9_curriculum_state(),
        deathtouch_reservoir=object(),
    )
    monkeypatch.setattr(E.K, "load_checkpoint", lambda _path: bundle)
    monkeypatch.setattr(E.R, "COMPETITION_DIMENSIONS", ((18, 21),))

    def fake_evaluate(
        _bundle,
        *,
        seed_start,
        requested_seed_count,
        max_seed_attempts,
        **_kwargs,
    ):
        assert requested_seed_count == 1
        assert max_seed_attempts == 2
        rejected = [
            {
                "seed": seed,
                "reason": E.REJECTION_TERMINATED_EARLY,
                "reached_turn": 417,
            }
            for seed in (seed_start, seed_start + 1)
        ]
        return E.EvaluationBatch(
            [],
            [
                _selection_record(
                    requested=1,
                    seed_start=seed_start,
                    max_attempts=2,
                    attempted=[seed_start, seed_start + 1],
                    selected=[],
                    rejected=rejected,
                    quota_filled=False,
                    exhaustion_reason="attempt_limit",
                )
            ],
        )

    monkeypatch.setattr(E, "evaluate", fake_evaluate)
    code = E.main(
        [
            str(checkpoint),
            "--quick",
            "--max-seed-attempts",
            "2",
            "--require-exit-gate",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert code == 1
    assert report["seed_scan"]["all_dimension_quotas_complete"] is False
    assert report["seed_scan"]["ordered_dimensions"][0][
        "exhaustion_reason"
    ] == "attempt_limit"
    assert report["summary"]["substantial_improvement_demonstrated"] is False
    assert report["stage9_exit_gate"]["passed"] is False


def test_cli_fails_closed_on_missing_or_non_stage9_artifacts(
    monkeypatch, tmp_path
):
    missing = tmp_path / "missing.checkpoint"
    with pytest.raises(FileNotFoundError, match="not found"):
        E.main([str(missing), "--quick"])

    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"x")
    stage8 = SimpleNamespace(
        curriculum_state=BR.default_stage8_curriculum_state(),
        deathtouch_reservoir=None,
    )
    monkeypatch.setattr(E.K, "load_checkpoint", lambda _path: stage8)
    with pytest.raises(ValueError, match="Stage 9 curriculum"):
        E.main([str(checkpoint), "--quick"])

    stage9_missing = SimpleNamespace(
        curriculum_state=DR.default_stage9_curriculum_state(),
        deathtouch_reservoir=None,
    )
    monkeypatch.setattr(E.K, "load_checkpoint", lambda _path: stage9_missing)
    with pytest.raises(ValueError, match="missing.*reservoir artifact"):
        E.main([str(checkpoint), "--quick"])
