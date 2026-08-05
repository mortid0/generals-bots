"""Deterministic full-game Stage 10 evaluation contracts."""
from __future__ import annotations

import collections
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from generals.core import game
from generals.core.env import GeneralsEnv
from scripts import stage10_evaluate as E
from training import network as N
from training import population_collector as PC
from training import promotion as PR


REPO_ROOT = Path(__file__).resolve().parent.parent


class _RecordingEnv:
    mode = "competition"
    pool_size = 16
    min_grid_size = 18
    max_grid_size = 21

    def __init__(self):
        self.calls = []

    def _make_single_state_fixed(self, key, height, width):
        self.calls.append((np.asarray(key), height, width))
        return self.calls[-1]


def _manifest(seeds=tuple(range(10, 42))):
    return PR.PromotionSeedManifest(
        name="stage10-promotion-v1",
        seeds=seeds,
        dimensions=((18, 19),),
    )


def _network(policy_id):
    return E.EvaluationPolicy.network(policy_id, object())


def _archive(count=8):
    return {
        f"archive-{index}": _network(f"archive-{index}")
        for index in reversed(range(count))
    }


def _fake_play_recorder(calls):
    def play(
        env,
        initial_state,
        seat_policies,
        *,
        perspective_seat,
        seed,
        dimension,
        max_turn,
    ):
        del env, initial_state
        evaluated = seat_policies[perspective_seat]
        opponent = seat_policies[1 - perspective_seat]
        calls.append(
            (
                evaluated.policy_id,
                opponent.policy_id,
                perspective_seat,
                seed,
                dimension,
                max_turn,
            )
        )
        score = int(
            evaluated.policy_id == "candidate"
            and opponent.policy_id == "latest-incumbent"
        )
        return E.GameOutcome(
            score=score,
            winner=perspective_seat if score else -1,
            turns=100 + perspective_seat,
            terminal=bool(score),
        )

    return play


def _fake_batch_recorder(calls):
    def play(
        env,
        initial_states,
        evaluated_policy,
        opponent_policy,
        *,
        seeds,
        dimensions,
        max_turn,
        symmetry=E.IDENTITY_SYMMETRY,
    ):
        del env, initial_states, symmetry
        calls.append(
            (
                evaluated_policy.policy_id,
                opponent_policy.policy_id,
                tuple(seeds),
                tuple(dimensions),
                max_turn,
            )
        )
        score = int(
            evaluated_policy.policy_id == "candidate"
            and opponent_policy.policy_id == "latest-incumbent"
        )
        return tuple(
            tuple(
                E.GameOutcome(
                    score=score,
                    winner=evaluated_seat if score else -1,
                    turns=100 + evaluated_seat,
                    terminal=bool(score),
                )
                for _ in seeds
            )
            for evaluated_seat in (0, 1)
        )

    return play


def test_fixed_board_and_script_keys_pin_seed_dimension_turn_and_seat():
    env = _RecordingEnv()
    first = E.generate_fixed_board(1234, (18, 19), env=env)
    second = E.generate_fixed_board(1234, (18, 19), env=env)
    expected = jrandom.fold_in(jrandom.PRNGKey(1234), 18 * 32 + 19)

    np.testing.assert_array_equal(first[0], expected)
    np.testing.assert_array_equal(second[0], expected)
    assert first[1:] == (18, 19)
    assert second[1:] == (18, 19)

    key = E.script_action_key(1234, (18, 19), 71, 1)
    expected_key = jrandom.fold_in(expected, 71)
    expected_key = jrandom.fold_in(expected_key, 1)
    np.testing.assert_array_equal(key, expected_key)
    assert not np.array_equal(
        key,
        E.script_action_key(1234, (18, 19), 71, 0),
    )
    assert not np.array_equal(
        key,
        E.script_action_key(1234, (18, 19), 72, 1),
    )


def test_real_competition_board_generation_is_bit_deterministic():
    env = GeneralsEnv(mode="competition", pool_size=16)
    first = E.generate_fixed_board(123, (18, 18), env=env)
    second = E.generate_fixed_board(123, (18, 18), env=env)
    assert tuple(int(value) for value in first.grid_dims) == (18, 18)
    for left, right in zip(
        jax.tree.leaves(first),
        jax.tree.leaves(second),
        strict=True,
    ):
        np.testing.assert_array_equal(left, right)


def test_play_game_treats_nonterminal_turn_1200_as_draw():
    env = GeneralsEnv(mode="competition", pool_size=16)
    state = E.generate_fixed_board(124, (18, 19), env=env)._replace(
        time=jnp.int32(1199)
    )
    outcome = E.play_game(
        env,
        state,
        (E.EvaluationPolicy.script("pass"),) * 2,
        perspective_seat=0,
        seed=124,
        dimension=(18, 19),
    )
    assert outcome == E.GameOutcome(
        score=0,
        winner=-1,
        turns=1,
        terminal=False,
    )


def test_batched_games_match_scalar_reference_for_every_script_at_horizon():
    env = GeneralsEnv(mode="competition", pool_size=16)
    state = E.generate_fixed_board(125, (18, 19), env=env)._replace(
        time=jnp.int32(1199)
    )
    evaluated = E.EvaluationPolicy.network(
        "candidate",
        N.init_actor(jrandom.PRNGKey(0)),
    )

    for script_name in PC.SCRIPT_NAMES:
        opponent = E.EvaluationPolicy.script(script_name)
        batched = E.play_games_batched(
            env,
            (state,),
            evaluated,
            opponent,
            seeds=(125,),
            dimensions=((18, 19),),
        )
        scalar = tuple(
            (
                E.play_game(
                    env,
                    state,
                    E._seat_policies(evaluated, opponent, evaluated_seat),
                    perspective_seat=evaluated_seat,
                    seed=125,
                    dimension=(18, 19),
                ),
            )
            for evaluated_seat in (0, 1)
        )
        assert batched == scalar

    grid = jnp.zeros((21, 21), dtype=jnp.int32)
    grid = grid.at[18:, :].set(-2).at[:, 18:].set(-2)
    grid = grid.at[0, 0].set(1).at[0, 1].set(2)
    tactical_state = game.create_initial_state(
        grid,
        grid_dims=(18, 18),
    )
    tactical_state = tactical_state._replace(
        ownership=tactical_state.ownership.at[0, 1, 1].set(True),
        ownership_neutral=tactical_state.ownership_neutral.at[1, 1].set(False),
        armies=tactical_state.armies.at[1, 1].set(3),
        time=jnp.int32(800),
    )
    opponent = E.EvaluationPolicy.script("pass")
    batched = E.play_games_batched(
        env,
        (tactical_state,),
        evaluated,
        opponent,
        seeds=(127,),
        dimensions=((18, 18),),
        max_turn=802,
    )
    scalar = tuple(
        (
            E.play_game(
                env,
                tactical_state,
                E._seat_policies(evaluated, opponent, evaluated_seat),
                perspective_seat=evaluated_seat,
                seed=127,
                dimension=(18, 18),
                max_turn=802,
            ),
        )
        for evaluated_seat in (0, 1)
    )
    assert batched == scalar
    assert batched[0][0] == E.GameOutcome(
        score=1,
        winner=0,
        turns=1,
        terminal=True,
    )


def test_batched_status_stops_terminal_draw_without_a_winner():
    status = E._advance_game_status(
        active=jnp.asarray((True, True, False)),
        next_times=jnp.asarray((71, E.TURN_LIMIT, 5), dtype=jnp.int32),
        info_done=jnp.asarray((True, False, False)),
        info_winner=jnp.asarray((-1, -1, -1), dtype=jnp.int32),
        max_turn=jnp.int32(E.TURN_LIMIT),
        invalid_games=jnp.asarray((False, False, False)),
        finished=jnp.asarray((False, False, True)),
        turn_counts=jnp.zeros((3,), dtype=jnp.int32),
        recorded_winners=jnp.full((3,), -1, dtype=jnp.int32),
        recorded_terminal=jnp.zeros((3,), dtype=bool),
    )
    finished, turns, winners, terminal = map(np.asarray, status)
    np.testing.assert_array_equal(finished, (True, True, True))
    np.testing.assert_array_equal(turns, (1, 1, 0))
    np.testing.assert_array_equal(winners, (-1, -1, -1))
    np.testing.assert_array_equal(terminal, (True, False, False))


def test_batched_wrapper_reports_device_legality_failure_with_case_context(
    monkeypatch,
):
    env = GeneralsEnv(mode="competition", pool_size=16)
    state = E.generate_fixed_board(126, (18, 19), env=env)
    evaluated = E.EvaluationPolicy.network(
        "candidate",
        N.init_actor(jrandom.PRNGKey(1)),
    )
    opponent = E.EvaluationPolicy.script("pass")

    def illegal_device_result(*args):
        del args
        violations = np.zeros((2, 1, 2), dtype=np.int32)
        violation_turns = np.full_like(violations, -1)
        violations[1, 0, 0] = E._VIOLATION_SCRIPT
        violation_turns[1, 0, 0] = 71
        return (
            np.zeros((2, 1), dtype=np.int32),
            np.full((2, 1), -1, dtype=np.int32),
            np.ones((2, 1), dtype=np.int32),
            np.zeros((2, 1), dtype=bool),
            violations,
            violation_turns,
        )

    monkeypatch.setattr(E, "_PLAY_GAMES_DEVICE", illegal_device_result)
    with pytest.raises(
        RuntimeError,
        match=(
            r"script policy 'pass'.*18x19:126.*evaluated_seat=1.*"
            r"acting_seat=0.*turn=71"
        ),
    ):
        E.play_games_batched(
            env,
            (state,),
            evaluated,
            opponent,
            seeds=(126,),
            dimensions=((18, 19),),
        )


def test_full_matrix_batches_boards_and_seats_without_changing_evidence_order(
    monkeypatch,
):
    monkeypatch.setattr(
        E,
        "generate_fixed_board",
        lambda seed, dimension, env: (seed, dimension, env),
    )
    batch_calls = []
    monkeypatch.setattr(
        E,
        "play_games_batched",
        _fake_batch_recorder(batch_calls),
    )
    kwargs = {
        "candidate_id": "candidate",
        "candidate_policy": _network("candidate"),
        "latest_policy": _network("latest-incumbent"),
        "archive_policies": _archive(),
        "protected_archive_ids": ("archive-0",),
        "scripted_opponents": ("expander", "pass"),
        "seed_manifest": _manifest((10, 11)),
        "other_seed_sets": {
            "training": (1000,),
            "hard_mining": (2000,),
        },
        "min_independent_boards": 2,
    }
    batched = E.run_evaluation(**kwargs)
    scalar = E.run_evaluation(
        **kwargs,
        play_fn=_fake_play_recorder([]),
    )

    assert batched.results == scalar.results
    assert batched.report == scalar.report
    assert len(batch_calls) == 1 + 2 * (8 + 2)
    assert all(call[2] == (10, 11) for call in batch_calls)
    assert all(call[3] == ((18, 19), (18, 19)) for call in batch_calls)


def test_full_matrix_uses_both_seats_pairs_incumbent_and_builds_report(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        E,
        "generate_fixed_board",
        lambda seed, dimension, env: (seed, dimension),
    )
    calls = []
    run = E.run_evaluation(
        candidate_id="candidate",
        candidate_policy=_network("candidate"),
        latest_policy=_network("latest-incumbent"),
        archive_policies=_archive(),
        protected_archive_ids=("archive-0",),
        scripted_opponents=("expander", "pass"),
        seed_manifest=_manifest(),
        other_seed_sets={
            "training": (1000, 1001),
            "hard_mining": (2000, 2001),
        },
        play_fn=_fake_play_recorder(calls),
    )

    assert run.profile == PR.PROFILE_FULL
    assert len(run.results) == (1 + 8 + 2) * 32 * 2
    assert {result.candidate_seat for result in run.results} == {0, 1}
    assert all(
        result.incumbent_score is None
        for result in run.results
        if result.opponent_category == PR.CATEGORY_LATEST
    )
    assert all(
        result.incumbent_score == 0.0
        for result in run.results
        if result.opponent_category != PR.CATEGORY_LATEST
    )

    candidate_pairs = collections.Counter(
        call[1:]
        for call in calls
        if call[0] == "candidate" and call[1] != "latest-incumbent"
    )
    incumbent_pairs = collections.Counter(
        call[1:]
        for call in calls
        if call[0] == "latest-incumbent"
    )
    assert candidate_pairs == incumbent_pairs

    report = run.report
    assert report["coverage"]["exact"]
    assert report["gates"]["passed"]
    assert report["gates"]["seed_disjointness_evidenced"]
    assert report["matrix"]["categories"][PR.CATEGORY_LATEST]["wins"] == 64
    assert report["matrix"]["categories"][PR.CATEGORY_ARCHIVE]["draws"] == 512
    assert report["matrix"]["categories"][PR.CATEGORY_SCRIPTS]["draws"] == 128
    for category in PR.OPPONENT_CATEGORIES:
        assert report["matrix"]["categories"][category]["both_seats_present"]

    document = run.to_document(provenance={"fixture": True})
    E.validate_evaluation_document(document)
    tampered = copy.deepcopy(document)
    tampered["result_count"] += 1
    with pytest.raises(ValueError, match="result_count mismatch"):
        E.validate_evaluation_document(tampered)

    tampered = copy.deepcopy(document)
    tampered["promotion_report"]["gates"]["passed"] = False
    tampered["promotion_report_sha256"] = PR.promotion_report_sha256(
        tampered["promotion_report"]
    )
    with pytest.raises(ValueError, match="does not match raw evidence"):
        E.validate_evaluation_document(tampered)

    tampered = copy.deepcopy(document)
    tampered["promotion_report"]["config"][
        "latest_superiority_margin"
    ] = 0.25
    tampered["promotion_report_sha256"] = PR.promotion_report_sha256(
        tampered["promotion_report"]
    )
    with pytest.raises(ValueError, match="does not match raw evidence"):
        E.validate_evaluation_document(tampered)

    tampered = copy.deepcopy(document)
    tampered["seed_evidence"]["training"][0] = 999
    with pytest.raises(ValueError, match="does not match raw evidence"):
        E.validate_evaluation_document(tampered)
    output = tmp_path / "reports" / "promotion.json"
    digest = E.atomic_write_json(output, document)
    assert output.read_bytes() == PR.canonical_json_bytes(document)
    assert digest == PR.canonical_sha256(document)
    assert json.loads(output.read_text(encoding="utf-8"))["result_count"] == len(
        run.results
    )
    assert not tuple(output.parent.glob(f".{output.name}.*.tmp"))


def test_quick_is_bounded_and_can_never_promote(monkeypatch):
    monkeypatch.setattr(
        E,
        "generate_fixed_board",
        lambda seed, dimension, env: (seed, dimension),
    )
    calls = []
    run = E.run_evaluation(
        candidate_id="candidate",
        candidate_policy=_network("candidate"),
        latest_policy=_network("latest-incumbent"),
        archive_policies=_archive(),
        protected_archive_ids=("archive-0",),
        scripted_opponents=("expander", "pass"),
        seed_manifest=PR.PromotionSeedManifest(
            name="promotion",
            seeds=tuple(range(10, 18)),
            dimensions=((18, 19), (21, 20)),
        ),
        other_seed_sets={"training": (1000,), "hard_mining": (2000,)},
        quick=True,
        play_fn=_fake_play_recorder(calls),
    )

    assert run.profile == PR.PROFILE_QUICK
    assert run.manifest.seeds == (10,)
    assert run.manifest.dimensions == ((18, 19),)
    assert len(run.results) == 6
    assert {result.opponent_id for result in run.results} == {
        "latest-incumbent",
        "archive-0",
        "expander",
    }
    assert len(calls) == 10
    assert not run.report["gates"]["full_profile"]
    assert not run.report["gates"]["minimum_archive_population"]
    assert not run.report["gates"]["passed"]


def test_full_profile_with_fewer_than_eight_archive_entries_fails_closed(
    monkeypatch,
):
    monkeypatch.setattr(
        E,
        "generate_fixed_board",
        lambda seed, dimension, env: (seed, dimension),
    )
    run = E.run_evaluation(
        candidate_id="candidate",
        candidate_policy=_network("candidate"),
        latest_policy=_network("latest-incumbent"),
        archive_policies=_archive(7),
        protected_archive_ids=(),
        scripted_opponents=("pass",),
        seed_manifest=_manifest(),
        other_seed_sets={"training": (1000,), "hard_mining": (2000,)},
        play_fn=_fake_play_recorder([]),
    )
    assert run.report["coverage"]["exact"]
    assert not run.report["gates"]["minimum_archive_population"]
    assert not run.report["gates"]["passed"]


def test_override_json_is_plumbed_but_unused_decisions_fail_closed(
    monkeypatch,
    tmp_path,
):
    override = PR.PromotionOverride(
        override_id="decision-001",
        opponent_category=PR.CATEGORY_ARCHIVE,
        opponent_id="archive-0",
        reason="Reviewed regression exception",
        approved_by="release-owner",
        approved_at="2026-08-04T12:00:00Z",
        evidence="review://decision-001",
    )
    override_path = tmp_path / "overrides.json"
    override_path.write_text(
        json.dumps([override.to_dict()]),
        encoding="utf-8",
    )
    loaded = E.load_overrides(override_path)
    assert loaded == (override,)

    monkeypatch.setattr(
        E,
        "generate_fixed_board",
        lambda seed, dimension, env: (seed, dimension),
    )
    run = E.run_evaluation(
        candidate_id="candidate",
        candidate_policy=_network("candidate"),
        latest_policy=_network("latest-incumbent"),
        archive_policies=_archive(),
        protected_archive_ids=("archive-0",),
        scripted_opponents=("pass",),
        seed_manifest=_manifest(),
        other_seed_sets={"training": (1000,), "hard_mining": (2000,)},
        overrides=loaded,
        play_fn=_fake_play_recorder([]),
    )
    assert run.overrides == (override,)
    assert run.report["overrides"]["unused_override_ids"] == ["decision-001"]
    assert not run.report["gates"]["override_audit_clean"]
    assert not run.report["gates"]["passed"]
    E.validate_evaluation_document(run.to_document())


def test_evaluation_output_cannot_alias_or_follow_an_input(tmp_path):
    candidate = tmp_path / "candidate.checkpoint"
    candidate.write_bytes(b"candidate")
    hardlink = tmp_path / "hardlink.json"
    os.link(candidate, hardlink)
    with pytest.raises(ValueError, match="aliases candidate checkpoint"):
        E.validate_output_path(
            hardlink,
            (("candidate checkpoint", candidate),),
        )

    symlink = tmp_path / "symlink.json"
    symlink.symlink_to(candidate)
    with pytest.raises(ValueError, match="symbolic link"):
        E.validate_output_path(symlink, ())
    with pytest.raises(ValueError, match="symbolic link"):
        E.atomic_write_json(symlink, {"safe": True})
    assert candidate.read_bytes() == b"candidate"


def test_cli_help_describes_explicit_inputs_and_nonpromotable_quick_profile():
    completed = subprocess.run(
        [sys.executable, "scripts/stage10_evaluate.py", "--help"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--candidate-checkpoint" in completed.stdout
    assert "--latest-checkpoint" in completed.stdout
    assert "--archive-root" in completed.stdout
    assert "--seed-manifest" in completed.stdout
    assert "--overrides" in completed.stdout
    assert "default: 32" in completed.stdout
    assert "can never promote" in completed.stdout
