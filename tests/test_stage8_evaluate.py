import json
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from generals.core import game
from generals.core.env import GeneralsEnv
from scripts import stage8_evaluate as E
from training import build_reservoir as BR
from training import network as N
from training import policy as P


def _result(
    score,
    *,
    case_id,
    dimension="18x21",
    symmetry=0,
    normal_seat=0,
    eligible=10,
    probability=0.2,
    selected=3,
    executed=3,
    no_build_selected=0,
    no_build_executed=0,
    winner=-1,
    truncated=True,
    turns=1_200,
):
    return {
        "score": score,
        "winner": winner,
        "truncated": truncated,
        "turns": turns,
        "case_id": case_id,
        "normal_seat": normal_seat,
        "symmetry": symmetry,
        "eligible_build_states": eligible,
        "build_probability_sum": eligible * probability,
        "selected_builds": selected,
        "executed_builds": executed,
        "no_build_selected_builds": no_build_selected,
        "no_build_executed_builds": no_build_executed,
        "no_build_effective_probability_sum": 0.0,
        "topology": (
            f"dimension:{dimension}",
            "aspect:landscape",
            "obstacles:mixed",
            f"d4:{symmetry}",
        ),
    }


def _outputs(type_logits):
    return N.ActorOutputs(
        move_logits=jnp.zeros((P.NUM_MOVE_CHANNELS, 2, 2), jnp.float32),
        build_logits=jnp.zeros((2, 2), jnp.float32),
        type_logits=jnp.asarray(type_logits, jnp.float32),
    )


def test_no_build_ablation_empties_mask_and_renormalizes_type_head():
    outputs = _outputs([0.0, 4.0, 0.0])
    move_mask = jnp.zeros((P.NUM_MOVE_CHANNELS, 2, 2), dtype=bool).at[0, 0, 0].set(True)
    build_mask = jnp.zeros((2, 2), dtype=bool).at[1, 1].set(True)

    natural = E._policy_decision(outputs, move_mask, build_mask, False)
    ablated = E._policy_decision(outputs, move_mask, build_mask, True)

    assert int(natural.action[0]) == P.ENGINE_KIND_BUILD
    assert int(ablated.action[0]) != P.ENGINE_KIND_BUILD
    assert bool(ablated.build_eligible)
    assert float(ablated.effective_build_type_probability) == 0.0
    assert bool(jnp.isneginf(ablated.effective_type_logp[P.TYPE_BUILD]))
    assert float(
        jnp.exp(ablated.effective_type_logp[P.TYPE_MOVE])
        + jnp.exp(ablated.effective_type_logp[P.TYPE_PASS])
    ) == pytest.approx(1.0)


def test_ablation_is_exactly_equal_when_build_is_unavailable():
    outputs = _outputs([1.0, 100.0, -1.0])
    move_mask = jnp.zeros((P.NUM_MOVE_CHANNELS, 2, 2), dtype=bool).at[2, 1, 0].set(True)
    build_mask = jnp.zeros((2, 2), dtype=bool)

    normal = E._policy_decision(outputs, move_mask, build_mask, False)
    ablated = E._policy_decision(outputs, move_mask, build_mask, True)

    np.testing.assert_array_equal(normal.action, ablated.action)
    np.testing.assert_array_equal(
        normal.effective_type_logp, ablated.effective_type_logp
    )
    assert not bool(normal.build_eligible)
    assert float(normal.natural_build_type_probability) == 0.0
    assert float(ablated.effective_build_type_probability) == 0.0


def _paired_results(score, boards=E.MIN_INDEPENDENT_BOARDS_PER_GATE_BUCKET):
    return [
        _result(
            score,
            case_id=f"18x21:{case}",
            symmetry=symmetry,
            normal_seat=seat,
        )
        for case in range(boards)
        for symmetry in (0, 1)
        for seat in (0, 1)
    ]


def test_summary_clusters_seat_and_d4_and_reports_gate_branches():
    kwargs = {
        "expected_dimensions": ((18, 21),),
        "expected_symmetries": (0, 1),
        "expected_seats": (0, 1),
    }
    superior = E.summarize(_paired_results(0.02), **kwargs)
    matched = E.summarize(_paired_results(-0.04), **kwargs)
    inferior = E.summarize(_paired_results(-0.06), **kwargs)

    assert superior["games"] == 32
    assert superior["independent_boards"] == 8
    assert superior["score_ci95"] == [0.02, 0.02]
    assert superior["superiority_demonstrated"] is True
    assert superior["noninferiority_demonstrated"] is True
    assert superior["coverage_complete"] is True
    assert superior["sample_sufficiency"]["all_gate_samples_sufficient"] is True
    assert superior["eligible_build_type_probability"] == pytest.approx(0.2)
    assert superior["selected_build_rate_given_eligible"] == pytest.approx(0.3)
    assert superior["executed_build_rate_given_eligible"] == pytest.approx(0.3)
    assert superior["selective_building"] is True
    assert superior["no_build_zero_executed_builds"] is True

    assert matched["superiority_demonstrated"] is False
    assert matched["noninferiority_demonstrated"] is True
    assert inferior["noninferiority_demonstrated"] is False


def test_summary_reports_decisive_and_truncated_score_composition():
    results = _paired_results(0.0)
    for index, result in enumerate(results[:8]):
        result["winner"] = (
            result["normal_seat"]
            if index < 4
            else 1 - result["normal_seat"]
        )
        result["truncated"] = False
        result["turns"] = 400

    summary = E.summarize(
        results,
        expected_dimensions=((18, 21),),
        expected_symmetries=(0, 1),
        expected_seats=(0, 1),
    )
    composition = summary["score_composition"]

    assert composition == {
        "decisive_games": 8,
        "decisive_game_fraction": 0.25,
        "normal_wins": 4,
        "normal_losses": 4,
        "truncated_land_margin_games": 24,
        "truncated_land_margin_fraction": 0.75,
        "unresolved_games": 0,
        "turns_played": 32_000,
        "mean_turns_per_game": 1_000.0,
    }


def test_summary_rejects_missing_coverage_undersampling_and_build_spam():
    missing = E.summarize(
        _paired_results(0.1),
        expected_dimensions=((18, 21),),
        expected_symmetries=(0, 1, 2),
        expected_seats=(0, 1),
    )
    undersampled = E.summarize(
        _paired_results(
            0.1, E.MIN_INDEPENDENT_BOARDS_PER_GATE_BUCKET - 1
        ),
        expected_dimensions=((18, 21),),
        expected_symmetries=(0, 1),
        expected_seats=(0, 1),
    )
    spam = [
        {
            **result,
            "selected_builds": 10,
            "executed_builds": 10,
        }
        for result in _paired_results(0.1)
    ]
    spam_summary = E.summarize(
        spam,
        expected_dimensions=((18, 21),),
        expected_symmetries=(0, 1),
        expected_seats=(0, 1),
    )

    assert missing["coverage_complete"] is False
    assert "d4:2" in missing["missing_d4_orientations"]
    assert undersampled["sample_sufficiency"]["overall_sample_sufficient"] is False
    assert undersampled["sample_sufficiency"]["all_gate_samples_sufficient"] is False
    assert spam_summary["selected_build_rate_given_eligible"] == 1.0
    assert spam_summary["selective_building"] is False

    collapsed = E.summarize(
        [
            {**result, "build_probability_sum": 1.0e-6 * 10}
            for result in _paired_results(0.1)
        ],
        expected_dimensions=((18, 21),),
        expected_symmetries=(0, 1),
        expected_seats=(0, 1),
    )
    assert collapsed["build_diagnostics"]["probability_noncollapsed"] is False


def test_confidence_interval_uses_student_t_for_independent_boards():
    mean, low, high = E._confidence_interval([1.0, 2.0, 3.0, 4.0])

    standard_error = np.std([1.0, 2.0, 3.0, 4.0], ddof=1) / 2.0
    expected_half_width = 3.182446305 * standard_error
    assert mean == 2.5
    assert low == pytest.approx(mean - expected_half_width)
    assert high == pytest.approx(mean + expected_half_width)


def test_evaluate_covers_dimensions_boards_d4_and_both_seats(monkeypatch):
    calls = []

    class FakeEnv:
        def _make_single_state_fixed(self, key, height, width):
            del key
            return object(), height, width

    def fake_play(
        env,
        initial,
        actor_params,
        *,
        normal_seat,
        symmetry,
        horizon,
    ):
        assert isinstance(env, FakeEnv)
        assert actor_params == "actor"
        calls.append((initial, normal_seat, symmetry, horizon))
        _, height, width = initial
        return _result(
            0.1,
            case_id="filled-by-evaluate",
            dimension=f"{height}x{width}",
            symmetry=symmetry,
            normal_seat=normal_seat,
        )

    monkeypatch.setattr(E, "GeneralsEnv", lambda **kwargs: FakeEnv())
    monkeypatch.setattr(E, "play_game", fake_play)
    monkeypatch.setattr(E.R, "COMPETITION_DIMENSIONS", ((18, 19), (20, 21)))
    bundle = SimpleNamespace(
        run_provenance=SimpleNamespace(initial_seed=1),
        learner_state=SimpleNamespace(actor_params="actor"),
        curriculum_state=BR.default_stage8_curriculum_state(),
    )

    results = E.evaluate(
        bundle,
        seeds=(2, 3),
        symmetries=(0, 7),
        horizon=17,
    )

    assert len(results) == 2 * 2 * 2 * 2
    assert len(calls) == len(results)
    assert {result["case_id"] for result in results} == {
        "18x19:2",
        "18x19:3",
        "20x21:2",
        "20x21:3",
    }
    assert {result["normal_seat"] for result in results} == {0, 1}
    assert {result["symmetry"] for result in results} == {0, 7}
    for dimension in ((18, 19), (20, 21)):
        for seed_index in range(2):
            selected = [
                call[0]
                for call in calls
                if call[0][1:] == dimension
            ][seed_index * 4 : seed_index * 4 + 4]
            assert len({id(initial) for initial in selected}) == 1

    with pytest.raises(ValueError, match="held-out seeds"):
        E.evaluate(bundle, seeds=(1,), symmetries=(0,), horizon=17)


def test_play_game_rejects_any_executable_no_build_action(monkeypatch):
    grid = jnp.asarray(
        [[1, 0, 0], [0, 0, 0], [0, 0, 2]], dtype=jnp.int32
    )
    initial = game.create_initial_state(grid)
    initial = initial._replace(
        ownership=initial.ownership.at[1, 2, 1].set(True),
        ownership_neutral=initial.ownership_neutral.at[2, 1].set(False),
        armies=initial.armies.at[2, 1].set(100),
    )
    env = GeneralsEnv(
        grid_dims=(3, 3),
        perfect_info=True,
        build_castles=True,
    )

    def fake_decision(*args):
        no_build = bool(args[-1])
        action = jnp.asarray(
            [P.ENGINE_KIND_BUILD, 2, 1, 0, 0]
            if no_build
            else [P.ENGINE_KIND_PASS, 0, 0, 0, 0],
            dtype=jnp.int32,
        )
        return E.ActorDecision(
            action=action,
            build_eligible=jnp.bool_(True),
            natural_build_type_probability=jnp.float32(0.2),
            effective_build_type_probability=jnp.float32(0.0),
            effective_type_logp=jnp.asarray([0.0, -jnp.inf, 0.0]),
        )

    monkeypatch.setattr(E, "_ACTOR_DECISION", fake_decision)

    with pytest.raises(RuntimeError, match="no-build ablation executed"):
        E.play_game(
            env,
            initial,
            actor_params=None,
            normal_seat=0,
            symmetry=0,
            horizon=1,
        )


def test_play_game_uses_normalized_land_margin_at_horizon(monkeypatch):
    grid = jnp.asarray(
        [[1, 0, 0], [0, 0, 0], [0, 0, 2]], dtype=jnp.int32
    )
    initial = game.create_initial_state(grid)._replace(
        ownership=(
            game.create_initial_state(grid).ownership.at[0, 0, 1].set(True)
        ),
        ownership_neutral=(
            game.create_initial_state(grid)
            .ownership_neutral.at[0, 1]
            .set(False)
        ),
    )
    env = GeneralsEnv(
        grid_dims=(3, 3),
        perfect_info=True,
        build_castles=True,
        deathtouch_turn=None,
    )

    def pass_decision(*_args):
        return E.ActorDecision(
            action=jnp.asarray(
                [P.ENGINE_KIND_PASS, 0, 0, 0, 0], dtype=jnp.int32
            ),
            build_eligible=jnp.bool_(False),
            natural_build_type_probability=jnp.float32(0.0),
            effective_build_type_probability=jnp.float32(0.0),
            effective_type_logp=jnp.asarray([0.0, -jnp.inf, 0.0]),
        )

    monkeypatch.setattr(E, "_ACTOR_DECISION", pass_decision)
    result = E.play_game(
        env,
        initial,
        actor_params=None,
        normal_seat=0,
        symmetry=0,
        horizon=1,
    )

    assert result["winner"] == -1
    assert result["truncated"] is True
    assert result["score"] == result["final_land_margin"]
    assert result["score"] == pytest.approx(1.0 / 9.0)


def test_quick_profile_is_explicitly_ineligible_for_exit_gate(
    monkeypatch, capsys
):
    bundle = SimpleNamespace(
        run_provenance=SimpleNamespace(initial_seed=1),
        learner_state=SimpleNamespace(actor_params="actor"),
        curriculum_state=BR.default_stage8_curriculum_state(),
    )

    def fake_evaluate(bundle_arg, *, seeds, symmetries, horizon):
        assert bundle_arg is bundle
        assert len(seeds) == 1
        assert symmetries == (0,)
        assert horizon == 5
        return [
            _result(
                0.1,
                case_id=f"18x21:{seeds[0]}",
                symmetry=0,
                normal_seat=seat,
            )
            for seat in (0, 1)
        ]

    monkeypatch.setattr(E.R, "COMPETITION_DIMENSIONS", ((18, 21),))
    monkeypatch.setattr(E.K, "load_checkpoint", lambda path: bundle)
    monkeypatch.setattr(E, "evaluate", fake_evaluate)

    exit_code = E.main(
        ["checkpoint", "--quick", "--horizon", "5", "--require-exit-gate"]
    )
    report = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert report["evaluation_profile"] == "quick"
    assert report["exit_gate_eligible"] is False
    assert report["summary"]["coverage_complete"] is True
    assert report["stage8_exit_gate"]["profile_eligible"] is False
    assert report["stage8_exit_gate"]["passed"] is False
