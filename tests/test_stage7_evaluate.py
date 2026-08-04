import json
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from competition.agents.expander_python.agent import Agent as PythonExpander
from generals.core import game
from generals.core.env import GeneralsEnv
from scripts import stage7_evaluate as E
from training import policy as P
from training import wire as W


def _result(score, *, dimension="18x21", symmetry=0, case_id=None):
    result = {
        "score": score,
        "land_at_turn": {"25": 4, "50": 8, "75": 12, "100": 16},
        "new_cells_per_move": 0.5,
        "pass_rate": 0.1,
        "reinforcement_rate": 0.2,
        "reinforcement_loop_rate": 0.05,
        "topology": (
            f"dimension:{dimension}",
            "aspect:landscape",
            "obstacles:mixed",
            f"d4:{symmetry}",
        ),
    }
    if case_id is not None:
        result["case_id"] = case_id
    return result


def test_held_out_summary_reports_confidence_and_topology_buckets():
    results = []
    for index, score in enumerate((0.10, 0.20, 0.30, 0.40)):
        results.append(
            {
                "score": score,
                "land_at_turn": {"25": 4, "50": 8, "75": 12, "100": 16},
                "new_cells_per_move": 0.5,
                "pass_rate": 0.1,
                "reinforcement_rate": 0.2,
                "reinforcement_loop_rate": 0.05,
                "topology": (
                    "dimension:18x21",
                    "aspect:landscape",
                    f"d4:{index}",
                ),
            }
        )

    summary = E.summarize(results, min_independent_boards=1)

    assert summary["openings"] == 4
    assert summary["mean_score_vs_expander"] == 0.25
    assert summary["score_ci95"][0] > 0.0
    assert summary["materially_exceeds_expander"] is True
    assert summary["land_at_turn"]["100"] == 16.0
    assert summary["new_cells_per_move"] == 0.5
    assert summary["topology_buckets"]["dimension:18x21"]["openings"] == 4
    assert summary["all_dimension_d4_buckets_positive"] is True


def test_confidence_interval_singleton_is_finite_and_exact():
    assert E._confidence_interval([0.125]) == (0.125, 0.125, 0.125)


def test_confidence_interval_uses_student_t_for_small_samples():
    mean, low, high = E._confidence_interval([1.0, 2.0, 3.0, 4.0])

    standard_error = np.std([1.0, 2.0, 3.0, 4.0], ddof=1) / 2.0
    expected_half_width = 3.182446305 * standard_error
    assert mean == 2.5
    assert low == pytest.approx(mean - expected_half_width)
    assert high == pytest.approx(mean + expected_half_width)


def test_gate_requires_every_requested_dimension_and_d4_bucket():
    results = [
        {
            "score": 0.25,
            "land_at_turn": {"25": 4, "50": 8, "75": 12, "100": 16},
            "new_cells_per_move": 0.5,
            "pass_rate": 0.1,
            "reinforcement_rate": 0.2,
            "reinforcement_loop_rate": 0.05,
            "topology": (
                "dimension:18x21",
                "aspect:landscape",
                "obstacles:mixed",
                "d4:0",
            ),
            "case_id": "18x21:1",
        }
    ]

    summary = E.summarize(
        results,
        expected_dimensions=((18, 21), (19, 21)),
        expected_symmetries=(0, 1),
    )

    assert summary["coverage_complete"] is False
    assert summary["materially_exceeds_expander"] is False
    assert summary["missing_dimensions"] == ["dimension:19x21"]
    assert "d4:1" in summary["missing_d4_orientations"]


def test_confidence_clusters_seat_and_d4_repeats_by_independent_board():
    results = []
    for symmetry, score in enumerate((0.1, 0.2, 0.3, 0.4)):
        results.append(
            {
                "score": score,
                "land_at_turn": {"25": 4, "50": 8, "75": 12, "100": 16},
                "new_cells_per_move": 0.5,
                "pass_rate": 0.1,
                "reinforcement_rate": 0.2,
                "reinforcement_loop_rate": 0.05,
                "topology": (
                    "dimension:18x21",
                    "aspect:landscape",
                    "obstacles:mixed",
                    f"d4:{symmetry}",
                ),
                "case_id": "18x21:123",
            }
        )

    summary = E.summarize(results)

    assert summary["openings"] == 4
    assert summary["independent_boards"] == 1
    assert summary["score_ci95"] == [0.25, 0.25]


def test_gate_rejects_positive_but_undersampled_dimension_d4_bucket():
    results = [
        _result(0.25, symmetry=0, case_id=f"18x21:{seed}")
        for seed in range(E.MIN_INDEPENDENT_BOARDS_PER_GATE_BUCKET - 1)
    ]

    summary = E.summarize(
        results,
        expected_dimensions=((18, 21),),
        expected_symmetries=(0,),
    )

    assert summary["score_ci95"][0] == 0.25
    assert summary["coverage_complete"] is True
    assert summary["sample_sufficiency"]["all_gate_samples_sufficient"] is False
    assert summary["sample_sufficiency"][
        "undersampled_dimension_d4_buckets"
    ] == ["dimension:18x21|d4:0"]
    assert summary["all_dimension_d4_buckets_positive"] is False
    assert summary["materially_exceeds_expander"] is False


def test_default_seed_count_meets_minimum_gate_sample():
    args = E.parse_args(["checkpoint"])

    assert args.seeds == E.DEFAULT_SEEDS
    assert args.seeds >= E.MIN_INDEPENDENT_BOARDS_PER_GATE_BUCKET


def test_quick_profile_is_well_formed_but_ineligible_for_exit_gate(
    monkeypatch, capsys
):
    bundle = SimpleNamespace(
        run_provenance=SimpleNamespace(initial_seed=1),
        learner_state=SimpleNamespace(actor_params="actor"),
    )

    def fake_evaluate(bundle_arg, *, seeds, symmetries, horizon):
        assert bundle_arg is bundle
        assert len(seeds) == 1
        assert symmetries == (0,)
        assert horizon == 100
        results = []
        for height, width in E.R.COMPETITION_DIMENSIONS:
            for actor_seat in (0, 1):
                result = _result(
                    0.25,
                    dimension=f"{height}x{width}",
                    symmetry=0,
                    case_id=f"{height}x{width}:{seeds[0]}",
                )
                result["actor_seat"] = actor_seat
                results.append(result)
        return results

    monkeypatch.setattr(E.K, "load_checkpoint", lambda path: bundle)
    monkeypatch.setattr(E, "evaluate", fake_evaluate)

    exit_code = E.main(["checkpoint", "--quick", "--require-exit-gate"])
    report = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert report["evaluation_profile"] == "quick"
    assert report["summary"]["coverage_complete"] is True
    assert report["summary"]["sample_sufficiency"][
        "all_gate_samples_sufficient"
    ] is False
    assert report["stage7_exit_gate"]["gameplay"] is False
    assert report["stage7_exit_gate"]["passed"] is False


def test_bundled_expander_mirror_uses_deterministic_frozen_tie_breaks():
    frame = W.WireFrame(
        type_grid=jnp.full((3, 3), W.TYPE_PLAIN, dtype=jnp.int32),
        owner_grid=jnp.zeros((3, 3), dtype=jnp.int32)
        .at[1, 1]
        .set(W.OWNER_ME)
        .at[2, 0]
        .set(W.OWNER_ME)
        .at[1, 2]
        .set(W.OWNER_OPP),
        army_grid=jnp.zeros((3, 3), dtype=jnp.int32)
        .at[1, 1]
        .set(5)
        .at[2, 0]
        .set(8),
        turn=jnp.int32(0),
        my_land=jnp.int32(2),
        my_army=jnp.int32(13),
        opp_land=jnp.int32(1),
        opp_army=jnp.int32(0),
    )

    action = E._bundled_expander_action(frame, jnp.asarray([3, 3]))

    np.testing.assert_array_equal(action, [0, 1, 1, 3, 0])


def test_bundled_expander_matches_python_agent_over_random_frames():
    rng = np.random.default_rng(20260804)

    for frame_index in range(4_000):
        height = int(rng.integers(2, 22))
        width = int(rng.integers(2, 22))
        type_grid = rng.integers(0, 6, size=(height, width), dtype=np.int32)
        owner_grid = rng.integers(0, 3, size=(height, width), dtype=np.int32)
        army_grid = rng.integers(0, 101, size=(height, width), dtype=np.int32)
        if frame_index % 23 == 0:
            owner_grid.fill(W.OWNER_NEUTRAL)
        elif frame_index % 29 == 0:
            army_grid[owner_grid == W.OWNER_ME] = 1
        frame = W.WireFrame(
            type_grid=type_grid,
            owner_grid=owner_grid,
            army_grid=army_grid,
            turn=np.int32(frame_index),
            my_land=np.int32(np.sum(owner_grid == W.OWNER_ME)),
            my_army=np.int32(np.sum(army_grid[owner_grid == W.OWNER_ME])),
            opp_land=np.int32(np.sum(owner_grid == W.OWNER_OPP)),
            opp_army=np.int32(np.sum(army_grid[owner_grid == W.OWNER_OPP])),
        )
        observation = SimpleNamespace(
            H=height,
            W=width,
            turn=int(frame.turn),
            my_land=int(frame.my_land),
            my_army=int(frame.my_army),
            opp_land=int(frame.opp_land),
            opp_army=int(frame.opp_army),
            type_grid=type_grid,
            owner_grid=owner_grid,
            army_grid=army_grid,
        )

        expected = PythonExpander(0, height, width).act(observation)
        actual = tuple(
            map(
                int,
                np.asarray(
                    E._bundled_expander_action(
                        frame, np.asarray([height, width], dtype=np.int32)
                    )
                ),
            )
        )

        assert actual == expected, f"expander mismatch on frame {frame_index}"


def test_play_opening_runs_actor_and_baseline_through_environment(monkeypatch):
    grid = jnp.asarray(
        [
            [1, 0, 0],
            [0, -2, 0],
            [0, 0, 2],
        ],
        dtype=jnp.int32,
    )
    initial = game.create_initial_state(grid)._replace(
        armies=game.create_initial_state(grid).armies.at[0, 0].set(5)
    )
    env = GeneralsEnv(grid_dims=(3, 3), perfect_info=True)
    actor_action = jnp.asarray(
        [P.ENGINE_KIND_MOVE, 0, 0, 3, 0], dtype=jnp.int32
    )
    monkeypatch.setattr(E, "_ACTOR_ACTION", lambda *args: actor_action)

    result = E.play_opening(
        env,
        initial,
        actor_params=None,
        actor_seat=0,
        symmetry=0,
        horizon=1,
    )

    assert result["actor_seat"] == 0
    assert result["symmetry"] == 0
    assert result["new_cells_per_move"] == 1.0
    assert result["pass_rate"] == 0.0
    assert result["reinforcement_rate"] == 0.0
    assert result["land_at_turn"] == {
        "25": 2,
        "50": 2,
        "75": 2,
        "100": 2,
    }
    assert "dimension:3x3" in result["topology"]


def test_evaluate_covers_each_seed_symmetry_and_actor_seat(monkeypatch):
    calls = []

    class FakeEnv:
        def _make_single_state_fixed(self, key, height, width):
            del key
            return height, width

    def fake_play(
        env,
        initial,
        actor_params,
        *,
        actor_seat,
        symmetry,
        horizon,
    ):
        assert isinstance(env, FakeEnv)
        assert actor_params == "actor"
        calls.append((initial, actor_seat, symmetry, horizon))
        height, width = initial
        result = _result(
            0.1, dimension=f"{height}x{width}", symmetry=symmetry
        )
        result["actor_seat"] = actor_seat
        result["symmetry"] = symmetry
        return result

    monkeypatch.setattr(E, "GeneralsEnv", lambda **kwargs: FakeEnv())
    monkeypatch.setattr(E, "play_opening", fake_play)
    monkeypatch.setattr(E.R, "COMPETITION_DIMENSIONS", ((18, 19), (20, 21)))
    bundle = SimpleNamespace(
        run_provenance=SimpleNamespace(initial_seed=1),
        learner_state=SimpleNamespace(actor_params="actor"),
    )

    results = E.evaluate(
        bundle,
        seeds=(2, 3),
        symmetries=(0, 7),
        horizon=80,
    )

    assert len(results) == 2 * 2 * 2 * 2
    assert len(calls) == len(results)
    assert {result["case_id"] for result in results} == {
        "18x19:2",
        "18x19:3",
        "20x21:2",
        "20x21:3",
    }
    assert {result["actor_seat"] for result in results} == {0, 1}
    assert {result["symmetry"] for result in results} == {0, 7}

    with pytest.raises(ValueError, match="held-out seeds"):
        E.evaluate(bundle, seeds=(1,), symmetries=(0,), horizon=80)


def _checkpoint_stub(environment_steps, *, seed=7, config="ppo", curriculum=None):
    if curriculum is None:
        curriculum = {"enabled": True, "stage": 7}
    return SimpleNamespace(
        run_provenance=("run", seed),
        config=config,
        curriculum_state=curriculum,
        learner_state=SimpleNamespace(
            environment_steps=jnp.asarray(
                [environment_steps, 0], dtype=jnp.uint32
            )
        ),
    )


def test_retention_reference_must_share_lineage_and_be_strictly_earlier():
    current = _checkpoint_stub(20)
    reference = _checkpoint_stub(10)

    assert E._validate_retention_reference(current, reference) == (20, 10)

    with pytest.raises(ValueError, match="strictly earlier"):
        E._validate_retention_reference(current, _checkpoint_stub(20))
    with pytest.raises(ValueError, match="run provenance"):
        E._validate_retention_reference(
            current, _checkpoint_stub(10, seed=8)
        )
    with pytest.raises(ValueError, match="PPO config"):
        E._validate_retention_reference(
            current, _checkpoint_stub(10, config="different")
        )
    with pytest.raises(ValueError, match="curriculum state"):
        E._validate_retention_reference(
            current,
            _checkpoint_stub(10, curriculum={"enabled": False, "stage": 6}),
        )


def test_retention_summary_reports_pass_erasure_and_undersampling():
    count = E.MIN_INDEPENDENT_BOARDS_PER_GATE_BUCKET
    reference = [
        _result(0.2, case_id=f"18x21:{index}") for index in range(count)
    ]
    retained = [
        _result(0.2, case_id=f"18x21:{index}") for index in range(count)
    ]
    erased = [
        _result(0.0, case_id=f"18x21:{index}") for index in range(count)
    ]

    retention = E._summarize_retention(retained, reference, 0.05)
    erasure = E._summarize_retention(erased, reference, 0.05)
    undersampled = E._summarize_retention(
        retained[:-1], reference[:-1], 0.05
    )

    assert retention["retention_demonstrated"] is True
    assert retention["catastrophic_erasure"] is False
    assert retention["inconclusive"] is False
    assert erasure["retention_demonstrated"] is False
    assert erasure["catastrophic_erasure"] is True
    assert erasure["inconclusive"] is False
    assert undersampled["sample_sufficient"] is False
    assert undersampled["inconclusive"] is True
