"""Fast contract tests for final held-out evaluation evidence."""

from __future__ import annotations

from dataclasses import replace

import copy
import math

import pytest

from competition import action_trace as AT
from training import final_evaluation as E


def _manifest() -> E.HeldOutManifest:
    # Deliberately unsorted input; the manifest owns canonical order.
    return E.HeldOutManifest(
        name="stage12-final-v1",
        cases=(
            E.BoardCase(902, 21, 18),
            E.BoardCase(900, 18, 18),
            E.BoardCase(901, 18, 21),
        ),
    )


def _opponents() -> tuple[E.OpponentSpec, ...]:
    return (
        E.OpponentSpec("expander", E.CATEGORY_BUNDLED),
        E.OpponentSpec("latest-champion", E.CATEGORY_LATEST),
        E.OpponentSpec("protected-001", E.CATEGORY_PROTECTED),
        E.OpponentSpec("exploiter-001", E.CATEGORY_EXPLOITER),
        E.OpponentSpec("hard-topology", E.CATEGORY_HARD),
        E.OpponentSpec(E.ABLATION_NO_BUILD, E.CATEGORY_ABLATION),
        E.OpponentSpec(E.ABLATION_NO_TACTICAL, E.CATEGORY_ABLATION),
        E.OpponentSpec(E.ABLATION_NO_ENSEMBLE, E.CATEGORY_ABLATION),
    )


def _config(**overrides) -> E.EvaluationConfig:
    values = {
        "candidate_id": "champion-v1",
        "opponents": _opponents(),
        "minimum_baseline_ids": ("expander", "hard-topology"),
        "minimum_independent_boards": 3,
        "minimum_baseline_margin": 0.0,
        "minimum_cpp_board_pairs": 2,
        "bootstrap_resamples": 127,
        "bootstrap_seed": 20260805,
    }
    values.update(overrides)
    return E.EvaluationConfig(**values)


def _evidence(**overrides) -> E.SeedEvidence:
    domains = {
        "training": (1, 2),
        "curriculum": (3, 4),
        "hard_mining": (5, 6),
        "model_selection": (7, 8),
    }
    domains.update(overrides)
    return E.SeedEvidence.from_mapping(domains)


def _jax_records(
    manifest: E.HeldOutManifest,
    config: E.EvaluationConfig,
    *,
    profile: str = E.PROFILE_FULL,
) -> list[E.JaxGameRecord]:
    boards = {case.board_key: case for case in manifest.cases}
    records = []
    for board_key, opponent_id, seat in E.expected_jax_case_keys(
        manifest, config, profile
    ):
        records.append(
            E.JaxGameRecord(
                config.candidate_id,
                opponent_id,
                boards[board_key],
                seat,
                1,
                100 + seat,
                action_digests=("a" * 64,) * (100 + seat),
            )
        )
    return records


def _passing_records(
    manifest: E.HeldOutManifest, config: E.EvaluationConfig
) -> list[E.JaxGameRecord | E.CppGameRecord]:
    jax_records = _jax_records(manifest, config)
    records: list[E.JaxGameRecord | E.CppGameRecord] = list(jax_records)
    # Two complete board/opponent pairs meet the explicit C++ minimum.
    for reference in jax_records:
        if (
            reference.opponent_id == "expander"
            and reference.board in manifest.cases[:2]
        ):
            records.append(
                E.CppGameRecord(
                    reference.candidate_id,
                    reference.opponent_id,
                    reference.board,
                    reference.candidate_seat,
                    reference.score,
                    reference.turns,
                    action_digests=reference.action_digests,
                )
            )
    return records


def test_manifest_is_explicit_canonical_and_versioned():
    manifest = _manifest()
    assert manifest.board_keys == tuple(sorted(manifest.board_keys))
    assert manifest.to_dict()["cases"][0] == {
        "seed": 900,
        "height": 18,
        "width": 18,
    }
    assert E.HeldOutManifest.from_dict(manifest.to_dict()) == manifest
    assert manifest.sha256 == E.canonical_sha256(manifest.to_dict())

    with pytest.raises(ValueError, match="height"):
        E.BoardCase(1, 17, 21)
    with pytest.raises(ValueError, match="duplicates"):
        E.HeldOutManifest("duplicate", ((1, 18, 18), (1, 18, 18)))
    with pytest.raises(ValueError, match="one independent seed per board"):
        E.HeldOutManifest("correlated", ((1, 18, 18), (1, 19, 19)))


def test_seed_evidence_requires_every_domain_and_rejects_duplicates_and_overlap():
    with pytest.raises(ValueError, match="missing required domains"):
        E.SeedEvidence.from_mapping(
            {"training": (), "curriculum": (), "hard_mining": ()}
        )
    with pytest.raises(ValueError, match="duplicate seeds"):
        _evidence(training=(1, 1))
    with pytest.raises(ValueError, match="overlap seed domain curriculum"):
        _evidence(curriculum=(3, 900)).validate_disjoint(_manifest())
    assert _evidence().validate_disjoint(_manifest())["disjoint"]
    empty = _evidence(training=()).validate_disjoint(_manifest())
    assert empty["empty_required_domains"] == ["training"]
    assert not empty["required_domains_nonempty"]


def test_opponent_categories_and_exact_ablations_fail_closed():
    with pytest.raises(ValueError, match="missing opponent categories"):
        E.EvaluationConfig(
            candidate_id="candidate",
            opponents=tuple(
                opponent
                for opponent in _opponents()
                if opponent.category != E.CATEGORY_HARD
            ),
            minimum_baseline_ids=("expander",),
        )
    with pytest.raises(ValueError, match="ablations must be exactly|ablation opponents"):
        E.EvaluationConfig(
            candidate_id="candidate",
            opponents=tuple(
                opponent
                for opponent in _opponents()
                if opponent.opponent_id != E.ABLATION_NO_ENSEMBLE
            ),
            minimum_baseline_ids=("expander",),
        )
    with pytest.raises(ValueError, match="cannot be minimum baselines"):
        _config(minimum_baseline_ids=(E.ABLATION_NO_BUILD,))


def test_full_report_has_exact_coverage_but_toy_policy_cannot_pass_and_reports_required_buckets():
    manifest = _manifest()
    config = _config()
    report = E.build_evaluation_document(
        manifest,
        config,
        _evidence(),
        _passing_records(manifest, config),
    )

    assert not report["gates"]["passed"]
    assert report["coverage"]["jax"]["exact"]
    assert not report["final_policy_lock"]["passed"]
    assert not report["gates"]["final_policy_lock"]
    assert report["coverage"]["cpp"]["complete_board_opponent_pairs"] == 2
    assert report["summaries"]["jax"]["overall"]["games"] == (
        len(manifest.cases) * len(config.opponents) * 2
    )
    assert report["summaries"]["jax"]["overall"]["wins"] == report[
        "summaries"
    ]["jax"]["overall"]["games"]
    assert report["summaries"]["jax"]["seats"]["0"]["mean_turns"] == 100.0
    assert report["summaries"]["jax"]["seats"]["1"]["mean_turns"] == 101.0
    assert set(report["summaries"]["jax"]["dimensions"]) == {
        "18x18",
        "18x21",
        "21x18",
    }
    baseline_rows = report["minimum_baseline_gate"]["opponents"]
    assert len(baseline_rows) == len(config.opponents)
    required = [item for item in baseline_rows if item["policy"] == "required"]
    assert [item["opponent_id"] for item in required] == ["expander"]
    assert all(item["passed"] for item in required)
    hard = next(item for item in baseline_rows if item["opponent_id"] == "hard-topology")
    assert hard["selected"]
    assert hard["policy"] == "report_only"
    assert hard["passed"] is None


def test_realistic_full_report_stays_below_one_megabyte_without_turn_digests():
    manifest = E.HeldOutManifest(
        "compact-stage12",
        tuple(E.BoardCase(10_000 + index, 18, 18) for index in range(32)),
    )
    bundled = ("expander", "harvester", "hunter", "pass", "random")
    opponents = (
        *(E.OpponentSpec(name, E.CATEGORY_BUNDLED) for name in bundled),
        E.OpponentSpec("latest", E.CATEGORY_LATEST),
        E.OpponentSpec("protected", E.CATEGORY_PROTECTED),
        E.OpponentSpec("exploiter", E.CATEGORY_EXPLOITER),
        E.OpponentSpec("hard", E.CATEGORY_HARD),
        E.OpponentSpec(E.ABLATION_NO_BUILD, E.CATEGORY_ABLATION),
        E.OpponentSpec(E.ABLATION_NO_TACTICAL, E.CATEGORY_ABLATION),
        E.OpponentSpec(E.ABLATION_NO_ENSEMBLE, E.CATEGORY_ABLATION),
    )
    config = E.EvaluationConfig(
        "candidate",
        opponents,
        (*bundled, "latest"),
        minimum_independent_boards=32,
        minimum_cpp_board_pairs=32,
        bootstrap_resamples=1,
    )
    detailed_trace = ("a" * 64,) * E.TURN_LIMIT
    trace_root = AT.action_trace_sha256(detailed_trace)
    records = []
    for board_index, board in enumerate(manifest.cases):
        for opponent in opponents:
            for seat in (0, 1):
                kwargs = (
                    {"action_digests": detailed_trace}
                    if board_index == 0
                    and opponent.opponent_id == bundled[0]
                    and seat == 0
                    else {"action_trace_sha256": trace_root}
                )
                records.append(
                    E.JaxGameRecord(
                        "candidate",
                        opponent.opponent_id,
                        board,
                        seat,
                        1,
                        E.TURN_LIMIT,
                        **kwargs,
                    )
                )
        for seat in (0, 1):
            records.append(
                E.CppGameRecord(
                    "candidate",
                    "latest",
                    board,
                    seat,
                    1,
                    E.TURN_LIMIT,
                    action_trace_sha256=trace_root,
                )
            )
    report = E.build_evaluation_document(
        manifest, config, _evidence(), records
    )
    payload = E.canonical_json_bytes(report)

    assert b'"action_digests"' not in payload
    assert payload.count(b'"action_trace_sha256"') == len(records)
    assert len(payload) < 1_000_000


def test_final_policy_lock_accepts_only_stricter_or_equal_full_policy():
    bundled_ids = ("expander", "harvester", "hunter", "pass", "random")
    selected_baselines = (
        *bundled_ids,
        "latest-champion",
        "protected-001",
    )
    exact = _config(
        opponents=(
            *_opponents(),
            E.OpponentSpec("harvester", E.CATEGORY_BUNDLED),
            E.OpponentSpec("hunter", E.CATEGORY_BUNDLED),
            E.OpponentSpec("pass", E.CATEGORY_BUNDLED),
            E.OpponentSpec("random", E.CATEGORY_BUNDLED),
        ),
        minimum_baseline_ids=selected_baselines,
        minimum_independent_boards=E.FINAL_MINIMUM_INDEPENDENT_BOARDS,
        minimum_cpp_board_pairs=E.FINAL_MINIMUM_CPP_BOARD_PAIRS,
        bootstrap_resamples=E.FINAL_MINIMUM_BOOTSTRAP_RESAMPLES,
        minimum_baseline_margin=E.FINAL_MINIMUM_BASELINE_MARGIN,
        maximum_cpp_first_reply_ms=E.FINAL_MAXIMUM_CPP_FIRST_REPLY_MS,
        maximum_cpp_steady_p99_ms=E.FINAL_MAXIMUM_CPP_STEADY_P99_MS,
    )
    assert E.final_policy_lock_report(exact)["passed"]

    stricter = replace(
        exact,
        minimum_independent_boards=64,
        minimum_cpp_board_pairs=64,
        bootstrap_resamples=20_000,
        minimum_baseline_margin=0.05,
        maximum_cpp_first_reply_ms=9_000.0,
        maximum_cpp_steady_p99_ms=50.0,
    )
    assert E.final_policy_lock_report(stricter)["passed"]

    no_checkpoint_baseline = E.final_policy_lock_report(
        replace(exact, minimum_baseline_ids=bundled_ids)
    )
    assert no_checkpoint_baseline["checks"]["all_bundled_minimum_baselines"]
    assert not no_checkpoint_baseline["checks"][
        "latest_or_protected_minimum_baseline"
    ]
    assert not no_checkpoint_baseline["checks"][
        "selected_minimum_baseline_suite"
    ]
    assert not no_checkpoint_baseline["passed"]

    missing_bundled = E.final_policy_lock_report(
        replace(
            exact,
            minimum_baseline_ids=tuple(
                baseline
                for baseline in exact.minimum_baseline_ids
                if baseline != "pass"
            ),
        )
    )
    assert missing_bundled["required_bundled_minimum_baseline_ids"] == [
        "expander",
        "harvester",
        "hunter",
        "pass",
        "random",
    ]
    assert missing_bundled["missing_bundled_minimum_baseline_ids"] == ["pass"]
    assert missing_bundled[
        "selected_latest_or_protected_minimum_baseline_ids"
    ] == ["latest-champion", "protected-001"]
    assert not missing_bundled["checks"]["all_bundled_minimum_baselines"]
    assert not missing_bundled["checks"]["selected_minimum_baseline_suite"]
    assert not missing_bundled["passed"]

    complete_suite = E.final_policy_lock_report(exact)
    assert complete_suite["checks"]["selected_minimum_baseline_suite"]
    assert complete_suite["passed"]

    pass_only_opponents = tuple(
        E.OpponentSpec("pass", E.CATEGORY_BUNDLED)
        if opponent.category == E.CATEGORY_BUNDLED
        else opponent
        for opponent in _opponents()
    )
    pass_only = E.final_policy_lock_report(
        _config(
            opponents=pass_only_opponents,
            minimum_baseline_ids=("pass", "latest-champion"),
            minimum_independent_boards=E.FINAL_MINIMUM_INDEPENDENT_BOARDS,
            minimum_cpp_board_pairs=E.FINAL_MINIMUM_CPP_BOARD_PAIRS,
            bootstrap_resamples=E.FINAL_MINIMUM_BOOTSTRAP_RESAMPLES,
        )
    )
    assert pass_only["required_bundled_opponent_count"] == len(bundled_ids)
    assert not pass_only["checks"]["complete_bundled_opponent_catalog"]
    assert not pass_only["checks"]["selected_minimum_baseline_suite"]
    assert not pass_only["passed"]

    arbitrary_ids = tuple(f"bundled-{index}" for index in range(5))
    arbitrary = E.final_policy_lock_report(
        replace(
            exact,
            opponents=(
                *(
                    E.OpponentSpec(opponent_id, E.CATEGORY_BUNDLED)
                    for opponent_id in arbitrary_ids
                ),
                *(
                    opponent
                    for opponent in exact.opponents
                    if opponent.category != E.CATEGORY_BUNDLED
                ),
            ),
            minimum_baseline_ids=(*arbitrary_ids, "latest-champion"),
        )
    )
    assert arbitrary["missing_bundled_catalog_ids"] == sorted(bundled_ids)
    assert arbitrary["unexpected_bundled_catalog_ids"] == sorted(arbitrary_ids)
    assert not arbitrary["checks"]["complete_bundled_opponent_catalog"]
    assert not arbitrary["passed"]

    weakened_values = {
        "minimum_independent_boards": 31,
        "minimum_cpp_board_pairs": 31,
        "bootstrap_resamples": 9_999,
        "minimum_baseline_margin": -0.01,
        "maximum_cpp_first_reply_ms": 10_000.1,
        "maximum_cpp_steady_p99_ms": 100.1,
    }
    for field, value in weakened_values.items():
        policy = E.final_policy_lock_report(replace(exact, **{field: value}))
        assert not policy["checks"][field]
        assert not policy["passed"]


def test_selected_baseline_suite_and_empty_seed_domain_policy():
    manifest = _manifest()
    pass_only = _config(minimum_baseline_ids=("expander",))
    report = E.build_evaluation_document(
        manifest,
        pass_only,
        _evidence(),
        _passing_records(manifest, pass_only),
    )
    assert report["minimum_baseline_gate"]["passed"]
    assert report["final_policy_lock"]["selected_gated_minimum_baseline_ids"] == [
        "expander"
    ]
    assert not report["final_policy_lock"]["selected_report_only_opponent_ids"]
    assert not report["gates"]["final_policy_lock"]
    assert not report["gates"]["passed"]

    empty_seed_report = E.build_evaluation_document(
        manifest,
        _config(),
        _evidence(training=()),
        _passing_records(manifest, _config()),
    )
    assert empty_seed_report["seed_disjointness"]["disjoint"]
    assert not empty_seed_report["gates"]["seed_domains_nonempty"]
    assert not empty_seed_report["gates"]["passed"]


def test_minimum_baselines_use_category_thresholds_and_report_every_opponent():
    config = _config(
        minimum_baseline_ids=(
            "expander",
            "latest-champion",
            "protected-001",
            "exploiter-001",
            "hard-topology",
        )
    )
    lows = {
        "expander": 0.01,
        "latest-champion": -0.049,
        "protected-001": -0.051,
        "exploiter-001": -1.0,
        "hard-topology": -1.0,
        E.ABLATION_NO_BUILD: -1.0,
        E.ABLATION_NO_TACTICAL: -1.0,
        E.ABLATION_NO_ENSEMBLE: -1.0,
    }
    summary = {
        "opponents": [
            {
                "opponent_id": opponent.opponent_id,
                "score_ci": {
                    "independent_boards": config.minimum_independent_boards,
                    "low": lows[opponent.opponent_id],
                },
            }
            for opponent in config.opponents
        ]
    }

    report = E._minimum_baseline_report(summary, config)
    rows = {item["opponent_id"]: item for item in report["opponents"]}
    assert set(rows) == {opponent.opponent_id for opponent in config.opponents}
    assert rows["expander"]["margin"] == 0.0
    assert rows["expander"]["passed"]
    assert rows["latest-champion"]["margin"] == -0.05
    assert rows["latest-champion"]["passed"]
    assert rows["protected-001"]["margin"] == -0.05
    assert not rows["protected-001"]["passed"]
    assert not report["passed"]
    for opponent_id in ("exploiter-001", "hard-topology"):
        assert rows[opponent_id]["policy"] == "report_only"
        assert rows[opponent_id]["margin"] is None
        assert rows[opponent_id]["passed"] is None

    selected = replace(
        config,
        minimum_baseline_ids=("expander", "latest-champion"),
    )
    assert E._minimum_baseline_report(summary, selected)["passed"]


def test_summarize_records_rejects_unconfigured_opponent_ids():
    manifest = _manifest()
    config = _config()
    unknown = replace(
        _jax_records(manifest, config)[0],
        opponent_id="not-configured",
    )
    with pytest.raises(ValueError, match="unconfigured opponents.*not-configured"):
        E.summarize_records((unknown,), config, runner=E.RUNNER_JAX)


def test_duplicate_missing_unexpected_and_unpaired_cpp_rows_are_detected():
    manifest = _manifest()
    config = _config()
    records = _passing_records(manifest, config)
    with pytest.raises(ValueError, match="duplicate evaluation rows"):
        E.build_evaluation_document(
            manifest, config, _evidence(), (*records, records[0])
        )

    missing = E.build_evaluation_document(
        manifest,
        config,
        _evidence(),
        tuple(record for record in records if record != records[0]),
    )
    assert not missing["coverage"]["jax"]["exact"]
    assert missing["coverage"]["jax"]["missing"]
    assert not missing["gates"]["passed"]

    jax_records = _jax_records(manifest, config)
    reference = jax_records[0]
    outside = E.JaxGameRecord(
        config.candidate_id,
        reference.opponent_id,
        E.BoardCase(999, 19, 19),
        reference.candidate_seat,
        reference.score,
        reference.turns,
        action_digests=reference.action_digests,
    )
    unexpected = E.build_evaluation_document(
        manifest, config, _evidence(), (*jax_records, outside)
    )
    assert unexpected["coverage"]["jax"]["unexpected"]
    assert not unexpected["gates"]["passed"]

    lone_cpp = E.CppGameRecord(
        reference.candidate_id,
        reference.opponent_id,
        reference.board,
        0,
        reference.score,
        reference.turns,
    )
    unpaired = E.build_evaluation_document(
        manifest, config, _evidence(), (*jax_records, lone_cpp)
    )
    assert unpaired["coverage"]["cpp"]["incomplete_pairs"]
    assert not unpaired["gates"]["exact_cpp_paired_subset"]


def test_cpp_rows_gate_on_compact_trace_hash_and_sidecar_localizes_first_turn():
    manifest = _manifest()
    config = _config(minimum_cpp_board_pairs=1)
    jax_records = _jax_records(manifest, config)
    references = [
        row
        for row in jax_records
        if row.board == manifest.cases[0] and row.opponent_id == "expander"
    ]
    cpp = [
        E.CppGameRecord(
            row.candidate_id,
            row.opponent_id,
            row.board,
            row.candidate_seat,
            -1 if row.candidate_seat == 0 else row.score,
            row.turns,
            action_digests=(
                (("f" * 64,) + row.action_digests[1:])
                if row.candidate_seat == 0
                else row.action_digests
            ),
        )
        for row in references
    ]
    report = E.build_evaluation_document(
        manifest, config, _evidence(), (*jax_records, *cpp)
    )
    mismatch = report["coverage"]["cpp"]["jax_action_parity_mismatches"][0]
    assert mismatch["reason"] == "action_trace_mismatch"
    assert mismatch["jax_action_trace_sha256"] == references[0].action_trace_sha256
    assert mismatch["cpp_action_trace_sha256"] == cpp[0].action_trace_sha256
    assert "action_digests" not in report["records"][0]

    localization = AT.localize_action_trace_mismatches(
        (AT.action_trace_entry_from_record(references[0]),),
        (AT.action_trace_entry_from_record(cpp[0]),),
    )[0]
    assert localization["reason"] == "action_mismatch"
    assert localization["first_divergent_turn"] == 0
    assert localization["jax_action_sha256"] == "a" * 64
    assert localization["cpp_action_sha256"] == "f" * 64
    assert report["coverage"]["cpp"]["jax_outcome_differences"]
    assert not report["gates"]["cpp_jax_action_parity"]


def test_terminal_outcome_differences_are_diagnostic_when_actions_agree():
    manifest = _manifest()
    config = _config(minimum_cpp_board_pairs=1)
    jax_records = _jax_records(manifest, config)
    references = [
        row
        for row in jax_records
        if row.board == manifest.cases[0] and row.opponent_id == "expander"
    ]
    cpp = [
        E.CppGameRecord(
            row.candidate_id,
            row.opponent_id,
            row.board,
            row.candidate_seat,
            -row.score,
            row.turns,
            action_digests=row.action_digests,
        )
        for row in references
    ]
    report = E.build_evaluation_document(
        manifest, config, _evidence(), (*jax_records, *cpp)
    )
    assert report["coverage"]["cpp"]["jax_action_parity_exact"]
    assert report["gates"]["cpp_jax_action_parity"]
    assert not report["coverage"]["cpp"]["jax_outcome_exact"]
    assert report["coverage"]["cpp"]["jax_outcome_differences"]


def test_missing_action_trace_fails_closed():
    manifest = _manifest()
    config = _config(minimum_cpp_board_pairs=1)
    jax_records = _jax_records(manifest, config)
    references = [
        row
        for row in jax_records
        if row.board == manifest.cases[0] and row.opponent_id == "expander"
    ]
    cpp = [
        E.CppGameRecord(
            row.candidate_id,
            row.opponent_id,
            row.board,
            row.candidate_seat,
            row.score,
            row.turns,
        )
        for row in references
    ]
    report = E.build_evaluation_document(
        manifest, config, _evidence(), (*jax_records, *cpp)
    )
    assert {
        item["reason"]
        for item in report["coverage"]["cpp"]["jax_action_parity_mismatches"]
    } == {"missing_cpp_action_trace"}
    assert not report["gates"]["cpp_jax_action_parity"]


def test_missing_jax_trace_outside_cpp_subset_fails_closed():
    manifest = _manifest()
    config = _config()
    records = _passing_records(manifest, config)
    target = next(
        row
        for row in records
        if row.runner == E.RUNNER_JAX and row.opponent_id == "hard-topology"
    )
    records[records.index(target)] = replace(
        target, action_trace_sha256="", action_digests=()
    )
    report = E.build_evaluation_document(
        manifest, config, _evidence(), records
    )

    assert report["coverage"]["jax"]["exact"]
    assert report["coverage"]["jax"]["missing_action_traces"]
    assert not report["gates"]["jax_action_traces_complete"]
    assert not report["gates"]["passed"]


def test_cpp_runtime_faults_eof_and_latency_are_final_gates():
    manifest = _manifest()
    config = _config(minimum_cpp_board_pairs=1)
    jax_records = _jax_records(manifest, config)
    references = [
        row
        for row in jax_records
        if row.board == manifest.cases[0] and row.opponent_id == "expander"
    ]
    cpp = [
        E.CppGameRecord(
            row.candidate_id,
            row.opponent_id,
            row.board,
            row.candidate_seat,
            row.score,
            row.turns,
            protocol_faults=1 if row.candidate_seat == 0 else 0,
            illegal_actions=1 if row.candidate_seat == 0 else 0,
            forfeited=row.candidate_seat == 0,
            clean_eof=row.candidate_seat != 0,
            first_reply_ms=10_001.0 if row.candidate_seat == 0 else 10.0,
            steady_p99_ms=101.0 if row.candidate_seat == 0 else 25.0,
            action_digests=row.action_digests,
        )
        for row in references
    ]
    report = E.build_evaluation_document(
        manifest, config, _evidence(), (*jax_records, *cpp)
    )
    unsafe = report["coverage"]["cpp"]["unsafe_runtime_rows"]
    assert unsafe[0]["failures"] == [
        "protocol_faults",
        "illegal_actions",
        "forfeited",
        "unclean_eof",
        "first_reply_deadline",
        "steady_p99_deadline",
    ]
    assert not report["gates"]["cpp_runtime_safe"]
    assert not report["gates"]["passed"]


def test_board_cluster_bootstrap_is_deterministic_and_does_not_count_seats():
    first = E.bootstrap_score_ci(
        (0.25, -0.5, 1.0), resamples=257, seed=77, label="fixture"
    )
    second = E.bootstrap_score_ci(
        (0.25, -0.5, 1.0), resamples=257, seed=77, label="fixture"
    )
    assert first == second
    assert first["independent_boards"] == 3
    assert E.bootstrap_score_ci(
        (0.1, 0.2, 0.3),
        resamples=257,
        seed=77,
        label="fixture-generic",
    ) == {
        "method": "deterministic_board_cluster_percentile_bootstrap",
        "confidence": 0.95,
        "independent_boards": 3,
        "resamples": 257,
        "seed": 77,
        "derived_seed": 1920928856048755222,
        "mean": 0.19999999999999998,
        "low": 0.13333333333333333,
        "high": 0.3,
    }
    cache_before = E._bootstrap_score_statistics.cache_info()
    E.bootstrap_score_ci(
        (0.25, -0.5, 1.0), resamples=257, seed=77, label="fixture"
    )
    cache_after = E._bootstrap_score_statistics.cache_info()
    assert cache_after.hits == cache_before.hits + 1

    manifest = _manifest()
    config = _config(minimum_baseline_ids=("expander",))
    records = _jax_records(manifest, config)
    changed = []
    for record in records:
        if record.opponent_id == "expander":
            # Each board's two-seat cluster is exactly zero.
            score = 1 if record.candidate_seat == 0 else -1
            record = E.JaxGameRecord(
                record.candidate_id,
                record.opponent_id,
                record.board,
                record.candidate_seat,
                score,
                record.turns,
            )
        changed.append(record)
    reference = next(row for row in changed if row.opponent_id == "expander")
    cpp = [
        E.CppGameRecord(
            row.candidate_id,
            row.opponent_id,
            row.board,
            row.candidate_seat,
            row.score,
            row.turns,
            action_digests=row.action_digests,
        )
        for row in changed
        if row.opponent_id == "expander" and row.board in manifest.cases[:2]
    ]
    report = E.build_evaluation_document(
        manifest, config, _evidence(), (*changed, *cpp)
    )
    expander = next(
        item
        for item in report["summaries"]["jax"]["opponents"]
        if item["opponent_id"] == reference.opponent_id
    )
    assert expander["score_ci"]["independent_boards"] == len(manifest.cases)
    assert expander["score_ci"]["mean"] == 0.0
    assert expander["score_ci"]["low"] == 0.0
    assert expander["score_ci"]["high"] == 0.0
    assert not report["gates"]["minimum_baselines"]


def _scalar_bootstrap_score_statistics(
    values: tuple[float, ...],
    resamples: int,
    seed: int,
    label: str,
) -> tuple[float, float, float, int]:
    """Reference the specified scalar SplitMix64 bootstrap exactly."""

    count = len(values)
    derived_seed = E._derived_bootstrap_seed(seed, label)
    random = E._SplitMix64(derived_seed)
    samples = [
        math.fsum(values[random.next() % count] for _ in range(count)) / count
        for _ in range(resamples)
    ]
    samples.sort()
    return (
        math.fsum(values) / count,
        E._percentile(samples, 0.025),
        E._percentile(samples, 0.975),
        derived_seed,
    )


def test_vectorized_bootstrap_matches_scalar_splitmix_stream_for_both_paths():
    resamples = 509
    seed = 0xBAD5EED
    exact_half_scores = (-1.0, -0.5, 0.0, 1.5, 2.0)
    generic_scores = (0.1, -0.25, math.nextafter(0.3, 1.0), 0.7)

    assert E._bootstrap_score_statistics(
        exact_half_scores, resamples, seed, "scalar-fast-path"
    ) == _scalar_bootstrap_score_statistics(
        exact_half_scores, resamples, seed, "scalar-fast-path"
    )
    assert E._bootstrap_score_statistics(
        generic_scores, resamples, seed, "scalar-generic-path"
    ) == _scalar_bootstrap_score_statistics(
        generic_scores, resamples, seed, "scalar-generic-path"
    )


def test_quick_profile_has_exact_bounded_scope_but_can_never_pass():
    manifest = _manifest()
    config = _config(minimum_independent_boards=1, minimum_cpp_board_pairs=1)
    jax_records = _jax_records(manifest, config, profile=E.PROFILE_QUICK)
    reference = next(row for row in jax_records if row.opponent_id == "expander")
    cpp = tuple(
        E.CppGameRecord(
            row.candidate_id,
            row.opponent_id,
            row.board,
            row.candidate_seat,
            row.score,
            row.turns,
        )
        for row in jax_records
        if row.opponent_id == reference.opponent_id
    )
    report = E.build_evaluation_document(
        manifest,
        config,
        _evidence(),
        (*jax_records, *cpp),
        profile=E.PROFILE_QUICK,
    )
    assert report["coverage"]["jax"]["exact"]
    assert not report["gates"]["full_profile"]
    assert not report["gates"]["passed"]


def test_canonical_document_round_trip_hash_and_tamper_detection():
    manifest = _manifest()
    config = _config()
    document = E.build_evaluation_document(
        manifest,
        config,
        _evidence(),
        _passing_records(manifest, config),
    )
    assert E.validate_evaluation_document(document) == document
    assert E.evaluation_document_sha256(document) == E.canonical_sha256(document)

    tampered = copy.deepcopy(document)
    tampered["summaries"]["jax"]["overall"]["wins"] -= 1
    with pytest.raises(ValueError, match="does not match raw evidence"):
        E.validate_evaluation_document(tampered)

    tampered = copy.deepcopy(document)
    tampered["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="manifest SHA-256 mismatch"):
        E.validate_evaluation_document(tampered)

    tampered = copy.deepcopy(document)
    tampered["records"][0]["board_key"] = "18x18:wrong"
    with pytest.raises(ValueError, match="board_key mismatch"):
        E.validate_evaluation_document(tampered)
