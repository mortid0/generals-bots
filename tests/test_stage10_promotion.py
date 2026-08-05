import copy
import math

import pytest

from training import promotion as PR


MANIFEST_SHA256 = (
    "5c28675b92f93f58d2bd75b6467f2c86f863ceb2dd7ee3982891fdc0812bfa76"
)
SEED_EVIDENCE = {
    "training": (100, 101),
    "hard_mining": (200, 201),
}


def _manifest(*, seeds=(1, 2)):
    return PR.PromotionSeedManifest(
        name="stage10-held-out-v1",
        seeds=seeds,
        dimensions=((18, 18),),
    )


def _config(*, archive_count=8, protected=()):
    return PR.PromotionConfig.from_categories(
        latest=("latest-self",),
        archive=tuple(f"archive-{index}" for index in range(archive_count)),
        scripts=("expander",),
        protected=protected,
        min_independent_boards=2,
    )


def test_production_board_default_is_32_but_small_fixtures_are_explicit():
    production = PR.PromotionConfig.from_categories(
        latest=("latest-self",),
        archive=tuple(f"archive-{index}" for index in range(8)),
        scripts=("expander",),
    )
    assert PR.MIN_PRODUCTION_INDEPENDENT_BOARDS == 32
    assert production.min_independent_boards == 32
    assert _config().min_independent_boards == 2


def _results(
    manifest,
    config,
    *,
    candidate_id="candidate",
    regressions=None,
):
    regressions = {} if regressions is None else regressions
    results = []
    for opponent in config.opponents:
        for dimension in manifest.dimensions:
            for seed in manifest.seeds:
                for seat in (0, 1):
                    if opponent.category == PR.CATEGORY_LATEST:
                        candidate_score = 1.0
                        incumbent_score = None
                    else:
                        candidate_score, incumbent_score = regressions.get(
                            opponent.opponent_id, (0.0, 0.0)
                        )
                    results.append(
                        PR.MatchupResult(
                            candidate_id=candidate_id,
                            opponent_id=opponent.opponent_id,
                            opponent_category=opponent.category,
                            seed=seed,
                            dimension=dimension,
                            candidate_seat=seat,
                            candidate_score=candidate_score,
                            incumbent_score=incumbent_score,
                            turns=100 + seed + seat,
                        )
                    )
    return results


def _full_report(*, archive_count=8, protected=(), regressions=None, **kwargs):
    manifest = _manifest()
    config = _config(archive_count=archive_count, protected=protected)
    report = PR.build_promotion_report(
        "candidate",
        manifest,
        _results(manifest, config, regressions=regressions),
        config,
        other_seed_sets=SEED_EVIDENCE,
        **kwargs,
    )
    return report, manifest, config


def test_seed_manifest_is_strict_canonical_hashed_and_disjoint():
    manifest = PR.PromotionSeedManifest(
        name="promotion-v1",
        seeds=(10, 20),
        dimensions=((18, 18), (21, 20)),
    )
    expected_json = (
        '{"dimensions":[[18,18],[21,20]],'
        '"format":"generals-bots.promotion-seeds",'
        '"name":"promotion-v1","seeds":[10,20],"version":1}'
    )
    assert PR.canonical_json(manifest) == expected_json
    assert manifest.sha256 == MANIFEST_SHA256
    assert PR.PromotionSeedManifest.from_dict(manifest.to_dict()) == manifest
    assert manifest.board_count == 4
    assert manifest.board_keys == (
        "18x18:10",
        "18x18:20",
        "21x20:10",
        "21x20:20",
    )

    # Key order cannot affect the canonical digest.
    reversed_items = dict(reversed(tuple(manifest.to_dict().items())))
    assert PR.canonical_sha256(reversed_items) == manifest.sha256

    evidence = PR.validate_seed_disjointness(
        manifest,
        {"training": (1, 2), "hard_mining": (30, 40)},
    )
    assert evidence["disjoint"]
    assert evidence["promotion_seed_count"] == 2
    assert set(evidence["domains"]) == {"hard_mining", "training"}

    with pytest.raises(ValueError, match="overlap seed domain training"):
        PR.validate_seed_disjointness(manifest, {"training": (20,)})
    with pytest.raises(ValueError, match="duplicate seeds"):
        PR.validate_seed_disjointness(manifest, {"training": (1, 1)})
    malformed = manifest.to_dict()
    malformed["extra"] = True
    with pytest.raises(ValueError, match="fields mismatch"):
        PR.PromotionSeedManifest.from_dict(malformed)


def test_matchup_matrix_reports_wld_both_seats_and_board_clusters():
    scores = {
        1: (1.0, -1.0),
        2: (1.0, 0.0),
        3: (0.0, -1.0),
    }
    results = [
        PR.MatchupResult(
            candidate_id="candidate",
            opponent_id="archive-0",
            opponent_category=PR.CATEGORY_ARCHIVE,
            seed=seed,
            dimension=(18, 18),
            candidate_seat=seat,
            candidate_score=scores[seed][seat],
            incumbent_score=0.0,
            turns=10,
        )
        for seed in scores
        for seat in (0, 1)
    ]
    matrix = PR.summarize_matchup_matrix(results)
    opponent = matrix["opponents"][0]

    assert (opponent["wins"], opponent["losses"], opponent["draws"]) == (
        2,
        2,
        2,
    )
    assert opponent["both_seats_present"]
    assert opponent["paired_complete"]
    assert opponent["candidate_score"]["independent_boards"] == 3
    assert opponent["candidate_score"]["mean"] == pytest.approx(0.0)
    assert opponent["paired_delta"]["mean"] == pytest.approx(0.0)

    seat0 = opponent["seats"]["0"]
    seat1 = opponent["seats"]["1"]
    assert (seat0["wins"], seat0["losses"], seat0["draws"]) == (2, 0, 1)
    assert (seat1["wins"], seat1["losses"], seat1["draws"]) == (0, 2, 1)
    assert seat0["candidate_score"]["independent_boards"] == 3
    assert seat1["candidate_score"]["independent_boards"] == 3


def test_quick_incomplete_latest_only_and_small_archive_cannot_promote():
    full, manifest, config = _full_report()
    assert full["gates"]["passed"]

    quick = PR.build_promotion_report(
        "candidate",
        manifest,
        _results(manifest, config),
        config,
        profile=PR.PROFILE_QUICK,
        other_seed_sets=SEED_EVIDENCE,
    )
    assert not quick["gates"]["full_profile"]
    assert not quick["gates"]["passed"]

    incomplete = PR.build_promotion_report(
        "candidate",
        manifest,
        _results(manifest, config),
        config,
        evaluation_complete=False,
        other_seed_sets=SEED_EVIDENCE,
    )
    assert not incomplete["gates"]["full_profile"]
    assert not incomplete["gates"]["passed"]

    too_small, _, _ = _full_report(archive_count=7)
    assert not too_small["gates"]["minimum_archive_population"]
    assert not too_small["gates"]["passed"]

    empty_required_domain = PR.build_promotion_report(
        "candidate",
        manifest,
        _results(manifest, config),
        config,
        other_seed_sets={"training": (100,), "hard_mining": ()},
    )
    assert empty_required_domain["seed_disjointness"][
        "missing_required_domains"
    ] == ["hard_mining"]
    assert not empty_required_domain["gates"]["seed_disjointness_evidenced"]
    assert not empty_required_domain["gates"]["passed"]

    latest_config = PR.PromotionConfig.from_categories(
        latest=("latest-self",),
        archive=(),
        scripts=(),
        min_independent_boards=2,
    )
    latest_only = PR.build_promotion_report(
        "candidate",
        manifest,
        _results(manifest, latest_config),
        latest_config,
        other_seed_sets=SEED_EVIDENCE,
    )
    assert latest_only["gates"]["latest_gate"]
    assert not latest_only["gates"]["archive_gate"]
    assert not latest_only["gates"]["scripts_gate"]
    assert not latest_only["gates"]["passed"]


def test_full_latest_archive_and_scripts_profile_passes_and_is_canonical():
    report, manifest, config = _full_report(
        protected=("archive-0", "expander")
    )
    assert report["coverage"]["exact"]
    assert report["coverage"]["both_seats_complete"]
    assert report["gates"] == {
        "full_profile": True,
        "seed_disjointness_evidenced": True,
        "exact_coverage": True,
        "latest_gate": True,
        "archive_gate": True,
        "scripts_gate": True,
        "minimum_archive_population": True,
        "protected_baseline_nonregression": True,
        "override_audit_clean": True,
        "passed": True,
    }
    assert report["matrix"]["overall"]["games"] == (
        len(config.opponents) * manifest.board_count * 2
    )
    assert report["matrix"]["categories"][PR.CATEGORY_LATEST]["wins"] == 4
    assert report["overrides"]["records"] == []

    PR.validate_promotion_report(report)
    digest = PR.promotion_report_sha256(report)
    assert len(digest) == 64
    assert digest == PR.canonical_sha256(report)
    assert PR.canonical_json(report) == PR.canonical_json(
        copy.deepcopy(report)
    )


def test_protected_regression_needs_one_scoped_auditable_override():
    regression = {"archive-0": (-1.0, 1.0)}
    blocked, manifest, config = _full_report(
        protected=("archive-0",),
        regressions=regression,
    )
    assert not blocked["gates"]["archive_gate"]
    assert not blocked["gates"]["protected_baseline_nonregression"]
    assert not blocked["gates"]["passed"]

    override = PR.PromotionOverride(
        override_id="risk-acceptance-001",
        opponent_category=PR.CATEGORY_ARCHIVE,
        opponent_id="archive-0",
        reason="Accepted opening tradeoff after manual replay review",
        approved_by="training-owner",
        approved_at="2026-08-04T12:00:00Z",
        evidence="stage10-report:sha256:abc123",
    )
    accepted = PR.build_promotion_report(
        "candidate",
        manifest,
        _results(manifest, config, regressions=regression),
        config,
        other_seed_sets=SEED_EVIDENCE,
        overrides=(override,),
    )
    assert accepted["gates"]["archive_gate"]
    assert accepted["gates"]["protected_baseline_nonregression"]
    assert accepted["gates"]["passed"]
    assert accepted["overrides"]["used_override_ids"] == [
        "risk-acceptance-001"
    ]
    archive0 = next(
        gate
        for gate in accepted["opponent_gates"]
        if gate["opponent_id"] == "archive-0"
    )
    assert not archive0["measured_passed"]
    assert archive0["effective_passed"]
    assert archive0["reason"] == "explicit_regression_override"

    # A pre-authorized or otherwise unused waiver is not a blanket exemption.
    clean_results = _results(manifest, config)
    unused = PR.build_promotion_report(
        "candidate",
        manifest,
        clean_results,
        config,
        other_seed_sets=SEED_EVIDENCE,
        overrides=(override,),
    )
    assert unused["overrides"]["unused_override_ids"] == [
        "risk-acceptance-001"
    ]
    assert not unused["gates"]["override_audit_clean"]
    assert not unused["gates"]["passed"]

    wrong_scope = dataclasses_replace(
        override,
        override_id="wrong-scope",
        opponent_id="archive-1",
    )
    invalid = PR.build_promotion_report(
        "candidate",
        manifest,
        _results(manifest, config, regressions=regression),
        config,
        other_seed_sets=SEED_EVIDENCE,
        overrides=(wrong_scope,),
    )
    assert invalid["overrides"]["invalid_override_ids"] == ["wrong-scope"]
    assert not invalid["gates"]["override_audit_clean"]
    assert not invalid["gates"]["passed"]


def dataclasses_replace(value, **changes):
    # Keep the test dependency surface explicit instead of importing the whole
    # module solely for one immutable-record replacement.
    fields = value.to_dict()
    fields.update(changes)
    return PR.PromotionOverride.from_dict(fields)


def test_malformed_nonfinite_and_duplicate_results_fail_closed():
    with pytest.raises(ValueError, match="candidate_score must be"):
        PR.MatchupResult(
            "candidate",
            "archive-0",
            PR.CATEGORY_ARCHIVE,
            1,
            (18, 18),
            0,
            0.5,
            0.0,
            1,
        )
    with pytest.raises(ValueError, match="finite"):
        PR.MatchupResult(
            "candidate",
            "archive-0",
            PR.CATEGORY_ARCHIVE,
            1,
            (18, 18),
            0,
            math.nan,
            0.0,
            1,
        )

    valid = PR.MatchupResult(
        "candidate",
        "archive-0",
        PR.CATEGORY_ARCHIVE,
        1,
        (18, 18),
        0,
        0.0,
        0.0,
        1,
    )
    with pytest.raises(ValueError, match="duplicate evaluation records"):
        PR.summarize_matchup_matrix((valid, valid))

    malformed = valid.to_dict()
    malformed["board_key"] = "21x21:999"
    with pytest.raises(ValueError, match="board_key mismatch"):
        PR.MatchupResult.from_dict(malformed)
    missing = valid.to_dict()
    del missing["turns"]
    with pytest.raises(ValueError, match="fields mismatch"):
        PR.MatchupResult.from_dict(missing)

    other_candidate = dataclasses_replace_result(valid, candidate_id="other")
    with pytest.raises(ValueError, match="same candidate_id"):
        PR.summarize_matchup_matrix((valid, other_candidate))


def dataclasses_replace_result(value, **changes):
    fields = value.to_dict()
    del fields["board_key"]
    fields.update(changes)
    return PR.MatchupResult(**fields)
