"""Operational Stage 10 base-export and immutable archive bridge tests."""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scripts import stage6_smoke as S6
from scripts import stage6_train as S6T
from scripts import stage10_archive as A
from scripts import stage10_evaluate as E
from training import checkpoint as K
from training import collector as R
from training import critic as C
from training import hard_state_reservoir as HS
from training import learner as L
from training import network as N
from training import opponent_population as OP
from training import population_collector as PC
from training import promotion as PR
from training import stage10_checkpoint as S10K


REPO_ROOT = Path(__file__).resolve().parent.parent


def _assert_trees_equal(actual, expected) -> None:
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for actual_leaf, expected_leaf in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        if jax.dtypes.issubdtype(actual_leaf.dtype, jax.dtypes.prng_key):
            actual_leaf = jax.random.key_data(actual_leaf)
            expected_leaf = jax.random.key_data(expected_leaf)
        np.testing.assert_array_equal(actual_leaf, expected_leaf)


def _save_base(path: Path, base: K.CheckpointBundle) -> None:
    K.save_checkpoint(
        path,
        base.learner_state,
        base.collector_state,
        base.pool,
        base.env,
        base.config,
        base.run_provenance,
        base.curriculum_state,
        base.opponent_archive_metadata,
        build_reservoir=base.build_reservoir,
        deathtouch_reservoir=base.deathtouch_reservoir,
    )


def _learner(seed: int, *, update_step: int = 0, environment_steps: int = 0):
    actor_key, critic_key, learner_key = jax.random.split(
        jax.random.PRNGKey(seed), 3
    )
    learner = L.init_learner_state(
        N.init_actor(actor_key), C.init_critic(critic_key), learner_key
    )
    if update_step or environment_steps:
        learner = learner._replace(
            update_step=jnp.asarray(update_step, dtype=jnp.int32),
            optimizer_state=learner.optimizer_state._replace(
                step=jnp.asarray(update_step, dtype=jnp.int32)
            ),
            environment_steps=L.increment_environment_steps(
                learner.environment_steps, environment_steps
            ),
        )
    return learner


def _base(context, learner, seed: int) -> K.CheckpointBundle:
    return K.CheckpointBundle(
        learner_state=learner,
        collector_state=context.chunk.final_state,
        pool=context.pool,
        env=context.env,
        config=context.config,
        run_provenance=K.RunProvenance(initial_seed=seed),
        curriculum_state={
            "version": 1,
            "stage": 6,
            "phase": 0,
            "enabled": False,
        },
        opponent_archive_metadata=[],
    )


@dataclass(frozen=True)
class ArchiveCase:
    bundle: S10K.Stage10CheckpointBundle
    envelope: Path
    archive_root: Path
    archive_checkpoint: Path
    latest_checkpoint: Path
    manifest_path: Path
    exploiter_checkpoint: Path


@pytest.fixture(scope="module")
def archive_case(tmp_path_factory) -> ArchiveCase:
    directory = tmp_path_factory.mktemp("stage10-archive")
    archive_root = directory / "archive"
    archive_root.mkdir()
    context = S6.make_smoke_context()

    archived_base = _base(context, context.learner_state, S6.SEED)
    archive_checkpoint = archive_root / "incumbent.checkpoint"
    _save_base(archive_checkpoint, archived_base)
    entry = OP.archive_entry_from_checkpoint(
        archive_checkpoint,
        checkpoint_id="incumbent-0",
        stored_path=archive_checkpoint.name,
    )
    manifest = OP.OpponentArchiveManifest(entries=(entry,))
    manifest_path = directory / "opponents.json"
    OP.save_manifest(manifest_path, manifest)

    candidate_base = _base(
        context,
        _learner(20260815, update_step=7, environment_steps=1234),
        20260815,
    )
    scripts = ("pass",)
    plan = OP.plan_opponent_groups(
        R._validate_collector_state(candidate_base.collector_state),
        manifest,
        scripts,
    )
    bundle = S10K.Stage10CheckpointBundle(
        base=candidate_base,
        archive_manifest=manifest,
        mixture_config=OP.OpponentMixtureConfig(),
        group_plan=plan,
        scripted_opponents=scripts,
        matchup_stats=(),
        hard_config=HS.HardStateConfig(),
        hard_seed=HS.HardSeedReservoir(None, 0),
        failure=HS.FailureContinuationReservoir(None, 0),
    )
    bundle = S10K.bind_base_metadata(bundle)
    envelope = directory / "candidate.stage10"
    S10K.save_checkpoint(envelope, bundle)

    exploiter_checkpoint = directory / "exploiter.checkpoint"
    exploiter = _base(context, _learner(20260816), 20260816)
    _save_base(exploiter_checkpoint, exploiter)
    return ArchiveCase(
        bundle=bundle,
        envelope=envelope,
        archive_root=archive_root,
        archive_checkpoint=archive_checkpoint,
        latest_checkpoint=archive_checkpoint,
        manifest_path=manifest_path,
        exploiter_checkpoint=exploiter_checkpoint,
    )


def test_export_base_is_atomic_exact_and_archive_compatible(
    archive_case, tmp_path
):
    loaded = S10K.load_checkpoint(
        archive_case.envelope, archive_root=archive_case.archive_root
    )
    destination = tmp_path / "exports" / "candidate.checkpoint"
    guarded = []

    @contextlib.contextmanager
    def replacement_guard(temporary):
        assert temporary.is_file()
        guarded.append(temporary)
        yield

    S10K.export_base_checkpoint(
        destination, loaded, replacement_guard=replacement_guard
    )
    assert len(guarded) == 1
    exported = K.load_checkpoint(destination)
    _assert_trees_equal(exported.learner_state, loaded.base.learner_state)
    _assert_trees_equal(exported.collector_state, loaded.base.collector_state)
    _assert_trees_equal(exported.pool, loaded.base.pool)
    assert exported.config == loaded.base.config
    assert exported.run_provenance == loaded.base.run_provenance
    assert exported.curriculum_state == loaded.base.curriculum_state
    assert (
        exported.opponent_archive_metadata
        == loaded.base.opponent_archive_metadata
        == S10K.base_metadata(loaded)
    )
    entry = OP.archive_entry_from_checkpoint(
        destination, checkpoint_id="exported-candidate"
    )
    assert entry.actor_sha256 == OP.actor_tree_sha256(
        loaded.base.learner_state.actor_params
    )
    assert entry.update_step == 7
    assert entry.environment_steps == 1234


def test_export_rejects_stale_binding_and_symlink_destination(
    archive_case, tmp_path
):
    stale = dataclasses.replace(
        archive_case.bundle,
        base=dataclasses.replace(
            archive_case.bundle.base, opponent_archive_metadata=[]
        ),
    )
    with pytest.raises(ValueError, match="bind_base_metadata"):
        S10K.export_base_checkpoint(tmp_path / "stale.checkpoint", stale)

    target = tmp_path / "target.checkpoint"
    target.write_bytes(b"sentinel")
    destination = tmp_path / "linked.checkpoint"
    destination.symlink_to(target)
    with pytest.raises(ValueError, match="must not be a symlink"):
        S10K.export_base_checkpoint(destination, archive_case.bundle)
    assert target.read_bytes() == b"sentinel"


def test_validate_status_and_help_emit_canonical_operational_contracts(
    archive_case, capsys
):
    assert A.main(
        [
            "validate",
            "--manifest",
            str(archive_case.manifest_path),
            "--archive-root",
            str(archive_case.archive_root),
        ]
    ) == 0
    validate_output = capsys.readouterr().out
    validate = json.loads(validate_output)
    assert validate_output == PR.canonical_json(validate) + "\n"
    assert validate == {
        "entry_count": 1,
        "manifest_sha256": OP.manifest_sha256(
            archive_case.bundle.archive_manifest
        ),
        "promotion_ready": False,
        "valid": True,
    }

    assert A.main(
        [
            "status",
            "--manifest",
            str(archive_case.manifest_path),
            "--archive-root",
            str(archive_case.archive_root),
        ]
    ) == 0
    status_output = capsys.readouterr().out
    status = json.loads(status_output)
    assert status_output == PR.canonical_json(status) + "\n"
    assert status["entries"] == [
        archive_case.bundle.archive_manifest.entries[0].to_dict()
    ]

    completed = subprocess.run(
        [sys.executable, "scripts/stage10_archive.py", "--help"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    for command in ("validate", "status", "add-exploiter", "add-champion"):
        assert command in completed.stdout


def _fake_manifest(count: int = 8) -> OP.OpponentArchiveManifest:
    abi = OP.current_actor_abi()
    return OP.OpponentArchiveManifest(
        entries=tuple(
            OP.OpponentArchiveEntry(
                checkpoint_id=f"archive-{index}",
                role=OP.ROLE_CHAMPION,
                path=f"archive-{index}.checkpoint",
                checkpoint_sha256=f"{index + 1:064x}",
                actor_sha256=f"{index + 101:064x}",
                update_step=index,
                environment_steps=index * 100,
                protected=index == 0,
                abi=abi,
            )
            for index in range(count)
        )
    )


def _candidate_with_manifest(archive_case, manifest):
    plan = OP.plan_opponent_groups(
        R._validate_collector_state(archive_case.bundle.base.collector_state),
        manifest,
        archive_case.bundle.scripted_opponents,
    )
    candidate = dataclasses.replace(
        archive_case.bundle,
        archive_manifest=manifest,
        group_plan=plan,
        matchup_stats=(),
    )
    return S10K.bind_base_metadata(candidate)


def _fake_play(latest_score: int):
    def play(
        _env,
        _state,
        seat_policies,
        *,
        perspective_seat,
        seed,
        dimension,
        max_turn,
    ):
        del seed, dimension, max_turn
        evaluated = seat_policies[perspective_seat]
        opponent = seat_policies[1 - perspective_seat]
        score = (
            latest_score
            if evaluated.policy_id == "candidate"
            and opponent.policy_id == "latest-incumbent"
            else 0
        )
        return E.GameOutcome(
            score=score,
            winner=perspective_seat if score > 0 else -1,
            turns=100,
            terminal=score != 0,
        )

    return play


def _evaluation_document(
    candidate,
    candidate_sha256: str,
    latest_checkpoint: Path,
    monkeypatch,
    *,
    latest_score: int = 1,
    quick: bool = False,
):
    monkeypatch.setattr(
        E,
        "generate_fixed_board",
        lambda seed, dimension, env: (seed, dimension, env),
    )
    run = E.run_evaluation(
        candidate_id="candidate",
        candidate_policy=E.EvaluationPolicy.network("candidate", object()),
        latest_policy=E.EvaluationPolicy.network(
            "latest-incumbent", object()
        ),
        archive_policies={
            entry.checkpoint_id: E.EvaluationPolicy.network(
                entry.checkpoint_id, object()
            )
            for entry in candidate.archive_manifest.entries
        },
        protected_archive_ids=tuple(
            entry.checkpoint_id
            for entry in candidate.archive_manifest.entries
            if entry.protected
        ),
        scripted_opponents=candidate.scripted_opponents,
        seed_manifest=PR.PromotionSeedManifest(
            name="archive-bridge",
            seeds=tuple(range(10, 42)),
            dimensions=((18, 19),),
        ),
        other_seed_sets={"training": (1000,), "hard_mining": (2000,)},
        quick=quick,
        play_fn=_fake_play(latest_score),
    )
    return run.to_document(
        provenance={
            "candidate_checkpoint": {
                "path": "candidate.stage10",
                "sha256": candidate_sha256,
            },
            "latest_checkpoint": {
                "path": str(latest_checkpoint),
                "sha256": OP.file_sha256(latest_checkpoint),
            },
            "archive_manifest_sha256": OP.manifest_sha256(
                candidate.archive_manifest
            ),
            "script_policy_version": PC.SCRIPT_POLICY_VERSION,
            "evaluation_runner_version": E.EVALUATION_RUNNER_VERSION,
            "turn_limit": E.TURN_LIMIT,
            "actor_symmetry": E.IDENTITY_SYMMETRY,
        }
    )


def _validate_document(document, candidate, candidate_sha256):
    return A._validate_champion_evidence(
        document,
        candidate,
        checkpoint_id="candidate",
        candidate_sha256=candidate_sha256,
        latest_sha256=document["provenance"]["latest_checkpoint"]["sha256"],
        E=E,
        PR=PR,
        OP=OP,
        PC=PC,
    )


def _rebuild_document(
    document,
    *,
    manifest=None,
    config=None,
    config_changes=None,
    results=None,
    seed_evidence=None,
    validate=True,
):
    if manifest is None:
        manifest = PR.PromotionSeedManifest.from_dict(document["seed_manifest"])
    if config is None:
        config = PR.PromotionConfig.from_dict(document["promotion_config"])
    if config_changes:
        config = dataclasses.replace(config, **config_changes)
    if seed_evidence is None:
        seed_evidence = document["seed_evidence"]
    if results is None:
        results = tuple(
            PR.MatchupResult.from_dict(value) for value in document["results"]
        )
    overrides = tuple(
        PR.PromotionOverride.from_dict(value)
        for value in document["overrides"]
    )
    report = PR.build_promotion_report(
        document["candidate_id"],
        manifest,
        results,
        config,
        profile=document["profile"],
        evaluation_complete=document["evaluation_complete"],
        other_seed_sets=seed_evidence,
        overrides=overrides,
    )
    rebuilt = dict(document)
    rebuilt["seed_manifest"] = manifest.to_dict()
    rebuilt["promotion_config"] = config.to_dict()
    rebuilt["seed_evidence"] = {
        name: list(values) for name, values in sorted(seed_evidence.items())
    }
    rebuilt["promotion_report"] = report
    rebuilt["promotion_report_sha256"] = PR.promotion_report_sha256(report)
    rebuilt["result_count"] = len(results)
    rebuilt["results"] = [result.to_dict() for result in results]
    if validate:
        E.validate_evaluation_document(rebuilt)
    return rebuilt


def test_champion_evidence_is_canonical_full_bound_and_gate_recomputed(
    archive_case, monkeypatch, tmp_path
):
    candidate_sha256 = OP.file_sha256(archive_case.envelope)
    candidate = _candidate_with_manifest(archive_case, _fake_manifest())
    document = _evaluation_document(
        candidate,
        candidate_sha256,
        archive_case.latest_checkpoint,
        monkeypatch,
    )
    assert _validate_document(document, candidate, candidate_sha256) is None

    path = tmp_path / "evaluation.json"
    path.write_bytes(PR.canonical_json_bytes(document))
    assert A._load_canonical_evaluation(path, E, PR) == document
    path.write_bytes(PR.canonical_json_bytes(document) + b"\n")
    with pytest.raises(ValueError, match="canonical JSON"):
        A._load_canonical_evaluation(path, E, PR)

    with pytest.raises(ValueError, match="candidate_id"):
        A._validate_champion_evidence(
            document,
            candidate,
            checkpoint_id="another-candidate",
            candidate_sha256=candidate_sha256,
            latest_sha256=document["provenance"]["latest_checkpoint"]["sha256"],
            E=E,
            PR=PR,
            OP=OP,
            PC=PC,
        )
    with pytest.raises(ValueError, match="checkpoint SHA-256"):
        _validate_document(document, candidate, "0" * 64)
    with pytest.raises(ValueError, match="explicit incumbent"):
        A._validate_champion_evidence(
            document,
            candidate,
            checkpoint_id="candidate",
            candidate_sha256=candidate_sha256,
            latest_sha256="0" * 64,
            E=E,
            PR=PR,
            OP=OP,
            PC=PC,
        )

    for field, value, message in (
        ("format", "wrong-format", "format mismatch"),
        ("version", E.EVALUATION_VERSION + 1, "version mismatch"),
    ):
        malformed = dict(document)
        malformed[field] = value
        with pytest.raises(ValueError, match=message):
            _validate_document(malformed, candidate, candidate_sha256)

    wrong_runner = copy.deepcopy(document)
    wrong_runner["provenance"]["evaluation_runner_version"] += 1
    with pytest.raises(ValueError, match="runner version mismatch"):
        _validate_document(wrong_runner, candidate, candidate_sha256)

    permissive_configs = (
        ({"min_independent_boards": 31}, "32 independent boards"),
        ({"latest_superiority_margin": -1.0}, "must be nonnegative"),
        ({"nonregression_tolerance": 0.5}, "must not exceed 0.05"),
        ({"required_seed_domains": ()}, "requires exactly"),
    )
    for changes, message in permissive_configs:
        permissive = _rebuild_document(document, config_changes=changes)
        assert permissive["promotion_report"]["gates"]["passed"]
        with pytest.raises(ValueError, match=message):
            _validate_document(permissive, candidate, candidate_sha256)

    empty_training = _rebuild_document(
        document,
        seed_evidence={"training": (), "hard_mining": (2000,)},
    )
    with pytest.raises(ValueError, match="nonempty training"):
        _validate_document(empty_training, candidate, candidate_sha256)

    failed = _evaluation_document(
        candidate,
        candidate_sha256,
        archive_case.latest_checkpoint,
        monkeypatch,
        latest_score=-1,
    )
    with pytest.raises(ValueError, match="gates did not pass"):
        _validate_document(failed, candidate, candidate_sha256)
    quick = _evaluation_document(
        candidate,
        candidate_sha256,
        archive_case.latest_checkpoint,
        monkeypatch,
        quick=True,
    )
    with pytest.raises(ValueError, match="full evaluation profile"):
        _validate_document(quick, candidate, candidate_sha256)


def test_champion_rejects_evidence_that_the_current_runner_cannot_emit(
    archive_case, monkeypatch
):
    candidate_sha256 = OP.file_sha256(archive_case.envelope)
    candidate = _candidate_with_manifest(archive_case, _fake_manifest())
    document = _evaluation_document(
        candidate,
        candidate_sha256,
        archive_case.latest_checkpoint,
        monkeypatch,
    )
    manifest = PR.PromotionSeedManifest.from_dict(document["seed_manifest"])
    config = PR.PromotionConfig.from_dict(document["promotion_config"])
    results = tuple(
        PR.MatchupResult.from_dict(value) for value in document["results"]
    )

    invalid_manifest = dataclasses.replace(manifest, dimensions=((1, 1),))
    invalid_dimensions = _rebuild_document(
        document,
        manifest=invalid_manifest,
        results=tuple(
            dataclasses.replace(result, dimension=(1, 1))
            for result in results
        ),
        validate=False,
    )
    over_horizon = _rebuild_document(
        document,
        results=(
            dataclasses.replace(results[0], turns=E.TURN_LIMIT + 1),
            *results[1:],
        ),
        validate=False,
    )
    zero_turns = _rebuild_document(
        document,
        results=(
            dataclasses.replace(results[0], turns=0),
            *results[1:],
        ),
        validate=False,
    )
    biased_replicate = _rebuild_document(
        document,
        results=(
            *results,
            dataclasses.replace(results[0], replicate_id="biased-extra"),
        ),
        validate=False,
    )
    collision_config = dataclasses.replace(
        config,
        opponents=tuple(
            dataclasses.replace(spec, opponent_id="candidate")
            if spec.category == PR.CATEGORY_LATEST
            else spec
            for spec in config.opponents
        ),
    )
    candidate_collision = _rebuild_document(
        document,
        config=collision_config,
        results=tuple(
            dataclasses.replace(result, opponent_id="candidate")
            if result.opponent_category == PR.CATEGORY_LATEST
            else result
            for result in results
        ),
        validate=False,
    )

    for malformed, message in (
        (invalid_dimensions, "competition range"),
        (over_horizon, "competition horizon"),
        (zero_turns, "competition horizon"),
        (biased_replicate, "default runner replicate"),
        (candidate_collision, "differ from every opponent"),
    ):
        assert malformed["promotion_report"]["gates"]["passed"]
        with pytest.raises(ValueError, match=message):
            _validate_document(malformed, candidate, candidate_sha256)


def test_champion_exports_verifies_and_promotes_only_after_evidence(
    archive_case, monkeypatch, tmp_path
):
    candidate_sha256 = OP.file_sha256(archive_case.envelope)
    candidate = _candidate_with_manifest(archive_case, _fake_manifest())
    document = _evaluation_document(
        candidate,
        candidate_sha256,
        archive_case.latest_checkpoint,
        monkeypatch,
    )
    evaluation = tmp_path / "evaluation.json"
    evaluation.write_bytes(PR.canonical_json_bytes(document))
    evidence_sha256 = OP.file_sha256(evaluation)
    manifest_path = tmp_path / "opponents.json"
    OP.save_manifest(manifest_path, candidate.archive_manifest)
    archive_root = tmp_path / "archive"
    archive_root.mkdir()

    monkeypatch.setattr(S10K, "load_checkpoint", lambda *args, **kwargs: candidate)
    monkeypatch.setattr(
        OP, "validate_archive_root", lambda *args, **kwargs: ()
    )
    promoted = {}

    def promote(source, destination, **kwargs):
        source = Path(source)
        assert source.is_file()
        exported = K.load_checkpoint(source)
        promoted["identity"] = A._base_identity(exported, OP, L)
        promoted["destination"] = Path(destination)
        promoted["kwargs"] = kwargs
        entry = OP.archive_entry_from_checkpoint(
            source,
            checkpoint_id=kwargs["checkpoint_id"],
            role=kwargs["role"],
            protected=kwargs["protected"],
            stored_path="candidate.checkpoint",
        )
        manifest = OP.OpponentArchiveManifest(
            tuple(
                sorted(
                    (*candidate.archive_manifest.entries, entry),
                    key=lambda item: item.checkpoint_id,
                )
            )
        )
        OP.save_manifest(kwargs["manifest_path"], manifest)
        return OP.PromotionResult(manifest, entry, None)

    monkeypatch.setattr(OP, "promote_checkpoint", promote)
    args = SimpleNamespace(
        checkpoint=archive_case.envelope,
        latest_checkpoint=archive_case.latest_checkpoint,
        checkpoint_id="candidate",
        evaluation=evaluation,
        manifest=manifest_path,
        archive_root=archive_root,
        protected=True,
        capacity=16,
    )
    result = A._add_champion(args, E, K, L, OP, PC, PR, S10K, S6T)
    assert result.entry.role == OP.ROLE_CHAMPION
    assert promoted["identity"] == A._base_identity(candidate.base, OP, L)
    assert promoted["destination"] == archive_root
    assert promoted["kwargs"]["manifest_path"] == manifest_path
    assert promoted["kwargs"]["protected"] is True
    assert promoted["kwargs"]["expected_checkpoint_sha256"] == (
        result.entry.checkpoint_sha256
    )
    assert OP.file_sha256(archive_case.envelope) == candidate_sha256
    assert OP.file_sha256(evaluation) == evidence_sha256
    assert OP.load_manifest(manifest_path) == result.manifest
    assert not tuple(archive_root.glob(".stage10-champion-export.*"))


def test_champion_rejects_export_replaced_during_lock_acquisition(
    archive_case, monkeypatch, tmp_path
):
    candidate_sha256 = OP.file_sha256(archive_case.envelope)
    candidate = _candidate_with_manifest(archive_case, _fake_manifest())
    document = _evaluation_document(
        candidate,
        candidate_sha256,
        archive_case.latest_checkpoint,
        monkeypatch,
    )
    evaluation = tmp_path / "evaluation.json"
    evaluation.write_bytes(PR.canonical_json_bytes(document))
    manifest_path = tmp_path / "opponents.json"
    OP.save_manifest(manifest_path, candidate.archive_manifest)
    archive_root = tmp_path / "archive"
    archive_root.mkdir()

    monkeypatch.setattr(S10K, "load_checkpoint", lambda *args, **kwargs: candidate)
    monkeypatch.setattr(OP, "validate_archive_root", lambda *args, **kwargs: ())

    class ReplacingLocks:
        def __init__(self, paths, **_kwargs):
            self.exported = next(
                Path(path)
                for path in paths
                if Path(path).name == "candidate.checkpoint"
            )

        def __enter__(self):
            self.exported.write_bytes(
                archive_case.exploiter_checkpoint.read_bytes()
            )
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(S6T, "CheckpointRunLocks", ReplacingLocks)

    def unexpected_promotion(*_args, **_kwargs):
        raise AssertionError("replaced export reached immutable publication")

    monkeypatch.setattr(OP, "promote_checkpoint", unexpected_promotion)
    args = SimpleNamespace(
        checkpoint=archive_case.envelope,
        latest_checkpoint=archive_case.latest_checkpoint,
        checkpoint_id="candidate",
        evaluation=evaluation,
        manifest=manifest_path,
        archive_root=archive_root,
        protected=True,
        capacity=16,
    )
    with pytest.raises(ValueError, match="exported champion changed"):
        A._add_champion(args, E, K, L, OP, PC, PR, S10K, S6T)
    assert OP.load_manifest(manifest_path) == candidate.archive_manifest
    assert not tuple(archive_root.glob(".stage10-champion-export.*"))


def test_mutation_alias_guard_rejects_hardlinks_symlinks_and_cross_aliases(
    tmp_path,
):
    candidate = tmp_path / "candidate.stage10"
    candidate.write_bytes(b"candidate")
    evidence = tmp_path / "evaluation.json"
    evidence.write_bytes(b"evidence")
    exported = tmp_path / "exported.checkpoint"
    exported.write_bytes(b"exported")
    member = tmp_path / "immutable.checkpoint"
    member.write_bytes(b"immutable")
    protected = (
        ("Stage 10 candidate envelope", candidate),
        ("promotion evaluation document", evidence),
        ("exported champion source", exported),
        ("immutable archive member incumbent", member),
    )

    manifest = tmp_path / "opponents.json"
    manifest.hardlink_to(candidate)
    with pytest.raises(ValueError, match="aliases Stage 10 candidate"):
        A._validate_mutation_aliases(
            (("archive manifest destination", manifest),),
            protected,
            S6T,
        )

    linked_destination = tmp_path / "linked.checkpoint"
    linked_destination.hardlink_to(member)
    with pytest.raises(ValueError, match="aliases immutable archive member"):
        A._validate_mutation_aliases(
            (("archive checkpoint destination", linked_destination),),
            protected,
            S6T,
        )

    symlink_destination = tmp_path / "symlink.checkpoint"
    symlink_destination.symlink_to(evidence)
    with pytest.raises(ValueError, match="must not be a symbolic link"):
        A._validate_mutation_aliases(
            (("archive checkpoint destination", symlink_destination),),
            protected,
            S6T,
        )

    separate_manifest = tmp_path / "separate.json"
    separate_manifest.write_bytes(b"manifest")
    cross_alias = tmp_path / "cross-alias.checkpoint"
    cross_alias.hardlink_to(separate_manifest)
    with pytest.raises(ValueError, match="aliases archive checkpoint"):
        A._validate_mutation_aliases(
            (
                ("archive manifest destination", separate_manifest),
                ("archive checkpoint destination", cross_alias),
            ),
            protected,
            S6T,
        )


def _copy_bound_archive(archive_case, tmp_path):
    archive_root = tmp_path / "archive"
    archive_root.mkdir()
    shutil.copy2(
        archive_case.archive_checkpoint,
        archive_root / archive_case.archive_checkpoint.name,
    )
    manifest_path = tmp_path / "opponents.json"
    OP.save_manifest(manifest_path, archive_case.bundle.archive_manifest)
    return archive_root, manifest_path


def test_add_exploiter_exports_and_publishes_stage10_envelope(
    archive_case, capsys, tmp_path
):
    archive_root, manifest_path = _copy_bound_archive(
        archive_case, tmp_path
    )
    source_sha256 = OP.file_sha256(archive_case.envelope)

    assert A.main(
        [
            "add-exploiter",
            "--manifest",
            str(manifest_path),
            "--archive-root",
            str(archive_root),
            "--checkpoint",
            str(archive_case.envelope),
            "--checkpoint-id",
            "stage10-exploiter",
            "--capacity",
            "2",
        ]
    ) == 0
    output_text = capsys.readouterr().out
    output = json.loads(output_text)
    assert output_text == PR.canonical_json(output) + "\n"
    assert output["entry"]["role"] == OP.ROLE_EXPLOITER
    archived_path = archive_root / output["entry"]["path"]
    archived = K.load_checkpoint(archived_path)
    assert A._base_identity(archived, OP, L) == A._base_identity(
        archive_case.bundle.base, OP, L
    )
    assert OP.file_sha256(archive_case.envelope) == source_sha256
    assert not tuple(archive_root.glob(".stage10-exploiter-export.*"))


def test_add_exploiter_rejects_stage10_archive_binding_mismatch(
    archive_case, tmp_path
):
    archive_root, manifest_path = _copy_bound_archive(
        archive_case, tmp_path
    )
    entry = archive_case.bundle.archive_manifest.entries[0]
    mismatched = OP.OpponentArchiveManifest(
        entries=(dataclasses.replace(entry, protected=not entry.protected),)
    )
    OP.save_manifest(manifest_path, mismatched)

    with pytest.raises(ValueError, match="Stage 10 exploiter binding"):
        A.main(
            [
                "add-exploiter",
                "--manifest",
                str(manifest_path),
                "--archive-root",
                str(archive_root),
                "--checkpoint",
                str(archive_case.envelope),
                "--checkpoint-id",
                "stage10-exploiter",
            ]
        )
    assert OP.load_manifest(manifest_path) == mismatched


def test_add_exploiter_updates_manifest_and_never_deletes_evicted_file(
    archive_case, capsys
):
    assert A.main(
        [
            "add-exploiter",
            "--manifest",
            str(archive_case.manifest_path),
            "--archive-root",
            str(archive_case.archive_root),
            "--checkpoint",
            str(archive_case.exploiter_checkpoint),
            "--checkpoint-id",
            "exploiter-0",
            "--capacity",
            "1",
        ]
    ) == 0
    output_text = capsys.readouterr().out
    output = json.loads(output_text)
    assert output_text == PR.canonical_json(output) + "\n"
    assert output["entry"]["role"] == OP.ROLE_EXPLOITER
    assert output["evicted"]["checkpoint_id"] == "incumbent-0"
    assert output["manifest_sha256"] == OP.manifest_sha256(
        OP.load_manifest(archive_case.manifest_path)
    )
    assert archive_case.archive_checkpoint.is_file()
    assert archive_case.exploiter_checkpoint.is_file()
    archived = archive_case.archive_root / output["entry"]["path"]
    assert archived.is_file()
