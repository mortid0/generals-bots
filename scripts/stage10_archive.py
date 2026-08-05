#!/usr/bin/env python3
"""Validate and update the immutable Stage 10 opponent archive."""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_PROVENANCE_FIELDS = {
    "candidate_checkpoint",
    "latest_checkpoint",
    "archive_manifest_sha256",
    "script_policy_version",
    "evaluation_runner_version",
    "turn_limit",
    "actor_symmetry",
}
_CHECKPOINT_PROVENANCE_FIELDS = {"path", "sha256"}


def _capacity(value: str) -> int:
    parsed = int(value)
    if not 1 <= parsed <= 16:
        raise argparse.ArgumentTypeError("must be in 1..16")
    return parsed


def _add_archive_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)


def _add_promotion_arguments(parser: argparse.ArgumentParser) -> None:
    _add_archive_arguments(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--capacity", type=_capacity, default=16)
    parser.add_argument("--protected", action="store_true")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser(
        "validate", help="fully validate the manifest and every archived actor"
    )
    _add_archive_arguments(validate)

    status = commands.add_parser(
        "status", help="validate and print the complete archive status"
    )
    _add_archive_arguments(status)

    exploiter = commands.add_parser(
        "add-exploiter",
        help=(
            "archive one canonical base learner checkpoint or Stage 10 "
            "exploiter envelope"
        ),
    )
    _add_promotion_arguments(exploiter)

    champion = commands.add_parser(
        "add-champion",
        help="archive a gated Stage 10 envelope as a canonical base checkpoint",
    )
    _add_promotion_arguments(champion)
    champion.add_argument(
        "--evaluation",
        type=Path,
        required=True,
        help="canonical full-profile stage10_evaluate.py document",
    )
    champion.add_argument(
        "--latest-checkpoint",
        type=Path,
        required=True,
        help="explicit base checkpoint incumbent bound by the evaluation",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None):
    return _parser().parse_args(argv)


def _reject_nonfinite(token: str):
    raise ValueError(f"invalid JSON value {token}")


def _reject_duplicate_keys(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key {key!r}")
        value[key] = item
    return value


def _load_canonical_evaluation(path: Path, E, PR) -> dict[str, Any]:
    payload = path.read_bytes()
    try:
        value = json.loads(
            payload,
            parse_constant=_reject_nonfinite,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("evaluation document is not valid JSON") from error
    if type(value) is not dict:
        raise TypeError("evaluation document must be an object")
    if PR.canonical_json_bytes(value) != payload:
        raise ValueError("evaluation document must use canonical JSON bytes")
    E.validate_evaluation_document(value)
    return value


def _require_exact_fields(value: Any, expected: set[str], context: str) -> dict:
    if type(value) is not dict:
        raise TypeError(f"{context} must be an object")
    actual = set(value)
    if actual != expected:
        raise ValueError(
            f"{context} fields mismatch: "
            f"missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    return value


def _require_checkpoint_provenance(value: Any, context: str) -> dict:
    descriptor = _require_exact_fields(
        value, _CHECKPOINT_PROVENANCE_FIELDS, context
    )
    if (
        type(descriptor["path"]) is not str
        or not descriptor["path"]
        or descriptor["path"].strip() != descriptor["path"]
    ):
        raise ValueError(f"{context}.path must be a nonempty clean string")
    digest = descriptor["sha256"]
    if type(digest) is not str or _SHA256_RE.fullmatch(digest) is None:
        raise ValueError(f"{context}.sha256 must be a lowercase SHA-256 digest")
    return descriptor


def _validate_production_promotion_config(document, PR):
    config = PR.PromotionConfig.from_dict(document["promotion_config"])
    if (
        config.min_independent_boards
        < PR.MIN_PRODUCTION_INDEPENDENT_BOARDS
    ):
        raise ValueError(
            "champion promotion requires at least "
            f"{PR.MIN_PRODUCTION_INDEPENDENT_BOARDS} independent boards"
        )
    if config.latest_superiority_margin < 0.0:
        raise ValueError(
            "champion latest superiority margin must be nonnegative"
        )
    if config.nonregression_tolerance > 0.05:
        raise ValueError(
            "champion nonregression tolerance must not exceed 0.05"
        )
    if config.minimum_archive_opponents < 8:
        raise ValueError(
            "champion promotion requires at least 8 archive opponents"
        )
    if config.required_seed_domains != ("training", "hard_mining"):
        raise ValueError(
            "champion promotion requires exactly the training and "
            "hard_mining seed domains"
        )
    evidence = document["seed_evidence"]
    for domain in config.required_seed_domains:
        if type(evidence.get(domain)) is not list or not evidence[domain]:
            raise ValueError(
                f"champion promotion requires nonempty {domain} seed evidence"
            )
    return config


def _validate_evaluated_population(document, candidate, PR) -> None:
    config = _validate_production_promotion_config(document, PR)
    archive_specs = config.category(PR.CATEGORY_ARCHIVE)
    expected_archive = tuple(
        sorted(
            (entry.checkpoint_id, entry.protected)
            for entry in candidate.archive_manifest.entries
        )
    )
    actual_archive = tuple(
        sorted((spec.opponent_id, spec.protected) for spec in archive_specs)
    )
    if actual_archive != expected_archive:
        raise ValueError(
            "evaluation archive opponents differ from the Stage 10 candidate"
        )
    script_specs = config.category(PR.CATEGORY_SCRIPTS)
    actual_scripts = tuple(sorted(spec.opponent_id for spec in script_specs))
    if actual_scripts != candidate.scripted_opponents:
        raise ValueError(
            "evaluation scripted opponents differ from the Stage 10 candidate"
        )
    if any(not spec.protected for spec in script_specs):
        raise ValueError("evaluation must mark scripted baselines protected")
    latest_specs = config.category(PR.CATEGORY_LATEST)
    if len(latest_specs) != 1 or latest_specs[0].protected:
        raise ValueError("evaluation must contain one unprotected latest opponent")


def _validate_champion_evidence(
    document,
    candidate,
    *,
    checkpoint_id: str,
    candidate_sha256: str,
    latest_sha256: str,
    E,
    PR,
    OP,
    PC,
) -> None:
    E.validate_evaluation_document(document)
    if document["profile"] != PR.PROFILE_FULL:
        raise ValueError("champion promotion requires a full evaluation profile")
    if document["evaluation_complete"] is not True:
        raise ValueError("champion promotion requires a complete evaluation")
    if document["candidate_id"] != checkpoint_id:
        raise ValueError("evaluation candidate_id differs from --checkpoint-id")
    _validate_evaluated_population(document, candidate, PR)
    report = document["promotion_report"]
    PR.validate_promotion_report(report)
    gates = report["gates"]
    if type(gates) is not dict or gates.get("passed") is not True:
        raise ValueError("champion promotion gates did not pass")
    if any(type(value) is not bool or not value for value in gates.values()):
        raise ValueError("champion promotion requires every recorded gate to pass")

    provenance = _require_exact_fields(
        document["provenance"], _PROVENANCE_FIELDS, "evaluation provenance"
    )
    recorded_candidate = _require_checkpoint_provenance(
        provenance["candidate_checkpoint"],
        "evaluation provenance candidate_checkpoint",
    )
    recorded_latest = _require_checkpoint_provenance(
        provenance["latest_checkpoint"],
        "evaluation provenance latest_checkpoint",
    )
    if recorded_candidate["sha256"] != candidate_sha256:
        raise ValueError(
            "evaluation candidate checkpoint SHA-256 differs from the "
            "Stage 10 envelope"
        )
    if recorded_latest["sha256"] != latest_sha256:
        raise ValueError(
            "evaluation latest checkpoint SHA-256 differs from the explicit "
            "incumbent"
        )
    archive_digest = provenance["archive_manifest_sha256"]
    if (
        type(archive_digest) is not str
        or _SHA256_RE.fullmatch(archive_digest) is None
        or archive_digest != OP.manifest_sha256(candidate.archive_manifest)
    ):
        raise ValueError(
            "evaluation archive manifest differs from the Stage 10 candidate"
        )
    if (
        type(provenance["script_policy_version"]) is not int
        or provenance["script_policy_version"] != PC.SCRIPT_POLICY_VERSION
    ):
        raise ValueError("evaluation script policy version mismatch")
    if (
        type(provenance["evaluation_runner_version"]) is not int
        or provenance["evaluation_runner_version"]
        != E.EVALUATION_RUNNER_VERSION
    ):
        raise ValueError("evaluation runner version mismatch")
    if (
        type(provenance["turn_limit"]) is not int
        or provenance["turn_limit"] != E.TURN_LIMIT
    ):
        raise ValueError("evaluation turn limit mismatch")
    if (
        type(provenance["actor_symmetry"]) is not int
        or provenance["actor_symmetry"] != E.IDENTITY_SYMMETRY
    ):
        raise ValueError("evaluation actor symmetry mismatch")


def _load_existing_manifest(path: Path, archive_root: Path, OP):
    if not path.exists():
        return None
    manifest = OP.load_manifest(path)
    OP.validate_archive_root(manifest, archive_root)
    return manifest


def _archive_member_paths(manifest, archive_root: Path, OP):
    if manifest is None:
        return ()
    return tuple(
        (
            f"immutable archive member {entry.checkpoint_id}",
            OP.resolve_entry_path(entry, archive_root),
        )
        for entry in manifest.entries
    )


def _promotion_destination(
    archive_root: Path, checkpoint_id: str, checkpoint_sha256: str
) -> Path:
    return archive_root / (
        f"{checkpoint_id}-{checkpoint_sha256[:16]}.checkpoint"
    )


def _validate_mutation_aliases(mutations, protected_paths, S6) -> None:
    """Reject lexical, symlink, and hard-link aliases before any mutation."""
    normalized_mutations = tuple(
        (role, Path(path)) for role, path in mutations
    )
    normalized_protected = tuple(
        (role, Path(path)) for role, path in protected_paths
    )
    for mutation_role, mutation_path in normalized_mutations:
        if mutation_path.is_symlink():
            raise ValueError(f"{mutation_role} must not be a symbolic link")
        for protected_role, protected_path in normalized_protected:
            if S6._paths_refer_to_same_file(mutation_path, protected_path):
                raise ValueError(
                    f"{mutation_role} aliases {protected_role}: "
                    f"{protected_path}"
                )
    for index, (left_role, left_path) in enumerate(normalized_mutations):
        for right_role, right_path in normalized_mutations[index + 1 :]:
            if S6._paths_refer_to_same_file(left_path, right_path):
                raise ValueError(f"{left_role} aliases {right_role}: {right_path}")


def _require_same_manifest(before, after, OP) -> None:
    if before is None or after is None:
        if before is not after:
            raise ValueError("archive manifest changed during lock acquisition")
        return
    if OP.manifest_sha256(before) != OP.manifest_sha256(after):
        raise ValueError("archive manifest changed during lock acquisition")


def _archive_status(manifest, OP, *, include_entries: bool) -> dict[str, Any]:
    value: dict[str, Any] = {
        "valid": True,
        "entry_count": len(manifest.entries),
        "manifest_sha256": OP.manifest_sha256(manifest),
        "promotion_ready": OP.promotion_ready(manifest),
    }
    if include_entries:
        value["entries"] = [entry.to_dict() for entry in manifest.entries]
    return value


def _promotion_output(command: str, result, OP) -> dict[str, Any]:
    return {
        "command": command,
        "entry": result.entry.to_dict(),
        "evicted": None if result.evicted is None else result.evicted.to_dict(),
        "entry_count": len(result.manifest.entries),
        "manifest_sha256": OP.manifest_sha256(result.manifest),
    }


def _base_identity(base, OP, L) -> tuple[str, int, int, int]:
    import numpy as np

    learner = base.learner_state
    return (
        OP.actor_tree_sha256(learner.actor_params),
        int(np.asarray(learner.update_step)),
        int(np.asarray(learner.optimizer_state.step)),
        L.environment_steps_to_int(learner.environment_steps),
    )


def _require_unchanged_inputs(immutable_inputs, OP, context: str) -> None:
    for role, path, expected_sha256 in immutable_inputs:
        if OP.file_sha256(path) != expected_sha256:
            raise ValueError(f"{role} changed {context}")


def _promote_exploiter_source(
    args,
    source_checkpoint: Path,
    immutable_inputs,
    manifest,
    reload_source,
    OP,
    S6,
):
    """Publish one already-validated canonical base as an exploiter."""
    protected_sources = tuple(
        (role, path) for role, path, _ in immutable_inputs
    )
    _require_unchanged_inputs(
        immutable_inputs, OP, "while being validated"
    )
    probe = OP.archive_entry_from_checkpoint(
        source_checkpoint,
        checkpoint_id=args.checkpoint_id,
        role=OP.ROLE_EXPLOITER,
        protected=args.protected,
    )
    _require_unchanged_inputs(
        immutable_inputs, OP, "while archive provenance was derived"
    )
    destination = _promotion_destination(
        args.archive_root, args.checkpoint_id, probe.checkpoint_sha256
    )
    mutations = (
        ("archive manifest destination", args.manifest),
        ("archive checkpoint destination", destination),
    )
    protected_paths = protected_sources + _archive_member_paths(
        manifest, args.archive_root, OP
    )
    _validate_mutation_aliases(mutations, protected_paths, S6)
    lock_paths = tuple(path for _, path in mutations + protected_paths)
    with S6.CheckpointRunLocks(
        lock_paths,
        output_path=args.manifest,
        lifetime_paths=(args.manifest, destination),
    ):
        _validate_mutation_aliases(mutations, protected_paths, S6)
        current = _load_existing_manifest(
            args.manifest, args.archive_root, OP
        )
        _require_same_manifest(manifest, current, OP)
        _require_unchanged_inputs(
            immutable_inputs, OP, "during lock acquisition"
        )
        reload_source(current)
        _require_unchanged_inputs(
            immutable_inputs, OP, "while being reloaded"
        )
        result = OP.promote_checkpoint(
            source_checkpoint,
            args.archive_root,
            checkpoint_id=args.checkpoint_id,
            role=OP.ROLE_EXPLOITER,
            protected=args.protected,
            manifest=current,
            manifest_path=args.manifest,
            capacity=args.capacity,
            expected_checkpoint_sha256=probe.checkpoint_sha256,
        )
        _require_unchanged_inputs(
            immutable_inputs, OP, "during immutable publication"
        )
        return result


def _add_exploiter(args, K, L, OP, S10K, S6):
    source_paths = (("exploiter source checkpoint", args.checkpoint),)
    _validate_mutation_aliases(
        (("archive manifest destination", args.manifest),),
        source_paths,
        S6,
    )
    manifest = _load_existing_manifest(args.manifest, args.archive_root, OP)
    source_sha256 = OP.file_sha256(args.checkpoint)
    try:
        bound_manifest = S10K.inspect_archive_manifest(args.checkpoint)
    except S10K.Stage10CheckpointError:
        K.load_checkpoint(args.checkpoint)
        immutable_inputs = (
            (
                "exploiter source checkpoint",
                args.checkpoint,
                source_sha256,
            ),
        )

        def reload_base(_current_manifest):
            K.load_checkpoint(args.checkpoint)

        return _promote_exploiter_source(
            args,
            args.checkpoint,
            immutable_inputs,
            manifest,
            reload_base,
            OP,
            S6,
        )

    if manifest is None:
        raise FileNotFoundError(
            "a Stage 10 exploiter requires its existing archive manifest"
        )
    if OP.manifest_sha256(manifest) != OP.manifest_sha256(bound_manifest):
        raise ValueError(
            "archive manifest differs from the Stage 10 exploiter binding"
        )
    candidate = S10K.load_checkpoint(
        args.checkpoint, archive_root=args.archive_root
    )
    if OP.file_sha256(args.checkpoint) != source_sha256:
        raise ValueError("Stage 10 exploiter changed while being loaded")
    expected_identity = _base_identity(candidate.base, OP, L)

    with tempfile.TemporaryDirectory(
        prefix=".stage10-exploiter-export.", dir=args.archive_root
    ) as directory:
        exported_path = Path(directory) / "exploiter.checkpoint"
        S10K.export_base_checkpoint(exported_path, candidate)
        exported_sha256 = OP.file_sha256(exported_path)
        exported = K.load_checkpoint(exported_path)
        if _base_identity(exported, OP, L) != expected_identity:
            raise ValueError(
                "exported exploiter actor or counters differ from the candidate"
            )
        immutable_inputs = (
            (
                "Stage 10 exploiter envelope",
                args.checkpoint,
                source_sha256,
            ),
            ("exported exploiter source", exported_path, exported_sha256),
        )

        def reload_envelope(current_manifest):
            if current_manifest is None or OP.manifest_sha256(
                current_manifest
            ) != OP.manifest_sha256(bound_manifest):
                raise ValueError(
                    "archive manifest differs from the locked Stage 10 "
                    "exploiter binding"
                )
            current_candidate = S10K.load_checkpoint(
                args.checkpoint, archive_root=args.archive_root
            )
            if _base_identity(current_candidate.base, OP, L) != expected_identity:
                raise ValueError(
                    "Stage 10 exploiter actor or counters changed while locked"
                )
            current_exported = K.load_checkpoint(exported_path)
            if _base_identity(current_exported, OP, L) != expected_identity:
                raise ValueError(
                    "exported exploiter no longer matches the locked candidate"
                )

        return _promote_exploiter_source(
            args,
            exported_path,
            immutable_inputs,
            manifest,
            reload_envelope,
            OP,
            S6,
        )


def _add_champion(args, E, K, L, OP, PC, PR, S10K, S6):
    immutable_inputs = (
        ("Stage 10 candidate envelope", args.checkpoint),
        ("latest incumbent checkpoint", args.latest_checkpoint),
        ("promotion evaluation document", args.evaluation),
    )
    _validate_mutation_aliases(
        (("archive manifest destination", args.manifest),),
        immutable_inputs,
        S6,
    )
    candidate_sha256 = OP.file_sha256(args.checkpoint)
    latest_sha256 = OP.file_sha256(args.latest_checkpoint)
    evidence_sha256 = OP.file_sha256(args.evaluation)
    candidate = S10K.load_checkpoint(
        args.checkpoint, archive_root=args.archive_root
    )
    if OP.file_sha256(args.checkpoint) != candidate_sha256:
        raise ValueError("Stage 10 checkpoint changed while being loaded")
    K.load_checkpoint(args.latest_checkpoint)
    if OP.file_sha256(args.latest_checkpoint) != latest_sha256:
        raise ValueError("latest incumbent changed while being loaded")
    document = _load_canonical_evaluation(args.evaluation, E, PR)
    if OP.file_sha256(args.evaluation) != evidence_sha256:
        raise ValueError("promotion evaluation changed while being loaded")
    _validate_champion_evidence(
        document,
        candidate,
        checkpoint_id=args.checkpoint_id,
        candidate_sha256=candidate_sha256,
        latest_sha256=latest_sha256,
        E=E,
        PR=PR,
        OP=OP,
        PC=PC,
    )
    manifest = _load_existing_manifest(args.manifest, args.archive_root, OP)
    if manifest is None:
        raise FileNotFoundError(
            "champion promotion requires the candidate's existing manifest"
        )
    if OP.manifest_sha256(manifest) != OP.manifest_sha256(
        candidate.archive_manifest
    ):
        raise ValueError(
            "archive manifest differs from the Stage 10 candidate binding"
        )

    args.archive_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".stage10-champion-export.", dir=args.archive_root
    ) as directory:
        exported_path = Path(directory) / "candidate.checkpoint"
        S10K.export_base_checkpoint(exported_path, candidate)
        exported = K.load_checkpoint(exported_path)
        if _base_identity(exported, OP, L) != _base_identity(
            candidate.base, OP, L
        ):
            raise ValueError(
                "exported champion actor or counters differ from the candidate"
            )
        probe = OP.archive_entry_from_checkpoint(
            exported_path,
            checkpoint_id=args.checkpoint_id,
            role=OP.ROLE_CHAMPION,
            protected=args.protected,
        )
        destination = _promotion_destination(
            args.archive_root, args.checkpoint_id, probe.checkpoint_sha256
        )
        mutations = (
            ("archive manifest destination", args.manifest),
            ("archive checkpoint destination", destination),
        )
        protected_paths = immutable_inputs + (
            ("exported champion source", exported_path),
        ) + _archive_member_paths(manifest, args.archive_root, OP)
        _validate_mutation_aliases(mutations, protected_paths, S6)
        lock_paths = tuple(path for _, path in mutations + protected_paths)
        with S6.CheckpointRunLocks(
            lock_paths,
            output_path=args.manifest,
            lifetime_paths=(args.manifest, destination),
        ):
            _validate_mutation_aliases(mutations, protected_paths, S6)
            if OP.file_sha256(args.checkpoint) != candidate_sha256:
                raise ValueError(
                    "Stage 10 checkpoint changed during lock acquisition"
                )
            current_candidate = S10K.load_checkpoint(
                args.checkpoint, archive_root=args.archive_root
            )
            if OP.file_sha256(args.checkpoint) != candidate_sha256:
                raise ValueError(
                    "Stage 10 checkpoint changed while being reloaded"
                )
            if OP.file_sha256(args.evaluation) != evidence_sha256:
                raise ValueError(
                    "promotion evaluation changed during lock acquisition"
                )
            if OP.file_sha256(args.latest_checkpoint) != latest_sha256:
                raise ValueError(
                    "latest incumbent changed during lock acquisition"
                )
            K.load_checkpoint(args.latest_checkpoint)
            if OP.file_sha256(args.latest_checkpoint) != latest_sha256:
                raise ValueError("latest incumbent changed while being reloaded")
            current_document = _load_canonical_evaluation(
                args.evaluation, E, PR
            )
            if OP.file_sha256(args.evaluation) != evidence_sha256:
                raise ValueError(
                    "promotion evaluation changed while being reloaded"
                )
            _validate_champion_evidence(
                current_document,
                current_candidate,
                checkpoint_id=args.checkpoint_id,
                candidate_sha256=candidate_sha256,
                latest_sha256=latest_sha256,
                E=E,
                PR=PR,
                OP=OP,
                PC=PC,
            )
            current_manifest = _load_existing_manifest(
                args.manifest, args.archive_root, OP
            )
            _require_same_manifest(manifest, current_manifest, OP)
            if OP.file_sha256(exported_path) != probe.checkpoint_sha256:
                raise ValueError(
                    "exported champion changed during lock acquisition"
                )
            current_exported = K.load_checkpoint(exported_path)
            if OP.file_sha256(exported_path) != probe.checkpoint_sha256:
                raise ValueError("exported champion changed while being reloaded")
            if _base_identity(current_exported, OP, L) != _base_identity(
                current_candidate.base, OP, L
            ):
                raise ValueError(
                    "exported champion no longer matches the locked candidate"
                )
            result = OP.promote_checkpoint(
                exported_path,
                args.archive_root,
                checkpoint_id=args.checkpoint_id,
                role=OP.ROLE_CHAMPION,
                protected=args.protected,
                manifest=current_manifest,
                manifest_path=args.manifest,
                capacity=args.capacity,
                expected_checkpoint_sha256=probe.checkpoint_sha256,
            )
            if OP.file_sha256(args.checkpoint) != candidate_sha256:
                raise ValueError("Stage 10 candidate did not remain available")
            if OP.file_sha256(args.evaluation) != evidence_sha256:
                raise ValueError("promotion evidence did not remain available")
            if OP.file_sha256(args.latest_checkpoint) != latest_sha256:
                raise ValueError("latest incumbent did not remain available")
            if OP.file_sha256(exported_path) != probe.checkpoint_sha256:
                raise ValueError("exported champion did not remain available")
            return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    from scripts import stage10_evaluate as E
    from scripts import stage6_train as S6
    from training import checkpoint as K
    from training import learner as L
    from training import opponent_population as OP
    from training import population_collector as PC
    from training import promotion as PR
    from training import stage10_checkpoint as S10K

    if args.command in ("validate", "status"):
        manifest = OP.load_manifest(args.manifest)
        OP.validate_archive_root(manifest, args.archive_root)
        output = _archive_status(
            manifest, OP, include_entries=args.command == "status"
        )
    elif args.command == "add-exploiter":
        result = _add_exploiter(args, K, L, OP, S10K, S6)
        output = _promotion_output(args.command, result, OP)
    else:
        result = _add_champion(args, E, K, L, OP, PC, PR, S10K, S6)
        output = _promotion_output(args.command, result, OP)
    print(PR.canonical_json(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
